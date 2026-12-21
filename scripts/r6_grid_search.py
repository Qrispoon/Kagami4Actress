"""Round 6 本地零算力网格搜索：单模型消融 / 多模型互补融合 / ROC+Top1-Margin 联合拒识校准。"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

p1_common.setup_cuda_dll_dirs()
import torch  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

# 动态加载带数字前缀的评测模块，禁止直接 import 03_eval_and_report
_spec = importlib.util.spec_from_file_location("eval_mod", SCRIPT_DIR / "03_eval_and_report.py")
eval_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_mod)

WORKSPACE = eval_mod.WORKSPACE

MODEL_SPECS = {
    "05a": "models/finetuned/R5_exp05a_data_med_e25_best.pt",
    "05b": "models/finetuned/R5_exp05b_data_heavy_e25_best.pt",
    "05c": "models/finetuned/R5_exp05c_data_k4_heavy_e25_best.pt",
    "adaface_base": "adaface_ir101",
}

ALL_GALLERY_MODES = [
    "mean",
    "kmeans:3",
    "kmeans:4",
    "topk:3",
    "topk:5",
    "hybrid_mean_km3",
    "hybrid_mean_top3",
]
FAST_SMOKE_MODES = ["mean", "topk:3", "kmeans:3"]
MARGIN_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]

DEFAULT_OUT_JSON = "experiments/reports/R6_grid_results.json"
DEFAULT_OUT_CSV = "experiments/reports/R6_grid_table.csv"

CSV_FIELDS = [
    "stage",
    "id",
    "models",
    "weights",
    "tta",
    "gallery_mode",
    "latency_ms",
    "under_50ms",
    "top1_acc",
    "top5_recall",
    "auroc",
    "fpr_at_tpr95",
    "tpr_at_fpr_lt2",
    "max_unk_sim",
    "track_b_top1",
    "track_b_top5",
    "composite_score",
]

# 融合组合定义：(模型列表, 原始权重列表)
ENSEMBLE_DEFS: list[tuple[list[str], list[tuple[float, ...]]]] = [
    (
        ["05a", "05b"],
        [(0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6), (0.3, 0.7)],
    ),
    (
        ["05a", "05c"],
        [(0.7, 0.3), (0.6, 0.4), (0.5, 0.5)],
    ),
    (
        ["05b", "05c"],
        [(0.6, 0.4), (0.5, 0.5)],
    ),
    (
        ["05a", "05b", "05c"],
        [
            (0.5, 0.3, 0.2),
            (0.4, 0.4, 0.2),
            (0.4, 0.3, 0.3),
            (0.34, 0.33, 0.33),
            (0.3, 0.5, 0.2),
            (0.5, 0.4, 0.1),
        ],
    ),
    (
        ["05a", "05b", "adaface_base"],
        [(0.45, 0.45, 0.10), (0.4, 0.4, 0.2)],
    ),
]


def _topk_mean(sub_sim: np.ndarray, k: int) -> np.ndarray:
    """对每位老师按 query 维取最高 k 张底库图的相似度均值。"""
    k = max(1, int(k))
    k_eff = min(k, sub_sim.shape[1])
    if k_eff <= 0:
        return np.zeros(sub_sim.shape[0], dtype=np.float32)
    if k_eff >= sub_sim.shape[1]:
        return sub_sim.mean(axis=1).astype(np.float32)
    part = np.partition(sub_sim, -k_eff, axis=1)[:, -k_eff:]
    return part.mean(axis=1).astype(np.float32)


def precompute_gallery_scores(
    g_feats: np.ndarray,
    q_feats: np.ndarray,
    tb_feats: np.ndarray | None,
    owner_indices: list[int],
    num_teachers: int,
    modes: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray | None]:
    """一次性计算 Track A/B 全部底库聚合模式得分，避免重复 KMeans。"""
    requested_modes = list(dict.fromkeys(modes))
    base_modes: list[str] = []
    for mode in requested_modes:
        if mode == "mean":
            deps = ["mean"]
        elif mode.startswith("topk:") or mode.startswith("kmeans:"):
            deps = [mode]
        elif mode == "hybrid_mean_km3":
            deps = ["mean", "kmeans:3"]
        elif mode == "hybrid_mean_top3":
            deps = ["mean", "topk:3"]
        else:
            raise ValueError(f"未知 gallery_mode: {mode}")
        for dep in deps:
            if dep not in base_modes:
                base_modes.append(dep)

    owner_arr = np.asarray(owner_indices, dtype=np.int32)
    n_query_a = q_feats.shape[0]
    has_tb = tb_feats is not None

    computed_a: dict[str, np.ndarray] = {
        m: np.full((n_query_a, num_teachers), -1.0, dtype=np.float32) for m in base_modes
    }
    computed_b: dict[str, np.ndarray] = {}
    if has_tb:
        computed_b = {
            m: np.full((tb_feats.shape[0], num_teachers), -1.0, dtype=np.float32)
            for m in base_modes
        }

    best_img_mat_a = np.zeros((n_query_a, num_teachers), dtype=np.int32)
    best_img_mat_b = np.zeros((tb_feats.shape[0], num_teachers), dtype=np.int32) if has_tb else None

    # 先一次性算出全量相似度矩阵，后续老师级聚合只做切片
    sim_all_a = q_feats @ g_feats.T
    sim_all_b = tb_feats @ g_feats.T if has_tb else None

    kmeans_ks = sorted({int(m.split(":", 1)[1]) for m in base_modes if m.startswith("kmeans:")})
    topk_ks = sorted({int(m.split(":", 1)[1]) for m in base_modes if m.startswith("topk:")})

    for t_idx in range(num_teachers):
        cols = np.where(owner_arr == t_idx)[0]
        if cols.size == 0:
            continue

        sub_a = sim_all_a[:, cols]
        sub_b = sim_all_b[:, cols] if sim_all_b is not None else None

        # 最相似底库图全局索引：与 03_eval_and_report 语义完全一致
        best_img_mat_a[:, t_idx] = cols[np.argmax(sub_a, axis=1)]
        if best_img_mat_b is not None and sub_b is not None:
            best_img_mat_b[:, t_idx] = cols[np.argmax(sub_b, axis=1)]

        if "mean" in base_modes:
            proto = eval_mod.l2_normalize(g_feats[cols].mean(axis=0, keepdims=True), axis=1)[0]
            computed_a["mean"][:, t_idx] = (q_feats @ proto).astype(np.float32)
            if has_tb:
                computed_b["mean"][:, t_idx] = (tb_feats @ proto).astype(np.float32)

        for k in topk_ks:
            mode_name = f"topk:{k}"
            computed_a[mode_name][:, t_idx] = _topk_mean(sub_a, k)
            if has_tb and sub_b is not None:
                computed_b[mode_name][:, t_idx] = _topk_mean(sub_b, k)

        # 每位老师每个 k 仅聚类一次，同时产出 Track A 与 Track B 得分
        if kmeans_ks:
            t_feats = g_feats[cols]
            for k in kmeans_ks:
                if len(t_feats) <= k:
                    centers = t_feats
                else:
                    km = KMeans(n_clusters=k, n_init=5, random_state=42)
                    km.fit(t_feats)
                    centers = eval_mod.l2_normalize(km.cluster_centers_, axis=1)
                mode_name = f"kmeans:{k}"
                computed_a[mode_name][:, t_idx] = np.max(q_feats @ centers.T, axis=1).astype(np.float32)
                if has_tb:
                    computed_b[mode_name][:, t_idx] = np.max(
                        tb_feats @ centers.T, axis=1
                    ).astype(np.float32)

    result_a: dict[str, np.ndarray] = {}
    result_b: dict[str, np.ndarray] = {}
    for mode in requested_modes:
        if mode == "hybrid_mean_km3":
            result_a[mode] = (
                0.5 * computed_a["mean"] + 0.5 * computed_a["kmeans:3"]
            ).astype(np.float32)
            if has_tb:
                result_b[mode] = (
                    0.5 * computed_b["mean"] + 0.5 * computed_b["kmeans:3"]
                ).astype(np.float32)
        elif mode == "hybrid_mean_top3":
            result_a[mode] = (
                0.5 * computed_a["mean"] + 0.5 * computed_a["topk:3"]
            ).astype(np.float32)
            if has_tb:
                result_b[mode] = (
                    0.5 * computed_b["mean"] + 0.5 * computed_b["topk:3"]
                ).astype(np.float32)
        else:
            result_a[mode] = computed_a[mode]
            if has_tb:
                result_b[mode] = computed_b[mode]

    return result_a, result_b, best_img_mat_a, best_img_mat_b


def summarize_track_a(ev: dict[str, Any]) -> dict[str, Any]:
    """只保留轻量指标与分组统计，不把 errors / unknown_cases 写入网格报告。"""
    keys = [
        "pos_total",
        "unk_total",
        "top1_acc",
        "top1_hits",
        "top5_recall",
        "top5_hits",
        "auroc",
        "fpr_at_tpr95",
        "tau_at_tpr95",
        "tpr_at_fpr_lt2",
        "fpr_lt2_val",
        "tau_lt2",
        "youden_tpr",
        "youden_fpr",
        "youden_tau",
        "mean_pos_sim",
        "mean_unk_sim",
        "max_unk_sim",
    ]
    out = {k: ev[k] for k in keys}
    out["group_stats"] = ev["group_stats"]
    return out


def summarize_track_b(tb: dict[str, Any] | None) -> dict[str, Any] | None:
    """Track B 摘要：corruption_stats 精简为 {c: top1_acc}。"""
    if tb is None:
        return None
    return {
        "total": tb["total"],
        "top1_hits": tb["top1_hits"],
        "top5_hits": tb["top5_hits"],
        "top1_acc": tb["top1_acc"],
        "top5_recall": tb["top5_recall"],
        "anchor_top1_acc": tb["anchor_top1_acc"],
        "corruption_stats": {
            c: tb["corruption_stats"][c]["top1_acc"]
            for c in eval_mod.CORRUPTION_ORDER
            if c in tb["corruption_stats"]
        },
    }


def compute_composite_score(rec: dict[str, Any]) -> float:
    """透明加权综合分（Stage C 排序与 CSV 汇总共用）：

    top1_acc + 0.5 * top5_recall + 20 * auroc + 0.2 * tpr_at_fpr_lt2
    - 0.1 * fpr_at_tpr95 + 0.1 * track_b_top1

    其中 Track C 排序会先看是否同时满足 top1_acc >= 95.0 且 top5_recall >= 99.0，
    再用该综合分作为主排序键。
    """
    ta = rec["track_a"]
    tb = rec.get("track_b") or {}
    score = (
        float(ta["top1_acc"])
        + 0.5 * float(ta["top5_recall"])
        + 20.0 * float(ta["auroc"])
        + 0.2 * float(ta["tpr_at_fpr_lt2"])
        - 0.1 * float(ta["fpr_at_tpr95"])
        + 0.1 * float(tb.get("top1_acc", 0.0))
    )
    return round(score, 4)


def build_record(
    stage: str,
    rec_id: str,
    models: list[str],
    weights: list[float],
    tta: bool,
    gallery_mode: str,
    latency_ms: float,
    ev_a: dict[str, Any],
    ev_b: dict[str, Any] | None,
) -> dict[str, Any]:
    rec = {
        "stage": stage,
        "id": rec_id,
        "models": models,
        "weights": weights,
        "tta": bool(tta),
        "gallery_mode": gallery_mode,
        "latency_ms": round(float(latency_ms), 2),
        "under_50ms": bool(float(latency_ms) < 50.0),
        "track_a": summarize_track_a(ev_a),
        "track_b": summarize_track_b(ev_b),
    }
    rec["composite_score"] = compute_composite_score(rec)
    return rec


def rank_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Stage C 综合排序键：先看双阈值是否达标，再按加权综合分与细分指标。"""
    ta = rec["track_a"]
    tb = rec.get("track_b") or {}
    meets_targets = int(float(ta["top1_acc"]) >= 95.0 and float(ta["top5_recall"]) >= 99.0)
    return (
        meets_targets,
        float(rec.get("composite_score", 0.0)),
        float(ta["top5_recall"]),
        float(ta["top1_acc"]),
        float(ta["auroc"]),
        float(ta["tpr_at_fpr_lt2"]),
        -float(ta["fpr_at_tpr95"]),
        float(tb.get("top1_acc", 0.0)),
    )


def mode_selection_score(record: dict[str, Any]) -> float:
    """阶段 B 选模公式：mean(top1) + 0.5*mean(top5) + 20*mean(auroc) + 0.2*mean(tpr@fpr<2%)。"""
    ta = record["track_a"]
    return (
        float(ta["top1_acc"])
        + 0.5 * float(ta["top5_recall"])
        + 20.0 * float(ta["auroc"])
        + 0.2 * float(ta["tpr_at_fpr_lt2"])
    )


def compute_roc_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """与 evaluate_score_matrix 完全一致的 ROC 阈值点计算（但允许任意联合分数）。"""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {
            "auroc": 0.0,
            "fpr_at_tpr95": 0.0,
            "tau_at_tpr95": 0.0,
            "tpr_at_fpr_lt2": 0.0,
            "fpr_lt2_val": 0.0,
            "tau_lt2": 0.0,
            "youden_tpr": 0.0,
            "youden_fpr": 0.0,
            "youden_tau": 0.0,
        }
    y_true_i = np.asarray(y_true, dtype=np.int32)
    y_score_f = np.asarray(y_score, dtype=np.float32)
    auroc = float(roc_auc_score(y_true_i, y_score_f))
    fpr, tpr, thresholds = roc_curve(y_true_i, y_score_f)

    idx_95 = np.where(tpr >= 0.95)[0]
    if len(idx_95) > 0:
        best_95 = idx_95[int(np.argmin(fpr[idx_95]))]
        fpr_at_tpr95 = float(fpr[best_95]) * 100.0
        tau_at_tpr95 = float(thresholds[best_95])
    else:
        fpr_at_tpr95 = 100.0
        tau_at_tpr95 = 0.0

    idx_lt2 = np.where(fpr < 0.02)[0]
    if len(idx_lt2) > 0:
        best_lt2 = idx_lt2[int(np.argmax(tpr[idx_lt2]))]
        tpr_at_fpr_lt2 = float(tpr[best_lt2]) * 100.0
        fpr_lt2_val = float(fpr[best_lt2]) * 100.0
        tau_lt2 = float(thresholds[best_lt2])
    else:
        tpr_at_fpr_lt2 = 0.0
        fpr_lt2_val = 0.0
        tau_lt2 = 1.0

    j_idx = int(np.argmax(tpr - fpr))
    return {
        "auroc": round(auroc, 4),
        "fpr_at_tpr95": round(fpr_at_tpr95, 2),
        "tau_at_tpr95": round(tau_at_tpr95, 4),
        "tpr_at_fpr_lt2": round(tpr_at_fpr_lt2, 2),
        "fpr_lt2_val": round(fpr_lt2_val, 2),
        "tau_lt2": round(tau_lt2, 4),
        "youden_tpr": round(float(tpr[j_idx]) * 100.0, 2),
        "youden_fpr": round(float(fpr[j_idx]) * 100.0, 2),
        "youden_tau": round(float(thresholds[j_idx]), 4),
    }


def calibrate_margin_rejection(
    score_mat_a: np.ndarray,
    teachers: list[str],
    val_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """对单个方案扫描 alpha，生成 Top-1 + alpha * Margin 联合拒识校准结果。"""
    teacher_to_idx = {name: i for i, name in enumerate(teachers)}
    num_teachers = score_mat_a.shape[1]
    if num_teachers <= 0:
        top1 = np.zeros(score_mat_a.shape[0], dtype=np.float32)
        top2 = top1.copy()
    else:
        top1 = np.max(score_mat_a, axis=1).astype(np.float32)
        if num_teachers >= 2:
            top2 = np.partition(score_mat_a, -2, axis=1)[:, -2].astype(np.float32)
        else:
            top2 = top1.copy()
    margin = (top1 - top2).astype(np.float32)

    y_list: list[int] = []
    top1_list: list[float] = []
    margin_list: list[float] = []
    skipped = 0
    for q_idx, sample in enumerate(val_samples):
        if sample.get("is_unknown"):
            y_list.append(0)
        elif sample.get("label") in teacher_to_idx:
            y_list.append(1)
        else:
            skipped += 1
            continue
        top1_list.append(float(top1[q_idx]))
        margin_list.append(float(margin[q_idx]))

    y_true = np.asarray(y_list, dtype=np.int32)
    top1_arr = np.asarray(top1_list, dtype=np.float32)
    margin_arr = np.asarray(margin_list, dtype=np.float32)

    alpha_scan: list[dict[str, Any]] = []
    for alpha in MARGIN_ALPHAS:
        joint_score = top1_arr + float(alpha) * margin_arr
        metrics = compute_roc_metrics(y_true, joint_score)
        alpha_scan.append({"alpha": float(alpha), **metrics})

    # 最优 alpha：优先最大化 TPR@FPR<2%，平局取更高 AUROC、更低 FPR@TPR95
    best = max(
        alpha_scan,
        key=lambda r: (
            float(r["tpr_at_fpr_lt2"]),
            float(r["auroc"]),
            -float(r["fpr_at_tpr95"]),
        ),
    )

    green_auto_accept_tau = float(best["tau_lt2"])
    # 业务阈值清晰排序：red < yellow <= green；yellow 取 TPR95 与 Youden 较小者并夹在 green 以下
    yellow_manual_review_tau = min(
        float(best["tau_at_tpr95"]),
        float(best["youden_tau"]),
        green_auto_accept_tau,
    )
    red_reject_below = yellow_manual_review_tau

    best_metrics = {k: v for k, v in best.items() if k != "alpha"}
    return {
        "optimal_alpha": float(best["alpha"]),
        "optimal_metrics": best_metrics,
        "green_auto_accept_tau": round(green_auto_accept_tau, 4),
        "yellow_manual_review_tau": round(yellow_manual_review_tau, 4),
        "red_reject_below": round(red_reject_below, 4),
        "alpha_scan": alpha_scan,
        "counts": {
            "positive": int(np.sum(y_true == 1)),
            "unknown": int(np.sum(y_true == 0)),
            "skipped": int(skipped),
        },
    }


def _resolve_out_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else WORKSPACE / p


def _resolve_feature_tag(raw_spec: str, cfg: dict[str, Any]) -> tuple[str, Path, str, str]:
    name, path, _ = eval_mod.resolve_model_spec(raw_spec, cfg)
    tag = f"{name}_{path.stem}"
    return name, path, tag, f"{name}:{path.stem}"


def _build_ensemble_combos(available_models: set[str]) -> list[tuple[list[str], list[float]]]:
    combos: list[tuple[list[str], list[float]]] = []
    for model_list, weight_list in ENSEMBLE_DEFS:
        if all(m in available_models for m in model_list):
            for weights in weight_list:
                combos.append((list(model_list), [float(w) for w in weights]))
    return combos


def _print_top_table(title: str, records: list[dict[str, Any]], limit: int = 10) -> None:
    print(f"\n--- {title} ---")
    if not records:
        print("  (无可用方案)")
        return
    print(
        f"{'#':>2}  {'stage':<8} {'id':<48} {'lat(ms)':>8} {'Top1':>7} "
        f"{'Top5':>7} {'AUROC':>7} {'FPR95':>7} {'TPR<2':>7} {'TB1':>7} {'score':>8}"
    )
    for i, r in enumerate(records[:limit], start=1):
        ta = r["track_a"]
        tb = r.get("track_b") or {}
        tb1 = f"{tb.get('top1_acc', 0.0):.2f}" if tb else "-"
        print(
            f"{i:>2}  {r['stage']:<8} {r['id']:<48} {r['latency_ms']:>8.2f} "
            f"{ta['top1_acc']:>7.2f} {ta['top5_recall']:>7.2f} {ta['auroc']:>7.4f} "
            f"{ta['fpr_at_tpr95']:>7.2f} {ta['tpr_at_fpr_lt2']:>7.2f} {tb1:>7} "
            f"{r['composite_score']:>8.3f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Round 6 本地网格搜索：单模型消融 / 多模型融合 / Margin 拒识校准"
    )
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        help="快速冒烟：仅 05a/05b、tta=False、默认 limit-teachers=25、3 种聚合模式",
    )
    parser.add_argument("--skip-tta", action="store_true", help="跳过 tta=True")
    parser.add_argument("--batch-size", type=int, default=128, help="特征提取批大小")
    parser.add_argument("--limit-teachers", type=int, default=None, help="仅调试前 N 位老师")
    parser.add_argument(
        "--out-json",
        type=str,
        default=DEFAULT_OUT_JSON,
        help=f"结果 JSON 路径（默认 {DEFAULT_OUT_JSON}；fast-smoke 未显式指定时不写盘）",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=DEFAULT_OUT_CSV,
        help=f"结果 CSV 路径（默认 {DEFAULT_OUT_CSV}；fast-smoke 未显式指定时不写盘）",
    )
    args = parser.parse_args()

    if args.fast_smoke and args.limit_teachers is None:
        args.limit_teachers = 25

    cfg = p1_common.load_project_config()
    clean_root = WORKSPACE / cfg["paths"]["raw_faces_clean_dir"]
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    tb_root = WORKSPACE / "data/val_hell_test_track_b"

    val_manifest = json.loads((val_root / "val_manifest.json").read_text(encoding="utf-8"))
    val_samples: list[dict[str, Any]] = val_manifest["samples"]
    val_paths: list[Path] = [val_root / s["rel_path"] for s in val_samples]

    tb_samples: list[dict[str, Any]] = []
    tb_paths: list[Path] = []
    tb_manifest_path = tb_root / "track_b_manifest.json"
    if tb_manifest_path.exists():
        tb_manifest = json.loads(tb_manifest_path.read_text(encoding="utf-8"))
        tb_samples = tb_manifest["samples"]
        tb_paths = [tb_root / s["rel_path"] for s in tb_samples]

    teachers, gallery_paths, owner_indices = eval_mod.load_gallery_items(
        clean_root, args.limit_teachers
    )
    print(f"底库就绪: {len(teachers)} 位老师 / {len(gallery_paths)} 张 112x112 净图")
    print(
        f"Track A 考卷就绪: {len(val_samples)} 张 "
        f"(正样本 {val_manifest['stats']['positive_samples']} + "
        f"未知 {val_manifest['stats']['unknown_samples']})"
    )
    if tb_samples:
        print(f"Track B 压测就绪: {len(tb_samples)} 张 (五维人工破坏)")

    tta_list = [False] if (args.skip_tta or args.fast_smoke) else [False, True]
    stage_a_modes = list(FAST_SMOKE_MODES if args.fast_smoke else ALL_GALLERY_MODES)
    stage_a_models = ["05a", "05b"] if args.fast_smoke else ["05a", "05b", "05c"]

    needed_models = list(stage_a_models)
    if not args.fast_smoke and "adaface_base" not in needed_models:
        needed_models.append("adaface_base")

    cache_dir = WORKSPACE / "experiments" / "cache"

    # 逐模型加载并提取全部所需 TTA，避免多个模型同时驻留显存
    model_data: dict[str, dict[bool, dict[str, Any]]] = {}
    latency_by_model: dict[str, dict[str, float]] = {}
    model_meta: dict[str, dict[str, str]] = {}

    for alias in needed_models:
        raw_spec = MODEL_SPECS[alias]
        name, path, tag, _ = _resolve_feature_tag(raw_spec, cfg)
        try:
            rel_path = path.relative_to(WORKSPACE).as_posix()
        except ValueError:
            rel_path = str(path)
        model_meta[alias] = {"name": name, "path": rel_path, "cache_tag": tag}

        print("=" * 72)
        print(f"加载模型: {alias} -> {path}")
        embedder = eval_mod.FaceEmbedder(
            name=name, model_path=path, batch_size=args.batch_size
        )
        model_data[alias] = {}
        latency_by_model[alias] = {}

        for tta in tta_list:
            g_cache = (
                cache_dir / f"gallery_{tag}_tta{int(tta)}.npy"
                if args.limit_teachers is None
                else None
            )
            q_cache = cache_dir / f"val_{tag}_tta{int(tta)}.npy"
            tb_cache = (
                cache_dir / f"val_trackb_{tag}_tta{int(tta)}.npy" if tb_paths else None
            )

            g_feats = eval_mod.extract_or_load_cached(
                embedder, gallery_paths, g_cache, tta=tta, desc="底库提特征"
            )
            q_feats = eval_mod.extract_or_load_cached(
                embedder, val_paths, q_cache, tta=tta, desc="Track A 提特征"
            )
            tb_feats = (
                eval_mod.extract_or_load_cached(
                    embedder, tb_paths, tb_cache, tta=tta, desc="Track B 提特征"
                )
                if tb_paths
                else None
            )

            lat_ms = float(embedder.benchmark_single_image_ms(val_paths, tta=tta))
            latency_by_model[alias][f"tta{int(tta)}"] = round(lat_ms, 2)
            print(f"  [{alias}] tta={tta} 单图延迟: {lat_ms:.2f} ms")

            scores_a_by_mode, scores_b_by_mode, best_a, best_b = precompute_gallery_scores(
                g_feats,
                q_feats,
                tb_feats,
                owner_indices,
                len(teachers),
                stage_a_modes,
            )
            model_data[alias][tta] = {
                "latency_ms": lat_ms,
                "score_a": scores_a_by_mode,
                "score_b": scores_b_by_mode,
                "best_a": best_a,
                "best_b": best_b,
            }

        del embedder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------------------- 阶段 A：单模型消融 --------------------
    print("\n" + "=" * 72)
    print("阶段 A：单模型消融（TTA × 底库聚合）")
    stage_a_records: list[dict[str, Any]] = []
    score_a_cache: dict[str, np.ndarray] = {}

    for alias in stage_a_models:
        for tta in tta_list:
            md = model_data[alias][tta]
            for mode in stage_a_modes:
                score_a = md["score_a"][mode]
                score_b = md["score_b"].get(mode) if md["score_b"] else None
                rec_id = f"A_{alias}_tta{int(tta)}_{mode}"
                ev_a = eval_mod.evaluate_score_matrix(
                    score_a,
                    teachers,
                    val_samples,
                    md["best_a"],
                    gallery_paths,
                    clean_root,
                )
                ev_b = (
                    eval_mod.evaluate_track_b(
                        score_b,
                        teachers,
                        tb_samples,
                        md["best_b"],
                        gallery_paths,
                        clean_root,
                        ev_a["per_sample_hit"],
                    )
                    if (score_b is not None and tb_samples and md["best_b"] is not None)
                    else None
                )
                rec = build_record(
                    "A_single",
                    rec_id,
                    [alias],
                    [1.0],
                    tta,
                    mode,
                    md["latency_ms"],
                    ev_a,
                    ev_b,
                )
                stage_a_records.append(rec)
                score_a_cache[rec_id] = score_a

    # 按底库聚合模式统计阶段 A 平均表现，选出 Top-3
    by_mode_scores: dict[str, list[float]] = defaultdict(list)
    by_mode_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in stage_a_records:
        mode = rec["gallery_mode"]
        by_mode_scores[mode].append(mode_selection_score(rec))
        by_mode_rows[mode].append(rec)

    mode_ranking: list[dict[str, Any]] = []
    for mode, scores in by_mode_scores.items():
        rows = by_mode_rows[mode]
        mode_ranking.append(
            {
                "gallery_mode": mode,
                "score": round(float(np.mean(scores)), 4),
                "mean_top1_acc": round(
                    float(np.mean([r["track_a"]["top1_acc"] for r in rows])), 2
                ),
                "mean_top5_recall": round(
                    float(np.mean([r["track_a"]["top5_recall"] for r in rows])), 2
                ),
                "mean_auroc": round(
                    float(np.mean([r["track_a"]["auroc"] for r in rows])), 4
                ),
                "mean_tpr_at_fpr_lt2": round(
                    float(np.mean([r["track_a"]["tpr_at_fpr_lt2"] for r in rows])), 2
                ),
            }
        )
    mode_ranking.sort(key=lambda r: r["score"], reverse=True)
    selected_modes = [r["gallery_mode"] for r in mode_ranking[:3]]

    print("\n阶段 A 各聚合模式平均表现排行：")
    for i, m in enumerate(mode_ranking, start=1):
        print(
            f"  {i}. {m['gallery_mode']:<16} score={m['score']:.3f}  "
            f"mean_Top1={m['mean_top1_acc']:.2f}%  mean_Top5={m['mean_top5_recall']:.2f}%  "
            f"mean_AUROC={m['mean_auroc']:.4f}  mean_TPR<2={m['mean_tpr_at_fpr_lt2']:.2f}%"
        )
    print(f"选出的 Top-3 聚合模式: {selected_modes}")

    # -------------------- 阶段 B：多模型互补融合 --------------------
    print("\n" + "=" * 72)
    print("阶段 B：多模型互补融合")
    available_models = set(model_data.keys())
    ensemble_combos = _build_ensemble_combos(available_models)
    stage_b_records: list[dict[str, Any]] = []

    for tta in tta_list:
        for mode in selected_modes:
            for models, raw_weights in ensemble_combos:
                if not all(m in model_data and tta in model_data[m] for m in models):
                    continue
                if not all(mode in model_data[m][tta]["score_a"] for m in models):
                    continue

                w_arr = np.asarray(raw_weights, dtype=np.float64)
                w_norm = w_arr / float(w_arr.sum())
                base_a = model_data[models[0]][tta]["score_a"][mode]
                fused_a = np.zeros_like(base_a, dtype=np.float32)
                for m, w in zip(models, w_norm):
                    fused_a += np.float32(w) * model_data[m][tta]["score_a"][mode]

                has_fused_b = bool(tb_samples) and all(
                    bool(model_data[m][tta]["score_b"])
                    and mode in model_data[m][tta]["score_b"]
                    for m in models
                )
                fused_b: np.ndarray | None = None
                if has_fused_b:
                    fused_b = np.zeros_like(
                        model_data[models[0]][tta]["score_b"][mode], dtype=np.float32
                    )
                    for m, w in zip(models, w_norm):
                        fused_b += np.float32(w) * model_data[m][tta]["score_b"][mode]

                total_lat = float(sum(model_data[m][tta]["latency_ms"] for m in models))
                primary_idx = int(np.argmax(w_norm))
                primary_model = models[primary_idx]
                best_a = model_data[primary_model][tta]["best_a"]
                best_b = (
                    model_data[primary_model][tta]["best_b"] if fused_b is not None else None
                )

                model_tag = "+".join(models)
                w_tag = "-".join(
                    f"{w:.4g}".replace(".", "p") for w in raw_weights
                )
                rec_id = f"B_{model_tag}_w{w_tag}_tta{int(tta)}_{mode}"

                ev_a = eval_mod.evaluate_score_matrix(
                    fused_a, teachers, val_samples, best_a, gallery_paths, clean_root
                )
                ev_b = (
                    eval_mod.evaluate_track_b(
                        fused_b,
                        teachers,
                        tb_samples,
                        best_b,
                        gallery_paths,
                        clean_root,
                        ev_a["per_sample_hit"],
                    )
                    if (fused_b is not None and best_b is not None and tb_samples)
                    else None
                )
                rec = build_record(
                    "B_ensemble",
                    rec_id,
                    models,
                    [round(float(w), 4) for w in w_norm],
                    tta,
                    mode,
                    total_lat,
                    ev_a,
                    ev_b,
                )
                stage_b_records.append(rec)
                score_a_cache[rec_id] = fused_a

    print(f"阶段 B 共评测 {len(stage_b_records)} 个融合方案")

    all_records = stage_a_records + stage_b_records
    overall_sorted = sorted(all_records, key=rank_key, reverse=True)
    under_sorted = sorted(
        [r for r in all_records if r["under_50ms"]], key=rank_key, reverse=True
    )
    stage_b_sorted = sorted(stage_b_records, key=rank_key, reverse=True)
    stage_b_under_sorted = sorted(
        [r for r in stage_b_records if r["under_50ms"]], key=rank_key, reverse=True
    )

    overall_top10 = overall_sorted[:10]
    under_50ms_top10 = under_sorted[:10]

    _print_top_table("阶段 B 综合 Top-10", stage_b_sorted, limit=10)
    _print_top_table("阶段 B < 50 ms Top-10", stage_b_under_sorted, limit=10)
    _print_top_table("全方案（A+B）综合 Top-10", overall_top10, limit=10)
    _print_top_table("全方案（A+B）< 50 ms Top-10", under_50ms_top10, limit=10)

    # -------------------- 阶段 C：ROC 拒识 + Margin 联合校准 --------------------
    print("\n" + "=" * 72)
    print("阶段 C：ROC 拒识与 Top-1/Top-2 Margin 联合校准")
    if len(under_sorted) >= 5:
        stage_c_bases = under_sorted[:5]
    else:
        stage_c_bases = overall_sorted[:5]

    stage_c_entries: list[dict[str, Any]] = []
    for base_rec in stage_c_bases:
        rec_id = base_rec["id"]
        score_mat_a = score_a_cache[rec_id]
        cal = calibrate_margin_rejection(score_mat_a, teachers, val_samples)
        entry = {
            "id": rec_id,
            "stage": base_rec["stage"],
            "models": base_rec["models"],
            "weights": base_rec["weights"],
            "tta": base_rec["tta"],
            "gallery_mode": base_rec["gallery_mode"],
            "latency_ms": base_rec["latency_ms"],
            "under_50ms": base_rec["under_50ms"],
            "composite_score": base_rec["composite_score"],
            "track_a_overview": {
                "top1_acc": base_rec["track_a"]["top1_acc"],
                "top5_recall": base_rec["track_a"]["top5_recall"],
                "auroc": base_rec["track_a"]["auroc"],
                "fpr_at_tpr95": base_rec["track_a"]["fpr_at_tpr95"],
                "tpr_at_fpr_lt2": base_rec["track_a"]["tpr_at_fpr_lt2"],
                "tau_lt2": base_rec["track_a"]["tau_lt2"],
            },
            **cal,
        }
        stage_c_entries.append(entry)

    if not stage_c_entries:
        print("  (无可用方案，跳过拒识校准)")
    else:
        for i, entry in enumerate(stage_c_entries, start=1):
            print(f"\n[{i}] {entry['id']} | stage={entry['stage']} | lat={entry['latency_ms']:.2f} ms")
            print(
                f"  最优 alpha={entry['optimal_alpha']:.1f} | AUROC={entry['optimal_metrics']['auroc']:.4f} | "
                f"FPR@TPR95={entry['optimal_metrics']['fpr_at_tpr95']:.2f}% | "
                f"TPR@FPR<2%={entry['optimal_metrics']['tpr_at_fpr_lt2']:.2f}% | "
                f"Youden=({entry['optimal_metrics']['youden_tpr']:.2f}%, {entry['optimal_metrics']['youden_fpr']:.2f}%)"
            )
            print(
                f"  三段式阈值建议: 绿灯自动锁定 tau >= {entry['green_auto_accept_tau']:.4f} | "
                f"黄灯人工复核 [{entry['yellow_manual_review_tau']:.4f}, {entry['green_auto_accept_tau']:.4f}) | "
                f"红灯拒识/未知路人 tau < {entry['red_reject_below']:.4f}"
            )
            scan_brief = " ".join(
                f"a={x['alpha']:.1f}:AUROC={x['auroc']:.4f},TPR<2={x['tpr_at_fpr_lt2']:.1f}%"
                for x in entry["alpha_scan"]
            )
            print(f"  alpha 扫描: {scan_brief}")

    # -------------------- 推荐冠军与产物 --------------------
    champion_base = under_sorted[0] if under_sorted else overall_sorted[0]
    cal_by_id = {c["id"]: c for c in stage_c_entries}
    recommended_champion = {
        **champion_base,
        "selection_rule": "综合排序最优的严格 < 50 ms 方案；若无 < 50 ms 方案则取全方案最优",
        "calibration": cal_by_id.get(champion_base["id"]),
    }

    teacher_set = set(teachers)
    meta = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "gallery_teachers": len(teachers),
        "gallery_images": len(gallery_paths),
        "track_a_samples": len(val_samples),
        "track_a_positive_samples": sum(
            1
            for s in val_samples
            if not s.get("is_unknown") and s.get("label") in teacher_set
        ),
        "track_a_unknown_samples": sum(1 for s in val_samples if s.get("is_unknown")),
        "track_b_samples": len(tb_samples),
        "tta_list": tta_list,
        "gallery_modes": stage_a_modes,
        "latency_ms_by_model": latency_by_model,
        "models": model_meta,
        "limit_teachers": args.limit_teachers,
        "fast_smoke": bool(args.fast_smoke),
        "batch_size": args.batch_size,
        "stage_a_mode_ranking": mode_ranking,
    }

    payload = {
        "meta": meta,
        "selected_modes": selected_modes,
        "stage_a": stage_a_records,
        "stage_b": stage_b_records,
        "overall_top10": overall_top10,
        "under_50ms_top10": under_50ms_top10,
        "stage_c_calibration": stage_c_entries,
        "recommended_champion": recommended_champion,
    }

    # fast-smoke 未显式指定输出路径时只打印控制台，绝不覆盖正式报告
    out_json: Path | None
    out_csv: Path | None
    if args.fast_smoke and args.out_json == DEFAULT_OUT_JSON:
        out_json = None
    else:
        out_json = _resolve_out_path(args.out_json)
    if args.fast_smoke and args.out_csv == DEFAULT_OUT_CSV:
        out_csv = None
    else:
        out_csv = _resolve_out_path(args.out_csv)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nJSON 已保存: {out_json}")

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for r in all_records:
                ta = r["track_a"]
                tb = r.get("track_b") or {}
                writer.writerow(
                    {
                        "stage": r["stage"],
                        "id": r["id"],
                        "models": "+".join(r["models"]),
                        "weights": "+".join(f"{float(w):.4g}" for w in r["weights"]),
                        "tta": r["tta"],
                        "gallery_mode": r["gallery_mode"],
                        "latency_ms": f"{r['latency_ms']:.2f}",
                        "under_50ms": r["under_50ms"],
                        "top1_acc": ta["top1_acc"],
                        "top5_recall": ta["top5_recall"],
                        "auroc": ta["auroc"],
                        "fpr_at_tpr95": ta["fpr_at_tpr95"],
                        "tpr_at_fpr_lt2": ta["tpr_at_fpr_lt2"],
                        "max_unk_sim": ta["max_unk_sim"],
                        "track_b_top1": tb.get("top1_acc", ""),
                        "track_b_top5": tb.get("top5_recall", ""),
                        "composite_score": r["composite_score"],
                    }
                )
        print(f"CSV 已保存: {out_csv}")

    if recommended_champion:
        ta = recommended_champion["track_a"]
        print(
            f"\n推荐冠军: {recommended_champion['id']} | lat={recommended_champion['latency_ms']:.2f} ms | "
            f"Top1={ta['top1_acc']:.2f}% | Top5={ta['top5_recall']:.2f}% | AUROC={ta['auroc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
