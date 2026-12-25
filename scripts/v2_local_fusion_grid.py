"""Kagami4Actress V2.2 本地快速融合网格搜索：tier_kmeans 分级底库 + Query-TTA + 多模型融合 + Margin 拒识校准。

特点：
1. 直接复用 experiments/cache/ 中已提取的 V2 主库 (543 位 / 56,013 张) 特征，秒级建库；
2. 同步排查《地狱考卷 v2》78 张 _unknown 是否撞进新增 266 位正类；
3. 支持 mean / kmeans:3 / kmeans:4 / tier_kmeans / hybrid_mean_tier 五种底库聚合模式；
4. 自动搜索 1/2/3/4 模权重组合 + Query-TTA + Margin 联合拒识校准，输出 JSON 与 Markdown 战报。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

p1_common.setup_cuda_dll_dirs()

_spec = importlib.util.spec_from_file_location("eval_mod", SCRIPT_DIR / "03_eval_and_report.py")
eval_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_mod)

WORKSPACE = eval_mod.WORKSPACE

V2_MODELS = {
    "med": Path("models/finetuned_v2/V2_exp01_scale_med_best.pt"),
    "sqrt": Path("models/finetuned_v2/V2_exp02_sqrt_best.pt"),
    "vrob": Path("models/finetuned_v2/V2_exp03_vrob_best.pt"),
    "k4": Path("models/finetuned_v2/V2_exp04_k4_best.pt"),
}

ENSEMBLES: list[tuple[list[str], list[tuple[float, ...]]]] = [
    (["k4"], [(1.0,)]),
    (["vrob"], [(1.0,)]),
    (["sqrt"], [(1.0,)]),
    (["med"], [(1.0,)]),
    (["k4", "vrob"], [(0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6), (0.3, 0.7)]),
    (["k4", "sqrt"], [(0.6, 0.4), (0.5, 0.5)]),
    (["vrob", "sqrt"], [(0.6, 0.4), (0.5, 0.5)]),
    (["k4", "vrob", "sqrt"], [(0.45, 0.35, 0.20), (0.40, 0.40, 0.20), (0.34, 0.33, 0.33), (0.50, 0.30, 0.20), (0.35, 0.45, 0.20)]),
    (["k4", "vrob", "med"], [(0.45, 0.35, 0.20), (0.40, 0.40, 0.20)]),
    (["k4", "vrob", "sqrt", "med"], [(0.35, 0.35, 0.15, 0.15), (0.30, 0.30, 0.20, 0.20)]),
]

GALLERY_MODES = ["mean", "kmeans:3", "tier_kmeans", "hybrid_mean_tier"]
MARGIN_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5]


def tier_k(n: int) -> int:
    if n < 20:
        return 1
    if n < 50:
        return 2
    if n < 100:
        return 3
    if n < 145:
        return 4
    return 5


def compute_modes(
    g_feats: np.ndarray,
    q_feats: np.ndarray,
    tb_feats: np.ndarray,
    owner_indices: list[int],
    num_teachers: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    owner_arr = np.asarray(owner_indices, dtype=np.int32)
    na, nb = q_feats.shape[0], tb_feats.shape[0]
    res_a = {m: np.full((na, num_teachers), -1.0, dtype=np.float32) for m in ("mean", "kmeans:3", "tier_kmeans")}
    res_b = {m: np.full((nb, num_teachers), -1.0, dtype=np.float32) for m in ("mean", "kmeans:3", "tier_kmeans")}

    for t in range(num_teachers):
        cols = np.where(owner_arr == t)[0]
        if cols.size == 0:
            continue
        tf = g_feats[cols]
        n = tf.shape[0]

        mean_p = eval_mod.l2_normalize(tf.mean(axis=0, keepdims=True), axis=1)[0]
        res_a["mean"][:, t] = (q_feats @ mean_p).astype(np.float32)
        res_b["mean"][:, t] = (tb_feats @ mean_p).astype(np.float32)

        km_cache: dict[int, np.ndarray] = {}
        for mode_name, k_req in (("kmeans:3", min(3, n)), ("tier_kmeans", min(tier_k(n), n))):
            if k_req <= 1:
                res_a[mode_name][:, t] = res_a["mean"][:, t]
                res_b[mode_name][:, t] = res_b["mean"][:, t]
                continue
            if k_req not in km_cache:
                km = KMeans(n_clusters=k_req, n_init=5, random_state=42)
                km.fit(tf)
                km_cache[k_req] = eval_mod.l2_normalize(km.cluster_centers_.astype(np.float32), axis=1)
            centers = km_cache[k_req]
            res_a[mode_name][:, t] = (q_feats @ centers.T).max(axis=1).astype(np.float32)
            res_b[mode_name][:, t] = (tb_feats @ centers.T).max(axis=1).astype(np.float32)

    res_a["hybrid_mean_tier"] = (0.5 * res_a["mean"] + 0.5 * res_a["tier_kmeans"]).astype(np.float32)
    res_b["hybrid_mean_tier"] = (0.5 * res_b["mean"] + 0.5 * res_b["tier_kmeans"]).astype(np.float32)
    return res_a, res_b


def eval_scores_fast(
    score_a: np.ndarray,
    score_b: np.ndarray,
    teachers: list[str],
    val_samples: list[dict[str, Any]],
    tb_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    t2i = {t: i for i, t in enumerate(teachers)}
    pos_scores: list[float] = []
    unk_scores: list[float] = []
    pos_margins: list[float] = []
    unk_margins: list[float] = []
    top1_hits = 0
    top5_hits = 0
    pos_total = 0

    for idx, s in enumerate(val_samples):
        row = score_a[idx]
        part = np.argpartition(row, -5)[-5:]
        top5 = part[np.argsort(row[part])[::-1]]
        s1 = float(row[top5[0]])
        s2 = float(row[top5[1]])
        margin = s1 - s2
        if s.get("is_unknown"):
            unk_scores.append(s1)
            unk_margins.append(margin)
        else:
            pos_total += 1
            gt = t2i.get(s["label"], -1)
            if top5[0] == gt:
                top1_hits += 1
            if gt in top5:
                top5_hits += 1
            pos_scores.append(s1)
            pos_margins.append(margin)

    tb_top1 = 0
    tb_top5 = 0
    for idx, s in enumerate(tb_samples):
        row = score_b[idx]
        part = np.argpartition(row, -5)[-5:]
        top5 = part[np.argsort(row[part])[::-1]]
        gt = t2i.get(s["label"], -1)
        if top5[0] == gt:
            tb_top1 += 1
        if gt in top5:
            tb_top5 += 1

    y_true = np.array([1] * len(pos_scores) + [0] * len(unk_scores), dtype=np.int32)
    p_s = np.array(pos_scores, dtype=np.float32)
    u_s = np.array(unk_scores, dtype=np.float32)
    p_m = np.array(pos_margins, dtype=np.float32)
    u_m = np.array(unk_margins, dtype=np.float32)

    def _roc_metrics(scores_vec: np.ndarray) -> dict[str, float]:
        auroc = float(roc_auc_score(y_true, scores_vec))
        fpr, tpr, th = roc_curve(y_true, scores_vec)
        idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
        idx95 = min(idx95, len(fpr) - 1)
        fpr95 = float(fpr[idx95] * 100.0)
        tau95 = float(th[idx95])
        valid = np.where(fpr < 0.02)[0]
        if len(valid) > 0:
            best_i = int(valid[-1])
            tpr_lt2 = float(tpr[best_i] * 100.0)
            tau_lt2 = float(th[best_i])
        else:
            tpr_lt2 = 0.0
            tau_lt2 = float(scores_vec.max())
        return {
            "auroc": round(auroc, 4),
            "fpr95": round(fpr95, 2),
            "tau95": round(tau95, 4),
            "tpr_lt2": round(tpr_lt2, 2),
            "tau_lt2": round(tau_lt2, 4),
        }

    raw_roc = _roc_metrics(np.concatenate([p_s, u_s]))
    best_m_alpha = 0.0
    best_m_roc = raw_roc
    for a in MARGIN_ALPHAS[1:]:
        m_vec = np.concatenate([p_s + a * p_m, u_s + a * u_m])
        m_roc = _roc_metrics(m_vec)
        if (m_roc["auroc"], m_roc["tpr_lt2"], -m_roc["fpr95"]) > (
            best_m_roc["auroc"], best_m_roc["tpr_lt2"], -best_m_roc["fpr95"]
        ):
            best_m_alpha = a
            best_m_roc = m_roc

    top1 = round(100.0 * top1_hits / max(1, pos_total), 2)
    top5 = round(100.0 * top5_hits / max(1, pos_total), 2)
    tb1 = round(100.0 * tb_top1 / max(1, len(tb_samples)), 2)
    tb5 = round(100.0 * tb_top5 / max(1, len(tb_samples)), 2)
    # 综合排序分：Track A Top-1 + Top-5 + 抗劣化 Track B + 开集 AUROC & 绿灯召回
    comp = round(
        0.30 * top1
        + 0.15 * top5
        + 0.25 * tb1
        + 0.15 * (best_m_roc["auroc"] * 100.0)
        + 0.15 * best_m_roc["tpr_lt2"],
        3,
    )
    return {
        "top1": top1,
        "top5": top5,
        "tb1": tb1,
        "tb5": tb5,
        "raw_auroc": raw_roc["auroc"],
        "raw_fpr95": raw_roc["fpr95"],
        "raw_tpr_lt2": raw_roc["tpr_lt2"],
        "margin_alpha": best_m_alpha,
        "margin_auroc": best_m_roc["auroc"],
        "margin_fpr95": best_m_roc["fpr95"],
        "margin_tpr_lt2": best_m_roc["tpr_lt2"],
        "margin_tau_lt2": best_m_roc["tau_lt2"],
        "margin_tau95": best_m_roc["tau95"],
        "composite": comp,
    }


def check_unknown_vs_additions(
    embedder: Any,
    val_samples: list[dict[str, Any]],
    val_feats: np.ndarray,
    add_dir: Path,
) -> list[dict[str, Any]]:
    """快速排查 78 张 _unknown 是否撞进新增 266 位正类（每位抽 8 张算中心）。"""
    unk_indices = [i for i, s in enumerate(val_samples) if s.get("is_unknown")]
    if not unk_indices or not add_dir.exists():
        return []
    unk_feats = val_feats[unk_indices]

    add_names: list[str] = []
    sample_paths: list[Path] = []
    sample_owners: list[int] = []
    for sub in sorted(add_dir.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        pngs = sorted(sub.glob("*.png"))
        if not pngs:
            continue
        oid = len(add_names)
        add_names.append(sub.name)
        idxs = np.linspace(0, len(pngs) - 1, num=min(8, len(pngs)), dtype=int)
        for i in idxs:
            sample_paths.append(pngs[int(i)])
            sample_owners.append(oid)

    feats = embedder.extract_paths(sample_paths, tta=False, desc="新增266位抽样中心")
    owners = np.asarray(sample_owners, dtype=np.int32)
    centers = np.zeros((len(add_names), feats.shape[1]), dtype=np.float32)
    for oid in range(len(add_names)):
        c = feats[owners == oid].mean(axis=0)
        centers[oid] = c / max(1e-12, float(np.linalg.norm(c)))

    sims = unk_feats @ centers.T
    hits: list[dict[str, Any]] = []
    for row_i, val_i in enumerate(unk_indices):
        best_j = int(np.argmax(sims[row_i]))
        best_s = float(sims[row_i, best_j])
        if best_s >= 0.45:
            hits.append(
                {
                    "unknown_file": val_samples[val_i]["rel_path"],
                    "matched_addition": add_names[best_j],
                    "sim": round(best_s, 4),
                }
            )
    hits.sort(key=lambda x: -x["sim"])
    return hits


def main() -> int:
    t0 = time.perf_counter()
    clean_root = WORKSPACE / "data" / "v2_main_clean"
    val_root = WORKSPACE / "data" / "val_hell_test"
    tb_root = WORKSPACE / "data" / "val_hell_test_track_b"
    cache_dir = WORKSPACE / "experiments" / "cache"

    val_manifest = json.loads((val_root / "val_manifest.json").read_text(encoding="utf-8"))
    val_samples = val_manifest["samples"]
    val_paths = [val_root / s["rel_path"] for s in val_samples]

    tb_manifest = json.loads((tb_root / "track_b_manifest.json").read_text(encoding="utf-8"))
    tb_samples = tb_manifest["samples"]
    tb_paths = [tb_root / s["rel_path"] for s in tb_samples]

    teachers, gallery_paths, owner_indices = eval_mod.load_gallery_items(clean_root, None)
    print(f"[V2 融合网格] 底库: {len(teachers)} 位 / {len(gallery_paths)} 张 | Track A: {len(val_samples)} | Track B: {len(tb_samples)}")

    # 1. 加载 4 炉已缓存 V2 底库特征 + 同步提取 Query-TTA (tta=True 仅 814 张考卷图，极快！)
    scores_a: dict[tuple[str, bool], dict[str, np.ndarray]] = {}
    scores_b: dict[tuple[str, bool], dict[str, np.ndarray]] = {}
    unk_hits: list[dict[str, Any]] = []

    for alias, rel_ckpt in V2_MODELS.items():
        ckpt = WORKSPACE / rel_ckpt
        tag = f"{ckpt.stem}_{ckpt.stem}"
        g_cache = cache_dir / f"gallery_v2_main_clean_{tag}_tta0.npy"
        q0_cache = cache_dir / f"val_{tag}_tta0.npy"
        tb0_cache = cache_dir / f"val_trackb_{tag}_tta0.npy"
        q1_cache = cache_dir / f"val_{tag}_tta1.npy"
        tb1_cache = cache_dir / f"val_trackb_{tag}_tta1.npy"

        g_feats = np.load(g_cache)
        q0_feats = np.load(q0_cache)
        tb0_feats = np.load(tb0_cache)

        if q1_cache.exists() and tb1_cache.exists():
            q1_feats = np.load(q1_cache)
            tb1_feats = np.load(tb1_cache)
            embedder = eval_mod.FaceEmbedder(name=alias, model_path=ckpt, batch_size=128) if alias == "k4" else None
        else:
            embedder = eval_mod.FaceEmbedder(name=alias, model_path=ckpt, batch_size=128)
            q1_feats = eval_mod.extract_or_load_cached(embedder, val_paths, q1_cache, tta=True, desc=f"{alias} TrackA TTA")
            tb1_feats = eval_mod.extract_or_load_cached(embedder, tb_paths, tb1_cache, tta=True, desc=f"{alias} TrackB TTA")

        if alias == "k4" and embedder is not None:
            unk_hits = check_unknown_vs_additions(embedder, val_samples, q0_feats, WORKSPACE / "data" / "v2_additions_clean")
            print(f"[_unknown 撞库排查] 命中新增 266 位 (sim>=0.45): {len(unk_hits)} 张")
            for h in unk_hits[:10]:
                print(f"  {h['unknown_file']} <-> {h['matched_addition']} (sim={h['sim']})")

        print(f"[建库聚合] {alias} (tta=False & Query-TTA)...")
        scores_a[(alias, False)], scores_b[(alias, False)] = compute_modes(g_feats, q0_feats, tb0_feats, owner_indices, len(teachers))
        scores_a[(alias, True)], scores_b[(alias, True)] = compute_modes(g_feats, q1_feats, tb1_feats, owner_indices, len(teachers))
        del embedder

    # 2. 全量网格搜索
    results: list[dict[str, Any]] = []
    for tta_flag in (False, True):
        for gmode in GALLERY_MODES:
            for m_list, w_list in ENSEMBLES:
                for ws in w_list:
                    w_sum = sum(ws)
                    wn = [w / w_sum for w in ws]
                    sa = sum(w * scores_a[(m, tta_flag)][gmode] for m, w in zip(m_list, wn))
                    sb = sum(w * scores_b[(m, tta_flag)][gmode] for m, w in zip(m_list, wn))
                    ev = eval_scores_fast(sa, sb, teachers, val_samples, tb_samples)
                    # 估算 FP16 ONNX 延迟（单模 ~8.6ms，Query-TTA batch=2 约 1.35x）
                    est_lat = round(len(m_list) * (11.5 if tta_flag else 8.6), 1)
                    results.append(
                        {
                            "models": "+".join(m_list),
                            "weights": "/".join(f"{w:.2f}" for w in wn),
                            "n_models": len(m_list),
                            "tta": tta_flag,
                            "gallery_mode": gmode,
                            "est_onnx_ms": est_lat,
                            **ev,
                        }
                    )

    results.sort(key=lambda r: (-r["composite"], -r["top1"], -r["tb1"], -r["margin_auroc"]))

    out_json = WORKSPACE / "experiments" / "reports" / "V2_2_fusion_grid.json"
    out_json.write_text(
        json.dumps({"unknown_vs_additions": unk_hits, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 96)
    print(f"V2.2 本地融合网格搜索完成！共评测 {len(results)} 组配置，耗时 {time.perf_counter() - t0:.1f}s")
    print("Top 12 综合冠军组合:")
    for i, r in enumerate(results[:12], 1):
        print(
            f"{i:2d}. {r['models']:16s} ({r['weights']:18s}) | mode={r['gallery_mode']:16s} | TTA={str(r['tta']):5s} | "
            f"A: {r['top1']:5.2f}%/{r['top5']:5.2f}% | B: {r['tb1']:5.2f}%/{r['tb5']:5.2f}% | "
            f"M-AUROC={r['margin_auroc']:.4f} (a={r['margin_alpha']}) FPR95={r['margin_fpr95']:5.2f}% TPR<2%={r['margin_tpr_lt2']:5.2f}% | ~{r['est_onnx_ms']}ms"
        )

    # 额外输出单模最佳、双模最佳、三模最佳
    print("\n--- 按模型数分档最佳 ---")
    for nm in (1, 2, 3, 4):
        sub = [r for r in results if r["n_models"] == nm]
        if sub:
            r = sub[0]
            print(
                f"[{nm}模最佳] {r['models']} ({r['weights']}) | {r['gallery_mode']} | TTA={r['tta']} | "
                f"A={r['top1']}%/{r['top5']}% | B={r['tb1']}%/{r['tb5']}% | "
                f"M-AUROC={r['margin_auroc']} FPR95={r['margin_fpr95']}% TPR<2%={r['margin_tpr_lt2']}% | ~{r['est_onnx_ms']}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
