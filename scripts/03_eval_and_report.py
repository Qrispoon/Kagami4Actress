"""Phase 3/4 通用评测脚本：支持 AdaFace / glintr100 / 微调权重 / TTA / 多模型融合，输出 log.csv 与纯人头错题本。"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

# 关键避坑：必须在 import onnxruntime / insightface 前注册 CUDA DLL 并提前 import torch
p1_common.setup_cuda_dll_dirs()
import torch  # noqa: E402

import adaface_backbone  # noqa: E402

WORKSPACE = p1_common.WORKSPACE

LOG_FIELDS = [
    "exp_id",
    "round",
    "model",
    "loss_type",
    "subcenter_k",
    "margin",
    "backbone_lr",
    "unfreeze_stage",
    "aug_level",
    "sampler",
    "top1_acc",
    "top5_recall",
    "unknown_fpr",
    "track_b_top1",
    "track_b_top5",
    "notes",
    "timestamp",
]

GROUP_ORDER = ["lookalike", "cross_era", "low_shot", "hard_video"]
GROUP_LABELS = {
    "lookalike": "高危撞脸 (lookalike)",
    "cross_era": "跨年代/妆造 (cross_era)",
    "low_shot": "少图冷门 (low_shot)",
    "hard_video": "视频极限画质 (hard_video)",
}

CORRUPTION_ORDER = [
    "occl_mask",
    "text_wm",
    "mosaic_lowres",
    "video_deg",
    "sns_filter",
]
CORRUPTION_LABELS = {
    "occl_mask": "物理遮挡 (occl_mask)",
    "text_wm": "日中文字水印 (text_wm)",
    "mosaic_lowres": "薄码与超低清 (mosaic_lowres)",
    "video_deg": "视频极限劣化 (video_deg)",
    "sns_filter": "SNS 强美颜拉伸 (sns_filter)",
}

TAG_LABELS = {
    "sharp": "清晰",
    "blur_mid": "中度模糊",
    "blur_hard": "重度模糊",
    "side_face": "大侧脸",
    "tilt_pitch": "抬头/低头",
    "small_face": "小脸",
    "low_det": "低检出置信",
    "possible_other_person": "疑似多人/边界",
}


def resolve_model_spec(spec: str, cfg: dict[str, Any]) -> tuple[str, Path, float]:
    """解析模型配置项，格式支持 alias[:weight] 或 path[:weight]。"""
    raw = spec.strip()
    weight = 1.0
    if ":" in raw and not (len(raw) >= 2 and raw[1] == ":" and raw.count(":") == 1):
        # 兼容 Windows 盘符 C:\... 以及 alias:0.6 / path:0.6
        left, right = raw.rsplit(":", 1)
        try:
            weight = float(right)
            raw = left
        except ValueError:
            pass

    paths = cfg.get("paths", {})
    aliases: dict[str, Path] = {
        "adaface_ir101": WORKSPACE / paths.get("adaface_ir101_ckpt", "models/adaface_ir101_webface12m/pretrained_model/model.pt"),
        "glintr100": WORKSPACE / paths.get("glintr100_onnx", "models/insightface/models/antelopev2/glintr100.onnx"),
        "w600k_r50": WORKSPACE / paths.get("insightface_root", "models/insightface") / "models" / "buffalo_l" / "w600k_r50.onnx",
    }
    key = raw.lower()
    if key in aliases:
        return raw, aliases[key], weight

    p = Path(raw)
    if not p.is_absolute():
        p = WORKSPACE / p
    return p.stem, p, weight


def imread_unicode(path: Path) -> np.ndarray:
    """Unicode 路径安全读取 BGR 图像。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """L2 归一化向量。"""
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


class FaceEmbedder:
    """统一封装 PyTorch (AdaFace IR-101) 与 ONNX (glintr100 / w600k_r50) 特征提取器。"""

    def __init__(self, name: str, model_path: Path, arch: str = "ir101", batch_size: int = 128) -> None:
        self.name = name
        self.model_path = model_path
        self.arch = arch
        self.batch_size = batch_size
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        suffix = model_path.suffix.lower()
        if suffix == ".onnx":
            self.backend = "onnx"
            import onnxruntime as ort

            ort.set_default_logger_severity(3)
            import insightface

            self.model = insightface.model_zoo.get_model(
                str(model_path),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self.model.prepare(ctx_id=0)
        elif suffix in (".pt", ".pth", ".ckpt", ".bin"):
            self.backend = "torch"
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = adaface_backbone.load_adaface_backbone(
                model_path, arch=arch, device=self.device
            )
        else:
            raise ValueError(f"不支持的模型后缀: {model_path}")

    def _forward_batch(self, bgr_imgs: list[np.ndarray]) -> np.ndarray:
        if self.backend == "onnx":
            feats = self.model.get_feat(bgr_imgs)
            return np.asarray(feats, dtype=np.float32)

        # CVLFace / AdaFace RGB 归一化: (x / 255.0 - 0.5) / 0.5
        rgb_batch = np.stack(
            [
                (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) / 0.5
                for im in bgr_imgs
            ],
            axis=0,
        )
        tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb_batch, (0, 3, 1, 2)))).to(
            self.device, non_blocking=True
        )
        with torch.no_grad():
            feats = self.model(tensor).detach().cpu().numpy()
        return np.asarray(feats, dtype=np.float32)

    def extract_paths(self, paths: list[Path], tta: bool = False, desc: str = "") -> np.ndarray:
        """批量读取图像并提取 L2 归一化特征矩阵 (N, 512)。"""
        all_feats: list[np.ndarray] = []
        total = len(paths)
        for start in range(0, total, self.batch_size):
            chunk_paths = paths[start : start + self.batch_size]
            imgs = [imread_unicode(p) for p in chunk_paths]
            emb = l2_normalize(self._forward_batch(imgs), axis=1)
            if tta:
                flips = [cv2.flip(im, 1) for im in imgs]
                emb_flip = l2_normalize(self._forward_batch(flips), axis=1)
                emb = l2_normalize(emb + emb_flip, axis=1)
            all_feats.append(emb)
            if desc and (start + len(chunk_paths) == total or (start // self.batch_size) % 30 == 0):
                print(f"  [{self.name}] {desc}: {start + len(chunk_paths)}/{total}")
        return np.vstack(all_feats) if all_feats else np.zeros((0, 512), dtype=np.float32)

    def benchmark_single_image_ms(self, sample_paths: list[Path], tta: bool = False) -> float:
        """实测单图（batch=1）推理平均耗时（毫秒）。"""
        imgs = [imread_unicode(p) for p in sample_paths[: min(40, len(sample_paths))]]
        if not imgs:
            return 0.0
        # Warmup
        for im in imgs[:5]:
            _ = self._forward_batch([im])
            if tta:
                _ = self._forward_batch([cv2.flip(im, 1)])
        if self.backend == "torch" and torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for im in imgs:
            _ = self._forward_batch([im])
            if tta:
                _ = self._forward_batch([cv2.flip(im, 1)])
        if self.backend == "torch" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(imgs)
        return round(elapsed_ms, 2)


def extract_or_load_cached(
    embedder: FaceEmbedder,
    paths: list[Path],
    cache_path: Path | None,
    tta: bool,
    desc: str,
) -> np.ndarray:
    """按模型签名+文件数缓存底库/考卷特征，支持无缝复用。"""
    stat = embedder.model_path.stat()
    sig = f"{embedder.model_path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}|tta={tta}|n={len(paths)}"
    if cache_path is not None and cache_path.exists():
        meta_path = cache_path.with_suffix(".json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("sig") == sig:
                    arr = np.load(cache_path)
                    if arr.shape[0] == len(paths):
                        print(f"  [{embedder.name}] 命中缓存 ({desc}): {cache_path.name}")
                        return arr
            except Exception:
                pass

    feats = embedder.extract_paths(paths, tta=tta, desc=desc)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, feats)
        cache_path.with_suffix(".json").write_text(
            json.dumps({"sig": sig, "count": len(paths)}, ensure_ascii=False),
            encoding="utf-8",
        )
    return feats


def load_gallery_items(clean_root: Path, limit_teachers: int | None = None) -> tuple[list[str], list[Path], list[int]]:
    """扫描 data/raw_faces_clean/ 下全部老师 112x112 净图。"""
    teacher_dirs = [
        d for d in sorted(clean_root.iterdir(), key=lambda p: p.name)
        if d.is_dir() and not d.name.startswith("_")
    ]
    if limit_teachers is not None:
        teacher_dirs = teacher_dirs[:limit_teachers]

    teachers: list[str] = []
    paths: list[Path] = []
    owner_indices: list[int] = []
    for d in teacher_dirs:
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not imgs:
            continue
        t_idx = len(teachers)
        teachers.append(d.name)
        for p in imgs:
            paths.append(p)
            owner_indices.append(t_idx)
    return teachers, paths, owner_indices


def compute_teacher_scores(
    gallery_feats: np.ndarray,
    query_feats: np.ndarray,
    owner_indices: list[int],
    num_teachers: int,
    gallery_mode: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """根据指定底库聚合模式计算 (N_query, N_teacher) 相似度矩阵及最匹配底库图索引。"""
    owner_arr = np.asarray(owner_indices, dtype=np.int32)
    sim_all = query_feats @ gallery_feats.T  # (Q, G)
    n_query = query_feats.shape[0]
    score_mat = np.full((n_query, num_teachers), -1.0, dtype=np.float32)

    # 同时记录每位老师最相似的那张底库图，用于错题本纯人头对照展示
    best_img_per_teacher = np.zeros((n_query, num_teachers), dtype=np.int32)
    for t_idx in range(num_teachers):
        cols = np.where(owner_arr == t_idx)[0]
        sub_sim = sim_all[:, cols]
        best_local = np.argmax(sub_sim, axis=1)
        best_img_per_teacher[:, t_idx] = cols[best_local]

        if gallery_mode == "mean":
            proto = l2_normalize(gallery_feats[cols].mean(axis=0, keepdims=True), axis=1)[0]
            score_mat[:, t_idx] = query_feats @ proto
        elif gallery_mode == "max":
            score_mat[:, t_idx] = sub_sim.max(axis=1)
        elif gallery_mode.startswith("topk:"):
            k = max(1, int(gallery_mode.split(":", 1)[1]))
            k_eff = min(k, sub_sim.shape[1])
            part = np.partition(sub_sim, -k_eff, axis=1)[:, -k_eff:]
            score_mat[:, t_idx] = part.mean(axis=1)
        elif gallery_mode.startswith("kmeans:"):
            k = max(1, int(gallery_mode.split(":", 1)[1]))
            t_feats = gallery_feats[cols]
            if len(t_feats) <= k:
                centers = t_feats
            else:
                km = KMeans(n_clusters=k, n_init=5, random_state=42)
                km.fit(t_feats)
                centers = l2_normalize(km.cluster_centers_, axis=1)
            score_mat[:, t_idx] = (query_feats @ centers.T).max(axis=1)
        else:
            raise ValueError(f"未知 gallery_mode: {gallery_mode}")

    return score_mat, best_img_per_teacher


def evaluate_score_matrix(
    score_mat: np.ndarray,
    teachers: list[str],
    samples: list[dict[str, Any]],
    best_img_per_teacher: np.ndarray,
    gallery_paths: list[Path],
    clean_root: Path,
) -> dict[str, Any]:
    """计算 Top-1 / Top-5 / ROC 拒识指标、标签分项与错题列表。"""
    teacher_to_idx = {name: i for i, name in enumerate(teachers)}
    order_desc = np.argsort(-score_mat, axis=1)

    pos_scores: list[float] = []
    unk_scores: list[float] = []
    top1_hits = 0
    top5_hits = 0
    pos_total = 0

    tag_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "top1": 0, "top5": 0})
    group_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "top1": 0, "top5": 0, "gt_sim_sum": 0.0}
    )
    teacher_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "top1": 0, "top5": 0})
    per_sample_hit: dict[str, dict[str, Any]] = {}
    confusion_pairs: Counter[tuple[str, str]] = Counter()
    errors: list[dict[str, Any]] = []
    unknown_cases: list[dict[str, Any]] = []

    def head_rel_from_clean(img_idx: int) -> str:
        p = gallery_paths[img_idx]
        rel_head = Path("_heads") / p.parent.name / f"{p.stem}.jpg"
        if (clean_root / rel_head).exists():
            return rel_head.as_posix()
        return p.relative_to(clean_root).as_posix()

    for q_idx, sample in enumerate(samples):
        ranked = order_desc[q_idx]
        top5_idx = ranked[:5]
        top1_idx = int(top5_idx[0])
        top1_teacher = teachers[top1_idx]
        top1_sim = float(score_mat[q_idx, top1_idx])
        top5_list = [
            {"teacher": teachers[int(idx)], "sim": round(float(score_mat[q_idx, int(idx)]), 4)}
            for idx in top5_idx
        ]

        if sample.get("is_unknown"):
            unk_scores.append(top1_sim)
            unknown_cases.append(
                {
                    "sample_id": sample["sample_id"],
                    "source_code": sample.get("source_code", ""),
                    "tags": sample.get("tags", []),
                    "head_preview_rel_path": sample["head_preview_rel_path"],
                    "pred_teacher": top1_teacher,
                    "pred_sim": round(top1_sim, 4),
                    "pred_head_rel": head_rel_from_clean(int(best_img_per_teacher[q_idx, top1_idx])),
                    "top5": top5_list,
                }
            )
            continue

        gt_teacher = sample["label"]
        if gt_teacher not in teacher_to_idx:
            continue
        pos_total += 1
        pos_scores.append(top1_sim)
        gt_idx = teacher_to_idx[gt_teacher]
        gt_sim = float(score_mat[q_idx, gt_idx])
        gt_rank = int(np.where(ranked == gt_idx)[0][0]) + 1
        is_top1 = gt_rank == 1
        is_top5 = gt_rank <= 5
        if is_top1:
            top1_hits += 1
        if is_top5:
            top5_hits += 1

        per_sample_hit[sample["sample_id"]] = {
            "is_top1": is_top1,
            "is_top5": is_top5,
            "gt_sim": round(gt_sim, 4),
            "gt_rank": gt_rank,
        }

        grp = sample.get("group", "unknown")
        group_stats[grp]["total"] += 1
        group_stats[grp]["top1"] += int(is_top1)
        group_stats[grp]["top5"] += int(is_top5)
        group_stats[grp]["gt_sim_sum"] += gt_sim

        teacher_stats[gt_teacher]["total"] += 1
        teacher_stats[gt_teacher]["top1"] += int(is_top1)
        teacher_stats[gt_teacher]["top5"] += int(is_top5)

        for tag in sample.get("tags", []):
            tag_stats[tag]["total"] += 1
            tag_stats[tag]["top1"] += int(is_top1)
            tag_stats[tag]["top5"] += int(is_top5)

        if not is_top1:
            confusion_pairs[(gt_teacher, top1_teacher)] += 1
            errors.append(
                {
                    "sample_id": sample["sample_id"],
                    "group": grp,
                    "source_code": sample.get("source_code", ""),
                    "tags": sample.get("tags", []),
                    "head_preview_rel_path": sample["head_preview_rel_path"],
                    "gt_teacher": gt_teacher,
                    "gt_sim": round(gt_sim, 4),
                    "gt_rank": gt_rank,
                    "gt_head_rel": head_rel_from_clean(int(best_img_per_teacher[q_idx, gt_idx])),
                    "pred_teacher": top1_teacher,
                    "pred_sim": round(top1_sim, 4),
                    "pred_head_rel": head_rel_from_clean(int(best_img_per_teacher[q_idx, top1_idx])),
                    "margin_delta": round(top1_sim - gt_sim, 4),
                    "is_top5": is_top5,
                    "top5": top5_list,
                }
            )

    # ROC 拒识分析：正样本最高分 vs _unknown 最高分
    y_true = np.array([1] * len(pos_scores) + [0] * len(unk_scores), dtype=np.int32)
    y_score = np.array(pos_scores + unk_scores, dtype=np.float32)
    if len(pos_scores) > 0 and len(unk_scores) > 0:
        auroc = float(roc_auc_score(y_true, y_score))
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        # 1) TPR >= 95% 下的最小 FPR
        idx_95 = np.where(tpr >= 0.95)[0]
        if len(idx_95) > 0:
            best_95 = idx_95[int(np.argmin(fpr[idx_95]))]
            fpr_at_tpr95 = float(fpr[best_95]) * 100.0
            tau_at_tpr95 = float(thresholds[best_95])
        else:
            fpr_at_tpr95 = 100.0
            tau_at_tpr95 = 0.0

        # 2) 严格满足未知误识率 < 2% 的最高已知召回率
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

        # 3) 最大 Youden J 点
        j_idx = int(np.argmax(tpr - fpr))
        youden_tpr = float(tpr[j_idx]) * 100.0
        youden_fpr = float(fpr[j_idx]) * 100.0
        youden_tau = float(thresholds[j_idx])
    else:
        auroc = 0.0
        fpr_at_tpr95 = 0.0
        tau_at_tpr95 = 0.0
        tpr_at_fpr_lt2 = 0.0
        fpr_lt2_val = 0.0
        tau_lt2 = 0.0
        youden_tpr = 0.0
        youden_fpr = 0.0
        youden_tau = 0.0

    errors.sort(key=lambda x: (x["is_top5"], -x["margin_delta"]))
    unknown_cases.sort(key=lambda x: -x["pred_sim"])

    group_stats_out: dict[str, dict[str, Any]] = {}
    for g, st in group_stats.items():
        n = max(1, st["total"])
        group_stats_out[g] = {
            "total": st["total"],
            "top1": st["top1"],
            "top5": st["top5"],
            "top1_acc": round(st["top1"] * 100.0 / n, 2),
            "top5_recall": round(st["top5"] * 100.0 / n, 2),
            "mean_gt_sim": round(st["gt_sim_sum"] / n, 4),
        }

    return {
        "pos_total": pos_total,
        "unk_total": len(unk_scores),
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
        "top1_acc": round(top1_hits * 100.0 / max(1, pos_total), 2),
        "top5_recall": round(top5_hits * 100.0 / max(1, pos_total), 2),
        "auroc": round(auroc, 4),
        "fpr_at_tpr95": round(fpr_at_tpr95, 2),
        "tau_at_tpr95": round(tau_at_tpr95, 4),
        "tpr_at_fpr_lt2": round(tpr_at_fpr_lt2, 2),
        "fpr_lt2_val": round(fpr_lt2_val, 2),
        "tau_lt2": round(tau_lt2, 4),
        "youden_tpr": round(youden_tpr, 2),
        "youden_fpr": round(youden_fpr, 2),
        "youden_tau": round(youden_tau, 4),
        "mean_pos_sim": round(float(np.mean(pos_scores)) if pos_scores else 0.0, 4),
        "mean_unk_sim": round(float(np.mean(unk_scores)) if unk_scores else 0.0, 4),
        "max_unk_sim": round(float(np.max(unk_scores)) if unk_scores else 0.0, 4),
        "tag_stats": dict(tag_stats),
        "group_stats": group_stats_out,
        "per_sample_hit": per_sample_hit,
        "teacher_stats": dict(teacher_stats),
        "confusion_pairs": confusion_pairs.most_common(20),
        "errors": errors,
        "unknown_cases": unknown_cases,
    }


def evaluate_track_b(
    score_mat_b: np.ndarray,
    teachers: list[str],
    tb_samples: list[dict[str, Any]],
    best_img_mat_b: np.ndarray,
    gallery_paths: list[Path],
    clean_root: Path,
    anchor_eval_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """计算 Track B 五维破坏压测集的整体与分维鲁棒性雷达指标。"""
    teacher_to_idx = {name: i for i, name in enumerate(teachers)}
    order_desc = np.argsort(-score_mat_b, axis=1)

    def head_rel_from_clean(img_idx: int) -> str:
        p = gallery_paths[img_idx]
        rel_head = Path("_heads") / p.parent.name / f"{p.stem}.jpg"
        if (clean_root / rel_head).exists():
            return rel_head.as_posix()
        return p.relative_to(clean_root).as_posix()

    total = 0
    top1_hits = 0
    top5_hits = 0
    corr_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "top1": 0,
            "top5": 0,
            "gt_sim_sum": 0.0,
            "anchor_top1": 0,
            "anchor_top5": 0,
            "broken_from_ok": 0,
        }
    )
    group_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "top1": 0, "top5": 0})
    errors: list[dict[str, Any]] = []

    for q_idx, sample in enumerate(tb_samples):
        gt_teacher = sample["label"]
        if gt_teacher not in teacher_to_idx:
            continue
        total += 1
        ranked = order_desc[q_idx]
        top1_idx = int(ranked[0])
        top1_teacher = teachers[top1_idx]
        top1_sim = float(score_mat_b[q_idx, top1_idx])
        gt_idx = teacher_to_idx[gt_teacher]
        gt_sim = float(score_mat_b[q_idx, gt_idx])
        gt_rank = int(np.where(ranked == gt_idx)[0][0]) + 1
        is_top1 = gt_rank == 1
        is_top5 = gt_rank <= 5

        if is_top1:
            top1_hits += 1
        if is_top5:
            top5_hits += 1

        corr = sample["corruption"]
        grp = sample.get("group", "unknown")
        anchor_info = anchor_eval_map.get(sample["anchor_sample_id"], {})
        anchor_ok = bool(anchor_info.get("is_top1", False))
        anchor_top5 = bool(anchor_info.get("is_top5", False))

        cs = corr_stats[corr]
        cs["total"] += 1
        cs["top1"] += int(is_top1)
        cs["top5"] += int(is_top5)
        cs["gt_sim_sum"] += gt_sim
        cs["anchor_top1"] += int(anchor_ok)
        cs["anchor_top5"] += int(anchor_top5)
        if anchor_ok and not is_top1:
            cs["broken_from_ok"] += 1

        group_stats[grp]["total"] += 1
        group_stats[grp]["top1"] += int(is_top1)
        group_stats[grp]["top5"] += int(is_top5)

        if not is_top1:
            errors.append(
                {
                    "sample_id": sample["sample_id"],
                    "anchor_sample_id": sample["anchor_sample_id"],
                    "corruption": corr,
                    "group": grp,
                    "source_code": sample.get("source_code", ""),
                    "head_preview_rel_path": sample["head_preview_rel_path"],
                    "gt_teacher": gt_teacher,
                    "gt_sim": round(gt_sim, 4),
                    "gt_rank": gt_rank,
                    "gt_head_rel": head_rel_from_clean(int(best_img_mat_b[q_idx, gt_idx])),
                    "pred_teacher": top1_teacher,
                    "pred_sim": round(top1_sim, 4),
                    "pred_head_rel": head_rel_from_clean(int(best_img_mat_b[q_idx, top1_idx])),
                    "margin_delta": round(top1_sim - gt_sim, 4),
                    "is_top5": is_top5,
                    "anchor_ok": anchor_ok,
                }
            )

    corr_out: dict[str, dict[str, Any]] = {}
    anchor_top1_ref = 0.0
    anchor_top5_ref = 0.0
    for corr in CORRUPTION_ORDER:
        st = corr_stats.get(corr)
        if not st or st["total"] == 0:
            continue
        n = st["total"]
        t1 = st["top1"] * 100.0 / n
        t5 = st["top5"] * 100.0 / n
        a_t1 = st["anchor_top1"] * 100.0 / n
        a_t5 = st["anchor_top5"] * 100.0 / n
        anchor_top1_ref = a_t1
        anchor_top5_ref = a_t5
        corr_out[corr] = {
            "total": n,
            "top1": st["top1"],
            "top5": st["top5"],
            "top1_acc": round(t1, 2),
            "top5_recall": round(t5, 2),
            "anchor_top1_acc": round(a_t1, 2),
            "delta_top1_vs_anchor": round(t1 - a_t1, 2),
            "broken_from_ok": st["broken_from_ok"],
            "mean_gt_sim": round(st["gt_sim_sum"] / n, 4),
        }

    group_out = {
        g: {
            "total": st["total"],
            "top1": st["top1"],
            "top5": st["top5"],
            "top1_acc": round(st["top1"] * 100.0 / max(1, st["total"]), 2),
            "top5_recall": round(st["top5"] * 100.0 / max(1, st["total"]), 2),
        }
        for g, st in group_stats.items()
    }
    errors.sort(key=lambda x: (not x["anchor_ok"], x["is_top5"], -x["margin_delta"]))

    return {
        "total": total,
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
        "top1_acc": round(top1_hits * 100.0 / max(1, total), 2),
        "top5_recall": round(top5_hits * 100.0 / max(1, total), 2),
        "anchor_top1_acc": round(anchor_top1_ref, 2),
        "anchor_top5_recall": round(anchor_top5_ref, 2),
        "corruption_stats": corr_out,
        "group_stats": group_out,
        "errors": errors,
    }


def upsert_experiment_log(log_csv: Path, rows_to_write: list[dict[str, Any]]) -> None:
    """将评测结果写入 experiments/log.csv（按 exp_id 去重更新）。"""
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if log_csv.exists():
        with log_csv.open("r", encoding="utf-8-sig", newline="") as f:
            existing = list(csv.DictReader(f))

    by_id: dict[str, dict[str, Any]] = {r["exp_id"]: r for r in existing if r.get("exp_id")}
    order = [r["exp_id"] for r in existing if r.get("exp_id")]
    for new_r in rows_to_write:
        eid = str(new_r["exp_id"])
        if eid not in by_id:
            order.append(eid)
        by_id[eid] = new_r

    with log_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for eid in order:
            row = {k: by_id[eid].get(k, "") for k in LOG_FIELDS}
            writer.writerow(row)


def build_track_b_radar_svg(results: list[dict[str, Any]]) -> str:
    """生成 Track B 五维破坏鲁棒性 SVG 雷达图。"""
    has_tb = any(r.get("track_b") for r in results)
    if not has_tb:
        return ""

    import math

    cx, cy, radius = 195.0, 175.0, 118.0
    dims = CORRUPTION_ORDER
    n = len(dims)
    angles = [-math.pi / 2.0 + 2.0 * math.pi * i / n for i in range(n)]

    def pt(r_ratio: float, ang: float) -> tuple[float, float]:
        return cx + radius * r_ratio * math.cos(ang), cy + radius * r_ratio * math.sin(ang)

    grid_lines: list[str] = []
    for lv in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{pt(lv, a)[0]:.1f},{pt(lv, a)[1]:.1f}" for a in angles)
        grid_lines.append(
            f'<polygon points="{pts}" fill="none" stroke="#2a3144" stroke-width="1" />'
        )
        lx, ly = pt(lv, angles[0])
        grid_lines.append(
            f'<text x="{lx + 4:.1f}" y="{ly + 4:.1f}" fill="#7f8ba3" font-size="10">{int(lv * 100)}%</text>'
        )

    axis_lines: list[str] = []
    dim_short = {
        "occl_mask": "物理遮挡",
        "text_wm": "文字水印",
        "mosaic_lowres": "薄码低清",
        "video_deg": "视频劣化",
        "sns_filter": "美颜拉伸",
    }
    for d, a in zip(dims, angles):
        x2, y2 = pt(1.0, a)
        axis_lines.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#2a3144" stroke-width="1" />'
        )
        tx, ty = pt(1.22, a)
        anchor = "middle"
        if math.cos(a) > 0.25:
            anchor = "start"
        elif math.cos(a) < -0.25:
            anchor = "end"
        axis_lines.append(
            f'<text x="{tx:.1f}" y="{ty + 4:.1f}" fill="#e8ecf5" font-size="12" font-weight="600" text-anchor="{anchor}">{html.escape(dim_short[d])}</text>'
        )

    palette = [("#ff7eb6", "rgba(255,126,182,0.22)"), ("#5aa9ff", "rgba(90,169,255,0.20)"), ("#3ddc97", "rgba(61,220,151,0.18)")]
    polys: list[str] = []
    legends: list[str] = []
    for idx, r in enumerate(results):
        tb = r.get("track_b")
        if not tb:
            continue
        stroke_c, fill_c = palette[idx % len(palette)]
        coords: list[str] = []
        dots: list[str] = []
        for d, a in zip(dims, angles):
            acc = tb["corruption_stats"].get(d, {}).get("top1_acc", 0.0)
            px, py = pt(max(0.02, acc / 100.0), a)
            coords.append(f"{px:.1f},{py:.1f}")
            dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{stroke_c}" />')
        polys.append(
            f'<polygon points="{" ".join(coords)}" fill="{fill_c}" stroke="{stroke_c}" stroke-width="2.2" />'
            + "".join(dots)
        )
        ly = 334 + idx * 18
        legends.append(
            f'<rect x="18" y="{ly - 9}" width="12" height="10" rx="2" fill="{stroke_c}" />'
            f'<text x="36" y="{ly}" fill="#e8ecf5" font-size="11">{html.escape(r["label"])} (Track B 均分 {tb["top1_acc"]:.2f}%)</text>'
        )

    return f"""
    <svg viewBox="0 0 390 380" width="100%" style="max-width:390px;display:block;margin:0 auto;">
      {''.join(grid_lines)}
      {''.join(axis_lines)}
      {''.join(polys)}
      {''.join(legends)}
    </svg>
    """


def generate_error_html(
    out_html: Path,
    results: list[dict[str, Any]],
    val_rel_from_html: str,
    tb_rel_from_html: str,
    clean_rel_from_html: str,
    title: str,
) -> Path:
    """生成严格防社死的纯人头图文错题本 HTML（含 Track A 分组战报与 Track B 五维破坏雷达）。"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    primary = results[0]
    peers = results[1:]
    peer_err_maps: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for p in peers:
        emap = {e["sample_id"]: e for e in p["eval"]["errors"]}
        peer_err_maps.append((p["label"], emap))

    generated_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

    # 1. 模型对比卡片
    scorecard_html: list[str] = []
    for r in results:
        ev = r["eval"]
        tb = r.get("track_b")
        top1_cls = "good" if ev["top1_acc"] >= 95.0 else ("mid" if ev["top1_acc"] >= 80.0 else "bad")
        top5_cls = "good" if ev["top5_recall"] >= 99.0 else ("mid" if ev["top5_recall"] >= 90.0 else "bad")
        fpr_cls = "good" if ev["fpr_at_tpr95"] < 2.0 else "bad"
        lat_cls = "good" if r["latency_ms"] < 50.0 else "bad"

        tb_kpis = ""
        if tb:
            tb_cls = "good" if tb["top1_acc"] >= 85.0 else ("mid" if tb["top1_acc"] >= 65.0 else "bad")
            worst_dim = min(
                tb["corruption_stats"].items(),
                key=lambda kv: kv[1]["top1_acc"],
            )
            w_name = CORRUPTION_LABELS.get(worst_dim[0], worst_dim[0]).split(" ")[0]
            tb_kpis = f"""
            <div class="kpi {tb_cls}"><div class="kpi-lbl">Track B 五维压测 Top-1 / Top-5</div><div class="kpi-val">{tb['top1_acc']:.2f}% / {tb['top5_recall']:.2f}%</div><div class="kpi-sub">{tb['top1_hits']}/{tb['total']} (锚点基线 {tb['anchor_top1_acc']:.1f}%)</div></div>
            <div class="kpi"><div class="kpi-lbl">Track B 最痛短板维度</div><div class="kpi-val" style="font-size:18px;color:var(--amber)">{html.escape(w_name)} {worst_dim[1]['top1_acc']:.1f}%</div><div class="kpi-sub">相对锚点掉点 {worst_dim[1]['delta_top1_vs_anchor']:+.1f}% ({worst_dim[1]['broken_from_ok']} 题被击穿)</div></div>
            """

        scorecard_html.append(
            f"""
            <div class="model-card">
              <div class="model-head">
                <div>
                  <h3>{html.escape(r['label'])}</h3>
                  <span class="sub">{html.escape(r['exp_id'])} ｜ 底库 {r['gallery_teachers']} 人 / {r['gallery_images']} 张 ｜ 模式 {html.escape(r['gallery_mode'])} ｜ TTA={r['tta']}</span>
                </div>
                <span class="badge-lat {lat_cls}">单图 {r['latency_ms']:.2f} ms</span>
              </div>
              <div class="kpi-grid">
                <div class="kpi {top1_cls}"><div class="kpi-lbl">Track A Top-1 准确率 (目标 ≥95%)</div><div class="kpi-val">{ev['top1_acc']:.2f}%</div><div class="kpi-sub">{ev['top1_hits']}/{ev['pos_total']}</div></div>
                <div class="kpi {top5_cls}"><div class="kpi-lbl">Track A Top-5 召回率 (目标 ≥99%)</div><div class="kpi-val">{ev['top5_recall']:.2f}%</div><div class="kpi-sub">{ev['top5_hits']}/{ev['pos_total']}</div></div>
                <div class="kpi {fpr_cls}"><div class="kpi-lbl">未知误识率@TPR95 (目标 &lt;2%)</div><div class="kpi-val">{ev['fpr_at_tpr95']:.2f}%</div><div class="kpi-sub">阈值 τ={ev['tau_at_tpr95']:.3f} ｜ AUROC={ev['auroc']:.4f}</div></div>
                <div class="kpi"><div class="kpi-lbl">零误识已知召回 (FPR&lt;2%)</div><div class="kpi-val">{ev['tpr_at_fpr_lt2']:.2f}%</div><div class="kpi-sub">τ≥{ev['tau_lt2']:.3f} ｜ 未知最高分 {ev['max_unk_sim']:.3f}</div></div>
                {tb_kpis}
              </div>
            </div>
            """
        )

    model_headers = "".join(f"<th>{html.escape(r['label'])}</th>" for r in results)

    # 1.5 Track A 四大高危分组战报
    group_rows: list[str] = []
    for grp in GROUP_ORDER:
        cnt = primary["eval"]["group_stats"].get(grp, {}).get("total", 0)
        if cnt == 0:
            continue
        cells = []
        for r in results:
            gst = r["eval"]["group_stats"].get(grp, {"total": 0, "top1": 0, "top5": 0, "top1_acc": 0.0, "top5_recall": 0.0, "mean_gt_sim": 0.0})
            cells.append(
                f"<td><b>{gst['top1_acc']:.2f}%</b> ({gst['top1']}/{gst['total']}) ｜ Top-5 {gst['top5_recall']:.2f}% ｜ 均分 {gst['mean_gt_sim']:.3f}</td>"
            )
        group_rows.append(
            f"<tr><td><strong>{html.escape(GROUP_LABELS.get(grp, grp))}</strong></td><td>{cnt}</td>{''.join(cells)}</tr>"
        )

    # 1.8 Track B 五维破坏雷达面板
    track_b_panel = ""
    track_b_err_panel = ""
    if primary.get("track_b"):
        radar_svg = build_track_b_radar_svg(results)
        tb_rows: list[str] = []
        for corr in CORRUPTION_ORDER:
            cnt = primary["track_b"]["corruption_stats"].get(corr, {}).get("total", 0)
            if cnt == 0:
                continue
            cells = []
            for r in results:
                cst = r["track_b"]["corruption_stats"].get(corr, {})
                cells.append(
                    f"<td><b>{cst.get('top1_acc', 0.0):.1f}%</b> ({cst.get('top1', 0)}/{cst.get('total', 0)}) ｜ "
                    f"Top-5 {cst.get('top5_recall', 0.0):.1f}% ｜ "
                    f"<span class='muted'>Δ{cst.get('delta_top1_vs_anchor', 0.0):+.1f}% / 击穿{cst.get('broken_from_ok', 0)}</span></td>"
                )
            tb_rows.append(
                f"<tr><td><strong>{html.escape(CORRUPTION_LABELS.get(corr, corr))}</strong></td><td>{cnt}</td>{''.join(cells)}</tr>"
            )

        track_b_panel = f"""
        <div class="panel">
          <h2>Track B 五维人工破坏鲁棒性雷达（100 张分层锚点 × 5 维 = 500 张压测）</h2>
          <div class="radar-layout">
            <div class="radar-box">{radar_svg}</div>
            <div class="radar-table">
              <table>
                <thead><tr><th>破坏维度</th><th>题数</th>{model_headers}</tr></thead>
                <tbody>{''.join(tb_rows)}</tbody>
              </table>
              <p class="muted" style="margin-top:10px;">注：Δ 为该维度 Top-1 相对这 100 张锚点原图在 Track A 上 Top-1 的净衰减百分点；“击穿”指原图认对但施加强破坏后翻车的题数。</p>
            </div>
          </div>
        </div>
        """

        tb_p = primary["track_b"]
        tb_err_cards: list[str] = []
        tb_show_limit = 120
        for err in tb_p["errors"][:tb_show_limit]:
            q_src = f"{tb_rel_from_html}/{err['head_preview_rel_path']}"
            gt_src = f"{clean_rel_from_html}/{err['gt_head_rel']}"
            pred_src = f"{clean_rel_from_html}/{err['pred_head_rel']}"
            corr_label = CORRUPTION_LABELS.get(err["corruption"], err["corruption"]).split(" ")[0]
            anchor_badge = "<span class='tag-pill'>原图曾命中</span>" if err["anchor_ok"] else "<span class='tag-pill' style='opacity:0.65'>原图已错</span>"
            miss_badge = (
                "<span class='miss-badge miss5'>Top-5 漏榜</span>"
                if not err["is_top5"]
                else f"<span class='miss-badge miss1'>Top-1 失手 (#{err['gt_rank']})</span>"
            )
            s_key = f"{err['sample_id']} {err['gt_teacher']} {err['pred_teacher']} {err['corruption']} {err['group']}".lower()
            tb_err_cards.append(
                f"""
                <article class="err-card tb-card" data-corr="{html.escape(err['corruption'])}" data-broken="{int(err['anchor_ok'])}" data-search="{html.escape(s_key)}">
                  <div class="err-head">
                    <div>{miss_badge} <strong>{html.escape(err['sample_id'])}</strong></div>
                    <div class="tag-row"><span class="tag-pill">{html.escape(corr_label)}</span><span class="tag-pill">{html.escape(err['group'])}</span>{anchor_badge}</div>
                  </div>
                  <div class="trio">
                    <div class="face-col">
                      <div class="col-lbl">破坏纯人头</div>
                      <img src="{html.escape(q_src)}" loading="lazy" alt="tb_query">
                      <div class="col-meta">{html.escape(err['source_code'] or '-')}</div>
                    </div>
                    <div class="face-col gt">
                      <div class="col-lbl">正解 · #{err['gt_rank']} ({err['gt_sim']:.3f})</div>
                      <img src="{html.escape(gt_src)}" loading="lazy" alt="gt">
                      <div class="col-meta">{html.escape(err['gt_teacher'])}</div>
                    </div>
                    <div class="face-col pred">
                      <div class="col-lbl">误判 Top-1 ({err['pred_sim']:.3f})</div>
                      <img src="{html.escape(pred_src)}" loading="lazy" alt="pred">
                      <div class="col-meta">{html.escape(err['pred_teacher'])} (+{err['margin_delta']:.3f})</div>
                    </div>
                  </div>
                </article>
                """
            )
        tb_total_err = len(tb_p["errors"])
        tb_err_panel = f"""
        <div class="panel">
          <h2>Track B 破坏翻车错题抽查（{html.escape(primary['label'])} · 共 {tb_total_err} 题，展示前 {min(tb_show_limit, tb_total_err)} 题）</h2>
          <div class="toolbar">
            <input id="tbBox" type="text" placeholder="搜索老师名、维度或组别..." oninput="filterTbCards()">
            <button class="tbtn active" onclick="setTbFilter('all', this)">全部 ({min(tb_show_limit, tb_total_err)})</button>
            <button class="tbtn" onclick="setTbFilter('broken', this)">仅原图认对被击穿</button>
            <button class="tbtn" onclick="setTbFilter('occl_mask', this)">物理遮挡</button>
            <button class="tbtn" onclick="setTbFilter('text_wm', this)">文字水印</button>
            <button class="tbtn" onclick="setTbFilter('mosaic_lowres', this)">薄码低清</button>
            <button class="tbtn" onclick="setTbFilter('video_deg', this)">视频劣化</button>
            <button class="tbtn" onclick="setTbFilter('sns_filter', this)">美颜拉伸</button>
          </div>
          <div class="err-grid">{''.join(tb_err_cards) or '<p class="muted">Track B 零错题！</p>'}</div>
        </div>
        """

    # 2. 难度标签分项表
    all_tags = sorted(
        {tag for r in results for tag in r["eval"]["tag_stats"].keys()},
        key=lambda t: primary["eval"]["tag_stats"].get(t, {}).get("total", 0),
        reverse=True,
    )
    tag_rows: list[str] = []
    for tag in all_tags:
        cnt = primary["eval"]["tag_stats"].get(tag, {}).get("total", 0)
        cells = []
        for r in results:
            st = r["eval"]["tag_stats"].get(tag, {"total": 0, "top1": 0, "top5": 0})
            t1 = st["top1"] * 100.0 / max(1, st["total"])
            t5 = st["top5"] * 100.0 / max(1, st["total"])
            cells.append(f"<td><b>{t1:.1f}%</b> ({st['top1']}/{st['total']}) / Top-5 {t5:.1f}%</td>")
        tag_zh = TAG_LABELS.get(tag, tag)
        tag_rows.append(
            f"<tr><td><code>{html.escape(tag)}</code> <span class='muted'>({html.escape(tag_zh)})</span></td><td>{cnt}</td>{''.join(cells)}</tr>"
        )

    # 3. 高频丢失老师与易混淆对
    ev_p = primary["eval"]
    worst_teachers = sorted(
        ev_p["teacher_stats"].items(),
        key=lambda kv: (kv[1]["top1"] / max(1, kv[1]["total"]), -kv[1]["total"]),
    )[:12]
    worst_chips = "".join(
        f"<span class='chip'>{html.escape(t)} · {s['top1']}/{s['total']} ({s['top1']*100/max(1,s['total']):.0f}%)</span>"
        for t, s in worst_teachers
        if s["top1"] < s["total"]
    )
    conf_chips = "".join(
        f"<span class='chip chip-warn'>{html.escape(gt)} → {html.escape(pred)} ({cnt}次)</span>"
        for (gt, pred), cnt in ev_p["confusion_pairs"][:12]
    )

    # 4. Track A 错题卡片（仅使用 _heads 纯人头预览）
    err_cards: list[str] = []
    for err in ev_p["errors"]:
        q_src = f"{val_rel_from_html}/{err['head_preview_rel_path']}"
        gt_src = f"{clean_rel_from_html}/{err['gt_head_rel']}"
        pred_src = f"{clean_rel_from_html}/{err['pred_head_rel']}"
        tags_str = " ".join(err["tags"])
        grp = err.get("group", "")
        tags_pills = (
            (f"<span class='tag-pill' style='background:rgba(90,169,255,0.16);color:#9ccbff'>{html.escape(grp)}</span>" if grp else "")
            + "".join(
                f"<span class='tag-pill'>{html.escape(TAG_LABELS.get(t, t))}</span>"
                for t in err["tags"]
            )
        )
        miss_badge = (
            "<span class='miss-badge miss5'>Top-5 漏榜</span>"
            if not err["is_top5"]
            else f"<span class='miss-badge miss1'>Top-1 失手 (GT #{err['gt_rank']})</span>"
        )
        peer_notes = []
        for p_label, emap in peer_err_maps:
            if err["sample_id"] in emap:
                pe = emap[err["sample_id"]]
                peer_notes.append(f"{p_label}: 也错→{pe['pred_teacher']} (#{pe['gt_rank']})")
            else:
                peer_notes.append(f"{p_label}: 命中 Top-1")
        peer_line = " ｜ ".join(peer_notes)
        search_key = f"{err['sample_id']} {grp} {err['gt_teacher']} {err['pred_teacher']} {tags_str}".lower()
        err_cards.append(
            f"""
            <article class="err-card a-card" data-top5="{int(not err['is_top5'])}" data-group="{html.escape(grp)}" data-tags="{html.escape(tags_str)}" data-search="{html.escape(search_key)}">
              <div class="err-head">
                <div>{miss_badge} <strong>{html.escape(err['sample_id'])}</strong></div>
                <div class="tag-row">{tags_pills}</div>
              </div>
              <div class="trio">
                <div class="face-col">
                  <div class="col-lbl">考卷纯人头</div>
                  <img src="{html.escape(q_src)}" loading="lazy" alt="query">
                  <div class="col-meta">{html.escape(err['source_code'] or '-')}</div>
                </div>
                <div class="face-col gt">
                  <div class="col-lbl">正解 · #{err['gt_rank']} ({err['gt_sim']:.3f})</div>
                  <img src="{html.escape(gt_src)}" loading="lazy" alt="gt">
                  <div class="col-meta">{html.escape(err['gt_teacher'])}</div>
                </div>
                <div class="face-col pred">
                  <div class="col-lbl">误判 Top-1 ({err['pred_sim']:.3f})</div>
                  <img src="{html.escape(pred_src)}" loading="lazy" alt="pred">
                  <div class="col-meta">{html.escape(err['pred_teacher'])} (+{err['margin_delta']:.3f})</div>
                </div>
              </div>
              {f"<div class='peer-note'>{html.escape(peer_line)}</div>" if peer_line else ""}
            </article>
            """
        )

    # 5. _unknown 最高分误闯前 12 名
    unk_cards: list[str] = []
    for unk in ev_p["unknown_cases"][:12]:
        q_src = f"{val_rel_from_html}/{unk['head_preview_rel_path']}"
        pred_src = f"{clean_rel_from_html}/{unk['pred_head_rel']}"
        unk_cards.append(
            f"""
            <article class="err-card unk-card">
              <div class="err-head">
                <div><span class="miss-badge unk">_unknown 路人</span> <strong>{html.escape(unk['sample_id'])}</strong></div>
                <span class="sim-warn">最高相似度 {unk['pred_sim']:.4f}</span>
              </div>
              <div class="trio two">
                <div class="face-col">
                  <div class="col-lbl">考卷路人纯人头</div>
                  <img src="{html.escape(q_src)}" loading="lazy" alt="unknown">
                  <div class="col-meta">{html.escape(unk['source_code'] or '_unknown')}</div>
                </div>
                <div class="face-col pred">
                  <div class="col-lbl">最像底库老师</div>
                  <img src="{html.escape(pred_src)}" loading="lazy" alt="match">
                  <div class="col-meta">{html.escape(unk['pred_teacher'])} ({unk['pred_sim']:.4f})</div>
                </div>
              </div>
            </article>
            """
        )

    total_errors = len(ev_p["errors"])
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #0e1017; --card: #171b26; --border: #2a3144;
      --text: #e8ecf5; --muted: #9aa4b8; --accent: #ff7eb6;
      --green: #3ddc97; --amber: #f7b731; --red: #ff5d73; --blue: #5aa9ff;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 24px 30px; background: var(--bg); color: var(--text); font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }}
    .hero {{ background: linear-gradient(135deg, #1b2032, #25192d); border: 1px solid var(--border); border-radius: 16px; padding: 20px 24px; margin-bottom: 20px; }}
    .hero h1 {{ margin: 0 0 6px; font-size: 22px; color: #fff; }}
    .hero p {{ margin: 0; color: var(--muted); font-size: 13px; }}
    .score-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 20px; }}
    .model-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }}
    .model-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; }}
    .model-head h3 {{ margin: 0 0 4px; font-size: 18px; color: var(--accent); }}
    .model-head .sub {{ font-size: 12px; color: var(--muted); }}
    .badge-lat {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; color: #0e1017; }}
    .badge-lat.good {{ background: var(--green); }}
    .badge-lat.bad {{ background: var(--amber); }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
    .kpi {{ background: #111520; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
    .kpi.good {{ border-color: rgba(61,220,151,0.5); }}
    .kpi.mid {{ border-color: rgba(247,183,49,0.5); }}
    .kpi.bad {{ border-color: rgba(255,93,115,0.5); }}
    .kpi-lbl {{ font-size: 12px; color: var(--muted); }}
    .kpi-val {{ font-size: 22px; font-weight: 700; margin: 4px 0 2px; }}
    .kpi.good .kpi-val {{ color: var(--green); }}
    .kpi.mid .kpi-val {{ color: var(--amber); }}
    .kpi.bad .kpi-val {{ color: var(--red); }}
    .kpi-sub {{ font-size: 11px; color: var(--muted); }}
    .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 20px; margin-bottom: 20px; }}
    .panel h2 {{ margin: 0 0 12px; font-size: 17px; color: #fff; }}
    .radar-layout {{ display: grid; grid-template-columns: 380px 1fr; gap: 20px; align-items: center; }}
    @media (max-width: 960px) {{ .radar-layout {{ grid-template-columns: 1fr; }} }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; }}
    code {{ background: rgba(255,255,255,0.06); padding: 2px 6px; border-radius: 5px; font-size: 12px; }}
    .muted {{ color: var(--muted); font-size: 12px; }}
    .chip-wrap {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
    .chip {{ background: #111520; border: 1px solid var(--border); border-radius: 999px; padding: 4px 10px; font-size: 12px; }}
    .chip-warn {{ border-color: rgba(255,93,115,0.45); color: #ffb3be; }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center; }}
    .toolbar input {{ background: #111520; border: 1px solid var(--border); color: var(--text); border-radius: 8px; padding: 7px 12px; width: 260px; font-size: 13px; }}
    .fbtn, .tbtn {{ background: #111520; border: 1px solid var(--border); color: var(--text); border-radius: 8px; padding: 6px 12px; font-size: 12px; cursor: pointer; }}
    .fbtn.active, .tbtn.active {{ border-color: var(--accent); color: var(--accent); }}
    .err-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; }}
    .err-card {{ background: #111520; border: 1px solid var(--border); border-radius: 12px; padding: 12px; }}
    .err-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; font-size: 13px; }}
    .miss-badge {{ padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 700; color: #0e1017; margin-right: 4px; }}
    .miss1 {{ background: var(--amber); }}
    .miss5 {{ background: var(--red); color: #fff; }}
    .unk {{ background: var(--blue); }}
    .sim-warn {{ color: var(--amber); font-size: 12px; font-weight: 700; }}
    .tag-row {{ display: flex; flex-wrap: wrap; gap: 4px; }}
    .tag-pill {{ background: rgba(255,126,182,0.14); color: #ffadd2; border-radius: 4px; padding: 1px 6px; font-size: 11px; }}
    .trio {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}
    .trio.two {{ grid-template-columns: repeat(2, 1fr); }}
    .face-col {{ background: #171b26; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; text-align: center; }}
    .face-col.gt {{ border-color: rgba(61,220,151,0.5); }}
    .face-col.pred {{ border-color: rgba(255,93,115,0.5); }}
    .face-col img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; }}
    .col-lbl {{ font-size: 11px; color: var(--muted); padding: 4px 6px; background: rgba(255,255,255,0.03); }}
    .col-meta {{ font-size: 11px; padding: 5px 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .peer-note {{ margin-top: 8px; font-size: 11px; color: var(--muted); border-top: 1px dashed var(--border); padding-top: 6px; }}
  </style>
</head>
<body>
  <div class="hero">
    <h1>{html.escape(title)}</h1>
    <p>生成时间：{generated_at} ｜ 严格遵循防社死红线：全程仅展示纯人头 256×256 预览，绝不出现原片整帧或敏感背景。</p>
  </div>

  <div class="score-grid">{''.join(scorecard_html)}</div>

  <div class="panel">
    <h2>Track A 四大高危分组战报</h2>
    <table>
      <thead><tr><th>高危分组</th><th>题数</th>{model_headers}</tr></thead>
      <tbody>{''.join(group_rows)}</tbody>
    </table>
  </div>

  {track_b_panel}

  <div class="panel">
    <h2>Track A 难度标签拆解（基于《地狱考卷》标签）</h2>
    <table>
      <thead><tr><th>标签</th><th>题数</th>{model_headers}</tr></thead>
      <tbody>{''.join(tag_rows)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>主测模型（{html.escape(primary['label'])}）短板老师 &amp; 高频混淆对</h2>
    <div class="chip-wrap">{worst_chips or '<span class="muted">全员 Top-1 满分</span>'}</div>
    <div class="chip-wrap">{conf_chips or '<span class="muted">无混淆错题</span>'}</div>
  </div>

  <div class="panel">
    <h2>Track A 错题明细（{html.escape(primary['label'])} · 共 {total_errors} 题）</h2>
    <div class="toolbar">
      <input id="qBox" type="text" placeholder="搜索老师名、番号或标签..." oninput="filterCards()">
      <button class="fbtn active" onclick="setFilter('all', this)">全部错题 ({total_errors})</button>
      <button class="fbtn" onclick="setFilter('top5miss', this)">Top-5 也漏</button>
      <button class="fbtn" onclick="setFilter('grp:lookalike', this)">高危撞脸</button>
      <button class="fbtn" onclick="setFilter('grp:cross_era', this)">跨年代</button>
      <button class="fbtn" onclick="setFilter('grp:low_shot', this)">少图冷门</button>
      <button class="fbtn" onclick="setFilter('grp:hard_video', this)">视频极限</button>
      <button class="fbtn" onclick="setFilter('blur_hard', this)">重度模糊</button>
      <button class="fbtn" onclick="setFilter('side_face', this)">大侧脸</button>
    </div>
    <div class="err-grid">{''.join(err_cards) or '<p class="muted">零错题！</p>'}</div>
  </div>

  {track_b_err_panel}

  <div class="panel">
    <h2>_unknown 路人负样本高分误闯预警（Top-12）</h2>
    <div class="err-grid">{''.join(unk_cards)}</div>
  </div>

  <script>
    let mode = 'all';
    function setFilter(m, btn) {{
      mode = m;
      document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      filterCards();
    }}
    function filterCards() {{
      const q = (document.getElementById('qBox').value || '').trim().toLowerCase();
      document.querySelectorAll('.err-grid .a-card').forEach(el => {{
        const s = el.dataset.search || '';
        const tags = el.dataset.tags || '';
        const grp = el.dataset.group || '';
        const top5 = el.dataset.top5 === '1';
        let ok = !q || s.includes(q);
        if (ok && mode === 'top5miss') ok = top5;
        else if (ok && mode.startsWith('grp:')) ok = (grp === mode.slice(4));
        else if (ok && mode !== 'all') ok = tags.includes(mode);
        el.style.display = ok ? '' : 'none';
      }});
    }}

    let tbMode = 'all';
    function setTbFilter(m, btn) {{
      tbMode = m;
      document.querySelectorAll('.tbtn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      filterTbCards();
    }}
    function filterTbCards() {{
      const box = document.getElementById('tbBox');
      const q = box ? (box.value || '').trim().toLowerCase() : '';
      document.querySelectorAll('.err-grid .tb-card').forEach(el => {{
        const s = el.dataset.search || '';
        const corr = el.dataset.corr || '';
        const broken = el.dataset.broken === '1';
        let ok = !q || s.includes(q);
        if (ok && tbMode === 'broken') ok = broken;
        else if (ok && tbMode !== 'all') ok = (corr === tbMode);
        el.style.display = ok ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3/4 通用评测与纯人头错题本生成")
    parser.add_argument(
        "--models",
        type=str,
        default="adaface_ir101,glintr100",
        help="模型别名或权重路径（逗号分隔；配合 --ensemble 可加 :weight 权重）",
    )
    parser.add_argument("--ensemble", action="store_true", help="将 --models 中的模型按权重加权融合评测")
    parser.add_argument("--round", type=str, default="Round 0", help="记录到 log.csv 的轮次名称")
    parser.add_argument("--exp-prefix", type=str, default="R0", help="自动生成 exp_id 的前缀")
    parser.add_argument("--gallery-mode", type=str, default="mean", help="底库聚合模式: mean / max / topk:3 / kmeans:3")
    parser.add_argument("--tta", action="store_true", help="开启水平翻转 TTA 特征融合")
    parser.add_argument("--batch-size", type=int, default=128, help="批推理大小")
    parser.add_argument("--limit-teachers", type=int, default=None, help="仅调试少量老师（默认全量 554 位）")
    parser.add_argument("--no-cache", action="store_true", help="禁用底库/考卷特征缓存")
    parser.add_argument("--no-log", action="store_true", help="仅跑评测不写 experiments/log.csv")
    parser.add_argument("--track-b-dir", type=str, default="data/val_hell_test_track_b", help="Track B 五维破坏考卷目录")
    parser.add_argument("--gallery-dir", type=str, default="", help="可选：覆盖默认底库目录（如 data/v2_main_clean）")
    parser.add_argument("--skip-track-b", action="store_true", help="跳过 Track B 评测")
    parser.add_argument("--out-html", type=str, default="", help="错题本输出路径（默认自动生成）")
    parser.add_argument("--out-summary", type=str, default="", help="机器可读 JSON 汇总路径（默认自动生成）")
    parser.add_argument("--title", type=str, default="", help="错题本标题")
    args = parser.parse_args()

    cfg = p1_common.load_project_config()
    clean_root = (
        (Path(args.gallery_dir) if Path(args.gallery_dir).is_absolute() else WORKSPACE / args.gallery_dir)
        if args.gallery_dir
        else WORKSPACE / cfg["paths"]["raw_faces_clean_dir"]
    )
    gallery_cache_prefix = f"gallery_{clean_root.name}_" if args.gallery_dir else "gallery_"
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    tb_root = WORKSPACE / args.track_b_dir
    log_csv = WORKSPACE / cfg["paths"]["experiments_log"]
    reports_dir = WORKSPACE / cfg["paths"]["reports_dir"]
    cache_dir = None if args.no_cache else (WORKSPACE / "experiments" / "cache")

    manifest = json.loads((val_root / "val_manifest.json").read_text(encoding="utf-8"))
    val_samples = manifest["samples"]
    val_paths = [val_root / s["rel_path"] for s in val_samples]

    tb_samples: list[dict[str, Any]] = []
    tb_paths: list[Path] = []
    tb_manifest_path = tb_root / "track_b_manifest.json"
    if not args.skip_track_b and tb_manifest_path.exists():
        tb_manifest = json.loads(tb_manifest_path.read_text(encoding="utf-8"))
        tb_samples = tb_manifest["samples"]
        tb_paths = [tb_root / s["rel_path"] for s in tb_samples]

    teachers, gallery_paths, owner_indices = load_gallery_items(clean_root, args.limit_teachers)
    print(f"底库就绪: {len(teachers)} 位老师 / {len(gallery_paths)} 张 112x112 净图")
    print(f"Track A 考卷就绪: {len(val_samples)} 张 (正样本 {manifest['stats']['positive_samples']} + 未知 {manifest['stats']['unknown_samples']})")
    if tb_samples:
        print(f"Track B 压测就绪: {len(tb_samples)} 张 (五维人工破坏)")

    specs = [resolve_model_spec(s, cfg) for s in args.models.split(",") if s.strip()]
    if not specs:
        raise ValueError("请至少指定一个有效模型")

    per_model_data: list[dict[str, Any]] = []
    for name, path, weight in specs:
        print("=" * 64)
        print(f"加载模型: {name} -> {path} (weight={weight})")
        embedder = FaceEmbedder(name=name, model_path=path, batch_size=args.batch_size)
        tag = f"{name}_{path.stem}"
        g_cache = (cache_dir / f"{gallery_cache_prefix}{tag}_tta{int(args.tta)}.npy") if (cache_dir and args.limit_teachers is None) else None
        q_cache = (cache_dir / f"val_{tag}_tta{int(args.tta)}.npy") if cache_dir else None
        tb_cache = (cache_dir / f"val_trackb_{tag}_tta{int(args.tta)}.npy") if (cache_dir and tb_paths) else None

        g_feats = extract_or_load_cached(embedder, gallery_paths, g_cache, tta=args.tta, desc="底库提特征")
        q_feats = extract_or_load_cached(embedder, val_paths, q_cache, tta=args.tta, desc="Track A 提特征")
        lat_ms = embedder.benchmark_single_image_ms(val_paths, tta=args.tta)
        score_mat, best_img_mat = compute_teacher_scores(
            g_feats, q_feats, owner_indices, len(teachers), gallery_mode=args.gallery_mode
        )

        score_mat_b = None
        best_img_mat_b = None
        if tb_paths:
            tb_feats = extract_or_load_cached(embedder, tb_paths, tb_cache, tta=args.tta, desc="Track B 提特征")
            score_mat_b, best_img_mat_b = compute_teacher_scores(
                g_feats, tb_feats, owner_indices, len(teachers), gallery_mode=args.gallery_mode
            )

        per_model_data.append(
            {
                "name": name,
                "path": path,
                "weight": weight,
                "latency_ms": lat_ms,
                "score_mat": score_mat,
                "best_img_mat": best_img_mat,
                "score_mat_b": score_mat_b,
                "best_img_mat_b": best_img_mat_b,
            }
        )

    results: list[dict[str, Any]] = []
    if args.ensemble and len(per_model_data) > 1:
        w_sum = sum(m["weight"] for m in per_model_data)
        fused_scores = np.zeros_like(per_model_data[0]["score_mat"])
        fused_scores_b = np.zeros_like(per_model_data[0]["score_mat_b"]) if tb_paths else None
        total_lat = 0.0
        parts = []
        for m in per_model_data:
            w_norm = m["weight"] / w_sum
            fused_scores += w_norm * m["score_mat"]
            if fused_scores_b is not None and m["score_mat_b"] is not None:
                fused_scores_b += w_norm * m["score_mat_b"]
            total_lat += m["latency_ms"]
            parts.append(f"{m['name']}*{w_norm:.2f}")
        label = " + ".join(parts)
        exp_id = f"{args.exp_prefix}_ensemble_{'_'.join(m['name'] for m in per_model_data)}"
        ev = evaluate_score_matrix(
            fused_scores, teachers, val_samples, per_model_data[0]["best_img_mat"], gallery_paths, clean_root
        )
        tb_ev = (
            evaluate_track_b(
                fused_scores_b,
                teachers,
                tb_samples,
                per_model_data[0]["best_img_mat_b"],
                gallery_paths,
                clean_root,
                ev["per_sample_hit"],
            )
            if fused_scores_b is not None
            else None
        )
        results.append(
            {
                "exp_id": exp_id,
                "label": label,
                "model_col": label,
                "gallery_teachers": len(teachers),
                "gallery_images": len(gallery_paths),
                "gallery_mode": args.gallery_mode,
                "tta": args.tta,
                "latency_ms": round(total_lat, 2),
                "eval": ev,
                "track_b": tb_ev,
            }
        )
    else:
        for m in per_model_data:
            ev = evaluate_score_matrix(
                m["score_mat"], teachers, val_samples, m["best_img_mat"], gallery_paths, clean_root
            )
            tb_ev = (
                evaluate_track_b(
                    m["score_mat_b"],
                    teachers,
                    tb_samples,
                    m["best_img_mat_b"],
                    gallery_paths,
                    clean_root,
                    ev["per_sample_hit"],
                )
                if m["score_mat_b"] is not None
                else None
            )
            exp_id = f"{args.exp_prefix}_{m['name']}"
            if args.tta:
                exp_id += "_tta"
            results.append(
                {
                    "exp_id": exp_id,
                    "label": m["name"],
                    "model_col": m["name"],
                    "gallery_teachers": len(teachers),
                    "gallery_images": len(gallery_paths),
                    "gallery_mode": args.gallery_mode,
                    "tta": args.tta,
                    "latency_ms": m["latency_ms"],
                    "eval": ev,
                    "track_b": tb_ev,
                }
            )

    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    log_rows: list[dict[str, Any]] = []
    for r in results:
        ev = r["eval"]
        tb = r.get("track_b")
        print("-" * 64)
        print(
            f"[{r['exp_id']}] Track A Top-1={ev['top1_acc']:.2f}% ({ev['top1_hits']}/{ev['pos_total']}) | "
            f"Top-5={ev['top5_recall']:.2f}% ({ev['top5_hits']}/{ev['pos_total']}) | "
            f"FPR@TPR95={ev['fpr_at_tpr95']:.2f}% (τ={ev['tau_at_tpr95']:.3f}) | "
            f"TPR@FPR<2%={ev['tpr_at_fpr_lt2']:.2f}% | AUROC={ev['auroc']:.4f} | "
            f"Latency={r['latency_ms']:.2f} ms/img"
        )
        grp_brief = " ".join(
            f"{g}={ev['group_stats'][g]['top1_acc']:.1f}%"
            for g in GROUP_ORDER
            if g in ev["group_stats"]
        )
        print(f"  Track A 分组 Top-1: {grp_brief}")
        tb_brief = ""
        if tb:
            tb_brief = " ".join(
                f"{c}={tb['corruption_stats'][c]['top1_acc']:.1f}%"
                for c in CORRUPTION_ORDER
                if c in tb["corruption_stats"]
            )
            print(
                f"  Track B 综合: Top-1={tb['top1_acc']:.2f}% ({tb['top1_hits']}/{tb['total']}) | "
                f"Top-5={tb['top5_recall']:.2f}% | 锚点原图={tb['anchor_top1_acc']:.2f}%"
            )
            print(f"  Track B 五维 Top-1: {tb_brief}")

        is_r0 = args.round.lower().startswith("round 0")
        notes_parts = [
            f"mode={args.gallery_mode}",
            f"tta={args.tta}",
            f"AUROC={ev['auroc']:.4f}",
            f"TPR@FPR<2%={ev['tpr_at_fpr_lt2']:.2f}%(tau={ev['tau_lt2']:.3f})",
            f"lat={r['latency_ms']:.2f}ms",
            f"groups[{grp_brief}]",
        ]
        if tb_brief:
            notes_parts.append(f"trackB[{tb_brief}]")

        log_rows.append(
            {
                "exp_id": r["exp_id"],
                "round": args.round,
                "model": r["model_col"],
                "loss_type": "pretrained" if is_r0 else "finetuned",
                "subcenter_k": "-",
                "margin": "-",
                "backbone_lr": "-",
                "unfreeze_stage": "-",
                "aug_level": "-",
                "sampler": "-",
                "top1_acc": f"{ev['top1_acc']:.2f}",
                "top5_recall": f"{ev['top5_recall']:.2f}",
                "unknown_fpr": f"{ev['fpr_at_tpr95']:.2f}",
                "track_b_top1": f"{tb['top1_acc']:.2f}" if tb else "-",
                "track_b_top5": f"{tb['top5_recall']:.2f}" if tb else "-",
                "notes": "; ".join(notes_parts),
                "timestamp": now_str,
            }
        )

    if not args.no_log and args.limit_teachers is None:
        upsert_experiment_log(log_csv, log_rows)
        print(f"已更新实验台账: {log_csv}")

    if args.out_html:
        out_html = Path(args.out_html)
        if not out_html.is_absolute():
            out_html = WORKSPACE / out_html
    else:
        default_name = "baseline_v2_errors.html" if args.round.lower().startswith("round 0") else f"{args.exp_prefix}_errors.html"
        out_html = reports_dir / default_name

    val_rel = os.path.relpath(val_root, out_html.parent).replace("\\", "/")
    tb_rel = os.path.relpath(tb_root, out_html.parent).replace("\\", "/")
    clean_rel = os.path.relpath(clean_root, out_html.parent).replace("\\", "/")
    title = args.title or f"Kagami4Actress · {args.round}《地狱考卷 v2》双轨纯人头错题本"
    generate_error_html(out_html, results, val_rel, tb_rel, clean_rel, title)
    print(f"纯人头错题本已生成: {out_html}")

    if args.out_summary:
        out_sum = Path(args.out_summary)
        if not out_sum.is_absolute():
            out_sum = WORKSPACE / out_sum
    else:
        sum_name = "baseline_v2_summary.json" if args.round.lower().startswith("round 0") else f"{args.exp_prefix}_summary.json"
        out_sum = reports_dir / sum_name

    summary_payload = []
    for r in results:
        ev = r["eval"]
        tb = r.get("track_b")
        summary_payload.append(
            {
                "exp_id": r["exp_id"],
                "label": r["label"],
                "latency_ms": r["latency_ms"],
                "track_a": {
                    "pos_total": ev["pos_total"],
                    "unk_total": ev["unk_total"],
                    "top1_hits": ev["top1_hits"],
                    "top5_hits": ev["top5_hits"],
                    "top1_acc": ev["top1_acc"],
                    "top5_recall": ev["top5_recall"],
                    "auroc": ev["auroc"],
                    "fpr_at_tpr95": ev["fpr_at_tpr95"],
                    "tau_at_tpr95": ev["tau_at_tpr95"],
                    "tpr_at_fpr_lt2": ev["tpr_at_fpr_lt2"],
                    "tau_lt2": ev["tau_lt2"],
                    "max_unk_sim": ev["max_unk_sim"],
                    "group_stats": ev["group_stats"],
                    "tag_stats": ev["tag_stats"],
                    "confusion_pairs": ev["confusion_pairs"][:10],
                },
                "track_b": (
                    {
                        "total": tb["total"],
                        "top1_hits": tb["top1_hits"],
                        "top5_hits": tb["top5_hits"],
                        "top1_acc": tb["top1_acc"],
                        "top5_recall": tb["top5_recall"],
                        "anchor_top1_acc": tb["anchor_top1_acc"],
                        "corruption_stats": tb["corruption_stats"],
                        "group_stats": tb["group_stats"],
                    }
                    if tb
                    else None
                ),
            }
        )
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON 汇总已保存: {out_sum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
