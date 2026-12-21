"""p5-2 增量新增 / 补图 / 移除老师入库脚本。

支持三种核心模式：
- 模式 A · 新增第 N+1 位老师：``--name-jp <日文名> --input-dir <照片目录>``；
- 模式 B · 为已有老师补图 / 刷新向量：``--teacher <folder>`` 或 ``--name-jp`` 命中
  已有 roster 行，可配合 ``--input-dir`` 追加净图；
- 模式 C · 安全移除向量（回滚）：``--remove-teacher <folder>``，仅移除 FAISS 与
  ``gallery_meta.json`` 中该老师的向量，默认保留磁盘净图与 roster 行。

重要导入铁律：在导入 ``onnxruntime`` / ``insightface`` 之前，必须先执行
``p1_common.setup_cuda_dll_dirs()`` 并提前 ``import torch``，防止 ONNXRuntime-GPU
DLL 加载失败或静默退回 CPU。增量更新只重新提取目标老师目录下的净图特征，
其余老师的旧 FAISS 向量通过 ``reconstruct_n`` 原样保留，绝不重提全库。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

# 关键避坑：必须在导入 onnxruntime / insightface 之前注册 CUDA DLL 并提前 import torch
p1_common.setup_cuda_dll_dirs()
import torch  # noqa: E402

import faiss  # noqa: E402
from insightface.utils.face_align import norm_crop  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402


def load_export_module() -> Any:
    """动态加载带数字前缀的 04_export_and_index.py（不触发其 main()）。"""
    export_path = SCRIPT_DIR / "04_export_and_index.py"
    spec = importlib.util.spec_from_file_location("export_mod_04", export_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法动态加载 04_export_and_index.py: {export_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD04 = load_export_module()

WORKSPACE = p1_common.WORKSPACE
EMBEDDING_DIM = 512
INPUT_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLEAN_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
ROSTER_COLUMNS = [
    "id",
    "name_jp",
    "aliases",
    "name_zh",
    "kana",
    "source",
    "studio_hint",
    "sample_codes",
    "notes",
]

DEFAULT_CLEAN_DIR = "data/raw_faces_clean"
DEFAULT_INDEX_DIR = "data/index"
DEFAULT_ROSTER_CSV = "data/roster.csv"
DEFAULT_VAL_MANIFEST = "data/val_hell_test/val_manifest.json"
DEFAULT_SOURCE = "手动增量入库"


# ---------------------------------------------------------------------------
# 通用路径 / 原子写入 / 图像编码辅助函数
# ---------------------------------------------------------------------------


def resolve_workspace_path(value: str | Path) -> Path:
    """将相对路径解析到项目根目录 WORKSPACE，绝对路径保持不变。"""
    p = Path(value)
    return p if p.is_absolute() else WORKSPACE / p


def rel_posix(path: Path) -> str:
    """优先返回相对 WORKSPACE 的 POSIX 路径，便于日志展示。"""
    try:
        return path.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except ValueError:
        return str(path)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """以 Unicode 安全方式原子写入二进制文件（先写同目录 .tmp 再 os.replace）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def encode_png_bytes(img_bgr: np.ndarray) -> bytes:
    """将 BGR 图像编码为 PNG 字节，供净图落盘与 SHA-256 去重共用。"""
    ok, encoded = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    return encoded.tobytes()


def encode_jpg_bytes(img_bgr: np.ndarray, quality: int = 95) -> bytes:
    """将 BGR 图像编码为高质量 JPEG 字节（用于 256x256 安全纯人头预览）。"""
    ok, encoded = cv2.imencode(
        ".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return encoded.tobytes()


def write_roster_csv_atomic(roster_path: Path, rows: list[dict[str, str]]) -> None:
    """使用 utf-8-sig 原子写回 roster.csv，严格保持原有 9 列顺序。"""
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = roster_path.with_name(roster_path.name + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=ROSTER_COLUMNS,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {col: str(row.get(col, "") or "") for col in ROSTER_COLUMNS}
                )
        os.replace(tmp_path, roster_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 扫描 / 读取元数据与模型规格
# ---------------------------------------------------------------------------


def scan_input_images(input_dir: Path) -> list[Path]:
    """递归扫描待入库照片目录中的受支持图片，按相对路径稳定排序。"""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"待入库照片目录不存在: {input_dir}")
    paths = [
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in INPUT_IMAGE_EXTS
    ]
    paths.sort(key=lambda p: p.relative_to(input_dir).as_posix())
    return paths


def scan_clean_images(teacher_dir: Path) -> list[Path]:
    """扫描单个老师净图目录下全部净图，按文件名稳定排序。"""
    if not teacher_dir.is_dir():
        return []
    return sorted(
        p
        for p in teacher_dir.iterdir()
        if p.is_file() and p.suffix.lower() in CLEAN_IMAGE_EXTS
    )


def load_val_blacklist(manifest_path: Path) -> set[str]:
    """读取考卷 manifest.json 的 SHA-256 黑名单，防止考卷图片泄露进底库。"""
    if not manifest_path.is_file():
        print(f"[防泄露] 未找到考卷 manifest，跳过黑名单校验: {manifest_path}")
        return set()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes: set[str] = set()
    for sample in manifest.get("samples", []):
        sha = str(sample.get("sha256", "") or "").strip().lower()
        if sha:
            hashes.add(sha)
    print(f"[防泄露] 已加载考卷 SHA-256 黑名单: {len(hashes)} 条 ({manifest_path})")
    return hashes


def load_gallery_meta(index_dir: Path) -> dict[str, Any]:
    """读取 data/index/gallery_meta.json。"""
    meta_path = index_dir / "gallery_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"gallery_meta.json 不存在: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise RuntimeError(f"gallery_meta.json 顶层不是对象: {meta_path}")
    if not isinstance(meta.get("vector_to_teacher"), list):
        raise RuntimeError("gallery_meta.json 缺少 vector_to_teacher 列表")
    return meta


def collect_index_models(
    meta: dict[str, Any],
    index_dir: Path,
) -> list[dict[str, Any]]:
    """解析当前底库对应的模型/索引列表；有 ensemble_config 则三模，否则单模降级。"""
    ensemble_cfg = meta.get("ensemble_config")
    raw_models = (
        ensemble_cfg.get("models")
        if isinstance(ensemble_cfg, dict)
        else None
    )
    models: list[dict[str, Any]] = []
    if isinstance(raw_models, list) and raw_models:
        for idx, raw in enumerate(raw_models):
            if not isinstance(raw, dict):
                raise RuntimeError(f"ensemble_config.models[{idx}] 格式异常")
            alias = str(raw.get("alias", f"model{idx}"))
            onnx_rel = str(raw.get("onnx_path", "") or "")
            faiss_file = str(raw.get("faiss_file", "") or "")
            if not onnx_rel or not faiss_file:
                raise RuntimeError(
                    f"ensemble_config.models[{idx}] 缺少 onnx_path/faiss_file"
                )
            models.append(
                {
                    "alias": alias,
                    "onnx_rel": onnx_rel,
                    "onnx_path": resolve_workspace_path(onnx_rel),
                    "faiss_file": faiss_file,
                    "index_path": index_dir / faiss_file,
                }
            )
    else:
        model_info = meta.get("model_info")
        if not isinstance(model_info, dict):
            raise RuntimeError("gallery_meta.json 缺少 model_info，无法降级为单模")
        onnx_rel = str(model_info.get("onnx_path", "") or "")
        if not onnx_rel:
            raise RuntimeError("gallery_meta.json 的 model_info.onnx_path 为空")
        models.append(
            {
                "alias": "single",
                "onnx_rel": onnx_rel,
                "onnx_path": resolve_workspace_path(onnx_rel),
                "faiss_file": "all_teachers.faiss",
                "index_path": index_dir / "all_teachers.faiss",
            }
        )

    for item in models:
        if not item["onnx_path"].is_file():
            raise FileNotFoundError(f"ONNX 模型不存在: {item['onnx_path']}")
        if not item["index_path"].is_file():
            raise FileNotFoundError(f"FAISS 索引不存在: {item['index_path']}")
    return models


# ---------------------------------------------------------------------------
# 人脸检测 / 裁切 / 去重 / 离群过滤
# ---------------------------------------------------------------------------


def collect_input_candidates(
    input_paths: list[Path],
    target_clean_dir: Path,
    already_aligned: bool,
    min_face_size: int,
    min_det_score: float,
    val_blacklist: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """检测并裁切输入照片，执行防泄露、尺寸/置信度过滤与 SHA-256 去重。"""
    stats = {
        "scanned": len(input_paths),
        "selected": 0,
        "no_face": 0,
        "small_face": 0,
        "low_det": 0,
        "leak": 0,
        "duplicate": 0,
        "decode_error": 0,
    }
    candidates: list[dict[str, Any]] = []
    if not input_paths:
        return candidates, stats

    existing_clean_paths = scan_clean_images(target_clean_dir)
    existing_hashes = {p1_common.sha256_file(p) for p in existing_clean_paths}
    seen_source_hashes: set[str] = set()
    seen_clean_hashes: set[str] = set()

    face_app = None
    if not already_aligned:
        print("[人脸检测] 正在加载 SCRFD (buffalo_l)...")
        face_app = p1_common.load_face_app()

    for src_path in input_paths:
        try:
            source_sha = p1_common.sha256_file(src_path)
        except OSError as exc:
            print(f"[读取] WARNING: SHA-256 计算失败，跳过 {src_path}: {exc}")
            stats["decode_error"] += 1
            continue

        if source_sha in val_blacklist:
            print(f"[防泄露] 命中考卷黑名单，已拒绝入库: {src_path}")
            stats["leak"] += 1
            continue
        if source_sha in existing_hashes or source_sha in seen_source_hashes:
            stats["duplicate"] += 1
            continue
        seen_source_hashes.add(source_sha)

        try:
            img_bgr = MOD04.imread_unicode(src_path)
        except Exception as exc:
            print(f"[读取] WARNING: 无法解码图片，跳过 {src_path}: {exc}")
            stats["decode_error"] += 1
            continue

        if already_aligned:
            h, w = img_bgr.shape[:2]
            if (h, w) != (112, 112):
                print(
                    f"[对齐图] 尺寸 {w}x{h} != 112x112，已自动 resize: {src_path}"
                )
                interp = (
                    cv2.INTER_AREA if (h > 112 or w > 112) else cv2.INTER_CUBIC
                )
                clean_img = cv2.resize(img_bgr, (112, 112), interpolation=interp)
            else:
                clean_img = img_bgr.copy()
            # 源图已是纯人脸对齐图，安全缩放拷贝为 256x256 预览
            preview_img = cv2.resize(
                clean_img, (256, 256), interpolation=cv2.INTER_CUBIC
            )
        else:
            faces = face_app.get(img_bgr) if face_app is not None else []
            if not faces:
                stats["no_face"] += 1
                continue

            img_h, img_w = img_bgr.shape[:2]
            valid_faces: list[Any] = []
            had_low_det = False
            had_small_face = False
            for face in faces:
                det_score = float(getattr(face, "det_score", 0.0) or 0.0)
                if det_score < min_det_score:
                    had_low_det = True
                    continue
                bbox = np.asarray(face.bbox, dtype=np.float32)[:4]
                x1, y1, x2, y2 = [float(v) for v in bbox]
                bw = max(0.0, min(x2, float(img_w)) - max(x1, 0.0))
                bh = max(0.0, min(y2, float(img_h)) - max(y1, 0.0))
                if min(bw, bh) < float(min_face_size):
                    had_small_face = True
                    continue
                valid_faces.append(face)

            if not valid_faces:
                if had_small_face:
                    stats["small_face"] += 1
                elif had_low_det:
                    stats["low_det"] += 1
                else:
                    stats["no_face"] += 1
                continue

            # 多人脸时优先女性脸（若 gender 属性存在），再取边界框面积最大主脸
            female_faces: list[Any] = []
            for face in valid_faces:
                gender = getattr(face, "gender", None)
                if gender is None:
                    continue
                try:
                    if int(gender) == 0:
                        female_faces.append(face)
                except (TypeError, ValueError):
                    continue
            pool = female_faces if female_faces else valid_faces

            def _bbox_area(face_obj: Any) -> float:
                box = np.asarray(face_obj.bbox, dtype=np.float32)[:4]
                return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))

            main_face = max(pool, key=_bbox_area)
            try:
                clean_img = norm_crop(img_bgr, main_face.kps, image_size=112)
            except Exception as exc:
                print(f"[裁切] WARNING: norm_crop 失败，跳过 {src_path}: {exc}")
                stats["decode_error"] += 1
                continue
            if clean_img.shape[:2] != (112, 112):
                clean_img = cv2.resize(
                    clean_img, (112, 112), interpolation=cv2.INTER_AREA
                )
            # 严格只保存安全纯人头预览，绝不保存或引用原片整帧
            preview_img = p1_common.crop_head_safe(
                img_bgr, main_face.bbox, out_size=256
            )

        try:
            clean_bytes = encode_png_bytes(clean_img)
            preview_bytes = encode_jpg_bytes(preview_img)
        except Exception as exc:
            print(f"[编码] WARNING: 图像编码失败，跳过 {src_path}: {exc}")
            stats["decode_error"] += 1
            continue

        clean_sha = hashlib.sha256(clean_bytes).hexdigest()
        if clean_sha in val_blacklist:
            print(f"[防泄露] 裁切净图命中考卷黑名单，已拒绝入库: {src_path}")
            stats["leak"] += 1
            continue
        if clean_sha in existing_hashes or clean_sha in seen_clean_hashes:
            stats["duplicate"] += 1
            continue
        seen_clean_hashes.add(clean_sha)

        candidates.append(
            {
                "source_path": src_path,
                "source_sha": source_sha,
                "clean_img": clean_img,
                "clean_bytes": clean_bytes,
                "clean_sha": clean_sha,
                "preview_bytes": preview_bytes,
            }
        )
        stats["selected"] += 1

    return candidates, stats


def extract_bgr_features(
    embedder: Any,
    imgs: list[np.ndarray],
    batch_size: int = 64,
    tta: bool = False,
) -> np.ndarray:
    """对内存中的 BGR 图像批量提特征（与 04 口径一致，支持 TTA）。"""
    total = len(imgs)
    if total == 0:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    batch_size = max(1, int(batch_size))
    all_feats: list[np.ndarray] = []
    for start in range(0, total, batch_size):
        chunk = imgs[start : start + batch_size]
        emb = MOD04.l2_normalize(
            embedder.forward_nchw(MOD04.preprocess_bgr_batch(chunk)), axis=1
        )
        if tta:
            flips = [cv2.flip(im, 1) for im in chunk]
            emb_flip = MOD04.l2_normalize(
                embedder.forward_nchw(MOD04.preprocess_bgr_batch(flips)), axis=1
            )
            emb = MOD04.l2_normalize(emb + emb_flip, axis=1)
        all_feats.append(emb.astype(np.float32, copy=False))
    return np.vstack(all_feats).astype(np.float32, copy=False)


def cluster_teacher_features(feats: np.ndarray) -> np.ndarray:
    """按 kmeans:3 口径聚类并 L2 归一化（n<=3 保留全部向量）。"""
    t_feats = np.ascontiguousarray(feats, dtype=np.float32)
    n = t_feats.shape[0]
    if n == 0:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    if n <= 3:
        centers = t_feats.copy()
    else:
        km = KMeans(n_clusters=3, n_init=5, random_state=42)
        km.fit(t_feats)
        centers = MOD04.l2_normalize(km.cluster_centers_, axis=1).astype(np.float32)
    return np.ascontiguousarray(centers, dtype=np.float32)


def filter_outlier_candidates(
    candidates: list[dict[str, Any]],
    old_paths: list[Path],
    main_embedder: Any,
    batch_size: int,
    outlier_threshold: float,
    no_cluster_filter: bool,
) -> list[dict[str, Any]]:
    """当新增候选 >= 4 且未禁用过滤时，用 05a 特征剔除明显离群脸。"""
    if no_cluster_filter:
        print("[离群过滤] 已通过 --no-cluster-filter 禁用")
        return candidates
    if len(candidates) < 4:
        print(
            f"[离群过滤] 候选数 {len(candidates)} < 4，跳过离群抓串过滤"
        )
        return candidates

    cand_feats = extract_bgr_features(
        main_embedder,
        [item["clean_img"] for item in candidates],
        batch_size=batch_size,
        tta=False,
    )
    if old_paths:
        old_feats = main_embedder.extract_paths(
            old_paths,
            batch_size=batch_size,
            tta=False,
            desc="离群过滤老图",
        )
        center = MOD04.l2_normalize(old_feats.mean(axis=0), axis=-1)
        center_desc = f"已有老图均值({len(old_paths)}张)"
    else:
        # 两两余弦相似度之和最高的样本作为稳健粗中心
        sim_matrix = cand_feats @ cand_feats.T
        medoid_idx = int(np.argmax(sim_matrix.sum(axis=1)))
        center = cand_feats[medoid_idx]
        center_desc = f"批次内两两相似度之和最高样本(idx={medoid_idx})"

    sims = cand_feats @ center
    keep_mask = sims >= float(outlier_threshold)
    kept = [item for item, keep in zip(candidates, keep_mask) if bool(keep)]
    removed_count = len(candidates) - len(kept)
    print(
        f"[离群过滤] 中心={center_desc} | 阈值={outlier_threshold} | "
        f"保留={len(kept)} | 剔除={removed_count}"
    )
    for item, sim, keep in zip(candidates, sims, keep_mask):
        if not bool(keep):
            print(
                f"[离群过滤] 剔除离群脸: {item['source_path']} "
                f"(cos={float(sim):.4f} < {outlier_threshold})"
            )
    return kept


# ---------------------------------------------------------------------------
# 毫秒级精准增量更新 FAISS + gallery_meta.json
# ---------------------------------------------------------------------------


def update_indices_incremental(
    target_folder: str,
    clean_root: Path,
    index_dir: Path,
    meta: dict[str, Any],
    index_models: list[dict[str, Any]],
    roster_rows: list[dict[str, str]],
    teacher_row: dict[str, str] | None,
    batch_size: int = 64,
    remove: bool = False,
) -> dict[str, Any]:
    """仅重算目标老师向量，其余老师旧向量从旧索引原样保留并原子重建索引。"""
    meta_path = index_dir / "gallery_meta.json"
    old_vec_meta = list(meta.get("vector_to_teacher", []))
    if not isinstance(old_vec_meta, list):
        raise RuntimeError("gallery_meta.json 的 vector_to_teacher 不是列表")

    target_clean_dir = clean_root / target_folder
    target_paths = [] if remove else scan_clean_images(target_clean_dir)
    if not remove and not target_paths:
        raise RuntimeError(f"目标老师净图目录为空，无法计算向量: {target_clean_dir}")

    kept_mask = np.asarray(
        [
            str(entry.get("teacher_folder", "")) != target_folder
            for entry in old_vec_meta
        ],
        dtype=bool,
    )
    kept_entries = [
        dict(entry)
        for entry, keep in zip(old_vec_meta, kept_mask)
        if bool(keep)
    ]

    main_model_idx = next(
        (i for i, m in enumerate(index_models) if m["alias"] == "05a"),
        0,
    )
    old_total = len(old_vec_meta)
    pending_indices: list[tuple[Path, Any]] = []
    preview_heads_new: list[str] = []
    center_counts: list[int] = []

    for model_idx, model in enumerate(index_models):
        alias = str(model["alias"])
        index_path = Path(model["index_path"])
        onnx_path = Path(model["onnx_path"])
        old_index = MOD04.safe_read_faiss_index(index_path)
        if int(old_index.ntotal) != old_total:
            raise RuntimeError(
                f"模型 {alias} 旧索引 ntotal={old_index.ntotal} 与 "
                f"vector_to_teacher 记录数 {old_total} 不一致"
            )

        if old_total > 0:
            old_vecs = np.asarray(
                old_index.reconstruct_n(0, int(old_index.ntotal)), dtype=np.float32
            )
            if old_vecs.ndim != 2 or old_vecs.shape[1] != EMBEDDING_DIM:
                raise RuntimeError(f"模型 {alias} 旧索引向量维度异常: {old_vecs.shape}")
        else:
            old_vecs = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        kept_vecs = (
            np.ascontiguousarray(old_vecs[kept_mask], dtype=np.float32)
            if old_vecs.shape[0] > 0
            else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        )

        if remove:
            new_centers = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        else:
            embedder = MOD04.OnnxEmbedder(name=alias, onnx_path=onnx_path)
            try:
                feats = embedder.extract_paths(
                    target_paths,
                    batch_size=batch_size,
                    tta=True,
                    desc=f"增量提特征[{alias}]",
                )
            finally:
                del embedder
            new_centers = cluster_teacher_features(feats)
            center_counts.append(int(new_centers.shape[0]))
            if model_idx == main_model_idx:
                preview_heads_new = []
                for c_idx in range(new_centers.shape[0]):
                    sims = feats @ new_centers[c_idx]
                    best_local = int(np.argmax(sims))
                    preview_heads_new.append(
                        MOD04.safe_head_preview_rel(
                            clean_root, target_folder, target_paths[best_local]
                        )
                    )

        parts: list[np.ndarray] = []
        if kept_vecs.shape[0] > 0:
            parts.append(kept_vecs)
        if new_centers.shape[0] > 0:
            parts.append(new_centers)
        combined = (
            np.ascontiguousarray(np.vstack(parts).astype(np.float32))
            if parts
            else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        )

        expected_rows = len(kept_entries) + int(new_centers.shape[0])
        if combined.shape[0] != expected_rows:
            raise RuntimeError(
                f"模型 {alias} 重建向量行数异常: combined={combined.shape[0]}, "
                f"expected={expected_rows}"
            )

        new_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        if combined.shape[0] > 0:
            new_index.add(combined)
        if int(new_index.ntotal) != expected_rows:
            raise RuntimeError(f"模型 {alias} 新索引 ntotal 校验失败")
        pending_indices.append((index_path, new_index))

    if not remove:
        if not center_counts or len(set(center_counts)) != 1:
            raise RuntimeError(
                f"各模型聚类中心数不一致: {center_counts}"
            )
        new_center_count = int(center_counts[0])
        if len(preview_heads_new) != new_center_count:
            raise RuntimeError(
                f"主模型预览人头数 {len(preview_heads_new)} 与中心数 "
                f"{new_center_count} 不一致"
            )
    else:
        new_center_count = 0

    # 重建同步的 vector_to_teacher：保留其他老师旧条目，目标老师新中心追加到末尾
    rebuilt_entries: list[dict[str, Any]] = []
    for entry in kept_entries:
        rebuilt_entries.append(
            {
                "vector_id": 0,
                "teacher_folder": str(entry.get("teacher_folder", "")),
                "center_idx": int(entry.get("center_idx", 0)),
                "preview_head_rel": str(entry.get("preview_head_rel", "") or ""),
            }
        )
    if not remove:
        for c_idx in range(new_center_count):
            rebuilt_entries.append(
                {
                    "vector_id": 0,
                    "teacher_folder": target_folder,
                    "center_idx": int(c_idx),
                    "preview_head_rel": preview_heads_new[c_idx],
                }
            )

    new_vec_to_teacher: list[dict[str, Any]] = []
    folder_vec_ids: dict[str, list[int]] = defaultdict(list)
    for new_vid, entry in enumerate(rebuilt_entries):
        entry["vector_id"] = new_vid
        new_vec_to_teacher.append(entry)
        folder_vec_ids[str(entry["teacher_folder"])].append(new_vid)

    # 更新 teachers 元数据并同步所有老师 vector_ids
    teachers = [dict(t) for t in list(meta.get("teachers", []))]
    teacher_entry = next(
        (t for t in teachers if str(t.get("folder", "")) == target_folder),
        None,
    )
    if teacher_entry is None:
        row = teacher_row or {}
        if not row:
            prefix, _, tail = target_folder.partition("_")
            row = {
                "id": prefix if prefix.isdigit() else "",
                "name_jp": tail if tail else target_folder,
                "name_zh": "",
                "aliases": "",
                "kana": "",
            }
        teacher_entry = {
            "id": str(row.get("id", "")).strip(),
            "folder": target_folder,
            "name_jp": str(row.get("name_jp", "") or ""),
            "name_zh": str(row.get("name_zh", "") or ""),
            "aliases": str(row.get("aliases", "") or ""),
            "kana": str(row.get("kana", "") or ""),
            "has_images": False,
            "image_count": 0,
            "center_count": 0,
            "preview_heads": [],
            "vector_ids": [],
        }
        teachers.append(teacher_entry)

    for entry in teachers:
        folder = str(entry.get("folder", ""))
        if folder == target_folder:
            if remove:
                entry["has_images"] = False
                entry["image_count"] = 0
                entry["center_count"] = 0
                entry["preview_heads"] = []
                entry["vector_ids"] = []
            else:
                entry["has_images"] = True
                entry["image_count"] = int(len(target_paths))
                entry["center_count"] = int(new_center_count)
                entry["preview_heads"] = list(preview_heads_new)
                entry["vector_ids"] = list(folder_vec_ids.get(folder, []))
                # 同步 roster 行中的展示字段（已有老师保持既有值）
                if teacher_row is not None:
                    for key in ("id", "name_jp", "name_zh", "aliases", "kana"):
                        if key in teacher_row:
                            entry[key] = str(teacher_row.get(key, "") or "")
        else:
            entry["vector_ids"] = list(folder_vec_ids.get(folder, []))

    teachers.sort(key=lambda row: str(row.get("folder", "")))

    stats = {
        "roster_total": len(roster_rows),
        "indexed_teachers": sum(1 for t in teachers if bool(t.get("has_images"))),
        "zero_image_teachers": sum(
            1 for t in teachers if not bool(t.get("has_images"))
        ),
        "total_gallery_images": sum(
            int(t.get("image_count", 0) or 0) for t in teachers
        ),
        "total_vectors": len(new_vec_to_teacher),
    }

    # 所有索引必须先通过同步校验再原子落盘
    if len(pending_indices) != len(index_models):
        raise RuntimeError("待写入索引数量与模型数量不一致")
    expected_total = len(new_vec_to_teacher)
    for _, index_obj in pending_indices:
        if int(index_obj.ntotal) != expected_total:
            raise RuntimeError(
                f"增量索引 ntotal={index_obj.ntotal} 与 vector_to_teacher "
                f"记录数 {expected_total} 不一致"
            )

    meta["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    meta["vector_to_teacher"] = new_vec_to_teacher
    meta["teachers"] = teachers
    meta["stats"] = stats
    ensemble_cfg = meta.get("ensemble_config")
    if isinstance(ensemble_cfg, dict) and isinstance(
        ensemble_cfg.get("models"), list
    ):
        ensemble_models = ensemble_cfg["models"]
        if len(ensemble_models) != len(pending_indices):
            raise RuntimeError(
                "ensemble_config.models 数量与待更新索引数量不一致"
            )
        for raw_model, (_, index_obj) in zip(ensemble_models, pending_indices):
            if isinstance(raw_model, dict):
                raw_model["total_vectors"] = int(index_obj.ntotal)

    for index_path, index_obj in pending_indices:
        MOD04.safe_write_faiss_index(index_obj, index_path)

    # 回读校验每个索引 ntotal 严格等于 vector_to_teacher 记录数
    for index_path, _ in pending_indices:
        reloaded = MOD04.safe_read_faiss_index(index_path)
        if int(reloaded.ntotal) != expected_total:
            raise RuntimeError(
                f"索引回读校验失败: {index_path} ntotal={reloaded.ntotal}, "
                f"expected={expected_total}"
            )

    MOD04.atomic_write_text(
        meta_path, json.dumps(meta, ensure_ascii=False, indent=2)
    )

    action = "移除" if remove else "刷新/新增"
    print(
        f"[增量入库] {action}完成: teacher={target_folder} | "
        f"净图={len(target_paths)} | 目标向量={new_center_count} | "
        f"总向量={expected_total} | 索引数={len(pending_indices)}"
    )
    for model, (index_path, index_obj) in zip(index_models, pending_indices):
        print(
            f"[增量入库] {model['alias']}: {rel_posix(index_path)} "
            f"(ntotal={index_obj.ntotal})"
        )
    print(f"[增量入库] 元数据已原子更新: {meta_path}")
    return {
        "target_folder": target_folder,
        "image_count": len(target_paths),
        "center_count": new_center_count,
        "total_vectors": expected_total,
        "preview_heads": list(preview_heads_new),
    }


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """构建 p5-2 增量入库 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        description=(
            "p5-2 增量新增/补图/移除老师入库：仅提取目标老师净图特征并原子更新 "
            "FAISS 与 gallery_meta.json"
        )
    )
    parser.add_argument("--name-jp", type=str, default=None, help="日文名；未命中 roster 时新增老师")
    parser.add_argument("--name-zh", type=str, default="", help="中文名（新增老师时可选）")
    parser.add_argument("--aliases", type=str, default="", help="别名（新增老师时可选）")
    parser.add_argument("--kana", type=str, default="", help="假名（新增老师时可选）")
    parser.add_argument(
        "--source",
        type=str,
        default=DEFAULT_SOURCE,
        help=f"来源字段（默认 {DEFAULT_SOURCE}）",
    )
    parser.add_argument("--studio-hint", type=str, default="", help="厂牌提示（可选）")
    parser.add_argument("--teacher", type=str, default=None, help="已有老师目录名，如 324_彩美旬果")
    parser.add_argument(
        "--remove-teacher",
        type=str,
        default=None,
        help="安全移除向量模式：仅从 FAISS/元数据移除该老师向量，保留净图与 roster",
    )
    parser.add_argument("--input-dir", type=str, default=None, help="待入库照片目录（递归扫描）")
    parser.add_argument(
        "--already-aligned",
        action="store_true",
        help="跳过 SCRFD，直接接受已是 112x112 的对齐纯人脸图片",
    )
    parser.add_argument("--min-face-size", type=int, default=40, help="最小人脸边长（默认 40）")
    parser.add_argument(
        "--min-det-score", type=float, default=0.5, help="最低检测置信度（默认 0.5）"
    )
    parser.add_argument(
        "--no-cluster-filter",
        action="store_true",
        help="禁用新增候选人脸的离群抓串过滤",
    )
    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=0.25,
        help="离群过滤余弦相似度阈值（默认 0.25）",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="特征提取批大小（默认 64）")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅检测/过滤/统计预览，绝不写盘、不改 CSV、不改 FAISS",
    )
    parser.add_argument(
        "--clean-dir",
        type=str,
        default=DEFAULT_CLEAN_DIR,
        help=f"净图根目录（默认 {DEFAULT_CLEAN_DIR}）",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=DEFAULT_INDEX_DIR,
        help=f"索引目录（默认 {DEFAULT_INDEX_DIR}）",
    )
    parser.add_argument(
        "--roster-csv",
        type=str,
        default=DEFAULT_ROSTER_CSV,
        help=f"roster.csv 路径（默认 {DEFAULT_ROSTER_CSV}）",
    )
    parser.add_argument(
        "--val-manifest",
        type=str,
        default=DEFAULT_VAL_MANIFEST,
        help=f"考卷 manifest 路径（默认 {DEFAULT_VAL_MANIFEST}）",
    )
    return parser


def _plan_new_clean_paths(
    candidates: list[dict[str, Any]],
    target_clean_dir: Path,
    clean_root: Path,
    target_folder: str,
) -> None:
    """为通过筛选的新净图分配递增序号文件名，避免覆盖旧图。"""
    existing_names: set[str] = set()
    max_seq = 0
    if target_clean_dir.is_dir():
        for item in target_clean_dir.iterdir():
            if item.is_file():
                existing_names.add(item.name)
                m = re.match(r"^(\d+)_", item.name)
                if m:
                    max_seq = max(max_seq, int(m.group(1)))

    heads_dir = clean_root / "_heads" / target_folder
    seq = max_seq + 1
    for candidate in candidates:
        source_stem = p1_common.sanitize_folder_name(
            Path(candidate["source_path"]).stem
        )[:48]
        if not source_stem:
            source_stem = "face"
        while True:
            clean_name = f"{seq:03d}_add_{source_stem}.png"
            head_path = heads_dir / f"{Path(clean_name).stem}.jpg"
            if (
                clean_name not in existing_names
                and not (target_clean_dir / clean_name).exists()
                and not head_path.exists()
            ):
                break
            seq += 1
        candidate["clean_name"] = clean_name
        candidate["clean_path"] = target_clean_dir / clean_name
        candidate["head_path"] = head_path
        existing_names.add(clean_name)
        seq += 1


def main() -> int:
    """p5-2 主流程：解析模式 -> 检测/过滤 -> 增量更新 FAISS 与元数据。"""
    parser = build_arg_parser()
    args = parser.parse_args()

    clean_root = resolve_workspace_path(args.clean_dir)
    index_dir = resolve_workspace_path(args.index_dir)
    roster_path = resolve_workspace_path(args.roster_csv)
    val_manifest_path = resolve_workspace_path(args.val_manifest)
    input_dir = resolve_workspace_path(args.input_dir) if args.input_dir else None

    print("=" * 72)
    print("p5-2 增量新增 / 补图 / 移除老师入库")
    print(
        f"[环境] torch={torch.__version__} | CUDA可用={torch.cuda.is_available()} | "
        f"dry_run={args.dry_run}"
    )
    print(
        f"[路径] clean={clean_root} | index={index_dir} | roster={roster_path} | "
        f"val_manifest={val_manifest_path}"
    )

    if not roster_path.is_file():
        raise FileNotFoundError(f"roster.csv 不存在: {roster_path}")
    roster_rows = p1_common.load_roster(roster_path)
    meta = load_gallery_meta(index_dir)
    index_models = collect_index_models(meta, index_dir)

    mode = ""
    target_folder = ""
    target_teacher_row: dict[str, str] | None = None
    new_roster_row: dict[str, str] | None = None

    if args.remove_teacher:
        if args.teacher or args.name_jp or args.input_dir:
            raise ValueError(
                "--remove-teacher 不能与 --teacher / --name-jp / --input-dir 同时使用"
            )
        target_folder = args.remove_teacher.strip()
        if not target_folder:
            raise ValueError("--remove-teacher 不能为空")
        in_meta_teachers = any(
            str(t.get("folder", "")) == target_folder
            for t in meta.get("teachers", [])
        )
        in_vectors = any(
            str(e.get("teacher_folder", "")) == target_folder
            for e in meta.get("vector_to_teacher", [])
        )
        if not in_meta_teachers and not in_vectors:
            raise ValueError(
                f"gallery_meta.json 中不存在待移除老师: {target_folder}"
            )
        mode = "remove"
        if args.dry_run:
            old_vec_count = sum(
                1
                for e in meta.get("vector_to_teacher", [])
                if str(e.get("teacher_folder", "")) == target_folder
            )
            print(
                f"[DRY-RUN] 模式=remove | 目标老师={target_folder} | "
                f"将移除向量={old_vec_count} | 将保留磁盘净图与 roster 行"
            )
            return 0
        summary = update_indices_incremental(
            target_folder=target_folder,
            clean_root=clean_root,
            index_dir=index_dir,
            meta=meta,
            index_models=index_models,
            roster_rows=roster_rows,
            teacher_row=None,
            batch_size=args.batch_size,
            remove=True,
        )
        print(
            f"[完成] 已安全移除向量: {summary['target_folder']} | "
            f"剩余总向量={summary['total_vectors']}"
        )
        return 0

    if args.teacher:
        folder_arg = args.teacher.strip()
        match = next(
            (r for r in roster_rows if str(r["folder"]) == folder_arg),
            None,
        )
        if match is not None:
            if (
                args.name_jp
                and args.name_jp.strip() != str(match.get("name_jp", "")).strip()
            ):
                raise ValueError(
                    f"--name-jp={args.name_jp!r} 与 --teacher={folder_arg!r} 的名单日文名不一致"
                )
            target_teacher_row = dict(match)
        else:
            meta_teacher = next(
                (
                    t
                    for t in meta.get("teachers", [])
                    if str(t.get("folder", "")) == folder_arg
                ),
                None,
            )
            if meta_teacher is None:
                raise ValueError(f"roster 与元数据中均不存在老师目录: {folder_arg}")
            target_teacher_row = {
                "id": str(meta_teacher.get("id", "") or ""),
                "name_jp": str(meta_teacher.get("name_jp", "") or ""),
                "name_zh": str(meta_teacher.get("name_zh", "") or ""),
                "aliases": str(meta_teacher.get("aliases", "") or ""),
                "kana": str(meta_teacher.get("kana", "") or ""),
            }
        target_folder = folder_arg
        mode = "refresh"
    elif args.name_jp:
        name_jp = args.name_jp.strip()
        if not name_jp:
            raise ValueError("--name-jp 不能为空")
        match = next(
            (
                r
                for r in roster_rows
                if str(r.get("name_jp", "")).strip() == name_jp
            ),
            None,
        )
        if match is not None:
            target_teacher_row = dict(match)
            target_folder = str(match["folder"])
            mode = "refresh"
        else:
            meta_teacher = next(
                (
                    t
                    for t in meta.get("teachers", [])
                    if str(t.get("name_jp", "")).strip() == name_jp
                ),
                None,
            )
            if meta_teacher is not None:
                target_teacher_row = {
                    "id": str(meta_teacher.get("id", "") or ""),
                    "name_jp": str(meta_teacher.get("name_jp", "") or ""),
                    "name_zh": str(meta_teacher.get("name_zh", "") or ""),
                    "aliases": str(meta_teacher.get("aliases", "") or ""),
                    "kana": str(meta_teacher.get("kana", "") or ""),
                }
                target_folder = str(meta_teacher.get("folder", ""))
                mode = "refresh"
            else:
                if input_dir is None:
                    raise ValueError("新增第 N+1 位老师必须同时提供 --input-dir")
                numeric_ids = [
                    int(str(r.get("id", "")).strip())
                    for r in roster_rows
                    if str(r.get("id", "")).strip().isdigit()
                ]
                new_id = f"{(max(numeric_ids) + 1) if numeric_ids else 1:03d}"
                new_row = {col: "" for col in ROSTER_COLUMNS}
                new_row.update(
                    {
                        "id": new_id,
                        "name_jp": name_jp,
                        "aliases": str(args.aliases or ""),
                        "name_zh": str(args.name_zh or ""),
                        "kana": str(args.kana or ""),
                        "source": str(args.source or DEFAULT_SOURCE),
                        "studio_hint": str(args.studio_hint or ""),
                    }
                )
                target_folder = p1_common.teacher_folder_name(new_row)
                existing_folders = {str(r["folder"]) for r in roster_rows}
                if target_folder in existing_folders:
                    raise RuntimeError(f"生成的老师目录已存在: {target_folder}")
                new_roster_row = new_row
                target_teacher_row = dict(new_row)
                mode = "add"
    else:
        raise ValueError("必须指定 --name-jp、--teacher 或 --remove-teacher")

    target_clean_dir = clean_root / target_folder
    existing_paths = scan_clean_images(target_clean_dir)
    input_paths: list[Path] = []
    if input_dir is not None:
        input_paths = scan_input_images(input_dir)
        print(
            f"[扫描] 输入目录={input_dir} | 发现图片={len(input_paths)} | "
            f"目标老师={target_folder} (模式={mode}) | 目录已有净图={len(existing_paths)}"
        )
        if not input_paths:
            if mode == "add":
                raise RuntimeError(f"输入目录未发现受支持的图片: {input_dir}")
            print("[扫描] WARNING: 输入目录为空，将仅刷新该老师现有净图向量")

    candidates: list[dict[str, Any]] = []
    if mode in {"add", "refresh"} and input_paths:
        val_blacklist = load_val_blacklist(val_manifest_path)
        candidates, stats = collect_input_candidates(
            input_paths=input_paths,
            target_clean_dir=target_clean_dir,
            already_aligned=bool(args.already_aligned),
            min_face_size=int(args.min_face_size),
            min_det_score=float(args.min_det_score),
            val_blacklist=val_blacklist,
        )
        print(
            f"[筛选] 扫描={stats['scanned']} | 通过={stats['selected']} | "
            f"无脸={stats['no_face']} | 小脸={stats['small_face']} | "
            f"低置信={stats['low_det']} | 考卷拦截={stats['leak']} | "
            f"重复={stats['duplicate']} | 解码失败={stats['decode_error']}"
        )

        if candidates:
            main_model = next(
                (m for m in index_models if m["alias"] == "05a"),
                index_models[0],
            )
            need_cluster_filter = (
                len(candidates) >= 4 and not bool(args.no_cluster_filter)
            )
            main_embedder = None
            try:
                if need_cluster_filter:
                    main_embedder = MOD04.OnnxEmbedder(
                        name=str(main_model["alias"]),
                        onnx_path=Path(main_model["onnx_path"]),
                    )
                candidates = filter_outlier_candidates(
                    candidates=candidates,
                    old_paths=existing_paths,
                    main_embedder=main_embedder,
                    batch_size=args.batch_size,
                    outlier_threshold=float(args.outlier_threshold),
                    no_cluster_filter=bool(args.no_cluster_filter),
                )
            finally:
                if main_embedder is not None:
                    del main_embedder

        if not candidates and mode == "add":
            raise RuntimeError("筛选/离群过滤后无可用人脸，取消新增老师")
        if not candidates and mode == "refresh" and not existing_paths:
            raise RuntimeError(
                f"无可用新净图且目标老师目录已有净图为空: {target_clean_dir}"
            )
        if candidates:
            _plan_new_clean_paths(
                candidates, target_clean_dir, clean_root, target_folder
            )
            if args.dry_run:
                print(
                    f"[DRY-RUN] 模式={mode} | 目标老师={target_folder} | "
                    f"将新增净图={len(candidates)} | 目标目录={target_clean_dir}"
                )
                if mode == "add" and new_roster_row is not None:
                    print(
                        f"[DRY-RUN] 将新增 roster 行: id={new_roster_row['id']} | "
                        f"name_jp={new_roster_row['name_jp']} | source={new_roster_row['source']}"
                    )
                print("[DRY-RUN] 预览（前 10 条，不落盘）：")
                for cand in candidates[:10]:
                    print(
                        f"  {cand['source_path']} -> {cand['clean_name']} "
                        f"(head={rel_posix(cand['head_path'])})"
                    )
                if len(candidates) > 10:
                    print(f"  ... 其余 {len(candidates) - 10} 张省略")
                return 0

    if mode in {"add", "refresh"} and not input_paths:
        if not existing_paths:
            raise RuntimeError(
                f"目标老师净图目录为空，无法刷新向量: {target_clean_dir}"
            )
        if args.dry_run:
            print(
                f"[DRY-RUN] 模式=refresh | 目标老师={target_folder} | "
                f"目录现有净图={len(existing_paths)} | 将重算该老师 kmeans:3 向量"
            )
            return 0

    if args.dry_run:
        print(
            f"[DRY-RUN] 模式={mode} | 目标老师={target_folder} | "
            f"无新净图写入，结束（未修改任何文件）"
        )
        return 0

    # 非 dry-run：落盘新增净图与安全纯人头预览
    if candidates:
        target_clean_dir.mkdir(parents=True, exist_ok=True)
        heads_dir = clean_root / "_heads" / target_folder
        heads_dir.mkdir(parents=True, exist_ok=True)
        for cand in candidates:
            atomic_write_bytes(Path(cand["clean_path"]), bytes(cand["clean_bytes"]))
            atomic_write_bytes(Path(cand["head_path"]), bytes(cand["preview_bytes"]))
        print(
            f"[写入] 已追加净图 {len(candidates)} 张 -> {target_clean_dir}"
        )
        print(f"[写入] 已生成安全 256x256 纯人头预览 -> {heads_dir}")

    # 模式 A：写回 roster.csv（utf-8-sig 原子替换，保持列顺序）
    if mode == "add":
        if new_roster_row is None:
            raise RuntimeError("新增模式内部错误：缺少新 roster 行")
        roster_rows = roster_rows + [new_roster_row]
        write_roster_csv_atomic(roster_path, roster_rows)
        print(
            f"[名单] 已新增老师: {new_roster_row['id']} | {target_folder} -> "
            f"{roster_path}"
        )
        target_teacher_row = dict(new_roster_row)

    summary = update_indices_incremental(
        target_folder=target_folder,
        clean_root=clean_root,
        index_dir=index_dir,
        meta=meta,
        index_models=index_models,
        roster_rows=roster_rows,
        teacher_row=target_teacher_row,
        batch_size=args.batch_size,
        remove=False,
    )
    print("\n" + "=" * 72)
    print("[完成] 增量入库流程结束")
    print(
        f"[完成] teacher={summary['target_folder']} | 净图={summary['image_count']} | "
        f"中心数={summary['center_count']} | 总向量={summary['total_vectors']}"
    )
    for preview in summary["preview_heads"]:
        print(f"[完成] preview_head={preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
