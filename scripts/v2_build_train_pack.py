"""Kagami4Actress V2.1 安全云端训练打包脚本。

严守项目红线：
1. 仅读取 data/v2_main_clean、data/v2_additions_clean、data/raw_faces_distractors 中的 112x112 对齐纯人脸 PNG；
   严格排除 _heads/ 与任何 HTML/JSON 文件，绝不触碰原片或敏感整帧；
2. 打包前对每张 112x112 人脸逐一校验 data/val_hell_test/val_manifest.json（SHA-256 + 64-bit dHash <= 4），
   确保《地狱考卷》0 泄露；
3. 按 V2.0 train_adaface.py 契约产出：
   - data/packages/v2_1_pack/images_uint8.npy  (N, 112, 112, 3) uint8 BGR
   - data/packages/v2_1_pack/labels.npy        (N,) int64
   - data/packages/v2_1_pack/meta_v2.json      (class_names, partitions, is_negative, counts, sha256)
   并压缩为单个便于上传 Google Drive 的 data/packages/faces_v2_1_pack.zip。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import WORKSPACE, dhash_112, sha256_file  # noqa: E402

PARTITIONS = (
    ("main", "data/v2_main_clean", False),
    ("additions", "data/v2_additions_clean", False),
    ("distractors", "data/raw_faces_distractors", True),
)


def load_val_guard(val_root: Path) -> tuple[set[str], list[int]]:
    manifest = val_root / "val_manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"未找到考卷防泄露清单: {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    sha_set = {s["sha256"] for s in data.get("samples", []) if s.get("sha256")}
    dhash_ints = [int(s["dhash"], 16) for s in data.get("samples", []) if s.get("dhash")]
    return sha_set, dhash_ints


def sha256_large(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="打包 V2.1 三分区 112x112 纯人脸云端安全训练包")
    parser.add_argument("--out-dir", type=str, default="data/packages/v2_1_pack")
    parser.add_argument("--zip-path", type=str, default="data/packages/faces_v2_1_pack.zip")
    parser.add_argument("--no-zip", action="store_true", help="仅生成解包目录，不生成 zip")
    args = parser.parse_args()

    t0 = time.perf_counter()
    val_sha_set, val_dhash_ints = load_val_guard(WORKSPACE / "data" / "val_hell_test")
    print(f"[防泄露守卫] 已加载 {len(val_sha_set)} 条 SHA-256 / {len(val_dhash_ints)} 条 dHash")

    class_names: list[str] = []
    class_partitions: list[str] = []
    class_is_negative: list[bool] = []
    class_counts: list[int] = []
    file_entries: list[tuple[Path, int]] = []
    seen_class_names: set[str] = set()
    part_summary: dict[str, dict[str, int]] = {}

    for part_name, rel_dir, is_neg in PARTITIONS:
        root = WORKSPACE / rel_dir
        if not root.exists():
            raise FileNotFoundError(f"缺少分区目录: {root}")
        p_cls = 0
        p_imgs = 0
        for sub in sorted(root.iterdir(), key=lambda p: p.name):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            pngs = sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            if not pngs:
                continue
            cname = sub.name
            if cname in seen_class_names:
                raise RuntimeError(f"检测到跨分区重名类别: {cname} ({part_name})")
            seen_class_names.add(cname)
            cls_idx = len(class_names)
            class_names.append(cname)
            class_partitions.append(part_name)
            class_is_negative.append(is_neg)
            class_counts.append(len(pngs))
            p_cls += 1
            p_imgs += len(pngs)
            for p in pngs:
                file_entries.append((p, cls_idx))
        part_summary[part_name] = {"classes": p_cls, "images": p_imgs, "is_negative": is_neg}
        print(f"[扫描分区] {part_name:11s}: {p_cls:4d} 类 / {p_imgs:6d} 张 (is_negative={is_neg})")

    total_n = len(file_entries)
    print(f"[合计待打包] {len(class_names)} 类 / {total_n} 张 112x112 纯人脸")

    out_dir = WORKSPACE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    images_path = out_dir / "images_uint8.npy"
    labels_path = out_dir / "labels.npy"
    meta_path = out_dir / "meta_v2.json"

    # 使用 open_memmap 边读边写，避免同时占用双份 3.7GB 内存
    mm = np.lib.format.open_memmap(
        str(images_path), mode="w+", dtype=np.uint8, shape=(total_n, 112, 112, 3)
    )
    labels_arr = np.empty((total_n,), dtype=np.int64)
    kept_n = 0
    val_leaked = 0
    bad_imgs = 0
    kept_per_class = [0] * len(class_names)

    for i, (img_path, cls_idx) in enumerate(file_entries, 1):
        raw_bytes = img_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha in val_sha_set:
            val_leaked += 1
            continue
        bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (112, 112, 3):
            bad_imgs += 1
            continue
        dh_int = int(dhash_112(bgr), 16)
        if any((dh_int ^ vd).bit_count() <= 4 for vd in val_dhash_ints):
            val_leaked += 1
            continue
        mm[kept_n] = bgr
        labels_arr[kept_n] = cls_idx
        kept_per_class[cls_idx] += 1
        kept_n += 1
        if i % 15000 == 0 or i == total_n:
            print(f"  [打包校验进度] {i}/{total_n} (已写入={kept_n}, 考卷拦截={val_leaked}, 坏图={bad_imgs})", flush=True)

    mm.flush()
    del mm

    if kept_n != total_n:
        # 若有考卷拦截或坏图，裁剪至精确长度并重映射空类
        print(f"[精确裁剪] 从 {total_n} 裁剪至 {kept_n} 张...")
        src_mm = np.load(images_path, mmap_mode="r", allow_pickle=False)
        tmp_path = out_dir / "images_uint8_trimmed.npy"
        dst_mm = np.lib.format.open_memmap(
            str(tmp_path), mode="w+", dtype=np.uint8, shape=(kept_n, 112, 112, 3)
        )
        chunk = 10000
        for s in range(0, kept_n, chunk):
            e = min(kept_n, s + chunk)
            dst_mm[s:e] = src_mm[s:e]
        dst_mm.flush()
        del dst_mm, src_mm
        images_path.unlink()
        tmp_path.rename(images_path)
        labels_arr = labels_arr[:kept_n]

    if any(c == 0 for c in kept_per_class):
        raise RuntimeError("裁剪后存在 0 样本类别，请检查！")

    np.save(labels_path, labels_arr)

    img_sha = sha256_large(images_path)
    lbl_sha = sha256_large(labels_path)
    pos_classes = sum(1 for neg in class_is_negative if not neg)
    neg_classes = sum(1 for neg in class_is_negative if neg)
    pos_images = sum(c for c, neg in zip(kept_per_class, class_is_negative) if not neg)
    neg_images = sum(c for c, neg in zip(kept_per_class, class_is_negative) if neg)

    meta: dict[str, Any] = {
        "schema": "kagami_v2_pack_1.0",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "num_classes": len(class_names),
        "num_images": int(kept_n),
        "positive_classes": pos_classes,
        "negative_classes": neg_classes,
        "positive_images": int(pos_images),
        "negative_images": int(neg_images),
        "image_shape": [112, 112, 3],
        "dtype": "uint8",
        "color_order": "BGR",
        "val_leak_blocked": val_leaked,
        "bad_images_skipped": bad_imgs,
        "partitions": part_summary,
        "files": {
            "images_uint8.npy": {"bytes": images_path.stat().st_size, "sha256": img_sha},
            "labels.npy": {"bytes": labels_path.stat().st_size, "sha256": lbl_sha},
        },
        "class_names": class_names,
        "class_partitions": class_partitions,
        "class_is_negative": class_is_negative,
        "class_counts": kept_per_class,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72)
    print(
        f"[打包完成] {len(class_names)} 类 (正类 {pos_classes} / 负类 {neg_classes}) | "
        f"{kept_n} 张 (正类 {pos_images} / 负类 {neg_images}) | "
        f"考卷拦截={val_leaked} | 坏图={bad_imgs}"
    )
    print(f"  images_uint8.npy: {images_path.stat().st_size / 1024**3:.2f} GiB | sha256={img_sha[:16]}...")
    print(f"  labels.npy      : {labels_path.stat().st_size / 1024**2:.2f} MiB | sha256={lbl_sha[:16]}...")
    print(f"  meta_v2.json    : {meta_path.stat().st_size / 1024:.1f} KiB")

    if not args.no_zip:
        zip_path = WORKSPACE / args.zip_path
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[压缩云盘包] 正在写入 {zip_path} (DEFLATE, compresslevel=1 快速压缩)...")
        zt0 = time.perf_counter()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for p in (meta_path, labels_path, images_path):
                zf.write(p, arcname=p.name)
        z_gb = zip_path.stat().st_size / 1024**3
        print(f"[云盘包就绪] {zip_path} ({z_gb:.2f} GiB, 压缩耗时 {time.perf_counter() - zt0:.1f}s)")

    print(f"[总耗时] {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
