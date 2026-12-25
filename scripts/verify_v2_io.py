"""V2.0 缓存验收工具：把现有净库打成临时 .npy 包，验证 disk/ram/mmap 三条路径样本与特征一致。

这不是 V2.1 的正式打包器，只用于 V2.0 门禁：
  1) 逐张校验 .npy 纯人脸与源目录解码结果、标签完全一致；
  2) 校验 disk / ram / mmap 的内部 Train/Val 切分顺序一致（含确定性 hard-val 的 idx 对齐）；
  3) 校验三种缓存读取出的干净张量与劣化张量逐元素一致；
  4) 用 AdaFace IR-101 对比三种缓存特征的余弦相似度。

用法示例：
  python scripts/verify_v2_io.py --data-dir data/raw_faces_clean \
      --pack-dir "$TEMP/kagami_v2_0_pack" \
      --report "$TEMP/kagami_v2_0_cache_verify.json"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import adaface_backbone  # noqa: E402
import train_adaface as ta  # noqa: E402


def collect_source_files(data_dir: Path) -> tuple[list[str], list[Path], np.ndarray]:
    """与 scan_and_split_dataset 完全相同的顺序：目录名排序、类内文件名排序。"""
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    class_names: list[str] = []
    paths: list[Path] = []
    labels: list[int] = []
    for d in sorted(data_dir.iterdir(), key=lambda p: p.name):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in ta.IMAGE_EXTS)
        if not imgs:
            continue
        cls_idx = len(class_names)
        class_names.append(d.name)
        for p in imgs:
            paths.append(p)
            labels.append(cls_idx)
    if not class_names:
        raise RuntimeError(f"{data_dir} 下没有有效类别目录")
    return class_names, paths, np.asarray(labels, dtype=np.int64)


def build_pack(
    class_names: list[str], paths: list[Path], labels: np.ndarray, pack_dir: Path
) -> float:
    pack_dir.mkdir(parents=True, exist_ok=True)
    images = np.empty((len(paths), 112, 112, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    for i, path in enumerate(paths):
        bgr = ta.imread_unicode(path)
        if bgr.shape[:2] != (112, 112):
            bgr = ta.cv2.resize(bgr, (112, 112), interpolation=ta.cv2.INTER_LINEAR)
        images[i] = bgr
        if (i + 1) % 5000 == 0:
            print(f"  [打包] {i + 1}/{len(paths)} ...")
    np.save(pack_dir / "images_uint8.npy", images)
    np.save(pack_dir / "labels.npy", labels)
    meta = {
        "schema": "v2.0-verify-pack",
        "class_names": class_names,
        "image_count": int(len(images)),
        "label_count": int(len(labels)),
        "image_shape": [112, 112, 3],
        "dtype": "uint8",
        "color_order": "BGR",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    (pack_dir / "meta_v2.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[打包] {len(class_names)} 类 / {len(images)} 张 | {images.nbytes / 1024**2:.1f} MiB | "
        f"耗时 {time.perf_counter() - t0:.1f}s -> {pack_dir}"
    )
    return time.perf_counter() - t0


def embed(backbone: torch.nn.Module, tensors: list[torch.Tensor], device: torch.device) -> np.ndarray:
    batch = torch.stack(tensors).to(device)
    backbone.eval()
    with torch.no_grad():
        emb = F.normalize(backbone(batch).float(), p=2, dim=1)
    return emb.detach().cpu().numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description="V2.0 disk/ram/mmap 缓存一致性验收")
    parser.add_argument("--data-dir", type=str, default="data/raw_faces_clean")
    parser.add_argument("--pack-dir", type=str, required=True, help="临时打包输出目录（同时供 mmap 基准复用）")
    parser.add_argument("--pretrained", type=str, default="models/adaface_ir101_webface12m/pretrained_model/model.pt")
    parser.add_argument("--report", type=str, default="experiments/reports/V2_0_cache_verify.json")
    parser.add_argument("--skip-backbone", action="store_true", help="只校验数据与切分，不加载 IR-101")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    pack_dir = Path(args.pack_dir)
    errors: list[str] = []

    def check(ok: bool, message: str) -> None:
        print(("[PASS] " if ok else "[FAIL] ") + message)
        if not ok:
            errors.append(message)

    # 1) 用与正式训练相同的排序/切分逻辑构造临时包
    class_names, source_files, source_labels = collect_source_files(data_dir)
    build_pack(class_names, source_files, source_labels, pack_dir)

    # 2) 逐张核对纯人脸数组与标签
    images = np.load(pack_dir / "images_uint8.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(pack_dir / "labels.npy", allow_pickle=False)
    check(images.dtype == np.uint8, f"图像 dtype=uint8（实际 {images.dtype}）")
    check(images.shape == (len(source_files), 112, 112, 3), f"图像形状 (N,112,112,3)（实际 {images.shape}）")
    check(np.array_equal(labels, source_labels), f"标签逐项一致（{len(labels)} 条）")
    mismatch_images = 0
    for i, path in enumerate(source_files):
        bgr = ta.imread_unicode(path)
        if bgr.shape[:2] != (112, 112):
            bgr = ta.cv2.resize(bgr, (112, 112), interpolation=ta.cv2.INTER_LINEAR)
        if not np.array_equal(np.asarray(images[i]), bgr):
            mismatch_images += 1
    check(mismatch_images == 0, f"纯人脸数组与源目录逐张一致（不一致={mismatch_images}）")

    # 3) 三种缓存建立同一套 Train/Val
    data_cfg: dict[str, Any] = {
        "val_ratio": 0.10,
        "min_imgs_for_val": 5,
        "cache_mode": "disk",
    }
    seed = 42
    t0 = time.perf_counter()
    disk = ta.build_face_data(data_dir, data_cfg, "disk", None, 0, seed)
    ram = ta.build_face_data(data_dir, {**data_cfg, "cache_mode": "ram"}, "ram", pack_dir, 0, seed)
    mmap = ta.build_face_data(data_dir, {**data_cfg, "cache_mode": "mmap"}, "mmap", pack_dir, 0, seed)
    print(f"[缓存构建] disk/ram/mmap 完成，耗时 {time.perf_counter() - t0:.1f}s")

    check(disk.class_names == ram.class_names == mmap.class_names, "三种缓存类别名与顺序一致")
    check(
        (disk.train_size, disk.val_size) == (ram.train_size, ram.val_size) == (mmap.train_size, mmap.val_size),
        f"三种缓存 train/val 数量一致（{disk.train_size}/{disk.val_size}）",
    )
    disk_train_paths = [str(p) for p, _ in (disk.train_items or [])]
    disk_val_paths = [str(p) for p, _ in (disk.val_items or [])]
    mmap_train_paths = [str(source_files[i]) for i in mmap.train_indices]
    mmap_val_paths = [str(source_files[i]) for i in mmap.val_indices]
    check(disk_train_paths == mmap_train_paths, "disk 与 mmap 的训练样本顺序一致")
    check(disk_val_paths == mmap_val_paths, "disk 与 mmap 的验证样本顺序一致（hard-val 增强 idx 对齐）")
    check(
        np.array_equal(mmap.train_indices, ram.train_indices)
        and np.array_equal(mmap.val_indices, ram.val_indices),
        "ram 与 mmap 的 train/val 索引完全一致",
    )

    # 4) 同样本、同位置的张量一致性（干净 + 固定劣化）
    orig_by_path = {str(p): i for i, p in enumerate(source_files)}
    train_pos_ram = {int(orig): pos for pos, orig in enumerate(ram.train_indices)}
    train_pos_mmap = {int(orig): pos for pos, orig in enumerate(mmap.train_indices)}
    val_pos_ram = {int(orig): pos for pos, orig in enumerate(ram.val_indices)}
    val_pos_mmap = {int(orig): pos for pos, orig in enumerate(mmap.val_indices)}
    disk_train_ds = ta.FaceDataset(disk.train_items or [], None)
    disk_val_ds_hard = ta.FaceDataset(
        disk.val_items or [], ta.DeterministicHardValAugmentor(seed=int(data_cfg.get("val_hard_seed", 2026)))
    )
    ram_train_ds = ram.make_train_dataset(None)
    mmap_train_ds = mmap.make_train_dataset(None)
    ram_val_ds_hard = ram.make_val_dataset(
        ta.DeterministicHardValAugmentor(seed=int(data_cfg.get("val_hard_seed", 2026)))
    )
    mmap_val_ds_hard = mmap.make_val_dataset(
        ta.DeterministicHardValAugmentor(seed=int(data_cfg.get("val_hard_seed", 2026)))
    )

    def compare_tensors(ds_a, idx_a, ds_b, idx_b, ds_c, idx_c, what: str) -> tuple[float, int]:
        ta_a, lbl_a = ds_a[idx_a]
        ta_b, lbl_b = ds_b[idx_b]
        ta_c, lbl_c = ds_c[idx_c]
        max_diff = max(
            float((ta_a - ta_b).abs().max().item()),
            float((ta_a - ta_c).abs().max().item()),
        )
        if not (lbl_a == lbl_b == lbl_c):
            errors.append(f"{what}: 标签不一致 ({lbl_a}/{lbl_b}/{lbl_c})")
        if max_diff != 0.0:
            errors.append(f"{what}: 张量最大绝对差={max_diff}")
        return max_diff, int((ta_a != ta_b).sum().item() + (ta_a != ta_c).sum().item())

    n_clean = min(64, len(disk.train_items or []))
    clean_max_diff = 0.0
    clean_elem_mismatch = 0
    for di in range(n_clean):
        path, _ = (disk.train_items or [])[di]
        orig = orig_by_path[str(path)]
        diff, count = compare_tensors(
            disk_train_ds,
            di,
            ram_train_ds,
            train_pos_ram[orig],
            mmap_train_ds,
            train_pos_mmap[orig],
            f"train clean #{di}",
        )
        clean_max_diff = max(clean_max_diff, diff)
        clean_elem_mismatch += count
    print(f"[张量] 干净 train 抽查 {n_clean} 张 | 最大绝对差={clean_max_diff} | 不一致元素={clean_elem_mismatch}")
    check(clean_max_diff == 0.0 and clean_elem_mismatch == 0, "干净 train 张量三种缓存逐元素一致")

    n_hard = min(64, len(disk.val_items or []))
    hard_max_diff = 0.0
    hard_elem_mismatch = 0
    for di in range(n_hard):
        path, _ = (disk.val_items or [])[di]
        orig = orig_by_path[str(path)]
        diff, count = compare_tensors(
            disk_val_ds_hard,
            di,
            ram_val_ds_hard,
            val_pos_ram[orig],
            mmap_val_ds_hard,
            val_pos_mmap[orig],
            f"val hard #{di}",
        )
        hard_max_diff = max(hard_max_diff, diff)
        hard_elem_mismatch += count
    print(f"[张量] 固定劣化 val 抽查 {n_hard} 张 | 最大绝对差={hard_max_diff} | 不一致元素={hard_elem_mismatch}")
    check(hard_max_diff == 0.0 and hard_elem_mismatch == 0, "固定劣化 val 张量三种缓存逐元素一致")

    # 5) 特征一致性（IR-101）
    feat_info: dict[str, Any] = {"checked": 0}
    if not args.skip_backbone:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pretrained = Path(args.pretrained)
        if not pretrained.exists():
            check(False, f"底模不存在: {pretrained}")
        else:
            torch.manual_seed(seed)
            backbone = adaface_backbone.load_adaface_backbone(pretrained, arch="ir101", device=device)
            disk_tensors: list[torch.Tensor] = []
            ram_tensors: list[torch.Tensor] = []
            mmap_tensors: list[torch.Tensor] = []
            for di in range(n_clean):
                path, _ = (disk.train_items or [])[di]
                orig = orig_by_path[str(path)]
                disk_tensors.append(disk_train_ds[di][0])
                ram_tensors.append(ram_train_ds[train_pos_ram[orig]][0])
                mmap_tensors.append(mmap_train_ds[train_pos_mmap[orig]][0])
            e_disk = embed(backbone, disk_tensors, device)
            e_ram = embed(backbone, ram_tensors, device)
            e_mmap = embed(backbone, mmap_tensors, device)
            cos_ram = float(np.min(np.sum(e_disk * e_ram, axis=1)))
            cos_mmap = float(np.min(np.sum(e_disk * e_mmap, axis=1)))
            max_abs = max(float(np.abs(e_disk - e_ram).max()), float(np.abs(e_disk - e_mmap).max()))
            feat_info = {
                "checked": len(disk_tensors),
                "device": str(device),
                "min_cosine_disk_vs_ram": round(cos_ram, 8),
                "min_cosine_disk_vs_mmap": round(cos_mmap, 8),
                "max_abs_diff": max_abs,
            }
            print(
                f"[特征] 抽查 {len(disk_tensors)} 张 | min_cos(disk,ram)={cos_ram:.8f} | "
                f"min_cos(disk,mmap)={cos_mmap:.8f} | max_abs={max_abs:.3e}"
            )
            check(cos_ram >= 0.9999 and cos_mmap >= 0.9999, "IR-101 特征余弦 >= 0.9999（disk vs ram/mmap）")

    report = {
        "check": "V2.0 disk/ram/mmap cache consistency",
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "data_dir": str(data_dir.resolve()),
        "pack_dir": str(pack_dir.resolve()),
        "classes": len(class_names),
        "images": len(source_files),
        "train_images": disk.train_size,
        "val_images": disk.val_size,
        "clean_checked": n_clean,
        "hard_checked": n_hard,
        "clean_max_abs_diff": clean_max_diff,
        "hard_max_abs_diff": hard_max_diff,
        "feature_consistency": feat_info,
        "errors": errors,
        "passed": not errors,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[报告] {report_path}")
    print("RESULT=" + ("PASS" if not errors else "FAIL"))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
