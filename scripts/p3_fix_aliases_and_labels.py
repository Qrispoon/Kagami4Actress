"""Phase 3 一次性数据修复脚本：合并 12 对改名马甲、清空 2 个抓串脏目录、修正 15 张考卷错标并重打包 .tar。"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

p1_common.setup_cuda_dll_dirs()
import torch  # noqa: E402

import adaface_backbone  # noqa: E402

WORKSPACE = p1_common.WORKSPACE

# 12 对实锤同一人改名马甲：(keep_folder, drop_folder, old_alias)
# 注意：368_鈴音まゆ 是 207_巴ひかり 的亲生双胞胎妹妹，绝对保留独立！
ALIAS_PAIRS: list[tuple[str, str, str]] = [
    ("207_巴ひかり", "525_滝冬煇", "滝冬煇"),
    ("378_天然美月", "379_天然かのん", "天然かのん"),
    ("069_兒玉七海", "351_小倉七海", "小倉七海"),
    ("243_尾崎えりか", "105_与田さくら", "与田さくら"),
    ("181_佐藤愛瑠", "076_中森心々奈", "中森心々奈"),
    ("110_藤田ゆず", "384_藤田こずえ", "藤田こずえ"),
    ("024_宇野みれい", "025_東雲みれい", "東雲みれい"),
    ("148_葵いぶき", "354_翼あおい", "翼あおい"),
    ("039_鳳みゆ", "373_川北メイサ", "川北メイサ"),
    ("203_小栗操", "372_百瀬あすか", "百瀬あすか"),
    ("013_古川ほのか", "444_古乃ほの", "古乃ほの"),
    ("139_天馬ゆい", "127_上川星空", "上川星空"),
]

# 2 个抓串的极少量脏目录（仅清空图片目录，保留 roster.csv 记录以便后续补采）
DIRTY_CLEAN_DIRS: list[str] = [
    "335_柚木ティナ",  # 420HHL-123，实为 242_宍戸里帆
    "250_齋藤かさね",  # CAWB015，实为 086_日向由奈
]

# 15 张考卷共演/错标样本迁移：(src_folder, dst_folder, [sample_ids])
VAL_MOVES: list[tuple[str, str, list[str]]] = [
    (
        "066_三上悠亜",
        "092_新ありな",
        ["SSIS-698_dd6f2d__01", "SSIS-698_dd6f2d__05", "SSIS-698_dd6f2d__06", "SSIS-698_dd6f2d__07"],
    ),
    (
        "066_三上悠亜",
        "096_相沢みなみ",
        ["SSIS-698_dd6f2d__02", "SSIS-698_dd6f2d__04"],
    ),
    (
        "220_倉本すみれ",
        "342_日向ゆら",
        [
            "CAWD-534_3e1a8d__01",
            "CAWD-534_3e1a8d__02",
            "CAWD-534_3e1a8d__04",
            "CAWD-534_3e1a8d__05",
            "CAWD-534_3e1a8d__06",
        ],
    ),
    ("203_小栗操", "135_松本いちか", ["DASS-011_1c085e__03"]),
    ("286_月乃ルナ", "135_松本いちか", ["CJOD-393_bbbd8d__02"]),
    ("120_Nia", "_unknown", ["NHDTC-026_dada00__01", "NHDTC-026_dada00__02"]),
]

TARGET_K = 50


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def laplacian_var(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def load_val_sha_set(val_root: Path) -> set[str]:
    manifest_path = val_root / "val_manifest.json"
    if not manifest_path.exists():
        return set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {s["sha256"] for s in data.get("samples", []) if s.get("sha256")}


def extract_adaface_feats(model: torch.nn.Module, device: torch.device, imgs_bgr: list[np.ndarray]) -> np.ndarray:
    batch_size = 64
    chunks: list[np.ndarray] = []
    for start in range(0, len(imgs_bgr), batch_size):
        sub = imgs_bgr[start : start + batch_size]
        rgb = np.stack(
            [(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) / 0.5 for im in sub],
            axis=0,
        )
        tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb, (0, 3, 1, 2)))).to(device)
        with torch.no_grad():
            feat = model(tensor).detach().cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(feat, axis=1, keepdims=True)
        chunks.append(feat / np.maximum(norms, 1e-12))
    return np.vstack(chunks)


def merge_alias_folders(
    clean_root: Path,
    val_sha_set: set[str],
    model: torch.nn.Module,
    device: torch.device,
) -> list[dict[str, Any]]:
    heads_root = clean_root / "_heads"
    logs: list[dict[str, Any]] = []

    for keep_folder, drop_folder, _old_alias in ALIAS_PAIRS:
        keep_dir = clean_root / keep_folder
        drop_dir = clean_root / drop_folder
        keep_heads = heads_root / keep_folder
        drop_heads = heads_root / drop_folder
        drop_id = drop_folder.split("_", 1)[0]

        if not drop_dir.exists() and not drop_heads.exists():
            print(f"[跳过] {drop_folder} 目录已不存在（可能已合并）")
            logs.append({"keep": keep_folder, "drop": drop_folder, "status": "skipped"})
            continue

        keep_dir.mkdir(parents=True, exist_ok=True)
        keep_heads.mkdir(parents=True, exist_ok=True)

        candidates: list[dict[str, Any]] = []
        for src_label, src_dir, src_heads in [
            ("keep", keep_dir, keep_heads),
            ("drop", drop_dir, drop_heads),
        ]:
            if not src_dir.exists():
                continue
            for img_path in sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"):
                sha = p1_common.sha256_file(img_path)
                if sha in val_sha_set:
                    print(f"  [防泄露拦截] {img_path}")
                    continue
                img_bgr = imread_unicode(img_path)
                head_path = src_heads / f"{img_path.stem}.jpg"
                target_name = img_path.name if src_label == "keep" else f"m{drop_id}_{img_path.name}"
                candidates.append(
                    {
                        "src_label": src_label,
                        "src_png": img_path,
                        "src_head": head_path if head_path.exists() else None,
                        "target_name": target_name,
                        "lap": laplacian_var(img_bgr),
                        "img": img_bgr,
                    }
                )

        before_keep = sum(1 for c in candidates if c["src_label"] == "keep")
        before_drop = sum(1 for c in candidates if c["src_label"] == "drop")
        total = len(candidates)

        if total > TARGET_K:
            feats = extract_adaface_feats(model, device, [c["img"] for c in candidates])
            km = KMeans(n_clusters=TARGET_K, n_init=5, random_state=42)
            labels = km.fit_predict(feats)
            selected: list[dict[str, Any]] = []
            for cid in range(TARGET_K):
                idxs = np.where(labels == cid)[0]
                if len(idxs) == 0:
                    continue
                best_i = max(idxs, key=lambda i: candidates[i]["lap"])
                selected.append(candidates[best_i])
        else:
            selected = list(candidates)

        # 使用临时目录安全落地，防止重命名/删除冲突
        with tempfile.TemporaryDirectory(prefix="kagami_merge_") as tmp_str:
            tmp_dir = Path(tmp_str)
            tmp_png_dir = tmp_dir / "png"
            tmp_head_dir = tmp_dir / "head"
            tmp_png_dir.mkdir()
            tmp_head_dir.mkdir()

            kept_names: set[str] = set()
            for item in selected:
                t_name = item["target_name"]
                if t_name in kept_names:
                    t_name = f"dup_{t_name}"
                kept_names.add(t_name)
                shutil.copy2(item["src_png"], tmp_png_dir / t_name)
                if item["src_head"] is not None:
                    shutil.copy2(item["src_head"], tmp_head_dir / f"{Path(t_name).stem}.jpg")

            # 清空 keep_dir 与 keep_heads 旧内容后写入终选图
            for p in list(keep_dir.iterdir()):
                if p.is_file():
                    p.unlink()
            for p in list(keep_heads.iterdir()):
                if p.is_file():
                    p.unlink()
            for p in tmp_png_dir.iterdir():
                shutil.move(str(p), str(keep_dir / p.name))
            for p in tmp_head_dir.iterdir():
                shutil.move(str(p), str(keep_heads / p.name))

        # 删除 drop 目录
        if drop_dir.exists():
            shutil.rmtree(drop_dir)
        if drop_heads.exists():
            shutil.rmtree(drop_heads)

        from_keep = sum(1 for c in selected if c["src_label"] == "keep")
        from_drop = sum(1 for c in selected if c["src_label"] == "drop")
        print(
            f"[合并完成] {keep_folder} ({before_keep}) + {drop_folder} ({before_drop}) "
            f"-> 终选 {len(selected)} 张 (保留={from_keep}, 合入={from_drop})"
        )
        logs.append(
            {
                "keep": keep_folder,
                "drop": drop_folder,
                "before_keep": before_keep,
                "before_drop": before_drop,
                "final": len(selected),
                "from_keep": from_keep,
                "from_drop": from_drop,
                "status": "merged",
            }
        )
    return logs


def _split_aliases(raw: str) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in re.split(r"[、,/]+", raw) if tok.strip()]


def update_roster_csv(roster_path: Path) -> tuple[int, int]:
    with roster_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    before_cnt = len(rows)
    by_id = {r["id"].strip().zfill(3): r for r in rows}
    drop_ids: set[str] = set()

    for keep_folder, drop_folder, old_alias in ALIAS_PAIRS:
        keep_id = keep_folder.split("_", 1)[0]
        drop_id = drop_folder.split("_", 1)[0]
        if keep_id not in by_id:
            raise KeyError(f"roster.csv 缺失保留 ID: {keep_id} ({keep_folder})")
        keep_row = by_id[keep_id]
        merged_aliases = _split_aliases(keep_row.get("aliases", ""))
        add_candidates = [old_alias]
        if drop_id in by_id:
            drop_ids.add(drop_id)
            drop_row = by_id[drop_id]
            add_candidates.extend(_split_aliases(drop_row.get("aliases", "")))
            if drop_row.get("name_jp", "").strip():
                add_candidates.append(drop_row["name_jp"].strip())

        keep_jp = keep_row.get("name_jp", "").strip()
        seen = set(merged_aliases)
        for cand in add_candidates:
            if cand and cand != keep_jp and cand not in seen:
                merged_aliases.append(cand)
                seen.add(cand)
        keep_row["aliases"] = "、".join(merged_aliases)

    new_rows = [r for r in rows if r["id"].strip().zfill(3) not in drop_ids]
    with roster_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    print(f"[名单更新] {roster_path}: {before_cnt} -> {len(new_rows)} 位（移除 {len(drop_ids)} 个重复马甲）")
    return before_cnt, len(new_rows)


def clear_dirty_clean_dirs(clean_root: Path) -> None:
    heads_root = clean_root / "_heads"
    for folder in DIRTY_CLEAN_DIRS:
        d_png = clean_root / folder
        d_head = heads_root / folder
        png_cnt = len(list(d_png.glob("*.png"))) if d_png.exists() else 0
        if d_png.exists():
            shutil.rmtree(d_png)
        if d_head.exists():
            shutil.rmtree(d_head)
        print(f"[清空脏目录] {folder}: 移除 {png_cnt} 张错图及对应 _heads（保留 roster.csv 记录）")


def move_val_mislabeled(val_root: Path) -> int:
    heads_root = val_root / "_heads"
    moved_total = 0
    touched_src_dirs: set[str] = set()

    # 先做完整存在性校验，防止半途而废
    for src_folder, dst_folder, sample_ids in VAL_MOVES:
        for sid in sample_ids:
            src_png = val_root / src_folder / f"{sid}.png"
            src_head = heads_root / src_folder / f"{sid}.jpg"
            dst_png = val_root / dst_folder / f"{sid}.png"
            if not src_png.exists():
                raise FileNotFoundError(f"考卷源 PNG 缺失: {src_png}")
            if not src_head.exists():
                raise FileNotFoundError(f"考卷源 _heads JPG 缺失: {src_head}")
            if dst_png.exists():
                raise FileExistsError(f"考卷目标 PNG 已存在: {dst_png}")

    for src_folder, dst_folder, sample_ids in VAL_MOVES:
        dst_dir = val_root / dst_folder
        dst_head_dir = heads_root / dst_folder
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_head_dir.mkdir(parents=True, exist_ok=True)
        touched_src_dirs.add(src_folder)

        for sid in sample_ids:
            shutil.move(str(val_root / src_folder / f"{sid}.png"), str(dst_dir / f"{sid}.png"))
            shutil.move(str(heads_root / src_folder / f"{sid}.jpg"), str(dst_head_dir / f"{sid}.jpg"))
            moved_total += 1
        print(f"[考卷纠偏] {src_folder} -> {dst_folder}: 移动 {len(sample_ids)} 张 ({', '.join(sample_ids)})")

    # 清理已空的源目录（如 286_月乃ルナ / 120_Nia）
    for src_folder in sorted(touched_src_dirs):
        for root_base in (val_root, heads_root):
            sd = root_base / src_folder
            if sd.exists() and not any(sd.iterdir()):
                sd.rmdir()
                print(f"[清理空目录] {sd.relative_to(WORKSPACE)}")

    return moved_total


def load_pack_safe_tar():
    mod_path = SCRIPT_DIR / "02_cluster_clean.py"
    spec = importlib.util.spec_from_file_location("cluster_clean_mod", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pack_safe_tar


def verify_safe_tar(tar_path: Path) -> dict[str, Any]:
    bad_names: list[str] = []
    bad_dims: list[str] = []
    png_count = 0
    teachers: set[str] = set()
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name.replace("\\", "/")
            parts = name.split("/")
            if len(parts) != 2 or parts[0].startswith("_") or not parts[1].lower().endswith(".png"):
                bad_names.append(name)
                continue
            teachers.add(parts[0])
            png_count += 1
            fobj = tf.extractfile(m)
            if fobj is None:
                bad_dims.append(name)
                continue
            buf = np.frombuffer(fobj.read(), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (112, 112):
                bad_dims.append(name)
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    return {
        "teachers": len(teachers),
        "png_count": png_count,
        "size_mb": round(size_mb, 2),
        "bad_names": bad_names,
        "bad_dims": bad_dims,
    }


def main() -> int:
    cfg = p1_common.load_project_config()
    clean_root = WORKSPACE / cfg["paths"]["raw_faces_clean_dir"]
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    roster_path = WORKSPACE / cfg["paths"]["roster_csv"]
    tar_path = WORKSPACE / cfg["paths"]["packages_dir"] / "faces_dataset.tar"
    ckpt_path = WORKSPACE / cfg["paths"].get(
        "adaface_ir101_ckpt", "models/adaface_ir101_webface12m/pretrained_model/model.pt"
    )

    val_sha_set = load_val_sha_set(val_root)
    print(f"已加载考卷防泄露哈希: {len(val_sha_set)} 条")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"加载 AdaFace IR-101 骨干用于 K-Means 合并选图 (device={device})...")
    model = adaface_backbone.load_adaface_backbone(ckpt_path, arch="ir101", device=device)

    print("=" * 64)
    print("1) 合并 12 对实锤改名马甲目录")
    merge_alias_folders(clean_root, val_sha_set, model, device)

    print("=" * 64)
    print("2) 更新 data/roster.csv 名单与 aliases")
    update_roster_csv(roster_path)

    print("=" * 64)
    print("3) 清空 2 个抓串脏目录（保留 roster.csv）")
    clear_dirty_clean_dirs(clean_root)

    print("=" * 64)
    print("4) 修正 15 张《地狱考卷》共演/错标样本")
    moved = move_val_mislabeled(val_root)
    print(f"考卷样本移动总计: {moved} 张")

    print("=" * 64)
    print("5) 重新打包并全量核验安全训练集 faces_dataset.tar")
    pack_safe_tar = load_pack_safe_tar()
    t_cnt, f_cnt = pack_safe_tar(clean_root, tar_path)
    print(f"pack_safe_tar 完成: {t_cnt} 位老师 / {f_cnt} 张 PNG")

    check = verify_safe_tar(tar_path)
    print(
        f"tar 核验: {check['teachers']} 位老师 / {check['png_count']} 张 112x112 PNG / "
        f"{check['size_mb']:.2f} MB | 违规文件名={len(check['bad_names'])} | 异常尺寸={len(check['bad_dims'])}"
    )
    if check["bad_names"] or check["bad_dims"]:
        print("违规/异常样例:", check["bad_names"][:5], check["bad_dims"][:5])
        return 1

    # 统计最终 raw_faces_clean 目录情况
    dirs = [d for d in sorted(clean_root.iterdir()) if d.is_dir() and not d.name.startswith("_")]
    total_pngs = sum(len(list(d.glob("*.png"))) for d in dirs)
    ge30 = sum(1 for d in dirs if len(list(d.glob("*.png"))) >= 30)
    print("=" * 64)
    print(f"最终 raw_faces_clean 统计: {len(dirs)} 位有图 / 共 {total_pngs} 张 / ≥30 张达 {ge30} 位")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
