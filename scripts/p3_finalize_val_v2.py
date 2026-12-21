"""将《地狱考卷 v2》Track A 候审纯人脸全收（或按 --drop 剔除编号）并锁定至 data/val_hell_test/val_manifest.json。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

WORKSPACE = p1_common.WORKSPACE


def _parse_drop_ids(raw: str) -> set[int]:
    if not raw.strip():
        return set()
    out: set[int] = set()
    for part in raw.replace("，", ",").replace("#", "").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            for k in range(int(a.strip()), int(b.strip()) + 1):
                out.add(k)
        else:
            out.add(int(tok))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="全收锁定《地狱考卷 v2》Track A 至 data/val_hell_test/")
    parser.add_argument("--drop", type=str, default="", help="可选：剔除的 global_id 编号，如 12,87,238")
    args = parser.parse_args()

    cfg = p1_common.load_project_config()
    cand_root = WORKSPACE / "data" / "val_v2_candidates"
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    idx_path = cand_root / "candidates_index.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"缺少候审索引: {idx_path}")

    all_items: list[dict[str, Any]] = json.loads(idx_path.read_text(encoding="utf-8"))
    drop_ids = _parse_drop_ids(args.drop)
    kept_items = [it for it in all_items if int(it.get("global_id", -1)) not in drop_ids]
    dropped_cnt = len(all_items) - len(kept_items)

    # 清空当前 val_hell_test（旧 v1 已安全归档在 data/val_hell_test_v1_archive/）
    if val_root.exists():
        for child in list(val_root.iterdir()):
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    (val_root / "_heads").mkdir(parents=True, exist_ok=True)

    samples: list[dict[str, Any]] = []
    tag_counter: Counter[str] = Counter()
    group_counter: Counter[str] = Counter()
    teacher_set: set[str] = set()
    unk_actor_set: set[str] = set()

    for it in kept_items:
        is_unknown = bool(it["is_unknown"])
        label = "_unknown" if is_unknown else it["target_id"]
        src_png = cand_root / it["rel_png"]
        src_head = cand_root / it["rel_head"]
        if not src_png.exists():
            raise FileNotFoundError(f"候审 PNG 缺失: {src_png}")
        if not src_head.exists():
            raise FileNotFoundError(f"候审 _heads JPG 缺失: {src_head}")

        dst_dir = val_root / label
        dst_head_dir = val_root / "_heads" / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_head_dir.mkdir(parents=True, exist_ok=True)

        dst_png = dst_dir / f"{it['sample_id']}.png"
        dst_head = dst_head_dir / f"{it['sample_id']}.jpg"
        shutil.copy2(src_png, dst_png)
        shutil.copy2(src_head, dst_head)

        img_bgr = cv2.imdecode(np.fromfile(str(dst_png), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.shape[:2] != (112, 112):
            raise RuntimeError(f"考卷图片尺寸异常（须为 112x112）: {dst_png}")

        tags = list(it.get("tags", []))
        for t in tags:
            tag_counter[t] += 1
        grp = str(it.get("group", ""))
        group_counter[grp] += 1
        if is_unknown:
            unk_actor_set.add(it["target_id"])
        else:
            teacher_set.add(label)

        samples.append(
            {
                "sample_id": it["sample_id"],
                "label": label,
                "is_unknown": is_unknown,
                "rel_path": str(dst_png.relative_to(val_root)).replace("\\", "/"),
                "head_preview_rel_path": str(dst_head.relative_to(val_root)).replace("\\", "/"),
                "sha256": p1_common.sha256_file(dst_png),
                "dhash": p1_common.dhash_112(img_bgr),
                "file_bytes": dst_png.stat().st_size,
                "source_code": it.get("code", ""),
                "tags": tags,
                "group": grp,
                "source_type": it.get("source_type", ""),
                "cast_count": int(it.get("cast_count", 1)),
                "orig_target_id": it["target_id"],
            }
        )

    pos_count = sum(1 for s in samples if not s["is_unknown"])
    unk_count = sum(1 for s in samples if s["is_unknown"])

    manifest = {
        "version": 2,
        "locked_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "val_root": str(val_root.relative_to(WORKSPACE)).replace("\\", "/"),
        "stats": {
            "total_samples": len(samples),
            "positive_samples": pos_count,
            "unknown_samples": unk_count,
            "num_teachers": len(teacher_set),
            "num_unknown_actors": len(unk_actor_set),
            "dropped_count": dropped_cnt,
            "group_counts": dict(group_counter),
            "tag_counts": dict(tag_counter),
        },
        "samples": samples,
    }

    out_path = val_root / "val_manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[已锁定 v2] {out_path} | 总计={len(samples)} 张 "
        f"(正样本={pos_count} / {len(teacher_set)} 位老师, _unknown={unk_count} / {len(unk_actor_set)} 位女性路人, 剔除={dropped_cnt})"
    )
    print(f"分组分布: {dict(group_counter)}")
    print(f"难度分布: {dict(tag_counter)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
