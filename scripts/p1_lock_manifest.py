"""Phase 1《地狱考卷》哈希锁定与完整性校验脚本。

扫描 data/val_hell_test/ 中的正样本（各老师目录）与 _unknown 负样本，
生成 val_manifest.json 锁定 SHA-256 与 64-bit dHash，严防后续训练集数据泄露。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import IMAGE_EXTS, WORKSPACE, dhash_112, load_project_config, sha256_file  # noqa: E402

CANDIDATES_JSONL = WORKSPACE / "data" / "hell_candidates" / "candidates.jsonl"


def _load_candidate_meta() -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not CANDIDATES_JSONL.exists():
        return meta
    with CANDIDATES_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            meta[item["candidate_id"]] = item
    return meta


def build_val_manifest(val_root: Path | None = None) -> dict[str, Any]:
    """扫描 data/val_hell_test/ 生成 val_manifest.json 并返回清单对象。"""
    if val_root is None:
        cfg = load_project_config()
        val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    val_root.mkdir(parents=True, exist_ok=True)

    cand_meta = _load_candidate_meta()
    samples: list[dict[str, Any]] = []
    tag_counter: Counter = Counter()
    teacher_set: set[str] = set()

    for sub in sorted(val_root.iterdir(), key=lambda p: p.name):
        if not sub.is_dir():
            continue
        if sub.name.startswith("_") and sub.name != "_unknown":
            # 跳过 _heads 等内部辅助目录
            continue

        is_unknown = sub.name == "_unknown"
        if not is_unknown:
            teacher_set.add(sub.name)

        for img_path in sorted(sub.iterdir(), key=lambda p: p.name):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            img_bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"无法读取考卷图片: {img_path}")
            h, w = img_bgr.shape[:2]
            if (h, w) != (112, 112):
                raise RuntimeError(f"考卷图片尺寸异常（须为 112x112）: {img_path} 实际为 {w}x{h}")

            stem = img_path.stem
            cmeta = cand_meta.get(stem, {})
            tags = list(cmeta.get("tags", []))
            for t in tags:
                tag_counter[t] += 1

            head_preview = val_root / "_heads" / sub.name / f"{stem}.jpg"
            samples.append(
                {
                    "sample_id": stem,
                    "label": "_unknown" if is_unknown else sub.name,
                    "is_unknown": is_unknown,
                    "rel_path": str(img_path.relative_to(val_root)).replace("\\", "/"),
                    "head_preview_rel_path": (
                        str(head_preview.relative_to(val_root)).replace("\\", "/")
                        if head_preview.exists()
                        else ""
                    ),
                    "sha256": sha256_file(img_path),
                    "dhash": dhash_112(img_bgr),
                    "file_bytes": img_path.stat().st_size,
                    "source_code": cmeta.get("code", ""),
                    "tags": tags,
                }
            )

    pos_count = sum(1 for s in samples if not s["is_unknown"])
    unk_count = sum(1 for s in samples if s["is_unknown"])

    manifest = {
        "version": 1,
        "locked_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "val_root": str(val_root.relative_to(WORKSPACE)).replace("\\", "/"),
        "stats": {
            "total_samples": len(samples),
            "positive_samples": pos_count,
            "unknown_samples": unk_count,
            "num_teachers": len(teacher_set),
            "tag_counts": dict(tag_counter),
        },
        "samples": samples,
    }

    out_path = val_root / "val_manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def verify_val_manifest(val_root: Path | None = None) -> tuple[bool, list[str]]:
    """校验当前磁盘考卷文件是否与 val_manifest.json 完全一致。"""
    if val_root is None:
        cfg = load_project_config()
        val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    manifest_path = val_root / "val_manifest.json"
    if not manifest_path.exists():
        return False, ["val_manifest.json 尚未生成"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    recorded_paths: set[str] = set()

    for item in manifest.get("samples", []):
        rel = item["rel_path"]
        recorded_paths.add(rel)
        fp = val_root / rel
        if not fp.exists():
            errors.append(f"缺失文件: {rel}")
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != item["sha256"]:
            errors.append(f"哈希不一致（被篡改）: {rel}")

    # 检查是否有未登记的新增文件
    for sub in val_root.iterdir():
        if not sub.is_dir() or (sub.name.startswith("_") and sub.name != "_unknown"):
            continue
        for p in sub.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rel = str(p.relative_to(val_root)).replace("\\", "/")
                if rel not in recorded_paths:
                    errors.append(f"存在未锁定文件: {rel}")

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="生成或校验《地狱考卷》val_manifest.json")
    parser.add_argument("--verify", action="store_true", help="仅校验现有 val_manifest.json 完整性")
    args = parser.parse_args()

    if args.verify:
        ok, errs = verify_val_manifest()
        if ok:
            print("[校验通过] data/val_hell_test/ 与 val_manifest.json 完全一致。")
            return 0
        print(f"[校验失败] 发现 {len(errs)} 项问题:")
        for e in errs[:20]:
            print(f"  - {e}")
        return 1

    manifest = build_val_manifest()
    st = manifest["stats"]
    print(
        f"[已锁定] val_manifest.json 生成成功 | 总计={st['total_samples']} 张 "
        f"(正样本={st['positive_samples']}, _unknown={st['unknown_samples']}, "
        f"覆盖老师={st['num_teachers']} 位)"
    )
    print(f"难度分布: {st['tag_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
