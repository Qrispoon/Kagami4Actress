"""Phase 1 自动候选抽帧与纯人头安全预裁切脚本。

严守防社死红线：所有视频帧仅在内存中检测并直接裁切为纯人头大头贴（heads/）
与 112x112 仿射对齐人脸（aligned_112/），绝不向磁盘写入或向前端展示任何整帧原图。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from insightface.utils.face_align import norm_crop

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import (  # noqa: E402
    IMAGE_EXTS,
    VIDEO_EXTS,
    WORKSPACE,
    compute_face_metrics,
    crop_head_safe,
    dhash_112,
    extract_video_code,
    infer_hint_teacher,
    load_face_app,
    load_project_config,
    load_roster,
    sanitize_folder_name,
)

CANDIDATES_DIR = WORKSPACE / "data" / "hell_candidates"
HEADS_DIR = CANDIDATES_DIR / "heads"
ALIGNED_DIR = CANDIDATES_DIR / "aligned_112"
MANIFEST_JSONL = CANDIDATES_DIR / "candidates.jsonl"
VIDEO_MAP_CSV = WORKSPACE / "data" / "local_video_map.csv"


def load_video_map() -> dict[str, dict[str, str]]:
    """读取 data/local_video_map.csv 番号→主演映射表。"""
    mapping: dict[str, dict[str, str]] = {}
    if not VIDEO_MAP_CSV.exists():
        return mapping
    with VIDEO_MAP_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            code = row.get("code", "").strip()
            if code:
                mapping[code] = row
    return mapping


def _code_sort_key(code: str) -> tuple[str, int, str]:
    m = re.match(r"^([A-Z]+)-(\d+)", code.upper())
    if m:
        return (m.group(1), int(m.group(2)), code)
    return (code, 0, code)


def select_balanced_videos(
    all_videos: list[Path],
    video_map: dict[str, dict[str, str]],
    max_videos_per_teacher: int = 2,
    max_unknown_videos: int = 12,
    target_candidates: int = 380,
) -> tuple[list[Path], dict[Path, int]]:
    """按老师与路人均衡精抽代表影片，优先跨年代取最早+最晚，控制总候选在目标区间。"""
    best_by_code: dict[str, Path] = {}
    for vp in all_videos:
        code = extract_video_code(vp)
        prev = best_by_code.get(code)
        if prev is None or vp.stat().st_size > prev.stat().st_size:
            best_by_code[code] = vp

    teacher_groups: dict[str, list[tuple[str, Path]]] = {}
    unknown_candidates: list[tuple[str, str, Path]] = []
    for code, vp in best_by_code.items():
        row = video_map.get(code, {})
        in_roster = row.get("in_roster", "")
        folder = row.get("teacher_folder", "")
        if in_roster == "true" and folder:
            teacher_groups.setdefault(folder, []).append((code, vp))
        elif in_roster == "false" and folder == "_unknown":
            unknown_candidates.append((row.get("raw_actresses", code), code, vp))

    selected: list[Path] = []
    quota_map: dict[Path, int] = {}

    pos_video_groups: list[list[Path]] = []
    for folder in sorted(teacher_groups):
        items = sorted(teacher_groups[folder], key=lambda x: _code_sort_key(x[0]))
        if len(items) <= max_videos_per_teacher:
            chosen_paths = [p for _, p in items]
        elif max_videos_per_teacher == 2:
            chosen_paths = [items[0][1], items[-1][1]]
        else:
            idxs = np.linspace(0, len(items) - 1, num=max_videos_per_teacher, dtype=int)
            chosen_paths = [items[int(i)][1] for i in idxs]
        pos_video_groups.append(chosen_paths)

    unknown_candidates.sort(key=lambda x: (x[0], _code_sort_key(x[1])))
    seen_actors: set[str] = set()
    unk_paths: list[Path] = []
    for actor, _, vp in unknown_candidates:
        if len(unk_paths) >= max_unknown_videos:
            break
        if actor not in seen_actors:
            seen_actors.add(actor)
            unk_paths.append(vp)
    if len(unk_paths) < max_unknown_videos:
        for _, _, vp in unknown_candidates:
            if len(unk_paths) >= max_unknown_videos:
                break
            if vp not in unk_paths:
                unk_paths.append(vp)

    unk_quota = 4
    unk_budget = len(unk_paths) * unk_quota
    pos_budget = max(120, target_candidates - unk_budget)
    total_pos_vids = sum(len(g) for g in pos_video_groups)
    base_two_vid_quota = max(3, min(6, pos_budget // max(1, total_pos_vids)))

    for grp in pos_video_groups:
        q = min(7, base_two_vid_quota + 2) if len(grp) == 1 else base_two_vid_quota
        for p in grp:
            selected.append(p)
            quota_map[p] = q

    for p in unk_paths:
        selected.append(p)
        quota_map[p] = unk_quota

    return selected, quota_map


def discover_videos(video_root: Path, min_size_mb: float = 100.0) -> list[Path]:
    """安全递归遍历本地影片目录，跳过小体积广告片头与非视频文件。"""
    min_bytes = int(min_size_mb * 1024 * 1024)
    found: list[Path] = []
    stack = [video_root]
    while stack:
        cur = stack.pop()
        try:
            with os_scandir(cur) as entries:
                for entry in sorted(entries, key=lambda e: e.name.lower()):
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        p = Path(entry.path)
                        if p.suffix.lower() in VIDEO_EXTS and entry.stat().st_size >= min_bytes:
                            found.append(p)
        except OSError as exc:
            print(f"[警告] 无法访问目录 {cur}: {exc}")
    return found


def os_scandir(path: Path):
    """封装 os.scandir 避免在带方括号路径上误用 glob。"""
    import os

    return os.scandir(path)


def select_pilot_videos(all_videos: list[Path], limit: int = 5) -> list[Path]:
    """挑选涵盖不同厂牌与已知示例的代表性试跑影片。"""
    picked: list[Path] = []
    seen_codes: set[str] = set()

    # 1. 优先选 1 部已知合集内的早/中时期作品（例如 FSDSS-111）
    for p in all_videos:
        if "桥本有菜" in str(p) and "FSDSS-111" in p.name.upper():
            picked.append(p)
            seen_codes.add(extract_video_code(p))
            break

    # 2. 按不同厂牌前缀各挑 1 部代表作
    preferred_prefixes = ("IPX-", "SSIS-", "ABW-", "MIDV-", "CAWD-", "PRED-")
    for prefix in preferred_prefixes:
        if len(picked) >= limit:
            break
        for p in all_videos:
            code = extract_video_code(p)
            if code.startswith(prefix) and code not in seen_codes:
                picked.append(p)
                seen_codes.add(code)
                break

    # 3. 不足则从其余影片补齐
    for p in all_videos:
        if len(picked) >= limit:
            break
        code = extract_video_code(p)
        if p not in picked and code not in seen_codes:
            picked.append(p)
            seen_codes.add(code)
    return picked[:limit]


def load_existing_records() -> dict[str, dict[str, Any]]:
    """读取已有 candidates.jsonl，按 candidate_id 建立索引。"""
    records: dict[str, dict[str, Any]] = {}
    if not MANIFEST_JSONL.exists():
        return records
    with MANIFEST_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records[item["candidate_id"]] = item
    return records


def _save_image_unicode(path: Path, img_bgr: np.ndarray, ext: str, params: list[int] | None = None) -> None:
    """使用内存编码 + write_bytes 保存图片，彻底避开 OpenCV 对中文/日文路径的兼容问题。"""
    ok, buf = cv2.imencode(ext, img_bgr, params or [])
    if not ok:
        raise RuntimeError(f"图片编码失败: {path}")
    path.write_bytes(buf.tobytes())


def write_all_records(records: dict[str, dict[str, Any]]) -> None:
    """将候选记录写回 candidates.jsonl。"""
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_JSONL.open("w", encoding="utf-8") as f:
        for item in records.values():
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _skin_ratio_ycrcb(bgr_img: np.ndarray) -> float:
    """计算 YCrCb 肤色像素占比。"""
    if bgr_img.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    mask = (y > 60) & (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    return float(mask.mean())


def _is_skin_heavy_around_face(frame_bgr: np.ndarray, bbox: np.ndarray | list[float], frame_skin_ratio: float | None = None) -> bool:
    """拦截人脸外围紧贴大面积裸露肤色或整帧裸露肤色过高的亲密接触画面。"""
    if frame_skin_ratio is None:
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        frame_skin_ratio = _skin_ratio_ycrcb(small)
    if frame_skin_ratio > 0.65:
        return True

    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    x1_c, y1_c = max(0, x1), max(0, y1)
    x2_c, y2_c = min(img_w, x2), min(img_h, y2)
    bw = max(1, x2_c - x1_c)
    bh = max(1, y2_c - y1_c)

    ox1 = max(0, x1_c - int(round(0.6 * bw)))
    oy1 = max(0, y1_c - int(round(0.5 * bh)))
    ox2 = min(img_w, x2_c + int(round(0.6 * bw)))
    oy2 = min(img_h, y2_c + int(round(0.5 * bh)))
    outer_roi = frame_bgr[oy1:oy2, ox1:ox2]
    face_roi = frame_bgr[y1_c:y2_c, x1_c:x2_c]
    outer_area = outer_roi.shape[0] * outer_roi.shape[1]
    face_area = face_roi.shape[0] * face_roi.shape[1]
    ring_area = outer_area - face_area
    if ring_area <= 0:
        return False

    outer_skin = _skin_ratio_ycrcb(outer_roi) * outer_area
    face_skin = _skin_ratio_ycrcb(face_roi) * face_area
    ring_skin_ratio = max(0.0, outer_skin - face_skin) / ring_area
    return ring_skin_ratio > 0.55


def _has_face_mosaic(head_crop_bgr: np.ndarray) -> bool:
    """在 256x256 纯人头有效区域中下部滑窗检测隔 2px 正交孤立阶跃尖刺，精准拦截局部马赛克且极低误杀。"""
    mask = np.abs(head_crop_bgr.astype(np.int16) - 24).sum(axis=2) > 6
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return False
    valid = head_crop_bgr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    gray = cv2.cvtColor(valid, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    if h < 48 or w < 48:
        return False

    win = max(48, min(h, w) // 2)
    y_starts = (int(h * 0.35), max(0, h - win))
    x_starts = (0, max(0, (w - win) // 2), max(0, w - win))
    for y0 in y_starts:
        for x0 in x_starts:
            sub = gray[y0 : y0 + win, x0 : x0 + win]
            if sub.shape[0] < 24 or sub.shape[1] < 24:
                continue
            cg = np.abs(sub[:, 1:] - sub[:, :-1]).mean(axis=0)
            rg = np.abs(sub[1:, :] - sub[:-1, :]).mean(axis=1)
            cs = int(
                (
                    (cg[2:-2] > 4.0)
                    & (cg[2:-2] >= cg[1:-3])
                    & (cg[2:-2] >= cg[3:-1])
                    & (cg[2:-2] > 1.8 * cg[:-4] + 1.0)
                    & (cg[2:-2] > 1.8 * cg[4:] + 1.0)
                ).sum()
            )
            rs = int(
                (
                    (rg[2:-2] > 4.0)
                    & (rg[2:-2] >= rg[1:-3])
                    & (rg[2:-2] >= rg[3:-1])
                    & (rg[2:-2] > 1.8 * rg[:-4] + 1.0)
                    & (rg[2:-2] > 1.8 * rg[4:] + 1.0)
                ).sum()
            )
            if min(cs, rs) >= 2 and max(cs, rs) >= 4:
                return True
    return False


def _primary_bucket(tags: list[str]) -> str:
    """确定候选图用于多样性分配的主难度桶。"""
    if "side_face" in tags or "tilt_pitch" in tags:
        return "side"
    if "blur_hard" in tags:
        return "blur_hard"
    if "small_face" in tags:
        return "small"
    if "blur_mid" in tags:
        return "blur_mid"
    return "sharp"


def select_diverse_candidates(
    pool: list[dict[str, Any]],
    max_per_video: int = 12,
    sim_dup_thresh: float = 0.90,
) -> list[dict[str, Any]]:
    """在同一部影片内部做难度分桶 + 相似去重，并识别潜在非主簇路人。"""
    if not pool:
        return []

    # 计算主脸中心向量，仅保留与主脸高置信一致的候选或正脸清晰路人（踢除侧脸男优漏网）
    embs = np.stack([x["emb"] for x in pool], axis=0)
    sim_mat = embs @ embs.T
    # 找邻居最多（相似度 >= 0.48）的主演核心作为主簇
    neighbor_counts = (sim_mat >= 0.48).sum(axis=1)
    core_idx = int(np.argmax(neighbor_counts))
    core_mask = sim_mat[core_idx] >= 0.45
    core_emb = embs[core_mask].mean(axis=0)
    core_norm = np.linalg.norm(core_emb)
    if core_norm > 1e-6:
        core_emb = core_emb / core_norm

    filtered_pool: list[dict[str, Any]] = []
    for item in pool:
        sim_to_center = float(np.dot(item["emb"], core_emb))
        item["sim_to_video_center"] = round(sim_to_center, 4)
        if sim_to_center < 0.42:
            # 非主簇仅在偏正脸且高检测分时才视作有效配角，避免侧脸男优误判漏网
            if abs(item["yaw"]) > 26.0 or item["det_score"] < 0.72:
                continue
            item["tags"] = sorted(set(item["tags"] + ["possible_other_person"]))
        filtered_pool.append(item)

    pool = filtered_pool
    if not pool:
        return []

    if max_per_video <= 6:
        quotas = {"sharp": 1, "blur_hard": 2, "side": 2, "small": 1, "blur_mid": 1}
        include_others = False
    else:
        quotas = {"blur_hard": 3, "side": 3, "small": 2, "blur_mid": 2, "sharp": 2}
        include_others = True

    chosen: list[dict[str, Any]] = []
    chosen_embs: list[np.ndarray] = []

    def _dhash_dist(h1: str, h2: str) -> int:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")

    def is_visual_dup(item: dict[str, Any], check_bucket: bool = True, emb_thresh: float = sim_dup_thresh) -> bool:
        for prev, prev_emb in zip(chosen, chosen_embs):
            if _dhash_dist(item["dhash"], prev["dhash"]) <= 14:
                return True
            if float(np.dot(item["emb"], prev_emb)) > emb_thresh:
                if not check_bucket or prev["bucket"] == item["bucket"]:
                    return True
        return False

    for bucket, quota in quotas.items():
        if len(chosen) >= max_per_video:
            break
        bucket_items = [x for x in pool if x["bucket"] == bucket and "possible_other_person" not in x["tags"]]
        bucket_items.sort(key=lambda x: (x["det_score"], -abs(x["lap_var"] - 140.0)), reverse=True)
        picked_cnt = 0
        for item in bucket_items:
            if picked_cnt >= quota or len(chosen) >= max_per_video:
                break
            if is_visual_dup(item, check_bucket=True, emb_thresh=sim_dup_thresh):
                continue
            chosen.append(item)
            chosen_embs.append(item["emb"])
            picked_cnt += 1

    if include_others:
        others = [x for x in pool if "possible_other_person" in x["tags"]]
        others.sort(key=lambda x: x["det_score"], reverse=True)
        other_cnt = 0
        for item in others:
            if other_cnt >= 3:
                break
            if is_visual_dup(item, check_bucket=False, emb_thresh=0.88):
                continue
            chosen.append(item)
            chosen_embs.append(item["emb"])
            other_cnt += 1

    if len(chosen) < max_per_video:
        chosen_ids = {x["temp_id"] for x in chosen}
        for item in sorted(pool, key=lambda x: x["det_score"], reverse=True):
            if len(chosen) >= max_per_video:
                break
            if item["temp_id"] in chosen_ids:
                continue
            if not include_others and "possible_other_person" in item["tags"]:
                continue
            if is_visual_dup(item, check_bucket=False, emb_thresh=0.91):
                continue
            chosen.append(item)
            chosen_embs.append(item["emb"])
            chosen_ids.add(item["temp_id"])

    chosen.sort(key=lambda x: x["timestamp_sec"])
    return chosen


def process_video(
    video_path: Path,
    app: Any,
    roster_rows: list[dict[str, str]],
    frames_per_video: int = 36,
    max_per_video: int = 12,
    min_face_px: int = 64,
    min_det_score: float = 0.55,
    min_lap_var: float = 20.0,
    video_map: dict[str, dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], Counter]:
    """在内存中抽帧检测、踢除男优与极小脸、筛选并写出纯人头与 112x112 对齐图。"""
    stats: Counter = Counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[警告] 无法打开视频: {video_path.name}")
        stats["video_open_fail"] += 1
        return [], stats

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 29.97
        if total_frames < 100:
            stats["video_too_short"] += 1
            return [], stats

        # 锁定穿衣剧情前段：85% 集中在 [2%, 24%]，15% 在 [24%, 34%]，彻底避开亲密接触段落
        n_early = max(1, int(round(frames_per_video * 0.85)))
        n_late = max(1, frames_per_video - n_early)
        early_idx = np.linspace(int(total_frames * 0.02), int(total_frames * 0.24), num=n_early, dtype=int)
        late_idx = np.linspace(int(total_frames * 0.24), int(total_frames * 0.34), num=n_late, dtype=int)
        indices = np.concatenate([early_idx, late_idx])

        code = extract_video_code(video_path)
        mapped_folder = (video_map or {}).get(code, {}).get("teacher_folder", "").strip()
        hint_teacher = mapped_folder or infer_hint_teacher(video_path, roster_rows)
        name_hash = hashlib.md5(video_path.name.encode("utf-8")).hexdigest()[:6]
        video_key = f"{sanitize_folder_name(code)}_{name_hash}"

        pool: list[dict[str, Any]] = []
        for idx_num, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                stats["frame_read_fail"] += 1
                continue
            stats["frames_decoded"] += 1

            small_frame = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
            frame_skin_ratio = _skin_ratio_ycrcb(small_frame)
            if frame_skin_ratio > 0.65:
                stats["filtered_skin_bg"] += 1
                continue

            faces = app.get(frame_bgr)
            if not faces:
                stats["frames_no_face"] += 1
                continue

            male_centers = [
                (0.5 * (float(f.bbox[0]) + float(f.bbox[2])), 0.5 * (float(f.bbox[1]) + float(f.bbox[3])))
                for f in faces
                if getattr(f, "gender", None) == 1
            ]

            for f_i, face in enumerate(faces):
                stats["faces_detected"] += 1
                if getattr(face, "gender", None) == 1:
                    stats["filtered_male"] += 1
                    continue
                if float(face.det_score) < min_det_score:
                    stats["filtered_low_score"] += 1
                    continue

                x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
                bw, bh = x2 - x1, y2 - y1
                if min(bw, bh) < min_face_px:
                    stats["filtered_small"] += 1
                    continue

                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                max_side = max(bw, bh)
                if any(float(np.hypot(cx - mx, cy - my)) < 2.2 * max_side for mx, my in male_centers):
                    stats["filtered_close_male"] += 1
                    continue

                if _is_skin_heavy_around_face(frame_bgr, face.bbox, frame_skin_ratio=frame_skin_ratio):
                    stats["filtered_skin_bg"] += 1
                    continue

                head_crop = crop_head_safe(frame_bgr, face.bbox, out_size=256)
                if _has_face_mosaic(head_crop):
                    stats["filtered_mosaic"] += 1
                    continue

                metrics = compute_face_metrics(frame_bgr, face)
                if metrics["lap_var"] < min_lap_var:
                    stats["filtered_extreme_blur"] += 1
                    continue

                emb = face.normed_embedding
                if emb is None:
                    continue

                aligned_112 = norm_crop(frame_bgr, face.kps, image_size=112)
                ts_sec = round(float(frame_idx) / fps, 1)

                pool.append(
                    {
                        "temp_id": f"{idx_num}_{f_i}",
                        "video_key": video_key,
                        "video_name": video_path.name,
                        "code": code,
                        "hint_teacher": hint_teacher,
                        "timestamp_sec": ts_sec,
                        "emb": emb.astype(np.float32),
                        "dhash": dhash_112(aligned_112),
                        "head_crop": head_crop,
                        "aligned_112": aligned_112,
                        "bucket": _primary_bucket(metrics["tags"]),
                        **metrics,
                    }
                )
    finally:
        cap.release()

    selected = select_diverse_candidates(pool, max_per_video=max_per_video)
    if not selected:
        return [], stats

    head_dir = HEADS_DIR / selected[0]["video_key"]
    aligned_dir = ALIGNED_DIR / selected[0]["video_key"]
    head_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)

    output_records: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, start=1):
        cand_id = f"{item['video_key']}__{idx:02d}"
        head_path = head_dir / f"{cand_id}.jpg"
        aligned_path = aligned_dir / f"{cand_id}.png"

        _save_image_unicode(head_path, item["head_crop"], ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 92])
        _save_image_unicode(aligned_path, item["aligned_112"], ".png")
        stats["saved_candidates"] += 1

        output_records.append(
            {
                "candidate_id": cand_id,
                "source_type": "local_video",
                "video_key": item["video_key"],
                "video_name": item["video_name"],
                "code": item["code"],
                "hint_teacher": item["hint_teacher"],
                "timestamp_sec": item["timestamp_sec"],
                "det_score": item["det_score"],
                "lap_var": item["lap_var"],
                "yaw": item["yaw"],
                "pitch": item["pitch"],
                "min_side": item["min_side"],
                "sim_to_video_center": item.get("sim_to_video_center", 1.0),
                "tags": item["tags"],
                "head_rel_path": str(head_path.relative_to(WORKSPACE)).replace("\\", "/"),
                "aligned_rel_path": str(aligned_path.relative_to(WORKSPACE)).replace("\\", "/"),
                "status": "pending",
                "assigned_teacher": "",
            }
        )

    return output_records, stats


def process_unknown_images(unknown_dir: Path, app: Any, max_images: int = 80) -> tuple[list[dict[str, Any]], Counter]:
    """从指定目录读取路人图片并裁切为纯人头，作为 _unknown 负样本候选。"""
    stats: Counter = Counter()
    if not unknown_dir.exists():
        print(f"[警告] unknown_dir 不存在: {unknown_dir}")
        return [], stats

    img_paths = [p for p in sorted(unknown_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    out_records: list[dict[str, Any]] = []
    vkey = "_unknown_pool"
    (HEADS_DIR / vkey).mkdir(parents=True, exist_ok=True)
    (ALIGNED_DIR / vkey).mkdir(parents=True, exist_ok=True)

    for idx, p in enumerate(img_paths[:max_images], start=1):
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        faces = app.get(img)
        if not faces:
            continue
        best = max(faces, key=lambda f: float(f.det_score))
        if float(best.det_score) < 0.55:
            continue
        metrics = compute_face_metrics(img, best)
        cand_id = f"{vkey}__{idx:03d}"
        head_path = HEADS_DIR / vkey / f"{cand_id}.jpg"
        aligned_path = ALIGNED_DIR / vkey / f"{cand_id}.png"
        _save_image_unicode(head_path, crop_head_safe(img, best.bbox, 256), ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 92])
        _save_image_unicode(aligned_path, norm_crop(img, best.kps, image_size=112), ".png")
        stats["saved_unknown_candidates"] += 1
        out_records.append(
            {
                "candidate_id": cand_id,
                "source_type": "unknown_pool",
                "video_key": vkey,
                "video_name": p.name,
                "code": "UNKNOWN",
                "hint_teacher": "_unknown",
                "timestamp_sec": 0.0,
                "det_score": metrics["det_score"],
                "lap_var": metrics["lap_var"],
                "yaw": metrics["yaw"],
                "pitch": metrics["pitch"],
                "min_side": metrics["min_side"],
                "sim_to_video_center": 1.0,
                "tags": metrics["tags"],
                "head_rel_path": str(head_path.relative_to(WORKSPACE)).replace("\\", "/"),
                "aligned_rel_path": str(aligned_path.relative_to(WORKSPACE)).replace("\\", "/"),
                "status": "pending",
                "assigned_teacher": "_unknown",
            }
        )
    return out_records, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 自动抽帧与纯人头预裁切工具")
    parser.add_argument(
        "--mode",
        choices=["pilot", "balanced", "full"],
        default="pilot",
        help="pilot 仅试跑代表性样本；balanced 按老师均衡精抽；full 扫描全部本地影片",
    )
    parser.add_argument("--limit-videos", type=int, default=0, help="最多处理影片数（pilot 默认 5 部，balanced/full 为 0 时不限）")
    parser.add_argument("--frames-per-video", type=int, default=36, help="每部影片均匀抽帧数")
    parser.add_argument("--max-per-video", type=int, default=12, help="pilot/full 模式下每部影片最多保留候选纯人头数")
    parser.add_argument("--max-videos-per-teacher", type=int, default=2, help="balanced 模式下每位老师最多抽取影片数")
    parser.add_argument("--max-unknown-videos", type=int, default=12, help="balanced 模式下最多抽取名单外路人影片数")
    parser.add_argument("--target-candidates", type=int, default=380, help="balanced 模式目标总候选纯人头数")
    parser.add_argument("--overwrite", action="store_true", help="是否重跑已处理过的影片")
    parser.add_argument("--unknown-dir", type=str, default="", help="可选：额外导入路人图片目录作 _unknown 候选")
    args = parser.parse_args()

    cfg = load_project_config()
    video_root = Path(cfg["paths"]["local_video_dir"])
    roster_rows = load_roster()
    video_map = load_video_map()
    existing = load_existing_records()
    processed_video_names = {r["video_name"] for r in existing.values() if r.get("source_type") == "local_video"}

    all_videos = discover_videos(video_root)
    print(f"扫描本地影片目录: {video_root} | 共发现正片 (>=100MB): {len(all_videos)} 部")

    quota_map: dict[Path, int] = {}
    if args.mode == "pilot":
        limit = args.limit_videos if args.limit_videos > 0 else 5
        target_videos = select_pilot_videos(all_videos, limit=limit)
    elif args.mode == "balanced":
        target_videos, quota_map = select_balanced_videos(
            all_videos,
            video_map=video_map,
            max_videos_per_teacher=args.max_videos_per_teacher,
            max_unknown_videos=args.max_unknown_videos,
            target_candidates=args.target_candidates,
        )
        if args.limit_videos > 0:
            target_videos = target_videos[: args.limit_videos]
    else:
        target_videos = all_videos[: args.limit_videos] if args.limit_videos > 0 else all_videos

    print(f"本次待处理模式={args.mode} | 计划处理影片数: {len(target_videos)}")
    for i, vp in enumerate(target_videos[:20], start=1):
        c = extract_video_code(vp)
        t_hint = video_map.get(c, {}).get("teacher_folder", "")
        q = quota_map.get(vp, args.max_per_video)
        print(f"  [{i}] {vp.name} (code={c}, hint={t_hint or '-'}, quota={q})")
    if len(target_videos) > 20:
        print(f"  ... 其余 {len(target_videos) - 20} 部省略显示")

    app = load_face_app(det_size=(640, 640))
    total_stats: Counter = Counter()

    for vp in target_videos:
        if not args.overwrite and vp.name in processed_video_names:
            print(f"[跳过已处理] {vp.name}")
            continue
        print(f"[处理中] {vp.name} ...")
        recs, st = process_video(
            vp,
            app=app,
            roster_rows=roster_rows,
            frames_per_video=args.frames_per_video,
            max_per_video=quota_map.get(vp, args.max_per_video),
            video_map=video_map,
        )
        total_stats += st
        for r in recs:
            existing[r["candidate_id"]] = r
        print(
            f"   -> 解码={st['frames_decoded']} 帧, 检出人脸={st['faces_detected']}, "
            f"过滤男优={st['filtered_male']}, 过滤小脸={st['filtered_small']}, 保留纯人头={len(recs)}"
        )

    if args.unknown_dir:
        u_recs, u_st = process_unknown_images(Path(args.unknown_dir), app=app)
        total_stats += u_st
        for r in u_recs:
            existing[r["candidate_id"]] = r

    write_all_records(existing)
    print("=" * 64)
    print(f"处理完成！累计候选池总计: {len(existing)} 张 | 本次新增 stats: {dict(total_stats)}")
    print(f"安全纯人头预览目录: {HEADS_DIR}")
    print(f"112x112 对齐目录: {ALIGNED_DIR}")
    print(f"候选清单: {MANIFEST_JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
