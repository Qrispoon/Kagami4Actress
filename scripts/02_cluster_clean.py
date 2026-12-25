"""Phase 2 AI 自举清洗管线：DBSCAN 锁女主 + K-Means 多样性去重 + 防泄露过滤 + 质检画廊。

严守项目红线：
1. 严格读取 data/val_hell_test/val_manifest.json，按 SHA-256 与 64-bit dHash 双重拦截考卷图片；
2. 仅输出 112x112 对齐纯人脸至 data/raw_faces_clean/<teacher>/，纯人头 256x256 预览存于 _heads/；
3. 生成仅展示干净纯人头的 check_dataset.html 质检画廊供主人肉眼验收；
4. 验收后可通过 --pack-tar 仅将 112x112 纯人脸打包为安全 data/packages/faces_dataset.tar。
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import DBSCAN, KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import WORKSPACE, dhash_112, load_project_config, sha256_file  # noqa: E402

DEFAULT_PILOT_IDS = ["065", "035", "016", "093", "067"]


def hamming_dist_hex(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def load_val_manifest(val_root: Path) -> tuple[set[str], list[str]]:
    manifest_path = val_root / "val_manifest.json"
    if not manifest_path.exists():
        return set(), []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha_set = {s["sha256"] for s in data.get("samples", []) if s.get("sha256")}
    dhashes = [s["dhash"] for s in data.get("samples", []) if s.get("dhash")]
    return sha_set, dhashes


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def dbscan_lock_main_identity(
    embs: np.ndarray,
    eps: float = 0.52,
    anchor_mask: np.ndarray | None = None,
    anchor_sim_min: float = 0.48,
) -> tuple[np.ndarray, dict[str, Any]]:
    """通过 DBSCAN 锁定目标女主主簇，支持高置信 gallery 锚定校验，踢掉共演女二与杂脸。"""
    n = len(embs)
    if n == 0:
        return np.zeros(0, dtype=bool), {"clusters": 0, "kept": 0, "dropped_noise": 0}
    if n <= 4:
        return np.ones(n, dtype=bool), {"clusters": 1, "kept": n, "dropped_noise": 0}

    min_samples = max(3, min(7, n // 7))
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(embs)

    unique_clusters = [c for c in set(labels) if c != -1]
    if not unique_clusters:
        center = embs[anchor_mask].mean(axis=0) if (anchor_mask is not None and anchor_mask.sum() >= 3) else embs.mean(axis=0)
        center /= max(1e-12, float(np.linalg.norm(center)))
        sims = embs @ center
        mask = sims >= 0.45
        if not mask.any():
            mask[int(np.argmax(sims))] = True
        return mask, {"clusters": 0, "kept": int(mask.sum()), "dropped_noise": int((~mask).sum()), "fallback": True}

    cluster_sizes = {c: int((labels == c).sum()) for c in unique_clusters}
    # 若启用 gallery 锚定且 gallery 样本在某个簇占优，优先锁定该簇为主簇
    if anchor_mask is not None and int(anchor_mask.sum()) >= 5:
        gallery_cluster_sizes = {c: int(((labels == c) & anchor_mask).sum()) for c in unique_clusters}
        best_gc = max(gallery_cluster_sizes, key=lambda c: gallery_cluster_sizes[c])
        main_c = best_gc if gallery_cluster_sizes[best_gc] >= 3 else max(cluster_sizes, key=lambda c: cluster_sizes[c])
    else:
        main_c = max(cluster_sizes, key=lambda c: cluster_sizes[c])

    main_pts = embs[(labels == main_c) & anchor_mask] if (anchor_mask is not None and int(((labels == main_c) & anchor_mask).sum()) >= 3) else embs[labels == main_c]
    main_center = main_pts.mean(axis=0)
    main_center /= max(1e-12, float(np.linalg.norm(main_center)))

    accepted_clusters = {main_c}
    for c in unique_clusters:
        if c == main_c:
            continue
        c_center = embs[labels == c].mean(axis=0)
        c_center /= max(1e-12, float(np.linalg.norm(c_center)))
        if float(main_center @ c_center) >= 0.56:
            accepted_clusters.add(c)

    mask = np.isin(labels, list(accepted_clusters))
    sims_to_main = embs @ main_center
    thresh = anchor_sim_min if (anchor_mask is not None and int(anchor_mask.sum()) >= 5) else 0.45
    mask = mask & (sims_to_main >= thresh)

    return mask, {
        "clusters": len(unique_clusters),
        "accepted_clusters": len(accepted_clusters),
        "kept": int(mask.sum()),
        "dropped_noise": int((~mask).sum()),
        "fallback": False,
    }


def apply_max_per_work(
    records: list[dict[str, Any]],
    embs: np.ndarray,
    max_per_work: int,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """限制同一部作品最多保留 max_per_work 张差异最大的脸，根除同片连拍注水。"""
    if max_per_work <= 0 or len(records) <= max_per_work:
        return records, embs

    by_work: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        code = (rec.get("code") or f"_nocode_{idx}").upper().strip()
        by_work.setdefault(code, []).append(idx)

    kept_indices: list[int] = []
    for code, idxs in by_work.items():
        if len(idxs) <= max_per_work:
            kept_indices.extend(idxs)
            continue
        sub_embs = embs[idxs]
        km = KMeans(n_clusters=max_per_work, n_init=5, random_state=42)
        c_ids = km.fit_predict(sub_embs)
        for cid in range(max_per_work):
            members = [idxs[m] for m in np.where(c_ids == cid)[0]]
            if not members:
                continue
            best_i = max(
                members,
                key=lambda i: (
                    float(records[i].get("lap_var", 0.0))
                    * (1.0 if abs(float(records[i].get("yaw", 0.0))) <= 38.0 else 0.75)
                    * (1.0 if float(records[i].get("det_score", 0.0)) >= 0.78 else 0.85)
                ),
            )
            kept_indices.append(best_i)

    kept_indices.sort()
    return [records[i] for i in kept_indices], embs[kept_indices]


def compute_adaptive_cap(records: list[dict[str, Any]], fallback_k: int) -> int:
    """按有效作品数 W 自适应分档封顶（W<=3:25, 4..8:60, 9..18:100, W>=19:150）。"""
    works = {r.get("code", "").upper().strip() for r in records if r.get("code")}
    w = len(works)
    if w <= 3:
        return 25
    if w <= 8:
        return 60
    if w <= 18:
        return 100
    return max(150, fallback_k)


def kmeans_diversity_pick(
    records: list[dict[str, Any]],
    embs: np.ndarray,
    target_k: int = 50,
    sims_to_main: np.ndarray | None = None,
) -> list[int]:
    """K-Means 聚类做多样性去重，综合检测置信度、特征保真度与封顶清晰度挑选干净代表图。"""
    n = len(records)
    if n == 0:
        return []
    if n <= target_k:
        return list(range(n))

    if sims_to_main is None:
        center = embs.mean(axis=0)
        center /= max(1e-12, float(np.linalg.norm(center)))
        sims_to_main = embs @ center

    km = KMeans(n_clusters=target_k, n_init=10, random_state=42)
    c_ids = km.fit_predict(embs)

    def _quality_score(idx: int) -> float:
        rec = records[idx]
        det = max(0.1, float(rec.get("det_score", 0.75)))
        sim = max(0.1, float(sims_to_main[idx]))
        lap = max(0.0, float(rec.get("lap_var", 100.0)))
        # 对数封顶清晰度，防止铁丝网/马赛克等高频噪声纹理刷爆 lap_var 骗过选图
        lap_factor = min(1.0, float(np.log1p(lap) / np.log1p(500.0)))
        yaw_factor = 1.0 if abs(float(rec.get("yaw", 0.0))) <= 38.0 else 0.78
        return (det ** 2.0) * (sim ** 1.5) * (0.35 + 0.65 * lap_factor) * yaw_factor

    chosen: list[int] = []
    for cid in range(target_k):
        members = np.where(c_ids == cid)[0]
        if len(members) == 0:
            continue
        best_idx = max(members, key=lambda idx: _quality_score(int(idx)))
        chosen.append(int(best_idx))

    chosen.sort()
    return chosen


def clean_single_teacher(
    cand_teacher_dir: Path,
    clean_root: Path,
    val_sha_set: set[str],
    val_dhashes: list[str],
    target_k: int,
    dbscan_eps: float,
    max_per_work: int = 0,
    adaptive_cap: bool = False,
    anchor_source: str = "",
    min_det_score: float = 0.76,
    anchor_sim_min: float = 0.50,
) -> dict[str, Any] | None:
    meta_path = cand_teacher_dir / "metadata.jsonl"
    emb_path = cand_teacher_dir / "embeddings.npy"
    if not meta_path.exists() or not emb_path.exists():
        return None

    teacher_name = cand_teacher_dir.name
    raw_records: list[dict[str, Any]] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_records.append(json.loads(line))

    embs_all = np.load(emb_path)
    if len(raw_records) == 0 or len(embs_all) == 0:
        return {
            "teacher": teacher_name,
            "candidates": 0,
            "val_blocked": 0,
            "dbscan_kept": 0,
            "final_count": 0,
            "avg_lap_var": 0.0,
            "sites": [],
            "codes": [],
            "head_files": [],
        }

    # 1. 二次严格防《地狱考卷》泄露校验
    valid_records: list[dict[str, Any]] = []
    valid_emb_indices: list[int] = []
    val_blocked = 0

    for rec in raw_records:
        aligned_file = cand_teacher_dir / rec["aligned_rel"]
        head_file = cand_teacher_dir / rec["head_rel"]
        if not aligned_file.exists() or not head_file.exists():
            continue

        f_sha = rec.get("sha256") or sha256_file(aligned_file)
        if f_sha in val_sha_set:
            val_blocked += 1
            continue

        dh = rec.get("dhash", "")
        if not dh:
            img_b = cv2.imdecode(np.fromfile(str(aligned_file), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_b is None:
                continue
            dh = dhash_112(img_b)
        if any(hamming_dist_hex(dh, vh) <= 4 for vh in val_dhashes):
            val_blocked += 1
            continue

        emb_idx = int(rec["emb_idx"])
        if 0 <= emb_idx < len(embs_all):
            valid_records.append(rec)
            valid_emb_indices.append(emb_idx)

    if not valid_records:
        return {
            "teacher": teacher_name,
            "candidates": len(raw_records),
            "val_blocked": val_blocked,
            "dbscan_kept": 0,
            "final_count": 0,
            "avg_lap_var": 0.0,
            "sites": [],
            "codes": [],
            "head_files": [],
        }

    # 1.5 强遮挡/低检测置信度前置过滤（样本充足时剔除网格遮挡与严重糊脸，少片老师自动放宽）
    if min_det_score > 0 and len(valid_records) > 25:
        hi_mask = [float(r.get("det_score", 1.0)) >= min_det_score for r in valid_records]
        if sum(hi_mask) >= 20:
            valid_records = [r for r, ok in zip(valid_records, hi_mask) if ok]
            valid_emb_indices = [i for i, ok in zip(valid_emb_indices, hi_mask) if ok]

    embs = l2_normalize(embs_all[valid_emb_indices])

    # 2. DBSCAN 锁女主主簇（可选 gallery 锚定）
    anchor_mask = None
    if anchor_source == "gallery":
        # 优先采用非 SWX 官方剧照或全部剧照作为高置信锚点
        official_gal = np.array(
            [(r.get("source_type") == "gallery" and r.get("site") != "SWX") for r in valid_records],
            dtype=bool,
        )
        all_gal = np.array([(r.get("source_type") == "gallery") for r in valid_records], dtype=bool)
        anchor_mask = official_gal if int(official_gal.sum()) >= 5 else (all_gal if int(all_gal.sum()) >= 5 else None)

    keep_mask, db_stats = dbscan_lock_main_identity(
        embs, eps=dbscan_eps, anchor_mask=anchor_mask, anchor_sim_min=anchor_sim_min
    )
    kept_records = [rec for rec, flag in zip(valid_records, keep_mask) if flag]
    kept_embs = embs[keep_mask]

    # 2.5 单部作品配额上限（防同片连拍注水）
    if max_per_work > 0 and kept_records:
        kept_records, kept_embs = apply_max_per_work(kept_records, kept_embs, max_per_work=max_per_work)

    # 3. K-Means 多样性去重（可选自适应封顶）
    effective_k = compute_adaptive_cap(kept_records, target_k) if adaptive_cap else target_k
    chosen_idxs = kmeans_diversity_pick(kept_records, kept_embs, target_k=effective_k)
    final_records = [kept_records[i] for i in chosen_idxs]

    # 4. 写入干净训练集（112x112）与纯人头质检图（_heads/256x256）
    out_aligned_dir = clean_root / teacher_name
    out_heads_dir = clean_root / "_heads" / teacher_name
    for d in (out_aligned_dir, out_heads_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    head_rel_paths: list[dict[str, Any]] = []
    for i, rec in enumerate(final_records, start=1):
        src_aligned = cand_teacher_dir / rec["aligned_rel"]
        src_head = cand_teacher_dir / rec["head_rel"]
        out_name = f"{i:03d}_{rec['sample_id']}"
        dst_aligned = out_aligned_dir / f"{out_name}.png"
        dst_head = out_heads_dir / f"{out_name}.jpg"
        shutil.copy2(src_aligned, dst_aligned)
        shutil.copy2(src_head, dst_head)
        head_rel_paths.append(
            {
                "rel": f"_heads/{teacher_name}/{out_name}.jpg",
                "code": rec.get("code", ""),
                "site": rec.get("site", ""),
                "source_type": rec.get("source_type", ""),
                "lap_var": rec.get("lap_var", 0.0),
                "yaw": rec.get("yaw", 0.0),
            }
        )

    avg_lap = round(sum(float(r.get("lap_var", 0.0)) for r in final_records) / max(1, len(final_records)), 1)
    sites = sorted({r.get("site", "") for r in final_records if r.get("site")})
    codes = sorted({r.get("code", "") for r in final_records if r.get("code")})
    gallery_cnt = sum(1 for r in final_records if r.get("source_type") == "gallery")
    mp4_cnt = sum(1 for r in final_records if r.get("source_type") == "preview_mp4")

    summary = {
        "teacher": teacher_name,
        "candidates": len(raw_records),
        "val_blocked": val_blocked,
        "dbscan_kept": len(kept_records),
        "dbscan_dropped": db_stats.get("dropped_noise", 0),
        "final_count": len(final_records),
        "gallery_count": gallery_cnt,
        "preview_mp4_count": mp4_cnt,
        "avg_lap_var": avg_lap,
        "sites": sites,
        "codes": codes,
        "head_files": head_rel_paths,
    }
    print(
        f"[清洗完成] {teacher_name} | 候选={len(raw_records)} -> DBSCAN锁主={len(kept_records)} "
        f"(剔杂={db_stats.get('dropped_noise', 0)}, 防泄露={val_blocked}) -> K-Means终选={len(final_records)} 张 "
        f"(剧照={gallery_cnt}, 预览={mp4_cnt}, 均清晰度={avg_lap})"
    )
    return summary


def generate_check_html(clean_root: Path, teacher_summaries: list[dict[str, Any]], html_name: str = "check_dataset.html") -> Path:
    """生成仅展示 256x256 纯人头的 check_dataset.html 质检画廊。"""
    total_teachers = len(teacher_summaries)
    total_final = sum(t["final_count"] for t in teacher_summaries)
    total_cand = sum(t["candidates"] for t in teacher_summaries)
    total_blocked = sum(t["val_blocked"] for t in teacher_summaries)
    generated_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

    sections: list[str] = []
    for t in teacher_summaries:
        cards: list[str] = []
        for item in t["head_files"]:
            badge = "剧照" if item["source_type"] == "gallery" else "预览"
            badge_cls = "badge-gallery" if item["source_type"] == "gallery" else "badge-mp4"
            cards.append(
                f"""
                <div class="face-card">
                  <img src="{html.escape(item['rel'])}" loading="lazy" alt="{html.escape(item['code'])}">
                  <div class="face-meta">
                    <span class="badge {badge_cls}">{badge}</span>
                    <span class="code">{html.escape(item['code'])}</span>
                    <span class="lap">L:{item['lap_var']:.0f}</span>
                  </div>
                </div>
                """
            )
        sites_str = " / ".join(t["sites"]) or "无"
        codes_str = ", ".join(t["codes"][:10])
        sections.append(
            f"""
            <section class="teacher-block" data-name="{html.escape(t['teacher'].lower())}" data-count="{t['final_count']}">
              <div class="teacher-header">
                <div>
                  <h2>{html.escape(t['teacher'])}</h2>
                  <p class="sub-info">来源站点：{html.escape(sites_str)} ｜ 采样作品：{html.escape(codes_str)}</p>
                </div>
                <div class="pills">
                  <span class="pill">候选 {t['candidates']}</span>
                  <span class="pill pill-warn">踢杂 {t.get('dbscan_dropped', 0)}</span>
                  <span class="pill pill-safe">防泄露拦截 {t['val_blocked']}</span>
                  <span class="pill pill-main">终选 {t['final_count']} 张 (剧照 {t.get('gallery_count', 0)} / 预览 {t.get('preview_mp4_count', 0)})</span>
                  <span class="pill">均清晰度 {t['avg_lap_var']}</span>
                </div>
              </div>
              <div class="face-grid">
                {''.join(cards)}
              </div>
            </section>
            """
        )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Kagami4Actress · Phase 2 纯人头质检画廊</title>
  <style>
    :root {{
      --bg: #0f1117;
      --card: #181c26;
      --border: #2a3040;
      --text: #e6ebf5;
      --muted: #98a2b3;
      --accent: #ff7eb6;
      --green: #3ddc97;
      --blue: #5aa9ff;
      --amber: #f7b731;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px 32px; background: var(--bg); color: var(--text);
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    }}
    .topbar {{
      background: linear-gradient(135deg, #1b2030, #23192b);
      border: 1px solid var(--border); border-radius: 14px; padding: 20px 24px; margin-bottom: 24px;
    }}
    .topbar h1 {{ margin: 0 0 8px 0; font-size: 22px; color: #fff; }}
    .topbar p {{ margin: 0; color: var(--muted); font-size: 14px; }}
    .stats-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 14px; }}
    .stat-box {{
      background: rgba(255,255,255,0.04); border: 1px solid var(--border);
      border-radius: 10px; padding: 8px 14px; font-size: 13px;
    }}
    .stat-box strong {{ color: var(--accent); font-size: 16px; margin-left: 6px; }}
    .filter-bar {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; align-items: center; }}
    .filter-bar input {{
      background: #11141c; border: 1px solid var(--border); border-radius: 8px;
      color: var(--text); padding: 7px 12px; font-size: 13px; width: 280px; outline: none;
    }}
    .filter-bar input:focus {{ border-color: var(--accent); }}
    .filter-btn {{
      background: rgba(255,255,255,0.06); border: 1px solid var(--border); color: var(--text);
      border-radius: 8px; padding: 6px 12px; font-size: 12px; cursor: pointer;
    }}
    .filter-btn.active {{ border-color: var(--accent); color: var(--accent); }}
    .teacher-block {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 18px 20px; margin-bottom: 24px;
    }}
    .teacher-header {{
      display: flex; justify-content: space-between; align-items: flex-start;
      flex-wrap: wrap; gap: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 12px;
    }}
    .teacher-header h2 {{ margin: 0 0 4px 0; font-size: 18px; color: var(--accent); }}
    .sub-info {{ margin: 0; font-size: 12px; color: var(--muted); }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{
      font-size: 12px; padding: 4px 10px; border-radius: 999px;
      background: rgba(255,255,255,0.06); border: 1px solid var(--border);
    }}
    .pill-main {{ border-color: rgba(61,220,151,0.45); color: var(--green); }}
    .pill-warn {{ border-color: rgba(247,183,49,0.45); color: var(--amber); }}
    .pill-safe {{ border-color: rgba(90,169,255,0.45); color: var(--blue); }}
    .face-grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(124px, 1fr)); gap: 10px;
    }}
    .face-card {{
      background: #11141c; border: 1px solid var(--border); border-radius: 10px;
      overflow: hidden; transition: transform 0.15s ease;
    }}
    .face-card:hover {{ transform: translateY(-2px); border-color: var(--accent); }}
    .face-card img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; }}
    .face-meta {{
      display: flex; align-items: center; justify-content: space-between;
      padding: 4px 6px; font-size: 11px; color: var(--muted); gap: 4px;
    }}
    .badge {{ padding: 1px 5px; border-radius: 4px; font-size: 10px; color: #0f1117; font-weight: 700; }}
    .badge-gallery {{ background: var(--blue); }}
    .badge-mp4 {{ background: var(--green); }}
    .code {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h1>Kagami4Actress · Phase 2 纯人头质检画廊（防社死安全视图）</h1>
    <p>生成时间：{generated_at} ｜ 全程仅展示 256×256 纯人头裁切预览，严格执行《地狱考卷》SHA-256 + dHash 防泄露隔离。</p>
    <div class="stats-row">
      <div class="stat-box">质检老师数<strong>{total_teachers}</strong></div>
      <div class="stat-box">原始候选人脸<strong>{total_cand}</strong></div>
      <div class="stat-box">考卷泄露拦截<strong>{total_blocked}</strong></div>
      <div class="stat-box">清洗终选净图<strong>{total_final}</strong></div>
    </div>
    <div class="filter-bar">
      <input id="searchBox" type="text" placeholder="按编号或姓名快速筛选老师（如 065 / 河北）..." oninput="applyFilter()">
      <button class="filter-btn active" onclick="setMode('all', this)">全部 ({total_teachers})</button>
      <button class="filter-btn" onclick="setMode('ok', this)">正常有图</button>
      <button class="filter-btn" onclick="setMode('low', this)">偏少 (&lt;20张)</button>
      <button class="filter-btn" onclick="setMode('zero', this)">0 图待补</button>
    </div>
  </div>
  {''.join(sections)}
  <script>
    let currentMode = 'all';
    function setMode(m, btn) {{
      currentMode = m;
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      applyFilter();
    }}
    function applyFilter() {{
      const q = (document.getElementById('searchBox').value || '').trim().toLowerCase();
      document.querySelectorAll('.teacher-block').forEach(sec => {{
        const name = sec.dataset.name || '';
        const cnt = parseInt(sec.dataset.count || '0', 10);
        let ok = !q || name.includes(q);
        if (ok && currentMode === 'ok') ok = cnt > 0;
        else if (ok && currentMode === 'low') ok = cnt > 0 && cnt < 20;
        else if (ok && currentMode === 'zero') ok = cnt === 0;
        sec.style.display = ok ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
    out_html = clean_root / html_name
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def pack_safe_npy(clean_root: Path, out_dir: Path, prefix: str = "faces_v2") -> tuple[int, int, Path]:
    """仅将 112x112 对齐纯人脸打包为 uint8 .npy + meta.json，方便 Colab 秒级加载进 RAM。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs_list: list[np.ndarray] = []
    labels: list[int] = []
    class_names: list[str] = []
    for sub in sorted(clean_root.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        pngs = sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        if not pngs:
            continue
        cls_id = len(class_names)
        class_names.append(sub.name)
        for img_p in pngs:
            arr = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is None or arr.shape != (112, 112, 3):
                continue
            imgs_list.append(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            labels.append(cls_id)
    npy_path = out_dir / f"{prefix}_uint8.npy"
    meta_path = out_dir / f"{prefix}_meta.json"
    np.save(npy_path, np.stack(imgs_list, axis=0).astype(np.uint8) if imgs_list else np.zeros((0, 112, 112, 3), dtype=np.uint8))
    meta_path.write_text(
        json.dumps(
            {
                "num_classes": len(class_names),
                "num_images": len(imgs_list),
                "class_names": class_names,
                "labels": labels,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return len(class_names), len(imgs_list), npy_path


def pack_safe_tar(clean_root: Path, tar_path: Path) -> tuple[int, int]:
    """仅将 112x112 对齐纯人脸 PNG 打包为安全 .tar，严格排除 _heads 与 html/json 文件。"""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    teacher_count = 0
    with tarfile.open(tar_path, "w") as tf:
        for sub in sorted(clean_root.iterdir(), key=lambda p: p.name):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            imgs = sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            if not imgs:
                continue
            teacher_count += 1
            for img in imgs:
                tf.add(img, arcname=f"{sub.name}/{img.name}")
                file_count += 1
    return teacher_count, file_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 DBSCAN+K-Means 清洗与纯人头质检画廊生成")
    parser.add_argument(
        "--teachers",
        type=str,
        default=",".join(DEFAULT_PILOT_IDS),
        help="指定要清洗的老师 ID（逗号分隔，如 065,035,016,093,067）；传 all 则清洗全量",
    )
    parser.add_argument("--target-k", type=int, default=50, help="每位老师 K-Means 多样性保留上限（建议 40~150）")
    parser.add_argument("--dbscan-eps", type=float, default=0.52, help="DBSCAN 余弦距离阈值")
    parser.add_argument("--max-per-work", type=int, default=0, help="单部作品最多保留张数（V2 推荐 5；0 表示不限）")
    parser.add_argument("--adaptive-cap", action="store_true", help="按有效作品数 W 自适应分档封顶（25/60/100/150）")
    parser.add_argument("--anchor-source", type=str, default="", choices=["", "gallery"], help="高置信锚定源（V2 推荐 gallery）")
    parser.add_argument("--min-det-score", type=float, default=0.76, help="候选充足时的最低人脸检测置信度（踢除网格遮挡/糊脸）")
    parser.add_argument("--anchor-sim-min", type=float, default=0.50, help="与主簇中心的最低余弦相似度阈值")
    parser.add_argument("--cand-root", type=str, default="", help="覆盖默认候选人脸目录")
    parser.add_argument("--clean-root", type=str, default="", help="覆盖默认清洗输出目录（可用于负类目录物理隔离）")
    parser.add_argument("--roster-csv", type=str, default="", help="可选名单 CSV：仅清洗名单内存在的 folder，防历史旧目录回流")
    parser.add_argument("--html-name", type=str, default="check_dataset.html", help="输出的纯人头质检 HTML 文件名")
    parser.add_argument("--pack-tar", action="store_true", help="清洗后额外打包安全 .tar")
    parser.add_argument("--pack-npy", action="store_true", help="清洗后额外打包 uint8 .npy + meta.json")
    args = parser.parse_args()

    cfg = load_project_config()
    cand_root = Path(args.cand_root) if args.cand_root else WORKSPACE / cfg["paths"].get("raw_faces_candidates_dir", "data/raw_faces_candidates")
    clean_root = Path(args.clean_root) if args.clean_root else WORKSPACE / cfg["paths"]["raw_faces_clean_dir"]
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    pkg_dir = WORKSPACE / cfg["paths"]["packages_dir"]
    clean_root.mkdir(parents=True, exist_ok=True)

    val_sha_set, val_dhashes = load_val_manifest(val_root)
    print(f"加载考卷防泄露清单: {len(val_sha_set)} 条哈希")

    cand_dirs = [d for d in sorted(cand_root.iterdir(), key=lambda p: p.name) if d.is_dir() and not d.name.startswith("_")]
    if args.roster_csv:
        from p1_common import load_roster as _load_roster_filter
        allowed_folders = {r["folder"] for r in _load_roster_filter(Path(args.roster_csv))}
        cand_dirs = [d for d in cand_dirs if d.name in allowed_folders]
    if args.teachers.strip().lower() != "all":
        wanted = {t.strip().zfill(3) if t.strip().isdigit() else t.strip() for t in args.teachers.split(",") if t.strip()}
        cand_dirs = [
            d
            for d in cand_dirs
            if d.name.split("_", 1)[0] in wanted or d.name in wanted or d.name.split("_", 1)[-1] in wanted
        ]

    if not cand_dirs:
        print(f"在 {cand_root} 未找到匹配候选目录，请先运行 01_fetch_and_crop.py。")
        return 1

    summaries: list[dict[str, Any]] = []
    for d in cand_dirs:
        res = clean_single_teacher(
            cand_teacher_dir=d,
            clean_root=clean_root,
            val_sha_set=val_sha_set,
            val_dhashes=val_dhashes,
            target_k=args.target_k,
            dbscan_eps=args.dbscan_eps,
            max_per_work=args.max_per_work,
            adaptive_cap=args.adaptive_cap,
            anchor_source=args.anchor_source,
            min_det_score=args.min_det_score,
            anchor_sim_min=args.anchor_sim_min,
        )
        if res is not None:
            summaries.append(res)

    summary_json = clean_root / "clean_summary.json"
    summary_json.write_text(
        json.dumps(
            [{k: v for k, v in s.items() if k != "head_files"} for s in summaries],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    html_path = generate_check_html(clean_root, summaries, html_name=args.html_name)
    print("=" * 64)
    print(f"纯人头质检画廊已生成: {html_path}")

    if args.pack_tar:
        tar_path = pkg_dir / "faces_dataset.tar"
        t_cnt, f_cnt = pack_safe_tar(clean_root, tar_path)
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"安全人脸包已生成: {tar_path} ({t_cnt} 位老师 / {f_cnt} 张 112x112 纯人脸 / {size_mb:.2f} MB)")

    if args.pack_npy:
        c_cnt, i_cnt, npy_path = pack_safe_npy(clean_root, pkg_dir)
        size_mb = npy_path.stat().st_size / (1024 * 1024)
        print(f"安全 NPY 包已生成: {npy_path} ({c_cnt} 类 / {i_cnt} 张 / {size_mb:.2f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
