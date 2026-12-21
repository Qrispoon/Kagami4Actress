"""Round 5（错题本数据闭环）分级补图与清洗调度脚本。

核心纪律：
1. 严守防泄露与防社死红线：补抓复用 scripts/01_fetch_and_crop.py，清洗与打包复用 scripts/02_cluster_clean.py；
2. 质检画廊 data/raw_faces_clean/check_r5_patch.html 严格仅展示 _heads/ 下的 256×256 纯人头预览；
3. P0 脏库/0图急救组在补抓前自动将旧候选备份至 data/raw_faces_candidates/_backup_r5/<folder>，
   并写入仅含 exclude_codes 的空 done.json，借 --topup 原生 seen_codes 机制屏蔽旧脏番号；
4. 默认 --mode pilot（5 人试跑）；传 --dry-run 时只打印计划，绝不触碰网络与数据目录。
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKSPACE / "scripts"
DEFAULT_TARGETS_JSON = WORKSPACE / "configs" / "r5_patch_targets.json"
DEFAULT_CLEAN_ROOT = WORKSPACE / "data" / "raw_faces_clean"
DEFAULT_CAND_ROOT = WORKSPACE / "data" / "raw_faces_candidates"
DEFAULT_VAL_ROOT = WORKSPACE / "data" / "val_hell_test"
DEFAULT_PKG_DIR = WORKSPACE / "data" / "packages"
BACKUP_DIRNAME = "_backup_r5"

MODE_TO_GROUPS = {
    "p0": ["P0_dirty_or_zero"],
    "p1": ["P1_eval_errors_and_pose"],
    "p2": ["P2_low_shot_lt30"],
    "all": ["P0_dirty_or_zero", "P1_eval_errors_and_pose", "P2_low_shot_lt30"],
}

GROUP_SHORT_LABEL = {
    "P0_dirty_or_zero": "P0 急救",
    "P1_eval_errors_and_pose": "P1 错题/姿态",
    "P2_low_shot_lt30": "P2 少图",
}

GROUP_BADGE_CLASS = {
    "P0_dirty_or_zero": "grp-p0",
    "P1_eval_errors_and_pose": "grp-p1",
    "P2_low_shot_lt30": "grp-p2",
}


def load_cluster_clean_module() -> Any:
    """按路径安全导入 scripts/02_cluster_clean.py（无顶层副作用）。"""
    mod_path = SCRIPTS_DIR / "02_cluster_clean.py"
    spec = importlib.util.spec_from_file_location("kagami_cluster_clean", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载清洗模块: {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_targets_config(cfg_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    id_map: dict[str, dict[str, Any]] = {}
    for g_key, g_val in data["groups"].items():
        for t in g_val["targets"]:
            tid = str(t["id"]).strip().zfill(3)
            if tid in id_map:
                raise ValueError(f"配置文件存在重复老师 ID: {tid}")
            entry = dict(t)
            entry["id"] = tid
            entry["group_key"] = g_key
            entry["group_label"] = g_val["label"]
            entry["strategy"] = g_val["strategy"]
            entry["params"] = dict(g_val["params"])
            id_map[tid] = entry
    return data, id_map


def select_targets(
    data: dict[str, Any],
    id_map: dict[str, dict[str, Any]],
    mode: str,
    ids_override: str,
) -> list[dict[str, Any]]:
    if ids_override.strip():
        wanted = [tok.strip().zfill(3) if tok.strip().isdigit() else tok.strip() for tok in ids_override.split(",") if tok.strip()]
        selected: list[dict[str, Any]] = []
        missing: list[str] = []
        for w in wanted:
            if w in id_map:
                selected.append(id_map[w])
            else:
                missing.append(w)
        if missing:
            raise ValueError(f"--ids 中存在未登记于 configs/r5_patch_targets.json 的 ID: {missing}")
        return selected

    if mode == "pilot":
        return [id_map[str(tid).zfill(3)] for tid in data["pilot_ids"]]

    selected = []
    for g_key in MODE_TO_GROUPS[mode]:
        for t in data["groups"][g_key]["targets"]:
            selected.append(id_map[str(t["id"]).zfill(3)])
    return selected


def prepare_p0_backup_and_seed(entry: dict[str, Any], cand_root: Path, dry_run: bool) -> None:
    """备份 P0 旧候选并写入屏蔽旧脏番号的空 done.json。"""
    folder = entry["folder"]
    teacher_dir = cand_root / folder
    backup_dir = cand_root / BACKUP_DIRNAME / folder
    exclude_codes = list(entry.get("exclude_codes", []))

    if dry_run:
        will_backup = teacher_dir.exists() and not backup_dir.exists()
        print(
            f"  [DRY-RUN P0 预处理] {folder} | 备份旧候选={will_backup} -> {backup_dir} | "
            f"屏蔽旧脏番号={exclude_codes or '无'}"
        )
        return

    if teacher_dir.exists() and not backup_dir.exists():
        backup_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(teacher_dir), str(backup_dir))
        print(f"[P0 已备份旧候选] {folder} -> {backup_dir}")
    elif teacher_dir.exists() and backup_dir.exists():
        # 已有历史备份时不再覆盖备份，仅提示当前目录将保留并参与增量重采
        print(f"[P0 备份已存在] 跳过覆盖 {backup_dir}，保留当前候选目录进行补采")

    teacher_dir.mkdir(parents=True, exist_ok=True)
    (teacher_dir / "aligned_112").mkdir(exist_ok=True)
    (teacher_dir / "heads").mkdir(exist_ok=True)
    done_file = teacher_dir / "done.json"
    if not done_file.exists():
        seed_info = {
            "teacher": folder,
            "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "works_count": len(exclude_codes),
            "work_codes": exclude_codes,
            "sites_used": [],
            "num_candidates": 0,
            "gallery_faces": 0,
            "preview_mp4_faces": 0,
            "r5_excluded_dirty_codes": exclude_codes,
        }
        done_file.write_text(json.dumps(seed_info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[P0 已播种屏蔽清单] {folder} | 屏蔽番号={exclude_codes or '无'}")


def run_fetch_group(
    group_key: str,
    entries: list[dict[str, Any]],
    params: dict[str, Any],
    workers: int,
    dry_run: bool,
) -> None:
    id_str = ",".join(e["id"] for e in entries)
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "01_fetch_and_crop.py"),
        "--teachers",
        id_str,
        "--topup",
        "--max-works",
        str(params["max_works"]),
        "--max-mp4s",
        str(params["max_mp4s"]),
        "--frames-per-video",
        str(params["frames_per_video"]),
        "--min-candidates",
        str(params["min_candidates"]),
        "--max-candidates",
        str(params["max_candidates"]),
        "--workers",
        str(workers),
    ]
    print(f"\n[补抓批次] {GROUP_SHORT_LABEL[group_key]} ({len(entries)} 人): {id_str}")
    print("  命令:", " ".join(cmd))
    if dry_run:
        return
    res = subprocess.run(cmd, cwd=str(WORKSPACE))
    if res.returncode != 0:
        raise RuntimeError(f"补抓批次 {group_key} 执行失败，退出码={res.returncode}")


def merge_clean_summary(clean_root: Path, new_summaries: list[dict[str, Any]]) -> Path:
    """按 teacher 键原地更新 clean_summary.json，绝不抹除未参与补图的其他老师记录。"""
    summary_path = clean_root / "clean_summary.json"
    existing: list[dict[str, Any]] = []
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))

    by_teacher: dict[str, dict[str, Any]] = {item["teacher"]: item for item in existing if "teacher" in item}
    for s in new_summaries:
        stripped = {k: v for k, v in s.items() if k != "head_files"}
        by_teacher[stripped["teacher"]] = stripped

    merged = [by_teacher[k] for k in sorted(by_teacher.keys())]
    summary_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def generate_r5_patch_html(clean_root: Path, records: list[dict[str, Any]]) -> Path:
    """生成专享防社死纯人头质检画廊（严格只引用 _heads/<teacher>/*.jpg）。"""
    generated_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    total_teachers = len(records)
    total_before = sum(r["clean_before"] for r in records)
    total_after = sum(r["summary"]["final_count"] for r in records)
    total_delta = total_after - total_before
    total_blocked = sum(r["summary"]["val_blocked"] for r in records)

    sections: list[str] = []
    for rec in records:
        s = rec["summary"]
        g_key = rec["group_key"]
        before_n = rec["clean_before"]
        after_n = s["final_count"]
        delta = after_n - before_n
        delta_str = f"+{delta}" if delta >= 0 else str(delta)
        delta_cls = "pill-gain" if delta > 0 else ("pill-warn" if delta < 0 else "")

        cards: list[str] = []
        for item in s.get("head_files", []):
            is_gal = item.get("source_type") == "gallery"
            badge = "剧照" if is_gal else "预览"
            badge_cls = "badge-gallery" if is_gal else "badge-mp4"
            cards.append(
                f"""
                <div class="face-card">
                  <img src="{html.escape(item['rel'])}" loading="lazy" alt="{html.escape(item.get('code', ''))}">
                  <div class="face-meta">
                    <span class="badge {badge_cls}">{badge}</span>
                    <span class="code">{html.escape(item.get('code', ''))}</span>
                    <span class="lap">L:{float(item.get('lap_var', 0.0)):.0f}</span>
                  </div>
                </div>
                """
            )
        sites_str = " / ".join(s.get("sites", [])) or "无"
        codes_str = ", ".join(s.get("codes", [])[:10]) or "无"
        warn_banner = (
            '<div class="zero-warn">⚠️ 警告：补后终选为 0 张，请检查网络、别名或从 _backup_r5 恢复！</div>'
            if after_n == 0
            else ""
        )
        sections.append(
            f"""
            <section class="teacher-block" data-name="{html.escape(s['teacher'].lower())}" data-group="{html.escape(g_key)}" data-count="{after_n}">
              <div class="teacher-header">
                <div>
                  <h2>
                    <span class="grp-tag {GROUP_BADGE_CLASS[g_key]}">{html.escape(GROUP_SHORT_LABEL[g_key])}</span>
                    {html.escape(s['teacher'])}
                  </h2>
                  <p class="sub-info">诊断：{html.escape(rec.get('reason', ''))}</p>
                  <p class="sub-info">来源站点：{html.escape(sites_str)} ｜ 采样作品：{html.escape(codes_str)}</p>
                </div>
                <div class="pills">
                  <span class="pill {delta_cls}">净图 {before_n} → {after_n} ({delta_str})</span>
                  <span class="pill">候选 {s['candidates']}</span>
                  <span class="pill pill-warn">踢杂 {s.get('dbscan_dropped', 0)}</span>
                  <span class="pill pill-safe">防泄露拦截 {s['val_blocked']}</span>
                  <span class="pill pill-main">剧照 {s.get('gallery_count', 0)} / 预览 {s.get('preview_mp4_count', 0)}</span>
                </div>
              </div>
              {warn_banner}
              <div class="face-grid">
                {''.join(cards)}
              </div>
            </section>
            """
        )

    sign = "+" if total_delta >= 0 else ""
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Kagami4Actress · Round 5 补图闭环纯人头质检画廊</title>
  <style>
    :root {{
      --bg: #0f1117; --card: #181c26; --border: #2a3040;
      --text: #e6ebf5; --muted: #98a2b3; --accent: #ff7eb6;
      --green: #3ddc97; --blue: #5aa9ff; --amber: #f7b731; --red: #ff5c77;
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
      color: var(--text); padding: 7px 12px; font-size: 13px; width: 260px; outline: none;
    }}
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
    .teacher-header h2 {{ margin: 0 0 6px 0; font-size: 18px; color: #fff; display: flex; align-items: center; gap: 8px; }}
    .grp-tag {{ font-size: 11px; padding: 2px 8px; border-radius: 6px; font-weight: 700; color: #0f1117; }}
    .grp-p0 {{ background: var(--red); }}
    .grp-p1 {{ background: var(--accent); }}
    .grp-p2 {{ background: var(--blue); }}
    .sub-info {{ margin: 2px 0; font-size: 12px; color: var(--muted); }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .pill {{
      font-size: 12px; padding: 4px 10px; border-radius: 999px;
      background: rgba(255,255,255,0.06); border: 1px solid var(--border);
    }}
    .pill-gain {{ border-color: rgba(61,220,151,0.65); color: var(--green); font-weight: 700; }}
    .pill-main {{ border-color: rgba(90,169,255,0.45); color: var(--blue); }}
    .pill-warn {{ border-color: rgba(247,183,49,0.55); color: var(--amber); }}
    .pill-safe {{ border-color: rgba(90,169,255,0.45); color: var(--blue); }}
    .zero-warn {{
      margin-bottom: 12px; padding: 8px 12px; border-radius: 8px;
      background: rgba(255,92,119,0.14); border: 1px solid rgba(255,92,119,0.45);
      color: var(--red); font-size: 13px;
    }}
    .face-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(124px, 1fr)); gap: 10px; }}
    .face-card {{ background: #11141c; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
    .face-card img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; }}
    .face-meta {{ display: flex; align-items: center; justify-content: space-between; padding: 4px 6px; font-size: 11px; color: var(--muted); gap: 4px; }}
    .badge {{ padding: 1px 5px; border-radius: 4px; font-size: 10px; color: #0f1117; font-weight: 700; }}
    .badge-gallery {{ background: var(--blue); }}
    .badge-mp4 {{ background: var(--green); }}
    .code {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h1>Kagami4Actress · Round 5 补图闭环纯人头质检画廊（防社死安全视图）</h1>
    <p>生成时间：{generated_at} ｜ 严格仅展示 _heads/ 下的 256×256 纯人头裁切图，严守《地狱考卷 v2》SHA-256 + dHash 防泄露隔离。</p>
    <div class="stats-row">
      <div class="stat-box">补图老师数<strong>{total_teachers}</strong></div>
      <div class="stat-box">净图总量变化<strong>{total_before} → {total_after} ({sign}{total_delta})</strong></div>
      <div class="stat-box">考卷泄露拦截<strong>{total_blocked}</strong></div>
    </div>
    <div class="filter-bar">
      <input id="searchBox" type="text" placeholder="按编号或姓名筛选（如 120 / 天使）..." oninput="applyFilter()">
      <button class="filter-btn active" onclick="setGrp('all', this)">全部 ({total_teachers})</button>
      <button class="filter-btn" onclick="setGrp('P0_dirty_or_zero', this)">P0 急救</button>
      <button class="filter-btn" onclick="setGrp('P1_eval_errors_and_pose', this)">P1 错题/姿态</button>
      <button class="filter-btn" onclick="setGrp('P2_low_shot_lt30', this)">P2 少图</button>
      <button class="filter-btn" onclick="setGrp('zero', this)">0 图预警</button>
    </div>
  </div>
  {''.join(sections)}
  <script>
    let curGrp = 'all';
    function setGrp(g, btn) {{
      curGrp = g;
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      applyFilter();
    }}
    function applyFilter() {{
      const q = (document.getElementById('searchBox').value || '').trim().toLowerCase();
      document.querySelectorAll('.teacher-block').forEach(sec => {{
        const name = sec.dataset.name || '';
        const grp = sec.dataset.group || '';
        const cnt = parseInt(sec.dataset.count || '0', 10);
        let ok = !q || name.includes(q);
        if (ok && curGrp === 'zero') ok = cnt === 0;
        else if (ok && curGrp !== 'all') ok = grp === curGrp;
        sec.style.display = ok ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
    out_html = clean_root / "check_r5_patch.html"
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> int:
    parser = argparse.ArgumentParser(description="Round 5 错题本数据闭环分级补图调度器")
    parser.add_argument(
        "--mode",
        choices=["pilot", "p0", "p1", "p2", "all"],
        default="pilot",
        help="执行范围（默认 pilot 5 人试跑，严守红线 2）",
    )
    parser.add_argument("--ids", type=str, default="", help="可选：自定义逗号分隔老师 ID 覆盖（须登记在配置清单内）")
    parser.add_argument("--targets-json", type=Path, default=DEFAULT_TARGETS_JSON, help="补图靶点清单路径")
    parser.add_argument("--workers", type=int, default=2, help="01_fetch_and_crop.py 并发老师线程数（保守默认 2）")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过联网补抓，仅重跑清洗与生成质检画廊")
    parser.add_argument("--skip-clean", action="store_true", help="仅补抓候选，不执行清洗与画廊生成")
    parser.add_argument("--pack-tar", action="store_true", help="验收通过后重新打包 data/packages/faces_dataset.tar")
    parser.add_argument("--dry-run", action="store_true", help="仅打印完整计划与参数，不触碰网络与数据目录")
    args = parser.parse_args()

    cfg_data, id_map = load_targets_config(args.targets_json)
    selected = select_targets(cfg_data, id_map, args.mode, args.ids)

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in selected:
        by_group[entry["group_key"]].append(entry)

    print("=" * 72)
    print(
        f"Round 5 数据闭环调度计划 | mode={args.mode} | 选中={len(selected)} 人 | "
        f"workers={args.workers} | skip_fetch={args.skip_fetch} | skip_clean={args.skip_clean} | "
        f"pack_tar={args.pack_tar} | dry_run={args.dry_run}"
    )
    print("=" * 72)
    for g_key in ["P0_dirty_or_zero", "P1_eval_errors_and_pose", "P2_low_shot_lt30"]:
        entries = by_group.get(g_key, [])
        if not entries:
            continue
        p = entries[0]["params"]
        print(
            f"\n[{GROUP_SHORT_LABEL[g_key]}] 共 {len(entries)} 人 | "
            f"策略={entries[0]['strategy']} | max_works={p['max_works']} max_mp4s={p['max_mp4s']} "
            f"frames={p['frames_per_video']} min/max_cand={p['min_candidates']}/{p['max_candidates']} target_k={p['target_k']}"
        )
        for e in entries:
            ex = f" | 屏蔽={e['exclude_codes']}" if e.get("exclude_codes") else ""
            print(f"  - {e['folder']:18s} | clean={e['clean_before']:2d} cand={e['cand_before']:3d}{ex} | {e['reason']}")

    if not args.skip_fetch:
        print("\n--- 阶段 1：补抓策略 ---")
        for g_key in ["P0_dirty_or_zero", "P1_eval_errors_and_pose", "P2_low_shot_lt30"]:
            entries = by_group.get(g_key, [])
            if not entries:
                continue
            if g_key == "P0_dirty_or_zero":
                for e in entries:
                    prepare_p0_backup_and_seed(e, DEFAULT_CAND_ROOT, dry_run=args.dry_run)
            run_fetch_group(g_key, entries, entries[0]["params"], workers=args.workers, dry_run=args.dry_run)

    if not args.skip_clean:
        print("\n--- 阶段 2：DBSCAN + K-Means 清洗与纯人头画廊 ---")
        if args.dry_run:
            for e in selected:
                print(f"  [DRY-RUN 清洗] {e['folder']} | target_k={e['params']['target_k']} | dbscan_eps=0.52")
            print(f"  [DRY-RUN 增量合并] {DEFAULT_CLEAN_ROOT / 'clean_summary.json'}")
            print(f"  [DRY-RUN 生成画廊] {DEFAULT_CLEAN_ROOT / 'check_r5_patch.html'} (仅引用 _heads/ 纯人头图)")
        else:
            cc_mod = load_cluster_clean_module()
            val_sha_set, val_dhashes = cc_mod.load_val_manifest(DEFAULT_VAL_ROOT)
            print(f"已加载考卷防泄露清单: {len(val_sha_set)} 条哈希 / {len(val_dhashes)} 条 dHash")
            html_records: list[dict[str, Any]] = []
            new_summaries: list[dict[str, Any]] = []
            for e in selected:
                cand_dir = DEFAULT_CAND_ROOT / e["folder"]
                if not cand_dir.exists():
                    print(f"[跳过清洗] 候选目录不存在: {cand_dir}")
                    continue
                res = cc_mod.clean_single_teacher(
                    cand_teacher_dir=cand_dir,
                    clean_root=DEFAULT_CLEAN_ROOT,
                    val_sha_set=val_sha_set,
                    val_dhashes=val_dhashes,
                    target_k=int(e["params"]["target_k"]),
                    dbscan_eps=0.52,
                )
                if res is None:
                    print(f"[跳过清洗] 缺少 metadata.jsonl 或 embeddings.npy: {cand_dir}")
                    continue
                if e["clean_before"] > 0 and res["final_count"] == 0:
                    print(f"⚠️ [零图回退警告] {e['folder']} 补前 {e['clean_before']} 张，补后 0 张！请立即核查！")
                new_summaries.append(res)
                html_records.append({**e, "summary": res})

            if new_summaries:
                sum_path = merge_clean_summary(DEFAULT_CLEAN_ROOT, new_summaries)
                html_path = generate_r5_patch_html(DEFAULT_CLEAN_ROOT, html_records)
                print(f"clean_summary.json 已增量合并: {sum_path} (更新 {len(new_summaries)} 位)")
                print(f"Round 5 纯人头质检画廊已生成: {html_path}")
            else:
                print("本次未产生可更新的清洗记录。")

    if args.pack_tar:
        print("\n--- 阶段 3：重打包安全 112×112 纯人脸 .tar ---")
        tar_path = DEFAULT_PKG_DIR / "faces_dataset.tar"
        if args.dry_run:
            print(f"  [DRY-RUN 打包] {DEFAULT_CLEAN_ROOT} -> {tar_path} (仅含 112×112 PNG)")
        else:
            cc_mod = load_cluster_clean_module()
            t_cnt, f_cnt = cc_mod.pack_safe_tar(DEFAULT_CLEAN_ROOT, tar_path)
            size_mb = tar_path.stat().st_size / (1024 * 1024)
            print(f"安全人脸包已重打: {tar_path} ({t_cnt} 位老师 / {f_cnt} 张 112×112 纯人脸 / {size_mb:.2f} MB)")

    print("\n[完成] Round 5 调度器执行结束。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
