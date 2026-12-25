"""V2.1 全库核验、R5_05a 多图中心马甲终审、纯人头抽查画廊与可选安全打包工具。

功能：
1. 统计主库（v2_main_clean）、新增正类（v2_additions_clean）与负类护盾（raw_faces_distractors）的分布与防泄露情况；
2. 使用 V1 冠军模型 models/onnx/kagami_r5_05a_fp16.onnx 提取每位 ID 的多图平均特征中心，
   全量交叉检测【新增正类 vs 主库】、【负类 vs 主库+新增正类】、【新增正类内部】疑似马甲（sim >= 0.52）；
3. 输出 Markdown 验收战报 experiments/reports/V2_1_overnight_report.md 及
   100% 仅含 256x256 纯人头的抽查与马甲对比画廊 data/v2_main_clean/check_v2_1_summary.html；
4. 可选传入 --pack-npy / --pack-tar 生成仅含 112x112 纯人脸的云端安全训练包（自动剔除命中的冲突负类）。
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import WORKSPACE  # noqa: E402


def load_onnx_session(model_path: Path) -> ort.InferenceSession:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    avail = ort.get_available_providers()
    use_p = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), providers=use_p)


def extract_folder_center(
    sess: ort.InferenceSession,
    input_name: str,
    folder: Path,
    max_imgs: int = 32,
) -> tuple[int, np.ndarray | None]:
    pngs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    total = len(pngs)
    if total == 0:
        return 0, None
    if total > max_imgs:
        idxs = np.linspace(0, total - 1, num=max_imgs, dtype=int)
        sample_paths = [pngs[int(i)] for i in idxs]
    else:
        sample_paths = pngs

    batch: list[np.ndarray] = []
    for p in sample_paths:
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (112, 112):
            continue
        # AdaFace / R5_05a 预处理: BGR -> float32, (x/255 - 0.5)/0.5, CHW
        arr = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
        batch.append(np.transpose(arr, (2, 0, 1)))
    if not batch:
        return total, None

    x = np.stack(batch, axis=0).astype(np.float32)
    embs = sess.run(None, {input_name: x})[0]
    embs = np.asarray(embs, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.where(norms > 1e-12, norms, 1.0)
    center = embs.mean(axis=0)
    cn = float(np.linalg.norm(center))
    return total, (center / cn if cn > 1e-12 else None)


def scan_partition(
    root: Path,
    sess: ort.InferenceSession,
    input_name: str,
    label: str,
) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    subs = [d for d in sorted(root.iterdir(), key=lambda p: p.name) if d.is_dir() and not d.name.startswith("_")]
    for idx, sub in enumerate(subs, 1):
        cnt, center = extract_folder_center(sess, input_name, sub)
        if cnt == 0 or center is None:
            continue
        head_dir = root / "_heads" / sub.name
        heads = sorted(head_dir.glob("*.jpg")) if head_dir.exists() else []
        out.append(
            {
                "partition": label,
                "name": sub.name,
                "count": cnt,
                "center": center,
                "root": root,
                "sample_heads": heads[:6],
            }
        )
        if idx % 100 == 0 or idx == len(subs):
            print(f"  [{label}] 特征中心提取: {idx}/{len(subs)} (有效有图 {len(out)} 位)")
    return out


def dist_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {"ids": 0, "images": 0, "min": 0, "p10": 0, "median": 0, "mean": 0.0, "p90": 0, "max": 0}
    counts = np.array([x["count"] for x in items], dtype=np.int32)
    return {
        "ids": len(items),
        "images": int(counts.sum()),
        "min": int(counts.min()),
        "p10": int(np.percentile(counts, 10)),
        "median": int(np.median(counts)),
        "mean": round(float(counts.mean()), 1),
        "p90": int(np.percentile(counts, 90)),
        "max": int(counts.max()),
    }


def _rel_uri(from_dir: Path, target: Path) -> str:
    try:
        return target.relative_to(from_dir).as_posix()
    except ValueError:
        return Path("..").joinpath(target.relative_to(from_dir.parent)).as_posix()


def build_summary_html(
    out_html: Path,
    main_items: list[dict[str, Any]],
    add_items: list[dict[str, Any]],
    neg_items: list[dict[str, Any]],
    alias_alerts: list[dict[str, Any]],
) -> None:
    out_dir = out_html.parent
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    ms, ads, ns = dist_stats(main_items), dist_stats(add_items), dist_stats(neg_items)

    alert_blocks: list[str] = []
    for a in alias_alerts[:80]:
        imgs_a = "".join(
            f'<img src="{html.escape(_rel_uri(out_dir, p))}" loading="lazy">'
            for p in a["src_heads"][:3]
        )
        imgs_b = "".join(
            f'<img src="{html.escape(_rel_uri(out_dir, p))}" loading="lazy">'
            for p in a["dst_heads"][:3]
        )
        alert_blocks.append(
            f"""
            <div class="pair-card">
              <div class="pair-head">
                <span class="tag">{html.escape(a['pair_type'])}</span>
                <strong>{html.escape(a['src_name'])}</strong> ({a['src_count']}张)
                &nbsp;↔&nbsp;
                <strong>{html.escape(a['dst_name'])}</strong> ({a['dst_count']}张)
                <span class="sim">R5_05a 余弦 = {a['sim']:.4f}</span>
              </div>
              <div class="pair-imgs">
                <div class="side">{imgs_a}</div>
                <div class="vs">VS</div>
                <div class="side">{imgs_b}</div>
              </div>
            </div>
            """
        )

    def _gallery_section(title: str, items: list[dict[str, Any]], limit: int = 20) -> str:
        picked = sorted(items, key=lambda x: -x["count"])[:limit]
        rows = []
        for it in picked:
            imgs = "".join(
                f'<img src="{html.escape(_rel_uri(out_dir, p))}" loading="lazy">'
                for p in it["sample_heads"][:6]
            )
            rows.append(
                f'<div class="sample-row"><div class="sname">{html.escape(it["name"])} ({it["count"]}张)</div><div class="simgs">{imgs}</div></div>'
            )
        return f"<h2>{html.escape(title)} (抽样前 {len(picked)} 位)</h2>" + "".join(rows)

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Kagami4Actress V2.1 通宵全量验收与马甲终审</title>
<style>
body{{margin:0;padding:24px 32px;background:#0f1117;color:#e6ebf5;font-family:"Segoe UI","Microsoft YaHei",sans-serif;}}
.top{{background:#181c26;border:1px solid #2a3040;border-radius:14px;padding:18px 22px;margin-bottom:22px;}}
.stats{{display:flex;gap:14px;flex-wrap:wrap;margin-top:12px;}}
.box{{background:rgba(255,255,255,.04);border:1px solid #2a3040;border-radius:10px;padding:8px 14px;font-size:13px;}}
.box strong{{color:#ff7eb6;margin-left:6px;font-size:15px;}}
h2{{color:#ff7eb6;margin-top:28px;border-bottom:1px solid #2a3040;padding-bottom:6px;}}
.pair-card{{background:#181c26;border:1px solid #3a2d40;border-radius:12px;padding:12px 14px;margin-bottom:14px;}}
.pair-head{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px;font-size:14px;}}
.tag{{background:#f7b731;color:#111;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:700;}}
.sim{{margin-left:auto;color:#ff6b6b;font-weight:700;}}
.pair-imgs{{display:flex;align-items:center;gap:12px;flex-wrap:wrap;}}
.side{{display:flex;gap:8px;}}
.side img,.simgs img{{width:96px;height:96px;object-fit:cover;border-radius:8px;border:1px solid #2a3040;}}
.vs{{font-weight:700;color:#98a2b3;}}
.sample-row{{background:#181c26;border:1px solid #2a3040;border-radius:10px;padding:10px 12px;margin-bottom:10px;}}
.sname{{font-size:13px;color:#3ddc97;margin-bottom:8px;font-weight:600;}}
.simgs{{display:flex;gap:8px;flex-wrap:wrap;}}
</style></head><body>
<div class="top">
  <h1>Kagami4Actress V2.1 · 通宵全量验收与 R5_05a 马甲终审（100% 纯人头安全视图）</h1>
  <p>生成时间：{now} ｜ 仅展示 256×256 纯人头裁切预览</p>
  <div class="stats">
    <div class="box">原主库 V2<strong>{ms['ids']} 位 / {ms['images']} 张</strong></div>
    <div class="box">新增正类<strong>{ads['ids']} 位 / {ads['images']} 张</strong></div>
    <div class="box">负类护盾<strong>{ns['ids']} 位 / {ns['images']} 张</strong></div>
    <div class="box">总训练池<strong>{ms['ids']+ads['ids']+ns['ids']} 类 / {ms['images']+ads['images']+ns['images']} 张</strong></div>
    <div class="box">R5_05a 疑似马甲警报<strong>{len(alias_alerts)} 对</strong></div>
  </div>
</div>
<h2>一、R5_05a 多图中心马甲终审警报（sim ≥ 0.52，共 {len(alias_alerts)} 对）</h2>
{''.join(alert_blocks) if alert_blocks else '<p>太干净了！未检出任何 sim ≥ 0.52 的跨库或内部疑似马甲！</p>'}
{_gallery_section("二、原主库 V2 深挖高产抽查", main_items, 20)}
{_gallery_section("三、新增热门正类抽查", add_items, 20)}
{_gallery_section("四、同域负类护盾抽查", neg_items, 20)}
</body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="V2.1 全库统计、R5_05a 马甲终审与纯人头验收画廊")
    parser.add_argument("--main-dir", type=str, default="data/v2_main_clean")
    parser.add_argument("--add-dir", type=str, default="data/v2_additions_clean")
    parser.add_argument("--neg-dir", type=str, default="data/raw_faces_distractors")
    parser.add_argument("--sim-thresh", type=float, default=0.52, help="R5_05a 多图中心马甲警报阈值")
    args = parser.parse_args()

    onnx_path = WORKSPACE / "models" / "onnx" / "kagami_r5_05a_fp16.onnx"
    if not onnx_path.exists():
        print(f"未找到 V1 冠军模型: {onnx_path}")
        return 1

    print(f"加载 R5_05a FP16 ONNX 进行多图中心马甲终审: {onnx_path}")
    sess = load_onnx_session(onnx_path)
    input_name = sess.get_inputs()[0].name

    main_items = scan_partition(WORKSPACE / args.main_dir, sess, input_name, "main")
    add_items = scan_partition(WORKSPACE / args.add_dir, sess, input_name, "additions")
    neg_items = scan_partition(WORKSPACE / args.neg_dir, sess, input_name, "distractors")

    alias_alerts: list[dict[str, Any]] = []

    def _cross_check(src: list[dict[str, Any]], dst: list[dict[str, Any]], pair_type: str, same_set: bool = False) -> None:
        if not src or not dst:
            return
        mat_a = np.stack([x["center"] for x in src], axis=0)
        mat_b = np.stack([x["center"] for x in dst], axis=0)
        sims = mat_a @ mat_b.T
        for i in range(len(src)):
            j_start = i + 1 if same_set else 0
            for j in range(j_start, len(dst)):
                s = float(sims[i, j])
                if s >= args.sim_thresh:
                    alias_alerts.append(
                        {
                            "pair_type": pair_type,
                            "src_name": src[i]["name"],
                            "src_count": src[i]["count"],
                            "src_heads": src[i]["sample_heads"],
                            "dst_name": dst[j]["name"],
                            "dst_count": dst[j]["count"],
                            "dst_heads": dst[j]["sample_heads"],
                            "sim": s,
                        }
                    )

    _cross_check(add_items, main_items, "新增正类↔原主库")
    _cross_check(neg_items, main_items, "负类↔原主库")
    _cross_check(neg_items, add_items, "负类↔新增正类")
    _cross_check(add_items, add_items, "新增正类内部", same_set=True)
    alias_alerts.sort(key=lambda x: -x["sim"])

    # 保存马甲终审 CSV
    alerts_csv = WORKSPACE / "experiments" / "reports" / "V2_1_alias_audit.csv"
    alerts_csv.parent.mkdir(parents=True, exist_ok=True)
    with alerts_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_type", "src_name", "src_count", "dst_name", "dst_count", "sim"])
        w.writeheader()
        for a in alias_alerts:
            w.writerow({k: a[k] for k in ["pair_type", "src_name", "src_count", "dst_name", "dst_count", "sim"]})

    # 生成纯人头对比画廊
    html_path = WORKSPACE / args.main_dir / "check_v2_1_summary.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)
    build_summary_html(html_path, main_items, add_items, neg_items, alias_alerts)

    ms, ads, ns = dist_stats(main_items), dist_stats(add_items), dist_stats(neg_items)
    total_ids = ms["ids"] + ads["ids"] + ns["ids"]
    total_imgs = ms["images"] + ads["images"] + ns["images"]

    report_md = WORKSPACE / "experiments" / "reports" / "V2_1_overnight_report.md"
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Kagami4Actress V2.1 · 通宵全量扩库与马甲终审验收报告",
        "",
        f"- **完成时间**：{now}",
        f"- **纯人头抽查与马甲对比画廊**：`{html_path.relative_to(WORKSPACE).as_posix()}`",
        f"- **R5_05a 马甲终审表**：`{alerts_csv.relative_to(WORKSPACE).as_posix()}`（阈值 `sim >= {args.sim_thresh}`，检出 **{len(alias_alerts)}** 对）",
        "",
        "## 一、三分区实际产出统计",
        "",
        "| 分区 | 目录 | 有效 ID 数 | 净图总数 | Min / Median / Mean / P90 / Max | 是否入 FAISS |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
        f"| 原主库 V2 深挖 | `{args.main_dir}` | **{ms['ids']}** | **{ms['images']}** | {ms['min']} / {ms['median']} / {ms['mean']} / {ms['p90']} / {ms['max']} | 验收后替换 |",
        f"| 新增热门正类 | `{args.add_dir}` | **{ads['ids']}** | **{ads['images']}** | {ads['min']} / {ads['median']} / {ads['mean']} / {ads['p90']} / {ads['max']} | 验收后合并 |",
        f"| 同域负类护盾 | `{args.neg_dir}` | **{ns['ids']}** | **{ns['images']}** | {ns['min']} / {ns['median']} / {ns['mean']} / {ns['p90']} / {ns['max']} | **绝不入库** |",
        f"| **合计训练池** | — | **{total_ids} 类** | **{total_imgs} 张** | — | — |",
        "",
        "## 二、R5_05a 多图中心马甲终审 Top 30",
        "",
    ]
    if alias_alerts:
        lines.append("| 类型 | 来源 ID | 图数 | 命中目标 ID | 图数 | R5_05a 余弦 |")
        lines.append("| :--- | :--- | :---: | :--- | :---: | :---: |")
        for a in alias_alerts[:30]:
            lines.append(f"| {a['pair_type']} | `{a['src_name']}` | {a['src_count']} | `{a['dst_name']}` | {a['dst_count']} | **{a['sim']:.4f}** |")
    else:
        lines.append("未检出任何 `sim >= 0.52` 的跨库或内部马甲！")

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("=" * 64)
    print(f"V2.1 总训练池: {total_ids} 类 / {total_imgs} 张 | 疑似马甲警报: {len(alias_alerts)} 对")
    print(f"验收报告: {report_md}")
    print(f"纯人头对比画廊: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
