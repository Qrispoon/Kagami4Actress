"""Phase 1《地狱考卷》纯人头大头贴极简筛选审核工具（Gradio）。

防社死保障：本界面仅允许加载与展示 256x256 纯人头预裁切图（heads/），
绝不读取或展示任何原片整帧画面。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import WORKSPACE, load_project_config, load_roster  # noqa: E402
from p1_lock_manifest import build_val_manifest  # noqa: E402

CANDIDATES_DIR = WORKSPACE / "data" / "hell_candidates"
MANIFEST_JSONL = CANDIDATES_DIR / "candidates.jsonl"
VIDEO_MAP_CSV = WORKSPACE / "data" / "local_video_map.csv"

TAG_ZH = {
    "blur_hard": "重度糊图",
    "blur_mid": "轻中糊图",
    "sharp": "清晰正脸",
    "side_face": "侧脸大角度",
    "tilt_pitch": "俯仰仰拍",
    "small_face": "远景小脸",
    "low_det": "低置信难图",
    "possible_other_person": "疑似非主演/路人",
}


class ReviewStore:
    """管理候选状态、本地番号→老师记忆表、考卷归档与撤回操作。"""

    def __init__(self) -> None:
        cfg = load_project_config()
        self.val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
        self.val_root.mkdir(parents=True, exist_ok=True)
        self.roster = load_roster()
        self.folder_to_display = {r["folder"]: r["display"] for r in self.roster}
        self.folder_to_display["_unknown"] = "_unknown | 路人/未知负样本"

        self.choices: list[tuple[str, str]] = [
            ("_unknown | 路人/未知负样本", "_unknown"),
            *[(r["display"], r["folder"]) for r in self.roster],
        ]
        self.records: list[dict[str, Any]] = self._load_records()
        self.video_map_rows: dict[str, dict[str, str]] = {}
        self.video_map: dict[str, str] = self._load_video_map()
        self.history: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _load_records(self) -> list[dict[str, Any]]:
        if not MANIFEST_JSONL.exists():
            return []
        items: list[dict[str, Any]] = []
        with MANIFEST_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    def _save_records(self) -> None:
        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        with MANIFEST_JSONL.open("w", encoding="utf-8") as f:
            for item in self.records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _load_video_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        self.video_map_rows = {}
        if not VIDEO_MAP_CSV.exists():
            return mapping
        with VIDEO_MAP_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                code = row.get("code", "").strip()
                if not code:
                    continue
                self.video_map_rows[code] = dict(row)
                if row.get("teacher_folder"):
                    mapping[code] = row["teacher_folder"]
        return mapping

    def _save_video_map(self) -> None:
        VIDEO_MAP_CSV.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["code", "teacher_folder", "raw_actresses", "in_roster", "source"]
        for code, folder in self.video_map.items():
            if code in self.video_map_rows:
                self.video_map_rows[code]["teacher_folder"] = folder
            else:
                self.video_map_rows[code] = {
                    "code": code,
                    "teacher_folder": folder,
                    "raw_actresses": "",
                    "in_roster": "false" if folder == "_unknown" else "true",
                    "source": "gradio_manual",
                }
        with VIDEO_MAP_CSV.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for code in sorted(self.video_map_rows):
                row = self.video_map_rows[code]
                writer.writerow({k: row.get(k, "") for k in fieldnames})

    @staticmethod
    def _front_clear_rank(rec: dict[str, Any]) -> tuple[int, float, float]:
        """同片排序键：非疑似路人、正脸（|yaw|小）、清晰度适中者排最前，一眼更好认人。"""
        is_other = 1 if "possible_other_person" in rec.get("tags", []) else 0
        yaw_abs = abs(float(rec.get("yaw", 0.0)))
        not_frontal = 1 if yaw_abs >= 25.0 else 0
        lap_var = float(rec.get("lap_var", 0.0))
        # 偏正脸且清晰优先；其余维持清晰与时间可读性
        return (is_other, not_frontal, -min(lap_var, 800.0) + yaw_abs * 3.0)

    def pending_indices(self) -> list[int]:
        grouped: dict[str, list[int]] = {}
        for i, r in enumerate(self.records):
            if r.get("status", "pending") == "pending":
                grouped.setdefault(r.get("video_key", ""), []).append(i)
        ordered: list[int] = []
        for idxs in grouped.values():
            idxs.sort(key=lambda idx: self._front_clear_rank(self.records[idx]))
            ordered.extend(idxs)
        return ordered

    def current_index(self) -> int | None:
        pend = self.pending_indices()
        return pend[0] if pend else None

    def get_val_stats(self) -> tuple[int, int, int, Counter]:
        pos_cnt = 0
        unk_cnt = 0
        teachers: set[str] = set()
        tag_cnt: Counter = Counter()

        accepted_by_id = {
            r["candidate_id"]: r for r in self.records if r.get("status") in {"accepted", "accepted_unknown"}
        }
        for sub in self.val_root.iterdir():
            if not sub.is_dir() or (sub.name.startswith("_") and sub.name != "_unknown"):
                continue
            files = [p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
            if sub.name == "_unknown":
                unk_cnt += len(files)
            else:
                if files:
                    teachers.add(sub.name)
                pos_cnt += len(files)
            for p in files:
                rec = accepted_by_id.get(p.stem)
                if rec:
                    for t in rec.get("tags", []):
                        tag_cnt[t] += 1
        return pos_cnt, unk_cnt, len(teachers), tag_cnt

    def _suggest_teacher(self, rec: dict[str, Any]) -> str | None:
        code = rec.get("code", "")
        if code in self.video_map:
            return self.video_map[code]
        if rec.get("hint_teacher"):
            return rec["hint_teacher"]
        return None

    def _same_video_gallery(self, rec: dict[str, Any]) -> list[tuple[str, str]]:
        vkey = rec.get("video_key", "")
        cur_id = rec.get("candidate_id", "")
        others: list[tuple[tuple[int, float, float], str, str]] = []
        for item in self.records:
            if item.get("video_key") != vkey or item.get("candidate_id") == cur_id:
                continue
            hp = WORKSPACE / item["head_rel_path"]
            if hp.exists():
                badge = f"{item['timestamp_sec']}s | {item.get('status', 'pending')}"
                others.append((self._front_clear_rank(item), str(hp), badge))
        others.sort(key=lambda x: x[0])
        return [(hp, badge) for _, hp, badge in others[:8]]

    def build_view(self, flash_msg: str = "", is_warning: bool = False) -> tuple[Any, ...]:
        pos_cnt, unk_cnt, n_teachers, tag_cnt = self.get_val_stats()
        pend = self.pending_indices()

        stats_md = (
            f"### 📊 考卷实时进度\n"
            f"- **正样本已收录**：`{pos_cnt}` 张（目标 200~300） | **覆盖老师**：`{n_teachers}` 位\n"
            f"- **`_unknown` 负样本**：`{unk_cnt}` 张（目标 30~50）\n"
            f"- **当前队列待审**：`{len(pend)}` 张（总候选 `{len(self.records)}` 张）\n"
            f"- **已收录题型分布**：糊图 `{tag_cnt['blur_hard'] + tag_cnt['blur_mid']}` · "
            f"侧脸 `{tag_cnt['side_face']}` · 小脸 `{tag_cnt['small_face']}` · 清晰 `{tag_cnt['sharp']}`"
        )
        if flash_msg:
            if is_warning:
                action_md = f"<span style='color:#d93025;font-weight:700;'>{flash_msg}</span>"
            else:
                action_md = f"**{flash_msg}**"
        else:
            action_md = "👉 确认老师后点 **✅ 收入考卷**；若非名单人员可点 **🕵️ 收入 _unknown**。"

        idx = self.current_index()
        if idx is None:
            done_md = (
                "### 🎉 当前候选队列已全部审核完毕！\n"
                "可以点击下方 **🔒 生成 / 更新 val_manifest.json** 锁定哈希，或点 **🔄 重置跳过项为待审**。"
            )
            return None, [], done_md, gr.update(value=None), stats_md, action_md

        rec = self.records[idx]
        head_path = WORKSPACE / rec["head_rel_path"]
        img_val = str(head_path) if head_path.exists() else None
        gallery = self._same_video_gallery(rec)
        tags_pretty = " / ".join(TAG_ZH.get(t, t) for t in rec.get("tags", [])) or "常规"
        warn_line = (
            "\n- ⚠️ **系统提示**：该脸与同片主脸差异较大，疑似配角/路人，请确认是否为当前主演或改收 `_unknown`"
            if "possible_other_person" in rec.get("tags", [])
            else ""
        )
        info_md = (
            f"### 🪪 当前纯人头信息 (`{rec['candidate_id']}`)\n"
            f"- **来源番号**：`{rec.get('code', '')}` （片内 `{rec.get('timestamp_sec', 0)}s`） | **片名**：`{rec.get('video_name', '')}`\n"
            f"- **难度标签**：`{tags_pretty}`\n"
            f"- **客观指标**：清晰度 `lap_var={rec.get('lap_var')}` | 偏航角 `yaw={rec.get('yaw')}°` | "
            f"尺寸 `{rec.get('min_side')}px` | 检测分 `{rec.get('det_score')}`"
            f"{warn_line}"
        )
        suggested = self._suggest_teacher(rec)
        return img_val, gallery, info_md, gr.update(value=suggested), stats_md, action_md

    def accept(self, selected_teacher: str | None) -> tuple[Any, ...]:
        with self._lock:
            idx = self.current_index()
            if idx is None:
                return self.build_view("⚠️ 当前没有待审图片", is_warning=True)
            if not selected_teacher:
                gr.Warning("请先在右侧下拉框选择一位老师，或点击「🕵️ 收入 _unknown」")
                return self.build_view("⚠️ 未选择老师！请先在上方下拉框选定老师，或直接点击「🕵️ 收入 _unknown」", is_warning=True)

            rec = self.records[idx]
            aligned_src = WORKSPACE / rec["aligned_rel_path"]
            head_src = WORKSPACE / rec["head_rel_path"]
            if not aligned_src.exists():
                rec["status"] = "skipped"
                self._save_records()
                return self.build_view(f"⚠️ 找不到对齐图，已跳过: {rec['candidate_id']}", is_warning=True)

            target_dir = self.val_root / selected_teacher
            head_dst_dir = self.val_root / "_heads" / selected_teacher
            target_dir.mkdir(parents=True, exist_ok=True)
            head_dst_dir.mkdir(parents=True, exist_ok=True)

            aligned_dst = target_dir / f"{rec['candidate_id']}.png"
            head_dst = head_dst_dir / f"{rec['candidate_id']}.jpg"
            shutil.copy2(aligned_src, aligned_dst)
            if head_src.exists():
                shutil.copy2(head_src, head_dst)

            is_unk = selected_teacher == "_unknown"
            rec["status"] = "accepted_unknown" if is_unk else "accepted"
            rec["assigned_teacher"] = selected_teacher
            if not is_unk and rec.get("code") and rec["code"] != "UNKNOWN":
                self.video_map[rec["code"]] = selected_teacher
                self._save_video_map()

            self._save_records()
            self.history.append(
                {
                    "idx": idx,
                    "aligned_dst": str(aligned_dst),
                    "head_dst": str(head_dst),
                    "prev_status": "pending",
                }
            )
            label_name = self.folder_to_display.get(selected_teacher, selected_teacher)
            return self.build_view(f"✅ 已收入 `{label_name}`")

    def skip_one(self) -> tuple[Any, ...]:
        with self._lock:
            idx = self.current_index()
            if idx is None:
                return self.build_view("⚠️ 当前没有待审图片", is_warning=True)
            rec = self.records[idx]
            rec["status"] = "skipped"
            self._save_records()
            self.history.append({"idx": idx, "aligned_dst": "", "head_dst": "", "prev_status": "pending"})
            return self.build_view(f"⏭️ 已跳过 `{rec['candidate_id']}`")

    def skip_video(self) -> tuple[Any, ...]:
        with self._lock:
            idx = self.current_index()
            if idx is None:
                return self.build_view("⚠️ 当前没有待审图片", is_warning=True)
            vkey = self.records[idx].get("video_key")
            cnt = 0
            for item in self.records:
                if item.get("video_key") == vkey and item.get("status", "pending") == "pending":
                    item["status"] = "skipped"
                    cnt += 1
            self._save_records()
            return self.build_view(f"⏩ 已跳过同片剩余 `{cnt}` 张候选")

    def undo(self) -> tuple[Any, ...]:
        with self._lock:
            if not self.history:
                return self.build_view("⚠️ 没有可撤回的操作", is_warning=True)
            last = self.history.pop()
            idx = last["idx"]
            rec = self.records[idx]
            for path_str in (last.get("aligned_dst", ""), last.get("head_dst", "")):
                if path_str:
                    p = Path(path_str)
                    if p.exists():
                        p.unlink()
            rec["status"] = last.get("prev_status", "pending")
            rec["assigned_teacher"] = ""
            self._save_records()
            return self.build_view(f"⬅️ 已撤回 `{rec['candidate_id']}`，请重新筛选")

    def reset_skipped(self) -> tuple[Any, ...]:
        with self._lock:
            cnt = 0
            for item in self.records:
                if item.get("status") == "skipped":
                    item["status"] = "pending"
                    item["assigned_teacher"] = ""
                    cnt += 1
            self._save_records()
            return self.build_view(f"🔄 已将 `{cnt}` 张跳过记录重置为待审")

    def lock_manifest(self) -> tuple[Any, ...]:
        with self._lock:
            manifest = build_val_manifest(self.val_root)
            st = manifest["stats"]
            return self.build_view(
                f"🔒 已生成 `val_manifest.json` 锁定哈希！总计 `{st['total_samples']}` 张"
                f"（正样本 `{st['positive_samples']}` / `_unknown` `{st['unknown_samples']}` / 老师 `{st['num_teachers']}` 位）"
            )


def create_app(store: ReviewStore) -> gr.Blocks:
    """构建 Gradio 极简纯人头审核界面。"""
    with gr.Blocks(title="Kagami4Actress · 地狱考卷纯人头筛选器") as demo:
        gr.Markdown(
            "# 🛡️ Kagami4Actress《地狱考卷》纯人头筛选台\n"
            "仅展示 **InsightFace 预裁切纯人头大头贴**（绝无原片整帧与敏感背景），"
            "收入后自动将规范 `112×112` 对齐人脸归档至 `data/val_hell_test/`。"
        )
        stats_box = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=5):
                head_img = gr.Image(label="当前待审纯人头（256×256 安全裁切）", type="filepath", height=360)
                same_video_gallery = gr.Gallery(
                    label="同影片其他纯人头参照（辅助一眼认出主演）",
                    columns=4,
                    rows=2,
                    height=220,
                    object_fit="contain",
                )
            with gr.Column(scale=4):
                info_box = gr.Markdown()
                teacher_dd = gr.Dropdown(
                    choices=store.choices,
                    label="选择老师（支持输入中文 / 日文 / 假名 / 编号搜索）",
                    filterable=True,
                    interactive=True,
                )
                action_box = gr.Markdown()
                with gr.Row():
                    btn_accept = gr.Button("✅ 收入考卷", variant="primary", scale=2)
                    btn_unknown = gr.Button("🕵️ 收入 _unknown", variant="secondary", scale=1)
                with gr.Row():
                    btn_skip = gr.Button("⏭️ 跳过此张")
                    btn_undo = gr.Button("⬅️ 撤回上一张")
                with gr.Row():
                    btn_skip_video = gr.Button("⏩ 跳过整部片")
                    btn_reset_skipped = gr.Button("🔄 重置跳过项为待审")
                with gr.Row():
                    btn_lock = gr.Button("🔒 锁定生成 val_manifest.json", variant="stop")

        outputs = [head_img, same_video_gallery, info_box, teacher_dd, stats_box, action_box]
        demo.load(fn=lambda: store.build_view(), outputs=outputs)
        btn_accept.click(fn=store.accept, inputs=[teacher_dd], outputs=outputs)
        btn_unknown.click(fn=lambda: store.accept("_unknown"), outputs=outputs)
        btn_skip.click(fn=store.skip_one, outputs=outputs)
        btn_undo.click(fn=store.undo, outputs=outputs)
        btn_skip_video.click(fn=store.skip_video, outputs=outputs)
        btn_reset_skipped.click(fn=store.reset_skipped, outputs=outputs)
        btn_lock.click(fn=store.lock_manifest, outputs=outputs)

    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="启动 Phase 1 Gradio 纯人头审核页")
    parser.add_argument("--port", type=int, default=7860, help="本地监听端口")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="监听地址")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动弹出浏览器标签页")
    args = parser.parse_args()

    store = ReviewStore()
    demo = create_app(store)
    allowed = [
        str(CANDIDATES_DIR / "heads"),
        str(store.val_root / "_heads"),
    ]
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=not args.no_browser,
        allowed_paths=allowed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
