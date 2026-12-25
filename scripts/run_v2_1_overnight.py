"""V2.1 通宵全量无人值守总控脚本：采集 -> 隔离清洗 -> R5_05a 马甲终审 -> 验收报告与画廊。

特点：
1. 全程不覆盖 V1 的 data/raw_faces_clean/ 与已部署 FAISS 索引；
2. 每一步均支持断点续传（done.json），并实时更新 data/v2_1_overnight_progress.json；
3. 全部完成后自动运行 R5_05a 多图中心马甲终审，生成纯人头画廊与 Markdown 战报供睡醒验收。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
PY = str(WORKSPACE / ".venv" / "python.exe")
PROGRESS_FILE = WORKSPACE / "data" / "v2_1_overnight_progress.json"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_progress(state: dict) -> None:
    state["updated_at"] = _now()
    PROGRESS_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step(name: str, cmd: list[str], state: dict) -> bool:
    print("\n" + "=" * 72)
    print(f"[OVER-NIGHT] 开始阶段: {name} ({_now()})")
    print("CMD:", " ".join(cmd))
    print("=" * 72, flush=True)
    t0 = time.time()
    state["current_step"] = name
    state["steps"][name] = {"status": "running", "started_at": _now()}
    write_progress(state)

    proc = subprocess.run(cmd, cwd=str(WORKSPACE))
    elapsed = round(time.time() - t0, 1)
    ok = proc.returncode == 0
    state["steps"][name] = {
        "status": "done" if ok else f"failed(rc={proc.returncode})",
        "elapsed_sec": elapsed,
        "finished_at": _now(),
    }
    write_progress(state)
    print(f"[OVER-NIGHT] 结束阶段: {name} | rc={proc.returncode} | 耗时={elapsed}s", flush=True)
    return ok


def main() -> int:
    state = {
        "status": "running",
        "started_at": _now(),
        "current_step": "",
        "steps": {},
    }
    write_progress(state)

    pipeline = [
        (
            "1_fetch_main_543",
            [
                PY, "scripts/01_fetch_and_crop.py",
                "--teachers", "all",
                "--topup",
                "--source-mode", "swx",
                "--swx-max-works", "24",
                "--max-candidates", "240",
                "--min-candidates", "220",
                "--workers", "4",
            ],
        ),
        (
            "2_fetch_additions_200",
            [
                PY, "scripts/01_fetch_and_crop.py",
                "--teachers", "all",
                "--roster-csv", "configs/v2_positive_additions.csv",
                "--output-root", "data/v2_additions_candidates",
                "--source-mode", "swx",
                "--swx-max-works", "18",
                "--max-candidates", "180",
                "--min-candidates", "160",
                "--workers", "4",
            ],
        ),
        (
            "3_fetch_distractors_450",
            [
                PY, "scripts/01_fetch_and_crop.py",
                "--teachers", "all",
                "--roster-csv", "configs/v2_distractors_roster.csv",
                "--output-root", "data/raw_faces_distractors_candidates",
                "--source-mode", "swx",
                "--swx-max-works", "12",
                "--max-candidates", "110",
                "--min-candidates", "90",
                "--workers", "4",
            ],
        ),
        (
            "4_clean_main_543",
            [
                PY, "scripts/02_cluster_clean.py",
                "--teachers", "all",
                "--target-k", "150",
                "--max-per-work", "5",
                "--adaptive-cap",
                "--anchor-source", "gallery",
                "--min-det-score", "0.76",
                "--anchor-sim-min", "0.50",
                "--clean-root", "data/v2_main_clean",
                "--html-name", "check_v2_main.html",
            ],
        ),
        (
            "5_clean_additions_200",
            [
                PY, "scripts/02_cluster_clean.py",
                "--teachers", "all",
                "--target-k", "120",
                "--max-per-work", "5",
                "--adaptive-cap",
                "--anchor-source", "gallery",
                "--min-det-score", "0.76",
                "--anchor-sim-min", "0.50",
                "--cand-root", "data/v2_additions_candidates",
                "--clean-root", "data/v2_additions_clean",
                "--html-name", "check_v2_additions.html",
            ],
        ),
        (
            "6_clean_distractors_450",
            [
                PY, "scripts/02_cluster_clean.py",
                "--teachers", "all",
                "--target-k", "80",
                "--max-per-work", "5",
                "--min-det-score", "0.76",
                "--anchor-sim-min", "0.50",
                "--cand-root", "data/raw_faces_distractors_candidates",
                "--clean-root", "data/raw_faces_distractors",
                "--html-name", "check_v2_distractors.html",
            ],
        ),
        (
            "7_audit_and_report",
            [
                PY, "scripts/v2_pack_and_check.py",
                "--main-dir", "data/v2_main_clean",
                "--add-dir", "data/v2_additions_clean",
                "--neg-dir", "data/raw_faces_distractors",
                "--sim-thresh", "0.52",
            ],
        ),
    ]

    all_ok = True
    for name, cmd in pipeline:
        ok = run_step(name, cmd, state)
        if not ok:
            all_ok = False
            print(f"[OVER-NIGHT] 警告: 阶段 {name} 返回非零，继续执行后续独立阶段...")

    state["status"] = "completed" if all_ok else "completed_with_warnings"
    state["current_step"] = "done"
    state["finished_at"] = _now()
    write_progress(state)
    print(f"\n[OVER-NIGHT] 全部通宵阶段结束! status={state['status']} ({_now()})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
