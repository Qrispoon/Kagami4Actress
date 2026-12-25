"""V2.1 第二轮深度增量补采与清洗总控脚本（冲刺 10~12 万张满血训练池）。

特性：
1. 严格沿用 V2.1 物理隔离目录，绝不覆盖 V1 的 data/raw_faces_clean/ 与已部署 FAISS 索引；
2. 全程 --topup 断点续传，已达标老师秒级跳过，精准深挖弱势正类、新增大牌正类与同域负类护盾；
3. 实时更新 data/v2_1_scale_topup_progress.json，全部完成后自动跑 R5_05a 多图中心马甲终审。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

WORKSPACE = Path(__file__).resolve().parent.parent
PY = str(WORKSPACE / ".venv" / "python.exe")
PROGRESS_FILE = WORKSPACE / "data" / "v2_1_scale_topup_progress.json"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_progress(state: dict) -> None:
    state["updated_at"] = _now()
    PROGRESS_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step(name: str, cmd: list[str], state: dict) -> bool:
    print("\n" + "=" * 72)
    print(f"[V2.1-SCALE] 开始阶段: {name} ({_now()})")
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
    print(f"[V2.1-SCALE] 结束阶段: {name} | rc={proc.returncode} | 耗时={elapsed}s", flush=True)
    return ok


def main() -> int:
    skip_main = "--skip-main" in sys.argv
    state = {
        "status": "running",
        "started_at": _now(),
        "current_step": "",
        "steps": {},
    }
    write_progress(state)

    pipeline = [
        (
            "1_topup_main_543_swx",
            [
                PY, "scripts/01_fetch_and_crop.py",
                "--teachers", "all",
                "--topup",
                "--source-mode", "swx",
                "--swx-max-works", "48",
                "--max-candidates", "280",
                "--min-candidates", "220",
                "--workers", "6",
            ],
        ),
        (
            "2_topup_additions_swx",
            [
                PY, "scripts/01_fetch_and_crop.py",
                "--teachers", "all",
                "--topup",
                "--roster-csv", "configs/v2_positive_additions.csv",
                "--output-root", "data/v2_additions_candidates",
                "--source-mode", "swx",
                "--swx-max-works", "50",
                "--max-candidates", "300",
                "--min-candidates", "240",
                "--workers", "6",
            ],
        ),
        (
            "3_topup_distractors_swx",
            [
                PY, "scripts/01_fetch_and_crop.py",
                "--teachers", "all",
                "--topup",
                "--roster-csv", "configs/v2_distractors_roster.csv",
                "--output-root", "data/raw_faces_distractors_candidates",
                "--source-mode", "swx",
                "--swx-max-works", "38",
                "--max-candidates", "220",
                "--min-candidates", "160",
                "--workers", "6",
            ],
        ),
        (
            "4_clean_main_543",
            [
                PY, "scripts/02_cluster_clean.py",
                "--teachers", "all",
                "--target-k", "175",
                "--max-per-work", "5",
                "--adaptive-cap",
                "--anchor-source", "gallery",
                "--min-det-score", "0.76",
                "--anchor-sim-min", "0.50",
                "--roster-csv", "data/roster.csv",
                "--clean-root", "data/v2_main_clean",
                "--html-name", "check_v2_main.html",
            ],
        ),
        (
            "5_clean_additions",
            [
                PY, "scripts/02_cluster_clean.py",
                "--teachers", "all",
                "--target-k", "150",
                "--max-per-work", "5",
                "--adaptive-cap",
                "--anchor-source", "gallery",
                "--min-det-score", "0.76",
                "--anchor-sim-min", "0.50",
                "--roster-csv", "configs/v2_positive_additions.csv",
                "--cand-root", "data/v2_additions_candidates",
                "--clean-root", "data/v2_additions_clean",
                "--html-name", "check_v2_additions.html",
            ],
        ),
        (
            "6_clean_distractors",
            [
                PY, "scripts/02_cluster_clean.py",
                "--teachers", "all",
                "--target-k", "90",
                "--max-per-work", "5",
                "--min-det-score", "0.76",
                "--anchor-sim-min", "0.50",
                "--roster-csv", "configs/v2_distractors_roster.csv",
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
        if skip_main and name in ("1_topup_main_543_swx", "4_clean_main_543"):
            print(f"[V2.1-SCALE] 跳过已完成主库阶段: {name}", flush=True)
            continue
        ok = run_step(name, cmd, state)
        if not ok:
            all_ok = False
            print(f"[V2.1-SCALE] 警告: 阶段 {name} 返回非零，继续执行后续独立阶段...")

    state["status"] = "completed" if all_ok else "completed_with_warnings"
    state["current_step"] = "done"
    state["finished_at"] = _now()
    write_progress(state)
    print(f"\n[V2.1-SCALE] 全部深度增量补采阶段结束! status={state['status']} ({_now()})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
