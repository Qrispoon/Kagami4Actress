"""V2.0 Colab L4 验收编排：缓存一致性校验 + disk/ram/mmap × bs128/256 单轮吞吐矩阵。

在 Colab L4 上由 notebooks/colab_v2_0_gate.ipynb 调用；默认跑完整 6 组：
  disk_bs128 / ram_bs128 / mmap_bs128 / disk_bs256 / ram_bs256 / mmap_bs256
每组都是 1 epoch、warmup=0（首轮即全网反传）、num_workers=4。
脚本会逐组捕获日志、检查有限 Loss、读取峰值显存，并在结尾写出 JSON + Markdown 报告。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
BUNDLE_ROOT = SCRIPT_DIR.parent

COMBOS: list[dict[str, Any]] = [
    {"tag": "disk_bs128", "cache_mode": "disk", "batch_size": 128, "needs_pack": False},
    {"tag": "ram_bs128", "cache_mode": "ram", "batch_size": 128, "needs_pack": False},
    {"tag": "mmap_bs128", "cache_mode": "mmap", "batch_size": 128, "needs_pack": True},
    {"tag": "disk_bs256", "cache_mode": "disk", "batch_size": 256, "needs_pack": False},
    {"tag": "ram_bs256", "cache_mode": "ram", "batch_size": 256, "needs_pack": False},
    {"tag": "mmap_bs256", "cache_mode": "mmap", "batch_size": 256, "needs_pack": True},
]
ALL_TAGS = [c["tag"] for c in COMBOS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V2.0 I/O gate orchestrator")
    parser.add_argument("--data-dir", type=str, default="/content/faces_train")
    parser.add_argument("--pretrained", type=str, default="/content/pretrained/model.pt")
    parser.add_argument("--config", type=str, default=str(BUNDLE_ROOT / "configs" / "v2_0_io_bench.yaml"))
    parser.add_argument("--pack-dir", type=str, default="/content/v2_0_pack")
    parser.add_argument("--output-root", type=str, default="/content/outputs_v2_0")
    parser.add_argument("--report-dir", type=str, default="/content/v2_0_report")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--run-timeout", type=int, default=1200, help="单组训练最长秒数，超时后终止并继续下一组")
    parser.add_argument("--combos", type=str, default="all", help="all 或逗号分隔的 tag，例如 disk_bs128,ram_bs128")
    parser.add_argument("--smoke-classes", type=int, default=0, help="仅本地调试用；Colab 验收必须保持 0")
    parser.add_argument("--skip-verify", action="store_true", help="本地调试：复用已生成的 pack 与校验报告")
    parser.add_argument("--verify-report", type=str, default="", help="skip-verify 时要读取的既有校验报告")
    parser.add_argument("--keep-checkpoints", action="store_true", help="保留基准产出的 *_best.pt / *_last.pt（默认删除）")
    return parser.parse_args()


def write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_capture(
    cmd: list[str],
    log_path: Path,
    timeout: int,
    cwd: Path,
) -> tuple[int | None, str, bool]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        elapsed = time.perf_counter() - t0
        output = cp.stdout or ""
        timed_out = False
        code: int | None = cp.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        raw = exc.stdout or ""
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        output = raw + f"\n[GATE] 单组运行超时 {timeout}s，已终止。\n"
        timed_out = True
        code = None
    output = output + f"\n[GATE] elapsed={elapsed:.1f}s exit={code} timeout={timed_out}\n"
    write_file(log_path, output)
    return code, output, timed_out


def load_verify(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "errors": [f"读取校验报告失败: {exc}"]}


def is_oom(output: str) -> bool:
    low = output.lower()
    return ("out of memory" in low) or ("cuda error: out of memory" in low) or ("cuda out of memory" in low)


def tail(text: str, n: int = 3000) -> str:
    return text[-n:] if len(text) > n else text


def selected_combos(value: str) -> list[dict[str, Any]]:
    if value.strip().lower() == "all":
        return COMBOS
    wanted = [x.strip() for x in value.split(",") if x.strip()]
    by_tag = {c["tag"]: c for c in COMBOS}
    bad = [x for x in wanted if x not in by_tag]
    if bad:
        raise SystemExit(f"未知 combo={bad}，可选: {ALL_TAGS}")
    return [by_tag[x] for x in wanted]


def make_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Kagami4Actress V2.0 Colab L4 验收报告")
    lines.append("")
    lines.append(f"- 生成时间：`{summary['timestamp']}`")
    lines.append(f"- 设备：`{summary['environment'].get('gpu_name', '?')}` / VRAM `{summary['environment'].get('gpu_total_mb', '?')}` MiB")
    lines.append(f"- workers：`{summary['num_workers']}` | epochs：`{summary['max_epochs']}` | smoke_classes：`{summary['smoke_classes']}`")
    verify = summary.get("verify") or {}
    lines.append(f"- 缓存一致性校验：**{'PASS' if verify.get('passed') else 'FAIL/未执行'}**")
    lines.append("")
    lines.append("## 单轮吞吐矩阵")
    lines.append("")
    lines.append("| 组 | cache | bs | 状态 | 训练 img/s | 训练秒 | eval 秒 | 总秒 | 峰值显存 MiB | steps |")
    lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for run in summary["runs"]:
        lines.append(
            "| {tag} | {cache} | {bs} | {status} | {ips} | {train} | {eval} | {total} | {vram} | {steps} |".format(
                tag=run["tag"],
                cache=run["cache_mode"],
                bs=run["batch_size"],
                status=run["status"],
                ips=run.get("avg_train_img_per_s", "-"),
                train=run.get("train_sec", "-"),
                eval=run.get("eval_sec", "-"),
                total=run.get("elapsed_sec", "-"),
                vram=run.get("peak_vram_allocated_mb", "-"),
                steps=run.get("steps_per_epoch", "-"),
            )
        )
    lines.append("")
    lines.append("## 判定")
    lines.append("")
    if summary.get("passed"):
        lines.append("- **PASS**：一致性校验通过，所有选中组均成功，Loss 有限。")
    else:
        lines.append("- **未完全通过**：见下方失败组、Loss 非有限或缺失项。")
    for note in summary.get("notes", []):
        lines.append(f"- {note}")
    failed = [r for r in summary["runs"] if r["status"] != "ok"]
    if failed:
        lines.append("")
        lines.append("## 失败组日志尾巴")
        lines.append("")
        for run in failed:
            lines.append(f"### {run['tag']}（{run['status']}）")
            lines.append("```text")
            lines.append(tail(run.get("log_tail", ""), 1600))
            lines.append("```")
    if verify and verify.get("errors"):
        lines.append("")
        lines.append("## 一致性校验错误")
        lines.append("")
        for err in verify["errors"]:
            lines.append(f"- {err}")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    pretrained = Path(args.pretrained).resolve()
    config = Path(args.config).resolve()
    pack_dir = Path(args.pack_dir).resolve()
    output_root = Path(args.output_root).resolve()
    report_dir = Path(args.report_dir).resolve()
    logs_dir = report_dir / "logs"
    histories_dir = report_dir / "histories"
    verify_report_path = (
        Path(args.verify_report).resolve() if args.verify_report else report_dir / "cache_verify.json"
    )

    for d in (output_root, report_dir, logs_dir, histories_dir):
        d.mkdir(parents=True, exist_ok=True)
    for required, label in ((data_dir, "数据目录"), (pretrained, "底模"), (config, "基准 YAML")):
        if not required.exists():
            raise SystemExit(f"{label}不存在: {required}")

    combos = selected_combos(args.combos)
    if any(c["needs_pack"] for c in combos) and not pack_dir.exists() and args.skip_verify:
        raise SystemExit(f"所选组合需要 mmap，但 pack 不存在: {pack_dir}")

    env_info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env_info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_total_mb": round(props.total_memory / 1024**2, 1),
                "cuda_version": torch.version.cuda,
            }
        )
    print(
        f"[GATE] 设备={env_info.get('gpu_name', 'cpu')} / {env_info.get('gpu_total_mb', 0)} MiB | "
        f"torch={env_info['torch']} | combos={[c['tag'] for c in combos]}"
    )

    verify_payload: dict[str, Any] | None = None
    if args.skip_verify:
        verify_payload = load_verify(verify_report_path)
        print(f"[GATE] skip_verify=True，读取既有校验报告: {verify_report_path} (found={verify_payload is not None})")
    else:
        verify_cmd = [
            sys.executable,
            "-u",
            str(SCRIPT_DIR / "verify_v2_io.py"),
            "--data-dir",
            str(data_dir),
            "--pack-dir",
            str(pack_dir),
            "--pretrained",
            str(pretrained),
            "--report",
            str(verify_report_path),
        ]
        print("[GATE] 1/2 缓存一致性校验（会生成完整 .npy 训练包）...")
        code, out, timed_out = run_capture(verify_cmd, logs_dir / "cache_verify.log", 900, BUNDLE_ROOT)
        print(out[-4000:])
        verify_payload = load_verify(verify_report_path)
        if timed_out or code != 0 or not (verify_payload or {}).get("passed"):
            print("[GATE] 缓存一致性校验未通过，停止后续训练基准。")

    runs: list[dict[str, Any]] = []
    notes: list[str] = []
    if not verify_payload:
        verify_payload = {"passed": False, "errors": ["未生成缓存校验报告"]}
    verify_block = {
        "report_path": str(verify_report_path),
        "passed": bool(verify_payload.get("passed")),
        "classes": verify_payload.get("classes"),
        "images": verify_payload.get("images"),
        "train_images": verify_payload.get("train_images"),
        "val_images": verify_payload.get("val_images"),
        "feature_consistency": verify_payload.get("feature_consistency"),
        "errors": verify_payload.get("errors", []),
    }

    def build_summary(current_runs: list[dict[str, Any]]) -> dict[str, Any]:
        all_ok = bool(verify_block["passed"]) and len(current_runs) == len(combos) and all(
            r["status"] == "ok" and r.get("losses_finite", False) for r in current_runs
        )
        return {
            "gate": "V2.0 training I/O and throughput",
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "environment": env_info,
            "data_dir": str(data_dir.resolve()),
            "pack_dir": str(pack_dir.resolve()),
            "config": str(config.resolve()),
            "num_workers": args.num_workers,
            "max_epochs": args.max_epochs,
            "smoke_classes": args.smoke_classes,
            "combos_requested": [c["tag"] for c in combos],
            "verify": verify_block,
            "runs": current_runs,
            "passed": all_ok,
            "notes": notes,
        }

    def flush_summary() -> dict[str, Any]:
        summary = build_summary(runs)
        write_file(report_dir / "V2_0_colab_gate_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
        write_file(report_dir / "V2_0_colab_gate_report.md", make_markdown(summary))
        return summary

    if not verify_block["passed"]:
        notes.append("缓存一致性校验未通过，未继续执行训练基准。")
        summary = flush_summary()
        print(f"[GATE] 中止：缓存一致性校验未通过。报告={report_dir}")
        return 1

    print("[GATE] 2/2 开始单轮吞吐矩阵 ...")
    for idx, combo in enumerate(combos, 1):
        tag = combo["tag"]
        cache_mode = combo["cache_mode"]
        bs = combo["batch_size"]
        if combo["needs_pack"] and not pack_dir.exists():
            notes.append(f"{tag} 被跳过：pack 目录不存在。")
            runs.append({**combo, "status": "skipped_no_pack", "losses_finite": False, "log_tail": ""})
            flush_summary()
            continue
        run_out = output_root / tag
        if run_out.exists():
            shutil.rmtree(run_out)
        run_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-u",
            str(SCRIPT_DIR / "train_adaface.py"),
            "--config",
            str(config),
            "--data-dir",
            str(data_dir),
            "--pretrained",
            str(pretrained),
            "--output-dir",
            str(run_out),
            "--log-csv",
            str(run_out / "train_summary.csv"),
            "--cache-mode",
            cache_mode,
            "--batch-size",
            str(bs),
            "--num-workers",
            str(args.num_workers),
            "--max-epochs",
            str(args.max_epochs),
        ]
        if args.smoke_classes > 0:
            cmd += ["--smoke-classes", str(args.smoke_classes)]
        if combo["needs_pack"]:
            cmd += ["--pack-dir", str(pack_dir)]
        print(f"[GATE] ({idx}/{len(combos)}) 运行 {tag}: cache={cache_mode} bs={bs} workers={args.num_workers}")
        t0 = time.perf_counter()
        code, out, timed_out = run_capture(cmd, logs_dir / f"{tag}.log", args.run_timeout, BUNDLE_ROOT)
        wall = round(time.perf_counter() - t0, 2)
        history_files = sorted(run_out.glob("*_history.json"))
        status = "ok" if code == 0 else ("timeout" if timed_out else ("oom" if is_oom(out) else "failed"))
        result: dict[str, Any] = {
            **combo,
            "status": status,
            "exit_code": code,
            "elapsed_sec": wall,
            "log_path": str((logs_dir / f"{tag}.log").resolve()),
            "log_tail": tail(out, 2500),
        }
        if history_files:
            history_path = history_files[0]
            try:
                history = json.loads(history_path.read_text(encoding="utf-8"))
                entries = history.get("history", [])
                losses = [e.get("loss") for e in entries if e.get("loss") is not None]
                finite = all(isinstance(loss, (int, float)) and math.isfinite(float(loss)) for loss in losses)
                train_entries = [e for e in entries if e.get("train_sec") is not None]
                train_sec = round(sum(float(e.get("train_sec", 0.0)) for e in train_entries), 2)
                eval_sec = round(sum(float(e.get("eval_sec", 0.0)) for e in train_entries), 2)
                result.update(
                    {
                        "losses_finite": finite,
                        "num_classes": history.get("num_classes"),
                        "num_train": history.get("num_train"),
                        "num_val": history.get("num_val"),
                        "steps_per_epoch": history.get("steps_per_epoch"),
                        "total_steps": history.get("total_steps"),
                        "train_sec": train_sec,
                        "eval_sec": eval_sec,
                        "avg_train_img_per_s": history.get("avg_train_img_per_s"),
                        "peak_vram_allocated_mb": history.get("peak_vram_allocated_mb"),
                        "peak_vram_reserved_mb": history.get("peak_vram_reserved_mb"),
                        "gpu_total_mb": history.get("gpu_total_mb"),
                        "gpu_name": history.get("gpu_name"),
                        "cache_info": history.get("cache_info"),
                        "history_path": str(history_path.resolve()),
                        "history_saved": str((histories_dir / f"{tag}_history.json").resolve()),
                    }
                )
                shutil.copy2(history_path, histories_dir / f"{tag}_history.json")
                summary_csv = run_out / "train_summary.csv"
                if summary_csv.exists():
                    shutil.copy2(summary_csv, histories_dir / f"{tag}_train_summary.csv")
                if status != "ok":
                    # 进程失败了但留下了未完成历史，不视为有效结果
                    result["losses_finite"] = False
            except Exception as exc:  # noqa: BLE001
                result["losses_finite"] = False
                result["history_parse_error"] = str(exc)
        else:
            result["losses_finite"] = False
            if status == "ok":
                status = "missing_history"
                result["status"] = status
        if not args.keep_checkpoints:
            for ckpt in run_out.glob("*.pt"):
                try:
                    ckpt.unlink()
                except OSError:
                    pass
        runs.append(result)
        flush_summary()
        if result["status"] == "ok":
            print(
                f"[GATE] {tag} OK | {result.get('avg_train_img_per_s')} img/s | "
                f"train={result.get('train_sec')}s | peak={result.get('peak_vram_allocated_mb')} MiB"
            )
        else:
            print(f"[GATE] {tag} {result['status']}（日志: {logs_dir / f'{tag}.log'}）")

    summary = flush_summary()
    print("=" * 72)
    print(
        f"[GATE] 完成 | passed={summary['passed']} | runs={len(runs)}/{len(combos)} | "
        f"report={report_dir / 'V2_0_colab_gate_report.md'}"
    )
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
