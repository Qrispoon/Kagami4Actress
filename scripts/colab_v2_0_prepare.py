"""Colab 端 V2.0 验收前置：把纯人脸 tar 解到 /content/faces_train，并准备 AdaFace IR-101 底模。"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def count_dataset(data_dir: Path) -> tuple[int, int]:
    if not data_dir.exists():
        return 0, 0
    class_dirs = [d for d in sorted(data_dir.iterdir()) if d.is_dir() and not d.name.startswith("_")]
    images = sum(
        1
        for d in class_dirs
        for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return len(class_dirs), images


def ensure_pretrained(pretrained_local: Path, pretrained_drive: Path) -> None:
    if pretrained_local.exists() and pretrained_local.stat().st_size > 100 * 1024 * 1024:
        print(f"[底模] 本地已存在: {pretrained_local}")
        return
    pretrained_local.parent.mkdir(parents=True, exist_ok=True)
    if pretrained_drive.exists() and pretrained_drive.stat().st_size > 100 * 1024 * 1024:
        print(f"[底模] 从 Drive 复制: {pretrained_drive}")
        shutil.copy2(pretrained_drive, pretrained_local)
    else:
        print("[底模] Drive 未提供，正在从 Hugging Face 下载 AdaFace IR-101 (WebFace12M) ...")
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
            from huggingface_hub import hf_hub_download  # type: ignore

        hf_local = Path("/content/hf_adaface")
        hf_local.mkdir(parents=True, exist_ok=True)
        dl_path = hf_hub_download(
            repo_id="minchul/cvlface_adaface_ir101_webface12m",
            filename="pretrained_model/model.pt",
            local_dir=str(hf_local),
        )
        shutil.copy2(dl_path, pretrained_local)
        pretrained_drive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pretrained_local, pretrained_drive)
        print(f"[底模] 已下载并回存 Drive: {pretrained_drive}")
    if not pretrained_local.exists() or pretrained_local.stat().st_size <= 100 * 1024 * 1024:
        raise RuntimeError(f"底模文件异常: {pretrained_local}")


def main() -> int:
    parser = argparse.ArgumentParser(description="V2.0 Colab 验收数据/底模准备")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/Kagami4Actress")
    parser.add_argument("--data-dir", type=str, default="/content/faces_train")
    parser.add_argument("--expected-teachers", type=int, default=541)
    parser.add_argument("--expected-images", type=int, default=23794)
    parser.add_argument("--pretrained", type=str, default="/content/pretrained/model.pt")
    parser.add_argument("--local-tar", type=str, default="/content/faces_dataset.tar")
    args = parser.parse_args()

    drive_root = Path(args.drive_root)
    data_dir = Path(args.data_dir)
    tar_drive = drive_root / "faces_dataset.tar"
    tar_local = Path(args.local_tar)
    if not tar_drive.exists():
        raise FileNotFoundError(f"Drive 缺少纯人脸包: {tar_drive}（V2.0 验收用现有 V1 包 541 位 / 23,794 张）")

    sig_file = data_dir / ".extract_done"
    sig = str(tar_drive.stat().st_size)
    cached = sig_file.read_text(encoding="utf-8").strip() if sig_file.exists() else ""
    if cached != sig or not data_dir.exists():
        print(f"[数据] 解压 {tar_drive} -> {data_dir}（已复制到 /content 本地再解压）...")
        shutil.copy2(tar_drive, tar_local)
        if data_dir.exists():
            shutil.rmtree(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        # 手动逐成员写文件：只允许普通文件/目录、拒绝路径穿越，避免 tarfile 在 Windows 上
        # 继承异常目录权限影响后续写盘；Linux/Colab 行为一致。
        root = data_dir.resolve()
        with tarfile.open(tar_local, "r") as tf:
            for member in tf.getmembers():
                target = (data_dir / member.name).resolve()
                if target != root and root not in target.parents:
                    raise RuntimeError(f"tar 内存在越权路径: {member.name}")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        raise RuntimeError(f"无法读取 tar 成员: {member.name}")
                    with target.open("wb") as dst, src:
                        shutil.copyfileobj(src, dst)
                else:
                    raise RuntimeError(f"tar 内出现非常规成员（链接/设备）: {member.name}")
        sig_file.write_text(sig, encoding="utf-8")
    else:
        print(f"[数据] 已存在同版本解压结果，跳过解压: {data_dir}")

    teachers, images = count_dataset(data_dir)
    print(f"[数据] 实际：{teachers} 位 / {images} 张")
    if (teachers, images) != (args.expected_teachers, args.expected_images):
        raise RuntimeError(
            f"数据包不符合 V2.0 基准预期：当前 {teachers} 位 / {images} 张，"
            f"预期 {args.expected_teachers} 位 / {args.expected_images} 张。"
            "请确认 Drive 中放的是 V1 Round 5 最终 faces_dataset.tar。"
        )

    ensure_pretrained(Path(args.pretrained), drive_root / "pretrained" / "model.pt")
    print("[准备] 数据与底模均已就绪。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
