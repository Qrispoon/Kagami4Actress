"""Kagami4Actress Phase 0 环境自检脚本。"""

from __future__ import annotations

import csv
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent


def setup_cuda_dll_dirs() -> list[str]:
    """将 PyTorch 与 nvidia-*-cu12 的 DLL 目录提前注册到进程路径，确保 ONNXRuntime-GPU 正确加载。"""
    added: list[str] = []
    venv_site = Path(sys.prefix) / "Lib" / "site-packages"
    candidate_dirs: list[Path] = [venv_site / "torch" / "lib"]
    nvidia_root = venv_site / "nvidia"
    if nvidia_root.exists():
        for sub in sorted(nvidia_root.iterdir()):
            bin_dir = sub / "bin"
            if bin_dir.is_dir():
                candidate_dirs.append(bin_dir)

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for d in candidate_dirs:
        if d.is_dir():
            s = str(d)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(s)
            if s not in path_parts:
                path_parts.insert(0, s)
            added.append(s)
    os.environ["PATH"] = os.pathsep.join(path_parts)
    return added


def main() -> int:
    print("=" * 68)
    print("Kagami4Actress — Phase 0 环境自检")
    print("=" * 68)

    # 1. Python 版本
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"[1/6] Python: {py_ver} | executable: {sys.executable}")
    assert sys.version_info[:2] == (3, 10), f"期望 Python 3.10，实际 {py_ver}"

    dll_dirs = setup_cuda_dll_dirs()
    print(f"      已注册 CUDA DLL 目录数: {len(dll_dirs)}")

    # 2. PyTorch & CUDA
    import torch

    cuda_ok = torch.cuda.is_available()
    print(f"[2/6] PyTorch: {torch.__version__} | CUDA available: {cuda_ok}")
    assert cuda_ok, "torch.cuda.is_available() 返回 False！"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    a = torch.randn((256, 256), device="cuda", dtype=torch.float16)
    b = torch.randn((256, 256), device="cuda", dtype=torch.float16)
    c = a @ b
    torch.cuda.synchronize()
    print(f"      GPU[0]: {gpu_name} ({vram_gb:.2f} GB) | FP16 MatMul OK (sum={float(c.sum()):.2f})")

    # 3. ONNX Runtime
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"      [警告] ort.preload_dlls() 提示: {exc}")
    providers = ort.get_available_providers()
    print(f"[3/6] ONNXRuntime: {ort.__version__} | providers: {providers}")
    assert "CUDAExecutionProvider" in providers, "未检测到 CUDAExecutionProvider！"

    # 4. 核心依赖导入与版本检查
    import albumentations
    import cv2
    import decord
    import faiss
    import gradio
    import insightface
    import numpy as np
    import pandas as pd
    import sklearn
    import yaml
    import yt_dlp
    from insightface.app import FaceAnalysis
    from insightface.utils.face_align import norm_crop  # noqa: F401

    np_major = int(np.__version__.split(".")[0])
    assert np_major < 2, f"numpy 版本须 < 2，当前为 {np.__version__}"
    ffmpeg_path = shutil.which("ffmpeg")
    assert ffmpeg_path, "未在 PATH 中找到 ffmpeg！"

    print("[4/6] 核心依赖版本:")
    print(
        f"      numpy={np.__version__} | cv2={cv2.__version__} | insightface={insightface.__version__}\n"
        f"      faiss={getattr(faiss, '__version__', 'installed')} | sklearn={sklearn.__version__} | albumentations={albumentations.__version__}\n"
        f"      decord={decord.__version__} | yt-dlp={yt_dlp.version.__version__} | gradio={gradio.__version__}\n"
        f"      pyyaml={yaml.__version__} | pandas={pd.__version__} | ffmpeg={ffmpeg_path}"
    )

    # 5. InsightFace buffalo_l GPU 加载与前向测试
    cfg_path = WORKSPACE / "configs" / "project.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    insightface_root = WORKSPACE / cfg["paths"]["insightface_root"]
    insightface_root.mkdir(parents=True, exist_ok=True)

    app = FaceAnalysis(
        name="buffalo_l",
        root=str(insightface_root),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))

    active_cuda_models = []
    for task_name, model in app.models.items():
        sess = getattr(model, "session", None)
        if sess is not None:
            m_providers = sess.get_providers()
            print(f"      InsightFace[{task_name}] active providers: {m_providers}")
            assert "CUDAExecutionProvider" in m_providers, (
                f"模型 {task_name} 未激活 CUDAExecutionProvider: {m_providers}"
            )
            active_cuda_models.append(task_name)

    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    faces = app.get(dummy_img)
    print(
        f"[5/6] InsightFace buffalo_l GPU 就绪: {len(active_cuda_models)} 个子模型均在 CUDA 上运行"
        f" | dummy 推理返回 {len(faces)} 张人脸 | norm_crop 已就绪"
    )

    # 6. 项目配置、roster.csv 与本地影片路径核查
    roster_path = WORKSPACE / cfg["paths"]["roster_csv"]
    assert roster_path.exists(), f"未找到 {roster_path}"
    with roster_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["source"] for r in rows)
    video_dir = Path(cfg["paths"]["local_video_dir"])
    video_exists = video_dir.exists()
    video_count = sum(1 for p in video_dir.iterdir() if p.is_file()) if video_exists else 0

    print(f"[6/6] 配置与数据核查:")
    print(f"      roster.csv 总计: {len(rows)} 位 -> {dict(counts)}")
    print(f"      本地影片目录: {video_dir} | exists={video_exists} | 顶层文件数={video_count}")
    assert len(rows) > 0 and video_exists

    print("=" * 68)
    print("ALL CHECKS PASSED")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
