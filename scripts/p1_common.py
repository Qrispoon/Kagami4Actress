"""Phase 1 公共工具：CUDA DLL 注册、InsightFace 初始化、纯人头安全裁切与名单解析。"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

WORKSPACE = Path(__file__).resolve().parent.parent
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".ts", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

_CODE_PATTERNS = [
    re.compile(r"(fc2[-_]?(?:ppv[-_]?)?\d{5,8})", re.IGNORECASE),
    re.compile(r"(?<![a-z])([a-z]{2,6})[-_]?0*(\d{2,5})", re.IGNORECASE),
]
_DOMAIN_RE = re.compile(r"[a-z0-9]+\.(?:com|net|xyz|vip|me|tv|app|cc|org|info)", re.IGNORECASE)
_DATE_PREFIX_RE = re.compile(r"^\s*\d{2,4}[-_]\d{2}[-_]\d{2}[-_\s]*")
_SKIP_CODE_PREFIXES = {"FHD", "UHD", "HD", "SD", "CH", "UC", "MP", "MKV", "HHB", "UNC", "SUB"}


def load_project_config() -> dict[str, Any]:
    """读取 configs/project.yaml 配置。"""
    cfg_path = WORKSPACE / "configs" / "project.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def setup_cuda_dll_dirs() -> list[str]:
    """将 PyTorch 与 nvidia-*-cu12 的 DLL 目录提前注册到进程路径，确保 ONNXRuntime-GPU 正常加载。"""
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


def load_face_app(det_size: tuple[int, int] = (640, 640)):
    """按安全顺序初始化 CUDA DLL、PyTorch、ONNXRuntime 与 InsightFace buffalo_l。"""
    setup_cuda_dll_dirs()
    import torch  # noqa: F401
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    from insightface.app import FaceAnalysis

    cfg = load_project_config()
    root = WORKSPACE / cfg["paths"]["insightface_root"]
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(root),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=det_size)
    return app


def sanitize_folder_name(name: str) -> str:
    """清理 Windows 文件名非法字符，生成安全目录名。"""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name.strip())
    return cleaned.strip(" .") or "unknown"


def teacher_folder_name(row: dict[str, str]) -> str:
    """根据 roster.csv 行生成唯一标准的老师目录名，如 092_新ありな。"""
    tid = row["id"].strip().zfill(3)
    jp = sanitize_folder_name(row["name_jp"])
    return f"{tid}_{jp}"


def load_roster(roster_path: Path | None = None) -> list[dict[str, str]]:
    """读取 data/roster.csv 全量名单并附加标准目录名与展示标签。"""
    if roster_path is None:
        cfg = load_project_config()
        roster_path = WORKSPACE / cfg["paths"]["roster_csv"]
    with roster_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["folder"] = teacher_folder_name(r)
        alias_part = f" / {r['aliases']}" if r.get("aliases") else ""
        r["display"] = f"{r['folder']} | {r.get('name_zh', '')}{alias_part} ({r.get('kana', '')})"
    return rows


def _match_code_in_text(text: str) -> str:
    cleaned = _DOMAIN_RE.sub(" ", text)
    cleaned = _DATE_PREFIX_RE.sub(" ", cleaned)
    m_fc2 = _CODE_PATTERNS[0].search(cleaned)
    if m_fc2:
        digits = re.search(r"\d+", m_fc2.group(1)).group(0)
        return f"FC2-PPV-{digits}"
    for m_std in _CODE_PATTERNS[1].finditer(cleaned):
        prefix = m_std.group(1).upper()
        if prefix in _SKIP_CODE_PREFIXES:
            continue
        num = m_std.group(2)
        if len(num) >= 3:
            return f"{prefix}-{num}"
        return f"{prefix}-{num.zfill(3)}"
    return ""


def extract_video_code(path: Path) -> str:
    """从视频文件名或直接父目录提取规范番号，自动剔除站点广告域名前缀。"""
    candidates = [path.stem, path.parent.name]
    for raw_text in candidates:
        if "@" in raw_text:
            tail = raw_text.rsplit("@", 1)[-1]
            hit = _match_code_in_text(tail)
            if hit:
                return hit
        hit = _match_code_in_text(raw_text)
        if hit:
            return hit
    return sanitize_folder_name(path.stem)[:32]


def infer_hint_teacher(path: Path, roster_rows: list[dict[str, str]]) -> str:
    """根据文件路径中的中文/日文姓名提示自动匹配标准老师目录名。"""
    full_text = str(path)
    for r in roster_rows:
        names = [r.get("name_jp", ""), r.get("aliases", ""), r.get("name_zh", "")]
        for raw in names:
            for token in re.split(r"[、,/（()）\s]+", raw or ""):
                token = token.strip()
                if len(token) >= 2 and token in full_text:
                    return r["folder"]
    return ""


def crop_head_safe(
    frame_bgr: np.ndarray,
    bbox: np.ndarray | list[float],
    out_size: int = 256,
) -> np.ndarray:
    """严格裁切纯人头大头贴（绝不向下延伸至颈部以下，防止泄露敏感背景）。"""
    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    # 上方仅保留适量发际线 (+18%)，左右极窄 (+6%)，下方死卡下巴尖 (+3%)，杜绝带入身体边缘
    cx1 = max(0, int(round(x1 - 0.06 * bw)))
    cx2 = min(img_w, int(round(x2 + 0.06 * bw)))
    cy1 = max(0, int(round(y1 - 0.18 * bh)))
    cy2 = min(img_h, int(round(y2 + 0.03 * bh)))

    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)

    ch, cw = crop.shape[:2]
    scale = out_size / max(ch, cw)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    canvas = np.full((out_size, out_size, 3), 24, dtype=np.uint8)
    off_x = (out_size - new_w) // 2
    off_y = (out_size - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized
    return canvas


def compute_face_metrics(frame_bgr: np.ndarray, face: Any) -> dict[str, Any]:
    """计算清晰度、侧脸偏航角、尺度及对应考卷难度标签。"""
    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in face.bbox[:4]]
    x1_c, y1_c = max(0, x1), max(0, y1)
    x2_c, y2_c = min(img_w, x2), min(img_h, y2)
    bw = max(1, x2_c - x1_c)
    bh = max(1, y2_c - y1_c)
    min_side = min(bw, bh)

    roi = frame_bgr[y1_c:y2_c, x1_c:x2_c]
    if roi.size > 0:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray_norm = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
        lap_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    else:
        lap_var = 0.0

    pose = getattr(face, "pose", None)
    if pose is not None and len(pose) >= 3:
        pitch = float(pose[0])
        yaw = float(pose[1])
        roll = float(pose[2])
    else:
        # 5 点关键点估算水平偏航代理值
        kps = face.kps
        eye_dist = max(1.0, float(np.linalg.norm(kps[1] - kps[0])))
        eye_mid_x = float(kps[0][0] + kps[1][0]) / 2.0
        nose_offset = (float(kps[2][0]) - eye_mid_x) / eye_dist
        yaw = nose_offset * 60.0
        pitch = 0.0
        roll = 0.0

    tags: list[str] = []
    if lap_var < 90.0:
        tags.append("blur_hard")
    elif lap_var < 200.0:
        tags.append("blur_mid")
    else:
        tags.append("sharp")

    if abs(yaw) >= 20.0:
        tags.append("side_face")
    if abs(pitch) >= 18.0:
        tags.append("tilt_pitch")
    if min_side < 96:
        tags.append("small_face")
    if float(face.det_score) < 0.72:
        tags.append("low_det")

    return {
        "lap_var": round(lap_var, 2),
        "yaw": round(yaw, 2),
        "pitch": round(pitch, 2),
        "roll": round(roll, 2),
        "min_side": int(min_side),
        "det_score": round(float(face.det_score), 4),
        "tags": tags,
    }


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_112(img_bgr: np.ndarray) -> str:
    """对 112x112 对齐人脸计算 64-bit 差值感知哈希（用于辅助查重）。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"
