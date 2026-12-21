"""Phase 3 Track B 生成脚本：从 Track A 分层抽取 100 张锚点脸，生成 500 张五维人工破坏压测集并输出纯人头拼图。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

WORKSPACE = p1_common.WORKSPACE

CORRUPTION_ORDER = [
    "occl_mask",
    "text_wm",
    "mosaic_lowres",
    "video_deg",
    "sns_filter",
]

CORRUPTION_META = {
    "occl_mask": {
        "zh": "物理遮挡",
        "desc": "口罩/墨镜/斜向道具硬遮挡（与 Phase 4 小方块随机擦除错开）",
    },
    "text_wm": {
        "zh": "日中文字水印",
        "desc": "CJK 斜向满屏水印与压脸双语字幕条（训练集零暴露样式）",
    },
    "mosaic_lowres": {
        "zh": "薄码与超低清",
        "desc": "12–19px 极限降采样或面部核心区马赛克方块",
    },
    "video_deg": {
        "zh": "视频极限劣化",
        "desc": "7–13px 运动模糊 + 暗光色偏噪点 + JPEG Q10–20 块效应",
    },
    "sns_filter": {
        "zh": "SNS 强美颜拉伸",
        "desc": "重度双边磨皮 + 非等比瘦脸拉伸 + 柔光滤镜调色",
    },
}

WM_TEXTS = [
    "SAMPLE",
    "無断転載禁止",
    "見本盤 SAMPLE",
    "高画質 1080P",
    "新作先行公開",
    "独占配信版",
    "字幕組 試看版",
    "DMM / MGS",
]

FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/YuGothB.ttc"),
    Path("C:/Windows/Fonts/meiryob.ttc"),
]


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray, params: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    buf.tofile(str(path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cjk_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in FONT_CANDIDATES:
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=max(8, size_px))
            except Exception:
                continue
    return ImageFont.load_default()


def stratified_sample_anchors(
    pos_samples: list[dict[str, Any]],
    total_anchors: int,
    seed: int,
) -> list[dict[str, Any]]:
    """按 Track A 的 4 个分组比例均匀抽样，并在组内按老师轮询保证高覆盖率。"""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos_samples:
        by_group[s.get("group", "unknown")].append(s)

    groups = sorted(by_group.keys())
    total_pos = len(pos_samples)
    raw_quotas = {g: total_anchors * len(by_group[g]) / total_pos for g in groups}
    quotas = {g: int(math.floor(raw_quotas[g])) for g in groups}
    remainder = total_anchors - sum(quotas.values())
    for g in sorted(groups, key=lambda x: raw_quotas[x] - quotas[x], reverse=True)[:remainder]:
        quotas[g] += 1

    selected: list[dict[str, Any]] = []
    for g in groups:
        quota = quotas[g]
        by_teacher: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in by_group[g]:
            by_teacher[s["label"]].append(s)
        teacher_names = list(by_teacher.keys())
        rng.shuffle(teacher_names)
        for t in teacher_names:
            rng.shuffle(by_teacher[t])

        picked_group: list[dict[str, Any]] = []
        round_idx = 0
        while len(picked_group) < quota:
            added_in_round = False
            for t in teacher_names:
                if round_idx < len(by_teacher[t]):
                    picked_group.append(by_teacher[t][round_idx])
                    added_in_round = True
                    if len(picked_group) >= quota:
                        break
            if not added_in_round:
                break
            round_idx += 1
        selected.extend(picked_group)

    selected.sort(key=lambda s: (s.get("group", ""), s["sample_id"]))
    return selected


def apply_occl_mask(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """维度 1：口罩/墨镜/斜向道具硬遮挡。"""
    out = img.copy()
    h, w = out.shape[:2]
    mode = str(rng.choice(["mask_lower", "sunglasses", "diagonal_bar"], p=[0.42, 0.33, 0.25]))

    if mode == "mask_lower":
        y0 = int(h * rng.uniform(0.53, 0.60))
        y1 = int(h * rng.uniform(0.92, 0.98))
        x0 = int(w * rng.uniform(0.12, 0.19))
        x1 = int(w * rng.uniform(0.81, 0.88))
        palette = [
            (236, 214, 180),  # 医用浅蓝 (BGR)
            (242, 244, 246),  # 纯白口罩
            (38, 40, 44),     # 黑口罩
            (205, 208, 215),  # 浅灰
        ]
        color = palette[int(rng.integers(0, len(palette)))]
        mask = np.zeros((h, w), dtype=np.float32)
        pts = np.array([
            [x0 + int(0.06 * w), y0],
            [(x0 + x1) // 2, y0 - int(0.04 * h)],
            [x1 - int(0.06 * w), y0],
            [x1, (y0 + y1) // 2],
            [x1 - int(0.12 * w), y1],
            [(x0 + x1) // 2, y1 + int(0.02 * h)],
            [x0 + int(0.12 * w), y1],
            [x0, (y0 + y1) // 2],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 1.0)
        k = max(3, int(round(3 * h / 112.0)) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        fill = np.full_like(out, color, dtype=np.uint8)
        # 添加细微褶皱线条
        for frac in (0.33, 0.66):
            yy = int(y0 + (y1 - y0) * frac)
            cv2.line(fill, (x0, yy), (x1, yy), tuple(max(0, c - 24) for c in color), max(1, int(round(h / 112.0))))
        alpha = mask[..., None] * float(rng.uniform(0.92, 0.99))
        out = np.clip(out * (1.0 - alpha) + fill * alpha, 0, 255).astype(np.uint8)
        return out, {"mode": mode, "y0": round(y0 / h, 2), "y1": round(y1 / h, 2)}

    if mode == "sunglasses":
        y0 = int(h * rng.uniform(0.28, 0.33))
        y1 = int(h * rng.uniform(0.45, 0.50))
        x0 = int(w * rng.uniform(0.08, 0.14))
        x1 = int(w * rng.uniform(0.86, 0.92))
        gap = max(2, int(w * 0.04))
        mid = (x0 + x1) // 2
        tint = tuple(int(c) for c in rng.choice([[24, 24, 28], [40, 28, 22], [18, 26, 42]]))
        opacity = float(rng.uniform(0.85, 0.98))
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.rectangle(mask, (x0, y0), (mid - gap, y1), 1.0, -1)
        cv2.rectangle(mask, (mid + gap, y0), (x1, y1), 1.0, -1)
        bridge_y = y0 + max(2, int((y1 - y0) * 0.28))
        cv2.rectangle(mask, (mid - gap, y0 + 1), (mid + gap, bridge_y), 1.0, -1)
        k = max(3, int(round(3 * h / 112.0)) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        fill = np.full_like(out, tint, dtype=np.uint8)
        # 镜面微高光
        cv2.line(fill, (x0 + 2, y0 + 2), (mid - gap - 4, y1 - 3), (120, 128, 138), max(1, int(round(1.5 * h / 112.0))))
        cv2.line(fill, (mid + gap + 2, y0 + 2), (x1 - 4, y1 - 3), (120, 128, 138), max(1, int(round(1.5 * h / 112.0))))
        alpha = mask[..., None] * opacity
        out = np.clip(out * (1.0 - alpha) + fill * alpha, 0, 255).astype(np.uint8)
        return out, {"mode": mode, "opacity": round(opacity, 2)}

    # diagonal_bar: 手指/马赛克条/道具斜向硬遮挡
    side_left = bool(rng.integers(0, 2))
    bar_w = int(w * rng.uniform(0.20, 0.28))
    cx = int(w * (rng.uniform(0.28, 0.42) if side_left else rng.uniform(0.58, 0.72)))
    dx = int(w * rng.uniform(-0.18, 0.18))
    pts = np.array([
        [cx - bar_w // 2, 0],
        [cx + bar_w // 2, 0],
        [cx + dx + bar_w // 2, h],
        [cx + dx - bar_w // 2, h],
    ], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask, [pts], 1.0)
    k = max(3, int(round(3 * h / 112.0)) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    bar_color = tuple(int(c) for c in rng.integers(15, 220, size=3))
    fill = np.full_like(out, bar_color, dtype=np.uint8)
    alpha = mask[..., None] * float(rng.uniform(0.88, 0.98))
    out = np.clip(out * (1.0 - alpha) + fill * alpha, 0, 255).astype(np.uint8)
    return out, {"mode": mode, "bar_width_ratio": round(bar_w / w, 2)}


def apply_text_wm(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """维度 2：日中文字水印（斜向满屏水印 + 压脸字幕条）。"""
    h, w = img.shape[:2]
    scale = h / 112.0
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    base_pil = Image.fromarray(rgb).convert("RGBA")

    style = str(rng.choice(["tiled_diag", "subtitle_plus_corner", "both"], p=[0.40, 0.35, 0.25]))
    text_main = str(rng.choice(WM_TEXTS))
    text_sub = str(rng.choice(WM_TEXTS))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if style in ("tiled_diag", "both"):
        tile_layer = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
        draw_t = ImageDraw.Draw(tile_layer)
        fsize = max(10, int(round(rng.uniform(11, 15) * scale)))
        font = load_cjk_font(fsize)
        alpha_val = int(rng.uniform(105, 165))
        step_x = max(24, int(round(68 * scale)))
        step_y = max(18, int(round(34 * scale)))
        stroke_w = max(1, int(round(1.0 * scale)))
        for yy in range(0, h * 2, step_y):
            offset = (yy // step_y % 2) * (step_x // 2)
            for xx in range(-step_x, w * 2, step_x):
                draw_t.text(
                    (xx + offset, yy),
                    text_main,
                    font=font,
                    fill=(255, 255, 255, alpha_val),
                    stroke_width=stroke_w,
                    stroke_fill=(15, 15, 20, int(alpha_val * 0.75)),
                )
        angle = float(rng.choice([-32, -24, 24, 32]))
        rotated = tile_layer.rotate(angle, resample=Image.Resampling.BILINEAR)
        cx, cy = rotated.width // 2, rotated.height // 2
        crop = rotated.crop((cx - w // 2, cy - h // 2, cx - w // 2 + w, cy - h // 2 + h))
        overlay = Image.alpha_composite(overlay, crop)

    if style in ("subtitle_plus_corner", "both"):
        draw = ImageDraw.Draw(overlay)
        bar_y0 = int(h * rng.uniform(0.62, 0.76))
        bar_h = int(h * rng.uniform(0.16, 0.22))
        bar_alpha = int(rng.uniform(125, 175))
        draw.rectangle([0, bar_y0, w, min(h, bar_y0 + bar_h)], fill=(12, 14, 18, bar_alpha))
        fsize_sub = max(10, int(round(12.5 * scale)))
        font_sub = load_cjk_font(fsize_sub)
        stroke_w = max(1, int(round(1.0 * scale)))
        text_color = (255, 232, 110, 235) if bool(rng.integers(0, 2)) else (255, 255, 255, 238)
        bbox = draw.textbbox((0, 0), text_sub, font=font_sub, stroke_width=stroke_w)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = max(2, (w - tw) // 2)
        ty = bar_y0 + max(1, (bar_h - th) // 2)
        draw.text(
            (tx, ty),
            text_sub,
            font=font_sub,
            fill=text_color,
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 220),
        )
        # 左上角标水印
        fsize_c = max(8, int(round(9.5 * scale)))
        font_c = load_cjk_font(fsize_c)
        draw.text(
            (int(4 * scale), int(4 * scale)),
            "見本 SAMPLE",
            font=font_c,
            fill=(255, 95, 125, 210),
            stroke_width=1,
            stroke_fill=(0, 0, 0, 200),
        )

    merged = Image.alpha_composite(base_pil, overlay).convert("RGB")
    out = cv2.cvtColor(np.asarray(merged), cv2.COLOR_RGB2BGR)
    return out, {"style": style, "text": text_main}


def apply_mosaic_lowres(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """维度 3：超低清像素化 / 局部薄码方块。"""
    h, w = img.shape[:2]
    mode = str(rng.choice(["global_lowres", "local_mosaic"], p=[0.55, 0.45]))
    if mode == "global_lowres":
        # 基准 112px 下缩至 12–19px（严格远低于 Phase 4 训练的 32–64px）
        tiny_base = int(rng.integers(12, 20))
        interp_up = cv2.INTER_NEAREST if float(rng.random()) < 0.65 else cv2.INTER_LINEAR
        small = cv2.resize(img, (tiny_base, tiny_base), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=interp_up)
        return out, {"mode": mode, "tiny_px": tiny_base}

    # 先轻度劣化底图再覆盖核心薄码方块
    mid_base = int(rng.integers(26, 35))
    out = cv2.resize(
        cv2.resize(img, (mid_base, mid_base), interpolation=cv2.INTER_AREA),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    region = str(rng.choice(["eyes", "lower_face", "center"]))
    if region == "eyes":
        x0, x1 = int(w * 0.14), int(w * 0.86)
        y0, y1 = int(h * 0.24), int(h * 0.50)
    elif region == "lower_face":
        x0, x1 = int(w * 0.20), int(w * 0.80)
        y0, y1 = int(h * 0.50), int(h * 0.88)
    else:
        x0, x1 = int(w * 0.22), int(w * 0.78)
        y0, y1 = int(h * 0.26), int(h * 0.74)

    block_112 = int(rng.integers(7, 11))
    roi = out[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    grid_w = max(2, int(round(rw / (block_112 * w / 112.0))))
    grid_h = max(2, int(round(rh / (block_112 * h / 112.0))))
    mosaic_roi = cv2.resize(
        cv2.resize(roi, (grid_w, grid_h), interpolation=cv2.INTER_AREA),
        (rw, rh),
        interpolation=cv2.INTER_NEAREST,
    )
    out[y0:y1, x0:x1] = mosaic_roi
    return out, {"mode": mode, "region": region, "block_112px": block_112}


def apply_video_deg(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """维度 4：定向运动模糊 + 暗光色偏噪点 + 极限 JPEG 压缩。"""
    h, w = img.shape[:2]
    scale = h / 112.0

    # 1) 定向运动模糊
    klen_112 = int(rng.choice([7, 9, 11, 13]))
    klen = max(5, int(round(klen_112 * scale)) | 1)
    angle = float(rng.uniform(0.0, 180.0))
    kernel = np.zeros((klen, klen), dtype=np.float32)
    kernel[klen // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((klen / 2.0 - 0.5, klen / 2.0 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (klen, klen))
    ksum = float(kernel.sum())
    if ksum > 1e-6:
        kernel /= ksum
    blurred = cv2.filter2D(img, -1, kernel).astype(np.float32)

    # 2) 暗光与色偏 + 高 ISO 颗粒噪声
    dark_gain = float(rng.uniform(0.42, 0.68))
    tint_bgr = np.array([
        float(rng.uniform(0.82, 1.18)),
        float(rng.uniform(0.84, 1.16)),
        float(rng.uniform(0.82, 1.18)),
    ], dtype=np.float32)
    noise_sigma = float(rng.uniform(4.5, 8.5))
    noise = rng.normal(0.0, noise_sigma, size=blurred.shape).astype(np.float32)
    degraded = np.clip(blurred * dark_gain * tint_bgr + noise, 0, 255).astype(np.uint8)

    # 3) 极限低码率 JPEG 压缩 (Q 10–20，与 Phase 4 常规 Q 40–90 错开)
    jpeg_q = int(rng.integers(10, 21))
    ok, enc = cv2.imencode(".jpg", degraded, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    if ok:
        degraded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return degraded, {
        "motion_klen_112": klen_112,
        "angle": round(angle, 1),
        "dark_gain": round(dark_gain, 2),
        "jpeg_q": jpeg_q,
    }


def apply_sns_filter(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """维度 5：强磨皮美颜 + 非等比几何瘦脸拉伸 + 柔光高光滤镜。"""
    h, w = img.shape[:2]
    scale = h / 112.0

    # 1) 双边强磨皮 + 细节抹平
    d = max(5, int(round(7 * scale)) | 1)
    smooth = cv2.bilateralFilter(img, d=d, sigmaColor=65, sigmaSpace=25)
    smooth = cv2.bilateralFilter(smooth, d=d, sigmaColor=75, sigmaSpace=25)
    smooth_weight = float(rng.uniform(0.80, 0.92))
    out = cv2.addWeighted(smooth, smooth_weight, img, 1.0 - smooth_weight, 0).astype(np.float32)

    # 2) 柔光美白与网红粉嫩/冷白偏色
    gamma = float(rng.uniform(0.68, 0.82))
    out_norm = np.power(np.clip(out / 255.0, 0.0, 1.0), gamma)
    # 轻微柔光高光混合
    glow = cv2.GaussianBlur(out_norm, (0, 0), sigmaX=max(1.5, 2.2 * scale))
    out_norm = np.clip(out_norm * 0.82 + glow * 0.24, 0.0, 1.0)
    # 提粉嫩/冷白高光色偏
    tint = np.array([
        float(rng.uniform(0.98, 1.08)),
        float(rng.uniform(0.95, 1.02)),
        float(rng.uniform(1.02, 1.10)),
    ], dtype=np.float32)
    out = np.clip(out_norm * tint * 255.0, 0, 255).astype(np.uint8)

    # 3) 非等比几何微拉伸（瘦脸横压或纵拉）
    stretch_mode = str(rng.choice(["slim_x", "tall_y"]))
    if stretch_mode == "slim_x":
        sx = float(rng.uniform(0.85, 0.92))
        sy = 1.0
    else:
        sx = 1.0
        sy = float(rng.uniform(1.08, 1.15))

    nw = max(16, int(round(w * sx)))
    nh = max(16, int(round(h * sy)))
    warped = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    # 将拉伸后主体居中贴回或居中裁剪
    if nw <= w and nh <= h:
        x0 = (w - nw) // 2
        y0 = (h - nh) // 2
        # 边缘用平滑镜像延拓填充，避免硬黑边
        pad_l = x0
        pad_r = w - nw - x0
        pad_t = y0
        pad_b = h - nh - y0
        canvas = cv2.copyMakeBorder(warped, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
    else:
        cx, cy = nw // 2, nh // 2
        x0 = max(0, cx - w // 2)
        y0 = max(0, cy - h // 2)
        canvas = warped[y0 : y0 + h, x0 : x0 + w]
        if canvas.shape[:2] != (h, w):
            canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_CUBIC)

    return canvas, {
        "smooth_weight": round(smooth_weight, 2),
        "gamma": round(gamma, 2),
        "stretch_mode": stretch_mode,
        "sx": round(sx, 2),
        "sy": round(sy, 2),
    }


CORRUPTION_FUNCS = {
    "occl_mask": apply_occl_mask,
    "text_wm": apply_text_wm,
    "mosaic_lowres": apply_mosaic_lowres,
    "video_deg": apply_video_deg,
    "sns_filter": apply_sns_filter,
}


def build_preview_collage(
    anchors: list[dict[str, Any]],
    samples_by_anchor_corr: dict[tuple[str, str], dict[str, Any]],
    val_root: Path,
    tb_root: Path,
    out_paths: list[Path],
) -> None:
    """绘制纯人头 6×6 样例拼图（1 张原图 + 5 维破坏），供远控抽查。"""
    # 每个 group 至少选 1 位不同老师，最多 6 行
    chosen: list[dict[str, Any]] = []
    seen_teachers: set[str] = set()
    for g in ["lookalike", "cross_era", "low_shot", "hard_video"]:
        for a in anchors:
            if a["group"] == g and a["label"] not in seen_teachers:
                chosen.append(a)
                seen_teachers.add(a["label"])
                break
    for a in anchors:
        if len(chosen) >= 6:
            break
        if a["label"] not in seen_teachers:
            chosen.append(a)
            seen_teachers.add(a["label"])

    cols = ["Track A 原图", "occl_mask\n物理遮挡", "text_wm\n日中文字水印", "mosaic_lowres\n薄码/超低清", "video_deg\n视频极限劣化", "sns_filter\n强美颜拉伸"]
    tile = 180
    pad = 14
    left_w = 210
    header_h = 74
    title_h = 56
    W = left_w + len(cols) * (tile + pad) + pad
    H = title_h + header_h + len(chosen) * (tile + pad) + pad

    canvas = Image.new("RGB", (W, H), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    f_title = load_cjk_font(22)
    f_head = load_cjk_font(15)
    f_row = load_cjk_font(14)
    f_sub = load_cjk_font(12)

    draw.text(
        (20, 14),
        "Kagami4Actress · Track B 五维人工破坏压测集 纯人头样例抽查 (6×6)",
        font=f_title,
        fill=(255, 166, 209),
    )

    for c_idx, col_txt in enumerate(cols):
        x = left_w + c_idx * (tile + pad) + pad
        lines = col_txt.split("\n")
        draw.text((x + 6, title_h + 10), lines[0], font=f_head, fill=(232, 236, 245))
        if len(lines) > 1:
            draw.text((x + 6, title_h + 34), lines[1], font=f_sub, fill=(154, 164, 184))

    for r_idx, anchor in enumerate(chosen):
        y = title_h + header_h + r_idx * (tile + pad)
        draw.text((18, y + 36), anchor["label"], font=f_row, fill=(255, 255, 255))
        draw.text((18, y + 62), f"组别: {anchor['group']}", font=f_sub, fill=(116, 185, 255))
        draw.text((18, y + 84), f"番号: {anchor.get('source_code', '-')}", font=f_sub, fill=(154, 164, 184))

        # Track A 原图纯人头
        orig_head = imread_unicode(val_root / anchor["head_preview_rel_path"])
        orig_pil = Image.fromarray(cv2.cvtColor(orig_head, cv2.COLOR_BGR2RGB)).resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(orig_pil, (left_w + pad, y))

        for c_idx, corr in enumerate(CORRUPTION_ORDER, start=1):
            rec = samples_by_anchor_corr[(anchor["sample_id"], corr)]
            corr_head = imread_unicode(tb_root / rec["head_preview_rel_path"])
            corr_pil = Image.fromarray(cv2.cvtColor(corr_head, cv2.COLOR_BGR2RGB)).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(corr_pil, (left_w + c_idx * (tile + pad) + pad, y))

    for op in out_paths:
        op.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(op, format="PNG")
        print(f"已生成纯人头五维拼图: {op}")


def main() -> int:
    parser = argparse.ArgumentParser(description="构建《地狱考卷 v2》Track B 500 张五维人工破坏压测集")
    parser.add_argument("--anchors", type=int, default=100, help="抽取锚点正样本数（默认 100）")
    parser.add_argument("--seed", type=int, default=20261219, help="固定随机种子")
    parser.add_argument("--out-dir", type=str, default="data/val_hell_test_track_b", help="Track B 输出目录")
    parser.add_argument(
        "--artifact-preview",
        type=str,
        default="",
        help="额外导出拼图到客户端可见 Artifact 路径",
    )
    args = parser.parse_args()

    cfg = p1_common.load_project_config()
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    tb_root = WORKSPACE / args.out_dir
    reports_dir = WORKSPACE / cfg["paths"]["reports_dir"]

    manifest_a = json.loads((val_root / "val_manifest.json").read_text(encoding="utf-8"))
    pos_samples = [s for s in manifest_a["samples"] if not s.get("is_unknown")]
    anchors = stratified_sample_anchors(pos_samples, total_anchors=args.anchors, seed=args.seed)

    group_counts = Counter(a["group"] for a in anchors)
    teacher_counts = len({a["label"] for a in anchors})
    print(f"已分层抽取锚点脸: {len(anchors)} 张，覆盖 {teacher_counts} 位高危老师 | 分组分布={dict(group_counts)}")

    tb_samples: list[dict[str, Any]] = []
    by_anchor_corr: dict[tuple[str, str], dict[str, Any]] = {}

    for a_idx, anchor in enumerate(anchors):
        img_112 = imread_unicode(val_root / anchor["rel_path"])
        head_256 = imread_unicode(val_root / anchor["head_preview_rel_path"])

        for c_idx, corr in enumerate(CORRUPTION_ORDER):
            fn = CORRUPTION_FUNCS[corr]
            sub_seed = args.seed + a_idx * 101 + c_idx * 17
            # 用同一种子同时生成 112x112 评测图与 256x256 纯人头预览图，保证破坏参数和视觉效果完全一致
            rng_eval = np.random.default_rng(sub_seed)
            out_112, params_eval = fn(img_112, rng_eval)

            rng_head = np.random.default_rng(sub_seed)
            out_256, _ = fn(head_256, rng_head)

            rel_112 = Path(corr) / f"{anchor['sample_id']}__{corr}.png"
            rel_head = Path("_heads") / corr / f"{anchor['sample_id']}__{corr}.jpg"
            imwrite_unicode(tb_root / rel_112, out_112)
            imwrite_unicode(tb_root / rel_head, out_256, [cv2.IMWRITE_JPEG_QUALITY, 93])

            rec = {
                "sample_id": f"{anchor['sample_id']}__{corr}",
                "anchor_sample_id": anchor["sample_id"],
                "label": anchor["label"],
                "is_unknown": False,
                "group": anchor["group"],
                "corruption": corr,
                "corruption_zh": CORRUPTION_META[corr]["zh"],
                "source_code": anchor.get("source_code", ""),
                "tags": anchor.get("tags", []),
                "rel_path": rel_112.as_posix(),
                "head_preview_rel_path": rel_head.as_posix(),
                "sha256": sha256_file(tb_root / rel_112),
                "params": params_eval,
                "seed": sub_seed,
            }
            tb_samples.append(rec)
            by_anchor_corr[(anchor["sample_id"], corr)] = rec

    tb_manifest = {
        "version": 2,
        "track": "Track B",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "seed": args.seed,
        "source_manifest": "data/val_hell_test/val_manifest.json",
        "tb_root": args.out_dir,
        "stats": {
            "anchor_count": len(anchors),
            "anchor_teachers": teacher_counts,
            "total_samples": len(tb_samples),
            "anchor_group_counts": dict(group_counts),
            "corruption_counts": dict(Counter(s["corruption"] for s in tb_samples)),
        },
        "corruptions": CORRUPTION_META,
        "samples": tb_samples,
    }
    tb_root.mkdir(parents=True, exist_ok=True)
    manifest_path = tb_root / "track_b_manifest.json"
    manifest_path.write_text(json.dumps(tb_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Track B 压测集已落盘: {manifest_path} (共 {len(tb_samples)} 张)")

    preview_targets = [reports_dir / "track_b_5dim_preview.png"]
    if args.artifact_preview:
        preview_targets.append(Path(args.artifact_preview))
    build_preview_collage(anchors, by_anchor_corr, val_root, tb_root, preview_targets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
