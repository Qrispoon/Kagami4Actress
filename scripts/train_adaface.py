"""Kagami4Actress Phase 4 配置驱动微调引擎：支持 AdaFace / Sub-center ArcFace、两阶段解冻、冻结 BN 保护与内部检索验证。"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import adaface_backbone  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# V2.0 打包数据约定：images_uint8.npy = (N, 112, 112, 3) uint8 BGR；labels.npy = (N,) int。
# meta 里提供与标签下标严格一致的 class_names 列表；V2.1 的 --pack-npy 将按此契约产出。
PACK_IMAGE_CANDIDATES = ("images_uint8.npy", "faces_v2_uint8.npy")
PACK_LABEL_CANDIDATES = ("labels.npy", "labels_v2.npy")
PACK_META_CANDIDATES = ("meta_v2.json", "pack_meta.json", "classes.json")
V1_R5_TOTAL_STEPS = 4175
CACHE_MODES = ("disk", "ram", "mmap")

# IResNet-101 body 共有 49 个残差块（Stage 1: 3, Stage 2: 13, Stage 3: 30, Stage 4: 3）
IR101_STAGE_STARTS = {
    "stage4": 46,
    "stage3_4": 16,
    "stage2_3_4": 3,
    "all": 0,
}

# 预设三档温和增强参数（刻意与 Track B 五维破坏错开参数区间，防止背题）
AUG_PRESETS: dict[str, dict[str, float]] = {
    "light": {
        "color_p": 0.45,
        "downscale_p": 0.25,
        "blur_p": 0.15,
        "jpeg_p": 0.25,
        "cutout_p": 0.15,
        "brightness": 0.12,
        "contrast": 0.12,
        "saturation": 0.10,
    },
    "medium": {
        "color_p": 0.65,
        "downscale_p": 0.40,
        "blur_p": 0.25,
        "jpeg_p": 0.40,
        "cutout_p": 0.25,
        "brightness": 0.18,
        "contrast": 0.18,
        "saturation": 0.16,
    },
    "heavy": {
        "color_p": 0.80,
        "downscale_p": 0.55,
        "blur_p": 0.35,
        "jpeg_p": 0.55,
        "cutout_p": 0.35,
        "brightness": 0.24,
        "contrast": 0.24,
        "saturation": 0.22,
    },
    # V2.2 新增：针对真实视频截图退化（色度子采样、轻度运动/失焦模糊、轻微噪点与色温偏移），
    # 参数区间刻意与 Track B 极限五维破坏错开，严防背题
    "video_robust": {
        "color_p": 0.70,
        "downscale_p": 0.45,
        "blur_p": 0.30,
        "jpeg_p": 0.48,
        "cutout_p": 0.25,
        "gamma_wb_p": 0.35,
        "chroma_p": 0.35,
        "noise_p": 0.30,
        "brightness": 0.18,
        "contrast": 0.18,
        "saturation": 0.16,
    },
}

TRAIN_LOG_FIELDS = [
    "exp_id",
    "round",
    "arch",
    "loss_type",
    "subcenter_k",
    "margin",
    "unfreeze_stage",
    "backbone_lr",
    "head_lr",
    "aug_level",
    "sampler",
    "epochs_run",
    "best_epoch",
    "epoch0_val_top1",
    "epoch0_hard_top1",
    "best_val_top1",
    "best_val_top5",
    "best_hard_top1",
    "best_hard_gap",
    "best_select_score",
    "num_classes",
    "num_train",
    "num_val",
    "elapsed_sec",
    "ckpt_path",
    "last_ckpt_path",
    "timestamp",
    "cache_mode",
    "steps_per_epoch",
    "total_steps",
    "avg_train_img_per_s",
    "peak_vram_allocated_mb",
    "cudnn_benchmark",
]


def set_global_seed(seed: int) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def imread_unicode(path: Path) -> np.ndarray:
    """Unicode 路径安全读取 BGR 图像（兼容日文/中文文件夹名）。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def bgr_to_normalized_tensor(bgr: np.ndarray) -> torch.Tensor:
    """严格对齐 03_eval_and_report.py 与 model.yaml：BGR->RGB 并归一化到 [-1, 1]。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb / 255.0 - 0.5) / 0.5
    chw = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)))
    return torch.from_numpy(chw)


class FaceTrainAugmentor:
    """温和影片级数据增强器（参数刻意与 Track B 五维破坏错开，严防背题）。"""

    def __init__(self, level: str = "medium") -> None:
        if level not in AUG_PRESETS:
            raise ValueError(f"未知增强档位: {level}，可选: {list(AUG_PRESETS)}")
        self.level = level
        self.p = AUG_PRESETS[level]

    def _color_jitter(self, bgr: np.ndarray) -> np.ndarray:
        """温和亮度、对比度与饱和度微调。"""
        img = bgr.astype(np.float32)
        b_delta = random.uniform(-self.p["brightness"], self.p["brightness"]) * 255.0
        c_factor = random.uniform(1.0 - self.p["contrast"], 1.0 + self.p["contrast"])
        img = (img - 127.5) * c_factor + 127.5 + b_delta
        img = np.clip(img, 0, 255)

        if random.random() < 0.7:
            hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
            s_factor = random.uniform(1.0 - self.p["saturation"], 1.0 + self.p["saturation"])
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_factor, 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def _mild_downscale(bgr: np.ndarray) -> np.ndarray:
        """温和下采样再放大：锁定 32–72px，与 Track B 的 12–19px 极限像素化错开。"""
        h, w = bgr.shape[:2]
        side = random.randint(32, 72)
        small = cv2.resize(bgr, (side, side), interpolation=cv2.INTER_AREA)
        interp = cv2.INTER_LINEAR if random.random() < 0.6 else cv2.INTER_CUBIC
        return cv2.resize(small, (w, h), interpolation=interp)

    @staticmethod
    def _mild_gaussian_blur(bgr: np.ndarray) -> np.ndarray:
        """轻微高斯模糊（核 3 或 5），不做 Track B 的定向强运动模糊。"""
        ksize = random.choice([3, 5])
        sigma = random.uniform(0.4, 1.3)
        return cv2.GaussianBlur(bgr, (ksize, ksize), sigmaX=sigma)

    @staticmethod
    def _mild_jpeg(bgr: np.ndarray) -> np.ndarray:
        """中轻度 JPEG 压缩：质量 40–88，与 Track B 的 Q10–20 极限块效应错开。"""
        quality = random.randint(40, 88)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        dec = np.asarray(Image.open(buf).convert("RGB"))
        return cv2.cvtColor(dec, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _small_cutout(bgr: np.ndarray) -> np.ndarray:
        """小方块随机擦除（占图面积 4%–14%），填充均值灰，不模拟口罩/墨镜语义遮挡。"""
        out = bgr.copy()
        h, w = out.shape[:2]
        area = h * w
        target_area = random.uniform(0.04, 0.14) * area
        aspect = random.uniform(0.6, 1.6)
        rh = max(6, min(h // 2, int(round(math.sqrt(target_area * aspect)))))
        rw = max(6, min(w // 2, int(round(math.sqrt(target_area / aspect)))))
        y0 = random.randint(0, h - rh)
        x0 = random.randint(0, w - rw)
        mean_val = out.mean(axis=(0, 1)).astype(np.uint8)
        out[y0 : y0 + rh, x0 : x0 + rw] = mean_val
        return out

    @staticmethod
    def _mild_gamma_wb(bgr: np.ndarray) -> np.ndarray:
        """轻度色温与伽马偏移（模拟室内暖黄/冷白光，不碰 Track B 极端曝光）。"""
        gamma = random.uniform(0.82, 1.22)
        inv = 1.0 / gamma
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** inv) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(bgr, lut).astype(np.float32)
        gains = np.array([random.uniform(0.90, 1.10), random.uniform(0.95, 1.05), random.uniform(0.90, 1.10)], dtype=np.float32)
        return np.clip(out * gains[None, None, :], 0, 255).astype(np.uint8)

    @staticmethod
    def _mild_chroma_subsample(bgr: np.ndarray) -> np.ndarray:
        """模拟视频 YUV 4:2:0 色度子采样与轻微压缩涂抹。"""
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        h, w = ycrcb.shape[:2]
        small_cr = cv2.resize(ycrcb[:, :, 1], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        small_cb = cv2.resize(ycrcb[:, :, 2], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        ycrcb[:, :, 1] = cv2.resize(small_cr, (w, h), interpolation=cv2.INTER_LINEAR)
        ycrcb[:, :, 2] = cv2.resize(small_cb, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    @staticmethod
    def _mild_sensor_noise(bgr: np.ndarray) -> np.ndarray:
        """轻微视频传感器颗粒噪点（sigma=2~6）。"""
        sigma = random.uniform(2.0, 6.0)
        noise = np.random.normal(0.0, sigma, bgr.shape).astype(np.float32)
        return np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    @staticmethod
    def _video_downscale(bgr: np.ndarray) -> np.ndarray:
        """视频流下采样（26–68px，仍与 Track B 的 12–19px 极限马赛克保持安全间隔）。"""
        h, w = bgr.shape[:2]
        side = random.randint(26, 68)
        small = cv2.resize(bgr, (side, side), interpolation=cv2.INTER_AREA)
        interp = cv2.INTER_LINEAR if random.random() < 0.7 else cv2.INTER_CUBIC
        return cv2.resize(small, (w, h), interpolation=interp)

    @staticmethod
    def _video_jpeg(bgr: np.ndarray) -> np.ndarray:
        """视频码率风格 JPEG 压缩（Q28–78，与 Track B Q10–20 错开）。"""
        quality = random.randint(28, 78)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        dec = np.asarray(Image.open(buf).convert("RGB"))
        return cv2.cvtColor(dec, cv2.COLOR_RGB2BGR)

    def __call__(self, bgr: np.ndarray, idx: int = 0) -> torch.Tensor:
        out = bgr
        if out.shape[:2] != (112, 112):
            out = cv2.resize(out, (112, 112), interpolation=cv2.INTER_LINEAR)

        # 必选基础扰动：水平翻转
        if random.random() < 0.5:
            out = cv2.flip(out, 1)

        if random.random() < self.p["color_p"]:
            out = self._color_jitter(out)
        if self.level == "video_robust":
            if random.random() < self.p.get("gamma_wb_p", 0.35):
                out = self._mild_gamma_wb(out)
            if random.random() < self.p.get("chroma_p", 0.35):
                out = self._mild_chroma_subsample(out)
            if random.random() < self.p["downscale_p"]:
                out = self._video_downscale(out)
            if random.random() < self.p["blur_p"]:
                out = self._mild_gaussian_blur(out)
            if random.random() < self.p.get("noise_p", 0.30):
                out = self._mild_sensor_noise(out)
            if random.random() < self.p["jpeg_p"]:
                out = self._video_jpeg(out)
        else:
            if random.random() < self.p["downscale_p"]:
                out = self._mild_downscale(out)
            if random.random() < self.p["blur_p"]:
                out = self._mild_gaussian_blur(out)
            if random.random() < self.p["jpeg_p"]:
                out = self._mild_jpeg(out)
        if random.random() < self.p["cutout_p"]:
            out = self._small_cutout(out)

        return bgr_to_normalized_tensor(out)


class DeterministicHardValAugmentor:
    """确定性内部劣化验证增强器（顶层类以兼容 Windows DataLoader pickle；参数刻意与 Track B 错开防背题）。"""

    def __init__(self, seed: int = 2026) -> None:
        self.seed = int(seed)

    def __call__(self, bgr: np.ndarray, idx: int = 0) -> torch.Tensor:
        # 使用基于 seed 和样本索引的独立局部 RNG，确保每个 Epoch 对同一张验证图施加完全一致的劣化
        rng = random.Random(self.seed * 1000003 + int(idx))
        out = bgr
        if out.shape[:2] != (112, 112):
            out = cv2.resize(out, (112, 112), interpolation=cv2.INTER_LINEAR)

        # 1) 轻度亮度与对比度扰动（brightness ±0.16, contrast 1±0.16）
        img_f = out.astype(np.float32)
        b_delta = rng.uniform(-0.16, 0.16) * 255.0
        c_factor = rng.uniform(0.84, 1.16)
        img_f = (img_f - 127.5) * c_factor + 127.5 + b_delta
        out = np.clip(img_f, 0, 255).astype(np.uint8)

        # 2) 中度降采样再放大（22–36px，刻意与 Track B 的 12–19px 极限马赛克错开）
        h, w = out.shape[:2]
        side = rng.randint(22, 36)
        small = cv2.resize(out, (side, side), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        # 3) 高斯模糊（核 3 或 5，sigma 0.7–1.6，刻意与 Track B 的 7–13px 运动模糊错开）
        ksize = rng.choice([3, 5])
        sigma = rng.uniform(0.7, 1.6)
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=sigma)

        # 4) 中度 JPEG 压缩（Q25–45，刻意与 Track B 的 Q10–20 极限块效应错开）
        quality = rng.randint(25, 45)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        dec = np.asarray(Image.open(buf).convert("RGB"))
        out = cv2.cvtColor(dec, cv2.COLOR_RGB2BGR)

        # 5) 50% 概率小方块均值灰擦除（占图面积 8%–16%，不模拟口罩/墨镜语义遮挡）
        if rng.random() < 0.50:
            area = h * w
            target_area = rng.uniform(0.08, 0.16) * area
            aspect = rng.uniform(0.6, 1.6)
            rh = max(6, min(h // 2, int(round(math.sqrt(target_area * aspect)))))
            rw = max(6, min(w // 2, int(round(math.sqrt(target_area / aspect)))))
            y0 = rng.randint(0, h - rh)
            x0 = rng.randint(0, w - rw)
            mean_val = out.mean(axis=(0, 1)).astype(np.uint8)
            out[y0 : y0 + rh, x0 : x0 + rw] = mean_val

        return bgr_to_normalized_tensor(out)


def prepare_bgr_sample(
    bgr: np.ndarray,
    augmentor: FaceTrainAugmentor | DeterministicHardValAugmentor | None,
    idx: int = 0,
) -> torch.Tensor:
    """统一 disk / RAM / mmap 三种缓存路径的预处理，确保同一张图得到完全一致的张量。"""
    if augmentor is not None:
        return augmentor(bgr, idx=idx)
    if bgr.shape[:2] != (112, 112):
        bgr = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
    return bgr_to_normalized_tensor(bgr)


class FaceDataset(Dataset):
    """磁盘逐图读取数据集：传入 augmentor 时执行对应增强，否则走干净 RGB 归一化。"""

    def __init__(
        self,
        items: list[tuple[Path, int]],
        augmentor: FaceTrainAugmentor | DeterministicHardValAugmentor | None = None,
    ) -> None:
        self.items = items
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        bgr = imread_unicode(path)
        return prepare_bgr_sample(bgr, self.augmentor, idx=idx), label


class CachedFaceDataset(Dataset):
    """RAM / mmap 缓存数据集：只持有索引，图像可来自常驻数组或按路径懒加载的 memmap。

    mmap 模式在 worker 内部首次访问时才打开映射，避免 Windows spawn / 多进程 pickle
    把整块 3~4 GB 数组复制到每个 worker；RAM 模式在 Windows/macOS 会由主流程强制
    num_workers=0，Linux/Colab 则依赖 fork 的写时复制共享。
    """

    def __init__(
        self,
        indices: np.ndarray,
        labels: np.ndarray,
        label_remap: np.ndarray | None = None,
        images: np.ndarray | None = None,
        images_path: Path | None = None,
        augmentor: FaceTrainAugmentor | DeterministicHardValAugmentor | None = None,
    ) -> None:
        if images is None and images_path is None:
            raise ValueError("CachedFaceDataset 需要 images 或 images_path 之一")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels)
        self.label_remap = label_remap
        self.augmentor = augmentor
        self._images = images
        self._images_path = str(images_path) if images_path is not None else None

    def _get_images(self) -> np.ndarray:
        if self._images is None:
            if self._images_path is None:
                raise RuntimeError("缓存图像路径缺失")
            self._images = np.load(self._images_path, mmap_mode="r", allow_pickle=False)
        return self._images

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        image_idx = int(self.indices[idx])
        bgr = np.asarray(self._get_images()[image_idx])
        label = int(self.labels[image_idx])
        if self.label_remap is not None:
            label = int(self.label_remap[label])
            if label < 0:
                raise IndexError(f"样本 {image_idx} 的原始类别未包含在当前训练集类别映射中")
        return prepare_bgr_sample(bgr, self.augmentor, idx=idx), label


class PKClassSampler(Sampler[int]):
    """P×K 类别均衡采样器：每批采样 P 位老师 × 每位 K 张图；少图老师自动有放回采样。"""

    def __init__(
        self,
        labels: list[int],
        p_classes: int,
        k_samples: int,
        seed: int = 42,
    ) -> None:
        self.labels = labels
        self.p_classes = max(1, p_classes)
        self.k_samples = max(1, k_samples)
        self.seed = seed
        self.epoch = 0

        self.class_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            self.class_to_indices[lbl].append(idx)
        self.classes = sorted(self.class_to_indices.keys())

        # 每个 epoch 的采样总量与数据集规模大致持平，且为 batch_size=P*K 的整数倍
        batch_size = self.p_classes * self.k_samples
        self.num_batches = max(1, math.ceil(len(labels) / batch_size))
        self.total_size = self.num_batches * batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.total_size

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        selected_indices: list[int] = []
        class_pool: list[int] = []

        for _ in range(self.num_batches):
            if len(class_pool) < self.p_classes:
                extra = self.classes.copy()
                rng.shuffle(extra)
                class_pool.extend(extra)
            chosen_classes = class_pool[: self.p_classes]
            class_pool = class_pool[self.p_classes :]

            for cls_id in chosen_classes:
                pool = self.class_to_indices[cls_id]
                replace = len(pool) < self.k_samples
                picked = rng.choice(pool, size=self.k_samples, replace=replace)
                selected_indices.extend(int(i) for i in picked)

        return iter(selected_indices)


class SqrtClassSampler(Sampler[int]):
    """V2.2 平方根类别均衡采样器：按 class_count^power (默认 0.5) 分配采样权重。

    既缓解大类/长尾极端不均衡，又避免 PK 采样对极少图类别过度重复导致的过拟合；
    每轮样本总量严格等于 len(labels)，确保与 random 采样的总步数完全对齐。
    """

    def __init__(
        self,
        labels: list[int],
        power: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.labels = labels
        self.power = float(power)
        self.seed = int(seed)
        self.epoch = 0
        self.total_size = len(labels)

        self.class_to_indices: dict[int, np.ndarray] = {}
        tmp: dict[int, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            tmp[int(lbl)].append(idx)
        self.classes = sorted(tmp.keys())
        counts = np.array([len(tmp[c]) for c in self.classes], dtype=np.float64)
        for c in self.classes:
            self.class_to_indices[c] = np.asarray(tmp[c], dtype=np.int64)
        weights = np.power(np.maximum(counts, 1.0), self.power)
        self.class_probs = weights / weights.sum()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.total_size

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        # 先按 sqrt 概率抽取每类本轮配额，再从类内无放回/循环抽取样本，最后全局打乱
        alloc = rng.multinomial(self.total_size, self.class_probs)
        selected: list[int] = []
        for cls_id, k in zip(self.classes, alloc):
            k_int = int(k)
            if k_int <= 0:
                continue
            pool = self.class_to_indices[cls_id]
            n = len(pool)
            if k_int <= n:
                picked = rng.choice(pool, size=k_int, replace=False)
            else:
                # 尽量先全覆盖，再随机补足余数，减少同图连抽
                reps = k_int // n
                rem = k_int % n
                chunks = [rng.permutation(pool) for _ in range(reps)]
                if rem > 0:
                    chunks.append(rng.choice(pool, size=rem, replace=False))
                picked = np.concatenate(chunks)
            selected.extend(int(i) for i in picked)
        rng.shuffle(selected)
        return iter(selected)


def split_positions(
    n: int,
    rng: random.Random,
    val_ratio: float,
    min_imgs_for_val: int,
) -> tuple[list[int], list[int], bool]:
    """按 V1 完全一致的规则切分单类位置，供磁盘目录和打包数组共用，保证两者切分可复现。"""
    positions = list(range(n))
    rng.shuffle(positions)
    if n >= min_imgs_for_val and val_ratio > 0:
        n_val = max(1, int(round(n * val_ratio)))
        # 确保训练集至少保留 4 张（若只有 5 张则 4 train / 1 val）
        n_val = min(n_val, n - 4)
        if n_val > 0:
            return positions[n_val:], positions[:n_val], False
    return positions, [], True


def scan_and_split_dataset(
    data_dir: Path,
    val_ratio: float = 0.10,
    min_imgs_for_val: int = 5,
    seed: int = 42,
    smoke_classes: int = 0,
    extra_negative_dirs: list[Path] | None = None,
) -> tuple[list[str], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """确定性切分内部 Train/Val，支持额外负类护盾目录（extra_negative_dirs），保护少图老师。"""
    if not data_dir.exists():
        raise FileNotFoundError(f"训练数据目录不存在: {data_dir}")

    teacher_dirs: list[tuple[Path, bool]] = [
        (d, False)
        for d in sorted(data_dir.iterdir(), key=lambda p: p.name)
        if d.is_dir() and not d.name.startswith("_")
    ]
    for neg_dir in extra_negative_dirs or []:
        if not neg_dir.exists():
            raise FileNotFoundError(f"额外负类目录不存在: {neg_dir}")
        for d in sorted(neg_dir.iterdir(), key=lambda p: p.name):
            if d.is_dir() and not d.name.startswith("_"):
                teacher_dirs.append((d, True))
    if smoke_classes > 0:
        teacher_dirs = teacher_dirs[:smoke_classes]

    rng = random.Random(seed)
    class_names: list[str] = []
    train_items: list[tuple[Path, int]] = []
    val_items: list[tuple[Path, int]] = []
    low_shot_protected = 0
    neg_count = 0

    for d, is_neg in teacher_dirs:
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not imgs:
            continue
        cls_idx = len(class_names)
        class_names.append(d.name)
        if is_neg:
            neg_count += 1

        train_pos, val_pos, protected = split_positions(
            len(imgs), rng, val_ratio=val_ratio, min_imgs_for_val=min_imgs_for_val
        )
        if protected:
            low_shot_protected += 1
        train_items.extend((imgs[i], cls_idx) for i in train_pos)
        val_items.extend((imgs[i], cls_idx) for i in val_pos)

    if not class_names:
        raise RuntimeError(f"目录 {data_dir} 中未找到有效老师图片子目录")

    print(
        f"[数据切分] 共 {len(class_names)} 类 (含额外负类={neg_count}) | 训练集 {len(train_items)} 张 | "
        f"内部验证集 {len(val_items)} 张 | 少图全保留训练集={low_shot_protected} 位"
    )
    return class_names, train_items, val_items


def _first_existing(directory: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        p = directory / name
        if p.is_file():
            return p
    return None


def resolve_pack_files(pack_dir: Path) -> tuple[Path, Path, Path]:
    """定位一个 V2 训练包：images_uint8.npy / labels.npy / meta_v2.json（兼容别名）。"""
    if not pack_dir.exists() or not pack_dir.is_dir():
        raise FileNotFoundError(f"打包数据目录不存在: {pack_dir}")
    images_path = _first_existing(pack_dir, PACK_IMAGE_CANDIDATES)
    labels_path = _first_existing(pack_dir, PACK_LABEL_CANDIDATES)
    meta_path = _first_existing(pack_dir, PACK_META_CANDIDATES)
    if images_path is None:
        raise FileNotFoundError(
            f"{pack_dir} 缺少纯人脸数组（接受 {PACK_IMAGE_CANDIDATES}）"
        )
    if labels_path is None:
        raise FileNotFoundError(f"{pack_dir} 缺少标签数组（接受 {PACK_LABEL_CANDIDATES}）")
    if meta_path is None:
        raise FileNotFoundError(f"{pack_dir} 缺少元数据文件（接受 {PACK_META_CANDIDATES}）")
    return images_path, labels_path, meta_path


def load_pack_class_names(meta_path: Path) -> list[str]:
    """解析 meta 中的类别列表；支持 class_names / classes 两种键名。"""
    raw = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    candidates = raw.get("class_names") if isinstance(raw, dict) else None
    if candidates is None and isinstance(raw, dict):
        candidates = raw.get("classes")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"{meta_path} 必须包含非空 class_names（或 classes）列表")
    names: list[str] = []
    for item in candidates:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = item.get("name") or item.get("class_name")
        else:
            name = None
        if not isinstance(name, str) or not name:
            raise ValueError(f"{meta_path} 中存在无法解析的类别条目: {item!r}")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError(f"{meta_path} 的类别名存在重复")
    return names


def load_packed_data(
    pack_dir: Path,
    cache_mode: str,
) -> tuple[np.ndarray, np.ndarray, list[str], Path, dict[str, Any]]:
    """读取 V2 打包数组；ram 全量载入内存，mmap 只做只读映射。"""
    images_path, labels_path, meta_path = resolve_pack_files(pack_dir)
    t0 = time.perf_counter()
    labels = np.load(labels_path, allow_pickle=False)
    labels = np.asarray(labels).reshape(-1)
    if labels.dtype.kind not in "iu":
        raise ValueError(f"标签数组必须是整数类型，实际 dtype={labels.dtype}")
    if labels.size == 0:
        raise ValueError(f"打包数据为空: {labels_path}")
    labels = labels.astype(np.int64, copy=False)

    if cache_mode == "ram":
        images = np.load(images_path, allow_pickle=False)
        loaded_mode = "ram"
    else:
        images = np.load(images_path, mmap_mode="r", allow_pickle=False)
        loaded_mode = "mmap"
    if images.dtype != np.uint8:
        raise ValueError(f"纯人脸数组必须是 uint8，实际 dtype={images.dtype}（禁止隐式转储丢精度）")
    if images.ndim != 4 or images.shape[1:] != (112, 112, 3):
        raise ValueError(f"纯人脸数组形状必须为 (N,112,112,3)，实际 {images.shape}")
    if len(images) != len(labels):
        raise ValueError(f"图像数 {len(images)} 与标签数 {len(labels)} 不一致")
    class_names = load_pack_class_names(meta_path)
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    raw_neg = raw_meta.get("class_is_negative") if isinstance(raw_meta, dict) else None
    class_is_negative = (
        [bool(x) for x in raw_neg]
        if isinstance(raw_neg, list) and len(raw_neg) == len(class_names)
        else [False] * len(class_names)
    )
    if int(labels.min()) < 0 or int(labels.max()) >= len(class_names):
        raise ValueError(
            f"标签范围 [{int(labels.min())}, {int(labels.max())}] 超出类别数 {len(class_names)}"
        )
    info = {
        "source": "npy_pack",
        "pack_dir": str(pack_dir.resolve()),
        "images_path": str(images_path.resolve()),
        "loaded_mode": loaded_mode,
        "image_array_mb": round(images.nbytes / 1024**2, 2),
        "load_sec": round(time.perf_counter() - t0, 3),
        "class_is_negative": class_is_negative,
    }
    return images, labels, class_names, images_path, info


def scan_and_split_packed_dataset(
    labels: np.ndarray,
    class_names: list[str],
    val_ratio: float = 0.10,
    min_imgs_for_val: int = 5,
    seed: int = 42,
    smoke_classes: int = 0,
    class_is_negative: list[bool] | None = None,
    use_negatives: bool = True,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray | None]:
    """对打包数组做与目录版一致的确定性切分；支持 use_negatives=False 剔除负类护盾做消融。"""
    labels = np.asarray(labels).reshape(-1)
    total_classes = len(class_names)
    if total_classes == 0:
        raise ValueError("类别列表为空")

    neg_flags = class_is_negative if (class_is_negative and len(class_is_negative) == total_classes) else [False] * total_classes
    active_orig_ids = [
        c for c in range(total_classes)
        if use_negatives or not neg_flags[c]
    ]
    if smoke_classes > 0:
        active_orig_ids = active_orig_ids[:smoke_classes]
    active_set = set(active_orig_ids)

    members_by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        lbl_int = int(lbl)
        if lbl_int in active_set:
            members_by_class[lbl_int].append(idx)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    low_shot_protected = 0
    selected_names: list[str] = []
    for cls_idx in active_orig_ids:
        members = members_by_class.get(cls_idx, [])
        if not members:
            raise RuntimeError(f"类别 {class_names[cls_idx]} 在打包标签中没有样本")
        selected_names.append(class_names[cls_idx])
        train_pos, val_pos, protected = split_positions(
            len(members), rng, val_ratio=val_ratio, min_imgs_for_val=min_imgs_for_val
        )
        if protected:
            low_shot_protected += 1
        train_indices.extend(members[i] for i in train_pos)
        val_indices.extend(members[i] for i in val_pos)

    label_remap: np.ndarray | None = None
    if active_orig_ids != list(range(total_classes)):
        label_remap = np.full(total_classes, -1, dtype=np.int64)
        for new_id, orig_id in enumerate(active_orig_ids):
            label_remap[orig_id] = new_id

    neg_kept = sum(1 for c in active_orig_ids if neg_flags[c])
    print(
        f"[数据切分] 共 {len(selected_names)} 类 (正类={len(selected_names) - neg_kept}, 负类护盾={neg_kept}) | "
        f"训练集 {len(train_indices)} 张 | 内部验证集 {len(val_indices)} 张 | "
        f"少图全保留训练集={low_shot_protected} 位 | 来源=打包数组"
    )
    return (
        selected_names,
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(val_indices, dtype=np.int64),
        label_remap,
    )


def preload_image_files(items: list[tuple[Path, int]]) -> tuple[np.ndarray, np.ndarray]:
    """把磁盘小图一次性解码为 (N,112,112,3) uint8 BGR 常驻数组，彻底消除每轮小文件 I/O。"""
    count = len(items)
    if count == 0:
        raise RuntimeError("没有可预载的训练/验证图片")
    images = np.empty((count, 112, 112, 3), dtype=np.uint8)
    labels = np.empty((count,), dtype=np.int64)
    t0 = time.perf_counter()
    try:
        for i, (path, label) in enumerate(items):
            bgr = imread_unicode(path)
            if bgr.shape[:2] != (112, 112):
                bgr = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
            images[i] = bgr
            labels[i] = label
            if (i + 1) % 5000 == 0:
                print(f"  [RAM 预载] {i + 1}/{count} 张 ...")
    except MemoryError as exc:
        raise RuntimeError(
            f"RAM 预载失败（约 {count * 112 * 112 * 3 / 1024**3:.2f} GiB）："
            "请改用 cache_mode=mmap 或 disk。"
        ) from exc
    print(
        f"[RAM 预载] {count} 张 | {images.nbytes / 1024**2:.1f} MiB | "
        f"耗时 {time.perf_counter() - t0:.1f}s"
    )
    return images, labels


@dataclass
class FaceDataBundle:
    """训练/验证数据统一入口：disk 走文件路径，ram/mmap 走常驻或映射数组。"""

    class_names: list[str]
    cache_mode: str
    cache_info: dict[str, Any]
    train_items: list[tuple[Path, int]] | None = None
    val_items: list[tuple[Path, int]] | None = None
    images: np.ndarray | None = None
    images_path: Path | None = None
    labels: np.ndarray | None = None
    label_remap: np.ndarray | None = None
    train_indices: np.ndarray | None = None
    val_indices: np.ndarray | None = None

    @property
    def train_size(self) -> int:
        if self.cache_mode == "disk":
            return len(self.train_items or [])
        return int(len(self.train_indices)) if self.train_indices is not None else 0

    @property
    def val_size(self) -> int:
        if self.cache_mode == "disk":
            return len(self.val_items or [])
        return int(len(self.val_indices)) if self.val_indices is not None else 0

    def train_labels(self) -> list[int]:
        if self.cache_mode == "disk":
            return [label for _, label in (self.train_items or [])]
        if self.labels is None or self.train_indices is None:
            raise RuntimeError("打包数据集缺少 labels/train_indices")
        if self.label_remap is None:
            return [int(self.labels[int(i)]) for i in self.train_indices]
        return [int(self.label_remap[int(self.labels[int(i)])]) for i in self.train_indices]

    def _make_dataset(
        self,
        indices: np.ndarray | None,
        items: list[tuple[Path, int]] | None,
        augmentor: FaceTrainAugmentor | DeterministicHardValAugmentor | None,
    ) -> Dataset:
        if self.cache_mode == "disk":
            return FaceDataset(items or [], augmentor=augmentor)
        if indices is None:
            raise RuntimeError("打包数据集缺少索引")
        return CachedFaceDataset(
            indices=indices,
            labels=self.labels if self.labels is not None else np.empty(0, dtype=np.int64),
            label_remap=self.label_remap,
            images=self.images,
            images_path=self.images_path,
            augmentor=augmentor,
        )

    def make_train_dataset(
        self, augmentor: FaceTrainAugmentor | DeterministicHardValAugmentor | None = None
    ) -> Dataset:
        return self._make_dataset(self.train_indices, self.train_items, augmentor)

    def make_val_dataset(
        self, augmentor: FaceTrainAugmentor | DeterministicHardValAugmentor | None = None
    ) -> Dataset:
        return self._make_dataset(self.val_indices, self.val_items, augmentor)


def build_face_data(
    data_dir: Path,
    data_cfg: dict[str, Any],
    cache_mode: str,
    pack_dir: Path | None,
    smoke_classes: int,
    seed: int,
) -> FaceDataBundle:
    """按 cache_mode 建立数据源；disk/ram 可用图像目录，mmap 必须提供 pack_dir。"""
    mode = cache_mode.strip().lower()
    if mode not in CACHE_MODES:
        raise ValueError(f"未知 data.cache_mode={cache_mode!r}，可选 {CACHE_MODES}")
    val_ratio = float(data_cfg.get("val_ratio", 0.10))
    min_imgs_for_val = int(data_cfg.get("min_imgs_for_val", 5))

    if pack_dir is not None and mode == "disk":
        raise ValueError("cache_mode=disk 表示逐图读取目录，不能同时指定 pack_dir；打包数据请用 ram/mmap")
    if mode == "mmap" and pack_dir is None:
        raise ValueError("cache_mode=mmap 必须提供 data.pack_dir（或 --pack-dir）")

    use_negatives = bool(data_cfg.get("use_negatives", True))
    raw_extra_neg = data_cfg.get("extra_negative_dirs") or []
    extra_negative_dirs = [Path(p) for p in raw_extra_neg if str(p).strip()] if use_negatives else []

    if pack_dir is not None:
        images, labels, all_class_names, images_path, pack_info = load_packed_data(pack_dir, mode)
        class_is_negative = pack_info.pop("class_is_negative", None)
        class_names, train_indices, val_indices, label_remap = scan_and_split_packed_dataset(
            labels=labels,
            class_names=all_class_names,
            val_ratio=val_ratio,
            min_imgs_for_val=min_imgs_for_val,
            seed=seed,
            smoke_classes=smoke_classes,
            class_is_negative=class_is_negative,
            use_negatives=use_negatives,
        )
        cache_info = {
            "cache_mode": mode,
            **pack_info,
            "use_negatives": use_negatives,
            "image_count": int(len(train_indices) + len(val_indices)),
            "train_images": int(len(train_indices)),
            "val_images": int(len(val_indices)),
        }
        print(
            f"[缓存] mode={mode} | source=npy_pack | use_negatives={use_negatives} | "
            f"有效图像={len(train_indices) + len(val_indices)} 张 | "
            f"数组={images.nbytes / 1024**2:.1f} MiB | pack={pack_dir}"
        )
        return FaceDataBundle(
            class_names=class_names,
            cache_mode=mode,
            cache_info=cache_info,
            images=images,
            images_path=images_path,
            labels=labels,
            label_remap=label_remap,
            train_indices=train_indices,
            val_indices=val_indices,
        )

    class_names, train_items, val_items = scan_and_split_dataset(
        data_dir=data_dir,
        val_ratio=val_ratio,
        min_imgs_for_val=min_imgs_for_val,
        seed=seed,
        smoke_classes=smoke_classes,
        extra_negative_dirs=extra_negative_dirs,
    )
    if mode == "mmap":
        raise ValueError("cache_mode=mmap 必须提供 data.pack_dir（或 --pack-dir）")
    if mode == "disk":
        cache_info = {
            "cache_mode": "disk",
            "source": "image_dir",
            "image_count": len(train_items) + len(val_items),
            "train_images": len(train_items),
            "val_images": len(val_items),
        }
        print(
            f"[缓存] mode=disk | source=image_dir | 图像={len(train_items) + len(val_items)} 张 | "
            "每轮按索引解码 PNG/JPG"
        )
        return FaceDataBundle(
            class_names=class_names,
            cache_mode="disk",
            cache_info=cache_info,
            train_items=train_items,
            val_items=val_items,
        )

    # ram：不依赖 V2 打包文件，直接从现有目录一次性解码进常驻内存
    all_items = train_items + val_items
    images, labels = preload_image_files(all_items)
    n_train = len(train_items)
    train_indices = np.arange(n_train, dtype=np.int64)
    val_indices = np.arange(n_train, len(all_items), dtype=np.int64)
    cache_info = {
        "cache_mode": "ram",
        "source": "image_dir_preloaded",
        "image_count": len(all_items),
        "train_images": len(train_items),
        "val_images": len(val_items),
        "image_array_mb": round(images.nbytes / 1024**2, 2),
    }
    print(
        f"[缓存] mode=ram | source=image_dir | 图像={len(all_items)} 张 | "
        f"常驻={images.nbytes / 1024**2:.1f} MiB"
    )
    return FaceDataBundle(
        class_names=class_names,
        cache_mode="ram",
        cache_info=cache_info,
        images=images,
        labels=labels,
        train_indices=train_indices,
        val_indices=val_indices,
    )


class SubCenterAdaFaceHead(nn.Module):
    """Sub-center AdaFace / Sub-center ArcFace 分类头（强制 FP32 计算以防 AMP NaN）。"""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        loss_type: str = "subcenter_adaface",
        subcenter_k: int = 3,
        margin: float = 0.40,
        h: float = 0.333,
        scale: float = 64.0,
        t_alpha: float = 0.01,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.loss_type = loss_type.lower().strip()
        self.subcenter_k = max(1, int(subcenter_k))
        self.margin = float(margin)
        self.h = float(h)
        self.scale = float(scale)
        self.t_alpha = float(t_alpha)
        self.label_smoothing = float(label_smoothing)

        if self.loss_type not in ("subcenter_adaface", "subcenter_arcface"):
            raise ValueError(f"不支持的 loss.type: {loss_type}")

        # 每位老师维护 K 个子中心原型，用来包容早期/晚期妆造、长短发、正侧脸等多模态分布
        self.weight = nn.Parameter(torch.empty(num_classes * self.subcenter_k, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        # 用滑动平均追踪批内特征 L2 范数（图像质量代理指标）
        self.register_buffer("batch_mean", torch.ones(1) * 20.0)
        self.register_buffer("batch_std", torch.ones(1) * 5.0)
        self.ce = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # 关键防坑：强制关闭 AMP，用 FP32 计算范数、余弦与 acos 角度惩罚，彻底杜绝 NaN
        with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
            emb_fp32 = embeddings.float()
            w_fp32 = self.weight.float()

            norms = torch.norm(emb_fp32, p=2, dim=1, keepdim=True)
            safe_norms = torch.clamp(norms, min=0.001, max=100.0)
            norm_emb = emb_fp32 / safe_norms

            norm_w = F.normalize(w_fp32, p=2, dim=1)
            # (B, C * K) -> (B, C, K) -> 对每位老师的 K 个子中心取最大余弦相似度
            cosine_all = F.linear(norm_emb, norm_w)
            cosine_sub = cosine_all.view(-1, self.num_classes, self.subcenter_k)
            cosine, _ = torch.max(cosine_sub, dim=2)
            cosine = torch.clamp(cosine, -1.0 + 1e-4, 1.0 - 1e-4)

            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.view(-1, 1), 1.0)

            theta = torch.acos(cosine)
            if self.loss_type == "subcenter_adaface":
                detached_norms = safe_norms.detach()
                if self.training:
                    with torch.no_grad():
                        mean_now = detached_norms.mean()
                        std_now = detached_norms.std(unbiased=False)
                        self.batch_mean.mul_(1.0 - self.t_alpha).add_(self.t_alpha * mean_now)
                        self.batch_std.mul_(1.0 - self.t_alpha).add_(self.t_alpha * std_now)

                margin_scaler = (detached_norms - self.batch_mean) / (self.batch_std + 1e-3)
                margin_scaler = margin_scaler * self.h
                margin_scaler = torch.clamp(margin_scaler, -1.0, 1.0)

                # 高质量图加强角度惩罚，低质量糊图放松惩罚转为加性边界，避免被脏/糊梯度带偏
                g_angular = -self.margin * margin_scaler
                g_add = self.margin + self.margin * margin_scaler
                theta_m = torch.clamp(theta + g_angular, min=1e-4, max=math.pi - 1e-4)
                target_logit = torch.cos(theta_m) - g_add
            else:
                # Sub-center ArcFace：固定角度惩罚 m
                theta_m = torch.clamp(theta + self.margin, min=1e-4, max=math.pi - 1e-4)
                target_logit = torch.cos(theta_m)

            logits = cosine * (1.0 - one_hot) + target_logit * one_hot
            logits = logits * self.scale
            return self.ce(logits, labels)


def configure_trainable_stages(backbone: nn.Module, stage_name: str) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Module]]:
    """按阶段解冻 IResNet-101，并返回 (backbone_params, output_layer_params, frozen_modules_for_bn_eval)。"""
    stage_key = stage_name.lower().strip()
    frozen_modules: list[nn.Module] = []

    for p in backbone.parameters():
        p.requires_grad = False

    if stage_key == "head_only":
        # 真·阶段一预热：连 output_layer 一起彻底冻结，防止随机分类头初期大梯度冲毁预训练特征球面
        frozen_modules.append(backbone.input_layer)
        frozen_modules.append(backbone.body)
        frozen_modules.append(backbone.output_layer)
        return [], [], frozen_modules

    if stage_key in IR101_STAGE_STARTS:
        # 阶段二：解冻 output_layer 并按配置解冻指定深度的残差块
        for p in backbone.output_layer.parameters():
            p.requires_grad = True
        cutoff = IR101_STAGE_STARTS[stage_key]
        if cutoff > 0:
            frozen_modules.append(backbone.input_layer)
            for idx in range(cutoff):
                frozen_modules.append(backbone.body[idx])
        else:
            for p in backbone.input_layer.parameters():
                p.requires_grad = True
        for idx in range(cutoff, len(backbone.body)):
            for p in backbone.body[idx].parameters():
                p.requires_grad = True
    else:
        raise ValueError(f"不支持的 unfreeze_stage: {stage_name}")

    body_params: list[nn.Parameter] = []
    for mod in (backbone.input_layer, backbone.body):
        body_params.extend(p for p in mod.parameters() if p.requires_grad)

    out_params: list[nn.Parameter] = [p for p in backbone.output_layer.parameters() if p.requires_grad]
    return body_params, out_params, frozen_modules


def apply_frozen_bn_eval(frozen_modules: list[nn.Module]) -> None:
    """关键防坑：在 backbone.train() 后强制把冻结层的 BatchNorm 锁回 eval，保护预训练均值方差。"""
    for root in frozen_modules:
        root.eval()
        for m in root.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.eval()


@torch.no_grad()
def extract_embeddings(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """用当前 eval 模式 backbone 提取 L2 归一化 512 维特征向量。"""
    backbone.eval()
    feats_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            emb = backbone(imgs)
        emb = F.normalize(emb.float(), p=2, dim=1)
        feats_list.append(emb.cpu().numpy())
        labels_list.append(lbls.numpy())
    if not feats_list:
        return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.vstack(feats_list), np.concatenate(labels_list)


def evaluate_internal_retrieval(
    backbone: nn.Module,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    val_hard_loader: DataLoader | None = None,
) -> dict[str, float]:
    """内部双轨检索验证：只提一次训练集类均值原型，同时评测干净版与固定劣化版 Top-1/Top-5/Margin Gap。"""
    if len(val_loader.dataset) == 0:
        return {
            "clean_top1": 0.0,
            "clean_top5": 0.0,
            "clean_gap": 0.0,
            "hard_top1": 0.0,
            "hard_top5": 0.0,
            "hard_gap": 0.0,
            "select_score": 0.0,
        }

    g_feats, g_labels = extract_embeddings(backbone, train_eval_loader, device, use_amp)
    # 构建 (num_classes, 512) 类均值原型并做 L2 归一化（与 03_eval_and_report.py 的 mean 模式一致）
    prototypes = np.zeros((num_classes, g_feats.shape[1]), dtype=np.float32)
    counts = np.zeros((num_classes,), dtype=np.int32)
    for idx in range(len(g_labels)):
        c = int(g_labels[idx])
        prototypes[c] += g_feats[idx]
        counts[c] += 1
    valid_mask = counts > 0
    norms = np.linalg.norm(prototypes[valid_mask], axis=1, keepdims=True)
    prototypes[valid_mask] = prototypes[valid_mask] / np.maximum(norms, 1e-12)

    def _score_queries(q_feats: np.ndarray, q_labels: np.ndarray) -> tuple[float, float, float]:
        sims = q_feats @ prototypes.T
        if not np.all(valid_mask):
            sims[:, ~valid_mask] = -2.0
        ranks = np.argsort(-sims, axis=1)
        top1 = 0
        top5 = 0
        n = len(q_labels)
        for i, gt in enumerate(q_labels):
            row = ranks[i]
            if row[0] == gt:
                top1 += 1
            if gt in row[: min(5, len(row))]:
                top5 += 1
        denom = max(1, n)
        top1_acc = round(top1 * 100.0 / denom, 2)
        top5_acc = round(top5 * 100.0 / denom, 2)

        if num_classes > 1 and n > 0:
            row_idx = np.arange(n)
            pos_sim = sims[row_idx, q_labels]
            neg_sims = sims.copy()
            neg_sims[row_idx, q_labels] = -2.0
            hard_neg_sim = neg_sims.max(axis=1)
            margin_gap = round(float(np.mean(pos_sim - hard_neg_sim)), 4)
        else:
            margin_gap = 0.0
        return top1_acc, top5_acc, margin_gap

    q_clean_feats, q_clean_labels = extract_embeddings(backbone, val_loader, device, use_amp)
    clean_top1, clean_top5, clean_gap = _score_queries(q_clean_feats, q_clean_labels)

    if val_hard_loader is not None and len(val_hard_loader.dataset) > 0:
        q_hard_feats, q_hard_labels = extract_embeddings(backbone, val_hard_loader, device, use_amp)
        hard_top1, hard_top5, hard_gap = _score_queries(q_hard_feats, q_hard_labels)
    else:
        hard_top1, hard_top5, hard_gap = clean_top1, clean_top5, clean_gap

    select_score = round(0.60 * hard_top1 + 0.25 * clean_top1 + 15.0 * hard_gap, 4)
    return {
        "clean_top1": clean_top1,
        "clean_top5": clean_top5,
        "clean_gap": clean_gap,
        "hard_top1": hard_top1,
        "hard_top5": hard_top5,
        "hard_gap": hard_gap,
        "select_score": select_score,
    }


def save_backbone_checkpoint(
    backbone: nn.Module,
    out_path: Path,
    meta: dict[str, Any],
) -> None:
    """砍掉训练期分类头，仅保存纯净骨干权重（严格兼容 adaface_backbone.load_adaface_backbone）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_sd = {
        k: v.detach().cpu()
        for k, v in backbone.state_dict().items()
        if k.startswith(("input_layer.", "body.", "output_layer."))
    }
    torch.save({"state_dict": clean_sd, "meta": meta}, str(out_path))


def upsert_train_log_csv(log_csv: Path, row: dict[str, Any]) -> None:
    """按 exp_id 去重追加写入训练汇总 CSV。"""
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if log_csv.exists():
        with log_csv.open("r", encoding="utf-8-sig", newline="") as f:
            existing = list(csv.DictReader(f))
    by_id: dict[str, dict[str, Any]] = {r["exp_id"]: r for r in existing if r.get("exp_id")}
    order = [r["exp_id"] for r in existing if r.get("exp_id")]
    eid = str(row["exp_id"])
    if eid not in by_id:
        order.append(eid)
    by_id[eid] = row

    with log_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDS)
        writer.writeheader()
        for key in order:
            writer.writerow({k: by_id[key].get(k, "") for k in TRAIN_LOG_FIELDS})


def build_optimizer_and_scheduler(
    body_params: list[nn.Parameter],
    out_params: list[nn.Parameter],
    head: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    remaining_epochs: int,
    output_layer_lr_mult: float = 2.0,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.CosineAnnealingLR]:
    """三组独立学习率优化器：骨干用低 lr、output_layer 用温和倍率 lr、分类头用高 lr 快速对齐。"""
    param_groups: list[dict[str, Any]] = []
    if body_params:
        param_groups.append({"params": body_params, "lr": backbone_lr, "weight_decay": weight_decay})
    if out_params:
        param_groups.append(
            {
                "params": out_params,
                "lr": backbone_lr * output_layer_lr_mult,
                "weight_decay": weight_decay,
            }
        )
    param_groups.append({"params": list(head.parameters()), "lr": head_lr, "weight_decay": weight_decay})

    optimizer = torch.optim.AdamW(param_groups)
    min_lr = backbone_lr * 0.05 if body_params else head_lr * 0.05
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, remaining_epochs),
        eta_min=min_lr,
    )
    return optimizer, scheduler


def make_train_loader(
    data_bundle: FaceDataBundle,
    augmentor: FaceTrainAugmentor,
    data_cfg: dict[str, Any],
    batch_size: int,
    seed: int,
    num_workers: int,
) -> tuple[DataLoader, PKClassSampler | SqrtClassSampler | None]:
    """按配置构建 random / sqrt / pk 训练 DataLoader（兼容 disk/ram/mmap 缓存）。"""
    train_ds = data_bundle.make_train_dataset(augmentor=augmentor)
    sampler_type = str(data_cfg.get("sampler", "random")).lower()
    if sampler_type == "pk":
        pk_p = int(data_cfg.get("pk_p", 32))
        pk_k = int(data_cfg.get("pk_k", 4))
        labels = data_bundle.train_labels()
        pk_sampler = PKClassSampler(labels, p_classes=pk_p, k_samples=pk_k, seed=seed)
        loader = DataLoader(
            train_ds,
            batch_size=pk_p * pk_k,
            sampler=pk_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            persistent_workers=(num_workers > 0),
        )
        return loader, pk_sampler
    if sampler_type == "sqrt":
        sqrt_power = float(data_cfg.get("sqrt_power", 0.5))
        labels = data_bundle.train_labels()
        sqrt_sampler = SqrtClassSampler(labels, power=sqrt_power, seed=seed)
        loader = DataLoader(
            train_ds,
            batch_size=min(batch_size, max(8, len(train_ds))),
            sampler=sqrt_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=len(train_ds) > batch_size,
            persistent_workers=(num_workers > 0),
        )
        return loader, sqrt_sampler

    loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(8, len(train_ds))),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(train_ds) > batch_size,
        persistent_workers=(num_workers > 0),
    )
    return loader, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Kagami4Actress 配置驱动 AdaFace/ArcFace 微调引擎")
    parser.add_argument("--config", type=str, required=True, help="实验 YAML 配置文件路径")
    parser.add_argument("--data-dir", type=str, default="", help="覆盖 data.train_dir")
    parser.add_argument("--pretrained", type=str, default="", help="覆盖 model.pretrained_path")
    parser.add_argument("--output-dir", type=str, default="", help="覆盖 output.dir")
    parser.add_argument("--log-csv", type=str, default="", help="可选：写入训练摘要 CSV 路径")
    parser.add_argument("--smoke-classes", type=int, default=0, help=">0 时仅取前 N 位老师做冒烟验证")
    parser.add_argument("--max-epochs", type=int, default=0, help=">0 时覆盖 YAML 总 epoch 数")
    parser.add_argument(
        "--cache-mode",
        type=str,
        choices=CACHE_MODES,
        default="",
        help="覆盖 data.cache_mode：disk 逐图读取 / ram 常驻内存 / mmap 映射 .npy 打包",
    )
    parser.add_argument("--pack-dir", type=str, default="", help="覆盖 data.pack_dir（V2 .npy 打包目录）")
    parser.add_argument("--batch-size", type=int, default=0, help=">0 时覆盖 train.batch_size（V2.0 吞吐对比用）")
    parser.add_argument("--num-workers", type=int, default=-1, help=">=0 时覆盖 data.num_workers（单进程基准可设 0）")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    exp_id = str(cfg["exp_id"])
    round_name = str(cfg.get("round", "Round 1"))
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    aug_cfg = cfg.get("aug", {"level": "medium"})
    out_cfg = cfg.get("output", {"dir": "models/finetuned"})

    seed = int(train_cfg.get("seed", 42))
    set_global_seed(seed)

    data_dir = Path(args.data_dir) if args.data_dir else Path(data_cfg["train_dir"])
    pretrained_path = Path(args.pretrained) if args.pretrained else Path(model_cfg["pretrained_path"])
    output_dir = Path(args.output_dir) if args.output_dir else Path(out_cfg["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    cache_mode = (args.cache_mode or str(data_cfg.get("cache_mode", "disk"))).strip().lower()
    pack_dir_arg = args.pack_dir or str(data_cfg.get("pack_dir", "") or "")
    pack_dir = Path(pack_dir_arg) if pack_dir_arg else None
    batch_size = args.batch_size if args.batch_size > 0 else int(train_cfg.get("batch_size", 128))
    cudnn_benchmark = bool(train_cfg.get("cudnn_benchmark", False)) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = cudnn_benchmark
    if device.type == "cuda" and batch_size >= 256:
        gpu_total_mb = torch.cuda.get_device_properties(device).total_memory / 1024**2
        allow_large_batch = bool(train_cfg.get("allow_low_vram_large_batch", False))
        if gpu_total_mb < 20000 and not allow_large_batch:
            raise SystemExit(
                f"[显存保护] batch_size={batch_size} 在 {torch.cuda.get_device_name(device)} "
                f"({gpu_total_mb:.0f} MiB) 上预计会超出可用显存并发生抖动；"
                "V2.0 的 bs=256 基准请在 Colab L4（24GB）上跑。"
                "确需强行尝试时在 YAML train 中设置 allow_low_vram_large_batch: true。"
            )
    print("=" * 72)
    print(
        f"[启动] 实验={exp_id} ({round_name}) | 设备={device} | AMP={use_amp} | "
        f"cache_mode={cache_mode} | bs={batch_size} | cudnn.benchmark={cudnn_benchmark}"
    )
    print(f"[配置] {cfg_path.resolve()}")
    print(f"[数据] {data_dir.resolve()} | 底模={pretrained_path.resolve()}")
    if pack_dir is not None:
        print(f"[打包] {pack_dir.resolve()}")

    data_bundle = build_face_data(
        data_dir=data_dir,
        data_cfg=data_cfg,
        cache_mode=cache_mode,
        pack_dir=pack_dir,
        smoke_classes=args.smoke_classes,
        seed=seed,
    )
    class_names = data_bundle.class_names
    num_classes = len(class_names)

    num_workers = int(data_cfg.get("num_workers", 4)) if args.num_workers < 0 else int(args.num_workers)
    if data_bundle.cache_mode == "ram" and sys.platform in ("win32", "darwin") and num_workers > 0:
        print(
            "[缓存] 检测到 Windows/macOS：RAM 常驻数组跨进程会被整块复制，"
            "自动将 num_workers 置 0（进程内完成数据增强）"
        )
        num_workers = 0
    if args.smoke_classes > 0 and sys.platform == "win32":
        num_workers = min(num_workers, 2)
    data_bundle.cache_info["num_workers"] = num_workers
    data_bundle.cache_info["pin_memory"] = bool(torch.cuda.is_available())
    data_bundle.cache_info["persistent_workers"] = bool(num_workers > 0)
    print(
        f"[加载器] num_workers={num_workers} | pin_memory={torch.cuda.is_available()} | "
        f"persistent_workers={num_workers > 0} | train={data_bundle.train_size} | val={data_bundle.val_size}"
    )
    eval_batch_size = min(256, max(32, batch_size))

    augmentor = FaceTrainAugmentor(level=str(aug_cfg.get("level", "medium")))
    train_loader, pk_sampler = make_train_loader(
        data_bundle, augmentor, data_cfg, batch_size=batch_size, seed=seed, num_workers=num_workers
    )
    train_eval_loader = DataLoader(
        data_bundle.make_train_dataset(augmentor=None),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    val_hard_seed = int(data_cfg.get("val_hard_seed", 2026))
    val_loader = DataLoader(
        data_bundle.make_val_dataset(augmentor=None),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    val_hard_loader = DataLoader(
        data_bundle.make_val_dataset(augmentor=DeterministicHardValAugmentor(seed=val_hard_seed)),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )

    arch = str(model_cfg.get("arch", "ir101"))
    backbone = adaface_backbone.load_adaface_backbone(pretrained_path, arch=arch, device=device)
    head = SubCenterAdaFaceHead(
        embedding_dim=int(model_cfg.get("embedding_dim", 512)),
        num_classes=num_classes,
        loss_type=str(loss_cfg.get("type", "subcenter_adaface")),
        subcenter_k=int(loss_cfg.get("subcenter_k", 3)),
        margin=float(loss_cfg.get("margin", 0.40)),
        h=float(loss_cfg.get("h", 0.333)),
        scale=float(loss_cfg.get("scale", 64.0)),
        t_alpha=float(loss_cfg.get("t_alpha", 0.01)),
        label_smoothing=float(loss_cfg.get("label_smoothing", 0.0)),
    ).to(device)

    total_epochs = args.max_epochs if args.max_epochs > 0 else int(train_cfg.get("epochs", 15))
    warmup_epochs = int(train_cfg.get("warmup_head_epochs", 2))
    target_stage = str(train_cfg.get("unfreeze_stage", "stage3_4"))
    backbone_lr = float(train_cfg.get("backbone_lr", 2.0e-5))
    output_layer_lr_mult = float(train_cfg.get("output_layer_lr_mult", 2.0))
    head_lr = float(train_cfg.get("head_lr", 5.0e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1.0e-4))
    grad_clip = float(train_cfg.get("grad_clip", 5.0))
    patience = int(train_cfg.get("early_stop_patience", 5))
    min_unfreeze_epochs = int(train_cfg.get("min_unfreeze_epochs", 5))

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * total_epochs
    steps_multiplier = total_steps / V1_R5_TOTAL_STEPS if V1_R5_TOTAL_STEPS > 0 else 0.0
    print(
        f"[步数] batch_size={batch_size} | steps_per_epoch={steps_per_epoch} | "
        f"epochs={total_epochs} | total_steps={total_steps} | "
        f"V1 R5={V1_R5_TOTAL_STEPS} steps ({steps_multiplier:.2f}x)"
    )
    print(
        f"[调度] warmup_head_epochs={warmup_epochs} | unfreeze_stage={target_stage} | "
        f"early_stop_patience={patience} | min_unfreeze_epochs={min_unfreeze_epochs}"
    )

    t_start = time.perf_counter()
    # Epoch 0：仅测未微调预训练底模的双轨内部基线（绝不再占位写入 _best.pt！）
    e0 = evaluate_internal_retrieval(
        backbone,
        train_eval_loader,
        val_loader,
        num_classes,
        device,
        use_amp,
        val_hard_loader=val_hard_loader,
    )
    print(
        f"[Epoch 00/{total_epochs:02d}] 预训练基准 | clean Top-1={e0['clean_top1']:.2f}% (Top-5={e0['clean_top5']:.2f}%, gap={e0['clean_gap']:.4f}) | "
        f"hard Top-1={e0['hard_top1']:.2f}% (Top-5={e0['hard_top5']:.2f}%, gap={e0['hard_gap']:.4f}) | score={e0['select_score']:.4f}"
    )

    best_score = -1e9
    best_val_top1 = 0.0
    best_val_top5 = 0.0
    best_hard_top1 = 0.0
    best_hard_top5 = 0.0
    best_hard_gap = 0.0
    best_epoch = -1
    best_saved = False
    no_improve_epochs = 0
    unfreeze_epochs_run = 0
    best_ckpt_path = output_dir / f"{exp_id}_best.pt"
    last_ckpt_path = output_dir / f"{exp_id}_last.pt"
    history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "stage": "pretrained",
            "loss": None,
            "val_top1": e0["clean_top1"],
            "val_top5": e0["clean_top5"],
            "clean_gap": e0["clean_gap"],
            "val_hard_top1": e0["hard_top1"],
            "val_hard_top5": e0["hard_top5"],
            "hard_gap": e0["hard_gap"],
            "select_score": e0["select_score"],
        }
    ]

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    current_stage = ""
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    frozen_modules: list[nn.Module] = []
    trainable_params: list[nn.Parameter] = []
    if device.type == "cuda":
        # 记录训练期（不含 Epoch 0 预训练基准）的峰值显存，供 V2.0 吞吐报告使用
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, total_epochs + 1):
        desired_stage = "head_only" if epoch <= warmup_epochs else target_stage
        if desired_stage != current_stage:
            current_stage = desired_stage
            body_params, out_params, frozen_modules = configure_trainable_stages(backbone, current_stage)
            stage_epochs = warmup_epochs if current_stage == "head_only" else max(1, total_epochs - warmup_epochs)
            optimizer, scheduler = build_optimizer_and_scheduler(
                body_params=body_params,
                out_params=out_params,
                head=head,
                backbone_lr=backbone_lr,
                head_lr=head_lr,
                weight_decay=weight_decay,
                remaining_epochs=stage_epochs,
                output_layer_lr_mult=output_layer_lr_mult,
            )
            trainable_params = [p for p in list(backbone.parameters()) + list(head.parameters()) if p.requires_grad]
            if current_stage != "head_only":
                # 切入真正微调阶段时显式清零早停状态与最佳分，确保 _best.pt 一定来自微调后轮次
                best_score = -1e9
                best_epoch = -1
                no_improve_epochs = 0
                unfreeze_epochs_run = 0
            n_train_p = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
            n_head_p = sum(p.numel() for p in head.parameters() if p.requires_grad)
            init_lrs = "/".join(f"{pg['lr']:.2e}" for pg in optimizer.param_groups)
            print(
                f"--> [切换阶段] Epoch {epoch}: stage={current_stage} | "
                f"backbone可训参数={n_train_p / 1e6:.2f}M | 分类头参数={n_head_p / 1e6:.2f}M | 初始lr={init_lrs}"
            )

        assert optimizer is not None and scheduler is not None
        if pk_sampler is not None:
            pk_sampler.set_epoch(epoch)

        is_warmup = current_stage == "head_only"
        if is_warmup:
            backbone.eval()
        else:
            backbone.train()
            # 每轮 train() 后立刻锁回冻结层的 BatchNorm，保护预训练统计量
            apply_frozen_bn_eval(frozen_modules)
        head.train()

        running_loss = 0.0
        steps = 0
        seen_images = 0
        ep_t0 = time.perf_counter()

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)

            if is_warmup:
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        embeddings = backbone(imgs)
            else:
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    embeddings = backbone(imgs)
            loss = head(embeddings, labels)

            if not torch.isfinite(loss):
                raise RuntimeError(f"检测到非有限 Loss ({loss.item()}) 于 Epoch {epoch}, step {steps}")

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                optimizer.step()

            running_loss += float(loss.detach().item())
            steps += 1
            seen_images += int(imgs.shape[0])
            if epoch == 1 and steps in (1, 10):
                dt_now = max(1e-6, time.perf_counter() - ep_t0)
                vram_now = torch.cuda.memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
                print(
                    f"  [Batch 0 吞吐自检] step={steps:02d}/{len(train_loader)} | "
                    f"loss={float(loss.detach().item()):.4f} | "
                    f"累计={dt_now:.2f}s ({seen_images / dt_now:.0f} img/s) | "
                    f"显存={vram_now:.0f} MiB",
                    flush=True,
                )

        scheduler.step()
        train_sec = time.perf_counter() - ep_t0
        avg_loss = running_loss / max(1, steps)
        eval_t0 = time.perf_counter()
        metrics = evaluate_internal_retrieval(
            backbone,
            train_eval_loader,
            val_loader,
            num_classes,
            device,
            use_amp,
            val_hard_loader=val_hard_loader,
        )
        eval_sec = time.perf_counter() - eval_t0
        ep_sec = train_sec + eval_sec
        train_img_per_s = seen_images / train_sec if train_sec > 0 else 0.0
        cur_lrs = [pg["lr"] for pg in optimizer.param_groups]
        lr_str = "/".join(f"{lr:.2e}" for lr in cur_lrs)

        if is_warmup:
            mark = " (warmup 预热，不计早停)"
        else:
            unfreeze_epochs_run += 1
            if metrics["select_score"] > best_score:
                best_score = metrics["select_score"]
                best_val_top1 = metrics["clean_top1"]
                best_val_top5 = metrics["clean_top5"]
                best_hard_top1 = metrics["hard_top1"]
                best_hard_top5 = metrics["hard_top5"]
                best_hard_gap = metrics["hard_gap"]
                best_epoch = epoch
                best_saved = True
                no_improve_epochs = 0
                save_backbone_checkpoint(
                    backbone,
                    best_ckpt_path,
                    meta={
                        "exp_id": exp_id,
                        "round": round_name,
                        "epoch": epoch,
                        "stage": current_stage,
                        "val_top1": metrics["clean_top1"],
                        "val_top5": metrics["clean_top5"],
                        "val_hard_top1": metrics["hard_top1"],
                        "val_hard_top5": metrics["hard_top5"],
                        "hard_gap": metrics["hard_gap"],
                        "select_score": metrics["select_score"],
                        "arch": arch,
                        "loss_type": loss_cfg.get("type"),
                        "subcenter_k": loss_cfg.get("subcenter_k"),
                        "margin": loss_cfg.get("margin"),
                    },
                )
                mark = " ★新高已砍头保存"
            else:
                no_improve_epochs += 1
                mark = f" (未提升 {no_improve_epochs}/{patience})"

        print(
            f"[Epoch {epoch:02d}/{total_epochs:02d}] stage={current_stage:9s} | loss={avg_loss:.4f} | "
            f"clean={metrics['clean_top1']:.2f}% | hard={metrics['hard_top1']:.2f}% (gap={metrics['hard_gap']:.4f}) | "
            f"score={metrics['select_score']:.4f} | lr={lr_str} | "
            f"train={train_sec:.1f}s ({train_img_per_s:.0f} img/s) | eval={eval_sec:.1f}s | total={ep_sec:.1f}s{mark}"
        )
        history.append(
            {
                "epoch": epoch,
                "stage": current_stage,
                "steps": steps,
                "seen_images": seen_images,
                "loss": round(avg_loss, 5),
                "val_top1": metrics["clean_top1"],
                "val_top5": metrics["clean_top5"],
                "clean_gap": metrics["clean_gap"],
                "val_hard_top1": metrics["hard_top1"],
                "val_hard_top5": metrics["hard_top5"],
                "hard_gap": metrics["hard_gap"],
                "select_score": metrics["select_score"],
                "lrs": [round(lr, 8) for lr in cur_lrs],
                "train_sec": round(train_sec, 2),
                "eval_sec": round(eval_sec, 2),
                "train_img_per_s": round(train_img_per_s, 2),
                "sec": round(ep_sec, 1),
            }
        )

        # 仅在解冻阶段且达到最少保护轮数后才允许触发早停
        if (not is_warmup) and unfreeze_epochs_run >= min_unfreeze_epochs and no_improve_epochs >= patience:
            print(
                f"[早停触发] 解冻已跑 {unfreeze_epochs_run} 轮且连续 {patience} 轮综合分未刷新新高，提前结束训练。"
            )
            break

    # 训练结束始终保存最后一轮纯净 FP32 权重 _last.pt
    last_entry = history[-1]
    save_backbone_checkpoint(
        backbone,
        last_ckpt_path,
        meta={
            "exp_id": exp_id,
            "round": round_name,
            "epoch": int(last_entry["epoch"]),
            "stage": str(last_entry["stage"]),
            "val_top1": last_entry["val_top1"],
            "val_top5": last_entry["val_top5"],
            "val_hard_top1": last_entry["val_hard_top1"],
            "val_hard_top5": last_entry["val_hard_top5"],
            "hard_gap": last_entry["hard_gap"],
            "select_score": last_entry["select_score"],
            "arch": arch,
            "loss_type": loss_cfg.get("type"),
            "subcenter_k": loss_cfg.get("subcenter_k"),
            "margin": loss_cfg.get("margin"),
            "is_last": True,
        },
    )
    if not best_saved:
        # 极端兜底：如 total_epochs <= warmup_epochs 未进入解冻阶段
        best_score = float(last_entry["select_score"])
        best_val_top1 = float(last_entry["val_top1"])
        best_val_top5 = float(last_entry["val_top5"])
        best_hard_top1 = float(last_entry["val_hard_top1"])
        best_hard_top5 = float(last_entry["val_hard_top5"])
        best_hard_gap = float(last_entry["hard_gap"])
        best_epoch = int(last_entry["epoch"])
        save_backbone_checkpoint(
            backbone,
            best_ckpt_path,
            meta={"exp_id": exp_id, "round": round_name, "epoch": best_epoch, "stage": str(last_entry["stage"]), "arch": arch},
        )

    elapsed_sec = round(time.perf_counter() - t_start, 1)
    train_entries = [entry for entry in history if entry.get("train_sec") is not None]
    total_train_images = sum(int(entry.get("seen_images", 0)) for entry in train_entries)
    total_train_sec = sum(float(entry.get("train_sec", 0.0)) for entry in train_entries)
    avg_train_img_per_s = total_train_images / total_train_sec if total_train_sec > 0 else 0.0
    if device.type == "cuda":
        peak_vram_allocated_mb = round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
        peak_vram_reserved_mb = round(torch.cuda.max_memory_reserved(device) / 1024**2, 1)
        gpu_name = str(torch.cuda.get_device_name(device))
        gpu_total_mb = round(torch.cuda.get_device_properties(device).total_memory / 1024**2, 1)
    else:
        peak_vram_allocated_mb = 0.0
        peak_vram_reserved_mb = 0.0
        gpu_name = "cpu"
        gpu_total_mb = 0.0

    hist_path = output_dir / f"{exp_id}_history.json"
    hist_payload = {
        "exp_id": exp_id,
        "round": round_name,
        "config": cfg,
        "num_classes": num_classes,
        "num_train": data_bundle.train_size,
        "num_val": data_bundle.val_size,
        "cache_mode": data_bundle.cache_mode,
        "cache_info": data_bundle.cache_info,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "v1_r5_steps": V1_R5_TOTAL_STEPS,
        "steps_multiplier": round(steps_multiplier, 3),
        "batch_size": batch_size,
        "cudnn_benchmark": cudnn_benchmark,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_mb": gpu_total_mb,
        "peak_vram_allocated_mb": peak_vram_allocated_mb,
        "peak_vram_reserved_mb": peak_vram_reserved_mb,
        "avg_train_img_per_s": round(avg_train_img_per_s, 2),
        "epoch0_val_top1": e0["clean_top1"],
        "epoch0_hard_top1": e0["hard_top1"],
        "epoch0_hard_gap": e0["hard_gap"],
        "epoch0_select_score": e0["select_score"],
        "best_epoch": best_epoch,
        "best_val_top1": best_val_top1,
        "best_val_top5": best_val_top5,
        "best_hard_top1": best_hard_top1,
        "best_hard_top5": best_hard_top5,
        "best_hard_gap": best_hard_gap,
        "best_select_score": best_score,
        "elapsed_sec": elapsed_sec,
        "history": history,
    }
    hist_path.write_text(json.dumps(hist_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.log_csv:
        now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        upsert_train_log_csv(
            Path(args.log_csv),
            {
                "exp_id": exp_id,
                "round": round_name,
                "arch": arch,
                "loss_type": loss_cfg.get("type", ""),
                "subcenter_k": loss_cfg.get("subcenter_k", ""),
                "margin": loss_cfg.get("margin", ""),
                "unfreeze_stage": target_stage,
                "backbone_lr": backbone_lr,
                "head_lr": head_lr,
                "aug_level": aug_cfg.get("level", "medium"),
                "sampler": data_cfg.get("sampler", "random"),
                "epochs_run": len(history) - 1,
                "best_epoch": best_epoch,
                "epoch0_val_top1": f"{e0['clean_top1']:.2f}",
                "epoch0_hard_top1": f"{e0['hard_top1']:.2f}",
                "best_val_top1": f"{best_val_top1:.2f}",
                "best_val_top5": f"{best_val_top5:.2f}",
                "best_hard_top1": f"{best_hard_top1:.2f}",
                "best_hard_gap": f"{best_hard_gap:.4f}",
                "best_select_score": f"{best_score:.4f}",
                "num_classes": num_classes,
                "num_train": data_bundle.train_size,
                "num_val": data_bundle.val_size,
                "elapsed_sec": elapsed_sec,
                "ckpt_path": str(best_ckpt_path),
                "last_ckpt_path": str(last_ckpt_path),
                "timestamp": now_str,
                "cache_mode": data_bundle.cache_mode,
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "avg_train_img_per_s": f"{avg_train_img_per_s:.2f}",
                "peak_vram_allocated_mb": peak_vram_allocated_mb,
                "cudnn_benchmark": cudnn_benchmark,
            },
        )

    print("=" * 72)
    print(
        f"[完成] {exp_id} | 最优轮次=Epoch {best_epoch} | "
        f"clean Top-1={best_val_top1:.2f}% (E0={e0['clean_top1']:.2f}%) | "
        f"hard Top-1={best_hard_top1:.2f}% (E0={e0['hard_top1']:.2f}%) | "
        f"hard_gap={best_hard_gap:.4f} (E0={e0['hard_gap']:.4f}) | "
        f"score={best_score:.4f} | 耗时={elapsed_sec:.1f}s"
    )
    print(
        f"[吞吐] cache={data_bundle.cache_mode} | bs={batch_size} | "
        f"train_img/s={avg_train_img_per_s:.0f} | peak_vram={peak_vram_allocated_mb:.0f} MiB "
        f"(reserved={peak_vram_reserved_mb:.0f} MiB) | total_steps={total_steps}"
    )
    print(f"[最优权重] {best_ckpt_path}")
    print(f"[末轮权重] {last_ckpt_path}")
    print(f"[曲线日志] {hist_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
