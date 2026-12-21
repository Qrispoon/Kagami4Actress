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

    def __call__(self, bgr: np.ndarray, idx: int = 0) -> torch.Tensor:
        out = bgr
        if out.shape[:2] != (112, 112):
            out = cv2.resize(out, (112, 112), interpolation=cv2.INTER_LINEAR)

        # 必选基础扰动：水平翻转
        if random.random() < 0.5:
            out = cv2.flip(out, 1)

        if random.random() < self.p["color_p"]:
            out = self._color_jitter(out)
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


class FaceDataset(Dataset):
    """通用人脸数据集：传入 augmentor 时执行对应增强，否则走干净 RGB 归一化。"""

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
        if self.augmentor is not None:
            tensor = self.augmentor(bgr, idx=idx)
        else:
            if bgr.shape[:2] != (112, 112):
                bgr = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
            tensor = bgr_to_normalized_tensor(bgr)
        return tensor, label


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


def scan_and_split_dataset(
    data_dir: Path,
    val_ratio: float = 0.10,
    min_imgs_for_val: int = 5,
    seed: int = 42,
    smoke_classes: int = 0,
) -> tuple[list[str], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """确定性切分内部 Train/Val，保护少图老师（<5 张全进训练集，防止类别缺失）。"""
    if not data_dir.exists():
        raise FileNotFoundError(f"训练数据目录不存在: {data_dir}")

    teacher_dirs = [
        d for d in sorted(data_dir.iterdir(), key=lambda p: p.name)
        if d.is_dir() and not d.name.startswith("_")
    ]
    if smoke_classes > 0:
        teacher_dirs = teacher_dirs[:smoke_classes]

    rng = random.Random(seed)
    class_names: list[str] = []
    train_items: list[tuple[Path, int]] = []
    val_items: list[tuple[Path, int]] = []
    low_shot_protected = 0

    for d in teacher_dirs:
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not imgs:
            continue
        cls_idx = len(class_names)
        class_names.append(d.name)

        shuffled = imgs.copy()
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n >= min_imgs_for_val and val_ratio > 0:
            n_val = max(1, int(round(n * val_ratio)))
            # 确保训练集至少保留 4 张（若只有 5 张则 4 train / 1 val）
            n_val = min(n_val, n - 4)
            if n_val > 0:
                val_part = shuffled[:n_val]
                train_part = shuffled[n_val:]
            else:
                val_part = []
                train_part = shuffled
                low_shot_protected += 1
        else:
            val_part = []
            train_part = shuffled
            low_shot_protected += 1

        train_items.extend((p, cls_idx) for p in train_part)
        val_items.extend((p, cls_idx) for p in val_part)

    if not class_names:
        raise RuntimeError(f"目录 {data_dir} 中未找到有效老师图片子目录")

    print(
        f"[数据切分] 共 {len(class_names)} 位老师 | 训练集 {len(train_items)} 张 | "
        f"内部验证集 {len(val_items)} 张 | 少图全保留训练集={low_shot_protected} 位"
    )
    return class_names, train_items, val_items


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
    train_items: list[tuple[Path, int]],
    augmentor: FaceTrainAugmentor,
    data_cfg: dict[str, Any],
    batch_size: int,
    seed: int,
    num_workers: int,
) -> tuple[DataLoader, PKClassSampler | None]:
    """按配置构建 random 或 PK 均衡采样训练 DataLoader。"""
    train_ds = FaceDataset(train_items, augmentor=augmentor)
    sampler_type = str(data_cfg.get("sampler", "random")).lower()
    if sampler_type == "pk":
        pk_p = int(data_cfg.get("pk_p", 32))
        pk_k = int(data_cfg.get("pk_k", 4))
        labels = [lbl for _, lbl in train_items]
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
    print("=" * 72)
    print(f"[启动] 实验={exp_id} ({round_name}) | 设备={device} | AMP={use_amp}")
    print(f"[配置] {cfg_path.resolve()}")
    print(f"[数据] {data_dir.resolve()} | 底模={pretrained_path.resolve()}")

    class_names, train_items, val_items = scan_and_split_dataset(
        data_dir=data_dir,
        val_ratio=float(data_cfg.get("val_ratio", 0.10)),
        min_imgs_for_val=int(data_cfg.get("min_imgs_for_val", 5)),
        seed=seed,
        smoke_classes=args.smoke_classes,
    )
    num_classes = len(class_names)

    num_workers = int(data_cfg.get("num_workers", 4))
    if args.smoke_classes > 0 and sys.platform == "win32":
        num_workers = min(num_workers, 2)
    batch_size = int(train_cfg.get("batch_size", 128))
    eval_batch_size = min(256, max(32, batch_size))

    augmentor = FaceTrainAugmentor(level=str(aug_cfg.get("level", "medium")))
    train_loader, pk_sampler = make_train_loader(
        train_items, augmentor, data_cfg, batch_size=batch_size, seed=seed, num_workers=num_workers
    )
    train_eval_loader = DataLoader(
        FaceDataset(train_items, augmentor=None),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_hard_seed = int(data_cfg.get("val_hard_seed", 2026))
    val_loader = DataLoader(
        FaceDataset(val_items, augmentor=None),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_hard_loader = DataLoader(
        FaceDataset(val_items, augmentor=DeterministicHardValAugmentor(seed=val_hard_seed)),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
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

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        metrics = evaluate_internal_retrieval(
            backbone,
            train_eval_loader,
            val_loader,
            num_classes,
            device,
            use_amp,
            val_hard_loader=val_hard_loader,
        )
        ep_sec = time.perf_counter() - ep_t0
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
            f"score={metrics['select_score']:.4f} | lr={lr_str} | {ep_sec:.1f}s{mark}"
        )
        history.append(
            {
                "epoch": epoch,
                "stage": current_stage,
                "loss": round(avg_loss, 5),
                "val_top1": metrics["clean_top1"],
                "val_top5": metrics["clean_top5"],
                "clean_gap": metrics["clean_gap"],
                "val_hard_top1": metrics["hard_top1"],
                "val_hard_top5": metrics["hard_top5"],
                "hard_gap": metrics["hard_gap"],
                "select_score": metrics["select_score"],
                "lrs": [round(lr, 8) for lr in cur_lrs],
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
    hist_path = output_dir / f"{exp_id}_history.json"
    hist_payload = {
        "exp_id": exp_id,
        "round": round_name,
        "config": cfg,
        "num_classes": num_classes,
        "num_train": len(train_items),
        "num_val": len(val_items),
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
                "num_train": len(train_items),
                "num_val": len(val_items),
                "elapsed_sec": elapsed_sec,
                "ckpt_path": str(best_ckpt_path),
                "last_ckpt_path": str(last_ckpt_path),
                "timestamp": now_str,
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
    print(f"[最优权重] {best_ckpt_path}")
    print(f"[末轮权重] {last_ckpt_path}")
    print(f"[曲线日志] {hist_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
