"""AdaFace / CVLFace IResNet 骨干网络定义与权重加载工具（无额外重型依赖）。"""

from __future__ import annotations

from collections import namedtuple
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn import (
    BatchNorm1d,
    BatchNorm2d,
    Conv2d,
    Dropout,
    Linear,
    MaxPool2d,
    Module,
    PReLU,
    ReLU,
    Sequential,
    Sigmoid,
)


class Flatten(Module):
    """使用 reshape 展平特征图，兼容非连续内存张量。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), -1)


class SEModule(Module):
    """Squeeze-and-Excitation 通道注意力模块。"""

    def __init__(self, channels: int, reduction: int) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = Conv2d(channels, channels // reduction, kernel_size=1, padding=0, bias=False)
        nn.init.xavier_uniform_(self.fc1.weight.data)
        self.relu = ReLU(inplace=True)
        self.fc2 = Conv2d(channels // reduction, channels, kernel_size=1, padding=0, bias=False)
        self.sigmoid = Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.sigmoid(self.fc2(self.relu(self.fc1(self.avg_pool(x)))))
        return x * scale


class BasicBlockIR(Module):
    """IResNet 基础残差块。"""

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer: Module = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth),
            )
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(depth),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)


class BasicBlockIRSE(BasicBlockIR):
    """带 SE 模块的 IResNet 基础残差块。"""

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__(in_channel, depth, stride)
        self.res_layer.add_module("se_block", SEModule(depth, 16))


class BottleneckIR(Module):
    """IResNet 深层瓶颈残差块（152/200 层使用）。"""

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__()
        reduction_channel = depth // 4
        if in_channel == depth:
            self.shortcut_layer: Module = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth),
            )
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, reduction_channel, (1, 1), (1, 1), 0, bias=False),
            BatchNorm2d(reduction_channel),
            PReLU(reduction_channel),
            Conv2d(reduction_channel, reduction_channel, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(reduction_channel),
            PReLU(reduction_channel),
            Conv2d(reduction_channel, depth, (1, 1), stride, 0, bias=False),
            BatchNorm2d(depth),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)


class BottleneckIRSE(BottleneckIR):
    """带 SE 模块的 IResNet 瓶颈残差块。"""

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__(in_channel, depth, stride)
        self.res_layer.add_module("se_block", SEModule(depth, 16))


_BlockSpec = namedtuple("BlockSpec", ["in_channel", "depth", "stride"])

_ARCH_CONFIGS: dict[int, list[tuple[int, int, int]]] = {
    18: [(64, 64, 2), (64, 128, 2), (128, 256, 2), (256, 512, 2)],
    34: [(64, 64, 3), (64, 128, 4), (128, 256, 6), (256, 512, 3)],
    50: [(64, 64, 3), (64, 128, 4), (128, 256, 14), (256, 512, 3)],
    100: [(64, 64, 3), (64, 128, 13), (128, 256, 30), (256, 512, 3)],
    152: [(64, 256, 3), (256, 512, 8), (512, 1024, 36), (1024, 2048, 3)],
    200: [(64, 256, 3), (256, 512, 24), (512, 1024, 36), (1024, 2048, 3)],
}


def _make_blocks(num_layers: int) -> list[list[_BlockSpec]]:
    if num_layers not in _ARCH_CONFIGS:
        raise ValueError(f"不支持的 IResNet 层数: {num_layers}")
    blocks: list[list[_BlockSpec]] = []
    for in_c, depth, num_units in _ARCH_CONFIGS[num_layers]:
        stage = [_BlockSpec(in_c, depth, 2)]
        stage.extend(_BlockSpec(depth, depth, 1) for _ in range(num_units - 1))
        blocks.append(stage)
    return blocks


class Backbone(Module):
    """兼容 CVLFace / AdaFace 权重键名的 IResNet 人脸特征提取骨干。"""

    def __init__(
        self,
        input_size: tuple[int, int] = (112, 112),
        num_layers: int = 100,
        mode: str = "ir",
        flip: bool = False,
        output_dim: int = 512,
    ) -> None:
        super().__init__()
        if input_size[0] not in (112, 224):
            raise ValueError("input_size 必须为 (112, 112) 或 (224, 224)")
        if mode not in ("ir", "ir_se"):
            raise ValueError("mode 必须为 'ir' 或 'ir_se'")

        self.input_layer = Sequential(
            Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            BatchNorm2d(64),
            PReLU(64),
        )
        blocks = _make_blocks(num_layers)
        if num_layers <= 100:
            unit_module = BasicBlockIR if mode == "ir" else BasicBlockIRSE
            output_channel = 512
        else:
            unit_module = BottleneckIR if mode == "ir" else BottleneckIRSE
            output_channel = 2048

        feat_spatial = 7 if input_size[0] == 112 else 14
        self.output_layer = Sequential(
            BatchNorm2d(output_channel),
            Dropout(0.4),
            Flatten(),
            Linear(output_channel * feat_spatial * feat_spatial, output_dim),
            BatchNorm1d(output_dim, affine=False),
        )

        modules = [
            unit_module(spec.in_channel, spec.depth, spec.stride)
            for stage in blocks
            for spec in stage
        ]
        self.body = Sequential(*modules)
        self.flip = flip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.flip:
            x = x.flip(1)
        x = self.input_layer(x)
        x = self.body(x)
        return self.output_layer(x)


def build_ir_backbone(arch: str = "ir101", output_dim: int = 512) -> Backbone:
    """按架构名构建 IResNet 骨干网络。"""
    arch_map: dict[str, tuple[int, str]] = {
        "ir18": (18, "ir"),
        "ir34": (34, "ir"),
        "ir50": (50, "ir"),
        "ir101": (100, "ir"),
        "ir_se50": (50, "ir_se"),
        "ir_se101": (100, "ir_se"),
    }
    key = arch.lower().strip()
    if key not in arch_map:
        raise ValueError(f"不支持的架构: {arch}")
    num_layers, mode = arch_map[key]
    return Backbone(input_size=(112, 112), num_layers=num_layers, mode=mode, output_dim=output_dim)


def _extract_backbone_state_dict(raw_ckpt: Any) -> dict[str, torch.Tensor]:
    """兼容 CVLFace / PyTorch Lightning / 微调保存的多种权重格式。"""
    if isinstance(raw_ckpt, dict):
        if "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
            sd = raw_ckpt["state_dict"]
        elif "backbone" in raw_ckpt and isinstance(raw_ckpt["backbone"], dict):
            sd = raw_ckpt["backbone"]
        elif "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict):
            sd = raw_ckpt["model"]
        else:
            sd = raw_ckpt
    else:
        raise TypeError(f"无法解析的权重对象类型: {type(raw_ckpt)}")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        new_k = k
        for prefix in ("module.", "backbone.", "model.", "net."):
            if new_k.startswith(prefix):
                new_k = new_k[len(prefix) :]
        # 丢弃训练期分类头权重（如 head.weight / arcface.kernel 等）
        if new_k.startswith(("input_layer.", "body.", "output_layer.")):
            cleaned[new_k] = v
    if not cleaned:
        raise KeyError("权重文件中未找到 input_layer/body/output_layer 参数")
    return cleaned


def load_adaface_backbone(
    ckpt_path: str | Path,
    arch: str = "ir101",
    device: str | torch.device = "cuda",
) -> Backbone:
    """加载 AdaFace 预训练或微调权重并返回 eval 模式骨干。"""
    ckpt_path = Path(ckpt_path)
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = _extract_backbone_state_dict(raw)
    model = build_ir_backbone(arch=arch)
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model
