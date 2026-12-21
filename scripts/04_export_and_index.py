"""Phase 5 模型导出与建库脚本：FP16 ONNX 导出、数值对齐、延迟基准与全量 FAISS 底库构建。

核心口径严格对齐 ``03_eval_and_report.py`` 与 ``r6_grid_search.py``：
- Unicode 安全读图（``np.fromfile`` + ``cv2.imdecode``）；
- BGR -> RGB -> ``(x / 255.0 - 0.5) / 0.5`` -> NCHW (B, 3, 112, 112)；
- 水平翻转 TTA：原图与翻转图特征各自 L2 归一化后相加，再整体 L2 归一化；
- 每位老师 ``kmeans:3`` 聚类（``KMeans(n_clusters=3, n_init=5, random_state=42)``）后 L2 归一化；
- 拒识联合得分 ``S = top1_sim + alpha * (top1_sim - top2_sim)``，``alpha = 0.2``。

重要导入铁律：在导入 ``onnxruntime`` 之前必须先执行 ``p1_common.setup_cuda_dll_dirs()``
并提前 ``import torch``，防止 ONNXRuntime-GPU DLL 加载失败或静默退回 CPU。
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

# 关键避坑：必须在导入 onnxruntime 之前注册 CUDA DLL 并提前 import torch
p1_common.setup_cuda_dll_dirs()
import torch  # noqa: E402

import faiss  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.transformers.float16 import convert_float_to_float16  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

import adaface_backbone  # noqa: E402

WORKSPACE = p1_common.WORKSPACE

ARCH = "ir101"
EMBEDDING_DIM = 512
INPUT_SIZE = (112, 112)
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}

DEFAULT_CKPT = "models/finetuned/R5_exp05a_data_med_e25_best.pt"
DEFAULT_ONNX_OUT = "models/onnx/kagami_r5_05a_fp16.onnx"
DEFAULT_ONNX_DIR = "models/onnx"
DEFAULT_CLEAN_DIR = "data/raw_faces_clean"
DEFAULT_INDEX_DIR = "data/index"

# 额外可导出的集成模型：(别名, 源权重相对路径, 输出文件名)
ENSEMBLE_EXPORT_SPECS: list[tuple[str, str, str]] = [
    (
        "05b",
        "models/finetuned/R5_exp05b_data_heavy_e25_best.pt",
        "kagami_r5_05b_fp16.onnx",
    ),
    (
        "adaface_base",
        "models/adaface_ir101_webface12m/pretrained_model/model.pt",
        "kagami_adaface_base_fp16.onnx",
    ),
]

# 与 R6 校准结果保持一致的拒识口径（单模 05a 极速档）
MARGIN_ALPHA = 0.2
GREEN_TAU = 0.4533
YELLOW_TAU = 0.3329
RED_BELOW = 0.3329

# 三模满配（05a + 05b + adaface_base）拒识口径与模型权重
ENSEMBLE_GREEN_TAU = 0.4417
ENSEMBLE_YELLOW_TAU = 0.3515
ENSEMBLE_RED_BELOW = 0.3515
SCORE_FORMULA = "top1_sim + alpha * (top1_sim - top2_sim)"

# 三模满配建库规格：使用严格一致的老师顺序与 vector_id 顺序，各建一份 FAISS
ENSEMBLE_INDEX_MODELS: list[dict[str, Any]] = [
    {
        "alias": "05a",
        "weight": 0.4,
        "onnx_filename": "kagami_r5_05a_fp16.onnx",
        "faiss_file": "all_teachers.faiss",
        "source_ckpt": DEFAULT_CKPT,
    },
    {
        "alias": "05b",
        "weight": 0.4,
        "onnx_filename": "kagami_r5_05b_fp16.onnx",
        "faiss_file": "all_teachers_05b.faiss",
        "source_ckpt": "models/finetuned/R5_exp05b_data_heavy_e25_best.pt",
    },
    {
        "alias": "adaface_base",
        "weight": 0.2,
        "onnx_filename": "kagami_adaface_base_fp16.onnx",
        "faiss_file": "all_teachers_adaface_base.faiss",
        "source_ckpt": "models/adaface_ir101_webface12m/pretrained_model/model.pt",
    },
]

# 尽量降低 ONNXRuntime 噪音日志，并在可用时预加载 CUDA DLL
try:
    ort.set_default_logger_severity(3)
except Exception:  # pragma: no cover - 依赖具体 ORT 版本
    pass
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as exc:  # pragma: no cover
        print(f"[CUDA] ort.preload_dlls 跳过: {exc}")


# ---------------------------------------------------------------------------
# 通用路径 / 图像 / 归一化辅助函数
# ---------------------------------------------------------------------------


def resolve_workspace_path(value: str | Path) -> Path:
    """将相对路径解析到项目根目录 WORKSPACE，绝对路径保持不变。"""
    p = Path(value)
    return p if p.is_absolute() else WORKSPACE / p


def rel_posix(path: Path) -> str:
    """优先返回相对 WORKSPACE 的 POSIX 路径，便于写入元数据与跨平台展示。"""
    try:
        return path.resolve().relative_to(WORKSPACE.resolve()).as_posix()
    except ValueError:
        return str(path)


def imread_unicode(path: Path) -> np.ndarray:
    """Unicode 路径安全读取 BGR 图像（对齐 03_eval_and_report.py）。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """L2 归一化向量或批量矩阵（对齐 03_eval_and_report.py）。"""
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def preprocess_single_bgr(img_bgr: np.ndarray, flip: bool = False) -> np.ndarray:
    """单张 BGR 图 -> NCHW float32 (1, 3, 112, 112)，严格复用 AdaFace 的 RGB 归一化口径。"""
    img = cv2.flip(img_bgr, 1) if flip else img_bgr
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    norm = (rgb / 255.0 - 0.5) / 0.5
    nchw = np.transpose(norm, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def preprocess_bgr_batch(bgr_imgs: list[np.ndarray]) -> np.ndarray:
    """批量 BGR 图 -> NCHW float32 (B, 3, 112, 112)，与 03_eval_and_report.py 完全一致。"""
    rgb_batch = np.stack(
        [
            (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) / 0.5
            for im in bgr_imgs
        ],
        axis=0,
    )
    return np.ascontiguousarray(np.transpose(rgb_batch, (0, 3, 1, 2)), dtype=np.float32)


def atomic_write_text(path: Path, text: str) -> None:
    """以 UTF-8 原子写入文本文件（兼容 Unicode 路径）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# ONNX Runtime 会话与特征提取
# ---------------------------------------------------------------------------


def create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    """创建启用全图优化的 InferenceSession，并打印/校验实际生效的 ExecutionProvider。"""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    providers = list(session.get_providers())
    print(f"[ONNXRuntime] 模型: {onnx_path}")
    print(f"[ONNXRuntime] session.get_providers() = {providers}")
    if "CUDAExecutionProvider" in providers:
        print("[ONNXRuntime] OK: CUDAExecutionProvider 已生效（GPU 推理）")
    else:
        print(
            "[ONNXRuntime] WARNING: CUDAExecutionProvider 未生效，"
            "当前实际退回 CPUExecutionProvider，延迟将明显偏高！请检查 CUDA DLL / onnxruntime-gpu。"
        )
    return session


class OnnxEmbedder:
    """ONNX Runtime FP16 特征提取器，预处理与 TTA 口径严格对齐 03_eval_and_report.py。"""

    def __init__(self, name: str, onnx_path: Path) -> None:
        self.name = name
        self.onnx_path = onnx_path
        self.session = create_ort_session(onnx_path)
        self.providers: list[str] = list(self.session.get_providers())
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def forward_nchw(self, batch_nchw: np.ndarray) -> np.ndarray:
        """执行一次 ONNX 前向，返回 float32 特征 (B, 512)。"""
        arr = np.ascontiguousarray(batch_nchw, dtype=np.float32)
        out = self.session.run([self.output_name], {self.input_name: arr})[0]
        return np.asarray(out, dtype=np.float32)

    def embed_single_bgr(self, img_bgr: np.ndarray, tta: bool = False) -> np.ndarray:
        """单图端到端（预处理 -> 前向 -> L2 归一化）提特征；tta=True 时原图+翻转各自 batch=1。"""
        emb = l2_normalize(self.forward_nchw(preprocess_single_bgr(img_bgr, flip=False))[0], axis=-1)
        if not tta:
            return emb
        emb_flip = l2_normalize(
            self.forward_nchw(preprocess_single_bgr(img_bgr, flip=True))[0], axis=-1
        )
        return l2_normalize(emb + emb_flip, axis=-1)

    def embed_single_bgr_tta_batch2(self, img_bgr: np.ndarray) -> np.ndarray:
        """单图 TTA 合并为 batch=2 前向（原图与水平翻转拼同一 batch），含预处理与 L2 归一化。"""
        batch = np.concatenate(
            [
                preprocess_single_bgr(img_bgr, flip=False),
                preprocess_single_bgr(img_bgr, flip=True),
            ],
            axis=0,
        )
        feats = l2_normalize(self.forward_nchw(batch), axis=1)
        return l2_normalize(feats[0] + feats[1], axis=-1)

    def extract_paths(
        self,
        paths: list[Path],
        batch_size: int = 128,
        tta: bool = True,
        desc: str = "",
    ) -> np.ndarray:
        """批量读取 Unicode 路径净图并提取 L2 归一化特征矩阵 (N, 512)。"""
        total = len(paths)
        if total == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        batch_size = max(1, int(batch_size))
        all_feats: list[np.ndarray] = []
        for start in range(0, total, batch_size):
            chunk_paths = paths[start : start + batch_size]
            imgs = [imread_unicode(p) for p in chunk_paths]
            emb = l2_normalize(self.forward_nchw(preprocess_bgr_batch(imgs)), axis=1)
            if tta:
                flips = [cv2.flip(im, 1) for im in imgs]
                emb_flip = l2_normalize(self.forward_nchw(preprocess_bgr_batch(flips)), axis=1)
                emb = l2_normalize(emb + emb_flip, axis=1)
            all_feats.append(emb.astype(np.float32, copy=False))
            if desc and (
                start + len(chunk_paths) == total
                or (start // batch_size) % 20 == 0
            ):
                print(
                    f"  [{self.name}] {desc}: {start + len(chunk_paths)}/{total} "
                    f"(batch={batch_size}, TTA={tta})"
                )
        return np.vstack(all_feats).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# FP16 ONNX 导出
# ---------------------------------------------------------------------------


def _toposort_onnx_graph(model: onnx.ModelProto) -> None:
    """对 ONNX 图节点执行稳定拓扑排序，修复 convert_float_to_float16(keep_io_types=True)
    将 Cast 节点插到图末尾导致的 ValidationError。"""
    nodes = list(model.graph.node)
    if len(nodes) <= 1:
        return
    producer: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = idx

    indegree = [0] * len(nodes)
    deps: list[list[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_p: set[int] = set()
        for inp in node.input:
            if inp and inp in producer:
                p_idx = producer[inp]
                if p_idx != idx and p_idx not in seen_p:
                    seen_p.add(p_idx)
                    deps[p_idx].append(idx)
                    indegree[idx] += 1

    # 使用最小堆保持原始节点顺序的稳定性
    import heapq

    heap = [idx for idx, deg in enumerate(indegree) if deg == 0]
    heapq.heapify(heap)
    sorted_indices: list[int] = []
    while heap:
        cur = heapq.heappop(heap)
        sorted_indices.append(cur)
        for nxt in deps[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(sorted_indices) != len(nodes):
        print("[导出] WARNING: 拓扑排序未覆盖全部节点（可能存在环），保留原节点顺序")
        return

    del model.graph.node[:]
    model.graph.node.extend(nodes[i] for i in sorted_indices)


def export_fp16_onnx(
    ckpt_path: Path,
    onnx_out: Path,
    arch: str = ARCH,
    opset_version: int = 17,
) -> dict[str, Any]:
    """将 PyTorch AdaFace IResNet 权重导出为 FP16 ONNX（输入输出保持 float32）。

    流程：
    1. 在 CPU 上以 legacy TorchScript 导出器导出临时 FP32 ONNX（dynamic batch）；
    2. 使用 ``convert_float_to_float16(..., keep_io_types=True)`` 转为 FP16；
    3. 原子写入目标路径并用 ``onnx.checker.check_model`` 校验；
    4. 全程清理临时 FP32 ONNX 及可能的外部权重文件。
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(f"权重文件不存在: {ckpt_path}")
    onnx_out.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"[导出] 源权重: {ckpt_path}")
    print(f"[导出] 目标 FP16 ONNX: {onnx_out}")

    # 导出阶段固定使用 CPU，避免 legacy exporter 绑定 GPU 设备，同时保证图结构可移植
    model = adaface_backbone.load_adaface_backbone(ckpt_path, arch=arch, device="cpu")
    model.eval()
    dummy = torch.randn(1, 3, INPUT_SIZE[0], INPUT_SIZE[1], dtype=torch.float32, device="cpu")

    fp32_size_mb = 0.0
    op_counts: dict[str, int] = {}
    bn_reduce_ops: dict[str, int] = {}

    with tempfile.TemporaryDirectory(prefix="kagami_fp16_export_") as tmp_dir:
        tmp_fp32 = Path(tmp_dir) / f"{ckpt_path.stem}_fp32.onnx"
        export_kwargs: dict[str, Any] = {
            "model": model,
            "args": dummy,
            "f": str(tmp_fp32),
            "export_params": True,
            "opset_version": opset_version,
            "do_constant_folding": True,
            "input_names": ["input"],
            "output_names": ["embedding"],
            "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
        }
        # PyTorch 2.6 默认 dynamo=True 走新导出器；这里显式锁定 legacy TorchScript 导出器
        try:
            export_signature = inspect.signature(torch.onnx.export)
            if "dynamo" in export_signature.parameters:
                export_kwargs["dynamo"] = False
        except (TypeError, ValueError):
            pass

        print(
            f"[导出] 正在导出临时 FP32 ONNX "
            f"(opset={opset_version}, legacy exporter, dynamic batch)..."
        )
        try:
            torch.onnx.export(**export_kwargs)
        except TypeError:
            # 兼容极老版本 PyTorch 不认识 dynamo 关键字的情况
            export_kwargs.pop("dynamo", None)
            torch.onnx.export(**export_kwargs)

        if not tmp_fp32.exists() or tmp_fp32.stat().st_size == 0:
            raise RuntimeError("FP32 ONNX 导出失败：未生成有效临时文件")
        fp32_size_mb = tmp_fp32.stat().st_size / (1024 * 1024)
        print(f"[导出] 临时 FP32 ONNX 体积: {fp32_size_mb:.2f} MB")

        onnx_model = onnx.load(str(tmp_fp32))
        # 若导出器意外写入外部权重，先内联回模型，确保最终 FP16 单文件自包含
        try:
            ext_helper = getattr(onnx, "external_data_helper", None)
            if ext_helper is not None and hasattr(ext_helper, "convert_model_from_external_data"):
                ext_helper.convert_model_from_external_data(onnx_model)
        except Exception as exc:
            print(f"[导出] 提示: 外部权重内联检查跳过: {exc}")

        # 排查日志：记录图算子统计，若 BatchNorm / Reduce 数值异常可据此定位
        op_counts = dict(Counter(node.op_type for node in onnx_model.graph.node))
        bn_reduce_ops = {
            op: cnt
            for op, cnt in op_counts.items()
            if op in ("BatchNormalization", "ReduceMean", "ReduceSum", "AveragePool", "GlobalAveragePool")
        }
        top_ops = ", ".join(f"{op}x{cnt}" for op, cnt in Counter(op_counts).most_common(8))
        print(f"[导出] FP32 图算子概览: {top_ops}")
        if bn_reduce_ops:
            print(f"[导出] 重点算子计数 (BatchNorm/Reduce 类): {bn_reduce_ops}")
        else:
            print("[导出] 未检测到 BatchNorm/Reduce 类算子")

        print("[导出] 正在转换 FP16 (keep_io_types=True，输入输出维持 float32)...")
        fp16_model = convert_float_to_float16(onnx_model, keep_io_types=True)
        _toposort_onnx_graph(fp16_model)

        # 直接序列化为 bytes 写入，彻底规避 Windows 中文路径问题；先写同目录临时文件再原子替换
        out_bytes = fp16_model.SerializeToString()
        tmp_out = onnx_out.with_name(onnx_out.name + ".tmp")
        try:
            tmp_out.write_bytes(out_bytes)
            os.replace(tmp_out, onnx_out)
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

        # 显式清理临时 FP32 及可能伴生的外部权重文件（TemporaryDirectory 退出再兜底）
        try:
            if tmp_fp32.exists():
                tmp_fp32.unlink()
            for sidecar in Path(tmp_dir).glob(tmp_fp32.name + "*"):
                sidecar.unlink()
        except OSError:
            pass

    size_mb = onnx_out.stat().st_size / (1024 * 1024)
    print(f"[导出] 目标 FP16 ONNX 体积: {size_mb:.2f} MB (IR-101 FP16 预期约 120-145 MB)")

    # 真实落盘回读校验，确保文件可加载且图有效
    try:
        reloaded = onnx.load(str(onnx_out), load_external_data=False)
        onnx.checker.check_model(reloaded)
        print("[导出] onnx.checker.check_model 校验通过")
    except Exception as exc:
        raise RuntimeError(f"FP16 ONNX 校验失败: {exc}") from exc

    return {
        "onnx_path": onnx_out,
        "size_mb": round(size_mb, 2),
        "fp32_size_mb": round(fp32_size_mb, 2),
        "opset": opset_version,
        "op_counts": op_counts,
        "bn_reduce_ops": bn_reduce_ops,
    }


# ---------------------------------------------------------------------------
# PyTorch vs FP16 ONNX 数值对齐 + 延迟基准
# ---------------------------------------------------------------------------


def extract_torch_features(
    model: torch.nn.Module,
    paths: list[Path],
    device: torch.device,
    batch_size: int = 32,
    tta: bool = False,
) -> np.ndarray:
    """使用 PyTorch 骨干按 03 口径批量提取 L2 归一化特征。"""
    total = len(paths)
    if total == 0:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    batch_size = max(1, int(batch_size))
    all_feats: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, total, batch_size):
            chunk_paths = paths[start : start + batch_size]
            imgs = [imread_unicode(p) for p in chunk_paths]
            batch = preprocess_bgr_batch(imgs)
            tensor = torch.from_numpy(batch).to(device, non_blocking=True)
            feats = model(tensor).detach().cpu().numpy()
            emb = l2_normalize(feats, axis=1)
            if tta:
                flips = [cv2.flip(im, 1) for im in imgs]
                flip_tensor = torch.from_numpy(preprocess_bgr_batch(flips)).to(
                    device, non_blocking=True
                )
                feats_flip = model(flip_tensor).detach().cpu().numpy()
                emb_flip = l2_normalize(feats_flip, axis=1)
                emb = l2_normalize(emb + emb_flip, axis=1)
            all_feats.append(emb.astype(np.float32, copy=False))
    return np.vstack(all_feats).astype(np.float32, copy=False)


def verify_numeric_alignment(
    ckpt_path: Path,
    onnx_embedder: OnnxEmbedder,
    sample_paths: list[Path],
    arch: str = ARCH,
    batch_size: int = 32,
) -> dict[str, Any]:
    """抽样最多 32 张净图对比 PyTorch FP32 与 ONNX FP16 特征的余弦相似度。"""
    n = len(sample_paths)
    if n == 0:
        print("[对齐] WARNING: 无净图样本，跳过数值对齐")
        return {"count": 0, "passed": False}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(
        f"[对齐] PyTorch FP32 (tta=False) vs ONNX FP16 (tta=False)，"
        f"抽样 {n} 张净图，设备={device}"
    )
    model = adaface_backbone.load_adaface_backbone(ckpt_path, arch=arch, device=device)
    torch_feats = extract_torch_features(
        model,
        sample_paths,
        device=device,
        batch_size=max(1, min(batch_size, 32, n)),
        tta=False,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    onnx_feats = onnx_embedder.extract_paths(
        sample_paths,
        batch_size=max(1, min(batch_size, n)),
        tta=False,
        desc="数值对齐",
    )

    # 两者均已完成 L2 归一化，这里仍显式按余弦公式计算以排除尺度差异
    torch_norm = np.maximum(np.linalg.norm(torch_feats, axis=1), 1e-12)
    onnx_norm = np.maximum(np.linalg.norm(onnx_feats, axis=1), 1e-12)
    cosine = np.sum(torch_feats * onnx_feats, axis=1) / (torch_norm * onnx_norm)

    mean_cos = float(np.mean(cosine))
    min_cos = float(np.min(cosine))
    p05_cos = float(np.percentile(cosine, 5))
    passed = bool(mean_cos >= 0.999 and min_cos >= 0.995)

    print(
        f"[对齐] 余弦相似度: mean={mean_cos:.6f} | min={min_cos:.6f} | p05={p05_cos:.6f} "
        f"(要求 mean>=0.999 且 min>=0.995)"
    )
    if passed:
        print("[对齐] 达标：PyTorch FP32 与 FP16 ONNX 特征高度一致")
    else:
        print(
            "[WARNING] 数值对齐未达标！请优先检查 BatchNorm / Reduce 等算子 FP16 转换精度"
            "（见上方导出算子统计日志），必要时调整转换器的算子屏蔽列表后重新导出。"
        )
    return {
        "count": int(n),
        "mean": round(mean_cos, 6),
        "min": round(min_cos, 6),
        "p05": round(p05_cos, 6),
        "passed": passed,
    }


def p95_ms(durations_ms: list[float]) -> float:
    """计算耗时的 95 分位值（毫秒）。"""
    if not durations_ms:
        return 0.0
    return float(np.percentile(np.asarray(durations_ms, dtype=np.float64), 95))


def benchmark_latency_modes(
    embedder: OnnxEmbedder,
    sample_paths: list[Path],
    warmup: int = 10,
    iters: int = 100,
) -> dict[str, dict[str, float]]:
    """实测单图端到端延迟：预热 10 次后连续测 100 次，含预处理与 L2 归一化。"""
    imgs = [imread_unicode(p) for p in sample_paths[:32]]
    if not imgs:
        print("[测速] WARNING: 无净图样本，跳过延迟基准")
        return {}

    print("=" * 72)
    print(
        f"[测速] 单模 {embedder.name} | warmup={warmup}, iters={iters} | "
        "计时范围：预处理(BGR->RGB/归一化/NCHW) + ONNX 前向 + L2 归一化（不含磁盘读图）"
    )
    modes: list[tuple[str, str, Any]] = [
        ("tta_false_batch1", "tta=False (batch=1)", lambda im: embedder.embed_single_bgr(im, tta=False)),
        (
            "tta_true_serial_batch1",
            "tta=True (2x batch=1 串行)",
            lambda im: embedder.embed_single_bgr(im, tta=True),
        ),
        (
            "tta_true_batch2",
            "tta=True (batch=2 并行合并)",
            lambda im: embedder.embed_single_bgr_tta_batch2(im),
        ),
    ]

    results: dict[str, dict[str, float]] = {}
    for key, label, fn in modes:
        # 每种模式独立预热，避免首次图优化/显存分配污染计时
        for i in range(warmup):
            fn(imgs[i % len(imgs)])
        durations: list[float] = []
        for i in range(iters):
            img = imgs[i % len(imgs)]
            t0 = time.perf_counter()
            fn(img)
            durations.append((time.perf_counter() - t0) * 1000.0)
        mean_val = float(np.mean(durations))
        p95_val = p95_ms(durations)
        results[key] = {
            "mean_ms": round(mean_val, 3),
            "p95_ms": round(p95_val, 3),
        }
        print(f"  [测速] {label:<28} mean={mean_val:.2f} ms | p95={p95_val:.2f} ms")
    return results


def benchmark_tta_serial_ms(
    embedder: OnnxEmbedder,
    sample_paths: list[Path],
    warmup: int = 10,
    iters: int = 100,
) -> dict[str, float]:
    """单模 TTA (2x batch=1 串行) 单图平均/p95 延迟（含预处理与 L2 归一化）。"""
    imgs = [imread_unicode(p) for p in sample_paths[:32]]
    if not imgs:
        return {"mean_ms": 0.0, "p95_ms": 0.0}
    for i in range(warmup):
        embedder.embed_single_bgr(imgs[i % len(imgs)], tta=True)
    durations: list[float] = []
    for i in range(iters):
        img = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        embedder.embed_single_bgr(img, tta=True)
        durations.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(durations)), 3),
        "p95_ms": round(p95_ms(durations), 3),
    }


def benchmark_ensemble_tta_serial_ms(
    embedders: list[OnnxEmbedder],
    sample_paths: list[Path],
    warmup: int = 10,
    iters: int = 100,
) -> dict[str, float]:
    """多模型串联单图 TTA 延迟：每个模型依次执行 TTA(2x batch=1 串行)。"""
    imgs = [imread_unicode(p) for p in sample_paths[:32]]
    if not imgs or not embedders:
        return {"mean_ms": 0.0, "p95_ms": 0.0}

    def run_once(img: np.ndarray) -> None:
        for emb in embedders:
            # 串联推理：逐模型各自完成预处理 + 原图/翻转两路 TTA，与单模口径一致
            emb.embed_single_bgr(img, tta=True)

    for i in range(warmup):
        run_once(imgs[i % len(imgs)])
    durations: list[float] = []
    for i in range(iters):
        img = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        run_once(img)
        durations.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(durations)), 3),
        "p95_ms": round(p95_ms(durations), 3),
    }


def benchmark_tta_batch2_ms(
    embedder: OnnxEmbedder,
    sample_paths: list[Path],
    warmup: int = 10,
    iters: int = 100,
) -> dict[str, float]:
    """单模 TTA (batch=2 并行合并) 单图平均/p95 延迟（含预处理与 L2 归一化）。"""
    imgs = [imread_unicode(p) for p in sample_paths[:32]]
    if not imgs:
        return {"mean_ms": 0.0, "p95_ms": 0.0}
    for i in range(warmup):
        embedder.embed_single_bgr_tta_batch2(imgs[i % len(imgs)])
    durations: list[float] = []
    for i in range(iters):
        img = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        embedder.embed_single_bgr_tta_batch2(img)
        durations.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(durations)), 3),
        "p95_ms": round(p95_ms(durations), 3),
    }


def benchmark_ensemble_tta_batch2_ms(
    embedders: list[OnnxEmbedder],
    sample_paths: list[Path],
    warmup: int = 10,
    iters: int = 100,
) -> dict[str, float]:
    """多模型串联单图 TTA 延迟：每个模型依次执行 TTA(batch=2 并行合并)。"""
    imgs = [imread_unicode(p) for p in sample_paths[:32]]
    if not imgs or not embedders:
        return {"mean_ms": 0.0, "p95_ms": 0.0}

    def run_once(img: np.ndarray) -> None:
        for emb in embedders:
            emb.embed_single_bgr_tta_batch2(img)

    for i in range(warmup):
        run_once(imgs[i % len(imgs)])
    durations: list[float] = []
    for i in range(iters):
        img = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        run_once(img)
        durations.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(durations)), 3),
        "p95_ms": round(p95_ms(durations), 3),
    }


def export_and_benchmark_ensemble(
    main_embedder: OnnxEmbedder,
    onnx_dir: Path,
    sample_paths: list[Path],
    skip_export: bool,
) -> dict[str, Any]:
    """额外导出 05b 与 adaface_base FP16 ONNX，并测算单模及三模串行/并行 TTA 延迟。"""
    print("\n" + "=" * 72)
    print("[集成模型] 额外导出 05b 与 adaface_base FP16 ONNX，并测算单模/三模 TTA 延迟")

    extra_embedders: list[tuple[str, OnnxEmbedder]] = []
    for alias, ckpt_rel, out_name in ENSEMBLE_EXPORT_SPECS:
        ckpt_path = resolve_workspace_path(ckpt_rel)
        out_path = onnx_dir / out_name
        if skip_export:
            if not out_path.exists():
                print(
                    f"[集成模型] WARNING: 已启用 --skip-export 且缺少 {out_path}，跳过 {alias}"
                )
                continue
            print(f"[集成模型] 复用已有 ONNX ({alias}): {out_path}")
        else:
            if not ckpt_path.exists():
                print(f"[集成模型] WARNING: 权重不存在，跳过 {alias}: {ckpt_path}")
                continue
            export_fp16_onnx(ckpt_path, out_path, arch=ARCH)
        extra_embedders.append((alias, OnnxEmbedder(name=out_path.stem, onnx_path=out_path)))

    if not sample_paths:
        print("[集成模型] WARNING: 无净图样本，跳过延迟测算")
        return {
            "single_tta_serial_ms": {},
            "ensemble_tta_serial_ms": {},
            "single_tta_batch2_ms": {},
            "ensemble_tta_batch2_ms": {},
            "ensemble_models": [],
        }

    sessions: list[tuple[str, OnnxEmbedder]] = [("05a", main_embedder)] + extra_embedders
    single_latency: dict[str, dict[str, float]] = {}
    single_batch2_latency: dict[str, dict[str, float]] = {}
    for alias, emb in sessions:
        res = benchmark_tta_serial_ms(emb, sample_paths)
        single_latency[alias] = res
        print(
            f"  [集成测速] 单模 {alias:<12} TTA (2x batch=1 串行): "
            f"mean={res['mean_ms']:.2f} ms | p95={res['p95_ms']:.2f} ms"
        )
        res2 = benchmark_tta_batch2_ms(emb, sample_paths)
        single_batch2_latency[alias] = res2
        print(
            f"  [集成测速] 单模 {alias:<12} TTA (batch=2 并行合并): "
            f"mean={res2['mean_ms']:.2f} ms | p95={res2['p95_ms']:.2f} ms"
        )

    names = " + ".join(alias for alias, _ in sessions)
    ensemble_res = benchmark_ensemble_tta_serial_ms([emb for _, emb in sessions], sample_paths)
    sum_means = float(sum(single_latency[a]["mean_ms"] for a, _ in sessions))
    print(
        f"  [集成测速] {len(sessions)} 模串联 ({names}) TTA (2x batch=1 串行): "
        f"mean={ensemble_res['mean_ms']:.2f} ms | p95={ensemble_res['p95_ms']:.2f} ms "
        f"(单模均值之和={sum_means:.2f} ms)"
    )
    ensemble_batch2_res = benchmark_ensemble_tta_batch2_ms(
        [emb for _, emb in sessions], sample_paths
    )
    sum_batch2_means = float(sum(single_batch2_latency[a]["mean_ms"] for a, _ in sessions))
    print(
        f"  [集成测速] {len(sessions)} 模串联 ({names}) TTA (batch=2 并行合并): "
        f"mean={ensemble_batch2_res['mean_ms']:.2f} ms | "
        f"p95={ensemble_batch2_res['p95_ms']:.2f} ms "
        f"(单模均值之和={sum_batch2_means:.2f} ms)"
    )
    return {
        "single_tta_serial_ms": single_latency,
        "ensemble_tta_serial_ms": ensemble_res,
        "single_tta_batch2_ms": single_batch2_latency,
        "ensemble_tta_batch2_ms": ensemble_batch2_res,
        "ensemble_models": [alias for alias, _ in sessions],
    }


# ---------------------------------------------------------------------------
# 净图扫描、FAISS 底库与元数据构建
# ---------------------------------------------------------------------------


def scan_clean_gallery(
    clean_root: Path,
    limit_teachers: int | None = None,
) -> dict[str, list[Path]]:
    """扫描 clean_root 下全部非 '_' 开头老师目录的 .png/.jpg/.jpeg 净图。"""
    if not clean_root.exists():
        raise FileNotFoundError(f"净图目录不存在: {clean_root}")

    teacher_dirs = [
        d
        for d in sorted(clean_root.iterdir(), key=lambda p: p.name)
        if d.is_dir() and not d.name.startswith("_")
    ]
    if limit_teachers is not None:
        teacher_dirs = teacher_dirs[: max(0, int(limit_teachers))]

    gallery: dict[str, list[Path]] = {}
    for d in teacher_dirs:
        imgs = sorted(
            p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if imgs:
            gallery[d.name] = imgs
    return gallery


def select_sample_paths(paths: list[Path], max_count: int = 32) -> list[Path]:
    """从全量净图中确定性均匀抽样最多 max_count 张，覆盖不同老师与图片。"""
    if not paths:
        return []
    if len(paths) <= max_count:
        return list(paths)
    idxs = np.linspace(0, len(paths) - 1, max_count).astype(int).tolist()
    unique_idxs = list(dict.fromkeys(idxs))
    return [paths[i] for i in unique_idxs]


def safe_head_preview_rel(clean_root: Path, teacher_folder: str, image_path: Path) -> str:
    """返回安全纯人头预览相对路径。

    优先使用 ``_heads/<teacher_folder>/<stem>.jpg``；缺失时回退到 112x112 净图相对路径，
    绝不引用原片整帧。
    """
    rel_head = Path("_heads") / teacher_folder / f"{image_path.stem}.jpg"
    if (clean_root / rel_head).is_file():
        return rel_head.as_posix()
    return image_path.relative_to(clean_root).as_posix()


def safe_write_faiss_index(index: Any, out_path: Path) -> None:
    """Unicode 路径安全写入 FAISS 索引（serialize_index + bytes 原子落盘，失败退回 ASCII 临时文件）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: bytes
    try:
        serialized = faiss.serialize_index(index)
        if isinstance(serialized, np.ndarray):
            payload = np.ascontiguousarray(serialized, dtype=np.uint8).tobytes()
        else:
            payload = bytes(serialized)
    except Exception as exc:
        print(f"[FAISS] serialize_index 失败，退回 ASCII 临时文件写入: {exc}")
        with tempfile.TemporaryDirectory(prefix="kagami_faiss_") as tmp_dir:
            tmp_ascii = Path(tmp_dir) / "all_teachers.faiss"
            faiss.write_index(index, str(tmp_ascii))
            payload = tmp_ascii.read_bytes()

    tmp_out = out_path.with_name(out_path.name + ".tmp")
    try:
        tmp_out.write_bytes(payload)
        os.replace(tmp_out, out_path)
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass


def safe_read_faiss_index(path: Path) -> Any:
    """Unicode 路径安全读取 FAISS 索引。"""
    if not path.exists():
        raise FileNotFoundError(f"FAISS 索引不存在: {path}")
    try:
        raw = np.frombuffer(path.read_bytes(), dtype=np.uint8).copy()
        return faiss.deserialize_index(raw)
    except Exception as exc:
        print(f"[FAISS] deserialize_index 失败，退回 faiss.read_index: {exc}")
        return faiss.read_index(str(path))


def cluster_teacher_features(t_feats: np.ndarray) -> np.ndarray:
    """按 kmeans:3 口径对单个老师的 L2 归一化特征聚类，并返回 L2 归一化中心。"""
    t_feats = np.ascontiguousarray(t_feats, dtype=np.float32)
    n = t_feats.shape[0]
    if n == 0:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    # 与 r6_grid_search.py 的 kmeans:3 完全一致
    if n <= 3:
        centers = t_feats.copy()
    else:
        km = KMeans(n_clusters=3, n_init=5, random_state=42)
        km.fit(t_feats)
        centers = l2_normalize(km.cluster_centers_, axis=1).astype(np.float32)
    return np.ascontiguousarray(centers, dtype=np.float32)


def build_faiss_gallery(
    gallery_map: dict[str, list[Path]],
    embedder: OnnxEmbedder,
    clean_root: Path,
    index_dir: Path,
    ckpt_path: Path,
    onnx_path: Path,
    batch_size: int = 128,
    model_name: str = "",
) -> dict[str, Any]:
    """全量提取净图特征，按老师执行 kmeans:3 聚类并构建 FAISS 底库与 gallery_meta.json。"""
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "all_teachers.faiss"
    meta_path = index_dir / "gallery_meta.json"

    folders = sorted(gallery_map.keys())
    all_paths: list[Path] = []
    slices: dict[str, tuple[int, int]] = {}
    offset = 0
    for folder in folders:
        imgs = gallery_map[folder]
        slices[folder] = (offset, offset + len(imgs))
        all_paths.extend(imgs)
        offset += len(imgs)

    print("\n" + "=" * 72)
    print(
        f"[建库] 开始特征提取: {len(folders)} 位有图老师 / {len(all_paths)} 张净图 | "
        f"ONNX={embedder.onnx_path} | TTA=True | batch_size={batch_size}"
    )
    feats = embedder.extract_paths(
        all_paths,
        batch_size=batch_size,
        tta=True,
        desc="底库提特征",
    )

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    all_centers: list[np.ndarray] = []
    vector_to_teacher: list[dict[str, Any]] = []
    per_folder: dict[str, dict[str, Any]] = {}
    global_vid = 0

    for folder in folders:
        start, end = slices[folder]
        imgs = gallery_map[folder]
        t_feats = np.ascontiguousarray(feats[start:end], dtype=np.float32)
        n = t_feats.shape[0]
        centers = cluster_teacher_features(t_feats)

        previews: list[str] = []
        vec_ids: list[int] = []
        for c_idx in range(centers.shape[0]):
            # 在该老师原始特征中寻找与当前聚类中心余弦相似度最高的净图
            sims = t_feats @ centers[c_idx]
            best_local = int(np.argmax(sims))
            preview_rel = safe_head_preview_rel(clean_root, folder, imgs[best_local])
            previews.append(preview_rel)
            vec_ids.append(global_vid)
            vector_to_teacher.append(
                {
                    "vector_id": global_vid,
                    "teacher_folder": folder,
                    "center_idx": int(c_idx),
                    "preview_head_rel": preview_rel,
                }
            )
            all_centers.append(centers[c_idx])
            global_vid += 1

        per_folder[folder] = {
            "image_count": int(n),
            "center_count": int(centers.shape[0]),
            "preview_heads": previews,
            "vector_ids": vec_ids,
        }

    if all_centers:
        center_mat = np.ascontiguousarray(np.vstack(all_centers).astype(np.float32))
        index.add(center_mat)

    if int(index.ntotal) != len(vector_to_teacher):
        raise RuntimeError(
            f"FAISS 向量数 {index.ntotal} 与元数据记录数 {len(vector_to_teacher)} 不一致"
        )

    safe_write_faiss_index(index, index_path)

    # 回读验证索引真实可用
    reloaded_index = safe_read_faiss_index(index_path)
    if int(reloaded_index.ntotal) != int(index.ntotal):
        raise RuntimeError(
            f"FAISS 索引回读校验失败: expected ntotal={index.ntotal}, got {reloaded_index.ntotal}"
        )

    roster_rows = p1_common.load_roster()
    roster_folders = {str(r["folder"]) for r in roster_rows}

    teachers_meta: list[dict[str, Any]] = []
    for r in sorted(roster_rows, key=lambda row: str(row.get("folder", ""))):
        folder = str(r["folder"])
        info = per_folder.get(folder)
        teachers_meta.append(
            {
                "id": str(r.get("id", "")).strip(),
                "folder": folder,
                "name_jp": r.get("name_jp", "") or "",
                "name_zh": r.get("name_zh", "") or "",
                "aliases": r.get("aliases", "") or "",
                "kana": r.get("kana", "") or "",
                "has_images": info is not None,
                "image_count": int(info["image_count"]) if info else 0,
                "center_count": int(info["center_count"]) if info else 0,
                "preview_heads": list(info["preview_heads"]) if info else [],
                "vector_ids": list(info["vector_ids"]) if info else [],
            }
        )

    # 兜底：净图目录若存在 roster 未登记的额外老师目录，也补入 teachers 元数据
    for folder in folders:
        if folder in roster_folders:
            continue
        info = per_folder[folder]
        prefix, _, tail = folder.partition("_")
        teachers_meta.append(
            {
                "id": prefix if prefix.isdigit() else "",
                "folder": folder,
                "name_jp": tail if tail else folder,
                "name_zh": "",
                "aliases": "",
                "kana": "",
                "has_images": True,
                "image_count": int(info["image_count"]),
                "center_count": int(info["center_count"]),
                "preview_heads": list(info["preview_heads"]),
                "vector_ids": list(info["vector_ids"]),
            }
        )

    stats = {
        "roster_total": len(roster_rows),
        "indexed_teachers": len(folders),
        "zero_image_teachers": sum(1 for r in roster_rows if str(r["folder"]) not in per_folder),
        "total_gallery_images": len(all_paths),
        "total_vectors": int(index.ntotal),
    }

    meta = {
        "schema_version": "1.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_info": {
            "name": model_name or onnx_path.stem,
            "source_ckpt": rel_posix(ckpt_path),
            "onnx_path": rel_posix(onnx_path),
            "arch": ARCH,
            "embedding_dim": EMBEDDING_DIM,
            "precision": "fp16_keep_io_fp32",
            "tta": True,
            "gallery_mode": "kmeans:3",
            "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            "providers": list(embedder.providers),
        },
        "preprocess": {
            "color_order": "RGB",
            "input_size": [112, 112],
            "scale": "1/255.0",
            "mean": 0.5,
            "std": 0.5,
            "layout": "NCHW",
            "tta_mode": "hflip_l2sum",
        },
        "rejection_calibration": {
            "score_formula": "top1_sim + alpha * (top1_sim - top2_sim)",
            "alpha": MARGIN_ALPHA,
            "green_tau": GREEN_TAU,
            "yellow_tau": YELLOW_TAU,
            "red_below": RED_BELOW,
        },
        "stats": stats,
        "vector_to_teacher": vector_to_teacher,
        "teachers": teachers_meta,
    }

    atomic_write_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=2))

    print(
        f"[建库] 完成: roster={stats['roster_total']} | 有图老师={stats['indexed_teachers']} | "
        f"0图老师={stats['zero_image_teachers']} | 净图={stats['total_gallery_images']} | "
        f"向量={stats['total_vectors']}"
    )
    print(f"[建库] FAISS 已写入: {index_path}")
    print(f"[建库] 元数据已写入: {meta_path}")
    return meta


def build_ensemble_faiss_gallery(
    gallery_map: dict[str, list[Path]],
    clean_root: Path,
    index_dir: Path,
    onnx_dir: Path,
    ckpt_path: Path,
    batch_size: int = 128,
    main_embedder: OnnxEmbedder | None = None,
) -> dict[str, Any]:
    """三模满配建库：05a / 05b / adaface_base 各建一份严格对齐的 FAISS 索引。

    三套模型使用完全一致的老师顺序、净图切片顺序与 vector_id 顺序；
    每个老师均按相同 kmeans:3 口径聚类，确保 3 个索引的 ntotal 严格相等，
    且同一 vector_id 对应的 teacher_folder 完全一致。预览人头统一取自主模型 05a。
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_path = index_dir / "gallery_meta.json"

    folders = sorted(gallery_map.keys())
    all_paths: list[Path] = []
    slices: dict[str, tuple[int, int]] = {}
    offset = 0
    for folder in folders:
        imgs = gallery_map[folder]
        slices[folder] = (offset, offset + len(imgs))
        all_paths.extend(imgs)
        offset += len(imgs)

    print("\n" + "=" * 72)
    print(
        f"[三模建库] 开始建库: {len(folders)} 位有图老师 / {len(all_paths)} 张净图 | "
        f"TTA=True | kmeans:3 | batch_size={batch_size}"
    )
    print(
        "[三模建库] 模型规格: "
        + " | ".join(
            f"{s['alias']}(w={s['weight']}, {s['faiss_file']})"
            for s in ENSEMBLE_INDEX_MODELS
        )
    )

    vector_to_teacher: list[dict[str, Any]] = []
    per_folder: dict[str, dict[str, Any]] = {}
    expected_center_counts: dict[str, int] = {}
    expected_total_vectors: int | None = None
    model_entries: list[dict[str, Any]] = []
    main_providers: list[str] = []
    main_onnx_path: Path | None = None

    for spec_idx, spec in enumerate(ENSEMBLE_INDEX_MODELS):
        alias = str(spec["alias"])
        weight = float(spec["weight"])
        onnx_path = onnx_dir / str(spec["onnx_filename"])
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"三模建库缺少 {alias} 的 FP16 ONNX: {onnx_path}；"
                "请先运行 --export-ensemble-models 导出"
            )

        use_main = (
            spec_idx == 0
            and main_embedder is not None
            and main_embedder.onnx_path.resolve() == onnx_path.resolve()
        )
        if use_main:
            embedder = main_embedder
        else:
            embedder = OnnxEmbedder(name=alias, onnx_path=onnx_path)

        if spec_idx == 0:
            main_providers = list(embedder.providers)
            main_onnx_path = onnx_path

        print("\n" + "-" * 72)
        print(
            f"[三模建库] ({spec_idx + 1}/{len(ENSEMBLE_INDEX_MODELS)}) "
            f"模型 {alias} | ONNX={onnx_path} | weight={weight}"
        )
        feats = embedder.extract_paths(
            all_paths,
            batch_size=batch_size,
            tta=True,
            desc=f"三模底库提特征[{alias}]",
        )

        model_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        model_centers: list[np.ndarray] = []
        global_vid = 0
        for folder in folders:
            start, end = slices[folder]
            imgs = gallery_map[folder]
            t_feats = np.ascontiguousarray(feats[start:end], dtype=np.float32)
            n = t_feats.shape[0]
            centers = cluster_teacher_features(t_feats)

            if spec_idx == 0:
                expected_center_counts[folder] = int(centers.shape[0])
                previews: list[str] = []
                vec_ids: list[int] = []
                for c_idx in range(centers.shape[0]):
                    # 预览人头以主模型 05a 每个聚类中心最相似净图为准
                    sims = t_feats @ centers[c_idx]
                    best_local = int(np.argmax(sims))
                    preview_rel = safe_head_preview_rel(clean_root, folder, imgs[best_local])
                    previews.append(preview_rel)
                    vec_ids.append(global_vid)
                    vector_to_teacher.append(
                        {
                            "vector_id": global_vid,
                            "teacher_folder": folder,
                            "center_idx": int(c_idx),
                            "preview_head_rel": preview_rel,
                        }
                    )
                    global_vid += 1
                per_folder[folder] = {
                    "image_count": int(n),
                    "center_count": int(centers.shape[0]),
                    "preview_heads": previews,
                    "vector_ids": vec_ids,
                }
            else:
                expected = expected_center_counts.get(folder)
                if expected is None or int(centers.shape[0]) != int(expected):
                    raise RuntimeError(
                        f"三模建库聚类中心数不一致: folder={folder}, model={alias}, "
                        f"expected={expected}, got={centers.shape[0]}"
                    )
            model_centers.append(centers)

        if model_centers:
            center_mat = np.ascontiguousarray(np.vstack(model_centers).astype(np.float32))
            model_index.add(center_mat)

        if spec_idx == 0:
            expected_total_vectors = len(vector_to_teacher)
        if expected_total_vectors is None:
            raise RuntimeError("三模建库内部错误：主模型尚未建立 vector_to_teacher")
        if int(model_index.ntotal) != int(expected_total_vectors):
            raise RuntimeError(
                f"三模建库 {alias} 向量数 {model_index.ntotal} 与元数据记录数 "
                f"{expected_total_vectors} 不一致"
            )

        faiss_path = index_dir / str(spec["faiss_file"])
        safe_write_faiss_index(model_index, faiss_path)
        reloaded_index = safe_read_faiss_index(faiss_path)
        if int(reloaded_index.ntotal) != int(model_index.ntotal):
            raise RuntimeError(
                f"三模建库 {alias} 回读校验失败: expected ntotal={model_index.ntotal}, "
                f"got {reloaded_index.ntotal}"
            )
        print(
            f"[三模建库] {alias} FAISS 已写入并回读校验通过: {faiss_path} "
            f"(ntotal={reloaded_index.ntotal})"
        )

        model_entries.append(
            {
                "alias": alias,
                "weight": weight,
                "onnx_path": onnx_path,
                "faiss_file": str(spec["faiss_file"]),
                "total_vectors": int(reloaded_index.ntotal),
            }
        )

        # 释放非主模型会话，避免三套 FP16 模型同时占用显存
        if embedder is not main_embedder:
            del embedder

    # 三个索引全部写完后再统一回读，严格校验 ntotal 完全一致且等于元数据长度
    ntotals: list[int] = []
    for entry in model_entries:
        faiss_path = index_dir / entry["faiss_file"]
        reloaded = safe_read_faiss_index(faiss_path)
        ntotals.append(int(reloaded.ntotal))
    if len(set(ntotals)) != 1 or ntotals[0] != len(vector_to_teacher):
        raise RuntimeError(
            f"三模索引一致性校验失败: ntotals={ntotals}, "
            f"len(vector_to_teacher)={len(vector_to_teacher)}"
        )

    roster_rows = p1_common.load_roster()
    roster_folders = {str(r["folder"]) for r in roster_rows}

    teachers_meta: list[dict[str, Any]] = []
    for r in sorted(roster_rows, key=lambda row: str(row.get("folder", ""))):
        folder = str(r["folder"])
        info = per_folder.get(folder)
        teachers_meta.append(
            {
                "id": str(r.get("id", "")).strip(),
                "folder": folder,
                "name_jp": r.get("name_jp", "") or "",
                "name_zh": r.get("name_zh", "") or "",
                "aliases": r.get("aliases", "") or "",
                "kana": r.get("kana", "") or "",
                "has_images": info is not None,
                "image_count": int(info["image_count"]) if info else 0,
                "center_count": int(info["center_count"]) if info else 0,
                "preview_heads": list(info["preview_heads"]) if info else [],
                "vector_ids": list(info["vector_ids"]) if info else [],
            }
        )

    for folder in folders:
        if folder in roster_folders:
            continue
        info = per_folder[folder]
        prefix, _, tail = folder.partition("_")
        teachers_meta.append(
            {
                "id": prefix if prefix.isdigit() else "",
                "folder": folder,
                "name_jp": tail if tail else folder,
                "name_zh": "",
                "aliases": "",
                "kana": "",
                "has_images": True,
                "image_count": int(info["image_count"]),
                "center_count": int(info["center_count"]),
                "preview_heads": list(info["preview_heads"]),
                "vector_ids": list(info["vector_ids"]),
            }
        )

    stats = {
        "roster_total": len(roster_rows),
        "indexed_teachers": len(folders),
        "zero_image_teachers": sum(1 for r in roster_rows if str(r["folder"]) not in per_folder),
        "total_gallery_images": len(all_paths),
        "total_vectors": int(ntotals[0]),
    }

    ensemble_rejection = {
        "score_formula": SCORE_FORMULA,
        "alpha": MARGIN_ALPHA,
        "green_tau": ENSEMBLE_GREEN_TAU,
        "yellow_tau": ENSEMBLE_YELLOW_TAU,
        "red_below": ENSEMBLE_RED_BELOW,
    }
    single_rejection = {
        "score_formula": SCORE_FORMULA,
        "alpha": MARGIN_ALPHA,
        "green_tau": GREEN_TAU,
        "yellow_tau": YELLOW_TAU,
        "red_below": RED_BELOW,
    }

    if main_onnx_path is None:
        main_onnx_path = onnx_dir / str(ENSEMBLE_INDEX_MODELS[0]["onnx_filename"])

    meta = {
        "schema_version": "1.1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_info": {
            "name": main_onnx_path.stem,
            "source_ckpt": rel_posix(ckpt_path),
            "onnx_path": rel_posix(main_onnx_path),
            "arch": ARCH,
            "embedding_dim": EMBEDDING_DIM,
            "precision": "fp16_keep_io_fp32",
            "tta": True,
            "gallery_mode": "kmeans:3",
            "onnx_size_mb": round(main_onnx_path.stat().st_size / (1024 * 1024), 2),
            "providers": main_providers,
        },
        "preprocess": {
            "color_order": "RGB",
            "input_size": [112, 112],
            "scale": "1/255.0",
            "mean": 0.5,
            "std": 0.5,
            "layout": "NCHW",
            "tta_mode": "hflip_l2sum",
        },
        "rejection_calibration": ensemble_rejection,
        "ensemble_config": {
            "default_mode": "ensemble",
            "models": [
                {
                    "alias": entry["alias"],
                    "weight": entry["weight"],
                    "onnx_path": rel_posix(entry["onnx_path"]),
                    "faiss_file": entry["faiss_file"],
                    "total_vectors": int(entry["total_vectors"]),
                }
                for entry in model_entries
            ],
            "rejection_calibration": ensemble_rejection,
            "single_model_calibration": single_rejection,
        },
        "stats": stats,
        "vector_to_teacher": vector_to_teacher,
        "teachers": teachers_meta,
    }

    atomic_write_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=2))

    print(
        f"[三模建库] 完成: roster={stats['roster_total']} | "
        f"有图老师={stats['indexed_teachers']} | 0图老师={stats['zero_image_teachers']} | "
        f"净图={stats['total_gallery_images']} | 向量={stats['total_vectors']} | "
        f"三索引 ntotal={ntotals}"
    )
    for entry in model_entries:
        print(
            f"[三模建库] {entry['alias']}: {index_dir / entry['faiss_file']} "
            f"(ntotal={entry['total_vectors']})"
        )
    print(f"[三模建库] 元数据已写入: {meta_path}")
    return meta


# ---------------------------------------------------------------------------
# 端到端考卷复核（--verify-eval）
# ---------------------------------------------------------------------------


def load_eval_module() -> Any:
    """动态加载带数字前缀的 03_eval_and_report.py（禁止直接 import）。"""
    eval_path = SCRIPT_DIR / "03_eval_and_report.py"
    spec = importlib.util.spec_from_file_location("eval_mod_03", eval_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载评测模块: {eval_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_track_a_samples(
    eval_mod: Any,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[Path], Path]:
    """按 03_eval_and_report.py 相同方式加载 Track A《地狱考卷 v2》样本与路径。"""
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    # 若 03 模块未来提供 load_val_samples，则直接复用
    if hasattr(eval_mod, "load_val_samples"):
        loaded = eval_mod.load_val_samples(val_root)
        if isinstance(loaded, tuple) and len(loaded) == 2:
            samples_loaded, paths_loaded = loaded
            return list(samples_loaded), list(paths_loaded), val_root

    manifest_path = val_root / "val_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"考卷 manifest 不存在: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = list(manifest["samples"])
    paths = [val_root / str(s["rel_path"]) for s in samples]
    return samples, paths, val_root


def compute_roc_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """与 r6_grid_search.py / 03_eval_and_report.py 完全一致的 ROC 指标计算。"""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {
            "auroc": 0.0,
            "fpr_at_tpr95": 0.0,
            "tau_at_tpr95": 0.0,
            "tpr_at_fpr_lt2": 0.0,
            "fpr_lt2_val": 0.0,
            "tau_lt2": 0.0,
        }
    y_true_i = np.asarray(y_true, dtype=np.int32)
    y_score_f = np.asarray(y_score, dtype=np.float32)
    auroc = float(roc_auc_score(y_true_i, y_score_f))
    fpr, tpr, thresholds = roc_curve(y_true_i, y_score_f)

    idx_95 = np.where(tpr >= 0.95)[0]
    if len(idx_95) > 0:
        best_95 = idx_95[int(np.argmin(fpr[idx_95]))]
        fpr_at_tpr95 = float(fpr[best_95]) * 100.0
        tau_at_tpr95 = float(thresholds[best_95])
    else:
        fpr_at_tpr95 = 100.0
        tau_at_tpr95 = 0.0

    idx_lt2 = np.where(fpr < 0.02)[0]
    if len(idx_lt2) > 0:
        best_lt2 = idx_lt2[int(np.argmax(tpr[idx_lt2]))]
        tpr_at_fpr_lt2 = float(tpr[best_lt2]) * 100.0
        fpr_lt2_val = float(fpr[best_lt2]) * 100.0
        tau_lt2 = float(thresholds[best_lt2])
    else:
        tpr_at_fpr_lt2 = 0.0
        fpr_lt2_val = 0.0
        tau_lt2 = 1.0

    return {
        "auroc": round(auroc, 4),
        "fpr_at_tpr95": round(fpr_at_tpr95, 2),
        "tau_at_tpr95": round(tau_at_tpr95, 4),
        "tpr_at_fpr_lt2": round(tpr_at_fpr_lt2, 2),
        "fpr_lt2_val": round(fpr_lt2_val, 2),
        "tau_lt2": round(tau_lt2, 4),
    }


def split_three_tier(
    scores: list[float],
    green_tau: float = GREEN_TAU,
    yellow_tau: float = YELLOW_TAU,
) -> dict[str, int]:
    """按绿灯/黄灯/红灯三段式阈值切分联合得分。"""
    green = sum(1 for s in scores if s >= green_tau)
    yellow = sum(1 for s in scores if yellow_tau <= s < green_tau)
    red = len(scores) - green - yellow
    return {"green": green, "yellow": yellow, "red": red}


def compute_teacher_score_matrix(
    query_feats: np.ndarray,
    index: Any,
    vec_meta: list[dict[str, Any]],
    teacher_to_idx: dict[str, int],
    num_teachers: int,
) -> np.ndarray:
    """使用 FAISS 全量检索结果 + vector_to_teacher 聚合为老师维度最高中心相似度矩阵。"""
    score_mat = np.full((query_feats.shape[0], num_teachers), -1.0, dtype=np.float32)
    if num_teachers <= 0 or int(index.ntotal) <= 0:
        return score_mat

    vec_teacher_idx = np.asarray(
        [teacher_to_idx[str(e["teacher_folder"])] for e in vec_meta], dtype=np.int32
    )
    distances, indices = index.search(
        np.ascontiguousarray(query_feats, dtype=np.float32), int(index.ntotal)
    )
    for q_idx in range(query_feats.shape[0]):
        np.maximum.at(
            score_mat[q_idx],
            vec_teacher_idx[indices[q_idx]],
            distances[q_idx].astype(np.float32),
        )
    return score_mat


def evaluate_track_a_scores(
    score_mat: np.ndarray,
    val_samples: list[dict[str, Any]],
    teacher_to_idx: dict[str, int],
    margin_alpha: float,
    green_tau: float,
    yellow_tau: float,
    red_below: float,
    log_prefix: str = "[考卷复核]",
) -> dict[str, Any]:
    """根据老师维度相似度矩阵打印 Track A 分类/拒识指标并返回结构化结果。"""
    num_teachers = len(teacher_to_idx)
    order_desc = (
        np.argsort(-score_mat, axis=1)
        if num_teachers > 0
        else np.zeros((score_mat.shape[0], 0), dtype=np.int64)
    )

    pos_total = 0
    top1_hits = 0
    top5_hits = 0
    skipped = 0
    y_list: list[int] = []
    top1_list: list[float] = []
    joint_list: list[float] = []
    pos_joint: list[float] = []
    unk_joint: list[float] = []

    for q_idx, sample in enumerate(val_samples):
        if num_teachers > 0:
            top1_t_idx = int(order_desc[q_idx, 0])
            top1_sim = float(score_mat[q_idx, top1_t_idx])
            if num_teachers >= 2:
                top2_sim = float(score_mat[q_idx, int(order_desc[q_idx, 1])])
            else:
                top2_sim = top1_sim
        else:
            top1_sim = 0.0
            top2_sim = 0.0

        margin = top1_sim - top2_sim
        joint_score = top1_sim + margin_alpha * margin
        is_unknown = bool(sample.get("is_unknown"))

        if is_unknown:
            y_list.append(0)
            top1_list.append(top1_sim)
            joint_list.append(joint_score)
            unk_joint.append(joint_score)
            continue

        label = str(sample.get("label", ""))
        if label not in teacher_to_idx:
            skipped += 1
            continue

        pos_total += 1
        y_list.append(1)
        top1_list.append(top1_sim)
        joint_list.append(joint_score)
        pos_joint.append(joint_score)

        if num_teachers > 0:
            gt_idx = teacher_to_idx[label]
            gt_rank = int(np.where(order_desc[q_idx] == gt_idx)[0][0]) + 1
            if gt_rank == 1:
                top1_hits += 1
            if gt_rank <= 5:
                top5_hits += 1

    y_true = np.asarray(y_list, dtype=np.int32)
    top1_arr = np.asarray(top1_list, dtype=np.float32)
    joint_arr = np.asarray(joint_list, dtype=np.float32)

    raw_metrics = compute_roc_metrics(y_true, top1_arr)
    margin_metrics = compute_roc_metrics(y_true, joint_arr)

    pos_buckets = split_three_tier(pos_joint, green_tau, yellow_tau)
    unk_buckets = split_three_tier(unk_joint, green_tau, yellow_tau)
    n_pos = max(1, len(pos_joint))
    n_unk = max(1, len(unk_joint))
    unk_green_rate = unk_buckets["green"] * 100.0 / n_unk
    unk_not_red_rate = (unk_buckets["green"] + unk_buckets["yellow"]) * 100.0 / n_unk

    print(
        f"{log_prefix} Top-1 Acc: {top1_hits * 100.0 / max(1, pos_total):.2f}% "
        f"({top1_hits}/{pos_total})"
    )
    print(
        f"{log_prefix} Top-5 Recall: {top5_hits * 100.0 / max(1, pos_total):.2f}% "
        f"({top5_hits}/{pos_total})"
    )
    print(
        f"{log_prefix} 原始 top1_sim: AUROC={raw_metrics['auroc']:.4f} | "
        f"FPR@TPR95={raw_metrics['fpr_at_tpr95']:.2f}% | "
        f"TPR@FPR<2%={raw_metrics['tpr_at_fpr_lt2']:.2f}%"
    )
    print(
        f"{log_prefix} Margin 联合得分 (alpha={margin_alpha}): "
        f"AUROC={margin_metrics['auroc']:.4f} | "
        f"FPR@TPR95={margin_metrics['fpr_at_tpr95']:.2f}% | "
        f"TPR@FPR<2%={margin_metrics['tpr_at_fpr_lt2']:.2f}%"
    )
    print(
        f"{log_prefix} 正样本三段式分布 (joint score): "
        f"绿(S>={green_tau})={pos_buckets['green']} "
        f"({pos_buckets['green'] * 100.0 / n_pos:.2f}%) | "
        f"黄({yellow_tau}<=S<{green_tau})={pos_buckets['yellow']} "
        f"({pos_buckets['yellow'] * 100.0 / n_pos:.2f}%) | "
        f"红(S<{red_below})={pos_buckets['red']} "
        f"({pos_buckets['red'] * 100.0 / n_pos:.2f}%)"
    )
    print(
        f"{log_prefix} _unknown 三段式分布: "
        f"绿={unk_buckets['green']} ({unk_buckets['green'] * 100.0 / n_unk:.2f}%) | "
        f"黄={unk_buckets['yellow']} ({unk_buckets['yellow'] * 100.0 / n_unk:.2f}%) | "
        f"红={unk_buckets['red']} ({unk_buckets['red'] * 100.0 / n_unk:.2f}%)"
    )
    print(
        f"{log_prefix} _unknown 误放行率: "
        f"绿灯自动放行(S>={green_tau})={unk_green_rate:.2f}% "
        f"({unk_buckets['green']}/{len(unk_joint)}) | "
        f"非红灯(S>={yellow_tau})={unk_not_red_rate:.2f}% "
        f"({unk_buckets['green'] + unk_buckets['yellow']}/{len(unk_joint)})"
    )

    return {
        "pos_total": pos_total,
        "unk_total": len(unk_joint),
        "skipped": skipped,
        "top1_acc": round(top1_hits * 100.0 / max(1, pos_total), 2),
        "top5_recall": round(top5_hits * 100.0 / max(1, pos_total), 2),
        "raw_metrics": raw_metrics,
        "margin_metrics": margin_metrics,
        "positive_buckets": pos_buckets,
        "unknown_buckets": unk_buckets,
        "unknown_green_false_accept_rate": round(unk_green_rate, 2),
        "unknown_not_red_rate": round(unk_not_red_rate, 2),
    }


def verify_ensemble_track_a_if_available(
    main_embedder: OnnxEmbedder,
    index_dir: Path,
    meta: dict[str, Any],
    vec_meta: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    val_paths: list[Path],
    teacher_folders: list[str],
    teacher_to_idx: dict[str, int],
    batch_size: int = 128,
) -> dict[str, Any] | None:
    """若三模索引/模型齐全，则执行三模满配 Track A 端到端复核（只读不写报告）。"""
    ensemble_cfg = meta.get("ensemble_config")
    if not isinstance(ensemble_cfg, dict):
        return None
    models = ensemble_cfg.get("models")
    if not isinstance(models, list) or len(models) != 3:
        print("[三模复核] 跳过：ensemble_config.models 不是完整的 3 个模型")
        return None

    resolved_models: list[tuple[dict[str, Any], Path, Path, float]] = []
    for raw_model in models:
        if not isinstance(raw_model, dict):
            print("[三模复核] 跳过：ensemble_config.models 条目格式异常")
            return None
        onnx_path = resolve_workspace_path(str(raw_model.get("onnx_path", "")))
        faiss_path = index_dir / str(raw_model.get("faiss_file", ""))
        if not onnx_path.is_file() or not faiss_path.is_file():
            print(
                "[三模复核] 跳过：三模产物不完整 "
                f"(onnx={onnx_path}, faiss={faiss_path})"
            )
            return None
        resolved_models.append(
            (
                raw_model,
                onnx_path,
                faiss_path,
                float(raw_model.get("weight", 0.0)),
            )
        )

    print("\n" + "=" * 72)
    print(
        "[三模复核] 检测到完整 ensemble_config 与 3 套 ONNX/FAISS，"
        "自动执行三模满配 Track A 复核"
    )

    fused_scores: np.ndarray | None = None
    weight_tokens: list[str] = []
    expected_vectors = len(vec_meta)
    num_teachers = len(teacher_folders)

    for idx, (raw_model, onnx_path, faiss_path, weight) in enumerate(resolved_models):
        alias = str(raw_model.get("alias", f"model{idx}"))
        weight_tokens.append(f"{alias}={weight:g}")
        if main_embedder.onnx_path.resolve() == onnx_path.resolve():
            embedder = main_embedder
            created = False
        else:
            embedder = OnnxEmbedder(name=alias, onnx_path=onnx_path)
            created = True

        try:
            index = safe_read_faiss_index(faiss_path)
            if int(index.ntotal) != expected_vectors:
                raise RuntimeError(
                    f"三模复核 {alias} 索引 ntotal={index.ntotal} 与 "
                    f"vector_to_teacher 记录数 {expected_vectors} 不一致"
                )
            query_feats = embedder.extract_paths(
                val_paths,
                batch_size=batch_size,
                tta=True,
                desc=f"三模复核提特征[{alias}]",
            )
            score_mat = compute_teacher_score_matrix(
                query_feats,
                index,
                vec_meta,
                teacher_to_idx,
                num_teachers,
            )
            if fused_scores is None:
                fused_scores = (weight * score_mat).astype(np.float32)
            else:
                fused_scores += (weight * score_mat).astype(np.float32)
            print(
                f"[三模复核] 已加载并融合 {alias}: weight={weight:g} | "
                f"FAISS={faiss_path} (ntotal={index.ntotal})"
            )
        finally:
            if created:
                del embedder

    if fused_scores is None:
        return None

    calibration = ensemble_cfg.get("rejection_calibration")
    if not isinstance(calibration, dict):
        calibration = {}
    alpha = float(calibration.get("alpha", MARGIN_ALPHA))
    green_tau = float(calibration.get("green_tau", ENSEMBLE_GREEN_TAU))
    yellow_tau = float(calibration.get("yellow_tau", ENSEMBLE_YELLOW_TAU))
    red_below = float(calibration.get("red_below", ENSEMBLE_RED_BELOW))

    print(
        "[三模复核] 三模满配加权融合: "
        + " + ".join(
            f"{float(raw.get('weight', 0.0)):g}*{raw.get('alias', idx)}"
            for idx, (raw, _, _, _) in enumerate(resolved_models)
        )
        + f" | {', '.join(weight_tokens)}"
    )
    print(
        f"[三模复核] 拒识阈值: alpha={alpha} | green_tau={green_tau} | "
        f"yellow_tau={yellow_tau} | red_below={red_below}"
    )
    return evaluate_track_a_scores(
        score_mat=fused_scores,
        val_samples=val_samples,
        teacher_to_idx=teacher_to_idx,
        margin_alpha=alpha,
        green_tau=green_tau,
        yellow_tau=yellow_tau,
        red_below=red_below,
        log_prefix="[三模复核]",
    )


def verify_eval_track_a(
    embedder: OnnxEmbedder,
    index_dir: Path,
    batch_size: int = 128,
) -> dict[str, Any]:
    """使用主推 FP16 ONNX + 已建 FAISS 底库复核《地狱考卷 v2》Track A 指标。

    先按单模 05a 口径（0.4533 / 0.3329）打印对照结果；若 gallery_meta.json
    含完整三模 ensemble_config 且三套 ONNX/FAISS 均存在，再自动追加三模满配复核。
    """
    index_path = index_dir / "all_teachers.faiss"
    meta_path = index_dir / "gallery_meta.json"
    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"缺少已建索引产物，无法复核: {index_path} / {meta_path}"
        )

    index = safe_read_faiss_index(index_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vec_meta = list(meta.get("vector_to_teacher", []))
    if len(vec_meta) != int(index.ntotal):
        raise RuntimeError(
            f"gallery_meta.json 向量记录数 {len(vec_meta)} 与 FAISS index.ntotal={index.ntotal} 不一致"
        )

    eval_mod = load_eval_module()
    cfg = p1_common.load_project_config()
    val_samples, val_paths, val_root = load_track_a_samples(eval_mod, cfg)

    print("\n" + "=" * 72)
    print(
        f"[考卷复核] ONNX={embedder.onnx_path} | FAISS={index_path} (ntotal={index.ntotal})"
    )
    print(
        f"[考卷复核] Track A 考卷: {val_root} | 样本数={len(val_samples)} | "
        "查询特征 TTA=True（与建库口径一致）"
    )
    print(
        f"[考卷复核] 单模极速档阈值: alpha={MARGIN_ALPHA} | "
        f"green_tau={GREEN_TAU} | yellow_tau={YELLOW_TAU}"
    )

    query_feats = embedder.extract_paths(
        val_paths,
        batch_size=batch_size,
        tta=True,
        desc="Track A 提特征",
    )

    teacher_folders = sorted({str(e["teacher_folder"]) for e in vec_meta})
    teacher_to_idx = {folder: i for i, folder in enumerate(teacher_folders)}
    num_teachers = len(teacher_folders)

    # 使用 FAISS 全量检索结果 + vector_to_teacher 聚合为老师维度的最高中心相似度
    score_mat = compute_teacher_score_matrix(
        query_feats,
        index,
        vec_meta,
        teacher_to_idx,
        num_teachers,
    )
    result = evaluate_track_a_scores(
        score_mat=score_mat,
        val_samples=val_samples,
        teacher_to_idx=teacher_to_idx,
        margin_alpha=MARGIN_ALPHA,
        green_tau=GREEN_TAU,
        yellow_tau=YELLOW_TAU,
        red_below=RED_BELOW,
        log_prefix="[考卷复核]",
    )

    # 三模满配自动追加复核（仅打印，不写 experiments/log.csv 或 R6 报告）
    verify_ensemble_track_a_if_available(
        main_embedder=embedder,
        index_dir=index_dir,
        meta=meta,
        vec_meta=vec_meta,
        val_samples=val_samples,
        val_paths=val_paths,
        teacher_folders=teacher_folders,
        teacher_to_idx=teacher_to_idx,
        batch_size=batch_size,
    )
    return result


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """构建 Phase 5 导出与建库 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        description="Phase 5：FP16 ONNX 导出、PyTorch/ONNX 对齐测速与全量 FAISS 底库建库"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=DEFAULT_CKPT,
        help=f"主推 PyTorch 权重路径（默认 {DEFAULT_CKPT}）",
    )
    parser.add_argument(
        "--onnx-out",
        type=str,
        default=DEFAULT_ONNX_OUT,
        help=f"主推 FP16 ONNX 输出路径（默认 {DEFAULT_ONNX_OUT}）",
    )
    parser.add_argument(
        "--onnx-dir",
        type=str,
        default=DEFAULT_ONNX_DIR,
        help=f"--export-ensemble-models 产物输出目录（默认 {DEFAULT_ONNX_DIR}）",
    )
    parser.add_argument(
        "--clean-dir",
        type=str,
        default=DEFAULT_CLEAN_DIR,
        help=f"112x112 净图根目录（默认 {DEFAULT_CLEAN_DIR}）",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=DEFAULT_INDEX_DIR,
        help=f"FAISS 索引与 gallery_meta.json 输出目录（默认 {DEFAULT_INDEX_DIR}）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="特征提取批大小（默认 128）",
    )
    parser.add_argument(
        "--limit-teachers",
        type=int,
        default=None,
        help="仅扫描前 N 位老师（冒烟调试用，默认 None 全量）",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="跳过 ONNX 导出，直接复用已有 --onnx-out",
    )
    parser.add_argument(
        "--verify-eval",
        action="store_true",
        help="建库后使用 FP16 ONNX + FAISS 复核《地狱考卷 v2》Track A",
    )
    parser.add_argument(
        "--export-ensemble-models",
        action="store_true",
        help="额外导出 05b 与 adaface_base FP16 ONNX，并实测单模/三模 TTA 延迟",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="仅导出、对齐与测速，不构建 FAISS 底库",
    )
    parser.add_argument(
        "--build-ensemble-index",
        action="store_true",
        help="按三模满配（05a/05b/adaface_base，权重 0.4/0.4/0.2）构建 3 份同步 FAISS 索引与 schema 1.1 元数据",
    )
    return parser


def main() -> int:
    """Phase 5 主流程：导出 -> 对齐 -> 测速 ->（可选）集成导出 -> 建库 ->（可选）考卷复核。"""
    parser = build_arg_parser()
    args = parser.parse_args()

    ckpt_path = resolve_workspace_path(args.ckpt)
    onnx_out = resolve_workspace_path(args.onnx_out)
    onnx_dir = resolve_workspace_path(args.onnx_dir)
    clean_root = resolve_workspace_path(args.clean_dir)
    index_dir = resolve_workspace_path(args.index_dir)

    print("=" * 72)
    print("Phase 5：模型导出与建库")
    print(
        f"[环境] torch={torch.__version__} | onnxruntime={ort.__version__} | "
        f"CUDA可用={torch.cuda.is_available()}"
    )
    if torch.cuda.is_available():
        try:
            print(f"[环境] GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    print(f"[环境] onnxruntime 可用 Providers: {ort.get_available_providers()}")

    # 1. 导出主推 FP16 ONNX（或复用已有文件）
    if args.skip_export:
        if not onnx_out.exists():
            raise FileNotFoundError(
                f"已指定 --skip-export，但目标 ONNX 不存在: {onnx_out}"
            )
        size_mb = onnx_out.stat().st_size / (1024 * 1024)
        print(f"[导出] 跳过导出，复用已有 ONNX: {onnx_out} ({size_mb:.2f} MB)")
    else:
        export_fp16_onnx(ckpt_path, onnx_out, arch=ARCH)

    # 2. 创建主推 ONNX 会话并检查 providers
    main_embedder = OnnxEmbedder(name=onnx_out.stem, onnx_path=onnx_out)

    # 3. 扫描净图并抽取对齐/测速/复核样本
    gallery_map = scan_clean_gallery(clean_root, limit_teachers=args.limit_teachers)
    all_gallery_paths = [
        path for folder in sorted(gallery_map.keys()) for path in gallery_map[folder]
    ]
    print(
        f"[扫描] 净图目录: {clean_root} | 有图老师={len(gallery_map)} | "
        f"净图={len(all_gallery_paths)} | limit_teachers={args.limit_teachers}"
    )
    sample_paths = select_sample_paths(all_gallery_paths, max_count=32)

    # 4. PyTorch vs FP16 ONNX 数值对齐
    if sample_paths and ckpt_path.exists():
        verify_numeric_alignment(
            ckpt_path,
            main_embedder,
            sample_paths,
            arch=ARCH,
            batch_size=args.batch_size,
        )
    elif not ckpt_path.exists():
        print(f"[对齐] WARNING: 源权重不存在，跳过数值对齐: {ckpt_path}")

    # 5. 单图延迟基准（tta=False / tta=True 串行 / tta=True batch=2）
    if sample_paths:
        benchmark_latency_modes(main_embedder, sample_paths, warmup=10, iters=100)

    # 6. 可选：额外导出 05b / adaface_base 并测速
    if args.export_ensemble_models:
        export_and_benchmark_ensemble(
            main_embedder=main_embedder,
            onnx_dir=onnx_dir,
            sample_paths=sample_paths,
            skip_export=bool(args.skip_export),
        )

    # 7. 全量 FAISS 底库构建（三模建库时直接走三模流程，避免重复单模建库）
    if args.skip_index:
        print("\n[建库] 已指定 --skip-index，跳过 FAISS 底库构建")
    elif args.build_ensemble_index:
        build_ensemble_faiss_gallery(
            gallery_map=gallery_map,
            clean_root=clean_root,
            index_dir=index_dir,
            onnx_dir=onnx_dir,
            ckpt_path=ckpt_path,
            batch_size=args.batch_size,
            main_embedder=main_embedder,
        )
    else:
        build_faiss_gallery(
            gallery_map=gallery_map,
            embedder=main_embedder,
            clean_root=clean_root,
            index_dir=index_dir,
            ckpt_path=ckpt_path,
            onnx_path=onnx_out,
            batch_size=args.batch_size,
            model_name=onnx_out.stem,
        )

    # 8. 可选：端到端考卷复核（严禁写入 experiments/log.csv 或 R6 报告）
    if args.verify_eval:
        verify_eval_track_a(
            embedder=main_embedder,
            index_dir=index_dir,
            batch_size=args.batch_size,
        )

    print("\n" + "=" * 72)
    print("[完成] Phase 5 导出与建库流程结束")
    print(f"[完成] 主推 ONNX: {onnx_out}")
    if not args.skip_index:
        if args.build_ensemble_index:
            print("[完成] 三模 FAISS 索引:")
            for spec in ENSEMBLE_INDEX_MODELS:
                print(f"[完成]   {spec['alias']}: {index_dir / str(spec['faiss_file'])}")
        else:
            print(f"[完成] FAISS 索引: {index_dir / 'all_teachers.faiss'}")
        print(f"[完成] 元数据: {index_dir / 'gallery_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
