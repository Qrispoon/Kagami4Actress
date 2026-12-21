"""Phase 5 桌面端识图神器（p5-3）。

特性概览：
- 纯后端推理引擎 ``KagamiEngine``：加载三模 FP16 ONNX + FAISS 底库，支持三模满配 /
  单模极速两档、TTA batch=2、多人脸检测切换、热重载底库与 graceful 降级；
- 现代暗色 ``tkinter`` 桌面 GUI ``DesktopApp``：260×260 纯人头安全预览、Top-5 候选卡片、
  三段式拒识横幅、剪贴板监听（Win+Shift+S / Ctrl+V）、零第三方依赖的原生 Windows 拖拽；
- 严格隐私红线：界面与返回结果只包含 256×256 纯人头安全裁切 / 112×112 对齐人脸，
  绝不保留或展示原视频整帧、完整截图或原片目录。

重要导入铁律：在导入 ``onnxruntime`` / ``insightface`` 之前，必须先把
``WORKSPACE/scripts`` 加入 ``sys.path``，执行 ``p1_common.setup_cuda_dll_dirs()``
并提前 ``import torch``，否则 ONNXRuntime-GPU DLL 可能加载失败或静默退回 CPU。
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 路径与顶层导入顺序（严格遵守 CUDA DLL 铁律）
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
SCRIPTS_DIR = WORKSPACE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import p1_common  # noqa: E402

# 关键避坑：必须在导入 onnxruntime / insightface 之前注册 CUDA DLL 并提前 import torch
p1_common.setup_cuda_dll_dirs()
import torch  # noqa: E402,F401  （提前导入以加载 torch/lib 下的 CUDA DLL）

import faiss  # noqa: E402
import onnxruntime as ort  # noqa: E402

try:
    ort.set_default_logger_severity(3)
except Exception:  # pragma: no cover - 依赖具体 ORT 版本
    pass

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:  # pragma: no cover
        pass


INDEX_DIR = WORKSPACE / "data" / "index"
GALLERY_META_PATH = INDEX_DIR / "gallery_meta.json"
CLEAN_ROOT = WORKSPACE / "data" / "raw_faces_clean"
HEADS_ROOT = CLEAN_ROOT / "_heads"
ROSTER_PATH = WORKSPACE / "data" / "roster.csv"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

INPUT_SIZE = 112
EMBEDDING_DIM = 512
PREVIEW_SIZE = 256
MARGIN_ALPHA = 0.2

# 默认兜底配置（正常情况下全部从 gallery_meta.json 的 ensemble_config 读取）
DEFAULT_ENSEMBLE_CAL: dict[str, float] = {
    "alpha": 0.2,
    "green_tau": 0.4417,
    "yellow_tau": 0.3515,
    "red_below": 0.3515,
}
DEFAULT_SINGLE_CAL: dict[str, float] = {
    "alpha": 0.2,
    "green_tau": 0.4533,
    "yellow_tau": 0.3329,
    "red_below": 0.3329,
}
DEFAULT_MODEL_SPECS: list[dict[str, Any]] = [
    {
        "alias": "05a",
        "weight": 0.4,
        "onnx_path": "models/onnx/kagami_r5_05a_fp16.onnx",
        "faiss_file": "all_teachers.faiss",
    },
    {
        "alias": "05b",
        "weight": 0.4,
        "onnx_path": "models/onnx/kagami_r5_05b_fp16.onnx",
        "faiss_file": "all_teachers_05b.faiss",
    },
    {
        "alias": "adaface_base",
        "weight": 0.2,
        "onnx_path": "models/onnx/kagami_adaface_base_fp16.onnx",
        "faiss_file": "all_teachers_adaface_base.faiss",
    },
]

# 暗色二次元主题色板
COLORS: dict[str, str] = {
    "bg": "#0e1017",
    "card": "#171b26",
    "card_alt": "#12151e",
    "border": "#2a3144",
    "accent": "#ff7eb6",
    "green": "#3ddc97",
    "yellow": "#f7b731",
    "red": "#ff5d73",
    "text": "#eef2ff",
    "muted": "#8b93a7",
    "green_bg": "#12271f",
    "yellow_bg": "#2a2312",
    "red_bg": "#2a151b",
}

PRIVACY_NO_FACE_HINT = "未检测到人脸（可勾选“已对齐112图”或重试）"


# ---------------------------------------------------------------------------
# 通用路径 / 图像 / 特征辅助函数
# ---------------------------------------------------------------------------


def resolve_workspace_path(value: str | Path) -> Path:
    """将相对路径解析到项目根目录 WORKSPACE，绝对路径保持不变。"""
    p = Path(value)
    return p if p.is_absolute() else WORKSPACE / p


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """L2 归一化向量或批量矩阵（对齐 04_export_and_index.py）。"""
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def preprocess_single_bgr(img_bgr: np.ndarray, flip: bool = False) -> np.ndarray:
    """单张 BGR 图 -> NCHW float32 (1, 3, 112, 112)，严格对齐 AdaFace RGB 归一化口径。"""
    img = cv2.flip(img_bgr, 1) if flip else img_bgr
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    norm = (rgb / 255.0 - 0.5) / 0.5
    nchw = np.transpose(norm, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def imread_unicode(path: Path) -> np.ndarray:
    """Unicode 路径安全读取 BGR 图像（np.fromfile + cv2.imdecode）。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"图像文件为空或无法读取: {path}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def safe_read_faiss_index(path: Path) -> Any:
    """Unicode 路径安全读取 FAISS 索引（serialize/deserialize bytes，失败退回 read_index）。"""
    if not path.is_file():
        raise FileNotFoundError(f"FAISS 索引不存在: {path}")
    try:
        raw = np.frombuffer(path.read_bytes(), dtype=np.uint8).copy()
        return faiss.deserialize_index(raw)
    except Exception:
        return faiss.read_index(str(path))


def _safe_float(value: Any, default: float) -> float:
    """将配置值安全转换为 float，失败时返回默认值。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _parse_calibration(cal: Any, fallback: dict[str, float]) -> dict[str, float]:
    """解析拒识校准参数，缺失字段回退到默认配置。"""
    source = cal if isinstance(cal, dict) else {}
    return {
        "alpha": _safe_float(source.get("alpha", fallback["alpha"]), fallback["alpha"]),
        "green_tau": _safe_float(
            source.get("green_tau", fallback["green_tau"]), fallback["green_tau"]
        ),
        "yellow_tau": _safe_float(
            source.get("yellow_tau", fallback["yellow_tau"]), fallback["yellow_tau"]
        ),
        "red_below": _safe_float(
            source.get("red_below", fallback["red_below"]), fallback["red_below"]
        ),
    }


def _truncate_text(text: str, max_chars: int) -> str:
    """裁剪过长展示文本，避免卡片排版溢出。"""
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)] + "…"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class PreparedFace:
    """已安全裁切的单张人脸查询数据（绝不包含原片整帧引用）。"""

    aligned_bgr: np.ndarray  # 112×112 对齐纯人脸
    head_bgr: np.ndarray  # 256×256 纯人头安全预览
    det_score: float = 1.0
    gender: int | None = None


@dataclass
class PreparedQuery:
    """一次待识图请求的安全查询缓存（只缓存对齐人脸与纯人头预览）。"""

    faces: list[PreparedFace]
    det_ms: float
    already_aligned: bool


@dataclass
class CandidateInfo:
    """Top-5 候选老师信息。"""

    rank: int
    folder: str
    id: str
    name_jp: str
    name_zh: str
    aliases: str
    kana: str
    sim: float
    image_count: int
    preview_head_path: str | None

    def to_dict(self) -> dict[str, Any]:
        """转换为可 JSON 序列化的候选摘要。"""
        return {
            "rank": int(self.rank),
            "folder": self.folder,
            "id": self.id,
            "name_jp": self.name_jp,
            "name_zh": self.name_zh,
            "aliases": self.aliases,
            "kana": self.kana,
            "sim": round(float(self.sim), 6),
            "image_count": int(self.image_count),
            "preview_head_path": self.preview_head_path,
        }


@dataclass
class RecognitionResult:
    """结构化识图结果。"""

    mode: str
    tier: str
    joint_score: float
    top1_sim: float
    top2_sim: float
    margin: float
    green_tau: float
    yellow_tau: float
    det_ms: float
    embed_ms: float
    total_ms: float
    num_faces_detected: int
    selected_face_idx: int
    query_head_bgr: np.ndarray | None
    candidates: list[CandidateInfo]
    note: str = ""
    error: str = ""

    @property
    def top1_folder(self) -> str:
        """Top-1 候选老师目录名；无候选时为空字符串。"""
        return self.candidates[0].folder if self.candidates else ""


@dataclass
class TeacherRecord:
    """底库中一位老师的展示与索引元数据。"""

    folder: str
    id: str
    name_jp: str
    name_zh: str
    aliases: str
    kana: str
    image_count: int
    preview_heads: list[str]
    vector_ids: list[int]


@dataclass
class OnnxModelRuntime:
    """单个 ONNX 模型会话运行时。"""

    alias: str
    onnx_path: Path
    session: Any
    providers: list[str]
    input_name: str
    output_name: str

    def warmup(self, times: int = 2) -> None:
        """用 dummy (2, 3, 112, 112) 预热指定次数，避免首张截图卡顿。"""
        dummy = np.zeros((2, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        for _ in range(max(1, int(times))):
            self.session.run([self.output_name], {self.input_name: dummy})

    def embed_tta_batch2(self, img_bgr: np.ndarray) -> np.ndarray:
        """TTA batch=2 并行合并前向：原图 + 水平翻转各自 L2 归一化后相加再归一化。"""
        if img_bgr.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
            interp = (
                cv2.INTER_AREA
                if max(img_bgr.shape[:2]) > INPUT_SIZE
                else cv2.INTER_CUBIC
            )
            img_bgr = cv2.resize(img_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=interp)
        batch = np.concatenate(
            [
                preprocess_single_bgr(img_bgr, flip=False),
                preprocess_single_bgr(img_bgr, flip=True),
            ],
            axis=0,
        )
        out = self.session.run(
            [self.output_name],
            {self.input_name: np.ascontiguousarray(batch, dtype=np.float32)},
        )[0]
        feats = np.asarray(out, dtype=np.float32)
        if feats.ndim != 2:
            feats = feats.reshape(feats.shape[0], -1)
        feats = l2_normalize(feats, axis=1)
        return l2_normalize(feats[0] + feats[1], axis=-1).astype(np.float32, copy=False)


@dataclass
class ModelHandle:
    """一套模型 + 对应 FAISS 索引的绑定句柄。"""

    alias: str
    weight: float
    onnx_path: Path
    faiss_path: Path
    runtime: OnnxModelRuntime
    index: Any


# ---------------------------------------------------------------------------
# 纯后端推理引擎
# ---------------------------------------------------------------------------


class KagamiEngine:
    """识图后端引擎：三模 ONNX + FAISS 检索 + 三段拒识，可独立 headless 使用。"""

    def __init__(
        self,
        meta_path: Path | None = None,
        index_dir: Path | None = None,
        clean_root: Path | None = None,
        auto_load_face: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._face_lock = threading.Lock()
        self._face_app: Any = None
        self._meta_path = Path(meta_path) if meta_path is not None else GALLERY_META_PATH
        self._index_dir = Path(index_dir) if index_dir is not None else INDEX_DIR
        self._clean_root = Path(clean_root) if clean_root is not None else CLEAN_ROOT

        # 初始化占位状态，确保 reload 失败时仍有可读属性
        self._meta: dict[str, Any] = {}
        self._primary_handle: ModelHandle | None = None
        self._ensemble_handles: list[ModelHandle] = []
        self._handles: dict[str, ModelHandle] = {}
        self._degraded = True
        self._degraded_note = ""
        self._ensemble_cal: dict[str, float] = dict(DEFAULT_ENSEMBLE_CAL)
        self._single_cal: dict[str, float] = dict(DEFAULT_SINGLE_CAL)
        self._teacher_records: list[TeacherRecord] = []
        self._teachers_by_folder: dict[str, TeacherRecord] = {}
        self._vector_teacher_idx = np.zeros((0,), dtype=np.int32)
        self._vector_preview_rel: list[str] = []
        self.teacher_count = 0
        self.vector_count = 0
        self.provider_name = "CPUExecutionProvider"
        self.providers: list[str] = []
        self.mode_status = "底库未加载"

        self.reload_gallery(force_models=True)
        if auto_load_face:
            self.ensure_face_app()

    # ------------------------------------------------------------------
    # 加载 / 热重载
    # ------------------------------------------------------------------

    def _read_meta(self) -> dict[str, Any]:
        """读取并校验 gallery_meta.json。"""
        if not self._meta_path.is_file():
            raise FileNotFoundError(f"gallery_meta.json 不存在: {self._meta_path}")
        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise RuntimeError(f"gallery_meta.json 顶层不是对象: {self._meta_path}")
        if not isinstance(meta.get("vector_to_teacher"), list):
            raise RuntimeError("gallery_meta.json 缺少 vector_to_teacher 列表")
        return meta

    def _resolve_model_specs(self, meta: dict[str, Any]) -> list[dict[str, Any]]:
        """从元数据解析模型/索引规格，缺失 ensemble_config 时回退单模结构。"""
        ensemble_cfg = meta.get("ensemble_config")
        raw_models = (
            ensemble_cfg.get("models")
            if isinstance(ensemble_cfg, dict)
            else None
        )
        specs: list[dict[str, Any]] = []
        if isinstance(raw_models, list) and raw_models:
            for idx, raw in enumerate(raw_models):
                if not isinstance(raw, dict):
                    raise RuntimeError(f"ensemble_config.models[{idx}] 格式异常")
                alias = str(raw.get("alias") or f"model{idx}")
                onnx_rel = str(raw.get("onnx_path") or "")
                faiss_file = str(raw.get("faiss_file") or "")
                if not onnx_rel or not faiss_file:
                    raise RuntimeError(
                        f"ensemble_config.models[{idx}] 缺少 onnx_path / faiss_file"
                    )
                specs.append(
                    {
                        "alias": alias,
                        "weight": _safe_float(raw.get("weight", 0.0), 0.0),
                        "onnx_path": resolve_workspace_path(onnx_rel),
                        "faiss_path": self._index_dir / faiss_file,
                    }
                )
        else:
            model_info = meta.get("model_info")
            if not isinstance(model_info, dict):
                raise RuntimeError("gallery_meta.json 缺少 ensemble_config 与 model_info")
            onnx_rel = str(model_info.get("onnx_path") or "")
            if not onnx_rel:
                raise RuntimeError("model_info.onnx_path 为空，无法定位主模型")
            specs.append(
                {
                    "alias": "05a",
                    "weight": 1.0,
                    "onnx_path": resolve_workspace_path(onnx_rel),
                    "faiss_path": self._index_dir / "all_teachers.faiss",
                }
            )

        if not specs:
            raise RuntimeError("未解析到任何可用的模型规格")
        return specs

    def _create_runtime(self, alias: str, onnx_path: Path) -> OnnxModelRuntime:
        """创建启用全图优化的 ONNX Runtime 会话并执行预热。"""
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}")
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        providers = list(session.get_providers())
        runtime = OnnxModelRuntime(
            alias=alias,
            onnx_path=onnx_path,
            session=session,
            providers=providers,
            input_name=session.get_inputs()[0].name,
            output_name=session.get_outputs()[0].name,
        )
        runtime.warmup(2)
        return runtime

    def _make_handle(
        self,
        spec: dict[str, Any],
        old_handles: dict[str, ModelHandle],
        force_models: bool,
    ) -> ModelHandle:
        """构建单个模型句柄；ONNX 路径未变时复用已有会话，仅重新加载 FAISS。"""
        alias = str(spec["alias"])
        onnx_path = Path(spec["onnx_path"])
        faiss_path = Path(spec["faiss_path"])
        old = None if force_models else old_handles.get(alias)
        runtime: OnnxModelRuntime
        if (
            old is not None
            and old.onnx_path.resolve() == onnx_path.resolve()
        ):
            runtime = old.runtime
        else:
            runtime = self._create_runtime(alias, onnx_path)
        index = safe_read_faiss_index(faiss_path)
        return ModelHandle(
            alias=alias,
            weight=_safe_float(spec.get("weight", 1.0), 1.0),
            onnx_path=onnx_path,
            faiss_path=faiss_path,
            runtime=runtime,
            index=index,
        )

    def _parse_vector_mapping(
        self,
        meta: dict[str, Any],
    ) -> tuple[
        np.ndarray,
        list[str],
        list[TeacherRecord],
        dict[str, TeacherRecord],
        int,
    ]:
        """解析 vector_to_teacher 与 teachers 元数据，构建向量->老师映射。"""
        raw_entries = meta.get("vector_to_teacher")
        if not isinstance(raw_entries, list):
            raise RuntimeError("vector_to_teacher 不是列表")

        parsed: list[tuple[int, str, str]] = []
        max_vid = -1
        seen_vids: set[int] = set()
        for idx, item in enumerate(raw_entries):
            if not isinstance(item, dict):
                raise RuntimeError(f"vector_to_teacher[{idx}] 格式异常")
            try:
                vid = int(item.get("vector_id", -1))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"vector_to_teacher[{idx}] vector_id 非法") from exc
            folder = str(item.get("teacher_folder", "") or "")
            preview_rel = str(item.get("preview_head_rel", "") or "")
            if vid < 0 or not folder:
                raise RuntimeError(f"vector_to_teacher[{idx}] 缺少 vector_id/teacher_folder")
            if vid in seen_vids:
                raise RuntimeError(f"vector_to_teacher 出现重复 vector_id={vid}")
            seen_vids.add(vid)
            parsed.append((vid, folder, preview_rel))
            max_vid = max(max_vid, vid)

        vector_count = max_vid + 1 if max_vid >= 0 else 0
        vector_teacher_idx = np.full((vector_count,), -1, dtype=np.int32)
        vector_preview_rel: list[str] = [""] * vector_count

        folder_order: list[str] = []
        folder_to_idx: dict[str, int] = {}
        teacher_vectors: dict[str, list[int]] = {}
        for vid, folder, preview_rel in parsed:
            if folder not in folder_to_idx:
                folder_to_idx[folder] = len(folder_order)
                folder_order.append(folder)
            vector_teacher_idx[vid] = folder_to_idx[folder]
            vector_preview_rel[vid] = preview_rel
            teacher_vectors.setdefault(folder, []).append(vid)

        raw_teachers = meta.get("teachers")
        teachers_meta: dict[str, dict[str, Any]] = {}
        if isinstance(raw_teachers, list):
            for item in raw_teachers:
                if isinstance(item, dict) and item.get("folder"):
                    teachers_meta[str(item["folder"])] = item

        records: list[TeacherRecord] = []
        for folder in folder_order:
            raw = teachers_meta.get(folder, {})
            prefix, _, tail = folder.partition("_")
            preview_heads_raw = raw.get("preview_heads")
            preview_heads = (
                [str(p) for p in preview_heads_raw if p]
                if isinstance(preview_heads_raw, list)
                else []
            )
            try:
                image_count = int(raw.get("image_count", 0) or 0)
            except (TypeError, ValueError):
                image_count = 0
            rec = TeacherRecord(
                folder=folder,
                id=str(raw.get("id", prefix if prefix.isdigit() else "")).strip(),
                name_jp=str(raw.get("name_jp", tail if tail else folder) or ""),
                name_zh=str(raw.get("name_zh", "") or ""),
                aliases=str(raw.get("aliases", "") or ""),
                kana=str(raw.get("kana", "") or ""),
                image_count=image_count,
                preview_heads=preview_heads,
                vector_ids=sorted(teacher_vectors.get(folder, [])),
            )
            records.append(rec)
        teachers_by_folder = {rec.folder: rec for rec in records}
        return (
            vector_teacher_idx,
            vector_preview_rel,
            records,
            teachers_by_folder,
            vector_count,
        )

    def reload_gallery(self, force_models: bool = False) -> dict[str, Any]:
        """加载 / 热重载 gallery_meta.json 与全部 FAISS 索引（可复用已有 ONNX 会话）。

        先在局部变量完成全部加载与一致性校验，成功后再原子替换当前状态；
        任何异常都会保留旧底库，避免把正在使用的引擎搞坏。
        """
        with self._lock:
            meta = self._read_meta()
            specs = self._resolve_model_specs(meta)
            primary_spec = next(
                (s for s in specs if str(s["alias"]) == "05a"), specs[0]
            )
            primary_alias = str(primary_spec["alias"])
            if not Path(primary_spec["onnx_path"]).is_file():
                raise FileNotFoundError(
                    f"主模型 ONNX 不存在: {primary_spec['onnx_path']}"
                )
            if not Path(primary_spec["faiss_path"]).is_file():
                raise FileNotFoundError(
                    f"主模型 FAISS 索引不存在: {primary_spec['faiss_path']}"
                )

            missing_aliases: list[str] = []
            for spec in specs:
                if spec is primary_spec:
                    continue
                if not Path(spec["onnx_path"]).is_file() or not Path(
                    spec["faiss_path"]
                ).is_file():
                    missing_aliases.append(str(spec["alias"]))

            usable_aliases = {primary_alias} | {
                str(s["alias"]) for s in specs if str(s["alias"]) not in missing_aliases
            }
            full_ensemble_config = {
                "05a",
                "05b",
                "adaface_base",
            }.issubset({str(s["alias"]) for s in specs})
            ensemble_ready = (
                full_ensemble_config
                and not missing_aliases
                and {"05a", "05b", "adaface_base"}.issubset(usable_aliases)
            )

            old_handles = dict(self._handles)
            degraded = not ensemble_ready
            degraded_note = ""
            if degraded:
                if full_ensemble_config and missing_aliases:
                    degraded_note = (
                        f"附加模型缺失 ({', '.join(missing_aliases)})，"
                        "已降级为单模 05a"
                    )
                elif not full_ensemble_config:
                    degraded_note = "底库未配置完整三模，按单模 05a 运行"

            # 主模型句柄一定需要
            primary_handle = self._make_handle(
                primary_spec, old_handles, force_models
            )
            ensemble_handles: list[ModelHandle] = [primary_handle]
            if ensemble_ready:
                failed_extra: list[str] = []
                for spec in specs:
                    if str(spec["alias"]) == primary_alias:
                        continue
                    try:
                        ensemble_handles.append(
                            self._make_handle(spec, old_handles, force_models)
                        )
                    except Exception as exc:  # 附加模型异常 -> 优雅降级单模
                        failed_extra.append(f"{spec['alias']}: {exc}")
                if failed_extra:
                    degraded = True
                    degraded_note = (
                        f"附加模型加载失败 ({'; '.join(failed_extra)})，"
                        "已降级为单模 05a"
                    )
                    ensemble_handles = [primary_handle]

            # 元数据与向量映射
            (
                vector_teacher_idx,
                vector_preview_rel,
                records,
                teachers_by_folder,
                vector_count,
            ) = self._parse_vector_mapping(meta)

            if vector_count <= 0 or not records:
                raise RuntimeError("底库元数据中没有任何有效向量/老师")

            # 严格校验每个生效索引的向量数与元数据一致
            for handle in ensemble_handles:
                ntotal = int(handle.index.ntotal)
                if ntotal != vector_count:
                    raise RuntimeError(
                        f"FAISS 向量数 {ntotal} 与元数据记录数 {vector_count} "
                        f"不一致（模型 {handle.alias}）"
                    )

            # 解析校准参数
            ensemble_cfg = meta.get("ensemble_config")
            if isinstance(ensemble_cfg, dict):
                ens_cal = _parse_calibration(
                    ensemble_cfg.get(
                        "rejection_calibration", meta.get("rejection_calibration")
                    ),
                    DEFAULT_ENSEMBLE_CAL,
                )
                single_cal = _parse_calibration(
                    ensemble_cfg.get("single_model_calibration"),
                    DEFAULT_SINGLE_CAL,
                )
            else:
                single_from_top = _parse_calibration(
                    meta.get("rejection_calibration"), DEFAULT_SINGLE_CAL
                )
                ens_cal = _parse_calibration(
                    meta.get("rejection_calibration"), DEFAULT_ENSEMBLE_CAL
                )
                single_cal = single_from_top

            provider_name = (
                "CUDAExecutionProvider"
                if "CUDAExecutionProvider" in primary_handle.runtime.providers
                else "CPUExecutionProvider"
            )
            active_handles = ensemble_handles if not degraded else [primary_handle]
            mode_status = (
                "三模满配 (0.4/0.4/0.2)"
                if not degraded
                else (
                    f"单模 05a（已降级：{degraded_note}）"
                    if degraded_note
                    else "单模 05a"
                )
            )

            # 原子提交新状态
            self._meta = meta
            self._primary_handle = primary_handle
            self._ensemble_handles = (
                ensemble_handles if not degraded else [primary_handle]
            )
            self._handles = {h.alias: h for h in active_handles}
            self._degraded = degraded
            self._degraded_note = degraded_note
            self._ensemble_cal = ens_cal
            self._single_cal = single_cal
            self._teacher_records = records
            self._teachers_by_folder = teachers_by_folder
            self._vector_teacher_idx = vector_teacher_idx
            self._vector_preview_rel = vector_preview_rel
            self.teacher_count = len(records)
            self.vector_count = vector_count
            self.provider_name = provider_name
            self.providers = list(primary_handle.runtime.providers)
            self.mode_status = mode_status

            return {
                "teacher_count": self.teacher_count,
                "vector_count": self.vector_count,
                "degraded": self._degraded,
                "degraded_note": self._degraded_note,
                "provider": self.provider_name,
                "mode_status": self.mode_status,
            }

    # ------------------------------------------------------------------
    # 人脸检测 / 安全裁切
    # ------------------------------------------------------------------

    def ensure_face_app(self) -> Any:
        """懒加载并缓存 SCRFD（buffalo_l）人脸检测器。"""
        if self._face_app is not None:
            return self._face_app
        with self._face_lock:
            if self._face_app is None:
                self._face_app = p1_common.load_face_app()
        return self._face_app

    def prepare_query(
        self,
        img_bgr: np.ndarray,
        already_aligned: bool = False,
    ) -> PreparedQuery:
        """检测人脸并准备安全查询缓存：只保留 112×112 对齐脸与 256×256 纯人头预览。

        注意：本方法不保存原图引用，返回的 ``PreparedQuery`` 仅包含裁切后的小图；
        多人脸按“女性优先（gender == 0）+ 面积最大”排序。
        """
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            raise ValueError("无效图像输入")

        if already_aligned:
            aligned = img_bgr
            if aligned.ndim == 2:
                aligned = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
            elif aligned.ndim == 3 and aligned.shape[2] == 4:
                aligned = cv2.cvtColor(aligned, cv2.COLOR_BGRA2BGR)
            if aligned.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
                interp = (
                    cv2.INTER_AREA
                    if max(aligned.shape[:2]) > INPUT_SIZE
                    else cv2.INTER_CUBIC
                )
                aligned = cv2.resize(
                    aligned, (INPUT_SIZE, INPUT_SIZE), interpolation=interp
                )
            aligned = np.ascontiguousarray(aligned.copy(), dtype=np.uint8)
            head = cv2.resize(
                aligned, (PREVIEW_SIZE, PREVIEW_SIZE), interpolation=cv2.INTER_CUBIC
            )
            face = PreparedFace(
                aligned_bgr=aligned,
                head_bgr=np.ascontiguousarray(head, dtype=np.uint8),
                det_score=1.0,
                gender=None,
            )
            return PreparedQuery(faces=[face], det_ms=0.0, already_aligned=True)

        face_app = self.ensure_face_app()
        t_det0 = time.perf_counter()
        faces = face_app.get(img_bgr) or []
        det_ms = (time.perf_counter() - t_det0) * 1000.0
        if not faces:
            return PreparedQuery(faces=[], det_ms=det_ms, already_aligned=False)

        def _bbox_area(face_obj: Any) -> float:
            box = np.asarray(face_obj.bbox, dtype=np.float32)[:4]
            return float(
                max(0.0, float(box[2]) - float(box[0]))
                * max(0.0, float(box[3]) - float(box[1]))
            )

        def _gender_of(face_obj: Any) -> int | None:
            gender = getattr(face_obj, "gender", None)
            if gender is None:
                return None
            try:
                return int(gender)
            except (TypeError, ValueError):
                return None

        def _is_female(face_obj: Any) -> bool:
            return _gender_of(face_obj) == 0

        ordered_faces = sorted(
            faces,
            key=lambda f: (0 if _is_female(f) else 1, -_bbox_area(f)),
        )

        # 仅在需要时导入 insightface 的 5 点仿射对齐工具（此时 DLL 早已注册）
        from insightface.utils.face_align import norm_crop

        prepared_faces: list[PreparedFace] = []
        for face_obj in ordered_faces:
            head = p1_common.crop_head_safe(img_bgr, face_obj.bbox, out_size=PREVIEW_SIZE)
            try:
                aligned = norm_crop(img_bgr, face_obj.kps, image_size=INPUT_SIZE)
            except Exception:
                # 极端情况下退回纯人头缩放，保证核心流程不崩
                aligned = cv2.resize(
                    head, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA
                )
            if aligned.ndim == 2:
                aligned = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
            elif aligned.ndim == 3 and aligned.shape[2] == 4:
                aligned = cv2.cvtColor(aligned, cv2.COLOR_BGRA2BGR)
            if aligned.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
                aligned = cv2.resize(
                    aligned, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA
                )
            det_score = _safe_float(getattr(face_obj, "det_score", 0.0), 0.0)
            prepared_faces.append(
                PreparedFace(
                    aligned_bgr=np.ascontiguousarray(aligned.copy(), dtype=np.uint8),
                    head_bgr=np.ascontiguousarray(head.copy(), dtype=np.uint8),
                    det_score=det_score,
                    gender=_gender_of(face_obj),
                )
            )

        return PreparedQuery(
            faces=prepared_faces,
            det_ms=det_ms,
            already_aligned=False,
        )

    # ------------------------------------------------------------------
    # 特征提取与检索
    # ------------------------------------------------------------------

    def _build_preview_path(
        self,
        rec: TeacherRecord,
        vec_sims: np.ndarray,
    ) -> str | None:
        """为候选老师挑选最高分向量对应的安全纯人头预览路径。"""
        best_vid: int | None = None
        best_sim = -np.inf
        for vid in rec.vector_ids:
            if 0 <= vid < self.vector_count:
                sim = float(vec_sims[vid]) if vid < vec_sims.shape[0] else -np.inf
                if sim > best_sim:
                    best_sim = sim
                    best_vid = vid
        rel = ""
        if best_vid is not None and 0 <= best_vid < len(self._vector_preview_rel):
            rel = self._vector_preview_rel[best_vid]
        return self._resolve_preview_path(rel, rec)

    def _resolve_preview_path(
        self,
        rel: str,
        rec: TeacherRecord,
    ) -> str | None:
        """解析安全预览路径：优先 _heads 纯人头，缺失回退 112 净图，均不存在返回 None。"""
        if rel:
            candidate = self._clean_root / rel
            if candidate.is_file():
                return str(candidate)
        for teacher_rel in rec.preview_heads:
            candidate = self._clean_root / teacher_rel
            if candidate.is_file():
                return str(candidate)
        folder_dir = self._clean_root / rec.folder
        if folder_dir.is_dir():
            for ext in (".png", ".jpg", ".jpeg"):
                for candidate in sorted(folder_dir.glob(f"*{ext}")):
                    if candidate.is_file():
                        return str(candidate)
        return None

    def recognize_prepared(
        self,
        prepared: PreparedQuery,
        mode: str = "ensemble",
        face_index: int | None = None,
    ) -> RecognitionResult:
        """对已安全裁切的 PreparedQuery 执行特征提取、FAISS 检索与三段拒识。"""
        with self._lock:
            if self._primary_handle is None:
                raise RuntimeError("引擎尚未加载底库")
            requested_mode = str(mode or "ensemble").lower()
            if requested_mode not in ("ensemble", "single"):
                requested_mode = "ensemble"
            effective_mode = (
                "ensemble"
                if requested_mode == "ensemble" and not self._degraded
                else "single"
            )
            note = ""
            if requested_mode == "ensemble" and self._degraded:
                note = self._degraded_note or "附加模型不可用，已降级为单模 05a"
            cal = (
                self._ensemble_cal
                if effective_mode == "ensemble"
                else self._single_cal
            )
            alpha = _safe_float(cal.get("alpha", MARGIN_ALPHA), MARGIN_ALPHA)
            green_tau = _safe_float(cal.get("green_tau", 0.4417), 0.4417)
            yellow_tau = _safe_float(cal.get("yellow_tau", 0.3515), 0.3515)

            t_rec0 = time.perf_counter()
            if not prepared.faces:
                det_ms = float(prepared.det_ms)
                total_ms = det_ms + (time.perf_counter() - t_rec0) * 1000.0
                return RecognitionResult(
                    mode=effective_mode,
                    tier="red",
                    joint_score=0.0,
                    top1_sim=0.0,
                    top2_sim=0.0,
                    margin=0.0,
                    green_tau=green_tau,
                    yellow_tau=yellow_tau,
                    det_ms=round(det_ms, 3),
                    embed_ms=0.0,
                    total_ms=round(total_ms, 3),
                    num_faces_detected=0,
                    selected_face_idx=-1,
                    query_head_bgr=None,
                    candidates=[],
                    note=note,
                    error=PRIVACY_NO_FACE_HINT,
                )

            num_faces = len(prepared.faces)
            idx = 0 if face_index is None else int(face_index)
            if idx < 0 or idx >= num_faces:
                idx = max(0, min(idx, num_faces - 1))
            face = prepared.faces[idx]

            if effective_mode == "ensemble":
                handles = list(self._ensemble_handles)
            else:
                handles = [self._primary_handle]

            t_embed0 = time.perf_counter()
            teacher_scores_total = np.zeros((self.teacher_count,), dtype=np.float32)
            vec_sims_total = np.zeros((self.vector_count,), dtype=np.float32)
            total_weight = 0.0

            for handle in handles:
                weight = (
                    float(handle.weight)
                    if effective_mode == "ensemble"
                    else 1.0
                )
                emb = handle.runtime.embed_tta_batch2(face.aligned_bgr)
                ntotal = int(handle.index.ntotal)
                query = np.ascontiguousarray(emb.reshape(1, -1), dtype=np.float32)
                distances, labels = handle.index.search(query, ntotal)
                dists = np.asarray(distances[0], dtype=np.float32)
                ids = np.asarray(labels[0], dtype=np.int64)

                vec_sims = np.zeros((self.vector_count,), dtype=np.float32)
                teacher_scores = np.zeros((self.teacher_count,), dtype=np.float32)
                valid = (ids >= 0) & (ids < self.vector_count)
                if np.any(valid):
                    v_ids = ids[valid]
                    v_dists = dists[valid]
                    vec_sims[v_ids] = v_dists
                    t_idx = self._vector_teacher_idx[v_ids]
                    t_valid = (t_idx >= 0) & (t_idx < self.teacher_count)
                    if np.any(t_valid):
                        raw_scores = np.full(
                            (self.teacher_count,), -np.inf, dtype=np.float32
                        )
                        np.maximum.at(raw_scores, t_idx[t_valid], v_dists[t_valid])
                        teacher_scores = np.where(
                            np.isfinite(raw_scores), raw_scores, 0.0
                        ).astype(np.float32)
                teacher_scores_total += weight * teacher_scores
                vec_sims_total += weight * vec_sims
                total_weight += weight

            if total_weight > 0.0 and abs(total_weight - 1.0) > 1e-6:
                teacher_scores_total /= total_weight
                vec_sims_total /= total_weight

            embed_ms = (time.perf_counter() - t_embed0) * 1000.0

            if self.teacher_count > 0:
                order = np.argsort(-teacher_scores_total, kind="stable")
                top1_sim = float(teacher_scores_total[int(order[0])])
                top2_sim = (
                    float(teacher_scores_total[int(order[1])])
                    if self.teacher_count > 1
                    else 0.0
                )
            else:
                order = np.zeros((0,), dtype=np.int64)
                top1_sim = 0.0
                top2_sim = 0.0

            margin = top1_sim - top2_sim
            joint_score = top1_sim + alpha * margin
            if joint_score >= green_tau:
                tier = "green"
            elif joint_score >= yellow_tau:
                tier = "yellow"
            else:
                tier = "red"

            candidates: list[CandidateInfo] = []
            for rank, teacher_idx in enumerate(order[:5].tolist(), start=1):
                rec = self._teacher_records[int(teacher_idx)]
                candidates.append(
                    CandidateInfo(
                        rank=rank,
                        folder=rec.folder,
                        id=rec.id,
                        name_jp=rec.name_jp,
                        name_zh=rec.name_zh,
                        aliases=rec.aliases,
                        kana=rec.kana,
                        sim=float(teacher_scores_total[int(teacher_idx)]),
                        image_count=rec.image_count,
                        preview_head_path=self._build_preview_path(
                            rec, vec_sims_total
                        ),
                    )
                )

            total_ms = (
                float(prepared.det_ms)
                + (time.perf_counter() - t_rec0) * 1000.0
            )
            return RecognitionResult(
                mode=effective_mode,
                tier=tier,
                joint_score=float(joint_score),
                top1_sim=float(top1_sim),
                top2_sim=float(top2_sim),
                margin=float(margin),
                green_tau=float(green_tau),
                yellow_tau=float(yellow_tau),
                det_ms=round(float(prepared.det_ms), 3),
                embed_ms=round(embed_ms, 3),
                total_ms=round(total_ms, 3),
                num_faces_detected=num_faces,
                selected_face_idx=idx,
                query_head_bgr=np.ascontiguousarray(face.head_bgr.copy()),
                candidates=candidates,
                note=note,
                error="",
            )

    def recognize_image_bgr(
        self,
        img_bgr: np.ndarray,
        mode: str = "ensemble",
        already_aligned: bool = False,
        face_index: int | None = None,
    ) -> RecognitionResult:
        """识图接口：输入 BGR 图像，自动检测/对齐人脸并返回结构化结果。"""
        prepared = self.prepare_query(img_bgr, already_aligned=already_aligned)
        return self.recognize_prepared(
            prepared, mode=mode, face_index=face_index
        )

    def recognize_path(
        self,
        path: str | Path,
        mode: str = "ensemble",
        already_aligned: bool = False,
        face_index: int | None = None,
    ) -> RecognitionResult:
        """识图接口：Unicode 安全读取本地图片文件并识别。"""
        img_bgr = imread_unicode(Path(path))
        return self.recognize_image_bgr(
            img_bgr,
            mode=mode,
            already_aligned=already_aligned,
            face_index=face_index,
        )


def summarize_result(result: RecognitionResult) -> dict[str, Any]:
    """将识别结果整理为 CLI / 日志可用的 JSON 摘要。"""
    return {
        "mode": result.mode,
        "tier": result.tier,
        "top1_folder": result.top1_folder,
        "top1_sim": round(float(result.top1_sim), 6),
        "top2_sim": round(float(result.top2_sim), 6),
        "margin": round(float(result.margin), 6),
        "joint_score": round(float(result.joint_score), 6),
        "green_tau": round(float(result.green_tau), 6),
        "yellow_tau": round(float(result.yellow_tau), 6),
        "embed_ms": float(result.embed_ms),
        "det_ms": float(result.det_ms),
        "total_ms": float(result.total_ms),
        "num_faces_detected": int(result.num_faces_detected),
        "selected_face_idx": int(result.selected_face_idx),
        "note": result.note,
        "error": result.error,
        "candidates": [c.to_dict() for c in result.candidates[:5]],
    }


# ---------------------------------------------------------------------------
# 桌面端 GUI
# ---------------------------------------------------------------------------


class DesktopApp:
    """现代暗色 tkinter 桌面识图界面（所有耗时操作在后台线程执行）。"""

    def __init__(
        self,
        mode: str = "ensemble",
        clipboard_enabled: bool = True,
        load_models: bool = True,
        smoke_gui: bool = False,
    ) -> None:
        import tkinter as tk
        import tkinter.font as tkfont
        from PIL import Image, ImageGrab, ImageTk

        self.tk = tk
        self._PIL_Image = Image
        self._PIL_ImageGrab = ImageGrab
        self._PIL_ImageTk = ImageTk
        self._smoke_gui = bool(smoke_gui)
        self._load_models = bool(load_models)
        self._closing = False

        self.root = tk.Tk()
        self.root.title("Kagami4Actress 识图神器")
        self.root.geometry("960x680")
        self.root.minsize(880, 620)
        self.root.configure(bg=COLORS["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # 字体：优先 Windows 中文字体
        families = set(tkfont.families(self.root))
        self._font_family = next(
            (
                name
                for name in (
                    "Microsoft YaHei UI",
                    "Microsoft YaHei",
                    "Noto Sans CJK SC",
                    "PingFang SC",
                    "Segoe UI",
                )
                if name in families
            ),
            "TkDefaultFont",
        )
        self._fonts = {
            "title": (self._font_family, 16, "bold"),
            "section": (self._font_family, 11, "bold"),
            "body": (self._font_family, 10),
            "small": (self._font_family, 9),
            "small_bold": (self._font_family, 9, "bold"),
            "name": (self._font_family, 14, "bold"),
            "metric": (self._font_family, 12, "bold"),
            "mono": ("Consolas", 9),
        }

        # 状态变量
        self._mode = mode if mode in ("ensemble", "single") else "ensemble"
        if self._mode not in ("ensemble", "single"):
            self._mode = "ensemble"
        self._mode_var = tk.StringVar(value=self._mode)
        self._clip_enabled_var = tk.BooleanVar(value=bool(clipboard_enabled))
        self._topmost_var = tk.BooleanVar(value=False)
        self._aligned_var = tk.BooleanVar(value=False)

        self._engine: KagamiEngine | None = None
        self._engine_ready = False
        self._engine_error = ""
        self._prepared: PreparedQuery | None = None
        self._current_face_idx = 0
        self._last_result: RecognitionResult | None = None
        self._card_candidates: list[CandidateInfo] = []
        self._card_widgets: list[dict[str, Any]] = []
        self._photo_cache: dict[str, Any] = {}
        self._preview_photo: Any = None

        self._clip_available = True
        self._last_clip_hash: str | None = None
        self._poll_after_id: str | None = None
        self._ui_after_id: str | None = None
        self._last_recognize_time = "--:--:--"
        self._status_text = "就绪"
        self._status_kind = "info"

        # 线程通信
        self._ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._task_queue: queue.Queue[Callable[[], None] | None] = queue.Queue()
        self._worker: threading.Thread | None = None

        # Windows 拖拽钩子状态
        self._drag_registered = False
        self._drag_hwnd: int | None = None
        self._wndproc_ref: Any = None
        self._prev_wndproc: int = 0
        self._user32: Any = None
        self._shell32: Any = None
        self._wintypes: Any = None
        self._set_long_func: Any = None
        self._set_long_is_ptr = True

        # 构建 UI
        self._build_ui()
        self._refresh_mode_buttons()
        self._update_face_switch_ui()
        self._update_bottom_status()

        # 原生拖拽（失败静默降级）
        self._setup_drag_drop()

        # 启动时先记录当前剪贴板内容哈希，避免旧截图突然弹出
        self._record_initial_clipboard()

        # 启动后台工作线程
        self._start_worker()
        if self._load_models:
            self._enqueue_task(self._load_engine_task)
            self._set_status("后台加载三模引擎与 SCRFD 中…", kind="info")
        else:
            self._set_status("已跳过模型加载（--no-load-models）", kind="info")
            self._update_library_badge(0, 0)

        # 定时器
        self._ui_after_id = self.root.after(50, self._drain_queue)
        if self._clip_enabled_var.get():
            self._schedule_clipboard_poll(400)

        # 快捷键：Ctrl+V / Ctrl+V(大写)
        self.root.bind_all("<Control-v>", self._on_ctrl_v)
        self.root.bind_all("<Control-V>", self._on_ctrl_v)

        if self._smoke_gui:
            self.root.after(1500, self.on_close)

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _make_button(
        self,
        parent: Any,
        text: str,
        command: Callable[[], None],
        accent: bool = False,
        small: bool = True,
    ) -> Any:
        tk = self.tk
        bg = COLORS["accent"] if accent else COLORS["card"]
        fg = "#11131a" if accent else COLORS["text"]
        active_bg = "#ff9cc6" if accent else COLORS["border"]
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            font=self._fonts["small_bold"] if small else self._fonts["body"],
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=fg,
            disabledforeground=COLORS["muted"],
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        return btn

    def _make_checkbutton(
        self,
        parent: Any,
        text: str,
        variable: Any,
        command: Callable[[], None] | None = None,
    ) -> Any:
        tk = self.tk
        return tk.Checkbutton(
            parent,
            text=text,
            variable=variable,
            command=command,
            bg=COLORS["bg"],
            fg=COLORS["text"],
            activebackground=COLORS["bg"],
            activeforeground=COLORS["accent"],
            selectcolor=COLORS["card_alt"],
            highlightthickness=0,
            bd=0,
            font=self._fonts["small"],
            cursor="hand2",
        )

    def _build_ui(self) -> None:
        tk = self.tk
        self.root.configure(bg=COLORS["bg"])

        # ---------------- 顶栏工具条 ----------------
        top = tk.Frame(self.root, bg=COLORS["bg"], padx=14, pady=8)
        top.pack(side="top", fill="x")

        row1 = tk.Frame(top, bg=COLORS["bg"])
        row1.pack(fill="x")

        tk.Label(
            row1,
            text="Kagami4Actress 识图神器",
            font=self._fonts["title"],
            fg=COLORS["accent"],
            bg=COLORS["bg"],
        ).pack(side="left")

        self.library_badge = tk.Label(
            row1,
            text="底库加载中…",
            font=self._fonts["small_bold"],
            fg=COLORS["accent"],
            bg=COLORS["card"],
            padx=10,
            pady=3,
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.library_badge.pack(side="left", padx=(12, 0))

        mode_frame = tk.Frame(row1, bg=COLORS["bg"])
        mode_frame.pack(side="right")
        tk.Label(
            mode_frame,
            text="引擎档位",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["bg"],
        ).pack(side="left", padx=(0, 4))
        self._mode_btn_ensemble = tk.Button(
            mode_frame,
            text="三模满配 (0.4/0.4/0.2)",
            command=lambda: self._set_mode("ensemble"),
            font=self._fonts["small_bold"],
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self._mode_btn_ensemble.pack(side="left", padx=2)
        self._mode_btn_single = tk.Button(
            mode_frame,
            text="单模极速 (05a)",
            command=lambda: self._set_mode("single"),
            font=self._fonts["small_bold"],
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self._mode_btn_single.pack(side="left", padx=2)

        row2 = tk.Frame(top, bg=COLORS["bg"])
        row2.pack(fill="x", pady=(6, 0))

        actions = tk.Frame(row2, bg=COLORS["bg"])
        actions.pack(side="right")
        self._btn_paste = self._make_button(
            actions, "粘贴识图", self._on_paste_click, accent=True
        )
        self._btn_paste.pack(side="left", padx=(0, 6))
        self._btn_open = self._make_button(actions, "打开图片", self._on_open_image)
        self._btn_open.pack(side="left", padx=(0, 6))
        self._btn_refresh = self._make_button(
            actions, "刷新底库", self._on_refresh_gallery
        )
        self._btn_refresh.pack(side="left")

        opts = tk.Frame(row2, bg=COLORS["bg"])
        opts.pack(side="left")
        self._chk_clipboard = self._make_checkbutton(
            opts,
            "监听剪贴板 (Win+Shift+S)",
            self._clip_enabled_var,
            command=self._on_clipboard_toggle,
        )
        self._chk_clipboard.pack(side="left", padx=(0, 10))
        self._chk_topmost = self._make_checkbutton(
            opts,
            "窗口置顶",
            self._topmost_var,
            command=self._on_topmost_toggle,
        )
        self._chk_topmost.pack(side="left", padx=(0, 10))
        self._chk_aligned = self._make_checkbutton(
            opts,
            "已对齐112图",
            self._aligned_var,
            command=self._on_aligned_toggle,
        )
        self._chk_aligned.pack(side="left")

        # ---------------- 主体双栏 ----------------
        body = tk.Frame(self.root, bg=COLORS["bg"], padx=14)
        body.pack(fill="both", expand=True, pady=(0, 6))

        left = tk.Frame(body, bg=COLORS["bg"], width=350)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        right = tk.Frame(body, bg=COLORS["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        # ---- 左栏：260×260 纯人头安全预览 ----
        self.preview_canvas = tk.Canvas(
            left,
            width=260,
            height=260,
            bg=COLORS["card_alt"],
            highlightbackground=COLORS["border"],
            highlightthickness=2,
            bd=0,
        )
        self.preview_canvas.pack(anchor="w", pady=(0, 4))
        self.preview_canvas.create_text(
            130,
            130,
            text="等待识图…\n\n支持拖拽图片到窗口 / Win+Shift+S 截图 / Ctrl+V 粘贴",
            fill=COLORS["muted"],
            font=self._fonts["small"],
            width=230,
            justify="center",
        )

        tk.Label(
            left,
            text="支持拖拽图片到窗口 / Win+Shift+S 截图 / Ctrl+V 粘贴",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["bg"],
            wraplength=335,
            justify="left",
        ).pack(anchor="w", pady=(0, 2))

        # 多人脸切换（默认隐藏按钮，仅多人脸时出现）
        self.face_switch_frame = tk.Frame(left, bg=COLORS["bg"])
        self.face_switch_frame.pack(fill="x", pady=(0, 3))
        self._btn_face_prev = self._make_button(
            self.face_switch_frame, "◀ 上一张", self._on_face_prev
        )
        self._btn_face_next = self._make_button(
            self.face_switch_frame,
            "切换人脸 (1/1)",
            self._on_face_next,
            accent=False,
        )

        # 三段式拒识横幅
        self.banner_frame = tk.Frame(
            left,
            bg=COLORS["card"],
            highlightbackground=COLORS["border"],
            highlightthickness=2,
            padx=8,
            pady=6,
        )
        self.banner_frame.pack(fill="x", pady=(0, 5))
        self.banner_label = tk.Label(
            self.banner_frame,
            text="等待识图…",
            font=self._fonts["section"],
            fg=COLORS["muted"],
            bg=COLORS["card"],
        )
        self.banner_label.pack(fill="x")

        # 指标明细卡片
        metrics = tk.Frame(
            left,
            bg=COLORS["card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=10,
            pady=6,
        )
        metrics.pack(fill="x", pady=(0, 5))
        metrics.grid_columnconfigure(1, weight=1)

        tk.Label(
            metrics,
            text="联合得分 S",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card"],
        ).grid(row=0, column=0, sticky="w")
        self.metric_joint_label = tk.Label(
            metrics,
            text="--",
            font=self._fonts["metric"],
            fg=COLORS["text"],
            bg=COLORS["card"],
        )
        self.metric_joint_label.grid(row=0, column=1, sticky="e")

        tk.Label(
            metrics,
            text="Top-1",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card"],
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.metric_top1_label = tk.Label(
            metrics,
            text="--",
            font=self._fonts["small_bold"],
            fg=COLORS["text"],
            bg=COLORS["card"],
        )
        self.metric_top1_label.grid(row=1, column=1, sticky="e", pady=(2, 0))

        tk.Label(
            metrics,
            text="Margin",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card"],
        ).grid(row=2, column=0, sticky="w")
        self.metric_margin_label = tk.Label(
            metrics,
            text="--",
            font=self._fonts["small_bold"],
            fg=COLORS["text"],
            bg=COLORS["card"],
        )
        self.metric_margin_label.grid(row=2, column=1, sticky="e")

        self.metric_threshold_label = tk.Label(
            metrics,
            text="阈值: --",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card"],
            anchor="w",
        )
        self.metric_threshold_label.grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(3, 0)
        )

        # 耗时明细卡片
        timing = tk.Frame(
            left,
            bg=COLORS["card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=10,
            pady=5,
        )
        timing.pack(fill="x", pady=(0, 5))
        self.timing_embed_label = tk.Label(
            timing,
            text="特征+检索 --.- ms",
            font=self._fonts["small_bold"],
            fg=COLORS["muted"],
            bg=COLORS["card"],
        )
        self.timing_embed_label.pack(side="left")
        self.timing_det_label = tk.Label(
            timing,
            text="检脸 --.- ms",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card"],
        )
        self.timing_det_label.pack(side="right")

        # 复制按钮
        copy_row = tk.Frame(left, bg=COLORS["bg"])
        copy_row.pack(fill="x")
        self._btn_copy_jp = self._make_button(
            copy_row, "复制 Top-1 日文名", lambda: self._copy_top1(jp=True)
        )
        self._btn_copy_jp.pack(side="left", padx=(0, 6))
        self._btn_copy_cn = self._make_button(
            copy_row, "复制 Top-1 中文名", lambda: self._copy_top1(jp=False)
        )
        self._btn_copy_cn.pack(side="left")

        # ---- 右栏：Top-5 候选卡片 ----
        tk.Label(
            right,
            text="Top-5 候选（点击卡片复制姓名 · 右键/按钮打开纯人头目录）",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["bg"],
        ).pack(anchor="w", pady=(0, 3))

        cards_container = tk.Frame(right, bg=COLORS["bg"])
        cards_container.pack(fill="both", expand=True)

        for i in range(5):
            card = tk.Frame(
                cards_container,
                bg=COLORS["card"],
                highlightbackground=COLORS["border"],
                highlightthickness=1,
                height=98,
            )
            card.pack(fill="x", pady=3)
            card.pack_propagate(False)

            rank_label = tk.Label(
                card,
                text=f"#{i + 1}",
                font=self._fonts["metric"],
                fg=COLORS["accent"],
                bg=COLORS["card"],
                width=3,
            )
            rank_label.pack(side="left", padx=(6, 2))

            avatar_canvas = tk.Canvas(
                card,
                width=96,
                height=96,
                bg=COLORS["card_alt"],
                highlightthickness=0,
                bd=0,
            )
            avatar_canvas.pack(side="left", padx=(0, 8), pady=1)
            avatar_canvas.create_text(
                48,
                48,
                text="—",
                fill=COLORS["muted"],
                font=self._fonts["body"],
            )

            open_btn = self._make_button(
                card,
                "📂 纯人头",
                lambda idx=i: self._open_heads_folder(idx),
                small=True,
            )
            open_btn.pack(side="right", padx=(4, 6))

            info = tk.Frame(card, bg=COLORS["card"])
            info.pack(side="left", fill="both", expand=True, pady=2)
            name_zh_label = tk.Label(
                info,
                text="—",
                font=self._fonts["name"],
                fg=COLORS["text"],
                bg=COLORS["card"],
                anchor="w",
            )
            name_zh_label.pack(anchor="w")
            name_jp_label = tk.Label(
                info,
                text="",
                font=self._fonts["small"],
                fg=COLORS["muted"],
                bg=COLORS["card"],
                anchor="w",
            )
            name_jp_label.pack(anchor="w")
            alias_label = tk.Label(
                info,
                text="",
                font=self._fonts["small"],
                fg=COLORS["muted"],
                bg=COLORS["card"],
                anchor="w",
            )
            alias_label.pack(anchor="w")
            sim_label = tk.Label(
                info,
                text="底库图数: --  ·  余弦相似度: --.-%",
                font=self._fonts["small_bold"],
                fg=COLORS["accent"],
                bg=COLORS["card"],
                anchor="w",
            )
            sim_label.pack(anchor="w")
            progress_canvas = tk.Canvas(
                info,
                width=170,
                height=8,
                bg=COLORS["card_alt"],
                highlightthickness=0,
                bd=0,
            )
            progress_canvas.pack(anchor="w", pady=(2, 0))
            progress_rect = progress_canvas.create_rectangle(
                0, 0, 0, 8, fill=COLORS["accent"], outline=""
            )

            widgets = {
                "card": card,
                "rank": rank_label,
                "avatar": avatar_canvas,
                "avatar_photo": None,
                "open_btn": open_btn,
                "name_zh": name_zh_label,
                "name_jp": name_jp_label,
                "aliases": alias_label,
                "sim": sim_label,
                "progress": progress_canvas,
                "progress_rect": progress_rect,
                "progress_width": 170,
            }
            self._card_widgets.append(widgets)

            # 点击卡片复制姓名；右键打开纯人头目录
            for clickable in (
                card,
                rank_label,
                avatar_canvas,
                info,
                name_zh_label,
                name_jp_label,
                alias_label,
                sim_label,
                progress_canvas,
            ):
                clickable.bind(
                    "<Button-1>", lambda _e, idx=i: self._copy_candidate(idx)
                )
                clickable.bind(
                    "<Button-3>", lambda _e, idx=i: self._open_heads_folder(idx)
                )

        # ---------------- 底栏状态条 ----------------
        bottom = tk.Frame(self.root, bg=COLORS["card_alt"], height=26)
        bottom.pack(side="bottom", fill="x")
        bottom.pack_propagate(False)

        self.provider_label = tk.Label(
            bottom,
            text="后端: 加载中…",
            font=self._fonts["small_bold"],
            fg=COLORS["muted"],
            bg=COLORS["card_alt"],
        )
        self.provider_label.pack(side="left", padx=(10, 8))

        self.listen_label = tk.Label(
            bottom,
            text="剪贴板: 监听中",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card_alt"],
        )
        self.listen_label.pack(side="left", padx=(0, 8))

        self.time_label = tk.Label(
            bottom,
            text="最近识别: --:--:--",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card_alt"],
        )
        self.time_label.pack(side="right", padx=(8, 10))

        self.status_label = tk.Label(
            bottom,
            text="就绪",
            font=self._fonts["small"],
            fg=COLORS["muted"],
            bg=COLORS["card_alt"],
            anchor="w",
        )
        self.status_label.pack(side="left", fill="x", expand=True)

    # ------------------------------------------------------------------
    # 顶栏 / 模式切换 / 状态
    # ------------------------------------------------------------------

    def _refresh_mode_buttons(self) -> None:
        """刷新档位按钮视觉高亮。"""
        for mode, btn in (
            ("ensemble", self._mode_btn_ensemble),
            ("single", self._mode_btn_single),
        ):
            active = self._mode == mode
            btn.configure(
                bg=COLORS["accent"] if active else COLORS["card"],
                fg="#11131a" if active else COLORS["text"],
                activebackground="#ff9cc6" if active else COLORS["border"],
                activeforeground="#11131a" if active else COLORS["text"],
            )

    def _set_mode(self, mode: str) -> None:
        """切换引擎档位（三模满配 / 单模极速）。"""
        if mode not in ("ensemble", "single") or mode == self._mode:
            return
        self._mode = mode
        self._mode_var.set(mode)
        self._refresh_mode_buttons()
        label = "三模满配" if mode == "ensemble" else "单模极速"
        self._set_status(f"已切换引擎档位: {label}", kind="info")
        if self._prepared is not None and self._engine_ready:
            self._dispatch_prepared(self._prepared, self._current_face_idx, "mode")

    def _on_topmost_toggle(self) -> None:
        """切换窗口置顶。"""
        try:
            self.root.attributes("-topmost", bool(self._topmost_var.get()))
        except Exception:
            pass

    def _on_aligned_toggle(self) -> None:
        """切换“已对齐112图”提示。"""
        state = "开启" if self._aligned_var.get() else "关闭"
        self._set_status(f"已对齐112图模式: {state}", kind="info")

    def _on_clipboard_toggle(self) -> None:
        """开关剪贴板监听。"""
        if self._closing:
            return
        if self._clip_enabled_var.get():
            # 开启时记录当前剪贴板基线，避免立刻弹旧图
            self._record_initial_clipboard()
            self._schedule_clipboard_poll(400)
            self._set_status("剪贴板监听已开启（Win+Shift+S 截图自动识别）", kind="info")
        else:
            if self._poll_after_id is not None:
                try:
                    self.root.after_cancel(self._poll_after_id)
                except Exception:
                    pass
                self._poll_after_id = None
            self._set_status("剪贴板监听已关闭", kind="info")
        self._update_bottom_status()

    def _set_status(self, message: str, kind: str = "info") -> None:
        """更新底部状态条文本与颜色（仅主线程调用）。"""
        self._status_text = str(message)
        self._status_kind = kind
        color = {
            "ok": COLORS["green"],
            "warn": COLORS["yellow"],
            "error": COLORS["red"],
            "info": COLORS["muted"],
        }.get(kind, COLORS["muted"])
        if hasattr(self, "status_label"):
            try:
                self.status_label.configure(text=self._status_text, fg=color)
            except Exception:
                pass

    def _update_library_badge(self, teacher_count: int, vector_count: int) -> None:
        """更新顶栏底库规模徽章。"""
        try:
            self.library_badge.configure(
                text=f"{teacher_count} 位 / {vector_count:,} 向量"
            )
        except Exception:
            pass

    def _update_bottom_status(self) -> None:
        """刷新底栏推理后端与监听状态。"""
        if self._engine_ready and self._engine is not None:
            provider = self._engine.provider_name
            if provider == "CUDAExecutionProvider":
                self.provider_label.configure(
                    text="后端: CUDAExecutionProvider (GPU)",
                    fg=COLORS["green"],
                )
            else:
                self.provider_label.configure(
                    text="后端: CPUExecutionProvider (CPU)",
                    fg=COLORS["yellow"],
                )
        else:
            self.provider_label.configure(
                text="后端: 等待加载…", fg=COLORS["muted"]
            )
        listening = self._clip_enabled_var.get()
        self.listen_label.configure(
            text="剪贴板: 监听中" if listening else "剪贴板: 已关闭",
            fg=COLORS["green"] if listening else COLORS["muted"],
        )
        if hasattr(self, "time_label"):
            try:
                self.time_label.configure(
                    text=f"最近识别: {self._last_recognize_time}"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 后台线程与队列
    # ------------------------------------------------------------------

    def _start_worker(self) -> None:
        """启动单后台工作线程，串行执行加载/推理/热重载任务。"""
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="kagami-desktop-worker",
            daemon=True,
        )
        self._worker.start()

    def _enqueue_task(self, task: Callable[[], None]) -> None:
        """向后台工作线程投递任务。"""
        self._task_queue.put(task)

    def _worker_loop(self) -> None:
        """后台工作线程主循环：只操作引擎与队列，绝不触碰 tkinter。"""
        while True:
            task = self._task_queue.get()
            if task is None:
                break
            try:
                task()
            except Exception as exc:  # 兜底避免工作线程静默死亡
                self._ui_queue.put(("log", f"后台任务异常: {exc}"))

    def _drain_queue(self) -> None:
        """主线程定时消费后台队列并更新 UI。"""
        self._ui_after_id = None
        if self._closing:
            return
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                try:
                    self._handle_ui_message(kind, payload)
                except Exception as exc:
                    traceback.print_exc()
                    self._set_status(f"界面消息处理异常: {exc}", kind="error")
        except queue.Empty:
            pass
        if not self._closing:
            self._ui_after_id = self.root.after(50, self._drain_queue)

    def _load_engine_task(self) -> None:
        """后台加载引擎（3 套 ONNX + FAISS + 预热 + SCRFD）。"""
        try:
            self._ui_queue.put(("engine_phase", "正在加载 3 套 ONNX / FAISS 底库…"))
            engine = KagamiEngine()
            self._ui_queue.put(("engine_phase", "正在加载 SCRFD 人脸检测器…"))
            try:
                engine.ensure_face_app()
            except Exception as exc:
                self._ui_queue.put(
                    (
                        "log",
                        f"SCRFD 加载失败（仍可使用已对齐112图）: {exc}",
                    )
                )
            self._ui_queue.put(("engine_ready", engine))
        except Exception as exc:
            self._ui_queue.put(("engine_error", str(exc)))

    def _handle_ui_message(self, kind: str, payload: Any) -> None:
        """处理后台线程发回主线程的消息。"""
        if self._closing:
            return
        if kind == "engine_phase":
            self._set_status(str(payload), kind="info")
        elif kind == "log":
            print(f"[desktop_tool] {payload}")
            self._set_status(str(payload), kind="warn")
        elif kind == "engine_ready":
            self._handle_engine_ready(payload)
        elif kind == "engine_error":
            self._engine_ready = False
            self._engine_error = str(payload)
            self._set_status(f"引擎加载失败: {self._engine_error}", kind="error")
            print(f"[desktop_tool] 引擎加载失败: {self._engine_error}")
            self._update_bottom_status()
        elif kind == "result":
            prepared, result, source = payload
            self._handle_result(prepared, result, source)
        elif kind == "reload_done":
            self._handle_reload_done(payload)
        elif kind == "error":
            self._set_status(str(payload), kind="error")
        elif kind == "task_done":
            pass

    def _handle_engine_ready(self, engine: KagamiEngine) -> None:
        """引擎加载完成后的 UI 初始化。"""
        self._engine = engine
        self._engine_ready = True
        self._engine_error = ""
        self._update_library_badge(engine.teacher_count, engine.vector_count)
        self._update_bottom_status()
        if engine._degraded and engine._degraded_note:
            self._set_status(
                f"引擎就绪（{engine.mode_status}）", kind="warn"
            )
        else:
            self._set_status(
                f"引擎就绪：{engine.mode_status} · {engine.provider_name}",
                kind="ok",
            )

    def _handle_reload_done(self, summary: dict[str, Any]) -> None:
        """底库热重载完成后的 UI 更新。"""
        teacher_count = int(summary.get("teacher_count", 0))
        vector_count = int(summary.get("vector_count", 0))
        self._update_library_badge(teacher_count, vector_count)
        self._update_bottom_status()
        if summary.get("degraded"):
            note = str(summary.get("degraded_note", "") or "")
            self._set_status(
                f"底库已刷新：{teacher_count} 位 / {vector_count} 向量"
                + (f"（{note}）" if note else ""),
                kind="warn",
            )
        else:
            self._set_status(
                f"底库已刷新：{teacher_count} 位 / {vector_count} 向量",
                kind="ok",
            )

    # ------------------------------------------------------------------
    # 识图调度
    # ------------------------------------------------------------------

    def _can_submit(self) -> bool:
        """检查引擎是否可用于识别，并给出对应提示。"""
        if not self._load_models and self._engine is None:
            self._set_status(
                "当前以 --no-load-models 启动，未加载模型，无法识图",
                kind="warn",
            )
            return False
        if not self._engine_ready or self._engine is None:
            if self._engine_error:
                self._set_status(
                    f"引擎不可用: {self._engine_error}", kind="error"
                )
            else:
                self._set_status("引擎仍在加载，请稍候…", kind="warn")
            return False
        return True

    def _submit_image_bgr(self, img_bgr: np.ndarray, source: str) -> None:
        """提交 BGR 图像到后台工作线程识别（UI 线程不保留原图）。"""
        if not self._can_submit():
            return
        engine = self._engine
        assert engine is not None
        mode = self._mode
        aligned = bool(self._aligned_var.get())
        # 用 holder 承接图像引用，后台 prepare 完成后立刻置空以释放原片内存
        holder: list[np.ndarray | None] = [img_bgr]
        self._set_status("正在检测并识图…", kind="info")

        def task() -> None:
            img = holder[0]
            holder[0] = None
            try:
                if img is None:
                    raise ValueError("图像数据为空")
                prepared = engine.prepare_query(img, already_aligned=aligned)
            except Exception as exc:
                self._ui_queue.put(("error", f"识别失败: {exc}"))
                return
            finally:
                img = None
            try:
                result = engine.recognize_prepared(
                    prepared, mode=mode, face_index=0
                )
                self._ui_queue.put(
                    ("result", (prepared, result, source))
                )
            except Exception as exc:
                self._ui_queue.put(("error", f"识别失败: {exc}"))

        self._enqueue_task(task)

    def _submit_path(self, path: str | Path, source: str) -> None:
        """提交本地图片路径到后台工作线程识别。"""
        if not self._can_submit():
            return
        engine = self._engine
        assert engine is not None
        mode = self._mode
        aligned = bool(self._aligned_var.get())
        path_str = str(path)
        self._set_status(f"正在读取并识图: {Path(path_str).name}", kind="info")

        def task() -> None:
            try:
                img = imread_unicode(Path(path_str))
                prepared = engine.prepare_query(
                    img, already_aligned=aligned
                )
                del img  # 立即释放原片整帧引用
                result = engine.recognize_prepared(
                    prepared, mode=mode, face_index=0
                )
                self._ui_queue.put(("result", (prepared, result, source)))
            except Exception as exc:
                self._ui_queue.put(("error", f"识别失败: {exc}"))

        self._enqueue_task(task)

    def _dispatch_prepared(
        self,
        prepared: PreparedQuery,
        face_index: int,
        source: str,
    ) -> None:
        """对已缓存的安全 PreparedQuery 重新识图（切换人脸 / 切换档位）。"""
        if not self._can_submit():
            return
        engine = self._engine
        assert engine is not None
        mode = self._mode
        idx = int(face_index)

        def task() -> None:
            try:
                result = engine.recognize_prepared(
                    prepared, mode=mode, face_index=idx
                )
                self._ui_queue.put(("result", (prepared, result, source)))
            except Exception as exc:
                self._ui_queue.put(("error", f"识别失败: {exc}"))

        self._enqueue_task(task)

    # ------------------------------------------------------------------
    # 结果展示
    # ------------------------------------------------------------------

    def _handle_result(
        self,
        prepared: PreparedQuery,
        result: RecognitionResult,
        source: str,
    ) -> None:
        """在 UI 线程更新结果：预览、横幅、指标、耗时与 Top-5 卡片。"""
        self._prepared = prepared
        self._current_face_idx = (
            result.selected_face_idx if result.selected_face_idx >= 0 else 0
        )
        self._last_result = result
        self._last_recognize_time = datetime.now().strftime("%H:%M:%S")

        # 左上预览：只显示 256×256 纯人头；无人脸时只显示文字提示
        if result.query_head_bgr is not None and not result.error:
            self._show_head_preview(result.query_head_bgr)
        else:
            self._show_no_face_preview()

        self._update_face_switch_ui()
        self._set_banner(result.tier, result)

        # 指标明细
        joint_text = f"{result.joint_score:.4f}"
        tier_color = {
            "green": COLORS["green"],
            "yellow": COLORS["yellow"],
            "red": COLORS["red"],
        }.get(result.tier, COLORS["text"])
        self.metric_joint_label.configure(text=joint_text, fg=tier_color)
        self.metric_top1_label.configure(
            text=(
                "--"
                if not result.candidates
                else f"{result.top1_sim:.4f} ({result.top1_sim * 100:.1f}%)"
            )
        )
        self.metric_margin_label.configure(
            text="--" if not result.candidates else f"{result.margin:.4f}"
        )
        mode_name = "三模满配" if result.mode == "ensemble" else "单模极速"
        self.metric_threshold_label.configure(
            text=(
                f"阈值[{mode_name}]: 绿≥{result.green_tau:.4f} / "
                f"黄≥{result.yellow_tau:.4f}"
            )
        )

        # 耗时明细：特征+检索 < 50 ms 醒目标绿
        if result.error and result.num_faces_detected == 0:
            self.timing_embed_label.configure(
                text="特征+检索 --.- ms", fg=COLORS["muted"]
            )
        else:
            if result.embed_ms < 50.0:
                self.timing_embed_label.configure(
                    text=f"特征+检索 {result.embed_ms:.1f} ms ⚡",
                    fg=COLORS["green"],
                )
            else:
                self.timing_embed_label.configure(
                    text=f"特征+检索 {result.embed_ms:.1f} ms",
                    fg=COLORS["yellow"],
                )
        self.timing_det_label.configure(
            text=f"检脸 {result.det_ms:.1f} ms",
            fg=COLORS["muted"],
        )
        self.time_label.configure(text=f"最近识别: {self._last_recognize_time}")

        # 复制按钮状态
        copy_state = "normal" if result.candidates else "disabled"
        self._btn_copy_jp.configure(state=copy_state)
        self._btn_copy_cn.configure(state=copy_state)

        # Top-5 卡片
        self._update_cards(result)

        # 状态提示
        if result.error:
            self._set_status(result.error, kind="warn")
        else:
            top_name = ""
            if result.candidates:
                c0 = result.candidates[0]
                top_name = c0.name_zh or c0.name_jp or c0.folder
            extra = f" · {result.note}" if result.note else ""
            self._set_status(
                f"{result.tier.upper()} · {top_name} · S={result.joint_score:.4f}{extra}",
                kind={
                    "green": "ok",
                    "yellow": "warn",
                    "red": "error",
                }.get(result.tier, "info"),
            )

        # 剪贴板新截图在后台时轻轻提醒
        if source == "clipboard":
            self._maybe_raise_window()

    def _show_head_preview(self, head_bgr: np.ndarray) -> None:
        """在 260×260 画布中心显示 256×256 纯人头安全预览。"""
        try:
            img = head_bgr
            if img.shape[:2] != (PREVIEW_SIZE, PREVIEW_SIZE):
                img = cv2.resize(
                    img,
                    (PREVIEW_SIZE, PREVIEW_SIZE),
                    interpolation=cv2.INTER_AREA,
                )
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = self._PIL_Image.fromarray(np.ascontiguousarray(rgb))
            photo = self._PIL_ImageTk.PhotoImage(pil)
            self._preview_photo = photo
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(130, 130, image=photo, anchor="center")
        except Exception:
            self._show_no_face_preview()

    def _show_no_face_preview(self) -> None:
        """未检测到人脸时只展示文字提示，绝不回显原图。"""
        self._preview_photo = None
        self.preview_canvas.delete("all")
        self.preview_canvas.create_text(
            130,
            130,
            text=PRIVACY_NO_FACE_HINT,
            fill=COLORS["muted"],
            font=self._fonts["small"],
            width=220,
            justify="center",
        )

    def _set_banner(self, tier: str | None, result: RecognitionResult | None) -> None:
        """更新三段式拒识横幅。"""
        if tier == "green":
            text = "✅ 高置信锁定"
            color = COLORS["green"]
            bg = COLORS["green_bg"]
        elif tier == "yellow":
            text = "⚠️ 疑似候选 · 建议人工核对"
            color = COLORS["yellow"]
            bg = COLORS["yellow_bg"]
        elif tier == "red":
            text = "🚫 查无此人 / 未知路人"
            color = COLORS["red"]
            bg = COLORS["red_bg"]
        else:
            text = "等待识图…"
            color = COLORS["muted"]
            bg = COLORS["card"]
        self.banner_frame.configure(bg=bg, highlightbackground=color)
        self.banner_label.configure(text=text, fg=color, bg=bg)

    def _update_face_switch_ui(self) -> None:
        """根据当前 PreparedQuery 的人脸数显示/隐藏切换按钮。"""
        num_faces = len(self._prepared.faces) if self._prepared is not None else 0
        if num_faces > 1:
            idx = max(0, min(self._current_face_idx, num_faces - 1))
            self._btn_face_prev.pack(side="left", padx=(0, 6))
            self._btn_face_next.configure(
                text=f"切换人脸 ({idx + 1}/{num_faces})"
            )
            self._btn_face_next.pack(side="left")
        else:
            self._btn_face_prev.pack_forget()
            self._btn_face_next.pack_forget()

    def _on_face_prev(self) -> None:
        """切换到上一张检出人脸重新识图。"""
        if self._prepared is None or len(self._prepared.faces) <= 1:
            return
        num = len(self._prepared.faces)
        new_idx = (self._current_face_idx - 1) % num
        self._current_face_idx = new_idx
        self._update_face_switch_ui()
        self._set_status(f"切换人脸 {new_idx + 1}/{num} 重新识图…", kind="info")
        self._dispatch_prepared(self._prepared, new_idx, "switch")

    def _on_face_next(self) -> None:
        """切换到下一张检出人脸重新识图。"""
        if self._prepared is None or len(self._prepared.faces) <= 1:
            return
        num = len(self._prepared.faces)
        new_idx = (self._current_face_idx + 1) % num
        self._current_face_idx = new_idx
        self._update_face_switch_ui()
        self._set_status(f"切换人脸 {new_idx + 1}/{num} 重新识图…", kind="info")
        self._dispatch_prepared(self._prepared, new_idx, "switch")

    def _load_card_photo(self, path: str | None) -> Any:
        """加载候选老师 96×96 纯人头预览（带缓存）；失败返回 None。"""
        if not path:
            return None
        try:
            if not Path(path).is_file():
                return None
            cached = self._photo_cache.get(path)
            if cached is not None:
                return cached
            img = imread_unicode(Path(path))
            img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = self._PIL_Image.fromarray(np.ascontiguousarray(rgb))
            photo = self._PIL_ImageTk.PhotoImage(pil)
            # 限制缓存规模，避免长时间使用累积过多小图
            if len(self._photo_cache) > 128:
                self._photo_cache.clear()
            self._photo_cache[path] = photo
            return photo
        except Exception:
            return None

    def _update_cards(self, result: RecognitionResult) -> None:
        """刷新右侧 5 张候选卡片。"""
        self._card_candidates = list(result.candidates[:5])
        for i, widgets in enumerate(self._card_widgets):
            if i < len(self._card_candidates):
                c = self._card_candidates[i]
                rank = i + 1
                widgets["rank"].configure(
                    text=f"#{rank}",
                    fg=COLORS["accent"] if rank == 1 else COLORS["muted"],
                )
                zh_text = c.name_zh or c.name_jp or c.folder
                widgets["name_zh"].configure(
                    text=_truncate_text(zh_text, 20)
                )
                jp_text = c.name_jp if c.name_zh else ""
                widgets["name_jp"].configure(
                    text=_truncate_text(jp_text, 24) if jp_text else ""
                )
                alias_parts: list[str] = []
                if c.aliases:
                    alias_parts.append(f"别名: {c.aliases}")
                if c.kana:
                    alias_parts.append(f"假名: {c.kana}")
                widgets["aliases"].configure(
                    text=_truncate_text(
                        " / ".join(alias_parts) if alias_parts else "别名/假名: —",
                        34,
                    )
                )
                widgets["sim"].configure(
                    text=(
                        f"底库图数: {c.image_count}  ·  "
                        f"余弦相似度: {c.sim * 100:.1f}%"
                    )
                )
                photo = self._load_card_photo(c.preview_head_path)
                widgets["avatar_photo"] = photo
                avatar = widgets["avatar"]
                avatar.delete("all")
                if photo is not None:
                    avatar.create_image(48, 48, image=photo, anchor="center")
                else:
                    avatar.create_text(
                        48,
                        48,
                        text="?",
                        fill=COLORS["muted"],
                        font=self._fonts["body"],
                    )
                ratio = max(0.0, min(1.0, float(c.sim)))
                width = int(widgets["progress_width"] * ratio)
                widgets["progress"].coords(
                    widgets["progress_rect"], 0, 0, width, 8
                )
                widgets["progress"].itemconfigure(
                    widgets["progress_rect"],
                    fill=COLORS["green"] if rank == 1 else COLORS["accent"],
                )
                widgets["card"].configure(
                    highlightbackground=(
                        COLORS["accent"] if rank == 1 else COLORS["border"]
                    )
                )
            else:
                widgets["rank"].configure(text=f"#{i + 1}", fg=COLORS["muted"])
                widgets["name_zh"].configure(text="—")
                widgets["name_jp"].configure(text="")
                widgets["aliases"].configure(text="")
                widgets["sim"].configure(text="底库图数: --  ·  余弦相似度: --.-%")
                widgets["avatar_photo"] = None
                avatar = widgets["avatar"]
                avatar.delete("all")
                avatar.create_text(
                    48,
                    48,
                    text="—",
                    fill=COLORS["muted"],
                    font=self._fonts["body"],
                )
                widgets["progress"].coords(
                    widgets["progress_rect"], 0, 0, 0, 8
                )
                widgets["card"].configure(highlightbackground=COLORS["border"])

    # ------------------------------------------------------------------
    # 复制 / 打开纯人头目录
    # ------------------------------------------------------------------

    def _copy_to_clipboard(self, text: str, hint: str = "") -> None:
        """写入系统剪贴板并提示。"""
        if not text:
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.root.update_idletasks()
            self._set_status(hint or f"已复制: {text}", kind="ok")
        except Exception as exc:
            self._set_status(f"复制失败: {exc}", kind="error")

    def _copy_top1(self, jp: bool) -> None:
        """复制 Top-1 老师的日文名 / 中文名。"""
        if self._last_result is None or not self._last_result.candidates:
            self._set_status("暂无 Top-1 结果可复制", kind="warn")
            return
        c = self._last_result.candidates[0]
        text = (c.name_jp if jp else c.name_zh) or c.name_jp or c.name_zh or c.folder
        self._copy_to_clipboard(text, hint=f"已复制 Top-1: {text}")

    def _copy_candidate(self, idx: int) -> None:
        """点击候选卡片复制该老师姓名。"""
        if idx < 0 or idx >= len(self._card_candidates):
            return
        c = self._card_candidates[idx]
        name = c.name_zh or c.name_jp or c.folder
        self._copy_to_clipboard(name, hint=f"已复制候选 #{idx + 1}: {name}")

    def _open_heads_folder(self, idx: int) -> None:
        """打开该老师对应的纯人头目录（仅允许 data/raw_faces_clean/_heads/<folder>）。"""
        if idx < 0 or idx >= len(self._card_candidates):
            return
        c = self._card_candidates[idx]
        folder_dir = HEADS_ROOT / c.folder
        try:
            heads_root_resolved = HEADS_ROOT.resolve()
            resolved = folder_dir.resolve()
            # 二次确认目标严格位于 _heads 目录内，绝不打开原片或完整净图目录
            if (
                resolved != heads_root_resolved
                and heads_root_resolved not in resolved.parents
            ):
                self._set_status("拒绝打开非纯人头目录", kind="error")
                return
        except Exception:
            self._set_status("无法解析纯人头目录路径", kind="error")
            return
        if not resolved.is_dir():
            self._set_status(
                f"该老师暂无纯人头目录: {c.folder}", kind="warn"
            )
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(resolved))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                import subprocess

                subprocess.Popen(["open", str(resolved)])
            else:
                import subprocess

                subprocess.Popen(["xdg-open", str(resolved)])
            self._set_status(f"已打开纯人头目录: {c.folder}", kind="info")
        except Exception as exc:
            self._set_status(f"打开目录失败: {exc}", kind="error")

    # ------------------------------------------------------------------
    # 顶栏按钮 / 快捷键 / 打开图片
    # ------------------------------------------------------------------

    def _on_paste_click(self) -> None:
        """点击“粘贴识图”按钮。"""
        self._check_clipboard_once(manual=True)

    def _on_ctrl_v(self, _event: Any = None) -> str:
        """Ctrl+V 手动立即粘贴识图。"""
        self._check_clipboard_once(manual=True)
        return "break"

    def _on_open_image(self) -> None:
        """打开本地图片文件并识图。"""
        if not self._can_submit():
            return
        from tkinter import filedialog

        try:
            path = filedialog.askopenfilename(
                title="选择要识别的图片",
                filetypes=[
                    ("图片文件", "*.jpg *.jpeg *.png *.webp *.bmp"),
                    ("所有文件", "*.*"),
                ],
            )
        except Exception as exc:
            self._set_status(f"打开文件对话框失败: {exc}", kind="error")
            return
        if path:
            self._submit_path(path, source="open")

    def _on_refresh_gallery(self) -> None:
        """点击“刷新底库”热重载 FAISS 与 gallery_meta.json。"""
        if not self._load_models and self._engine is None:
            self._set_status("当前以 --no-load-models 启动，无法刷新底库", kind="warn")
            return
        if not self._engine_ready or self._engine is None:
            self._set_status("引擎尚未就绪，无法刷新底库", kind="warn")
            return
        engine = self._engine
        self._set_status("正在热重载底库（FAISS + gallery_meta.json）…", kind="info")

        def task() -> None:
            try:
                summary = engine.reload_gallery(force_models=False)
                self._ui_queue.put(("reload_done", summary))
            except Exception as exc:
                self._ui_queue.put(("error", f"刷新底库失败: {exc}"))

        self._enqueue_task(task)

    # ------------------------------------------------------------------
    # 剪贴板监听
    # ------------------------------------------------------------------

    def _record_initial_clipboard(self) -> None:
        """记录当前剪贴板内容哈希基线，避免启动前残留截图被误触发。"""
        try:
            _, signature = self._inspect_clipboard()
            self._last_clip_hash = signature[0] if signature is not None else None
            self._clip_available = True
        except Exception:
            self._last_clip_hash = None
            self._clip_available = False

    def _inspect_clipboard(self) -> tuple[Any, tuple[str, str, Any] | None]:
        """轻量读取剪贴板并计算内容哈希（不在此处转换完整大图）。"""
        try:
            clip = self._PIL_ImageGrab.grabclipboard()
        except Exception:
            return None, None
        if clip is None:
            return None, None
        if isinstance(clip, list):
            paths: list[str] = []
            for raw in clip:
                try:
                    p = Path(str(raw))
                except Exception:
                    continue
                if p.suffix.lower() in IMAGE_EXTS and p.is_file():
                    paths.append(str(p))
            if not paths:
                return None, None
            first = Path(paths[0])
            try:
                stat = first.stat()
                sig = f"{first.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
            except OSError:
                sig = str(first)
            digest = hashlib.md5(sig.encode("utf-8", errors="ignore")).hexdigest()
            return clip, (digest, "path", paths[0])
        if hasattr(clip, "convert") and hasattr(clip, "size"):
            try:
                thumb = clip.convert("RGB").resize((64, 64))
                digest = hashlib.md5(
                    thumb.tobytes() + str(clip.size).encode("ascii")
                ).hexdigest()
            except Exception:
                return None, None
            return clip, (digest, "image", None)
        return None, None

    def _schedule_clipboard_poll(self, delay_ms: int = 400) -> None:
        """安排下一次剪贴板轻量轮询。"""
        if self._closing or not self._clip_enabled_var.get():
            return
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except Exception:
                pass
        self._poll_after_id = self.root.after(delay_ms, self._poll_clipboard)

    def _poll_clipboard(self) -> None:
        """定时器回调：每 400 ms 轻量检测剪贴板新图片。"""
        self._poll_after_id = None
        if self._closing:
            return
        try:
            if self._clip_enabled_var.get():
                self._check_clipboard_once(manual=False)
        except Exception:
            pass
        finally:
            if not self._closing and self._clip_enabled_var.get():
                self._poll_after_id = self.root.after(400, self._poll_clipboard)

    def _check_clipboard_once(self, manual: bool = False) -> None:
        """检测一次剪贴板；manual=True 时忽略哈希去重（用于 Ctrl+V / 按钮）。"""
        if self._closing:
            return
        try:
            clip, signature = self._inspect_clipboard()
        except Exception as exc:
            if manual:
                self._set_status(f"读取剪贴板失败: {exc}", kind="error")
            return
        if clip is None or signature is None:
            if manual:
                self._set_status(
                    "剪贴板中没有图片（可用 Win+Shift+S 截图或复制图片文件）",
                    kind="warn",
                )
            return
        digest, kind, path_value = signature
        if not manual and digest == self._last_clip_hash:
            return
        self._last_clip_hash = digest
        if kind == "path":
            self._submit_path(path_value, source="clipboard")
            return
        if kind == "image":
            if not self._can_submit():
                return
            try:
                rgb = np.asarray(clip.convert("RGB"), dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            except Exception as exc:
                self._set_status(f"转换剪贴板图片失败: {exc}", kind="error")
                return
            self._submit_image_bgr(bgr, source="clipboard")

    def _maybe_raise_window(self) -> None:
        """新剪贴板截图完成且窗口在后台时，轻轻 deiconify + lift 提醒。"""
        if self._closing:
            return
        try:
            is_iconic = self.root.state() == "iconic"
            focus = None
            try:
                focus = self.root.focus_displayof()
            except Exception:
                focus = None
            is_background = is_iconic or focus is None
            if not is_background:
                return
            if is_iconic:
                self.root.deiconify()
            self.root.lift()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 原生 Windows 拖拽（ctypes 子类化窗口过程，零第三方依赖）
    # ------------------------------------------------------------------

    def _setup_drag_drop(self) -> None:
        """注册 Windows 原生拖拽；非 Windows 或任何异常时静默优雅降级。"""
        if sys.platform != "win32":
            print("[拖拽] 非 Windows 平台，已跳过原生拖拽支持")
            return
        try:
            from ctypes import wintypes

            self._wintypes = wintypes
            self.root.update_idletasks()
            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32
            self._user32 = user32
            self._shell32 = shell32

            # 获取顶层包装窗口 HWND（Tk toplevel 的父窗口才是接收 WM_DROPFILES 的窗口）
            user32.GetParent.argtypes = [wintypes.HWND]
            user32.GetParent.restype = wintypes.HWND
            raw_hwnd = int(self.root.winfo_id())
            parent_hwnd = user32.GetParent(wintypes.HWND(raw_hwnd))
            hwnd = int(parent_hwnd) if parent_hwnd else raw_hwnd
            self._drag_hwnd = hwnd

            shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
            shell32.DragAcceptFiles.restype = None
            shell32.DragQueryFileW.argtypes = [
                wintypes.HANDLE,
                wintypes.UINT,
                wintypes.LPWSTR,
                wintypes.UINT,
            ]
            shell32.DragQueryFileW.restype = wintypes.UINT
            shell32.DragFinish.argtypes = [wintypes.HANDLE]
            shell32.DragFinish.restype = None

            user32.CallWindowProcW.argtypes = [
                ctypes.c_void_p,
                wintypes.HWND,
                wintypes.UINT,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            ]
            user32.CallWindowProcW.restype = ctypes.c_ssize_t
            user32.DefWindowProcW.argtypes = [
                wintypes.HWND,
                wintypes.UINT,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            ]
            user32.DefWindowProcW.restype = ctypes.c_ssize_t

            # 64 位使用 SetWindowLongPtrW，32 位回退 SetWindowLongW
            if hasattr(user32, "SetWindowLongPtrW"):
                set_long = user32.SetWindowLongPtrW
                set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                set_long.restype = ctypes.c_void_p
                self._set_long_is_ptr = True
            else:
                set_long = user32.SetWindowLongW
                set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
                set_long.restype = ctypes.c_long
                self._set_long_is_ptr = False
            self._set_long_func = set_long

            # LREDSULT CALLBACK WndProc(HWND, UINT, WPARAM, LPARAM)
            wndproc_type = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            )
            WM_DESTROY = 0x0002
            WM_DROPFILES = 0x0233
            GWLP_WNDPROC = -4

            def _wndproc(
                hwnd_val: int,
                msg: int,
                wparam: int,
                lparam: int,
            ) -> int:
                """子类化窗口过程：捕获 WM_DROPFILES 并安全转发其余消息。"""
                prev_proc = int(getattr(self, "_prev_wndproc", 0) or 0)
                try:
                    if msg == WM_DROPFILES:
                        hdrop = wparam
                        paths: list[str] = []
                        try:
                            if hdrop:
                                count = int(
                                    shell32.DragQueryFileW(
                                        ctypes.c_void_p(hdrop), 0xFFFFFFFF, None, 0
                                    )
                                )
                                for i in range(max(0, count)):
                                    length = int(
                                        shell32.DragQueryFileW(
                                            ctypes.c_void_p(hdrop), i, None, 0
                                        )
                                    )
                                    if length <= 0:
                                        continue
                                    buf = ctypes.create_unicode_buffer(length + 1)
                                    shell32.DragQueryFileW(
                                        ctypes.c_void_p(hdrop),
                                        i,
                                        ctypes.cast(buf, wintypes.LPWSTR),
                                        length + 1,
                                    )
                                    if buf.value:
                                        paths.append(buf.value)
                        finally:
                            if hdrop:
                                try:
                                    shell32.DragFinish(ctypes.c_void_p(hdrop))
                                except Exception:
                                    pass
                        if paths and not self._closing:
                            try:
                                self.root.after(
                                    0,
                                    lambda p=list(paths): self._handle_dropped_paths(p),
                                )
                            except Exception:
                                pass
                        return 0
                    if msg == WM_DESTROY:
                        try:
                            self._restore_wndproc()
                        except Exception:
                            pass
                    if prev_proc:
                        return int(
                            user32.CallWindowProcW(
                                ctypes.c_void_p(prev_proc),
                                wintypes.HWND(hwnd_val),
                                wintypes.UINT(msg),
                                ctypes.c_size_t(wparam),
                                ctypes.c_ssize_t(lparam),
                            )
                        )
                    return int(
                        user32.DefWindowProcW(
                            wintypes.HWND(hwnd_val),
                            wintypes.UINT(msg),
                            ctypes.c_size_t(wparam),
                            ctypes.c_ssize_t(lparam),
                        )
                    )
                except Exception:
                    try:
                        if prev_proc:
                            return int(
                                user32.CallWindowProcW(
                                    ctypes.c_void_p(prev_proc),
                                    wintypes.HWND(hwnd_val),
                                    wintypes.UINT(msg),
                                    ctypes.c_size_t(wparam),
                                    ctypes.c_ssize_t(lparam),
                                )
                            )
                    except Exception:
                        pass
                    return 0

            # 必须持有 WNDPROC 实例引用，防止 Python GC 回收回调导致崩溃
            self._wndproc_ref = wndproc_type(_wndproc)
            new_proc_ptr = ctypes.cast(
                self._wndproc_ref, ctypes.c_void_p
            ).value
            if not new_proc_ptr:
                raise RuntimeError("无法获取 WNDPROC 地址")
            if self._set_long_is_ptr:
                old_ptr = set_long(
                    wintypes.HWND(hwnd),
                    GWLP_WNDPROC,
                    ctypes.c_void_p(new_proc_ptr),
                )
            else:
                old_ptr = set_long(
                    wintypes.HWND(hwnd),
                    GWLP_WNDPROC,
                    ctypes.c_long(new_proc_ptr),
                )
            self._prev_wndproc = int(old_ptr) if old_ptr else 0
            # 子类化成功后立刻标记已注册，便于异常路径也能恢复原窗口过程
            self._drag_registered = True
            shell32.DragAcceptFiles(wintypes.HWND(hwnd), True)
        except Exception as exc:
            # 失败不影响“打开图片 / 剪贴板 / Ctrl+V”
            print(f"[拖拽] 原生拖拽初始化失败，已优雅降级: {exc}")
            try:
                self._restore_wndproc()
            except Exception:
                pass
            self._drag_registered = False
            self._drag_hwnd = None
            self._prev_wndproc = 0
            self._wndproc_ref = None

    def _restore_wndproc(self) -> None:
        """恢复原始窗口过程并注销拖拽（幂等，可在 WM_DESTROY / on_close 调用）。"""
        if not self._drag_registered or self._drag_hwnd is None:
            return
        hwnd = self._drag_hwnd
        try:
            if self._shell32 is not None and self._wintypes is not None:
                self._shell32.DragAcceptFiles(
                    self._wintypes.HWND(hwnd), False
                )
        except Exception:
            pass
        try:
            if self._set_long_func is not None and self._wintypes is not None:
                prev = int(self._prev_wndproc or 0)
                if self._set_long_is_ptr:
                    self._set_long_func(
                        self._wintypes.HWND(hwnd),
                        -4,
                        ctypes.c_void_p(prev),
                    )
                else:
                    self._set_long_func(
                        self._wintypes.HWND(hwnd),
                        -4,
                        ctypes.c_long(prev),
                    )
        except Exception as exc:
            print(f"[拖拽] 恢复窗口过程失败: {exc}")
        self._drag_registered = False
        self._prev_wndproc = 0
        self._drag_hwnd = None

    def _handle_dropped_paths(self, paths: list[str]) -> None:
        """处理拖入的文件列表，只取第一个受支持的图片文件识图。"""
        if self._closing:
            return
        image_paths: list[str] = []
        for item in paths:
            try:
                p = Path(item)
            except Exception:
                continue
            if p.suffix.lower() in IMAGE_EXTS and p.is_file():
                image_paths.append(str(p))
        if not image_paths:
            self._set_status("拖入的文件不是支持的图片格式", kind="warn")
            return
        self._submit_path(image_paths[0], source="drop")

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def run(self) -> None:
        """启动 tkinter 主循环。"""
        self.root.mainloop()

    def on_close(self) -> None:
        """安全关闭：取消定时器、恢复窗口过程并销毁 Tk。"""
        if self._closing:
            return
        self._closing = True
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None
        if self._ui_after_id is not None:
            try:
                self.root.after_cancel(self._ui_after_id)
            except Exception:
                pass
            self._ui_after_id = None
        try:
            self._restore_wndproc()
        except Exception:
            pass
        try:
            self._task_queue.put_nowait(None)
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass
        # 恢复后再释放回调引用
        self._wndproc_ref = None


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def _configure_stdio_utf8() -> None:
    """尽量将标准输出/错误流切换为 UTF-8，避免 Windows 控制台输出日文姓名失败。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="Kagami4Actress Phase 5 桌面端识图神器（tkinter 暗色 GUI + CLI 自检）"
    )
    parser.add_argument(
        "--mode",
        choices=("ensemble", "single"),
        default="ensemble",
        help="引擎档位：ensemble=三模满配（默认），single=单模极速 05a",
    )
    parser.add_argument(
        "--self-test",
        metavar="IMAGE_PATH",
        default=None,
        help="不启动 GUI，加载引擎识别指定图片并输出 JSON 摘要后退出",
    )
    parser.add_argument(
        "--already-aligned",
        action="store_true",
        help="配合 --self-test：输入已是 112×112 对齐纯人脸",
    )
    parser.add_argument(
        "--smoke-gui",
        action="store_true",
        help="构建完整 GUI 并在 1.5 秒后自动安全关闭（验证无 tkinter/Win32 钩子崩溃）",
    )
    parser.add_argument(
        "--no-load-models",
        action="store_true",
        help="GUI / smoke 模式下跳过后台模型加载",
    )
    parser.add_argument(
        "--no-clipboard",
        action="store_true",
        help="禁用默认开启的剪贴板监听",
    )
    return parser


def run_self_test(
    image_path: str,
    mode: str,
    already_aligned: bool,
) -> int:
    """无界面自检：加载引擎并识别指定图片，打印 JSON 摘要。"""
    import contextlib

    try:
        path = Path(image_path)
        if not path.is_file():
            print(f"[self-test] 图片不存在: {path}", file=sys.stderr)
            return 1
        # 将引擎/insightface 可能的加载日志导向 stderr，确保 stdout 只有纯净 JSON
        with contextlib.redirect_stdout(sys.stderr):
            engine = KagamiEngine()
            print(
                f"[self-test] 引擎就绪: {engine.mode_status} | "
                f"后端={engine.provider_name} | 底库={engine.teacher_count} 位 / "
                f"{engine.vector_count} 向量",
                file=sys.stderr,
            )
            result = engine.recognize_path(
                path,
                mode=mode,
                already_aligned=bool(already_aligned),
                face_index=0,
            )
        summary = summarize_result(result)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(f"[self-test] 失败: {exc}", file=sys.stderr)
        return 1


def run_gui(
    mode: str,
    clipboard_enabled: bool,
    load_models: bool,
    smoke_gui: bool,
) -> int:
    """启动桌面 GUI 或冒烟验证。"""
    app = DesktopApp(
        mode=mode,
        clipboard_enabled=clipboard_enabled,
        load_models=load_models,
        smoke_gui=smoke_gui,
    )
    if smoke_gui:
        print("[smoke-gui] GUI 控件树构建完成，将在 1.5 秒后自动安全关闭")
    app.run()
    if smoke_gui:
        print("[smoke-gui] OK: GUI 已安全关闭，无 tkinter / Win32 拖拽钩子崩溃")
    return 0


def main(argv: list[str] | None = None) -> int:
    """程序主入口。"""
    _configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test(
            image_path=args.self_test,
            mode=args.mode,
            already_aligned=bool(args.already_aligned),
        )

    try:
        return run_gui(
            mode=args.mode,
            clipboard_enabled=not bool(args.no_clipboard),
            load_models=not bool(args.no_load_models),
            smoke_gui=bool(args.smoke_gui),
        )
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(f"[gui] 启动失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
