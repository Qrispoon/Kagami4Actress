"""Kagami4Actress Qt 6 (PySide6) 高颜值桌面端识图神器。

设计要点：
- 仅使用 PySide6-Essentials（QtCore / QtGui / QtWidgets），不依赖 WebEngine、Charts、QML
  或 qfluentwidgets；
- 复用同目录 ``desktop_tool`` 的纯后端对象：``KagamiEngine``、``RecognitionResult``、
  ``CandidateInfo``、``PreparedQuery``、``COLORS``、``imread_unicode`` 与底库路径常量，
  绝不复制推理逻辑，也不触发 ``desktop_tool`` 的 tkinter 界面代码；
- 导入顺序铁律：先 ``import desktop_tool``（其内部已完成 CUDA DLL 目录注册并提前
  ``import torch``），再导入 PySide6，避免 ONNXRuntime-GPU 与 Qt 的 DLL 冲突；
- 现代暗色旗舰质感（Linear / Raycast / Discord Dark 层次感 + 樱粉微光点缀）：
  自绘圆角卡片、纯人头安全预览、三段判定横幅、阈值标尺、Top-5 候选卡片、流光进度条、
  底部浮动 Toast 与 Windows 10/11 深色标题栏；
- 线程安全：引擎初始化（3 套 ONNX + FAISS + SCRFD）、每次识图、底库热重载全部在后台
  单工作线程串行执行，通过 Qt Signal 回到主线程刷新 UI；请求序列号自动丢弃过期结果；
- 零轮询剪贴板监听：``QApplication.clipboard().dataChanged`` 信号 + 120ms 短防抖；
- 防社死隐私红线：界面只展示 256×256 纯人头安全裁切与 ``_heads`` 纯人头头像，无脸时
  只显示拦截提示，任何“打开目录”入口都只允许打开 ``data/raw_faces_clean/_heads/<folder>``。

CLI 用法::

    .\\.venv\\python.exe app\\desktop_qt.py
    .\\.venv\\python.exe app\\desktop_qt.py --mode single
    .\\.venv\\python.exe app\\desktop_qt.py --self-test-image path\\to\\face.png --screenshot out.png
    .\\.venv\\python.exe app\\desktop_qt.py --smoke-gui --no-load-models
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import threading
import traceback
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# 路径与导入顺序铁律：先导入 desktop_tool（完成 CUDA DLL 顺序注册），再导入 PySide6
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import desktop_tool  # noqa: E402

from desktop_tool import (  # noqa: E402
    COLORS,
    DEFAULT_ENSEMBLE_CAL,
    DEFAULT_SINGLE_CAL,
    HEADS_ROOT,
    IMAGE_EXTS,
    CandidateInfo,
    KagamiEngine,
    PreparedQuery,
    RecognitionResult,
    imread_unicode,
)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from PySide6.QtCore import (  # noqa: E402
    QEasingCurve,
    QEvent,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (  # noqa: E402
    QBrush,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QEnterEvent,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QKeySequence,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
    QRadialGradient,
    QResizeEvent,
    QShortcut,
    QShowEvent,
)
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# 配色与字体系统（现代旗舰暗色质感 · 樱粉微光点缀）
# ---------------------------------------------------------------------------

APP_NAME = "Kagami4Actress"
APP_VERSION = "v1.0"
WINDOW_TITLE = "Kagami4Actress · 识图神器"

BG = "#0b0d14"            # 主背景
BAR_BG = "#0f121b"        # 顶栏 / 底栏
BAR_LINE = "#1f2536"      # 顶栏 / 底栏 1px 分隔线
CARD = "#141824"          # 卡片背景
CARD_HOVER = "#191f2f"    # 卡片悬停背景
CARD_DEEP = "#10141f"     # 更深一层的胶囊底色
BORDER = "#232a3e"        # 卡片描边
BORDER_LIGHT = "#2e3852"
TEXT = "#f1f5f9"          # 主文字
TEXT_STRONG = "#f8fafc"   # 强标题文字
SUBTEXT = "#94a3b8"       # 次级文字
MUTED = "#64748b"         # 弱化文字

# 复用后端主题色板（确保与引擎判定语义一致）
ACCENT = str(COLORS.get("accent", "#ff7eb6"))
ACCENT_HOVER = "#ff97c5"
GREEN = str(COLORS.get("green", "#3ddc97"))
YELLOW = str(COLORS.get("yellow", "#f7b731"))
RED = str(COLORS.get("red", "#ff5d73"))
RADIUS_GRAD_START = "#6c8cff"
RADIUS_GRAD_END = "#a78bfa"

TIER_COLORS: dict[str, str] = {"green": GREEN, "yellow": YELLOW, "red": RED}

FONT_FAMILIES = [
    "Microsoft YaHei UI",
    "Segoe UI",
    "Yu Gothic UI",
    "Meiryo UI",
    "sans-serif",
]
MONO_FAMILIES = ["Consolas", "Cascadia Mono", "Segoe UI"]

ALIGN_LEFT_VCENTER = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
ALIGN_CENTER = int(Qt.AlignmentFlag.AlignCenter)
ALIGN_RIGHT_VCENTER = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

# 复制按钮统一样式（QSS 中 rgba 的 alpha 采用 0–255 整数，兼容所有 Qt 版本）
COPY_PRIMARY_QSS = (
    "QPushButton { background-color: rgba(255, 126, 182, 10%);"
    " border: 1px solid rgba(255, 126, 182, 55%); border-radius: 10px;"
    " color: #ffb8d6; font-size: 12px; font-weight: 600; padding: 0px 12px; outline: none; }"
    "QPushButton:hover { background-color: rgba(255, 126, 182, 18%);"
    " border-color: #ff97c5; color: #ffe0ee; }"
    "QPushButton:pressed { background-color: rgba(255, 126, 182, 25%); }"
    "QPushButton:disabled { background-color: #121622; border-color: #1f2638; color: #475569; }"
)
COPY_SOFT_QSS = (
    "QPushButton { background-color: #141824; border: 1px solid #2a3450; border-radius: 10px;"
    " color: #cbd5e1; font-size: 12px; font-weight: 600; padding: 0px 12px; outline: none; }"
    "QPushButton:hover { background-color: #191f2f; border-color: #3b4666; color: #f1f5f9; }"
    "QPushButton:pressed { background-color: #10141f; }"
    "QPushButton:disabled { background-color: #121622; border-color: #1f2638; color: #475569; }"
)


# ---------------------------------------------------------------------------
# 通用绘制 / 颜色 / 图像辅助函数
# ---------------------------------------------------------------------------


def qc(color: str | QColor, alpha: float = 1.0) -> QColor:
    """构造带透明度的 QColor（alpha 使用 0.0–1.0 浮点）。"""
    c = QColor(color) if isinstance(color, str) else QColor(color)
    c.setAlphaF(max(0.0, min(1.0, float(alpha))))
    return c


def mix(c1: str | QColor, c2: str | QColor, t: float) -> QColor:
    """按比例 t 在两种颜色之间线性插值。"""
    a = QColor(c1) if isinstance(c1, str) else c1
    b = QColor(c2) if isinstance(c2, str) else c2
    k = max(0.0, min(1.0, float(t)))
    return QColor(
        int(round(a.red() + (b.red() - a.red()) * k)),
        int(round(a.green() + (b.green() - a.green()) * k)),
        int(round(a.blue() + (b.blue() - a.blue()) * k)),
        int(round(a.alpha() + (b.alpha() - a.alpha()) * k)),
    )


def make_font(
    point_size: float,
    weight: QFont.Weight = QFont.Weight.Normal,
    mono: bool = False,
) -> QFont:
    """构建统一字体栈的 QFont（数字与英文短串可用等宽 Consolas）。"""
    font = QFont()
    font.setFamilies(MONO_FAMILIES if mono else FONT_FAMILIES)
    font.setPointSizeF(float(point_size))
    font.setWeight(weight)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def elide_text(text: str, font: QFont, width: float) -> str:
    """按指定字体与像素宽度进行右侧省略截断。"""
    metrics = QFontMetrics(font)
    return metrics.elidedText(str(text), Qt.TextElideMode.ElideRight, max(0, int(width)))


def rounded_path(rect: QRectF, radius: float) -> QPainterPath:
    """构造圆角矩形路径。"""
    path = QPainterPath()
    path.addRoundedRect(rect, float(radius), float(radius))
    return path


def bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    """将 OpenCV BGR ndarray 安全转换为 QPixmap（自动处理灰度 / BGRA 输入）。"""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        raise ValueError("无效的 BGR 图像")
    arr = bgr
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("不支持的图像通道数")
    rgb = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("图像尺寸为空")
    qimg = QImage(
        rgb.data,
        int(w),
        int(h),
        int(rgb.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()
    if qimg.isNull():
        raise ValueError("QImage 构造失败")
    return QPixmap.fromImage(qimg)


def qimage_to_bgr(image: QImage) -> np.ndarray:
    """将 QImage（任意常见格式）安全转换为连续 BGR ndarray。

    统一先转为 ``Format_RGBA8888``，再按 ``bytesPerLine`` 逐行切片，彻底避免
    RGB32 / ARGB32 / RGB888 等格式的 stride 对齐错位或花屏。
    """
    if image is None or not isinstance(image, QImage) or image.isNull():
        raise ValueError("无效的 QImage")
    img = image.convertToFormat(QImage.Format.Format_RGBA8888)
    w = int(img.width())
    h = int(img.height())
    if w <= 0 or h <= 0:
        raise ValueError("图像尺寸为空")
    bpl = int(img.bytesPerLine())
    if bpl < w * 4:
        raise ValueError("图像行跨距异常")
    raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=bpl * h)
    rows = raw.reshape(h, bpl)[:, : w * 4].reshape(h, w, 4)
    rgb = np.ascontiguousarray(rows[:, :, :3], dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(bgr, dtype=np.uint8)


def peek_library_counts() -> tuple[int, int] | None:
    """启动时轻量读取 gallery_meta.json 的底库规模，让顶栏胶囊秒显真实数量。"""
    try:
        meta_path = Path(desktop_tool.GALLERY_META_PATH)
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return None
        stats = meta.get("stats")
        if isinstance(stats, dict):
            teachers = int(stats.get("indexed_teachers", 0) or 0)
            vectors = int(stats.get("total_vectors", 0) or 0)
            if teachers > 0 and vectors > 0:
                return teachers, vectors
        raw_teachers = meta.get("teachers")
        raw_v2t = meta.get("vector_to_teacher")
        if isinstance(raw_teachers, list) and isinstance(raw_v2t, list):
            if raw_teachers and raw_v2t:
                return len(raw_teachers), len(raw_v2t)
    except Exception:
        return None
    return None


def paint_glyph(painter: QPainter, kind: str, color: QColor, box: QRectF) -> None:
    """在 16×16 逻辑坐标系中绘制极简矢量图标，并缩放到目标 box。"""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.translate(box.x(), box.y())
    sx = box.width() / 16.0
    sy = box.height() / 16.0
    painter.scale(sx, sy)
    pen = QPen(
        color,
        1.5,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if kind == "paste":
        painter.drawRoundedRect(QRectF(3.2, 3.4, 9.6, 10.4), 1.6, 1.6)
        painter.drawRoundedRect(QRectF(5.6, 1.9, 4.8, 2.8), 0.9, 0.9)
        painter.drawLine(QPointF(5.7, 8.1), QPointF(10.3, 8.1))
        painter.drawLine(QPointF(5.7, 10.8), QPointF(9.2, 10.8))
    elif kind == "folder":
        path = QPainterPath()
        path.moveTo(1.8, 4.6)
        path.lineTo(5.9, 4.6)
        path.lineTo(7.4, 6.1)
        path.lineTo(14.2, 6.1)
        path.lineTo(14.2, 12.9)
        path.lineTo(1.8, 12.9)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QPointF(4.6, 9.2), QPointF(11.4, 9.2))
    elif kind == "refresh":
        cx, cy, radius = 8.0, 8.0, 4.8
        start_deg, sweep_deg = 40.0, 285.0
        end_deg = start_deg + sweep_deg
        arc_rect = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)
        painter.drawArc(arc_rect, int(start_deg * 16), int(sweep_deg * 16))
        theta = math.radians(end_deg)
        ex = cx + radius * math.cos(theta)
        ey = cy - radius * math.sin(theta)
        tx = -math.sin(theta)
        ty = -math.cos(theta)
        nx = -ty
        ny = tx
        tip = QPointF(ex + tx * 3.0, ey + ty * 3.0)
        b1 = QPointF(ex - tx * 0.7 + nx * 2.1, ey - ty * 0.7 + ny * 2.1)
        b2 = QPointF(ex - tx * 0.7 - nx * 2.1, ey - ty * 0.7 - ny * 2.1)
        head = QPainterPath(tip)
        head.lineTo(b1)
        head.lineTo(b2)
        head.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPath(head)
    elif kind == "copy":
        painter.drawRoundedRect(QRectF(5.4, 5.2, 8.4, 8.8), 1.5, 1.5)
        painter.drawRoundedRect(QRectF(2.2, 2.0, 8.4, 8.8), 1.5, 1.5)
    elif kind == "face":
        painter.drawEllipse(QRectF(3.4, 2.2, 9.2, 9.2))
        arc = QPainterPath()
        arc.moveTo(2.6, 13.6)
        arc.cubicTo(3.4, 10.6, 12.6, 10.6, 13.4, 13.6)
        painter.drawPath(arc)
    painter.restore()


def make_glyph_icon(kind: str, color: str = "#cbd5e1", size: int = 16) -> QIcon:
    """用 QPainter 生成 2x 高清 QIcon（避免系统原生图标风格割裂）。"""
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    paint_glyph(painter, kind, QColor(color), QRectF(0.0, 0.0, float(size * scale), float(size * scale)))
    painter.end()
    pm.setDevicePixelRatio(float(scale))
    icon = QIcon()
    icon.addPixmap(pm)
    return icon


def paint_logo(painter: QPainter, x: float, y: float, size: float) -> None:
    """在 (x, y) 处绘制 34 逻辑像素基准的樱粉光环棱镜徽章。"""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.translate(x, y)
    scale = float(size) / 34.0
    painter.scale(scale, scale)
    # 外圈柔光底
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(qc(ACCENT, 0.16))
    painter.drawRoundedRect(QRectF(0.5, 0.5, 33.0, 33.0), 11.0, 11.0)
    body = QRectF(3.0, 3.0, 28.0, 28.0)
    grad = QLinearGradient(body.topLeft(), body.bottomRight())
    grad.setColorAt(0.0, QColor("#ff6fae"))
    grad.setColorAt(0.52, QColor("#ff8fbf"))
    grad.setColorAt(1.0, QColor("#a78bfa"))
    painter.setBrush(QBrush(grad))
    painter.setPen(QPen(qc("#ffffff", 0.35), 1.0))
    painter.drawRoundedRect(body, 9.0, 9.0)
    # 极简白色棱镜光点
    painter.setBrush(qc("#ffffff", 0.72))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QPointF(24.8, 9.2), 2.1, 2.1)
    # 白色 K 字标（居中）
    font = QFont()
    font.setFamilies(["Segoe UI", "Microsoft YaHei UI"])
    font.setPointSizeF(14.0)
    font.setWeight(QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QColor("#ffffff"))
    painter.drawText(body, Qt.AlignmentFlag.AlignCenter, "K")
    painter.restore()


def make_logo_icon() -> QIcon:
    """生成窗口 / 任务栏图标。"""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    paint_logo(painter, 0.0, 0.0, 64.0)
    painter.end()
    return QIcon(pm)


def make_dark_palette() -> QPalette:
    """应用级深色调色板，覆盖 Fusion 默认调色板与 Tooltip 配色。"""
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Base, QColor(BAR_BG))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(CARD))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(CARD))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Button, QColor(CARD))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#0b0d14"))
    return pal


# ---------------------------------------------------------------------------
# 后台工作线程与 Qt 信号桥（引擎加载 / 识图 / 热重载全部在后台串行执行）
# ---------------------------------------------------------------------------


class WorkerSignals(QObject):
    """后台线程 -> 主线程的 Qt 信号集合（AutoConnection 自动排队到主线程）。"""

    engine_ready = Signal(object)            # KagamiEngine
    engine_failed = Signal(str)              # 错误信息
    phase_changed = Signal(str)              # 加载阶段提示
    log_message = Signal(str)                # 后台日志 / 非致命异常
    result_ready = Signal(int, object, object, str)  # req_id, PreparedQuery, RecognitionResult, source
    recognition_failed = Signal(int, str, str)       # req_id, message, source
    reload_finished = Signal(object)         # summary dict
    reload_failed = Signal(str)              # 错误信息
    task_finished = Signal()                 # 任意后台任务结束（驱动进度条）


class BackgroundWorker:
    """单后台线程 + 任务队列；通过 req_id 丢弃排队中的过期识图请求。"""

    def __init__(self) -> None:
        self.signals = WorkerSignals()
        self._queue: "queue.Queue[Callable[[], None] | None]" = queue.Queue()
        self._lock = threading.Lock()
        self._latest_req_id = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """启动守护后台线程。"""
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, name="kagami-qt-worker", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """投递结束哨兵（不阻塞等待线程结束，守护线程随进程安全退出）。"""
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass

    def set_latest_request(self, req_id: int) -> None:
        """记录最新识图请求序号，早于它的排队任务将被直接跳过。"""
        with self._lock:
            if int(req_id) > self._latest_req_id:
                self._latest_req_id = int(req_id)

    def _is_stale(self, req_id: int) -> bool:
        with self._lock:
            return int(req_id) < self._latest_req_id

    def submit(self, task: Callable[[], None], req_id: int | None = None) -> None:
        """投递后台任务；任务结束必发 task_finished 信号。"""
        signals = self.signals

        def wrapped() -> None:
            try:
                if req_id is not None and self._is_stale(req_id):
                    return
                task()
            except Exception as exc:  # 兜底，绝不让后台线程静默死亡
                try:
                    signals.log_message.emit(f"后台任务异常: {exc}")
                except Exception:
                    pass
            finally:
                try:
                    signals.task_finished.emit()
                except Exception:
                    pass

        self._queue.put(wrapped)

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            try:
                item()
            except Exception:
                traceback.print_exc()


# ---------------------------------------------------------------------------
# 自绘界面基础组件
# ---------------------------------------------------------------------------


class RootWidget(QWidget):
    """主窗口根容器：填充全局主背景 #0b0d14。"""

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BG))
        painter.end()


class HeaderBar(QWidget):
    """顶栏容器：绘制 #0f121b 底色与 1px 底部分隔线 #1f2536。"""

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BAR_BG))
        painter.fillRect(0, max(0, self.height() - 1), self.width(), 1, QColor(BAR_LINE))
        painter.end()


class LogoBadge(QWidget):
    """34×34 自定义圆角樱粉光环徽章。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(34, 34)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        paint_logo(painter, 0.0, 0.0, float(min(self.width(), self.height())))
        painter.end()


class TogglePill(QAbstractButton):
    """自绘轻量开关胶囊：左侧状态圆点 + 文字，选中态带樱粉柔光底。"""

    def __init__(
        self,
        text: str,
        checked: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(True)
        self.setChecked(bool(checked))
        self.setFont(make_font(9.0, QFont.Weight.Medium))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        text_w = QFontMetrics(self.font()).horizontalAdvance(self.text())
        return QSize(10 + 7 + 6 + int(text_w) + 10, 28)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def enterEvent(self, event: QEnterEvent) -> None:
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        checked = self.isChecked()
        hovered = self.underMouse()
        if checked:
            bg = qc(ACCENT, 0.16)
            border = qc(ACCENT, 0.50)
            text_color = QColor("#ffd6e8")
            dot_color = QColor(ACCENT)
        else:
            bg = QColor("#151a27")
            border = qc("#475573", 0.95) if hovered else QColor("#2a324a")
            text_color = QColor("#e2e8f0") if hovered else QColor("#cbd5e1")
            dot_color = QColor("#64748b")
        if self.isDown():
            bg = qc(ACCENT, 0.24) if checked else QColor("#0d1019")
        painter.setBrush(QBrush(bg))
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, rect.height() / 2.0, rect.height() / 2.0)
        cy = float(self.height()) / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        if checked:
            painter.setBrush(qc(ACCENT, 0.22))
            painter.drawEllipse(QPointF(13.5, cy), 5.6, 5.6)
        painter.setBrush(dot_color)
        painter.drawEllipse(QPointF(13.5, cy), 3.0, 3.0)
        painter.setFont(self.font())
        painter.setPen(text_color)
        text_rect = QRectF(23.0, 0.0, self.width() - 23.0 - 6.0, float(self.height()))
        painter.drawText(text_rect, ALIGN_LEFT_VCENTER, self.text())
        painter.end()


class GlowProgressBar(QWidget):
    """2px 纤细樱粉流光不定进度条（平时隐藏，仅后台任务期间播放）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(2)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._advance)
        self.hide()

    def start(self) -> None:
        if not self.isVisible():
            self.show()
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
        if self.isVisible():
            self.hide()

    def _advance(self) -> None:
        self._phase = (self._phase + 0.016) % 1.0
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        w = float(max(1, self.width()))
        h = float(max(1, self.height()))
        painter.fillRect(self.rect(), QColor(BG))
        band = max(140.0, w * 0.34)
        x = -band + self._phase * (w + band)
        grad = QLinearGradient(x, 0.0, x + band, 0.0)
        grad.setColorAt(0.0, qc(ACCENT, 0.0))
        grad.setColorAt(0.35, qc(ACCENT, 0.55))
        grad.setColorAt(0.60, QColor("#ff9ec8"))
        grad.setColorAt(0.85, qc(ACCENT, 0.45))
        grad.setColorAt(1.0, qc(ACCENT, 0.0))
        painter.fillRect(QRectF(x, 0.0, band, h), QBrush(grad))
        painter.end()


# ---------------------------------------------------------------------------
# 左栏：纯人头圆角预览 / 拖拽预览卡片 / 多人脸切换胶囊
# ---------------------------------------------------------------------------


class RoundedImageWidget(QWidget):
    """248×248 圆角纯人头安全预览（空状态 / 纯人头 / 无脸拦截警告）。"""

    MODE_EMPTY = "empty"
    MODE_IMAGE = "image"
    MODE_NO_FACE = "no_face"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(248, 248)
        self._mode = self.MODE_EMPTY
        self._pixmap: QPixmap | None = None
        self._drop_hover = False

    def set_empty(self) -> None:
        """恢复空状态引导。"""
        self._mode = self.MODE_EMPTY
        self._pixmap = None
        self.update()

    def set_no_face(self) -> None:
        """无脸隐私拦截状态：绝不回显原图。"""
        self._mode = self.MODE_NO_FACE
        self._pixmap = None
        self.update()

    def set_pixmap(self, pixmap: QPixmap) -> None:
        """直接设置纯人头 QPixmap 并进入图片预览态。"""
        if pixmap is None or pixmap.isNull():
            self.set_no_face()
            return
        self._pixmap = pixmap
        self._mode = self.MODE_IMAGE
        self.update()

    def set_image_bgr(self, head_bgr: np.ndarray) -> None:
        """只接收 256×256 纯人头安全裁切并绘制。"""
        try:
            pix = bgr_to_pixmap(head_bgr)
            if pix.isNull():
                raise ValueError("预览图转换失败")
        except Exception:
            self.set_no_face()
            return
        self.set_pixmap(pix)

    def set_drop_hover(self, active: bool) -> None:
        active = bool(active)
        if active != self._drop_hover:
            self._drop_hover = active
            self.update()

    # ---- 绘制子过程 ---------------------------------------------------

    def _paint_image(self, painter: QPainter, w: float, h: float) -> None:
        assert self._pixmap is not None
        pix = self._pixmap
        pw = float(pix.width())
        ph = float(pix.height())
        side = min(pw, ph)
        src = QRectF((pw - side) / 2.0, (ph - side) / 2.0, side, side)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(QRectF(0.0, 0.0, w, h), pix, src)
        # 底部压暗渐变，保证隐私胶囊可读
        shade = QLinearGradient(0.0, h - 68.0, 0.0, h)
        shade.setColorAt(0.0, QColor(0, 0, 0, 0))
        shade.setColorAt(1.0, QColor(0, 0, 0, 150))
        painter.fillRect(QRectF(0.0, h - 68.0, w, 68.0), QBrush(shade))
        # 纯人头安全标识
        font = make_font(7.5, QFont.Weight.Medium)
        fm = QFontMetrics(font)
        label = "纯人头 · 已拦截原图"
        tw = float(fm.horizontalAdvance(label))
        chip_w = tw + 28.0
        chip_rect = QRectF(10.0, h - 26.0, chip_w, 18.0)
        painter.setPen(QPen(qc("#ffffff", 0.14), 1.0))
        painter.setBrush(QColor(8, 10, 16, 190))
        painter.drawRoundedRect(chip_rect, 9.0, 9.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(GREEN))
        painter.drawEllipse(QPointF(chip_rect.left() + 11.0, chip_rect.center().y()), 2.4, 2.4)
        painter.setFont(font)
        painter.setPen(QColor("#e2e8f0"))
        baseline = chip_rect.center().y() + (fm.ascent() - fm.descent()) / 2.0
        painter.drawText(QPointF(chip_rect.left() + 18.0, baseline), label)

    def _paint_empty(self, painter: QPainter, w: float, h: float) -> None:
        # 顶部柔和樱粉辉光
        glow = QRadialGradient(QPointF(w / 2.0, h * 0.36), 118.0)
        glow.setColorAt(0.0, qc(ACCENT, 0.12))
        glow.setColorAt(1.0, qc(ACCENT, 0.0))
        painter.fillRect(QRectF(0.0, 0.0, w, h), QBrush(glow))
        cx = w / 2.0
        cy = 78.0
        # 扫描框四角
        pen = QPen(
            qc(ACCENT, 0.95),
            2.4,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        half = 30.0
        arm = 11.0
        for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)):
            corner_x = cx + sx * half
            corner_y = cy + sy * half
            path = QPainterPath()
            path.moveTo(corner_x - sx * arm, corner_y)
            path.lineTo(corner_x, corner_y)
            path.lineTo(corner_x, corner_y - sy * arm)
            painter.drawPath(path)
        # 矢量相机
        body_color = QColor("#e2e8f0")
        painter.setPen(
            QPen(
                body_color,
                1.8,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.setBrush(qc("#1a2236", 0.92))
        painter.drawRoundedRect(QRectF(cx - 20.0, cy - 12.0, 40.0, 28.0), 6.0, 6.0)
        painter.drawRoundedRect(QRectF(cx - 8.0, cy - 18.0, 16.0, 8.0), 3.0, 3.0)
        painter.setPen(QPen(qc(ACCENT), 2.0))
        painter.setBrush(QColor("#0d1322"))
        painter.drawEllipse(QPointF(cx, cy + 2.0), 8.5, 8.5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qc(ACCENT, 0.90))
        painter.drawEllipse(QPointF(cx, cy + 2.0), 3.2, 3.2)
        # 文案
        painter.setFont(make_font(11.0, QFont.Weight.DemiBold))
        painter.setPen(QColor("#e2e8f0"))
        painter.drawText(QRectF(0.0, 136.0, w, 24.0), ALIGN_CENTER, "拖入图片到窗口")
        painter.setFont(make_font(8.5))
        painter.setPen(QColor(MUTED))
        painter.drawText(
            QRectF(0.0, 160.0, w, 20.0), ALIGN_CENTER, "Win+Shift+S 截图 · Ctrl+V 粘贴"
        )
        # 支持格式小胶囊
        pill_font = make_font(7.5, QFont.Weight.Medium, mono=True)
        fm = QFontMetrics(pill_font)
        pill_text = "JPG · PNG · WEBP · BMP"
        pw = float(fm.horizontalAdvance(pill_text)) + 22.0
        pill_rect = QRectF(cx - pw / 2.0, 192.0, pw, 20.0)
        painter.setBrush(qc(ACCENT, 0.08))
        painter.setPen(QPen(qc(ACCENT, 0.28), 1.0))
        painter.drawRoundedRect(pill_rect, 10.0, 10.0)
        painter.setFont(pill_font)
        painter.setPen(qc(ACCENT, 0.85))
        painter.drawText(pill_rect, ALIGN_CENTER, pill_text)

    def _paint_no_face(self, painter: QPainter, w: float, h: float) -> None:
        glow = QRadialGradient(QPointF(w / 2.0, 80.0), 120.0)
        glow.setColorAt(0.0, qc(RED, 0.14))
        glow.setColorAt(1.0, qc(RED, 0.0))
        painter.fillRect(QRectF(0.0, 0.0, w, h), QBrush(glow))
        cx = w / 2.0
        cy = 78.0
        # 警示盾牌
        shield = QPainterPath()
        shield.moveTo(cx, cy - 34.0)
        shield.lineTo(cx + 26.0, cy - 25.0)
        shield.lineTo(cx + 26.0, cy - 2.0)
        shield.cubicTo(cx + 26.0, cy + 16.0, cx + 14.0, cy + 28.0, cx, cy + 36.0)
        shield.cubicTo(cx - 14.0, cy + 28.0, cx - 26.0, cy + 16.0, cx - 26.0, cy - 2.0)
        shield.lineTo(cx - 26.0, cy - 25.0)
        shield.closeSubpath()
        painter.setBrush(qc(RED, 0.10))
        painter.setPen(
            QPen(
                QColor("#ffb35c"),
                2.4,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPath(shield)
        # 斜杠眼睛
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#ffb35c"), 1.8))
        painter.drawEllipse(QPointF(cx, cy + 1.0), 13.0, 7.5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ff8c9c"))
        painter.drawEllipse(QPointF(cx, cy + 1.0), 4.0, 4.0)
        painter.setPen(QPen(QColor(RED), 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(cx - 17.0, cy - 11.0), QPointF(cx + 17.0, cy + 13.0))
        # 拦截文案
        painter.setFont(make_font(11.5, QFont.Weight.DemiBold))
        painter.setPen(QColor("#ffd6dc"))
        painter.drawText(QRectF(0.0, 130.0, w, 24.0), ALIGN_CENTER, "未检测到人脸")
        painter.setFont(make_font(9.0, QFont.Weight.Medium))
        painter.setPen(QColor(YELLOW))
        painter.drawText(QRectF(0.0, 156.0, w, 20.0), ALIGN_CENTER, "（防社死已拦截原图）")
        painter.setFont(make_font(8.5))
        painter.setPen(QColor(SUBTEXT))
        painter.drawText(QRectF(0.0, 184.0, w, 20.0), ALIGN_CENTER, "可勾选「112对齐」重试")

    def _paint_drop_overlay(self, painter: QPainter, w: float, h: float) -> None:
        painter.fillRect(QRectF(0.0, 0.0, w, h), qc(ACCENT, 0.16))
        dash = QPen(qc(ACCENT, 0.90), 1.6, Qt.PenStyle.DashLine)
        dash.setDashPattern([4.0, 3.0])
        painter.setPen(dash)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(6.0, 6.0, w - 12.0, h - 12.0), 11.0, 11.0)
        font = make_font(10.5, QFont.Weight.DemiBold)
        fm = QFontMetrics(font)
        text = "松开即可极速识图"
        tw = float(fm.horizontalAdvance(text))
        pill_w = tw + 40.0
        pill_h = 38.0
        pill_rect = QRectF((w - pill_w) / 2.0, (h - pill_h) / 2.0, pill_w, pill_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qc(ACCENT, 0.18))
        painter.drawRoundedRect(pill_rect.adjusted(-4.0, -4.0, 4.0, 4.0), 23.0, 23.0)
        painter.setBrush(QColor(21, 12, 22, 238))
        painter.setPen(QPen(qc(ACCENT, 0.75), 1.2))
        painter.drawRoundedRect(pill_rect, pill_h / 2.0, pill_h / 2.0)
        painter.setFont(font)
        painter.setPen(QColor("#ffd6e8"))
        painter.drawText(pill_rect, ALIGN_CENTER, text)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w = float(self.width())
        h = float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        clip_path = rounded_path(rect, 14.0)
        painter.save()
        painter.setClipPath(clip_path)
        # 底色
        bg_grad = QLinearGradient(0.0, 0.0, 0.0, h)
        if self._mode == self.MODE_NO_FACE:
            bg_grad.setColorAt(0.0, mix(CARD, RED, 0.10))
            bg_grad.setColorAt(1.0, QColor("#0d1019"))
        else:
            bg_grad.setColorAt(0.0, QColor("#131a2b"))
            bg_grad.setColorAt(1.0, QColor("#0b0e17"))
        painter.fillRect(QRectF(0.0, 0.0, w, h), QBrush(bg_grad))
        if self._mode == self.MODE_IMAGE and self._pixmap is not None:
            self._paint_image(painter, w, h)
        elif self._mode == self.MODE_NO_FACE:
            self._paint_no_face(painter, w, h)
        else:
            self._paint_empty(painter, w, h)
        if self._drop_hover:
            self._paint_drop_overlay(painter, w, h)
        painter.restore()
        # 外框
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._mode == self.MODE_NO_FACE:
            painter.setPen(QPen(qc(RED, 0.45), 1.4))
            painter.drawPath(clip_path)
        elif self._mode == self.MODE_EMPTY:
            pen = QPen(QColor("#2a3450"), 1.3, Qt.PenStyle.DashLine)
            pen.setDashPattern([5.0, 4.0])
            painter.setPen(pen)
            painter.drawPath(clip_path)
        else:
            painter.setPen(QPen(qc("#ffffff", 0.10), 1.0))
            painter.drawPath(clip_path)
        painter.end()


class DropPreviewCard(QWidget):
    """左栏拖拽预览卡片：圆角 16 卡片 + 拖拽悬停樱粉发光虚线边框。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(264)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._drag_hover = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(0)
        self.image_widget = RoundedImageWidget(self)
        layout.addWidget(
            self.image_widget,
            0,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
        )

    def set_drag_hover(self, active: bool) -> None:
        active = bool(active)
        if active == self._drag_hover:
            return
        self._drag_hover = active
        self.image_widget.set_drop_hover(active)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        fill = QLinearGradient(0.0, 0.0, 0.0, float(self.height()))
        fill.setColorAt(0.0, QColor("#151a28"))
        fill.setColorAt(1.0, QColor("#111521"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(fill))
        painter.drawRoundedRect(rect, 16.0, 16.0)
        if self._drag_hover:
            # 微弱粉底 + 樱粉发光虚线边框
            painter.setBrush(qc(ACCENT, 0.07))
            painter.drawRoundedRect(rect, 16.0, 16.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(qc(ACCENT, 0.10), 5.0))
            painter.drawRoundedRect(rect.adjusted(1.5, 1.5, -1.5, -1.5), 14.5, 14.5)
            painter.setPen(QPen(qc(ACCENT, 0.20), 2.4))
            painter.drawRoundedRect(rect.adjusted(1.5, 1.5, -1.5, -1.5), 14.5, 14.5)
            dash = QPen(qc(ACCENT, 0.95), 1.6, Qt.PenStyle.DashLine)
            dash.setDashPattern([4.5, 3.0])
            painter.setPen(dash)
            painter.drawRoundedRect(rect.adjusted(2.0, 2.0, -2.0, -2.0), 14.0, 14.0)
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(BORDER), 1.0))
            painter.drawRoundedRect(rect, 16.0, 16.0)
        painter.end()


class FaceSwitchPill(QWidget):
    """多人脸切换胶囊：``‹  第 1 / N 张脸  ›``。"""

    prev_clicked = Signal()
    next_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(168, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._index = 0
        self._total = 0
        self._hover_zone = 0  # -1 左箭头 / 1 右箭头 / 0 中间
        self.setMouseTracking(True)

    def set_state(self, index: int, total: int) -> None:
        self._index = int(index)
        self._total = int(total)
        self.update()

    def _zone_at(self, x: float) -> int:
        if x <= 36.0:
            return -1
        if x >= self.width() - 36.0:
            return 1
        return 0

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        zone = self._zone_at(event.position().x())
        if zone != self._hover_zone:
            self._hover_zone = zone
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if self._hover_zone != 0:
            self._hover_zone = 0
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            zone = self._zone_at(event.position().x())
            if zone < 0:
                self.prev_clicked.emit()
            elif zone > 0:
                self.next_clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setPen(QPen(QColor(BORDER), 1.0))
        painter.setBrush(QColor(CARD))
        painter.drawRoundedRect(rect, 14.0, 14.0)
        cy = float(self.height()) / 2.0
        w = float(self.width())
        left_color = QColor(ACCENT_HOVER) if self._hover_zone < 0 else QColor(SUBTEXT)
        right_color = QColor(ACCENT_HOVER) if self._hover_zone > 0 else QColor(SUBTEXT)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(
                left_color,
                1.8,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawLine(QPointF(23.0, cy - 5.0), QPointF(18.0, cy))
        painter.drawLine(QPointF(18.0, cy), QPointF(23.0, cy + 5.0))
        painter.setPen(
            QPen(
                right_color,
                1.8,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawLine(QPointF(w - 23.0, cy - 5.0), QPointF(w - 18.0, cy))
        painter.drawLine(QPointF(w - 18.0, cy), QPointF(w - 23.0, cy + 5.0))
        painter.setFont(make_font(9.5, QFont.Weight.Medium))
        painter.setPen(QColor("#cbd5e1"))
        total = max(1, self._total)
        idx = max(0, min(self._index + 1, total))
        painter.drawText(
            QRectF(34.0, 0.0, w - 68.0, float(self.height())),
            ALIGN_CENTER,
            f"第 {idx} / {total} 张脸",
        )
        painter.end()


# ---------------------------------------------------------------------------
# 左栏：三段判定横幅 / 阈值标尺 / KPI 迷你卡片
# ---------------------------------------------------------------------------


class VerdictCard(QWidget):
    """三段式判定横幅：左侧 4px 指示条 + 标题/说明 + 右侧高亮徽章。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._tier: str | None = None
        self._title = "等待截图"
        self._desc = "拖入图片 / Ctrl+V 粘贴 / Win+Shift+S 截图"
        self._badge = "WAIT"

    def set_state(self, tier: str | None, title: str, desc: str, badge: str) -> None:
        """更新横幅状态；tier 为 None / green / yellow / red。"""
        self._tier = tier if tier in TIER_COLORS else None
        self._title = str(title)
        self._desc = str(desc)
        self._badge = str(badge)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w = float(self.width())
        h = float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        tier_color = TIER_COLORS.get(self._tier) if self._tier else None

        # 卡片底色 + 判定色柔光渐变
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(CARD))
        painter.drawRoundedRect(rect, 14.0, 14.0)
        if tier_color:
            grad = QLinearGradient(0.0, 0.0, w, 0.0)
            grad.setColorAt(0.0, qc(tier_color, 0.15))
            grad.setColorAt(0.55, qc(tier_color, 0.05))
            grad.setColorAt(1.0, qc(tier_color, 0.02))
            painter.setBrush(QBrush(grad))
            painter.drawRoundedRect(rect, 14.0, 14.0)

        # 边框
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if tier_color:
            painter.setPen(QPen(qc(tier_color, 0.45), 1.0))
        else:
            painter.setPen(QPen(QColor(BORDER), 1.0))
        painter.drawRoundedRect(rect, 14.0, 14.0)

        # 左侧 4px 竖向指示条
        bar_rect = QRectF(11.0, 14.0, 4.0, h - 28.0)
        bar_color = QColor(tier_color) if tier_color else QColor("#2f3a52")
        if tier_color:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qc(tier_color, 0.22))
            painter.drawRoundedRect(bar_rect.adjusted(-2.0, -2.0, 2.0, 2.0), 4.0, 4.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bar_color)
        painter.drawRoundedRect(bar_rect, 2.0, 2.0)

        # 右侧高亮徽章
        badge_font = make_font(8.0, QFont.Weight.Bold, mono=True)
        fm_badge = QFontMetrics(badge_font)
        badge_w = max(54.0, float(fm_badge.horizontalAdvance(self._badge)) + 22.0)
        badge_h = 24.0
        badge_rect = QRectF(w - 14.0 - badge_w, (h - badge_h) / 2.0, badge_w, badge_h)
        if tier_color:
            painter.setBrush(qc(tier_color, 0.16))
            painter.setPen(QPen(qc(tier_color, 0.45), 1.0))
        else:
            painter.setBrush(QColor("#171c2a"))
            painter.setPen(QPen(QColor("#2a3348"), 1.0))
        painter.drawRoundedRect(badge_rect, 12.0, 12.0)
        painter.setFont(badge_font)
        painter.setPen(QColor(tier_color) if tier_color else QColor(SUBTEXT))
        painter.drawText(badge_rect, ALIGN_CENTER, self._badge)

        # 标题 + 一行说明
        text_right = badge_rect.left() - 12.0
        text_w = max(40.0, text_right - 25.0)
        title_font = make_font(11.5, QFont.Weight.Bold)
        desc_font = make_font(8.5)
        painter.setFont(title_font)
        painter.setPen(QColor(tier_color) if tier_color else QColor(SUBTEXT))
        title_rect = QRectF(25.0, 9.0, text_w, 24.0)
        painter.drawText(
            title_rect,
            ALIGN_LEFT_VCENTER,
            elide_text(self._title, title_font, title_rect.width()),
        )
        painter.setFont(desc_font)
        painter.setPen(QColor(SUBTEXT))
        desc_rect = QRectF(25.0, 33.0, text_w, 20.0)
        painter.drawText(
            desc_rect,
            ALIGN_LEFT_VCENTER,
            elide_text(self._desc, desc_font, desc_rect.width()),
        )
        painter.end()


class ThresholdRulerWidget(QWidget):
    """自绘阈值标尺：红/黄/绿三段渐变 + 阈值刻度 + 当前 joint_score 发光定位点。"""

    DOMAIN_LOW = 0.15
    DOMAIN_HIGH = 0.85

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(46)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._yellow_tau = float(DEFAULT_ENSEMBLE_CAL["yellow_tau"])
        self._green_tau = float(DEFAULT_ENSEMBLE_CAL["green_tau"])
        self._score: float | None = None
        self._tier: str | None = None

    def set_thresholds(self, yellow_tau: float, green_tau: float) -> None:
        """更新黄灯 / 绿灯阈值刻度。"""
        self._yellow_tau = float(yellow_tau)
        self._green_tau = float(green_tau)
        if self._green_tau < self._yellow_tau:
            self._yellow_tau, self._green_tau = self._green_tau, self._yellow_tau
        self.update()

    def set_result(self, score: float | None, tier: str | None) -> None:
        """更新当前 joint_score 定位点；score 为 None 时隐藏定位点。"""
        self._score = None if score is None else float(score)
        self._tier = tier if tier in TIER_COLORS else None
        self.update()

    def _map_x(self, value: float, left: float, track_w: float) -> float:
        span = self.DOMAIN_HIGH - self.DOMAIN_LOW
        ratio = (float(value) - self.DOMAIN_LOW) / span if span > 0 else 0.0
        ratio = max(0.0, min(1.0, ratio))
        return left + ratio * track_w

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w = float(self.width())
        left = 10.0
        right = w - 10.0
        track_w = max(10.0, right - left)
        track_y = 16.0
        track_h = 8.0
        x_yellow = self._map_x(self._yellow_tau, left, track_w)
        x_green = self._map_x(self._green_tau, left, track_w)
        track_rect = QRectF(left, track_y, track_w, track_h)
        track_path = rounded_path(track_rect, track_h / 2.0)

        # 三段渐变标尺（整体裁剪为圆角胶囊）
        painter.save()
        painter.setClipPath(track_path)
        segments = [
            (left, max(left, x_yellow), "#ff7387", RED),
            (min(x_yellow, x_green), max(x_yellow, x_green), "#ffc74d", YELLOW),
            (min(x_green, right), right, "#55e6a8", GREEN),
        ]
        for x0, x1, c_top, c_bottom in segments:
            if x1 <= x0:
                continue
            grad = QLinearGradient(0.0, track_y, 0.0, track_y + track_h)
            grad.setColorAt(0.0, QColor(c_top))
            grad.setColorAt(1.0, QColor(c_bottom))
            painter.fillRect(QRectF(x0, track_y, x1 - x0, track_h), QBrush(grad))
        # 阈值分隔细线
        painter.setPen(QPen(qc(BG, 0.85), 1.4))
        for x_mark in (x_yellow, x_green):
            painter.drawLine(
                QPointF(x_mark, track_y - 1.0), QPointF(x_mark, track_y + track_h + 1.0)
            )
        painter.restore()

        # 端点范围与阈值刻度值
        end_font = make_font(7.0, QFont.Weight.Normal, mono=True)
        painter.setFont(end_font)
        painter.setPen(QColor("#475569"))
        painter.drawText(
            QRectF(left - 2.0, 31.0, 46.0, 13.0),
            ALIGN_LEFT_VCENTER,
            f"{self.DOMAIN_LOW:.2f}",
        )
        painter.drawText(
            QRectF(right - 44.0, 31.0, 46.0, 13.0),
            ALIGN_RIGHT_VCENTER,
            f"{self.DOMAIN_HIGH:.2f}",
        )
        label_font = make_font(7.5, QFont.Weight.Medium, mono=True)
        fm_label = QFontMetrics(label_font)
        y_text = f"{self._yellow_tau:.4f}"
        g_text = f"{self._green_tau:.4f}"
        y_w = float(fm_label.horizontalAdvance(y_text))
        g_w = float(fm_label.horizontalAdvance(g_text))
        y_rect = QRectF(x_yellow - y_w / 2.0, 31.0, y_w + 4.0, 13.0)
        g_rect = QRectF(x_green - g_w / 2.0, 31.0, g_w + 4.0, 13.0)
        y_rect.moveLeft(max(left - 2.0, min(y_rect.left(), right - y_rect.width())))
        g_rect.moveLeft(max(left - 2.0, min(g_rect.left(), right - g_rect.width())))
        if y_rect.right() + 2.0 > g_rect.left():
            y_rect.moveRight(g_rect.left() - 2.0)
        painter.setFont(label_font)
        painter.setPen(qc(YELLOW, 0.92))
        painter.drawText(y_rect, ALIGN_CENTER, y_text)
        painter.setPen(qc(GREEN, 0.92))
        painter.drawText(g_rect, ALIGN_CENTER, g_text)

        # 当前得分定位点：发光圆点 + 白色描边 + 小三角
        if self._score is not None:
            marker_x = self._map_x(self._score, left + 6.0, max(1.0, track_w - 12.0))
            tier_color = TIER_COLORS.get(self._tier or "", ACCENT)
            center = QPointF(marker_x, track_y + track_h / 2.0)
            painter.setPen(Qt.PenStyle.NoPen)
            for radius, alpha in ((12.0, 0.10), (8.5, 0.18), (6.5, 0.26)):
                painter.setBrush(qc(tier_color, alpha))
                painter.drawEllipse(center, radius, radius)
            painter.setPen(QPen(qc(tier_color, 0.35), 1.0))
            painter.drawLine(QPointF(marker_x, 4.0), QPointF(marker_x, 29.0))
            tri = QPainterPath()
            tri.moveTo(marker_x - 4.2, 3.0)
            tri.lineTo(marker_x + 4.2, 3.0)
            tri.lineTo(marker_x, 9.2)
            tri.closeSubpath()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tier_color))
            painter.drawPath(tri)
            painter.setPen(QPen(QColor("#ffffff"), 1.8))
            painter.setBrush(QColor(tier_color))
            painter.drawEllipse(center, 5.4, 5.4)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qc("#ffffff", 0.70))
            painter.drawEllipse(
                QPointF(marker_x - 1.6, track_y + track_h / 2.0 - 1.6), 1.4, 1.4
            )
        painter.end()


class KpiCard(QWidget):
    """2×2 KPI 迷你卡片：小标题 + 主数值 + 右下角辅助小字。"""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._title = str(title)
        self._value = "--"
        self._sub = ""
        self._value_color = QColor(MUTED)
        self._tier: str | None = None
        self._title_font = make_font(8.5, QFont.Weight.Medium)
        self._value_font = make_font(15.0, QFont.Weight.Bold, mono=True)
        self._sub_font = make_font(8.0, QFont.Weight.Normal)

    def set_value(
        self,
        value: str,
        sub: str = "",
        color: str | QColor = TEXT,
        tier: str | None = None,
    ) -> None:
        """更新主数值、辅助文字、数值颜色与可选判定色描边。"""
        self._value = str(value)
        self._sub = str(sub)
        self._value_color = QColor(color) if not isinstance(color, QColor) else QColor(color)
        self._tier = tier if tier in TIER_COLORS else None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w = float(self.width())
        h = float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        tier_color = TIER_COLORS.get(self._tier) if self._tier else None

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(CARD))
        painter.drawRoundedRect(rect, 12.0, 12.0)
        if tier_color:
            grad = QLinearGradient(0.0, 0.0, w, h)
            grad.setColorAt(0.0, qc(tier_color, 0.12))
            grad.setColorAt(1.0, qc(tier_color, 0.02))
            painter.setBrush(QBrush(grad))
            painter.drawRoundedRect(rect, 12.0, 12.0)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        if tier_color:
            painter.setPen(QPen(qc(tier_color, 0.40), 1.0))
        else:
            painter.setPen(QPen(QColor(BORDER), 1.0))
        painter.drawRoundedRect(rect, 12.0, 12.0)

        # 小标题
        painter.setFont(self._title_font)
        painter.setPen(QColor(MUTED))
        painter.drawText(QRectF(11.0, 6.0, w - 22.0, 15.0), ALIGN_LEFT_VCENTER, self._title)

        # 主数值
        painter.setFont(self._value_font)
        painter.setPen(self._value_color)
        fm_val = QFontMetrics(self._value_font)
        val_w = float(fm_val.horizontalAdvance(self._value))
        base_y = h - 10.0
        painter.drawText(QPointF(11.0, base_y), self._value)

        # 右下角辅助小字；若底部空间不足则自动放到右上角标题行避免截断
        if self._sub:
            painter.setFont(self._sub_font)
            fm_sub = QFontMetrics(self._sub_font)
            full_sub_w = float(fm_sub.horizontalAdvance(self._sub))
            avail_bottom = w - 11.0 - val_w - 8.0 - 9.0
            painter.setPen(QColor(MUTED))
            if full_sub_w <= avail_bottom:
                painter.drawText(QPointF(w - 11.0 - full_sub_w, base_y), self._sub)
            else:
                painter.drawText(
                    QRectF(11.0, 6.0, w - 22.0, 15.0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    elide_text(self._sub, self._sub_font, w * 0.56),
                )
        painter.end()


# ---------------------------------------------------------------------------
# 右栏：Top-5 候选卡片
# ---------------------------------------------------------------------------


class CandidateCardWidget(QWidget):
    """Top-5 候选卡片：排名徽章、74×74 圆角纯人头头像、姓名区、相似度进度条与打开按钮。"""

    clicked = Signal(int)
    open_clicked = Signal(int)

    AVATAR_SIZE = 74.0
    OPEN_BUTTON_SIZE = 28.0
    SIM_AREA_WIDTH = 168.0

    def __init__(self, index: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._index = int(index)
        self._candidate: CandidateInfo | None = None
        self._tier: str | None = None
        self._avatar: QPixmap | None = None
        self._hover = False
        self._hover_open = False
        self.setMinimumHeight(90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("点击卡片复制姓名 · 右侧图标 / 右键打开纯人头目录")
        self._font_rank = make_font(10.0, QFont.Weight.Bold, mono=True)
        self._font_name = make_font(14.0, QFont.Weight.Bold)
        self._font_id = make_font(8.0, QFont.Weight.Medium, mono=True)
        self._font_jp = make_font(10.5, QFont.Weight.Normal)
        self._font_extras = make_font(9.0, QFont.Weight.Normal)
        self._font_count = make_font(8.0, QFont.Weight.Medium)
        self._font_sim = make_font(17.0, QFont.Weight.Bold, mono=True)
        self._font_empty_name = make_font(13.5, QFont.Weight.DemiBold)
        self._font_empty_hint = make_font(8.5)

    def set_candidate(
        self,
        candidate: CandidateInfo | None,
        tier: str | None,
        avatar: QPixmap | None,
    ) -> None:
        """填充候选数据；传 None 进入空状态。"""
        self._candidate = candidate
        self._tier = tier if tier in TIER_COLORS else None
        self._avatar = avatar if candidate is not None else None
        self.update()

    def clear_candidate(self) -> None:
        self.set_candidate(None, None, None)

    def _card_rect(self) -> QRectF:
        return QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)

    def _open_rect(self) -> QRectF:
        w = float(self.width())
        h = float(self.height())
        size = self.OPEN_BUTTON_SIZE
        return QRectF(w - 12.0 - size, (h - size) / 2.0, size, size)

    def _sim_x(self) -> float:
        return (
            float(self.width())
            - 12.0
            - self.OPEN_BUTTON_SIZE
            - 12.0
            - self.SIM_AREA_WIDTH
        )

    # ---- 鼠标交互 -----------------------------------------------------

    def enterEvent(self, event: QEnterEvent) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._hover = False
        self._hover_open = False
        self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        over_open = self._candidate is not None and self._open_rect().contains(event.position())
        if over_open != self._hover_open:
            self._hover_open = over_open
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._candidate is not None:
                if self._open_rect().contains(event.position()):
                    self.open_clicked.emit(self._index)
                else:
                    self.clicked.emit(self._index)
            event.accept()
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event: Any) -> None:
        """右键仅允许打开纯人头目录（绝不触碰原片目录）。"""
        if self._candidate is not None:
            self.open_clicked.emit(self._index)
            event.accept()
            return
        super().contextMenuEvent(event)

    # ---- 自绘 ---------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w = float(self.width())
        h = float(self.height())
        rect = self._card_rect()
        cand = self._candidate
        has_cand = cand is not None
        tier_color = TIER_COLORS.get(self._tier) if self._tier else None
        top_highlight = self._index == 0 and has_cand and self._tier in ("green", "yellow")

        # ---- 卡片底色 ----
        if self._hover:
            fill = QColor(CARD_HOVER)
        elif top_highlight and tier_color:
            fill = mix(CARD, tier_color, 0.055)
        else:
            fill = QColor(CARD)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 14.0, 14.0)
        if top_highlight and tier_color and not self._hover:
            grad = QLinearGradient(0.0, 0.0, w, 0.0)
            grad.setColorAt(0.0, qc(tier_color, 0.09))
            grad.setColorAt(0.45, qc(tier_color, 0.02))
            grad.setColorAt(1.0, qc(tier_color, 0.0))
            painter.setBrush(QBrush(grad))
            painter.drawRoundedRect(rect, 14.0, 14.0)

        # ---- 卡片边框 / 悬停高亮 ----
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._hover:
            painter.setPen(QPen(qc(ACCENT, 0.12), 4.0))
            painter.drawRoundedRect(rect.adjusted(1.2, 1.2, -1.2, -1.2), 13.0, 13.0)
            painter.setPen(QPen(qc(ACCENT, 0.62), 1.4))
            painter.drawRoundedRect(rect, 14.0, 14.0)
        elif top_highlight and tier_color:
            painter.setPen(QPen(qc(tier_color, 0.42), 1.1))
            painter.drawRoundedRect(rect, 14.0, 14.0)
        else:
            painter.setPen(QPen(QColor(BORDER), 1.0))
            painter.drawRoundedRect(rect, 14.0, 14.0)

        # ---- 排名徽章 ----
        rank_rect = QRectF(14.0, (h - 26.0) / 2.0, 38.0, 26.0)
        rank_text = f"#{self._index + 1}"
        vivid = (
            self._index == 0
            and has_cand
            and self._tier in ("green", "yellow")
            and tier_color is not None
        )
        if vivid and tier_color:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qc(tier_color, 0.22))
            painter.drawRoundedRect(rank_rect.adjusted(-2.5, -2.5, 2.5, 2.5), 15.5, 15.5)
            rgrad = QLinearGradient(rank_rect.topLeft(), rank_rect.bottomRight())
            rgrad.setColorAt(0.0, QColor(tier_color).lighter(112))
            rgrad.setColorAt(1.0, QColor(tier_color))
            painter.setBrush(QBrush(rgrad))
            painter.drawRoundedRect(rank_rect, 13.0, 13.0)
            rank_text_color = QColor("#08121a")
        else:
            painter.setPen(QPen(QColor("#2a3348"), 1.0))
            painter.setBrush(QColor("#1a2030") if has_cand else QColor("#141a28"))
            painter.drawRoundedRect(rank_rect, 13.0, 13.0)
            rank_text_color = QColor(SUBTEXT) if has_cand else QColor("#475569")
        painter.setFont(self._font_rank)
        painter.setPen(rank_text_color)
        painter.drawText(rank_rect, ALIGN_CENTER, rank_text)

        # ---- 74×74 圆角头像 ----
        avatar_size = self.AVATAR_SIZE
        avatar_x = 62.0
        avatar_y = (h - avatar_size) / 2.0
        avatar_rect = QRectF(avatar_x, avatar_y, avatar_size, avatar_size)
        avatar_path = rounded_path(avatar_rect, 12.0)
        if has_cand and self._avatar is not None and not self._avatar.isNull():
            painter.save()
            painter.setClipPath(avatar_path)
            painter.drawPixmap(avatar_rect, self._avatar, QRectF(self._avatar.rect()))
            painter.restore()
        else:
            placeholder_grad = QLinearGradient(avatar_rect.topLeft(), avatar_rect.bottomRight())
            if has_cand:
                placeholder_grad.setColorAt(0.0, QColor("#1d2538"))
                placeholder_grad.setColorAt(1.0, QColor("#131927"))
            else:
                placeholder_grad.setColorAt(0.0, QColor("#151b29"))
                placeholder_grad.setColorAt(1.0, QColor("#101521"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(placeholder_grad))
            painter.drawRoundedRect(avatar_rect, 12.0, 12.0)
            if has_cand and cand is not None:
                initial = (cand.name_zh or cand.name_jp or cand.folder or "?")[:1].upper()
                painter.setFont(make_font(20.0, QFont.Weight.Bold))
                painter.setPen(QColor(MUTED))
                painter.drawText(avatar_rect, ALIGN_CENTER, initial)
            else:
                painter.save()
                painter.setClipPath(avatar_path)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#334155"))
                cx = avatar_rect.center().x()
                painter.drawEllipse(QPointF(cx, avatar_y + 28.0), 11.0, 11.0)
                silhouette = QPainterPath()
                silhouette.moveTo(cx - 21.0, avatar_y + 64.0)
                silhouette.cubicTo(
                    cx - 20.0, avatar_y + 43.0, cx + 20.0, avatar_y + 43.0, cx + 21.0, avatar_y + 64.0
                )
                silhouette.closeSubpath()
                painter.drawPath(silhouette)
                painter.restore()
        # 头像描边
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if top_highlight and tier_color:
            painter.setPen(QPen(qc(tier_color, 0.35), 1.2))
        else:
            painter.setPen(QPen(qc("#ffffff", 0.08), 1.0))
        painter.drawRoundedRect(avatar_rect.adjusted(0.5, 0.5, -0.5, -0.5), 11.5, 11.5)

        # ---- 中间信息区 ----
        info_x = avatar_x + avatar_size + 14.0
        sim_x = self._sim_x()
        info_right = sim_x - 14.0
        info_w = max(60.0, info_right - info_x)
        row1_base = avatar_y + 17.0
        row2_base = avatar_y + 39.0
        row3_y = avatar_y + 50.0

        if has_cand and cand is not None:
            # 第一行：加粗中文名 + ID 徽章
            name = cand.name_zh or cand.name_jp or cand.folder or "未知"
            id_text = f"#{cand.id}" if cand.id else ""
            fm_name = QFontMetrics(self._font_name)
            fm_id = QFontMetrics(self._font_id)
            id_w = float(fm_id.horizontalAdvance(id_text)) + 12.0 if id_text else 0.0
            id_gap = 8.0 if id_text else 0.0
            name_max = max(32.0, info_w - id_w - id_gap)
            name_draw = fm_name.elidedText(name, Qt.TextElideMode.ElideRight, int(name_max))
            painter.setFont(self._font_name)
            painter.setPen(QColor(TEXT_STRONG))
            painter.drawText(QPointF(info_x, row1_base), name_draw)
            name_w = float(fm_name.horizontalAdvance(name_draw))
            if id_text and info_x + name_w + id_gap + id_w <= info_x + info_w + 0.5:
                id_rect = QRectF(info_x + name_w + id_gap, row1_base - 16.0, id_w, 18.0)
                painter.setBrush(QColor("#1a2132"))
                painter.setPen(QPen(QColor("#2a3450"), 1.0))
                painter.drawRoundedRect(id_rect, 6.0, 6.0)
                painter.setFont(self._font_id)
                painter.setPen(QColor(SUBTEXT))
                painter.drawText(id_rect, ALIGN_CENTER, id_text)

            # 第二行：日文原名 + 可选假名 / 别名（截断防溢出）
            jp_text = cand.name_jp or ""
            extras_parts: list[str] = []
            for extra in (cand.kana, cand.aliases):
                extra_text = str(extra or "").strip()
                if extra_text and extra_text not in (jp_text, name) and extra_text not in extras_parts:
                    extras_parts.append(extra_text)
            extras = " / ".join(extras_parts)
            fm_jp = QFontMetrics(self._font_jp)
            fm_ex = QFontMetrics(self._font_extras)
            if jp_text:
                jp_draw = fm_jp.elidedText(jp_text, Qt.TextElideMode.ElideRight, int(info_w))
                painter.setFont(self._font_jp)
                painter.setPen(QColor("#cbd5e1"))
                painter.drawText(QPointF(info_x, row2_base), jp_draw)
                jp_w = float(fm_jp.horizontalAdvance(jp_draw))
                remaining = info_w - jp_w - 10.0
                if extras and remaining > 36.0:
                    ex_draw = fm_ex.elidedText(
                        " · " + extras, Qt.TextElideMode.ElideRight, int(remaining)
                    )
                    painter.setFont(self._font_extras)
                    painter.setPen(QColor(MUTED))
                    painter.drawText(QPointF(info_x + jp_w, row2_base), ex_draw)
            elif extras:
                ex_draw = fm_ex.elidedText(extras, Qt.TextElideMode.ElideRight, int(info_w))
                painter.setFont(self._font_extras)
                painter.setPen(QColor("#cbd5e1"))
                painter.drawText(QPointF(info_x, row2_base), ex_draw)
            else:
                painter.setFont(self._font_jp)
                painter.setPen(QColor("#475569"))
                painter.drawText(QPointF(info_x, row2_base), "—")

            # 第三行：底库图数小标签
            count_text = f"底库 {int(cand.image_count)} 张"
            fm_count = QFontMetrics(self._font_count)
            count_w = float(fm_count.horizontalAdvance(count_text)) + 16.0
            count_rect = QRectF(info_x, row3_y, min(count_w, info_w), 18.0)
            painter.setBrush(QColor(CARD_DEEP))
            painter.setPen(QPen(QColor(BORDER), 1.0))
            painter.drawRoundedRect(count_rect, 6.0, 6.0)
            painter.setFont(self._font_count)
            painter.setPen(QColor(SUBTEXT))
            painter.drawText(count_rect, ALIGN_CENTER, count_text)
        else:
            painter.setFont(self._font_empty_name)
            painter.setPen(QColor("#3f4b63"))
            painter.drawText(QPointF(info_x, row1_base), "—")
            painter.setFont(self._font_empty_hint)
            painter.setPen(QColor("#475569"))
            painter.drawText(QPointF(info_x, row2_base), "等待识图结果…")

        # ---- 右侧相似度区 ----
        sim_w = self.SIM_AREA_WIDTH
        if sim_w > 20.0:
            bar_h = 8.0
            bar_y = h / 2.0 + 12.0
            track_rect = QRectF(sim_x, bar_y, sim_w, bar_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(BORDER))
            painter.drawRoundedRect(track_rect, bar_h / 2.0, bar_h / 2.0)
            if has_cand and cand is not None:
                ratio = max(0.0, min(1.0, float(cand.sim)))
                if ratio > 0.0:
                    fill_w = min(sim_w, max(8.0, sim_w * ratio))
                    painter.save()
                    painter.setClipPath(rounded_path(track_rect, bar_h / 2.0))
                    bar_grad = QLinearGradient(sim_x, 0.0, sim_x + sim_w, 0.0)
                    if self._index == 0 and tier_color:
                        bar_grad.setColorAt(0.0, QColor(tier_color).darker(108))
                        bar_grad.setColorAt(1.0, QColor(tier_color).lighter(115))
                    else:
                        bar_grad.setColorAt(0.0, QColor(RADIUS_GRAD_START))
                        bar_grad.setColorAt(1.0, QColor(RADIUS_GRAD_END))
                    painter.setBrush(QBrush(bar_grad))
                    painter.drawRoundedRect(
                        QRectF(sim_x, bar_y, fill_w, bar_h), bar_h / 2.0, bar_h / 2.0
                    )
                    painter.restore()

            # 醒目百分比大字
            painter.setFont(self._font_sim)
            if has_cand and cand is not None:
                if self._index == 0 and tier_color:
                    sim_color = QColor(tier_color)
                else:
                    sim_color = QColor("#e2e8f0")
                pct = max(0.0, min(1.0, float(cand.sim))) * 100.0
                sim_text = f"{pct:.1f}%"
            else:
                sim_color = QColor("#3f4b63")
                sim_text = "--"
            painter.setPen(sim_color)
            painter.drawText(QPointF(sim_x, h / 2.0 - 2.0), sim_text)

        # ---- 最右侧打开头像按钮 ----
        open_rect = self._open_rect()
        if has_cand and self._hover_open:
            painter.setPen(QPen(qc(ACCENT, 0.45), 1.0))
            painter.setBrush(qc(ACCENT, 0.14))
        elif has_cand:
            painter.setPen(QPen(QColor("#2a3348"), 1.0))
            painter.setBrush(QColor("#111622"))
        else:
            painter.setPen(QPen(QColor("#1c2334"), 1.0))
            painter.setBrush(QColor(CARD_DEEP))
        painter.drawRoundedRect(open_rect, 8.0, 8.0)
        if not has_cand:
            icon_color = QColor("#334155")
        elif self._hover_open:
            icon_color = QColor(ACCENT_HOVER)
        else:
            icon_color = QColor(SUBTEXT)
        icon_box = QRectF(
            open_rect.center().x() - 7.5, open_rect.center().y() - 7.5, 15.0, 15.0
        )
        paint_glyph(painter, "folder", icon_color, icon_box)
        painter.end()


# ---------------------------------------------------------------------------
# 底栏状态组件
# ---------------------------------------------------------------------------


class StatusDot(QWidget):
    """底栏状态圆点指示灯（带柔光光晕）。"""

    def __init__(self, color: str = MUTED, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self._color = QColor(color)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_color(self, color: str | QColor) -> None:
        self._color = QColor(color) if isinstance(color, str) else QColor(color)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = self._color
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qc(c, 0.22))
        painter.drawEllipse(QPointF(5.0, 5.0), 4.6, 4.6)
        painter.setBrush(c)
        painter.drawEllipse(QPointF(5.0, 5.0), 2.7, 2.7)
        painter.end()


class StatusBarWidget(QWidget):
    """底栏：后端与模式状态 + 剪贴板监听状态 + 最近识别时间 + 版本标签。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(8)

        self._dot = StatusDot(MUTED, self)
        layout.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self._provider_label = QLabel("正在加载模型…", self)
        self._provider_label.setFont(make_font(8.5))
        self._provider_label.setStyleSheet(f"color: {SUBTEXT}; background: transparent;")
        layout.addWidget(self._provider_label, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        self._clip_dot = StatusDot(GREEN, self)
        layout.addWidget(self._clip_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self._clip_label = QLabel("剪贴板监听中 (Win+Shift+S)", self)
        self._clip_label.setFont(make_font(8.5))
        self._clip_label.setStyleSheet(f"color: {SUBTEXT}; background: transparent;")
        layout.addWidget(self._clip_label, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        self._time_label = QLabel("最近识别 --:--:--", self)
        self._time_label.setFont(make_font(8.5))
        self._time_label.setStyleSheet(f"color: {MUTED}; background: transparent;")
        layout.addWidget(self._time_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self._version_label = QLabel(f"{APP_NAME} {APP_VERSION}", self)
        self._version_label.setFont(make_font(8.0, QFont.Weight.Medium))
        self._version_label.setStyleSheet(
            "background-color: #141824; border: 1px solid #232a3e; border-radius: 7px;"
            " color: #94a3b8; padding: 2px 8px;"
        )
        layout.addWidget(self._version_label, 0, Qt.AlignmentFlag.AlignVCenter)

    def set_backend(self, provider: str | None, mode_status: str, state: str) -> None:
        """更新后端状态；state 取 loading / ready / error / disabled。"""
        if state == "ready" and provider:
            is_cuda = str(provider) == "CUDAExecutionProvider"
            self._dot.set_color(GREEN if is_cuda else YELLOW)
            text = f"{provider} · {mode_status}" if mode_status else str(provider)
            self._provider_label.setText(text)
            self._provider_label.setStyleSheet(f"color: {SUBTEXT}; background: transparent;")
        elif state == "error":
            self._dot.set_color(RED)
            self._provider_label.setText("引擎加载失败")
            self._provider_label.setStyleSheet(f"color: {RED}; background: transparent;")
        elif state == "disabled":
            self._dot.set_color("#475569")
            self._provider_label.setText("模型未加载 (--no-load-models)")
            self._provider_label.setStyleSheet(f"color: {MUTED}; background: transparent;")
        else:
            self._dot.set_color("#64748b")
            self._provider_label.setText("正在加载模型…")
            self._provider_label.setStyleSheet(f"color: {SUBTEXT}; background: transparent;")

    def set_loading(self, message: str) -> None:
        """加载阶段提示文案（保持灰色指示灯）。"""
        self._dot.set_color("#64748b")
        self._provider_label.setText(str(message))
        self._provider_label.setStyleSheet(f"color: {SUBTEXT}; background: transparent;")

    def set_clipboard(self, enabled: bool) -> None:
        """更新剪贴板监听状态提示。"""
        if enabled:
            self._clip_dot.set_color(GREEN)
            self._clip_label.setText("剪贴板监听中 (Win+Shift+S)")
            self._clip_label.setStyleSheet(f"color: {SUBTEXT}; background: transparent;")
        else:
            self._clip_dot.set_color("#475569")
            self._clip_label.setText("剪贴板监听已关闭")
            self._clip_label.setStyleSheet(f"color: {MUTED}; background: transparent;")

    def set_last_time(self, text: str) -> None:
        """更新最近一次识别时间。"""
        self._time_label.setText(f"最近识别 {text}")

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BAR_BG))
        painter.fillRect(0, 0, self.width(), 1, QColor(BAR_LINE))
        painter.end()


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    """Kagami4Actress PySide6 主窗口（所有耗时任务均在后台线程执行）。"""

    def __init__(
        self,
        mode: str = "ensemble",
        clipboard_enabled: bool = True,
        load_models: bool = True,
        already_aligned: bool = False,
        self_test_image: str | None = None,
        screenshot_path: str | None = None,
        smoke_gui: bool = False,
    ) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1060, 740)
        self.setMinimumSize(920, 660)
        self.setWindowIcon(make_logo_icon())
        self.setAcceptDrops(True)

        # ---- 运行时状态 ----
        self._closing = False
        self._mode = mode if mode in ("ensemble", "single") else "ensemble"
        self._clip_enabled = bool(clipboard_enabled)
        self._load_models = bool(load_models)
        self._already_aligned = bool(already_aligned)
        self._engine: KagamiEngine | None = None
        self._engine_ready = False
        self._engine_error = ""
        self._prepared: PreparedQuery | None = None
        self._last_result: RecognitionResult | None = None
        self._card_candidates: list[CandidateInfo] = []
        self._current_face_idx = 0
        self._req_seq = 0
        self._busy_count = 0
        self._pending_request: tuple[str, Any, str] | None = None
        self._last_clip_hash: str | None = None
        self._avatar_cache: "OrderedDict[str, QPixmap | None]" = OrderedDict()

        self._self_test_image = str(self_test_image) if self_test_image else None
        self._self_test_requested = bool(self_test_image)
        self._screenshot_path = str(screenshot_path) if screenshot_path else None
        self._capture_mode = bool(self._screenshot_path)
        self._screenshot_done = False
        self._exit_code: int | None = None
        self._smoke_gui = bool(smoke_gui)
        self._startup_done = False

        self._face_switch_visible = False
        self._face_switch_anim: QPropertyAnimation | None = None
        self._last_recognize_time = "--:--:--"
        self._toast_phase = "in"
        self._drag_active = False

        self.worker = BackgroundWorker()
        self._build_ui()
        self._connect_worker_signals()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.worker.start()
        self._init_clipboard()
        self._start_backend()

    # ------------------------------------------------------------------
    # 界面搭建
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self._root = RootWidget(self)
        self.setCentralWidget(self._root)
        root_layout = QVBoxLayout(self._root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_header())

        self.progress = GlowProgressBar(self._root)
        root_layout.addWidget(self.progress)

        body = QWidget(self._root)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(18, 18, 18, 18)
        body_layout.setSpacing(16)
        body_layout.addWidget(self._build_left_panel(body))
        body_layout.addWidget(self._build_right_panel(body), 1)
        root_layout.addWidget(body, 1)

        self.status_bar = StatusBarWidget(self._root)
        root_layout.addWidget(self.status_bar)

        self._build_toast()
        self.status_bar.set_clipboard(self._clip_enabled)
        self._refresh_mode_buttons()
        self._apply_mode_default_thresholds()
        self._refresh_library_badge_from_meta()

    def _build_header(self) -> QWidget:
        header = HeaderBar(self)
        header.setFixedHeight(62)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(12)

        # 左侧：徽章 + 主标题 + 底库规模胶囊
        left_group = QWidget(header)
        left_layout = QHBoxLayout(left_group)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        left_layout.addWidget(LogoBadge(left_group), 0, Qt.AlignmentFlag.AlignVCenter)
        title_col = QWidget(left_group)
        title_layout = QVBoxLayout(title_col)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(1)
        title_label = QLabel(APP_NAME, title_col)
        title_label.setFont(make_font(14.0, QFont.Weight.Bold))
        title_label.setStyleSheet(f"color: {TEXT_STRONG}; background: transparent;")
        title_layout.addWidget(title_label)
        self._lib_badge = QLabel("底库加载中…", title_col)
        self._lib_badge.setFont(make_font(8.0, QFont.Weight.Medium))
        self._lib_badge.setStyleSheet(
            "background-color: rgba(255, 126, 182, 12%);"
            " border: 1px solid rgba(255, 126, 182, 30%);"
            " border-radius: 7px; color: #ffb3d4; padding: 1px 8px;"
        )
        self._lib_badge.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        title_layout.addWidget(self._lib_badge, 0, Qt.AlignmentFlag.AlignLeft)
        left_layout.addWidget(title_col, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(left_group, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        # 中间：Segmented Pill 分段切换器
        seg = QFrame(header)
        seg.setObjectName("segmented")
        seg.setStyleSheet(
            "QFrame#segmented { background-color: #0e121c;"
            " border: 1px solid #232a3e; border-radius: 12px; }"
        )
        seg_layout = QHBoxLayout(seg)
        seg_layout.setContentsMargins(3, 3, 3, 3)
        seg_layout.setSpacing(2)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_btn_ensemble = self._make_seg_button("V2 双模满配", "ensemble", seg)
        self._mode_btn_single = self._make_seg_button("单模极速", "single", seg)
        self._mode_group.addButton(self._mode_btn_ensemble, 0)
        self._mode_group.addButton(self._mode_btn_single, 1)
        seg_layout.addWidget(self._mode_btn_ensemble)
        seg_layout.addWidget(self._mode_btn_single)
        seg.setFixedHeight(36)
        layout.addWidget(seg, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        # 右侧：轻量开关胶囊 + 操作按钮
        right_group = QWidget(header)
        right_layout = QHBoxLayout(right_group)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self._toggle_clip = TogglePill("剪贴板", checked=self._clip_enabled, parent=right_group)
        self._toggle_clip.setToolTip("监听剪贴板：Win+Shift+S 截图或复制图片文件")
        self._toggle_top = TogglePill("置顶", checked=False, parent=right_group)
        self._toggle_top.setToolTip("窗口置顶")
        self._toggle_aligned = TogglePill("112对齐", checked=self._already_aligned, parent=right_group)
        self._toggle_aligned.setToolTip("输入已是对齐的 112×112 纯人脸时勾选")
        right_layout.addWidget(self._toggle_clip, 0, Qt.AlignmentFlag.AlignVCenter)
        right_layout.addWidget(self._toggle_top, 0, Qt.AlignmentFlag.AlignVCenter)
        right_layout.addWidget(self._toggle_aligned, 0, Qt.AlignmentFlag.AlignVCenter)
        right_layout.addSpacing(4)
        self._btn_paste = self._make_ghost_button(
            "粘贴", "paste", "立即读取剪贴板图片（Ctrl+V）", right_group
        )
        self._btn_open = self._make_ghost_button(
            "打开", "folder", "打开本地图片识别", right_group
        )
        self._btn_refresh = self._make_ghost_button(
            "刷新", "refresh", "热重载 FAISS 底库与 gallery_meta.json", right_group
        )
        right_layout.addWidget(self._btn_paste, 0, Qt.AlignmentFlag.AlignVCenter)
        right_layout.addWidget(self._btn_open, 0, Qt.AlignmentFlag.AlignVCenter)
        right_layout.addWidget(self._btn_refresh, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(right_group, 0, Qt.AlignmentFlag.AlignVCenter)

        self._toggle_clip.toggled.connect(self._on_clipboard_toggled)
        self._toggle_top.toggled.connect(self._on_topmost_toggled)
        self._toggle_aligned.toggled.connect(self._on_aligned_toggled)
        self._btn_paste.clicked.connect(self._on_paste_click)
        self._btn_open.clicked.connect(self._on_open_image)
        self._btn_refresh.clicked.connect(self._on_refresh_gallery)
        return header

    def _make_seg_button(self, text: str, mode: str, parent: QWidget) -> QPushButton:
        """构建分段切换器中的单个胶囊按钮。"""
        btn = QPushButton(text, parent)
        btn.setCheckable(True)
        btn.setChecked(self._mode == mode)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setFixedHeight(28)
        btn.setFont(make_font(9.0, QFont.Weight.DemiBold))
        btn.setStyleSheet(
            "QPushButton { background: transparent; border: 1px solid transparent;"
            " border-radius: 9px; color: #94a3b8; padding: 0px 14px; outline: none; }"
            "QPushButton:hover { color: #e2e8f0; background-color: rgba(255, 255, 255, 4%); }"
            "QPushButton:checked { background-color: qlineargradient("
            "x1:0, y1:0, x2:1, y2:1, stop:0 #ff7eb6, stop:1 #ffa1c9);"
            " color: #1b0d15; border: 1px solid rgba(255, 255, 255, 24%); }"
        )
        btn.clicked.connect(lambda _checked=False, m=mode: self._set_mode(m))
        return btn

    def _make_ghost_button(
        self, text: str, glyph: str, tooltip: str, parent: QWidget
    ) -> QPushButton:
        """构建顶栏圆角描边操作按钮（图标 + 文字）。"""
        btn = QPushButton(text, parent)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setFixedHeight(32)
        btn.setIcon(make_glyph_icon(glyph, "#cbd5e1", 15))
        btn.setIconSize(QSize(15, 15))
        btn.setFont(make_font(9.0, QFont.Weight.Medium))
        btn.setToolTip(tooltip)
        btn.setStyleSheet(
            "QPushButton { background-color: #141824; border: 1px solid #232a3e;"
            " border-radius: 10px; color: #cbd5e1; padding: 0px 10px;"
            " font-size: 12px; font-weight: 600; outline: none; }"
            "QPushButton:hover { background-color: #191f2f; border-color: #3a4664;"
            " color: #f8fafc; }"
            "QPushButton:pressed { background-color: #10141f; border-color: #2b3550; }"
        )
        return btn

    def _refresh_mode_buttons(self) -> None:
        """同步分段切换器选中态。"""
        self._mode_btn_ensemble.setChecked(self._mode == "ensemble")
        self._mode_btn_single.setChecked(self._mode == "single")

    def _apply_mode_default_thresholds(self) -> None:
        """按当前档位把标尺重置为该档默认校准阈值。"""
        cal = DEFAULT_ENSEMBLE_CAL if self._mode == "ensemble" else DEFAULT_SINGLE_CAL
        self.ruler.set_thresholds(float(cal["yellow_tau"]), float(cal["green_tau"]))
        if self._last_result is None:
            self.ruler.set_result(None, None)

    def _build_left_panel(self, parent: QWidget) -> QWidget:
        scroll = QScrollArea(parent)
        scroll.setObjectName("leftScroll")
        scroll.setFixedWidth(336)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet(
            "QScrollArea#leftScroll { background: transparent; border: none; }"
            "QScrollArea#leftScroll > QWidget > QWidget { background: transparent; }"
            "QScrollBar:vertical { background: transparent; width: 6px; margin: 0px; }"
            "QScrollBar::handle:vertical { background: #2a3350; min-height: 28px;"
            " border-radius: 3px; }"
            "QScrollBar::handle:vertical:hover { background: #3a4664; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical"
            " { height: 0px; background: transparent; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical"
            " { background: transparent; }"
        )
        scroll.viewport().setObjectName("leftViewport")
        scroll.viewport().setStyleSheet("QWidget#leftViewport { background: transparent; }")
        content = QWidget(scroll)
        content.setObjectName("leftContent")
        content.setStyleSheet("QWidget#leftContent { background: transparent; }")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)

        # 1) 拖拽预览卡片（248×248 纯人头安全预览）
        self.preview_card = DropPreviewCard(content)
        self.preview_widget = self.preview_card.image_widget
        layout.addWidget(self.preview_card)

        # 2) 多人脸切换胶囊（默认隐藏，多人脸时淡入）
        self.face_switch = FaceSwitchPill(content)
        self._face_effect = QGraphicsOpacityEffect(self.face_switch)
        self._face_effect.setOpacity(1.0)
        self.face_switch.setGraphicsEffect(self._face_effect)
        self.face_switch.setVisible(False)
        self.face_switch.prev_clicked.connect(self._on_face_prev)
        self.face_switch.next_clicked.connect(self._on_face_next)
        layout.addWidget(self.face_switch, 0, Qt.AlignmentFlag.AlignHCenter)

        # 3) 三段式判定横幅
        self.verdict_card = VerdictCard(content)
        layout.addWidget(self.verdict_card)

        # 4) 阈值标尺
        self.ruler = ThresholdRulerWidget(content)
        layout.addWidget(self.ruler)

        # 5) 2×2 KPI 网格
        kpi_wrap = QWidget(content)
        kpi_wrap.setFixedHeight(120)
        grid = QGridLayout(kpi_wrap)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.kpi_joint = KpiCard("联合得分 S", kpi_wrap)
        self.kpi_top1 = KpiCard("Top-1 余弦", kpi_wrap)
        self.kpi_margin = KpiCard("Top1–2 差值", kpi_wrap)
        self.kpi_time = KpiCard("特征+检索", kpi_wrap)
        grid.addWidget(self.kpi_joint, 0, 0)
        grid.addWidget(self.kpi_top1, 0, 1)
        grid.addWidget(self.kpi_margin, 1, 0)
        grid.addWidget(self.kpi_time, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        layout.addWidget(kpi_wrap)

        # 6) 快捷复制双胶囊按钮
        copy_row = QWidget(content)
        copy_row.setFixedHeight(36)
        copy_layout = QHBoxLayout(copy_row)
        copy_layout.setContentsMargins(0, 0, 0, 0)
        copy_layout.setSpacing(10)
        self._btn_copy_zh = QPushButton("复制中文名", copy_row)
        self._btn_copy_jp = QPushButton("复制日文名", copy_row)
        for btn in (self._btn_copy_zh, self._btn_copy_jp):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setFixedHeight(36)
            btn.setFont(make_font(9.0, QFont.Weight.DemiBold))
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setEnabled(False)
        self._btn_copy_zh.setStyleSheet(COPY_PRIMARY_QSS)
        self._btn_copy_jp.setStyleSheet(COPY_SOFT_QSS)
        self._btn_copy_zh.setToolTip("复制 Top-1 中文名")
        self._btn_copy_jp.setToolTip("复制 Top-1 日文名")
        self._btn_copy_zh.clicked.connect(lambda _checked=False: self._on_top_copy(False))
        self._btn_copy_jp.clicked.connect(lambda _checked=False: self._on_top_copy(True))
        copy_layout.addWidget(self._btn_copy_zh)
        copy_layout.addWidget(self._btn_copy_jp)
        layout.addWidget(copy_row)

        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _build_right_panel(self, parent: QWidget) -> QWidget:
        panel = QWidget(parent)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QWidget(panel)
        header.setFixedHeight(24)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(8)
        accent_bar = QFrame(header)
        accent_bar.setFixedSize(3, 14)
        accent_bar.setStyleSheet(
            f"background-color: {ACCENT}; border-radius: 1px; border: none;"
        )
        title = QLabel("Top-5 候选匹配", header)
        title.setFont(make_font(11.5, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {TEXT}; background: transparent;")
        hint = QLabel("点击卡片复制姓名 · 右侧图标打开纯人头目录", header)
        hint.setFont(make_font(8.5))
        hint.setStyleSheet(f"color: {MUTED}; background: transparent;")
        hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        h_layout.addWidget(accent_bar, 0, Qt.AlignmentFlag.AlignVCenter)
        h_layout.addWidget(title, 0, Qt.AlignmentFlag.AlignVCenter)
        h_layout.addStretch(1)
        h_layout.addWidget(hint, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(header)
        layout.addSpacing(10)

        cards_layout = QVBoxLayout()
        cards_layout.setContentsMargins(0, 0, 0, 0)
        cards_layout.setSpacing(10)
        self.cards: list[CandidateCardWidget] = []
        for i in range(5):
            card = CandidateCardWidget(i, panel)
            card.clicked.connect(self._on_card_copy)
            card.open_clicked.connect(self._on_open_heads)
            cards_layout.addWidget(card, 1)
            self.cards.append(card)
        layout.addLayout(cards_layout, 1)
        return panel

    def _build_toast(self) -> None:
        """创建底部居中浮动 Toast 胶囊及透明度淡入淡出动画。"""
        self.toast = QLabel(self._root)
        self.toast.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.toast.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.toast.setFont(make_font(10.0, QFont.Weight.DemiBold))
        self._toast_effect = QGraphicsOpacityEffect(self.toast)
        self._toast_effect.setOpacity(0.0)
        self.toast.setGraphicsEffect(self._toast_effect)
        self.toast.hide()
        self._toast_anim = QPropertyAnimation(self._toast_effect, b"opacity", self)
        self._toast_anim.finished.connect(self._on_toast_anim_finished)
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._fade_out_toast)

    # ------------------------------------------------------------------
    # Toast 提示
    # ------------------------------------------------------------------

    @staticmethod
    def _toast_colors(kind: str) -> tuple[str, str]:
        if kind == "green":
            return "rgba(61, 220, 151, 55%)", "#d7ffef"
        if kind == "red":
            return "rgba(255, 93, 115, 59%)", "#ffe1e5"
        if kind == "yellow":
            return "rgba(247, 183, 49, 59%)", "#fff4d6"
        return "rgba(255, 126, 182, 59%)", "#ffe4f0"

    def show_toast(self, message: str, kind: str = "accent") -> None:
        """底部居中浮动胶囊提示：淡入后停留 1.6 秒并自动淡出。"""
        if self._closing or not message or self._capture_mode:
            return
        text = str(message)
        if len(text) > 64:
            text = text[:63] + "…"
        border_rgba, text_color = self._toast_colors(kind)
        self.toast.setStyleSheet(
            "QLabel { background-color: rgba(15, 19, 30, 96%);"
            f" border: 1px solid {border_rgba}; border-radius: 18px;"
            f" color: {text_color}; padding: 9px 20px; font-size: 13px;"
            " font-weight: 600; }"
        )
        self.toast.setText(text)
        self.toast.adjustSize()
        self._position_toast()
        self.toast.show()
        self.toast.raise_()
        self._toast_anim.stop()
        self._toast_phase = "in"
        self._toast_timer.stop()
        self._toast_effect.setOpacity(0.0)
        self._toast_anim.setDuration(160)
        self._toast_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._toast_anim.setStartValue(0.0)
        self._toast_anim.setEndValue(1.0)
        self._toast_anim.start()
        self._toast_timer.start(1600)

    def _position_toast(self) -> None:
        if not hasattr(self, "toast"):
            return
        self.toast.adjustSize()
        parent_w = self._root.width()
        parent_h = self._root.height()
        w = self.toast.width()
        h = self.toast.height()
        x = max(12, (parent_w - w) // 2)
        y = max(70, parent_h - 32 - 14 - h)
        self.toast.move(x, y)

    def _fade_out_toast(self) -> None:
        if self._closing:
            return
        self._toast_anim.stop()
        self._toast_phase = "out"
        self._toast_anim.setDuration(320)
        self._toast_anim.setEasingCurve(QEasingCurve.Type.InCubic)
        self._toast_anim.setStartValue(float(self._toast_effect.opacity()))
        self._toast_anim.setEndValue(0.0)
        self._toast_anim.start()

    def _on_toast_anim_finished(self) -> None:
        if self._toast_phase == "out":
            self.toast.hide()

    # ------------------------------------------------------------------
    # 顶栏底库胶囊 / 后台信号连接 / 剪贴板初始化
    # ------------------------------------------------------------------

    def _set_library_badge(self, teacher_count: int, vector_count: int) -> None:
        self._lib_badge.setText(f"{int(teacher_count):,} 位 · {int(vector_count):,} 向量")

    def _refresh_library_badge_from_meta(self) -> None:
        counts = peek_library_counts()
        if counts is not None:
            self._set_library_badge(counts[0], counts[1])
        elif not self._load_models:
            self._lib_badge.setText("底库未加载")
        else:
            self._lib_badge.setText("底库加载中…")

    def _connect_worker_signals(self) -> None:
        sig = self.worker.signals
        sig.engine_ready.connect(self._on_engine_ready)
        sig.engine_failed.connect(self._on_engine_failed)
        sig.phase_changed.connect(self._on_phase_changed)
        sig.log_message.connect(self._on_worker_log)
        sig.result_ready.connect(self._on_result_ready)
        sig.recognition_failed.connect(self._on_recognition_failed)
        sig.reload_finished.connect(self._on_reload_finished)
        sig.reload_failed.connect(self._on_reload_failed)
        sig.task_finished.connect(self._on_task_finished)

    def _init_clipboard(self) -> None:
        """连接剪贴板 dataChanged 信号（零轮询）并记录启动基线哈希。"""
        self._clipboard = QApplication.clipboard()
        self._record_clipboard_baseline()
        try:
            self._clipboard.dataChanged.connect(self._on_clipboard_data_changed)
        except Exception:
            pass
        self._paste_shortcut = QShortcut(QKeySequence("Ctrl+V"), self)
        self._paste_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._paste_shortcut.activated.connect(self._on_paste_click)

    def _start_backend(self) -> None:
        if not self._load_models:
            self.status_bar.set_backend(None, "", "disabled")
            return
        self.status_bar.set_backend(None, "", "loading")
        self._begin_task()
        self.worker.submit(self._load_engine_task)

    def _load_engine_task(self) -> None:
        """后台任务：加载 3 套 ONNX + FAISS 底库 + 预热并懒加载 SCRFD。"""
        sig = self.worker.signals
        try:
            sig.phase_changed.emit("正在加载 3 套 ONNX / FAISS 底库…")
            engine = KagamiEngine()
            sig.phase_changed.emit("正在加载 SCRFD 人脸检测器…")
            try:
                engine.ensure_face_app()
            except Exception as exc:
                sig.log_message.emit(f"SCRFD 加载失败（仍可使用 112 对齐图）: {exc}")
            sig.engine_ready.emit(engine)
        except Exception as exc:
            sig.engine_failed.emit(str(exc))

    # ------------------------------------------------------------------
    # 后台信号处理
    # ------------------------------------------------------------------

    def _on_phase_changed(self, message: str) -> None:
        if self._closing:
            return
        self.status_bar.set_loading(str(message))

    def _on_worker_log(self, message: str) -> None:
        print(f"[desktop_qt] {message}")
        if not self._closing and message:
            if "SCRFD" in message:
                self.show_toast(str(message), "yellow")
            elif "异常" in message:
                self.show_toast(str(message), "red")

    def _on_engine_ready(self, engine: Any) -> None:
        if self._closing:
            return
        self._engine = engine
        self._engine_ready = True
        self._engine_error = ""
        try:
            self._set_library_badge(int(engine.teacher_count), int(engine.vector_count))
        except Exception:
            pass
        self._refresh_backend_status()
        provider_text = str(getattr(engine, "provider_name", "CPUExecutionProvider"))
        mode_text = str(getattr(engine, "mode_status", ""))
        toast_kind = "yellow" if "降级" in mode_text else "green"
        self.show_toast(f"引擎就绪 · {provider_text} · {mode_text}", toast_kind)
        pending = self._pending_request
        self._pending_request = None
        if pending is not None:
            kind, payload, source = pending
            if kind == "path":
                self._submit_path(payload, source=source)
            elif kind == "image":
                self._submit_image_bgr(payload, source=source)

    def _on_engine_failed(self, message: str) -> None:
        if self._closing:
            return
        self._engine_ready = False
        self._engine = None
        self._engine_error = str(message)
        self._pending_request = None
        self._refresh_backend_status()
        self.show_toast(f"引擎加载失败：{message}", "red")
        print(f"[desktop_qt] 引擎加载失败: {message}", file=sys.stderr)
        if self._self_test_requested and self._screenshot_path:
            QTimer.singleShot(500, self._capture_screenshot)

    def _on_task_finished(self) -> None:
        self._busy_count = max(0, self._busy_count - 1)
        if self._busy_count == 0:
            self.progress.stop()

    def _on_result_ready(self, req_id: int, prepared: Any, result: Any, source: str) -> None:
        if self._closing:
            return
        if int(req_id) != self._req_seq:
            return  # 丢弃过期结果，避免快速连截时界面闪回
        if not isinstance(prepared, PreparedQuery) or not isinstance(result, RecognitionResult):
            return
        self._apply_result(prepared, result, str(source))

    def _on_recognition_failed(self, req_id: int, message: str, source: str) -> None:
        if self._closing:
            return
        if int(req_id) != self._req_seq:
            return
        print(f"[desktop_qt] 识别失败: {message}", file=sys.stderr)
        self.show_toast(f"识别失败：{message}", "red")
        if str(source) == "self-test" and self._screenshot_path:
            QTimer.singleShot(500, self._capture_screenshot)

    def _on_reload_finished(self, summary: Any) -> None:
        if self._closing:
            return
        data = summary if isinstance(summary, dict) else {}
        teacher_count = int(data.get("teacher_count", 0) or 0)
        vector_count = int(data.get("vector_count", 0) or 0)
        if teacher_count > 0 and vector_count > 0:
            self._set_library_badge(teacher_count, vector_count)
        self._refresh_backend_status()
        degraded = bool(data.get("degraded", False))
        if degraded:
            note = str(data.get("degraded_note", "") or "")
            self.show_toast(
                f"底库已热重载：{teacher_count} 位" + (f"（{note}）" if note else ""),
                "yellow",
            )
        else:
            self.show_toast(f"底库已热重载：{teacher_count} 位", "green")

    def _on_reload_failed(self, message: str) -> None:
        if self._closing:
            return
        print(f"[desktop_qt] 刷新底库失败: {message}", file=sys.stderr)
        self.show_toast(f"刷新底库失败：{message}", "red")

    # ------------------------------------------------------------------
    # 任务计数 / 提交识图
    # ------------------------------------------------------------------

    def _begin_task(self) -> None:
        self._busy_count += 1
        self.progress.start()

    def _new_request_id(self) -> int:
        self._req_seq += 1
        self.worker.set_latest_request(self._req_seq)
        return self._req_seq

    def _is_loading(self) -> bool:
        return bool(self._load_models and not self._engine_ready and not self._engine_error)

    def _pre_submit_check(self, source: str) -> bool:
        if self._engine_ready and self._engine is not None:
            return True
        if self._is_loading():
            return True
        if not self._load_models:
            self.show_toast("当前以 --no-load-models 启动，未加载模型", "yellow")
            print("[desktop_qt] 未加载模型，无法识图")
        elif self._engine_error:
            self.show_toast(f"引擎不可用：{self._engine_error}", "red")
        else:
            self.show_toast("引擎尚未就绪，请稍候…", "yellow")
        return False

    def _queue_pending(self, kind: str, payload: Any, source: str) -> None:
        """模型加载期间暂存一次输入，引擎就绪后自动识别。"""
        # CLI 自检图片优先级最高，避免被加载期间的剪贴板事件覆盖
        if (
            self._pending_request is not None
            and self._pending_request[2] == "self-test"
            and source != "self-test"
        ):
            return
        self._pending_request = (kind, payload, source)
        if source != "self-test":
            self.show_toast("模型加载中，完成后将自动识别…", "accent")

    def _submit_path(self, path: str | Path, source: str) -> None:
        """提交本地图片路径到后台线程识别（UI 线程不保留原图）。"""
        if self._closing:
            return
        if not self._pre_submit_check(source):
            return
        path_str = str(path)
        if not self._engine_ready or self._engine is None:
            self._queue_pending("path", path_str, source)
            return
        engine = self._engine
        mode = self._mode
        aligned = self._already_aligned
        req_id = self._new_request_id()

        def task() -> None:
            try:
                img = imread_unicode(Path(path_str))
                prepared = engine.prepare_query(img, already_aligned=aligned)
                del img  # 立即释放原片整帧引用
                result = engine.recognize_prepared(prepared, mode=mode, face_index=0)
                self.worker.signals.result_ready.emit(req_id, prepared, result, source)
            except Exception as exc:
                self.worker.signals.recognition_failed.emit(req_id, str(exc), source)

        self._begin_task()
        self.worker.submit(task, req_id=req_id)

    def _submit_image_bgr(self, img_bgr: np.ndarray, source: str) -> None:
        """提交内存中的 BGR 图像（剪贴板 / 拖拽像素）到后台线程识别。"""
        if self._closing:
            return
        if not self._pre_submit_check(source):
            return
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            self.show_toast("无效的图像输入", "red")
            return
        if not self._engine_ready or self._engine is None:
            self._queue_pending("image", img_bgr, source)
            return
        engine = self._engine
        mode = self._mode
        aligned = self._already_aligned
        holder: list[np.ndarray | None] = [np.ascontiguousarray(img_bgr)]
        req_id = self._new_request_id()

        def task() -> None:
            img = holder[0]
            holder[0] = None
            try:
                if img is None:
                    raise ValueError("图像数据为空")
                prepared = engine.prepare_query(img, already_aligned=aligned)
                img = None
                result = engine.recognize_prepared(prepared, mode=mode, face_index=0)
                self.worker.signals.result_ready.emit(req_id, prepared, result, source)
            except Exception as exc:
                self.worker.signals.recognition_failed.emit(req_id, str(exc), source)

        self._begin_task()
        self.worker.submit(task, req_id=req_id)

    def _dispatch_prepared(
        self, prepared: PreparedQuery, face_index: int, source: str
    ) -> None:
        """对已安全裁切的 PreparedQuery 重新识图（切换人脸 / 切换档位）。"""
        if self._closing or not self._engine_ready or self._engine is None:
            return
        engine = self._engine
        mode = self._mode
        idx = int(face_index)
        req_id = self._new_request_id()

        def task() -> None:
            try:
                result = engine.recognize_prepared(prepared, mode=mode, face_index=idx)
                self.worker.signals.result_ready.emit(req_id, prepared, result, source)
            except Exception as exc:
                self.worker.signals.recognition_failed.emit(req_id, str(exc), source)

        self._begin_task()
        self.worker.submit(task, req_id=req_id)

    # ------------------------------------------------------------------
    # 结果渲染
    # ------------------------------------------------------------------

    def _apply_result(
        self, prepared: PreparedQuery, result: RecognitionResult, source: str
    ) -> None:
        self._prepared = prepared
        num_faces = len(prepared.faces) if prepared is not None else 0
        if result.selected_face_idx >= 0 and num_faces > 0:
            self._current_face_idx = min(int(result.selected_face_idx), num_faces - 1)
        else:
            self._current_face_idx = 0
        self._last_result = result
        self._last_recognize_time = datetime.now().strftime("%H:%M:%S")
        self.status_bar.set_last_time(self._last_recognize_time)

        has_face = result.query_head_bgr is not None and not result.error
        has_candidates = bool(result.candidates)
        tier = result.tier if result.tier in TIER_COLORS else "red"
        tier_color = TIER_COLORS[tier]

        # 左上预览：只画 256×256 纯人头；无脸只展示防社死拦截提示
        if has_face and result.query_head_bgr is not None:
            self.preview_widget.set_image_bgr(result.query_head_bgr)
        else:
            self.preview_widget.set_no_face()
        self.preview_card.set_drag_hover(False)

        # 多人脸切换胶囊
        if num_faces > 1:
            self.face_switch.set_state(self._current_face_idx, num_faces)
            self._show_face_switch()
        else:
            self._hide_face_switch()

        # 三段判定横幅 + 阈值标尺
        self.ruler.set_thresholds(result.yellow_tau, result.green_tau)
        note_suffix = f" · {result.note}" if result.note else ""
        if not has_face:
            self.verdict_card.set_state(
                "red",
                "查无此人 / 未知",
                "防社死已拦截原图 · 可勾选「112对齐」重试",
                "RED",
            )
            self.ruler.set_result(None, None)
        else:
            if tier == "green":
                self.verdict_card.set_state(
                    "green", "高置信锁定", "特征高度吻合，可直接采信" + note_suffix, "GREEN"
                )
            elif tier == "yellow":
                self.verdict_card.set_state(
                    "yellow",
                    "疑似 · 建议核对",
                    "相似度接近判定阈值，建议人工复核 Top-5" + note_suffix,
                    "YELLOW",
                )
            else:
                self.verdict_card.set_state(
                    "red",
                    "查无此人 / 未知",
                    "联合得分低于阈值，底库中未找到可靠匹配" + note_suffix,
                    "RED",
                )
            self.ruler.set_result(float(result.joint_score), tier)

        # 2×2 KPI
        if not has_face:
            self.kpi_joint.set_value("--", "", MUTED, None)
            self.kpi_top1.set_value("--", "", MUTED, None)
            self.kpi_margin.set_value("--", "", MUTED, None)
            self.kpi_time.set_value("--", f"检 {result.det_ms:.1f}ms", MUTED, None)
        else:
            self.kpi_joint.set_value(f"{result.joint_score:.4f}", "", tier_color, tier)
            if has_candidates:
                self.kpi_top1.set_value(
                    f"{result.top1_sim:.4f}",
                    f"{result.top1_sim * 100.0:.1f}%",
                    TEXT,
                    None,
                )
                self.kpi_margin.set_value(f"{result.margin:.4f}", "", TEXT, None)
            else:
                self.kpi_top1.set_value("--", "", MUTED, None)
                self.kpi_margin.set_value("--", "", MUTED, None)
            if result.error and result.num_faces_detected == 0:
                self.kpi_time.set_value("--", f"检 {result.det_ms:.1f}ms", MUTED, None)
            else:
                fast = float(result.embed_ms) < 50.0
                self.kpi_time.set_value(
                    f"{result.embed_ms:.1f} ms",
                    f"检 {result.det_ms:.1f}ms",
                    GREEN if fast else YELLOW,
                    None,
                )

        # 复制按钮与 Top-5 卡片
        self._btn_copy_zh.setEnabled(has_candidates)
        self._btn_copy_jp.setEnabled(has_candidates)
        self._update_cards(result, tier if has_face else None)

        if source == "clipboard":
            self._maybe_raise_window()
        if source == "self-test" and self._screenshot_path:
            QTimer.singleShot(300, self._capture_screenshot)

    def _update_cards(self, result: RecognitionResult, tier: str | None) -> None:
        self._card_candidates = list(result.candidates[:5])
        for i, card in enumerate(self.cards):
            if i < len(self._card_candidates):
                cand = self._card_candidates[i]
                avatar = self._get_avatar_pixmap(cand.preview_head_path)
                card.set_candidate(cand, tier if i == 0 else None, avatar)
            else:
                card.clear_candidate()

    def _get_avatar_pixmap(self, path: str | None) -> QPixmap | None:
        """加载并缓存 74×74 纯人头头像（OrderedDict LRU，上限 256 条）。"""
        if not path:
            return None
        if path in self._avatar_cache:
            self._avatar_cache.move_to_end(path)
            return self._avatar_cache[path]
        pix: QPixmap | None = None
        try:
            p = Path(path)
            if p.is_file():
                img = imread_unicode(p)
                h, w = img.shape[:2]
                side = max(1, min(h, w))
                x0 = (w - side) // 2
                y0 = (h - side) // 2
                crop = img[y0 : y0 + side, x0 : x0 + side]
                resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
                pix = bgr_to_pixmap(resized)
                if pix.isNull():
                    pix = None
        except Exception:
            pix = None
        self._avatar_cache[path] = pix
        while len(self._avatar_cache) > 256:
            self._avatar_cache.popitem(last=False)
        return pix

    def _refresh_backend_status(self) -> None:
        if self._engine_ready and self._engine is not None:
            provider = str(self._engine.provider_name)
            if self._mode == "ensemble":
                mode_text = str(self._engine.mode_status)
            else:
                mode_text = "V2 单模极速 (k4)"
            self.status_bar.set_backend(provider, mode_text, "ready")
        elif self._engine_error:
            self.status_bar.set_backend(None, "", "error")
        elif not self._load_models:
            self.status_bar.set_backend(None, "", "disabled")
        else:
            self.status_bar.set_backend(None, "", "loading")

    # ------------------------------------------------------------------
    # 档位 / 开关切换
    # ------------------------------------------------------------------

    def _set_mode(self, mode: str) -> None:
        if self._closing or mode not in ("ensemble", "single"):
            return
        if mode == self._mode:
            self._refresh_mode_buttons()
            return
        self._mode = mode
        self._refresh_mode_buttons()
        self._refresh_backend_status()
        label = "V2 双模满配" if mode == "ensemble" else "V2 单模极速"
        self.show_toast(f"已切换引擎档位：{label}", "accent")
        if self._prepared is not None and self._engine_ready and self._engine is not None:
            self._dispatch_prepared(self._prepared, self._current_face_idx, "mode")
        else:
            self._apply_mode_default_thresholds()

    def _on_topmost_toggled(self, checked: bool) -> None:
        if self._closing:
            return
        checked = bool(checked)
        was_visible = self.isVisible()
        try:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, checked)
            if was_visible:
                self.show()
            if checked:
                self.raise_()
                self.activateWindow()
        except Exception:
            pass
        self.show_toast("窗口置顶：开启" if checked else "窗口置顶：关闭", "accent")

    def _on_aligned_toggled(self, checked: bool) -> None:
        if self._closing:
            return
        self._already_aligned = bool(checked)
        if self._already_aligned:
            self.show_toast("112对齐 模式：开启（仅对下一次识图生效）", "accent")
        else:
            self.show_toast("112对齐 模式：关闭", "accent")

    def _on_clipboard_toggled(self, checked: bool) -> None:
        if self._closing:
            return
        self._clip_enabled = bool(checked)
        if self._clip_enabled:
            # 开启时记录当前剪贴板基线，避免立刻弹出旧截图
            self._record_clipboard_baseline()
        else:
            self._last_clip_hash = None
        self.status_bar.set_clipboard(self._clip_enabled)
        if self._clip_enabled:
            self.show_toast("剪贴板监听：开启（Win+Shift+S 自动识别）", "green")
        else:
            self.show_toast("剪贴板监听：关闭", "yellow")

    # ------------------------------------------------------------------
    # 剪贴板监听（零轮询，dataChanged 信号 + 120ms 防抖）
    # ------------------------------------------------------------------

    def _inspect_clipboard(self) -> tuple[str | None, str | None, Any]:
        """轻量读取剪贴板并返回 (内容签名哈希, 类型 path/image, 载荷)。"""
        try:
            clipboard = QApplication.clipboard()
            mime = clipboard.mimeData()
        except Exception:
            return None, None, None
        if mime is None:
            return None, None, None
        try:
            if mime.hasUrls():
                for url in mime.urls():
                    if not url.isLocalFile():
                        continue
                    p = Path(url.toLocalFile())
                    if p.suffix.lower() not in IMAGE_EXTS:
                        continue
                    try:
                        if not p.is_file():
                            continue
                        stat = p.stat()
                        sig = f"path|{p.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
                    except OSError:
                        continue
                    digest = hashlib.md5(
                        sig.encode("utf-8", errors="ignore")
                    ).hexdigest()
                    return digest, "path", str(p)
            if mime.hasImage():
                data = mime.imageData()
                if data is None:
                    return None, None, None
                qimg = data.toImage() if isinstance(data, QPixmap) else data
                if not isinstance(qimg, QImage) or qimg.isNull():
                    return None, None, None
                qimg = qimg.copy()
                thumb = qimg.scaled(
                    64,
                    64,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                ).convertToFormat(QImage.Format.Format_RGBA8888)
                bits = bytes(thumb.constBits())
                sig = f"img|{qimg.width()}x{qimg.height()}|".encode("ascii") + bits
                digest = hashlib.md5(sig).hexdigest()
                return digest, "image", qimg
        except Exception:
            return None, None, None
        return None, None, None

    def _record_clipboard_baseline(self) -> None:
        """记录当前剪贴板内容哈希基线，启动 / 重新开启监听时绝不误弹旧图。"""
        try:
            digest, _kind, _payload = self._inspect_clipboard()
            self._last_clip_hash = digest
        except Exception:
            self._last_clip_hash = None

    def _on_clipboard_data_changed(self) -> None:
        if self._closing or not self._clip_enabled:
            return
        # Windows 截图工具会连续写两次剪贴板：120ms 短防抖 + 哈希去重
        QTimer.singleShot(120, self._handle_clipboard_change)

    def _handle_clipboard_change(self) -> None:
        self._process_clipboard(manual=False)

    def _process_clipboard(self, manual: bool = False) -> None:
        if self._closing:
            return
        if not manual and not self._clip_enabled:
            return
        # 自动化截图自检期间忽略后台剪贴板事件，保证结果与截图时序确定
        if not manual and self._capture_mode and self._self_test_requested:
            return
        try:
            digest, kind, payload = self._inspect_clipboard()
        except Exception as exc:
            if manual:
                self.show_toast(f"读取剪贴板失败：{exc}", "red")
            return
        if digest is None or kind is None:
            if manual:
                self.show_toast(
                    "剪贴板里没有图片（Win+Shift+S 或复制图片文件）", "yellow"
                )
            else:
                # 剪贴板变成文本 / 空内容时清空基线，保证之后再次复制同一张图也能触发
                self._last_clip_hash = None
            return
        if not manual and digest == self._last_clip_hash:
            return
        self._last_clip_hash = digest
        if kind == "path":
            if not self._pre_submit_check("clipboard"):
                return
            ready = bool(self._engine_ready and self._engine is not None)
            self._submit_path(str(payload), source="clipboard")
            if ready:
                self.show_toast("检测到剪贴板图片文件，正在识别…", "accent")
            return
        if kind == "image":
            if not self._pre_submit_check("clipboard"):
                return
            try:
                bgr = qimage_to_bgr(payload)
            except Exception as exc:
                self.show_toast(f"转换剪贴板图片失败：{exc}", "red")
                return
            ready = bool(self._engine_ready and self._engine is not None)
            self._submit_image_bgr(bgr, source="clipboard")
            if ready:
                self.show_toast("检测到新截图，正在识别…", "accent")

    def _on_paste_click(self, _checked: bool = False) -> None:
        if self._closing:
            return
        self._process_clipboard(manual=True)

    # ------------------------------------------------------------------
    # 打开文件 / 热重载底库
    # ------------------------------------------------------------------

    def _on_open_image(self, _checked: bool = False) -> None:
        if self._closing:
            return
        if not self._load_models:
            self.show_toast("当前以 --no-load-models 启动，未加载模型", "yellow")
            return
        if self._engine_error:
            self.show_toast(f"引擎不可用：{self._engine_error}", "red")
            return
        try:
            path, _selected = QFileDialog.getOpenFileName(
                self,
                "选择要识别的图片",
                "",
                "图片文件 (*.jpg *.jpeg *.png *.webp *.bmp);;所有文件 (*.*)",
            )
        except Exception as exc:
            self.show_toast(f"打开文件对话框失败：{exc}", "red")
            return
        if path:
            self._submit_path(path, source="open")

    def _on_refresh_gallery(self, _checked: bool = False) -> None:
        if self._closing:
            return
        if not self._load_models:
            self.show_toast("当前以 --no-load-models 启动，无法刷新底库", "yellow")
            return
        if not self._engine_ready or self._engine is None:
            self.show_toast("引擎尚未就绪，无法刷新底库", "yellow")
            return
        engine = self._engine
        self.show_toast("正在热重载底库（FAISS + gallery_meta.json）…", "accent")

        def task() -> None:
            try:
                summary = engine.reload_gallery(force_models=False)
                self.worker.signals.reload_finished.emit(summary)
            except Exception as exc:
                self.worker.signals.reload_failed.emit(str(exc))

        self._begin_task()
        self.worker.submit(task)

    # ------------------------------------------------------------------
    # 多人脸切换
    # ------------------------------------------------------------------

    def _show_face_switch(self) -> None:
        if self._face_switch_visible:
            return
        self._face_switch_visible = True
        self._face_effect.setOpacity(0.0)
        self.face_switch.setVisible(True)
        if self._face_switch_anim is None:
            self._face_switch_anim = QPropertyAnimation(self._face_effect, b"opacity", self)
        self._face_switch_anim.stop()
        self._face_switch_anim.setDuration(220)
        self._face_switch_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._face_switch_anim.setStartValue(0.0)
        self._face_switch_anim.setEndValue(1.0)
        self._face_switch_anim.start()

    def _hide_face_switch(self) -> None:
        if self._face_switch_anim is not None:
            self._face_switch_anim.stop()
        self._face_effect.setOpacity(1.0)
        self._face_switch_visible = False
        self.face_switch.setVisible(False)

    def _on_face_prev(self) -> None:
        self._step_face(-1)

    def _on_face_next(self) -> None:
        self._step_face(1)

    def _step_face(self, delta: int) -> None:
        if self._closing or self._prepared is None:
            return
        num = len(self._prepared.faces)
        if num <= 1:
            return
        self._current_face_idx = (self._current_face_idx + int(delta)) % num
        self.face_switch.set_state(self._current_face_idx, num)
        self._dispatch_prepared(self._prepared, self._current_face_idx, "switch")

    # ------------------------------------------------------------------
    # 复制姓名 / 打开纯人头目录
    # ------------------------------------------------------------------

    def _copy_to_clipboard(self, text: str, success_message: str | None = None) -> None:
        text = str(text or "")
        if not text:
            return
        try:
            QApplication.clipboard().setText(text)
        except Exception as exc:
            self.show_toast(f"复制失败：{exc}", "red")
            return
        self.show_toast(success_message or f"已复制「{text}」✓", "green")

    def _on_top_copy(self, jp: bool) -> None:
        if self._last_result is None or not self._last_result.candidates:
            self.show_toast("暂无可复制的识别结果", "yellow")
            return
        cand = self._last_result.candidates[0]
        text = (
            (cand.name_jp if jp else cand.name_zh)
            or cand.name_jp
            or cand.name_zh
            or cand.folder
        )
        if not text:
            self.show_toast("该候选没有可复制的姓名", "yellow")
            return
        label = "日文名" if jp else "中文名"
        self._copy_to_clipboard(text, f"已复制{label}「{text}」✓")

    def _on_card_copy(self, index: int) -> None:
        if index < 0 or index >= len(self._card_candidates):
            return
        cand = self._card_candidates[index]
        text = cand.name_jp or cand.name_zh or cand.folder
        if not text:
            return
        if cand.name_jp and cand.name_zh and cand.name_zh != cand.name_jp:
            message = f"已复制「{cand.name_jp}」· {cand.name_zh} ✓"
        else:
            message = f"已复制「{text}」✓"
        self._copy_to_clipboard(text, message)

    def _on_open_heads(self, index: int) -> None:
        """打开该老师的纯人头目录（严格限制在 data/raw_faces_clean/_heads 内）。"""
        if index < 0 or index >= len(self._card_candidates):
            return
        cand = self._card_candidates[index]
        folder = str(cand.folder or "").strip()
        if not folder:
            self.show_toast("该候选缺少纯人头目录名", "yellow")
            return
        try:
            heads_root_resolved = HEADS_ROOT.resolve()
            target = (HEADS_ROOT / folder).resolve()
            # 二次确认目标严格位于 _heads 内，绝不打开原片 / 完整净图目录
            if target == heads_root_resolved or heads_root_resolved not in target.parents:
                self.show_toast("拒绝打开非纯人头目录", "red")
                return
        except Exception:
            self.show_toast("无法解析纯人头目录路径", "red")
            return
        if not target.is_dir():
            self.show_toast(f"该老师暂无纯人头目录：{cand.folder}", "yellow")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(target))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
        except Exception as exc:
            self.show_toast(f"打开纯人头目录失败：{exc}", "red")
            return
        self.show_toast(f"已打开纯人头目录：{cand.folder}", "accent")

    # ------------------------------------------------------------------
    # 原生 Qt 拖拽识图
    # ------------------------------------------------------------------

    @staticmethod
    def _mime_has_supported_image(mime: Any) -> bool:
        if mime is None:
            return False
        try:
            if mime.hasUrls():
                for url in mime.urls():
                    if not url.isLocalFile():
                        continue
                    p = Path(url.toLocalFile())
                    if p.suffix.lower() in IMAGE_EXTS and p.is_file():
                        return True
            if mime.hasImage():
                return True
        except Exception:
            return False
        return False

    def _set_drag_hover(self, active: bool) -> None:
        active = bool(active)
        if active == self._drag_active:
            return
        self._drag_active = active
        self.preview_card.set_drag_hover(active)

    def _handle_drop_mime(self, mime: Any) -> None:
        if mime is None:
            return
        try:
            if mime.hasUrls():
                for url in mime.urls():
                    if not url.isLocalFile():
                        continue
                    p = Path(url.toLocalFile())
                    if p.suffix.lower() in IMAGE_EXTS and p.is_file():
                        self._submit_path(str(p), source="drop")
                        return
            if mime.hasImage():
                data = mime.imageData()
                if data is None:
                    return
                qimg = data.toImage() if isinstance(data, QPixmap) else data
                if not isinstance(qimg, QImage) or qimg.isNull():
                    self.show_toast("无法读取拖入的图片", "red")
                    return
                bgr = qimage_to_bgr(qimg.copy())
                self._submit_image_bgr(bgr, source="drop")
                return
        except Exception as exc:
            self.show_toast(f"拖入图片识别失败：{exc}", "red")
            return
        self.show_toast("仅支持 JPG / PNG / WEBP / BMP 图片", "yellow")

    def _on_drag_enter_or_move(self, event: Any) -> None:
        mime = event.mimeData()
        if self._mime_has_supported_image(mime):
            self._set_drag_hover(True)
            event.acceptProposedAction()
        else:
            self._set_drag_hover(False)
            event.ignore()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self._on_drag_enter_or_move(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        self._on_drag_enter_or_move(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drag_hover(False)
        event.accept()

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_hover(False)
        mime = event.mimeData()
        if self._mime_has_supported_image(mime):
            event.acceptProposedAction()
            self._handle_drop_mime(mime)
        else:
            event.ignore()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """全局事件过滤：拖拽悬停/释放无论落在哪个子控件上都由主窗口统一接管。"""
        if self._closing:
            return super().eventFilter(watched, event)
        etype = event.type()
        if etype in (
            QEvent.Type.DragEnter,
            QEvent.Type.DragMove,
            QEvent.Type.DragLeave,
            QEvent.Type.Drop,
        ):
            if isinstance(watched, QWidget) and watched.window() is self:
                if etype == QEvent.Type.DragLeave:
                    self._set_drag_hover(False)
                    return False
                mime = event.mimeData()
                if etype in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
                    if self._mime_has_supported_image(mime):
                        self._set_drag_hover(True)
                        event.acceptProposedAction()
                        return True
                    self._set_drag_hover(False)
                    return False
                # Drop
                self._set_drag_hover(False)
                if self._mime_has_supported_image(mime):
                    event.acceptProposedAction()
                    self._handle_drop_mime(mime)
                    return True
                return False
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------
    # 启动 / 自检 / 截图 / 冒烟退出
    # ------------------------------------------------------------------

    def startup(self) -> None:
        """窗口 show() 之后调用：挂载自检图片、截图看门狗与冒烟退出计时器。"""
        if self._startup_done:
            return
        self._startup_done = True
        if self._self_test_image:
            path = Path(self._self_test_image)
            if not path.is_file():
                msg = f"自检图片不存在: {path}"
                print(f"[self-test-image] {msg}", file=sys.stderr)
                self.show_toast(f"自检图片不存在：{path.name}", "red")
                self.verdict_card.set_state(
                    "red", "查无此人 / 未知", "自检图片不存在或无法读取", "RED"
                )
                if self._screenshot_path:
                    QTimer.singleShot(600, self._capture_screenshot)
            elif not self._load_models:
                print(
                    "[self-test-image] 已指定 --no-load-models，跳过自检识图",
                    file=sys.stderr,
                )
                self.show_toast("已跳过自检识图（--no-load-models）", "yellow")
                if self._screenshot_path:
                    QTimer.singleShot(500, self._capture_screenshot)
            elif self._engine_ready and self._engine is not None:
                self._submit_path(path, source="self-test")
            elif self._engine_error:
                self.show_toast(f"引擎加载失败：{self._engine_error}", "red")
                if self._screenshot_path:
                    QTimer.singleShot(500, self._capture_screenshot)
            else:
                # 引擎仍在后台加载：挂入待处理队列，engine_ready 后自动识别
                self._pending_request = ("path", str(path), "self-test")
        if self._screenshot_path:
            QTimer.singleShot(180000, self._screenshot_watchdog)
            if not self._self_test_image:
                QTimer.singleShot(600, self._capture_screenshot)
        if self._smoke_gui and not self._screenshot_path:
            QTimer.singleShot(1500, self._smoke_close)

    def _capture_screenshot(self) -> None:
        if self._closing or self._screenshot_done or not self._screenshot_path:
            return
        self._screenshot_done = True
        out = Path(self._screenshot_path)
        ok = False
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            pixmap = self.grab()
            ok = bool(pixmap.save(str(out), "PNG"))
            if ok:
                print(
                    f"[screenshot] 已保存: {out.resolve()} "
                    f"({pixmap.width()}x{pixmap.height()})"
                )
            else:
                print(f"[screenshot] 保存失败: {out}", file=sys.stderr)
        except Exception as exc:
            print(f"[screenshot] 截图异常: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
        self._exit_code = 0 if ok else 1
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _screenshot_watchdog(self) -> None:
        if self._screenshot_done or self._closing or not self._screenshot_path:
            return
        print("[screenshot] 等待超时，按当前界面截图退出", file=sys.stderr)
        self._capture_screenshot()

    def _smoke_close(self) -> None:
        if self._closing:
            return
        print("[smoke-gui] 1.5 秒计时结束，正在安全退出…")
        self.close()

    def _maybe_raise_window(self) -> None:
        """剪贴板新截图识别完成且窗口在后台时，轻轻抬到前台提醒。"""
        if self._closing:
            return
        try:
            if self.isMinimized():
                self.showNormal()
            if not self.isActiveWindow():
                self.raise_()
                self.activateWindow()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 窗口事件 / 深色标题栏 / 退出清理
    # ------------------------------------------------------------------

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "toast") and self.toast.isVisible():
            self._position_toast()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._apply_dark_titlebar()

    def _apply_dark_titlebar(self) -> None:
        """Windows 10/11 深色标题栏：DwmSetWindowAttribute(20)，失败回退属性 19。"""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            if not hwnd:
                return
            dwmapi = ctypes.windll.dwmapi
            dark = ctypes.c_int(1)
            result = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(20),
                ctypes.byref(dark),
                ctypes.c_uint(ctypes.sizeof(dark)),
            )
            if result != 0:
                dwmapi.DwmSetWindowAttribute(
                    ctypes.c_void_p(hwnd),
                    ctypes.c_uint(19),
                    ctypes.byref(dark),
                    ctypes.c_uint(ctypes.sizeof(dark)),
                )
            # Win11 专属：标题栏 / 边框颜色无缝融入 #0f121b / #1f2536（老系统失败自动忽略）
            try:
                caption = ctypes.c_int(0x001B120F)  # COLORREF: #0f121b -> 0x00BBGGRR
                border = ctypes.c_int(0x0036251F)   # COLORREF: #1f2536 -> 0x00BBGGRR
                dwmapi.DwmSetWindowAttribute(
                    ctypes.c_void_p(hwnd),
                    ctypes.c_uint(35),
                    ctypes.byref(caption),
                    ctypes.c_uint(ctypes.sizeof(caption)),
                )
                dwmapi.DwmSetWindowAttribute(
                    ctypes.c_void_p(hwnd),
                    ctypes.c_uint(34),
                    ctypes.byref(border),
                    ctypes.c_uint(ctypes.sizeof(border)),
                )
            except Exception:
                pass
        except Exception:
            pass

    @property
    def exit_code(self) -> int | None:
        """截图模式下的进程退出码（0 成功 / 1 截图保存失败）。"""
        return self._exit_code

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._closing:
            super().closeEvent(event)
            return
        self._closing = True
        try:
            self._toast_timer.stop()
            self._toast_anim.stop()
        except Exception:
            pass
        try:
            self.progress.stop()
        except Exception:
            pass
        try:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
                app.clipboard().dataChanged.disconnect(self._on_clipboard_data_changed)
        except Exception:
            pass
        try:
            self.worker.stop()
        except Exception:
            pass
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def _configure_stdio_utf8() -> None:
    """尽量将标准输出 / 错误流切换为 UTF-8，避免 Windows 控制台输出中文 / 日文失败。

    若以 pythonw 等无控制台方式启动导致 stdout / stderr 为 None，则重定向到空设备，
    保证后台线程内的 print 不会抛异常。
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            try:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
            except Exception:
                pass
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="Kagami4Actress PySide6 (Qt 6) 高颜值桌面端识图神器（暗色 · 樱粉微光）"
    )
    parser.add_argument(
        "--mode",
        choices=("ensemble", "single"),
        default="ensemble",
        help="引擎档位：ensemble=V2 双模满配（默认），single=V2 单模极速 k4",
    )
    parser.add_argument(
        "--no-clipboard",
        action="store_true",
        help="禁用默认开启的剪贴板监听",
    )
    parser.add_argument(
        "--no-load-models",
        action="store_true",
        help="跳过后台模型加载（纯界面预览 / GUI 冒烟）",
    )
    parser.add_argument(
        "--self-test-image",
        metavar="PATH",
        default=None,
        help="GUI 启动后自动加载指定图片识别并渲染到界面（便于截图预览）",
    )
    parser.add_argument(
        "--already-aligned",
        action="store_true",
        help="输入已是 112×112 对齐纯人脸（同时初始勾选“112对齐”）",
    )
    parser.add_argument(
        "--screenshot",
        metavar="OUT_PNG",
        default=None,
        help="界面渲染完成后用 window.grab().save() 保存 PNG 并自动退出码 0",
    )
    parser.add_argument(
        "--smoke-gui",
        action="store_true",
        help="构建完整 GUI 1.5 秒后安全退出（验证无控件 / 线程 / Win32 崩溃）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """程序主入口：解析 CLI -> 构建 QApplication 与主窗口 -> 进入事件循环。"""
    _configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        app = QApplication([sys.argv[0] if sys.argv else "desktop_qt.py"])
        app.setStyle("Fusion")
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        app.setPalette(make_dark_palette())
        app.setFont(make_font(10.0))
        window = MainWindow(
            mode=args.mode,
            clipboard_enabled=not bool(args.no_clipboard),
            load_models=not bool(args.no_load_models),
            already_aligned=bool(args.already_aligned),
            self_test_image=args.self_test_image,
            screenshot_path=args.screenshot,
            smoke_gui=bool(args.smoke_gui),
        )
        window.show()
        window.startup()
        code = int(app.exec())
        if window.exit_code is not None:
            code = int(window.exit_code)
        if args.smoke_gui:
            print("[smoke-gui] OK: GUI 已安全构建并退出")
        return code
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(f"[desktop_qt] 启动失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
