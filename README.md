# Kagami4Actress

基于 **AdaFace (IR-101) + Sub-center ArcFace/AdaFace** 微调训练的女优人脸识别模型，训练集为包含23k+大头的个人私有集，导出为 **FP16 ONNX + FAISS** 向量底库，暂包含541名女优，并封装成了exe。在私有高难测试集上达成95%+一选率，99%+召回率，破坏性图片测试中达到50%+一选率，65%+召回率

> 本仓库开源**完整代码、训练配置、Colab 批量训练 Notebook、所有训练日志与实验分析报告**，以及模型权重分发说明，最终及中间所有模型权重已上传release；不包含**训练集**、**测试集**

---

## 核心特性

- **双档位离线推理（RTX 3080 Ti 实测）**：
  - **三模满配档（默认）**：`R5_exp05a` + `R5_exp05b` + `AdaFace IR-101`（权重 `0.4 / 0.4 / 0.2`），`batch=2` 并行水平翻转 TTA，稳态 **`25.97 ms`**（p95 `27.31 ms`）。
  - **单模极速档**：`R5_exp05a`，`batch=2` 并行 TTA，稳态 **`8.63 ms`**（p95 `9.13 ms`）。
- **高精度与低误识拒识**：
  - 引入 **Top-1 / Top-2 Margin 联合得分** `S = top1_sim + 0.2 × (top1_sim - top2_sim)`，配合三段式阈值（绿灯自动锁定 / 黄灯人工复核 / 红灯未知拒识）。
  - 在 314 题高难度验证集（Track A：正样本 236 / 未知路人 78）上，绿灯未知误放行率仅 **`1.28%`（1/78）**。
- **零重训增量扩库**：通过 `scripts/05_add_teacher.py` 一键新增第 N+1 位目标、补图刷新或安全回滚向量，仅重算目标人物的 `kmeans:3` 原型（其余旧向量 `max_diff = 0.0`）。
- **现代 PySide6 (Qt 6) 桌面端**：
  - `Win+Shift+S` 截图监听（基于 Qt 原生 `clipboard().dataChanged` 信号，零轮询）。
  - 原生拖拽识图 + 多人脸切换 + 自绘三段式发光阈值标尺 + 一键复制姓名 + 底库热重载。
  - **严格隐私预览**：界面仅展示 `256×256` 纯人头安全裁切图与 `_heads` 头像库，无脸图片自动拦截绝不回显原图。
  - 同时保留旧版轻量 `tkinter` 界面（`app/desktop_tool.py`）作为备用入口。

---

## 实验迭代与最终指标

完整 18 组评测记录见 [`experiments/log.csv`](experiments/log.csv)，Round 6 网格搜索明细见 [`experiments/reports/R6_grid_table.csv`](experiments/reports/R6_grid_table.csv)。

### 关键轮次对比（Track A · 314 题 / Track B · 500 题五维破坏）

| 阶段 / 方案 | 说明 | Track A `Top-1` | Track A `Top-5` | `AUROC` | Track B `Top-1` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Round 0 v2 · `glintr100` | 预训练底模 baseline | `76.27%` | `88.98%` | `0.7652` | `32.00%` |
| Round 0 v2 · `AdaFace IR-101` | 预训练底模 baseline | `88.98%` | `95.34%` | `0.8882` | `46.40%` |
| Round 1 v2 · `exp01_base` | `stage3_4`, `lr=2e-5`, `K=3`, `m=0.40` | `90.68%` | `97.88%` | `0.9302` | `50.60%` |
| Round 2 · `exp02c_all_lr1e5` | 全网解冻 `lr=1e-5` 精修 | `92.37%` | `96.61%` | `0.9175` | `52.00%` |
| Round 5 · `exp05a_data_med_e25` | 闭环补图 + 25 轮（`mean`, no TTA） | `95.76%` | `97.88%` | `0.9429` | `52.60%` |
| Round 6 · `05a`（FP16 ONNX + FAISS） | `kmeans:3` + TTA + Margin `α=0.2` | `95.34%` | **`99.15%`** | `0.9553` | `55.80%` |
| **Final · 三模满配（ONNX + FAISS）** | **`05a+05b+adaface_base` (`0.4/0.4/0.2`)** | **`96.19%`** | `98.73%` | **`0.9595`** | `57.20%`* |

> `*` 三模 Track B `57.20%` 来自 R6 网格搜索缓存（`hybrid_mean_km3`）；`kmeans:3` 三模实测 Track A 为 `Top-1 = 96.19%`（227/236）、`Margin AUROC = 0.9595`、`FPR@TPR95 = 23.08%`、`TPR@FPR<2% = 83.05%`、绿灯 `>= 0.4417` 未知误放行 **`1.28%`**（1/78）。

### 最终部署性能（FP16 ONNX + FAISS · RTX 3080 Ti）

| 指标 | 三模满配（默认） | 单模极速（`05a`） |
| :--- | ---: | ---: |
| ONNX 体积（`keep_io_types=True`） | `124.38 MB × 3` | `124.38 MB` |
| PyTorch FP32 vs ONNX FP16 余弦对齐 | `mean = 0.999996` / `min = 0.999993` | `mean = 0.999996` / `min = 0.999993` |
| FAISS 底库体积（541 人 / 1,618 向量） | `3.16 MB × 3` | `3.16 MB` |
| 稳态单图耗时（`batch=2` 并行 TTA） | **`25.97 ms`**（p95 `27.31 ms`） | **`8.63 ms`**（p95 `9.13 ms`） |
| 三段式阈值（绿 / 黄） | `>= 0.4417` / `>= 0.3515` | `>= 0.4533` / `>= 0.3329` |

---

## 目录结构

```text
Kagami4Actress/
├── app/
│   ├── desktop_qt.py          # PySide6 (Qt 6) 旗舰暗色桌面端（默认入口）
│   └── desktop_tool.py        # 后端推理引擎 KagamiEngine + tkinter 备用界面
├── configs/
│   ├── project.example.yaml   # 项目路径配置模板（使用前复制为 project.yaml）
│   └── exp_*.yaml             # Round 1–5 全部训练实验配置
├── data/
│   └── index/                 # 预置 541 位向量底库（.faiss + gallery_meta.json，开箱即用）
├── experiments/
│   ├── log.csv                # 全部实验评测总表
│   ├── colab_outputs/         # Colab 训练日志与 history JSON
│   └── reports/               # JSON / CSV 评测汇总与 Round 6 网格搜索明细
├── models/
│   ├── finetuned/*_history.json # 各轮训练曲线记录（.pt 权重通过 Releases 分发）
│   └── onnx/                  # FP16 ONNX 部署模型（通过 Releases 分发）
├── notebooks/
│   └── colab_batch_train.ipynb # 配置驱动的 Colab 批量微调 Notebook
├── scripts/
│   ├── p1_common.py           # CUDA DLL 初始化、InsightFace 加载与安全裁切
│   ├── adaface_backbone.py    # AdaFace / IResNet 骨干定义与权重加载
│   ├── train_adaface.py       # Sub-center AdaFace/ArcFace 微调训练脚本
│   ├── 01_fetch_and_crop.py   # 多源采集与 5 点仿射对齐裁切
│   ├── 02_cluster_clean.py    # DBSCAN 锁主簇 + K-Means 去重清洗
│   ├── 03_eval_and_report.py  # 双轨评测与错题本生成
│   ├── 04_export_and_index.py # FP16 ONNX 导出 + 三模 FAISS 建库 + 端到端复核
│   ├── 05_add_teacher.py      # 增量新增 / 补图 / 安全回滚入库脚本
│   └── r6_grid_search.py      # 本地零算力 TTA / 融合 / 拒识阈值网格搜索
├── launcher/
│   └── KagamiLauncher.cs      # 轻量 Windows 原生启动器源码
├── Kagami4Actress.exe         # 34.5 KB 无黑框轻量启动器（双击即开）
├── 旧版UI.bat                  # 备用批处理启动脚本（加 --legacy 开 tkinter）
├── requirements.txt
└── LICENSE
```

---

## 模型权重获取说明

本项目 **GitHub Release [`v1.0.0`](https://github.com/Qrispoon/Kagami4Actress/releases/tag/v1.0.0)** 已上传全部 **16 个自训权重**（因 GitHub 单文件 100 MB 限制，不直接放 Git 树内）：

1. **只用识图工具（推荐，下载 3 个 `.onnx` 即可）**：
   - `kagami_r5_05a_fp16.onnx`（124 MB，**必下**，单模极速档只需这 1 个）
   - `kagami_r5_05b_fp16.onnx`（124 MB，三模满配需要）
   - `kagami_adaface_base_fp16.onnx`（124 MB，三模满配需要）
   - 下载后统一放进 **`models/onnx/`** 目录。
2. **仅复现实验 / 继续微调才需下载**：13 个中间 `.pt` 权重（`R1v2_*.pt` ～ `R5_*.pt`，各约 249 MB），放入 `models/finetuned/`。
3. **检脸模型（自动下载）**：首次识别非对齐截图时，`InsightFace` 会自动将 `buffalo_l`（SCRFD）下载至 `models/insightface/models/buffalo_l/`；若网络受限，可自行下载解压到该目录。

---

## 快速开始（从零开箱即用）

> **说明：没有 `data/raw_faces_clean/` 也能直接识图！**
> 仓库已内置 `data/index/`（3 份 `.faiss` 向量底库 + `gallery_meta.json`，共 541 位目标 / 1,618 条原型向量）。识别全程查询的是向量底库而非原图；没有 `raw_faces_clean/` 的唯一区别是右侧候选卡片显示**首字占位头像**而非参考照片，不影响识别准确率与速度。

### 1. 克隆仓库并安装环境（Python 3.10 + CUDA 12.4）

```powershell
# 1) 克隆仓库
git clone https://github.com/Qrispoon/Kagami4Actress.git
cd Kagami4Actress

# 2) 创建虚拟环境（注意：启动器固定读取 .venv\pythonw.exe）
python -m venv .venv
.\.venv\Scripts\activate

# 3) 安装 PyTorch CUDA 版
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4) 安装核心依赖与 PySide6 界面库
pip install -r requirements.txt
pip install PySide6-Essentials

# 5) 复制配置文件模板（使用默认路径即可）
copy configs\project.example.yaml configs\project.yaml
```

> 可选环境自检：`.\.venv\Scripts\python.exe check_env.py`

### 2. 下载模型权重并放入指定目录

从 [Release v1.0.0](https://github.com/Qrispoon/Kagami4Actress/releases/tag/v1.0.0) 下载 3 个 FP16 ONNX 文件，按如下路径摆放：

```text
models/
└── onnx/
    ├── kagami_r5_05a_fp16.onnx
    ├── kagami_r5_05b_fp16.onnx
    └── kagami_adaface_base_fp16.onnx
```

### 3. 直接启动识图神器

- **双击 `Kagami4Actress.exe`**：无黑框启动 PySide6 暗色界面（默认三模满配 + 开启 `Win+Shift+S` 剪贴板监听）。
- 若只下载了 `kagami_r5_05a_fp16.onnx`，软件会自动降级为单模极速档运行。
- **调试看日志**：`Kagami4Actress.exe --console`
- **旧版 `tkinter` 备用**：`Kagami4Actress.exe --legacy`
- **无界面推理自检**：`.\.venv\Scripts\python.exe app/desktop_tool.py --self-test "face.png" --already-aligned`

---

## 进阶用法（扩库 / 自建底库）

### A. 增量新增 / 补图 / 回滚人物（无需重训）

> 如仓库内没有 `data/roster.csv`，先新建一个仅含表头的文件：
> `id,name_jp,aliases,name_zh,kana,source,studio_hint,sample_codes,notes`

```powershell
# 预演新增第 N+1 位目标（不落盘）
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --name-jp "新目标名" --name-zh "中文名" --input-dir "照片目录" --dry-run

# 正式入库（已对齐 112×112 图加 --already-aligned）
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --name-jp "新目标名" --name-zh "中文名" --input-dir "照片目录"

# 已有目标补图刷新
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --teacher "324_目标目录" --input-dir "照片目录"

# 安全回滚向量（保留磁盘净图与 roster.csv）
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --remove-teacher "557_目标目录"
```

入库完成后，在桌面端点击右上角 **「刷新」** 即可热重载生效。

### B. 从零重建你自己的全量 FAISS 底库

准备好 `data/raw_faces_clean/<id>_<name>/*.png`（112×112 对齐纯人脸）与 `data/roster.csv` 后：

```powershell
# 若想从 .pt 重新导出 ONNX 并建库
.\.venv\Scripts\python.exe scripts/04_export_and_index.py --export-ensemble-models --build-ensemble-index

# 若已有 models/onnx/*.onnx，直接重建三份同步 FAISS 索引
.\.venv\Scripts\python.exe scripts/04_export_and_index.py --skip-export --build-ensemble-index
```

---

## 复现训练（Colab L4）

所有实验均由 `configs/exp_*.yaml` 驱动，配套 `notebooks/colab_batch_train.ipynb`：

1. 本地完成数据清洗与 `112×112` 对齐后打包 `.tar`（严禁上传原片或未裁切敏感图）。
2. 将 `.tar` 与 `configs/exp_*.yaml` 上传至云盘，使用 Colab L4 GPU 运行 `colab_batch_train.ipynb`。
3. 回收最优权重与 `*_history.json` 后运行 `scripts/03_eval_and_report.py` 评测并记账至 `experiments/log.csv`。

---

## 许可与合规声明

- 本仓库原创代码、训练配置与文档采用 **[MIT License](LICENSE)** 开源。
- 第三方预训练权重（InsightFace `buffalo_l` / `antelopev2`、AdaFace WebFace12M）及 `PySide6-Essentials` (Qt 6) 各自遵循其上游许可协议，**不随本仓库 MIT 协议再分发**。
- 本项目仅用于个人学习、计算机视觉细粒度检索研究与合法离线整理场景，请勿用于任何侵犯他人肖像权或隐私权的用途。
