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
├── 启动识图神器.bat            # Windows 无黑框一键启动脚本
├── requirements.txt
└── LICENSE
```

---

## 模型权重获取说明

由于 GitHub 对单个文件有 **100 MB 硬限制**（本项目的中间 `.pt` 权重约 `249 MB`/个、最终 FP16 `.onnx` 约 `124 MB`/个），仓库本身仅跟踪源代码、配置与 `*_history.json` 训练记录：

1. **本项目自训权重**（`kagami_r5_05a_fp16.onnx`、`kagami_r5_05b_fp16.onnx`、`kagami_adaface_base_fp16.onnx` 及 Round 1–5 中间 `.pt`）：建议发布至本仓库 **GitHub Releases**（单资产支持最高 2 GB）或 **Hugging Face Hub**，下载后放入 `models/onnx/` 与 `models/finetuned/`。
2. **第三方上游底模**（请自行按原协议从官方渠道获取）：
   - `AdaFace (IR-101 WebFace12M)` → `models/adaface_ir101_webface12m/pretrained_model/model.pt`
   - `InsightFace buffalo_l`（含 SCRFD）→ `models/insightface/models/buffalo_l/`

---

## 快速开始

### 1. 安装环境（Python 3.10 + CUDA 12.4）

```powershell
# 1) 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\activate

# 2) 安装 PyTorch CUDA 版
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3) 安装核心依赖与 PySide6 界面库
pip install -r requirements.txt
pip install PySide6-Essentials

# 4) 复制配置文件模板并按需修改路径
copy configs\project.example.yaml configs\project.yaml
```

> 使用前先跑环境自检：`.\.venv\Scripts\python.exe check_env.py`

### 2. 导出 FP16 ONNX 并构建 FAISS 底库

准备好 `data/raw_faces_clean/<id>_<name>/*.png`（112×112 对齐纯人脸）与 `data/roster.csv` 后：

```powershell
# 导出三套 FP16 ONNX + 对齐校验 + 延迟测速
python scripts/04_export_and_index.py --export-ensemble-models --skip-index

# 构建三份同步 kmeans:3 FAISS 索引与 schema 1.1 gallery_meta.json
python scripts/04_export_and_index.py --skip-export --build-ensemble-index --verify-eval
```

### 3. 增量新增 / 补图 / 回滚人物（无需重训）

```powershell
# 预演新增第 N+1 位目标（不落盘）
python scripts/05_add_teacher.py --name-jp "新目标名" --name-zh "中文名" --input-dir "照片目录" --dry-run

# 正式入库（支持已对齐图加 --already-aligned）
python scripts/05_add_teacher.py --name-jp "新目标名" --name-zh "中文名" --input-dir "照片目录"

# 已有目标补图刷新
python scripts/05_add_teacher.py --teacher "324_目标目录" --input-dir "照片目录"

# 安全回滚向量（保留磁盘净图与 roster.csv）
python scripts/05_add_teacher.py --remove-teacher "557_目标目录"
```

### 4. 启动桌面识图神器

- **双击 `启动识图神器.bat`**：无黑框启动 PySide6 旗舰暗色界面（默认三模满配 + 开启剪贴板监听）。
- **调试日志模式**：`启动识图神器.bat --console`
- **旧版 `tkinter` 备用**：`启动识图神器.bat --legacy`
- **无界面推理自检**：`python app/desktop_tool.py --self-test "face.png" --already-aligned`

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
