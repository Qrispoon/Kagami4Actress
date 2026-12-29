# Kagami4Actress — 离线毫秒级女优人脸识别模型

> **Offline Millisecond-Level Actress Face Recognition & Open-Set Retrieval Tool**  
> Built with `AdaFace (IR-101)` + `Sub-center AdaFace` + `FP16 ONNX` + `FAISS` + `PySide6`.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Qrispoon/Kagami4Actress?color=brightgreen)](https://github.com/Qrispoon/Kagami4Actress/releases)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](requirements.txt)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-FP16%2014.7ms-005CED?logo=onnx&logoColor=white)](https://github.com/Qrispoon/Kagami4Actress/releases)
[![FAISS](https://img.shields.io/badge/FAISS-809%20Targets-orange)](data/index/)

**IN A WORD**：截图或拖入图片，14.7 ms 本地离线认出是谁；支持模糊、水印、薄码、美颜、跨年代和未知人物拒识。

[快速开始](#快速开始从零开箱即用) · [下载权重 Release](https://github.com/Qrispoon/Kagami4Actress/releases) · [评测总表](#全里程碑评测总表地狱考卷-v2track-a-314-题--track-b-500-题) · [English README](README_EN.md)

<!-- 可选：放一张仅含安全头像预览框的桌面端截图 -->
<!-- ![Desktop Preview](docs/preview.png) -->

## 你可能会在以下场景用到它
- **截图 / 拖拽识人**：刷视频或看图时不确定是谁，本地一键识别，**全程不上传图片**
- **开集拒识 / 同脸防误认**：内置 809 位分级底库，支持 `scripts/05_add_teacher.py` 零重训新增目标
- **技术参考与复现**：完整包含 `AdaFace` 微调、`video_robust` 视频鲁棒增强、`tier_kmeans` + `Margin` 拒识与 22 组严格单变量消融实验台账


## 项目简介

这是一个基于 **AdaFace (IR-101) + Sub-center AdaFace** 打造的离线、毫秒级、抗模糊 / 抗跨年代 / 抗妆造变化的女优人脸识别模型，导出为 **FP16 ONNX + FAISS** 向量底库，并封装为轻量 Windows 桌面端（`Kagami4Actress.exe`）。

项目经历了两代更新：
- **v1.0（541 位目标 / 23.8k 训练集）**：从零搭建采集清洗管线与测试集（Track A 314 题 + Track B 500 题五维破坏），历经 Round 0 ～ Round 6 七轮科学单变量实验，最终以三模满配（`05a + 05b + adaface_base`）+ `kmeans:3` + TTA + Margin 联合拒识达成 `96.19% Top-1` / `99.15% Top-5` / `0.9595 AUROC` / `25.97 ms`。在 Track B 破坏性图片测试中，也达到了 `50%+ Top-1`。
- **v2.0（809 位目标 / 105.9k 训练集）**：在 v1.0 基础上攻克训练 I/O 瓶颈，将训练池扩充至 1,573 类 / 105,946 张（含 764 类同域负类），引入 `video_robust` 视频鲁棒增强与 `tier_kmeans` 分级底库，由 `k4 + vrob` 融合后达到 **`96.19%~97.03% Top-1` / `60.80%~61.00% Track B` / `0.9821~0.9825 AUROC` / `7.69%~8.97% FPR@TPR95` / `90.25%` 绿灯召回**。

> 本仓库开源完整源码、v1/v2 全套训练配置、Colab L4 批量训练 Notebook、全量训练曲线（`*_history.json`）与实验评测台账（`experiments/log.csv` / `experiments/reports/*.json`），并内置 809 位 `data/index/` 向量底库；私有的训练集、测试集恕无法公开。权重上传到 Release。

> *AI 代码含量 99.5%，观前请注意。感谢 Gemini neon 小姐的协助~~感谢这个人类协助 Gemini~~。下次还找你扮猫娘。下面的都是她写的。*



## 核心特性（当前 v2.0 部署规格 · RTX 3080 Ti 实测）

- **双档位极速离线推理（较 v1.0 提速近 1 倍）**：
  - **V2 双模满配（默认）**：`V2_exp04_k4` + `V2_exp03_vrob`（权重 `0.6 / 0.4`），`batch=2` 并行水平翻转 TTA，稳态 **`14.73 ms`**（p95 `15.85 ms`；v1.0 三模为 `25.97 ms`）。
  - **V2 单模极速档**：`V2_exp04_k4`，`batch=2` 并行 TTA，稳态 **`7.38 ms`**（p95 `7.79 ms`；v1.0 单模为 `8.63 ms`）。
- **809 位分级向量底库 + 强开集拒识**：
  - 正类检索底库由 v1.0 的 `541 位` 扩充至 **`809 位`（78,253 张净图 / 2,785 条 `tier_kmeans` 分级原型向量，0 空图）**。
  - 引入 **Top-1 / Top-2 Margin 联合得分** `S = top1_sim + α × (top1_sim - top2_sim)` 配合三段式阈值（绿灯自动锁定 / 黄灯人工复核 / 红灯未知拒识），在 764 类同域负类护盾加持下，未知拒识 `AUROC` 从 v1.0 的 `0.9595` 跃升至 **`0.9821~0.9825`**，`FPR@TPR95` 从 `25.64%` 骤降至 **`7.69%~8.97%`**。
- **零重训增量扩库**：通过 `scripts/05_add_teacher.py` 一键新增第 810+ 位目标、补图刷新或安全回滚向量，仅重算目标人物的 `tier_kmeans` 原型并同步更新双 FAISS 索引。
- **现代 PySide6 (Qt 6) 桌面端（严格隐私预览）**：
  - `Win+Shift+S` 截图监听（基于 Qt 原生 `clipboard().dataChanged` 信号，零轮询）、原生拖拽识图、多人脸切换、自绘三段式发光阈值标尺、一键复制姓名与底库热重载。
  - 界面仅展示 `256×256` 纯人头安全裁切与 `_heads` 头像库，无脸图片自动拦截绝不回显原图；同时保留旧版 `tkinter` 界面（`Kagami4Actress.exe --legacy`）作为备用入口。

---

## 训练里程碑（v1.0 → v2.0 完整演进史）

### 第一阶段：v1.0 时代（541 位目标 / 23,794 张净库 · Phase 0 ～ Phase 5）

1. **Round 0 Baseline &《地狱考卷 v2》确立**：
   - 建立高难度双轨测试集：**Track A（314 题：236 正样本含撞脸/跨年代/少图/视频极限画质 + 78 未知路人）** 与 **Track B（500 题五维人工破坏：物理遮挡、文字水印、薄码低清、视频劣化、SNS 强美颜）**。
   - 预训练底模摸底：`glintr100`（`Top-1 76.27%` / `Track B 32.00%`）大幅落后于 `AdaFace IR-101`（`Top-1 88.98%` / `AUROC 0.8882` / `Track B 46.40%`），确立 `AdaFace IR-101` 为主干底座。
2. **Round 1（微调破冰 · `exp01_base`）**：
   - 验证两阶段解冻（先仅训分类头预热，再解冻 `stage3_4`）+ `Sub-center AdaFace (K=3, m=0.40)`，Track A `Top-1` 升至 `90.68%`、`AUROC` 跃升 `+0.042` 至 `0.9302`、Track B 突破 `50.60%`。
3. **Round 2（解冻范围与学习率 · `exp02a/b/c`）**：
   - 严格单变量对比 `stage4`、`stage3_4 (lr=5e-5)` 与 `all + lr=1e-5`：全网解冻配合极小学习率 `1e-5` 温柔精修全面胜出（`Top-1 92.37%` / `Track B 52.00%`）。
4. **Round 3（子中心 K 与边界 m · `exp03a/b/c`）**：
   - 对比 `K=2 / K=3 / K=4` 与 `m=0.40 / 0.45`，确认在 23k 数据规模下 `K=3, m=0.40` 综合最稳，`K=4` 在高置信召回（`TPR@FPR<2%`）上展现潜力。
5. **Round 4（数据增强与采样器消融 · `exp04a/b/c`）**：
   - 验证强增强 `heavy` 可进一步抬高 Track B 抗劣化能力；同时实证经典度量学习 `PK` 采样在 Sub-center AdaFace 分类头上呈明显负优化（`Top-1` 跌至 `89.41%`），果断淘汰 `PK`。
6. **Round 5（数据闭环 + 25 轮长训 · `exp05a/b/c`）**：
   - 对 541 位净库完成补图闭环与 12 对改名马甲合并去重（23,794 张），拉长至 25 轮训练：单模 `R5_exp05a` 裸跑即飙升至 **`95.76% Top-1` / `0.9429 AUROC` / `32.05% FPR@TPR95`**，奠定 v1.0 主力权重。
7. **Round 6 & Phase 5（v1.0 钻石毕业部署）**：
   - 本地零算力网格搜索锁定 `kmeans:3` + TTA + Margin 联合拒识（`α=0.2`），三模满配（`05a + 05b + adaface_base`）达成 **`96.19% Top-1` / `0.9595 AUROC` / `25.97 ms` / 绿灯未知误放行 `1.28%`**，交付 PySide6 桌面端与 Release `v1.0.0`。

### 第二阶段：v2.0 时代（809 位目标 / 105,946 张大库 · V2.0 ～ V2.4）

1. **V2.0（训练 I/O 提速与工程门禁）**：
   - 升级 `train_adaface.py` 支持 `disk / ram / mmap`、`.npy` 打包、`cudnn.benchmark` 与低显存保护；Colab L4 六组实测锁定 **`bs=128` + `mmap`**（吞吐实测达 **`279.5 img/s`**，峰值显存 `12.1 GiB` 零 OOM）。
2. **V2.1（4.45× 满血扩库与开集负类护盾）**：
   - 升级多源 800px 剧照采集 + `max-per-work=5` 防同片连拍 + 自适应封顶 + `R5_05a` 多图中心全库马甲终审（自动抓除 45 项马甲/无头像男优/重复 ID），建成 **1,573 类 / 105,946 张** 净库：
     - 正类检索池：**809 位 / 78,253 张**（原主库深挖 543 位 56,013 张 + 新增热门正类 266 位 22,240 张）；
     - 开集负类护盾：**764 位 / 27,693 张**（仅参与训练撑大类间边界，绝不入 FAISS）；
     - 逐图校验 `val_manifest.json`（SHA-256 + 64-bit dHash），**0 考卷泄露 / 0 坏图**。
3. **V2.2（105.9k 大库严格单变量炼丹矩阵 · `V2_exp01~04`）**：
   - 全部按 `14 ep / 10,416 steps` 对齐，在 Colab L4 4 炉全绿跑完：
     - **开集拒识核爆**：仅靠大库 + 764 类负类护盾，单模裸跑（`mean`, 无 TTA）`AUROC` 直接从 v1.0 的 `0.9429` 炸穿至 **`0.9787`**（`V2_exp04_k4` + V2 主库），`FPR@TPR95` 从 `32.05%` 断崖式暴跌至 **`11.54%`**！
     - **视频抗劣化突破**：全新设计的 `video_robust` 增强（`V2_exp03_vrob`）将 Track B 单模裸跑推至 **`57.80% / 70.60%`**（比 v1.0 加了 TTA+KMeans 的单模还高 2%）。
4. **V2.3（`tier_kmeans` 分级底库 + 176 组本地融合网格校准）**：
   - 针对扩库后单人图数跨度（1～175 张）引入 **`tier_kmeans`**（按图数自适应分配 1～5 个聚类原型），联合 Query-TTA 与 Margin 校准对 176 组组合做全量网格搜索：
     - 双模 **`k4 + vrob (0.6 / 0.4)`** 全面封神：`tier_kmeans` 下 **`96.19% Top-1` / `60.80% Track B` / `0.9821 AUROC` / `90.25% TPR@FPR<2%`**；`hybrid_mean_tier` 下更冲至 **`97.03% Top-1` / `61.00% Track B` / `0.9825 AUROC` / `7.69% FPR@TPR95`**！
5. **V2.4（v2.0 全面升级部署）**：
   - 导出两枚 `124.38 MB` V2 FP16 ONNX（PyTorch/ONNX 余弦 `0.999996`），构建 **809 人 / 2,785 向量** 双 `tier_kmeans` FAISS 底库（`schema_version: 1.2`），全面升级桌面端引擎与界面，稳态耗时由 v1 的 `25.97 ms` 骤降至 **`14.73 ms`**！

---

## 全里程碑评测总表（《地狱考卷 v2》Track A 314 题 / Track B 500 题）

完整 22 组评测记录见 [`experiments/log.csv`](experiments/log.csv)，Round 6 网格见 [`experiments/reports/R6_grid_table.csv`](experiments/reports/R6_grid_table.csv)，V2.2 176 组融合网格见 [`experiments/reports/V2_2_fusion_grid.json`](experiments/reports/V2_2_fusion_grid.json)。

| 时代 / 轮次 | 实验 / 方案 | 核心变动说明 | Track A `Top-1` / `Top-5` | `AUROC` | `FPR@TPR95` | `TPR@FPR<2%` | Track B `Top-1` / `Top-5` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v1 · Round 0** | `glintr100` | 预训练底模 baseline | `76.27%` / `88.98%` | `0.7652` | `98.72%` | `36.44%` | `32.00%` / `43.80%` |
| **v1 · Round 0** | `AdaFace IR-101` | 预训练底模 baseline | `88.98%` / `95.34%` | `0.8882` | `57.69%` | `63.14%` | `46.40%` / `58.40%` |
| **v1 · Round 1** | `R1v2_exp01_base` | `stage3_4`, `lr=2e-5`, `K=3`, `m=0.40` | `90.68%` / `97.88%` | `0.9302` | `39.74%` | `66.53%` | `50.60%` / `66.20%` |
| **v1 · Round 2** | `R2_exp02c_all_lr1e5` | 全网解冻 `all` + `lr=1e-5` 精修 | `92.37%` / `96.61%` | `0.9175` | `48.72%` | `69.92%` | `52.00%` / `65.80%` |
| **v1 · Round 3** | `R3_exp03b_k4` | 子中心 `K=4` 探索 | `91.95%` / `97.46%` | `0.9163` | `56.41%` | `74.15%` | `51.20%` / `65.60%` |
| **v1 · Round 4** | `R4_exp04a_aug_heavy` | 强增强 `heavy`（并证伪 `PK` 采样） | `91.95%` / `97.46%` | `0.9188` | `64.10%` | `70.76%` | `51.20%` / `65.60%` |
| **v1 · Round 5** | `R5_exp05a_data_med_e25` | 23.8k 闭环补图 + 25 轮（单模裸跑） | `95.76%` / `97.88%` | `0.9429` | `32.05%` | `75.85%` | `52.60%` / `66.60%` |
| **v1 · Round 6** | `v1.0` 单模极速 (`05a`) | `kmeans:3` + TTA + Margin (`α=0.2`, `8.63 ms`) | `95.34%` / **`99.15%`** | `0.9553` | `25.64%` | `82.20%` | `55.80%` / `68.20%` |
| **v1 · Final** | `v1.0` 三模满配 | `05a+05b+base` (`0.4/0.4/0.2`, `25.97 ms`) | `96.19%` / `98.73%` | `0.9595` | `23.08%` | `83.05%` | `57.20%` / `68.20%` |
| **v2 · V2.2** | `V2_exp01_scale_med` | 105.9k 大库 + 764 负类锚点（单模裸跑） | `94.92%` / `97.88%` | `0.9741` | `16.67%` | `86.44%` | `57.40%` / `69.60%` |
| **v2 · V2.2** | `V2_exp02_sqrt` | 单变量：`SqrtClassSampler`（单模裸跑） | `94.92%` / `97.88%` | `0.9767` | `12.82%` | `87.29%` | `56.00%` / `69.80%` |
| **v2 · V2.2** | `V2_exp03_vrob` | 单变量：`video_robust` 增强（单模裸跑） | `94.49%` / `98.31%` | `0.9747` | `15.38%` | `88.56%` | `57.80%` / `70.60%` |
| **v2 · V2.2** | `V2_exp04_k4` | 单变量：`Sub-center K=4`（单模裸跑） | `95.76%` / `97.46%` | `0.9787` | `11.54%` | `88.56%` | `55.80%` / `69.40%` |
| **v2 · Final** | **`v2.0` 单模极速 (`k4`)** | **`tier_kmeans` + TTA (`7.38 ms`)** | `95.76%` / `98.31%` | **`0.9815`** | **`7.69%`** | `89.83%` | **`60.60%` / `72.80%`** |
| **v2 · Final** | **`v2.0` 双模满配 (`k4+vrob`)** | **`0.6/0.4`, `tier_kmeans` + TTA + Margin (`14.73 ms`)** | **`96.19%` / `98.73%`** | **`0.9821`** | **`8.97%`** | **`90.25%`** | **`60.80%` / `72.40%`** |
| *v2 · Ref* | *`k4+vrob` (`hybrid_mean_tier`)* | *网格融合高精度参考档 (`~14.7 ms`)* | ***`97.03%` / `98.73%`*** | ***`0.9825`*** | ***`7.69%`*** | *`88.98%`* | ***`61.00%` / `72.60%`*** |

### v1.0 vs v2.0 最终部署性能对比（FP16 ONNX + FAISS · RTX 3080 Ti）

| 部署指标 | v1.0 三模满配（历史归档） | **v2.0 双模满配（当前默认）** | **v2.0 单模极速（`k4`）** |
| :--- | :---: | :---: | :---: |
| 检索底库规模 | 541 人 / 1,618 向量 (`kmeans:3`) | **809 人 / 2,785 向量 (`tier_kmeans`)** | **809 人 / 2,785 向量 (`tier_kmeans`)** |
| ONNX 体积（`keep_io_types=True`） | `124.38 MB × 3` (373 MB) | **`124.38 MB × 2` (249 MB)** | **`124.38 MB`** |
| PyTorch FP32 vs ONNX FP16 余弦 | `mean = 0.999996` | **`mean = 0.999996` / `min = 0.999993`** | **`mean = 0.999996`** |
| FAISS 索引体积 | `3.16 MB × 3` | **`5.44 MB × 2`** | **`5.44 MB`** |
| 稳态单图耗时（`batch=2` TTA） | `25.97 ms` (p95 `27.31 ms`) | **`14.73 ms` (p95 `15.85 ms`)** | **`7.38 ms` (p95 `7.79 ms`)** |
| 拒识公式与三段式阈值（绿 / 黄） | `α=0.2`, `>=0.4417` / `>=0.3515` | **`α=0.3`, `>=0.4276` / `>=0.3578`** | **`α=0.0`, `>=0.3921` / `>=0.3327`** |

---

## 目录结构

```text
Kagami4Actress/
├── app/
│   ├── desktop_qt.py              # PySide6 (Qt 6) 旗舰暗色桌面端（默认入口）
│   └── desktop_tool.py            # 后端推理引擎 KagamiEngine + tkinter 备用界面
├── configs/
│   ├── project.example.yaml       # 项目路径配置模板（使用前复制为 project.yaml）
│   ├── exp_01~05*.yaml            # v1.0 Round 1–5 全部训练实验配置
│   ├── v2_0_io_bench.yaml         # V2.0 训练 I/O 吞吐门禁配置
│   └── exp_v2_01~05*.yaml         # v2.0 (V2.2) 105.9k 大库严格单变量训练矩阵配置
├── data/
│   └── index/                     # 预置 809 位 v2.0 分级向量底库（双 .faiss + schema 1.2 gallery_meta.json）
├── experiments/
│   ├── log.csv                    # v1.0 + v2.0 全部实验评测总表
│   ├── colab_outputs/             # Colab 训练日志归档
│   └── reports/                   # JSON / CSV 评测汇总、R6 与 V2.2 融合网格明细
├── models/
│   ├── finetuned/*_history.json   # v1.0 Round 1–5 训练曲线记录
│   ├── finetuned_v2/              # v2.0 (V2.2) 训练曲线 *_history.json 与 colab_v2_train_log.csv
│   └── onnx/                      # FP16 ONNX 部署模型（通过 Releases 分发）
├── notebooks/
│   ├── colab_v2_2_train.ipynb     # v2.0 Colab L4 满血单变量炼丹 Notebook（mmap + Batch 0 吞吐自检）
│   ├── colab_v2_0_gate.ipynb      # V2.0 Colab L4 I/O 基准门禁 Notebook
│   └── colab_batch_train.ipynb    # v1.0 批量微调 Notebook
├── scripts/
│   ├── p1_common.py               # CUDA DLL 初始化、InsightFace 加载与安全裁切
│   ├── adaface_backbone.py        # AdaFace / IResNet 骨干定义与权重加载
│   ├── train_adaface.py           # 配置驱动微调引擎（mmap/ram、SqrtClassSampler、video_robust、负类开关）
│   ├── sources/swx_catalog_source.py # V2.1 800px 剧照目录适配器（严禁触碰 HLS）
│   ├── 01_fetch_and_crop.py       # 多源采集与 5 点仿射对齐裁切
│   ├── 02_cluster_clean.py        # DBSCAN 锁主簇 + max-per-work + K-Means 清洗
│   ├── 03_eval_and_report.py      # 双轨评测与纯人头错题本生成
│   ├── 04_export_and_index.py     # V2 双模 FP16 ONNX 导出 + 809 人 tier_kmeans FAISS 建库
│   ├── 05_add_teacher.py          # 增量新增 / 补图 / 安全回滚入库脚本
│   ├── v2_build_train_pack.py     # V2.1 112×112 纯人脸云端安全打包与防泄露校验
│   ├── v2_local_fusion_grid.py    # V2.2 本地融合、tier_kmeans、TTA 与 Margin 网格校准
│   └── r6_grid_search.py          # v1.0 Round 6 本地零算力网格搜索
├── launcher/
│   └── KagamiLauncher.cs          # 轻量 Windows 原生启动器源码
├── Kagami4Actress.exe             # 无黑框轻量启动器（双击即开）
├── 旧版UI.bat                      # 备用批处理启动脚本（加 --legacy 开 tkinter）
├── requirements.txt
└── LICENSE
```

---

## 模型权重获取说明

因 GitHub 单文件 `100 MB` 限制，权重不直接存放在 Git 树内，统一通过 **GitHub Releases** 分发：

1. **当前推荐 · Release `v2.0.0`（仅需下载 2 个 FP16 ONNX）**：
   - `kagami_v2_k4_fp16.onnx`（`124.38 MB`，**必下**，单模极速档只需这 1 个）
   - `kagami_v2_vrob_fp16.onnx`（`124.38 MB`，V2 双模满配需要）
   - 下载后统一放入 **`models/onnx/`** 目录即可开箱即用。
   - 如需复现实验或继续微调，可选下载 4 个 V2.2 `.pt` 权重（`V2_exp01_scale_med_best.pt` ～ `V2_exp04_k4_best.pt`，各 `249 MB`）放入 `models/finetuned_v2/`。
2. **历史归档 · Release [`v1.0.0`](https://github.com/Qrispoon/Kagami4Actress/releases/tag/v1.0.0)**：
   - 完整保留了 v1.0 时代全部 16 个权重（3 个 v1 FP16 ONNX + Round 1～5 共 13 个中间 `.pt`），供学术对照或历史复现。
3. **检脸模型（自动下载）**：首次识别非对齐截图时，`InsightFace` 会自动将 `buffalo_l`（SCRFD）下载至 `models/insightface/models/buffalo_l/`。

---

## 快速开始（从零开箱即用）

> **说明：没有 `data/raw_faces_clean/` 也能直接识图！**
> 仓库已内置 `data/index/`（`all_teachers.faiss` + `all_teachers_vrob.faiss` + `schema 1.2` `gallery_meta.json`，共 **809 位目标 / 2,785 条分级原型向量**）。识别全程查询的是向量底库而非原图；没有本地净图的唯一区别是候选卡片显示首字占位头像，不影响准确率与速度。

### 1. 克隆仓库并安装环境（Python 3.10 + CUDA 12.4）

```powershell
git clone https://github.com/Qrispoon/Kagami4Actress.git
cd Kagami4Actress

python -m venv .venv
.\.venv\Scripts\activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install PySide6-Essentials

copy configs\project.example.yaml configs\project.yaml
```

> 可选环境自检：`.\.venv\Scripts\python.exe check_env.py`

### 2. 放入 v2.0 模型权重

```text
models/
└── onnx/
    ├── kagami_v2_k4_fp16.onnx
    └── kagami_v2_vrob_fp16.onnx
```

### 3. 启动识图神器

- **双击 `Kagami4Actress.exe`**：无黑框启动 PySide6 暗色界面（默认 **V2 双模满配 `14.7 ms`** + 开启 `Win+Shift+S` 剪贴板监听）。
- 若只下载了 `kagami_v2_k4_fp16.onnx`，软件会自动优雅降级为 **V2 单模极速档（`7.4 ms`）**。
- **调试看日志**：`Kagami4Actress.exe --console`
- **旧版 `tkinter` 备用**：`Kagami4Actress.exe --legacy`
- **无界面推理自检**：`.\.venv\Scripts\python.exe app/desktop_tool.py --self-test "face.png" --already-aligned`

---

## 进阶用法（扩库 / 复现训练）

### A. 增量新增 / 补图 / 回滚人物（无需重训）

```powershell
# 预演新增第 810+ 位目标（不落盘）
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --name-jp "新目标名" --name-zh "中文名" --input-dir "照片目录" --dry-run

# 正式入库（已对齐 112×112 图加 --already-aligned）
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --name-jp "新目标名" --name-zh "中文名" --input-dir "照片目录"

# 已有目标补图刷新
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --teacher "324_目标目录" --input-dir "照片目录"

# 安全回滚向量（保留磁盘净图与 roster.csv）
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --remove-teacher "557_目标目录"
```

### B. 重建全量 V2 双模 `tier_kmeans` FAISS 底库

```powershell
# 从 .pt 重新导出 V2 双模 ONNX 并建库
.\.venv\Scripts\python.exe scripts/04_export_and_index.py --export-ensemble-models --build-ensemble-index

# 已有 models/onnx/kagami_v2_*.onnx 时，仅重建双 FAISS 索引
.\.venv\Scripts\python.exe scripts/04_export_and_index.py --skip-export --build-ensemble-index
```

### C. 复现 v2.0 训练（Colab L4）

1. 本地清洗对齐后运行 `scripts/v2_build_train_pack.py` 生成仅含 `112×112` 纯人脸的 `faces_v2_1_pack.zip`（自动校验 `val_manifest.json` 防泄露）。
2. 将 `faces_v2_1_pack.zip`、`scripts/train_adaface.py`、`scripts/adaface_backbone.py` 与 `configs/exp_v2_*.yaml` 上传至 Google Drive。
3. 使用 Colab **L4 GPU** 运行 `notebooks/colab_v2_2_train.ipynb`（`mmap` + `bs=128` + `cudnn.benchmark=True`，实测 **279.5 img/s**、显存 `12.1 GiB`、单炉约 `1.9h`）。
4. 回收最优权重与日志，本地运行 `scripts/03_eval_and_report.py` 与 `scripts/v2_local_fusion_grid.py` 评测校准。

---

## 许可与合规声明

- 本仓库原创代码、训练配置与文档采用 **[MIT License](LICENSE)** 开源。
- 第三方预训练权重（InsightFace `buffalo_l` / `antelopev2`、AdaFace WebFace12M）及 `PySide6-Essentials` (Qt 6) 各自遵循其上游许可协议，**不随本仓库 MIT 协议再分发**，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- 本项目仅用于个人学习、计算机视觉细粒度检索研究与合法离线整理场景，请勿用于任何侵犯他人肖像权或隐私权的用途。
