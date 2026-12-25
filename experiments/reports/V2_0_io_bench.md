# Kagami4Actress V2.0 训练 I/O 基准与验收报告

验收日期：2026-12-22（本地初测 2026-12-21；Colab L4 验收 2026-12-22 05:33 UTC / 13:33 +08）

## 验收结论

**V2.0 工程门禁：通过（附 bs=256 显存风险备注）。**

- 缓存一致性校验 **PASS**：541 类 / 23,794 张；三缓存切分顺序、干净/固定劣化张量逐元素一致；IR-101 特征最小余弦 `0.99999982`。
- Colab L4 六组 1-epoch 基准 **6/6 全部完成且 Loss 有限**：`disk / ram / mmap × bs=128 / 256`，`warmup=0`、`cudnn.benchmark=True`、`num_workers=4`、`persistent_workers=True`。
- `bs=128` 三组无任何 OOM 警告；`bs=256` 三组各出现 **2 次 CUDACachingAllocator OOM 警告**，重试后仍跑完全部 83 步。**bs=256 不作为后续训练默认配置；V2.2 建议用 bs=128。**
- **V2.0 已关闭；V2.1 未启动。** 5 人小试 + 纯人头 HTML 验收门禁原样保留，没有跳到采集或炼丹。

## Colab L4 实测

环境：NVIDIA L4 / 22,563.1 MiB / Python 3.13.18 / Torch 2.14.1+cu130；1 epoch；数据 21,420 train / 2,374 val。

| 组 | cache | bs | workers | 训练 img/s | 训练秒 | eval 秒 | 总秒 | 峰值显存 MiB | steps | 结果 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `disk_bs128` | disk | 128 | 4 | 210.48 | 101.56 | 30.78 | 178.31 | 12076.4 | 167/167 | ok |
| `ram_bs128` | ram | 128 | 4 | 213.08 | 100.32 | 30.46 | 183.60 | 12076.4 | 167/167 | ok |
| `mmap_bs128` | mmap | 128 | 4 | 213.55 | 100.10 | 30.38 | 171.38 | 12076.4 | 167/167 | ok |
| `disk_bs256` | disk | 256 | 4 | 202.19 | 105.09 | 33.57 | 184.24 | 21561.2 | 83/83 | ok（2 条 OOM 警告） |
| `ram_bs256` | ram | 256 | 4 | 203.27 | 104.53 | 32.99 | 194.25 | 21561.2 | 83/83 | ok（2 条 OOM 警告） |
| `mmap_bs256` | mmap | 256 | 4 | 203.23 | 104.55 | 32.95 | 182.22 | 21561.2 | 83/83 | ok（2 条 OOM 警告） |

### 关键结论

1. **bs=128 时三缓存吞吐基本持平**：210.48 / 213.08 / 213.55 img/s，差异 ≤1.5%。在当前 23.8k 数据 + 4 worker 条件下，`disk` 已不是有效瓶颈；计划书原先预估的 1.5~2.2× 缓存加速**未出现**，V2.2 不宜按这个倍率估算训练时间。
2. **bs=256 反而更慢、且逼近显存上限**：三组约 202~203 img/s（比 bs128 慢约 4%），峰值显存 21,561.2 MiB / 22,563.1 MiB（约 95.6%），已触发 allocator OOM 警告。为了稳定性，V2.2 默认采用 **bs=128**。
3. **缓存模式选择**：本数据规模下三者差异可忽略；V2.1 产出的 `.npy` 包可继续用于 `mmap`（加载成本低、不占常驻内存），但不是必须的提速手段。
4. 以上均为 1 epoch 基准权重，**1 轮后的 Top-1 变化不代表模型质量**。

## Colab 校验补充

原始报告的 `passed=true` 只按进程退出码与 Loss 有限性判定，**没有扫描 CUDA allocator warning**；本次验收额外独立核查了日志：

- 6 组均 `exit=0`、`timeout=False`，全部 steps 走完，Loss 全部有限，无 `Traceback` / `Non-finite` / `NaN`；
- `bs=128` 三组 OOM 警告数 = 0；
- `bs=256` 三组 OOM 警告数 = 各 2 条；训练未中断，但不可视为干净的显存裕量；
- 缓存一致性日志 9 项 PASS，`RESULT=PASS`；详见报告包中的 `cache_verify.json` 与 `logs/cache_verify.log`。

## 本地历史结果（2026-12-21）

本地 RTX 3080 Ti 12GB + DSH 隔离环境无法开 DataLoader 多进程，仅供对照：

| 组 | 条件 | 训练 img/s | 峰值显存 MiB | 备注 |
| :--- | :--- | ---: | ---: | :--- |
| `disk_bs128` | disk / bs=128 / workers=0 / 1 epoch | 26.37 | 11063.6 | 完成，训练 810.55s；详见 `V2_0_local_disk_bs128_history.json` |
| `bs=256` | 12GB 本地试跑 | - | 11994 / 12288 | 显存占满抖动，已中止；代码内置显存保护 |
| 三缓存一致性 | 手动构造完整 pack | - | - | 541 类 / 23,794 张，见 `V2_0_cache_verify.json` |

本地数字不能外推 L4；以本次 Colab L4 实测为准。

## 交付与证据

- Colab 原始报告包：`v2_0_colab_report.zip`（24 个文本文件，无图片/权重；SHA-256 `a6327ca6c2dd6e13e4016664b3f95c719da13365f7149bb2e05d8a401580f631`）
- 包内：`V2_0_colab_gate_report.md`、`V2_0_colab_gate_summary.json`、`cache_verify.json`、`histories/`、`logs/`
- 代码：`scripts/train_adaface.py`、`scripts/verify_v2_io.py`、`scripts/run_v2_0_gate.py`、`scripts/colab_v2_0_prepare.py`、`configs/v2_0_io_bench.yaml`
- Colab 入口：`notebooks/colab_v2_0_gate.ipynb`、`kagami_v2_0_colab_gate_bundle.zip`、`V2.0_Colab验收说明.md`

## 边界

- V2.0 **已验收关闭**；本轮没有启动 V2.1，没有新增采集、没有跑 V2.2 训练。
- V2.1 第一道门禁仍是：5 位代表性老师小试 → 只展示 256×256 纯人头的 `check_v2_scale.html` → 主人验收后才允许全量。
- 提醒：若 Colab 运行时尚未处理，请按省积分铁律断开会话并删除 L4 运行时。
