# Kagami4Actress — Offline Millisecond-Level Face Recognition & Retrieval Tool

> **Offline Millisecond-Level Actress Face Recognition & Open-Set Retrieval Desktop App**  
> Built with `AdaFace (IR-101)` + `Sub-center AdaFace` + `FP16 ONNX` + `FAISS` + `PySide6`.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Qrispoon/Kagami4Actress?color=brightgreen)](https://github.com/Qrispoon/Kagami4Actress/releases)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](requirements.txt)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-FP16%2014.7ms-005CED?logo=onnx&logoColor=white)](https://github.com/Qrispoon/Kagami4Actress/releases)
[![FAISS](https://img.shields.io/badge/FAISS-809%20Targets-orange)](data/index/)

**TL;DR**: Take a screenshot (`Win+Shift+S`) or drag & drop an image, and get an offline match in **14.7 ms** — robust against blur, watermarks, low-res/mosaic degradation, heavy beauty filters, and cross-year appearance changes, with **open-set rejection** (red-light alert for unknown faces instead of guessing).

[Quick Start](#quick-start) · [Download Releases](https://github.com/Qrispoon/Kagami4Actress/releases) · [Benchmarks](#benchmarks-v10--v20) · [中文 README](README.md)

<!-- Optional: add a privacy-safe UI screenshot showing only cropped head previews -->
<!-- ![Desktop Preview](docs/preview.png) -->

## When You Might Need This
- **Instant Screenshot / Drag-and-Drop Face Search**: Identify who is in a video frame or photo completely **offline** — zero cloud uploads.
- **Open-Set Recognition & Hard-Negative Rejection**: Built-in `tier_kmeans` index covering **809 targets** (trained with 764 in-domain negative shield classes), plus **zero-retrain enrollment** via `scripts/05_add_teacher.py`.
- **Reproducible Metric Learning Reference**: Complete configs, Colab L4 notebooks, training curves (`*_history.json`), and 22 controlled ablation runs covering `AdaFace`, `Sub-center K=4`, `video_robust` augmentation, `tier_kmeans`, and Margin-based rejection.

---

## Key Highlights (v2.0 · RTX 3080 Ti)

| Metric | v1.0 3-Model Ensemble (Archived) | **v2.0 2-Model Default (`k4 + vrob`)** | **v2.0 1-Model Fast (`k4`)** |
| :--- | :---: | :---: | :---: |
| Gallery Size | 541 targets / 1,618 vectors (`kmeans:3`) | **809 targets / 2,785 vectors (`tier_kmeans`)** | **809 targets / 2,785 vectors (`tier_kmeans`)** |
| ONNX Size (`FP16`, `keep_io_types=True`) | `124.38 MB × 3` | **`124.38 MB × 2`** | **`124.38 MB`** |
| Steady-State Latency (`batch=2` TTA) | `25.97 ms` (p95 `27.31 ms`) | **`14.73 ms` (p95 `15.85 ms`)** | **`7.38 ms` (p95 `7.79 ms`)** |
| FAISS Index Size | `3.16 MB × 3` | **`5.44 MB × 2`** | **`5.44 MB`** |
| Track A `Top-1` / `Top-5` | `96.19%` / `98.73%` | **`96.19%` / `98.73%`** | `95.76%` / `98.31%` |
| Open-Set `AUROC` / `FPR@TPR95` | `0.9595` / `23.08%` | **`0.9821` / `8.97%`** | **`0.9815` / `7.69%`** |
| `TPR@FPR<2%` | `83.05%` | **`90.25%`** | `89.83%` |
| Track B (5-dim Corrupted) `Top-1` / `Top-5` | `57.20%` / `68.20%` | **`60.80%` / `72.40%`** | **`60.60%` / `72.80%`** |

*Reference high-accuracy fusion (`hybrid_mean_tier`, `k4 + vrob`): **`97.03% Top-1` / `61.00% Track B` / `0.9825 AUROC` / `7.69% FPR@TPR95`**.*

> This repository open-sources the full source code, v1/v2 training configs, Colab L4 notebooks, training logs (`experiments/log.csv`), evaluation reports, and the prebuilt 809-target `data/index/` FAISS gallery. Private training/validation image sets are not included. Model weights are distributed via [GitHub Releases](https://github.com/Qrispoon/Kagami4Actress/releases).

---

## Benchmarks (v1.0 → v2.0)

Evaluated on our internal dual-track benchmark:
- **Track A (314 queries)**: 236 hard positives (look-alikes, cross-year aging, low-shot, harsh video frames) + 78 unknown negatives.
- **Track B (500 queries)**: 5-dimension synthetic corruption (occlusion, watermarks/text, blur/mosaic, video compression, heavy beauty filters).

Full 22-run results are recorded in [`experiments/log.csv`](experiments/log.csv).

---

## Quick Start

> **No raw face dataset required to run inference!**  
> The repository ships with prebuilt `data/index/` (`all_teachers.faiss`, `all_teachers_vrob.faiss`, and `schema 1.2` `gallery_meta.json` for **809 targets / 2,785 vectors**).

### 1. Clone & Install (Python 3.10 + CUDA 12.4)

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

### 2. Download v2.0 ONNX Weights

Download from **GitHub Releases (`v2.0.0`)** and place them under `models/onnx/`:

```text
models/
└── onnx/
    ├── kagami_v2_k4_fp16.onnx     # 124.38 MB (required; fast 1-model mode needs only this)
    └── kagami_v2_vrob_fp16.onnx   # 124.38 MB (required for default 2-model mode)
```

On the first run with unaligned images, `InsightFace` automatically downloads `buffalo_l` (SCRFD) to `models/insightface/models/buffalo_l/`.

### 3. Launch the Desktop App

- Double-click **`Kagami4Actress.exe`** to launch the PySide6 dark-mode UI (default: **v2.0 2-model `14.7 ms`** + `Win+Shift+S` clipboard listener).
- If only `kagami_v2_k4_fp16.onnx` is present, it automatically falls back to **1-model fast mode (`7.4 ms`)**.
- Console logs: `Kagami4Actress.exe --console`
- Legacy tkinter UI: `Kagami4Actress.exe --legacy`
- Headless self-test: `.\.venv\Scripts\python.exe app/desktop_tool.py --self-test "face.png" --already-aligned`

---

## Add New Targets Without Retraining

```powershell
# Dry-run enrolling target #810+
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --name-jp "NewTarget" --name-zh "中文名" --input-dir "path/to/images" --dry-run

# Enroll (add --already-aligned if inputs are already 112x112 aligned faces)
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --name-jp "NewTarget" --name-zh "中文名" --input-dir "path/to/images"

# Roll back vectors safely (keeps local clean images & roster.csv)
.\.venv\Scripts\python.exe scripts/05_add_teacher.py --remove-teacher "557_target_dir"
```

---

## License & Disclaimer

- Original code, configs, and documentation are released under the **[MIT License](LICENSE)**.
- Third-party pretrained weights (`InsightFace buffalo_l / antelopev2`, `AdaFace WebFace12M`) and `PySide6-Essentials` (Qt 6) follow their respective upstream licenses and are **not redistributed** under this MIT license; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.
- For personal learning, computer vision fine-grained retrieval research, and lawful offline organization only. Do not use this project to infringe upon anyone's portrait rights or privacy.
