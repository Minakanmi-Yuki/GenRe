<div align="center">

<h2>GenRe: Towards Generalist 6-DoF Grasp Quality Estimation<br>via Equivariant Heterogeneous Graph Networks</h2>

<p>
  Jibao Yuan<sup>*</sup> &nbsp;·&nbsp; Zixiang Zhao<sup>*</sup> &nbsp;·&nbsp; Wensong Xu &nbsp;·&nbsp; Chao Xu<br>
  Xieyuanli Chen &nbsp;·&nbsp; Longwen Chen &nbsp;·&nbsp; Chuang Cheng &nbsp;·&nbsp; Shaofei Chen<sup>†</sup><br>
  <sub>College of Intelligence Science and Technology, National University of Defense Technology &nbsp;·&nbsp; *Equal contribution &nbsp;·&nbsp; †Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.38039"><img src="assets/badges/paper-arxiv.svg" alt="arXiv: 2612.38039" height="20"></a>
  <a href="https://huggingface.co/jibaoyuan/GenRe-Models"><img src="assets/badges/model-huggingface.svg" alt="Models" height="20"></a>
  <a href="https://huggingface.co/datasets/jibaoyuan/GenRe-Datasets"><img src="assets/badges/dataset-huggingface.svg" alt="Datasets" height="20"></a>
  <a href="LICENSE"><img src="assets/badges/license-mitnc.svg" alt="License: MITNC-1.0" height="20"></a>
  <br>
  <a href="#highlights"><img src="assets/badges/nav-highlights.svg" alt="Highlights" height="20"></a>
  <a href="#benchmark-results"><img src="assets/badges/nav-results.svg" alt="Results" height="20"></a>
  <a href="#quick-start"><img src="assets/badges/nav-quickstart.svg" alt="Quick Start" height="20"></a>
  <a href="#documentation"><img src="assets/badges/nav-docs.svg" alt="Docs" height="20"></a>
  <a href="#citation"><img src="assets/badges/cite-bibtex.svg" alt="Citation" height="20"></a>
</p>

<p>
  <a href="https://youtu.be/QcWJ5ZNSZ2c"><strong>Paper talk</strong> (YouTube, 11:49)</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/jibaoyuan/GenRe-Models/resolve/main/media/GenRe-Demo.mp4"><strong>Robot demo</strong> (MP4, 3:19)</a>
</p>

<img src="assets/overview.png" alt="Overview of the GenRe framework and GE-HGN architecture" width="82%">

<p><em>Overview of the <strong>GenRe</strong> unified benchmark framework and the <strong>GE-HGN</strong> equivariant grasp quality estimator.</em></p>

</div>

---

**GenRe** is a unified pure-geometry benchmark and framework for **generalist 6-DoF grasp quality estimation** across heterogeneous grasp detectors and RGB-D datasets. It provides **GE-HGN** alongside **18 cross-paradigm baseline scorers** under a single 15-D pose interface, with native support for **GraspNet-1B** and **GraspClutter6D**.

## Highlights

- ✨ **GE-HGN** — C₂-equivariant dual-box heterogeneous graph network with Amodal CAD distillation.
- 🎯 **19 Pure-Geometry Scorers** — Benchmarks GE-HGN and 18 baseline scorers under a unified 15-D grasp pose interface ([Scorer Zoo](docs/scorer_zoo.md)).
- 🌐 **Multi-Dataset & Multi-Camera** — Single- and multi-source training and evaluation across **GraspNet-1B** and **GraspClutter6D** (4 RGB-D sensors), plus exact Physical Oracle upper bounds (`genre eval --oracle`).
- 🧰 **Dual-Path Detector Toolkit** — Import custom grasp predictions (`GraspNet`, `Franka`, `Robotiq`, `SE(3)`) or run 19 managed detector adapters end to end ([Detector Toolkit](docs/detector_toolkit.md)).

## Benchmark Results

All tables report official Average Precision (`AP`) on **RealSense** and **Kinect**.

### GraspNet-1B Generalist (19 RS / 16 KN Detectors)

| Method | RealSense AP | Δ vs Initial | Kinect AP | Δ vs Initial |
| :--- | ---: | ---: | ---: | ---: |
| Initial (Raw Detector) | 28.04 | — | 21.79 | — |
| PointNetGPD | 35.93 | +7.89 | 27.87 | +6.08 |
| GTG 2.0 | 39.41 | +11.37 | 30.57 | +8.78 |
| GIGA | 39.68 | +11.64 | 30.97 | +9.18 |
| NeuGraspNet | 40.02 | +11.98 | 31.55 | +9.76 |
| **GE-HGN** | **41.70** | **+13.66** | **32.93** | **+11.14** |
| *Physical Oracle (Upper Bound)* | *56.56* | *+28.52* | *47.16* | *+25.37* |

### GraspNet-1B Unseen-5 Zero-Shot (`hggd`, `gn`, `gpg`, `zerograsp`, `se3_dif`)

| Method | RealSense AP | Δ vs Initial | Kinect AP | Δ vs Initial |
| :--- | ---: | ---: | ---: | ---: |
| Initial (Raw Detector) | 26.95 | — | 21.97 | — |
| PointNetGPD | 33.34 | +6.39 | 26.91 | +4.94 |
| GTG 2.0 | 39.20 | +12.25 | 30.14 | +8.17 |
| GIGA | 39.75 | +12.80 | 30.86 | +8.89 |
| NeuGraspNet | 39.86 | +12.91 | 31.11 | +9.14 |
| **GE-HGN** | **41.71** | **+14.76** | **32.67** | **+10.70** |
| *Physical Oracle (Upper Bound)* | *55.54* | *+28.59* | *45.92* | *+23.95* |

### GraspClutter6D Cross-Object Zero-Shot (235 Scenes: 80 Table / 79 Bin / 76 Shelf)

| Method | RealSense AP | Δ vs Initial | Kinect AP | Δ vs Initial |
| :--- | ---: | ---: | ---: | ---: |
| Initial (Raw Detector) | 11.71 | — | 9.05 | — |
| GIGA | 10.64 | -1.07 | 8.44 | -0.61 |
| NeuGraspNet | 12.14 | +0.43 | 9.84 | +0.79 |
| PointNetGPD | 14.62 | +2.91 | 11.94 | +2.89 |
| GTG 2.0 | 15.73 | +4.02 | 12.88 | +3.83 |
| **GE-HGN** | **16.30** | **+4.59** | **13.46** | **+4.41** |
| *Physical Oracle (Upper Bound)* | *27.73* | *+16.02* | *23.19* | *+14.14* |

## Quick Start

### ⚙️ 1. Installation

```bash
bash scripts/setup_env.sh --env-name genre --python 3.11 --cuda auto
conda activate genre
genre check --device auto --detectors
```

### 📦 2. Download Models & Data

```bash
# Pretrained GE-HGN checkpoints (46 total weights available across 19 scorers)
genre fetch --models gehgn --model-protocol all --camera both

# Raw GraspNet-1B observations + object CAD meshes (pass --no-cad-models for eval-only)
genre fetch --dataset graspnet1b --components raw --camera rs

# GraspNet-1B candidates, L1 labels, and SDF cache
genre fetch --dataset graspnet1b --protocol realsense_generalist --split all --with-labels \
  --components candidates,labels,sdf
```

<details>
<summary><strong>📷 GraspClutter6D (4 Cameras · 413 Train + 235 Test)</strong></summary>

```bash
# Official raw scenes (requires 7-Zip `7z`/`7zz`) & benchmark shards (test)
genre fetch --dataset graspclutter6d --components raw --split test --clean-cache
genre fetch --dataset graspclutter6d --camera both --split test --components candidates,labels,sdf

# Optional: fetch train split & CAD meshes for GraspClutter6D or multi-dataset training
genre fetch --dataset graspclutter6d --components raw --split train --cad-models --clean-cache
genre fetch --dataset graspclutter6d --camera d415 --split train --components candidates,labels,sdf
```

</details>

### 🚀 3. Train & Evaluate

```bash
# Train GE-HGN on GraspNet-1B RealSense (80 epochs, 19 detectors)
genre train --model gehgn --protocol realsense_generalist

# Official AP evaluation (or --backend l1_fast for fast sweeps)
genre eval --model gehgn \
  --checkpoint data/genre-assets/checkpoints/genre_models/generalist/gehgn_realsense_generalist.pt \
  --protocol realsense_generalist --backend official

# End-to-end train -> score -> eval -> report workflow
genre bench --model gehgn --protocol realsense_generalist --backend l1_fast
```

<details>
<summary><strong>🔀 Zero-Shot, Cross-Dataset Transfer, Oracle & Multi-Dataset Mixing</strong></summary>

```bash
# Unseen-5 zero-shot training
genre train --model gehgn --protocol realsense_zeroshot

# Multi-dataset weighted mixed training
genre train --model gehgn \
  --train-sources graspnet1b:realsense=1.0 graspclutter6d:d415=0.5

# Cross-dataset transfer evaluation on GraspClutter6D
genre eval --model gehgn \
  --checkpoint data/genre-assets/checkpoints/genre_models/generalist/gehgn_realsense_generalist.pt \
  --train-dataset graspnet1b --eval-dataset graspclutter6d \
  --camera realsense --eval-camera realsense --backend official

# Physical Oracle upper bound
genre eval --oracle --dataset graspclutter6d --camera realsense --detectors gn,eg,hggd,rngnet
```

</details>

## Documentation

| Guide | Overview |
| :--- | :--- |
| 📦 [Datasets & Hub](docs/datasets_and_hub.md) | [`jibaoyuan/GenRe-Datasets`](https://huggingface.co/datasets/jibaoyuan/GenRe-Datasets) layout & full 46-checkpoint [`jibaoyuan/GenRe-Models`](https://huggingface.co/jibaoyuan/GenRe-Models) catalog |
| 🧠 [Scorer Zoo](docs/scorer_zoo.md) | Complete 19-scorer catalog, 15-D pose interface, training objectives & CLI protocol overrides |
| 🛠️ [Detector Toolkit](docs/detector_toolkit.md) | Path A (`import` / `validate`) for custom poses & Path B managed pipelines for 19 adapters |
| 📄 [Third-Party Notices](THIRD_PARTY_NOTICES.md) | Upstream attributions and licenses for vendored components |

<details>
<summary><strong>💻 Unified CLI Reference</strong></summary>

```text
genre fetch     Download datasets (GraspNet-1B / GraspClutter6D), raw scenes, and pretrained models
genre check     Verify runtime, CUDA/Triton/Numba/Open3D, scorer smoke tests, and asset integrity
genre train     Train GE-HGN or any of the 18 baseline scorers (single- or multi-source)
genre eval      Score candidates, compute official/l1_fast AP reports, or run Physical Oracle
genre bench     Run end-to-end train -> score -> eval -> report benchmark workflows
genre detector  List, scaffold, import, validate, or run managed detector pipelines
genre hub       Package, list canonical checkpoints, and publish releases to Hugging Face Hub
```

</details>

## License

Original code, configurations, benchmark datasets (`jibaoyuan/GenRe-Datasets`), and model weights (`jibaoyuan/GenRe-Models`) are released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [LICENSE](LICENSE). Vendored components under `genre/third_party/` retain their original upstream licenses — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{yuan2026genre,
  title   = {Towards Generalist 6-DoF Grasp Quality Estimation via Equivariant Heterogeneous Graph Networks},
  author  = {Yuan, Jibao and Zhao, Zixiang and Xu, Wensong and Xu, Chao and Chen, Xieyuanli and Chen, Longwen and Cheng, Chuang and Chen, Shaofei},
  journal = {arXiv preprint arXiv:2612.38039},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.38039}
}
```
