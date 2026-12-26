# Scorer Zoo & Cross-Dataset Transfer

GenRe benchmarks **19 pure-geometry 6-DoF grasp quality estimators**: our proposed **GE-HGN** plus **18 external baseline scorers** spanning analytic, local point-cloud/projection, implicit neural fields, SE(3)-equivariant/diffusion models, graph neural networks, and foundation discriminators.

## Pure 15-D Pose Isolation

Every scorer inherits from `BaseScorer` or `TorchScorer` (`genre/models/base.py`), which strips detector confidence (column `0`) and object ID (column `16`) before calling `_score_pure_frame` or `forward_frame`. All scorers receive **only** the pure 15-D grasp geometry `[w, h, d, R(9), t(3)]` plus calibrated RGB-D observations.

## Complete 19-Scorer Catalog

| Model Key | Scorer | Paradigm | Venue | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `gehgn` | **GE-HGN** (Ours) | Graph / Equivariant | — | C2-equivariant dual-box graph + antipodal cross-jaw interaction; training-only Amodal CAD distillation |
| `gpg_antipodal` | GPG / Dex-Net 2.0 Antipodal | Analytic | ISRR / RSS 2017 | Training-free antipodal & collision-free scorer |
| `gpd` | GPD 15-Channel CNN | Local Projection | IJRR 2017 | 3-view orthographic projection CNN |
| `pointnetgpd` | PointNetGPD | Local Point Cloud | ICRA 2019 | Closing-region PointNet evaluator |
| `sixdof_graspnet` | 6-DoF GraspNet | Local Object + Gripper | ICCV 2019 | PointNet++ grasp evaluator |
| `vgn` | VGN | Implicit Neural Field | CoRL 2020 | 3D-CNN TSDF volumetric scorer |
| `gpnet` | GPNet | Graph / Context | arXiv 2020 | Dual-branch antipodal & pose classifier |
| `regnet` | REGNet (Stage 3) | Local Gripper | ICRA 2021 | Gripper-region score evaluation network |
| `giga` | GIGA | Implicit Neural Field | RSS 2021 | ConvONet implicit affordance & TSDF scorer |
| `mscq_opnet` | MSCQ + OpNet | Local Gripper | CoRL 2022 | Scale-Balanced-Grasp multi-scale cylinder grouping |
| `l2g` | L2G | Graph / Context | ECCV 2022 | DeCo GraphConv + GraspClassifier |
| `se3_dif` | SE(3)-DiffusionFields | Energy / Diffusion | ICRA 2023 | Negative energy grasp scorer (`default_lr=1e-4`) |
| `edge_grasp` | EdgeGraspNet | Graph / Context | ICRA 2023 | Contact-edge GNN evaluator |
| `vn_edge_grasp` | VN-EdgeGraspNet | Equivariant VN | ICRA 2023 | SE(3)-equivariant Vector-Neuron evaluator (`default_lr=1e-4`) |
| `generalizing_grasp` | Generalizing-Grasp | Local Gripper | CVPR 2024 | Domain-prior GraspScoreNet |
| `gtg2` | Grasp the Graph 2.0 | Graph / Context | arXiv 2025 | Dual-box MaxSAGE graph scorer |
| `graspgen` | GraspGen / GraspGenX | Foundation Discriminator | ICRA 2026 | PTv3 discriminator backbone |
| `neugraspnet` | NeuGraspNet | Implicit Neural Field | RSS 2023 | Tri-plane neural surface + DGCNN evaluator |
| `grare` | GraRe (Pure-Geometry) | Multi-Shell Transformer | Ours (Adaptation) | ShellAttn + Pose-FiLM + TierTransformer without raw confidence |

All model hyperparameters live in `configs/models/<key>.yaml`.

## Camera-Distance Centering (`center` `t_norm`)

When transferring a GraspNet-1B-trained GE-HGN checkpoint to a new dataset or camera setup (such as **GraspClutter6D**) whose working distance differs from the training distribution, raw translation norm `||t||` shifts out-of-distribution.

At evaluation (`model.eval()`), GE-HGN automatically centers the scalar `translation_norm` fed into the jaw encoder:

```text
frame_med = median(||t||)   # across all poses in the frame; falls back to d_src if empty/non-finite/< 0.05 m
t_center  = clamp(d_src + (||t|| - frame_med), 0.25, 0.65)
```

- Source-domain anchors (`genre/core/paths.py`):
  - `realsense` / `d415` / `zivid`: `d_src = 0.4155 m`
  - `kinect`: `d_src = 0.4381 m`
- True 3D grasp poses are used unchanged for dual-box point cropping and viewing direction `view = -R^T t / (||t|| + 1e-6)`; **only** the scalar `translation_norm` input uses `t_center`.
- During training (`model.train()`), centering is off by default for single-source training, auto-enabled for multi-source (`--train-sources`) training, and controllable via `--train-center-t-norm` / `--no-train-center-t-norm`.

## Training Objectives & Protocols

All trainable scorers share `ScorerCriterion` (`genre/engine/losses.py`) with 5 objectives (`bce`, `smooth_l1`, `ranknet`, `listmle`, `hybrid`) and 3-group outcome balancing plus equal detector weighting. The 4 canonical presets under `configs/protocols/` train for **80 epochs**:

- `realsense_generalist` (19 seen detectors)
- `kinect_generalist` (16 seen detectors)
- `realsense_zeroshot` (14 seen + 5 unseen: `hggd`, `gn`, `gpg`, `zerograsp`, `se3_dif`)
- `kinect_zeroshot` (11 seen + 5 unseen: `hggd`, `gn`, `gpg`, `zerograsp`, `se3_dif`)

## High-Level CLI Protocol Overrides

Both `genre train`, `genre eval`, and `genre bench` accept declarative overrides without editing YAML files:

```bash
# Train on a custom subset of detectors
genre train --model gehgn --protocol realsense_generalist \
  --train-detectors gn,eg,hggd,rngnet --epochs 80

# Cross-dataset transfer to GraspClutter6D
genre eval --model gehgn --checkpoint path/to/gehgn_realsense_generalist.pt \
  --train-dataset graspnet1b --eval-dataset graspclutter6d \
  --camera realsense --eval-camera realsense --backend official

# Custom zero-shot split (automatic leakage guard rejects train/unseen overlap)
genre bench --model gtg2 --camera kinect \
  --train-detectors eg,rngnet,gsnet --unseen-detectors gn,hggd,gpg \
  --backend l1_fast
```

See [datasets_and_hub.md](datasets_and_hub.md) for released weights and [detector_toolkit.md](detector_toolkit.md) for detector onboarding.
