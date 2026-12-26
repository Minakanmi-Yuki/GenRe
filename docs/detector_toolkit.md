# Dual-Path Detector Toolkit

`genre detector` supports two workflows for adding 6-DoF grasp detectors to the GenRe benchmark:

- **Path A (Bring Your Own Predictions)**: Convert existing grasp outputs (`GraspNet`, `Franka`, `Robotiq`, or custom `SE(3)` frames) into validated `SceneShard` `.npz` files without installing external detector codebases.
- **Path B (Managed Adapters)**: Scaffold a new detector config + runner, or run managed adapters (`setup` → `check` → `dump` → `label` → `pipeline`). See the tiered support matrix below before running upstream adapters.

## Inspect Registered Detectors

```bash
genre detector list
genre detector list --json
```

All 19 verified detector specs live in `configs/detectors/<name>.yaml` as the single source of truth (supported cameras, unified `default_alpha: 0.9` — overridable via `--detector-alphas`, `conda_env`, tier, and adapter metadata). **2** detectors (`finegrasp`, `gsnet`) use `conda_env: genre-mink` while the remaining 17 use `genre`.

## Path A: Import & Validate External Predictions

Convert predictions saved as `GraspNet`, `Franka`, `Robotiq`, or generic `SE(3)` transforms into canonical `float32[M, 17]` + `int32[F+1]` `SceneShard` archives:

```bash
# 1. Import external grasp poses (format: graspnet | franka | robotiq | se3)
genre detector import \
  --detector my_detector \
  --input /path/to/raw_predictions \
  --dataset graspnet1b \
  --camera realsense \
  --split test \
  --format franka

# 2. Validate schema, finiteness, SO(3) orthogonality, physical ranges, and 3-scene smoke AP
genre detector validate \
  --detector my_detector \
  --dataset graspnet1b \
  --camera realsense \
  --split test \
  --smoke-ap
```

Pose conventions implemented in `genre/core/pose.py`:
- **Canonical GraspNet 17-D row**: `[score, width, height, depth, R(9 row-major), t(3), object_id]`, where `R[:, 0]` is the approach axis and `t` is the pinch base offset.
- **Franka**: `tip_offset_m = 0.10527`, approach axis = `+z`.
- **Robotiq**: `tip_offset_m = 0.145`, approach axis = `+z`.
- **Custom SE(3)**: arbitrary rotation basis + `tip_offset_m`.

Validation checks frame count (`256` for GraspNet-1B, `13` for GraspClutter6D), `offsets` monotonicity, NaN/Inf absence, rotation matrix orthogonality (`R^T R = I`, `det(R) = +1`), grasp width/depth bounds, and an optional 3-scene smoke AP check (`--smoke-ap`).

## Path B: Scaffold & Run Managed Adapters

Create a new detector YAML config and runner stub:

```bash
genre detector init my_detector \
  --display-name "My Detector (2026)" \
  --cameras realsense kinect \
  --alpha 0.9 \
  --conda-env genre
```

Run the built-in analytic detector (`gpg`) end to end in a stock `genre` environment (for external repos, run `genre detector setup <name>` from a git checkout so `patches/` is present):

```bash
# 1. Verify environment and detector imports (no external repo or weights needed for gpg)
genre detector check gpg --camera realsense

# 2. Dump frozen detector candidate shards (managed dump targets graspnet1b)
genre detector dump --detector gpg --camera realsense --dataset graspnet1b --split test

# 3. Compute L1 analytic force-closure labels (required for training / l1_fast / GraspNet Oracle)
genre detector label --detector gpg --camera realsense --dataset graspnet1b --split train --workers 16

# 4. Or run dump -> label -> validate in one command
genre detector pipeline --detector gpg --camera realsense --dataset graspnet1b --split test
```

### Path B Support Tiers

Managed `genre detector dump` targets `graspnet1b`; for `graspclutter6d`, use `genre fetch --dataset graspclutter6d` or Path A (`genre detector import`). `genre detector setup` clones upstream repositories from a git checkout (where `patches/` resides) but does not provision separate conda environments or upstream weights:

- **Tier A — Out-of-the-box in stock `genre` env**: `gpg` (bundled analytic detector; no external repo or checkpoint required).
- **Tier B — External repo + upstream weights / CUDA extensions**: `gn`, `sbg`, `fgc`, `contact_graspnet`, `6dof_graspnet`, `rgb_matters`, `zerograsp`, `se3_dif`, `graspgen`, `edge_grasp`, `vn_edge_grasp`, `vgn`, `giga` (PointNet2/KNN/method-specific builds & weights), plus `eg`, `gsnet`, and `finegrasp` (require MinkowskiEngine / `genre-mink` and PointNet2; `finegrasp` reuses GSNet's PointNet2 tree, `6dof_graspnet` reuses FGC's PointNet2 shim).
- **Tier C — Path A / frozen shards recommended**: `hggd` (`predict_frame` placeholder) and `rngnet` (upstream API mismatch). Fetch pre-computed shards via `genre fetch --detectors hggd rngnet` or import outputs via `genre detector import`.

## Registered 19 Verified Detectors

| Detector | Cameras | Default `α` | Conda Env | Tier |
| :--- | :---: | ---: | :---: | :---: |
| `gn` | RS, KN | `0.9` | `genre` | 0 |
| `sbg` | RS | `0.9` | `genre` | 0 |
| `eg` | RS, KN | `0.9` | `genre` | 0 |
| `hggd` | RS, KN | `0.9` | `genre` | 0 |
| `rngnet` | RS, KN | `0.9` | `genre` | 0 |
| `finegrasp` | RS | `0.9` | `genre-mink` | 1 |
| `gsnet` | RS, KN | `0.9` | `genre-mink` | 1 |
| `fgc` | RS | `0.9` | `genre` | 1 |
| `rgb_matters` | RS, KN | `0.9` | `genre` | 1 |
| `zerograsp` | RS, KN | `0.9` | `genre` | 2 |
| `gpg` | RS, KN | `0.9` | `genre` | 2 |
| `contact_graspnet` | RS, KN | `0.9` | `genre` | 2 |
| `6dof_graspnet` | RS, KN | `0.9` | `genre` | 2 |
| `se3_dif` | RS, KN | `0.9` | `genre` | 2 |
| `graspgen` | RS, KN | `0.9` | `genre` | 2 |
| `edge_grasp` | RS, KN | `0.9` | `genre` | 2 |
| `vn_edge_grasp` | RS, KN | `0.9` | `genre` | 2 |
| `vgn` | RS, KN | `0.9` | `genre` | 2 |
| `giga` | RS, KN | `0.9` | `genre` | 2 |

Optional upstream repositories cloned into `external/` remain governed by their original upstream licenses (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).
