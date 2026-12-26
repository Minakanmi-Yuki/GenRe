# Datasets & Hugging Face Hub Release

GenRe publishes pre-built benchmark shards and trained scorer weights across two Hugging Face repositories:

- **Dataset**: [`jibaoyuan/GenRe-Datasets`](https://huggingface.co/datasets/jibaoyuan/GenRe-Datasets) (`graspnet1b/` and `graspclutter6d/`)
- **Models**: [`jibaoyuan/GenRe-Models`](https://huggingface.co/jibaoyuan/GenRe-Models) (**46** checkpoints: 36 generalist + 10 zero-shot)

All archives are verified via file manifests, exact byte sizes, archive member lists, and structural `.npz`/`.pt` checks.

## Dataset Repository Layout (`jibaoyuan/GenRe-Datasets`)

```text
jibaoyuan/GenRe-Datasets/
├── graspnet1b/                      # 256 frames/scene · train 0000-0099 · test 0100-0189
│   ├── candidates/                  # <det>_<cam>_<split>.tar -> float32[M, 17] + int32[257]
│   ├── labels/                      # L1 analytic force-closure labels (train & optional test)
│   ├── sdf_cache/                   # sdf_cache_88objs.tar (000.pkl..087.pkl)
│   └── metadata/manifest.json
└── graspclutter6d/                  # 13 frames/scene · train 413 scenes · test 235 scenes (4 cameras)
    ├── candidates/                  # realsense, kinect, d415, zivid (train & test)
    ├── labels/                      # L1 analytic force-closure labels (train & test)
    ├── sdf_cache/                   # sdf_cache_200objs.tar (obj_000001.pkl..obj_000200.pkl)
    └── metadata/manifest.json
```

### Fetching Datasets & Raw GraspNet-1B

```bash
# Preview archives without downloading
genre fetch --dataset graspnet1b --camera realsense --detectors gn,eg,hggd,rngnet \
  --split test --components candidates --dry-run

# Download GraspNet-1B RealSense candidates + L1 labels + SDF cache for training
genre fetch --dataset graspnet1b --protocol realsense_generalist --with-labels \
  --components candidates,labels,sdf

# Download GraspClutter6D benchmark shards (test or train/all across realsense/kinect/d415/zivid)
genre fetch --dataset graspclutter6d --camera both --split test \
  --components candidates,labels,sdf
genre fetch --dataset graspclutter6d --camera all --split train \
  --components candidates,labels,sdf

# Stream-extract raw GraspNet-1B RGB-D metadata (depth/label/meta/annotations)
genre fetch --dataset graspnet1b --camera realsense --components raw --workers 16

# Download & extract official raw GraspClutter6D RGB-D scenes (4 cameras: realsense/kinect/d415/zivid)
# Requires 7-Zip (`7zz`/`7z`/`7za`); pass `--split all` for train+test or `--cad-models` for `models_m.7z`
genre fetch --dataset graspclutter6d --components raw --split test --clean-cache --dry-run
genre fetch --dataset graspclutter6d --components raw --split test --clean-cache
```

## Model Repository Naming Convention (`jibaoyuan/GenRe-Models`)

`jibaoyuan/GenRe-Models` contains **46** canonical checkpoints organized into two protocol folders:

- `generalist/<model>_<camera>_generalist.pt` (**36** files: 18 learned scorers × 2 cameras)
- `zeroshot/<model>_<camera>_zeroshot.pt` (**10** files: 5 zero-shot scorers × 2 cameras)

The analytic scorer `gpg_antipodal` requires no learned weights.

### Complete 46-Checkpoint Table

| # | Protocol | Model | Camera | Hub Path | Source Filename | Note |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | generalist | `edge_grasp` | realsense | `generalist/edge_grasp_realsense_generalist.pt` | `final.pt` | — |
| 2 | generalist | `edge_grasp` | kinect | `generalist/edge_grasp_kinect_generalist.pt` | `final.pt` | — |
| 3 | generalist | `gehgn` | realsense | `generalist/gehgn_realsense_generalist.pt` | `final.pt` | — |
| 4 | generalist | `gehgn` | kinect | `generalist/gehgn_kinect_generalist.pt` | `final.pt` | — |
| 5 | generalist | `generalizing_grasp` | realsense | `generalist/generalizing_grasp_realsense_generalist.pt` | `final.pt` | — |
| 6 | generalist | `generalizing_grasp` | kinect | `generalist/generalizing_grasp_kinect_generalist.pt` | `final.pt` | — |
| 7 | generalist | `giga` | realsense | `generalist/giga_realsense_generalist.pt` | `final.pt` | — |
| 8 | generalist | `giga` | kinect | `generalist/giga_kinect_generalist.pt` | `final.pt` | — |
| 9 | generalist | `gpd` | realsense | `generalist/gpd_realsense_generalist.pt` | `final.pt` | — |
| 10 | generalist | `gpd` | kinect | `generalist/gpd_kinect_generalist.pt` | `final.pt` | — |
| 11 | generalist | `gpnet` | realsense | `generalist/gpnet_realsense_generalist.pt` | `final.pt` | — |
| 12 | generalist | `gpnet` | kinect | `generalist/gpnet_kinect_generalist.pt` | `final.pt` | — |
| 13 | generalist | `grare` | realsense | `generalist/grare_realsense_generalist.pt` | `final.pt` | — |
| 14 | generalist | `grare` | kinect | `generalist/grare_kinect_generalist.pt` | `final.pt` | — |
| 15 | generalist | `graspgen` | realsense | `generalist/graspgen_realsense_generalist.pt` | `final.pt` | — |
| 16 | generalist | `graspgen` | kinect | `generalist/graspgen_kinect_generalist.pt` | `final.pt` | — |
| 17 | generalist | `gtg2` | realsense | `generalist/gtg2_realsense_generalist.pt` | `final.pt` | — |
| 18 | generalist | `gtg2` | kinect | `generalist/gtg2_kinect_generalist.pt` | `final.pt` | — |
| 19 | generalist | `l2g` | realsense | `generalist/l2g_realsense_generalist.pt` | `final.pt` | — |
| 20 | generalist | `l2g` | kinect | `generalist/l2g_kinect_generalist.pt` | `final.pt` | — |
| 21 | generalist | `mscq_opnet` | realsense | `generalist/mscq_opnet_realsense_generalist.pt` | `final.pt` | — |
| 22 | generalist | `mscq_opnet` | kinect | `generalist/mscq_opnet_kinect_generalist.pt` | `final.pt` | — |
| 23 | generalist | `neugraspnet` | realsense | `generalist/neugraspnet_realsense_generalist.pt` | `final.pt` | — |
| 24 | generalist | `neugraspnet` | kinect | `generalist/neugraspnet_kinect_generalist.pt` | `final.pt` | — |
| 25 | generalist | `pointnetgpd` | realsense | `generalist/pointnetgpd_realsense_generalist.pt` | `final.pt` | — |
| 26 | generalist | `pointnetgpd` | kinect | `generalist/pointnetgpd_kinect_generalist.pt` | `final_bn_recal.pt` | **BN-recalibrated export** |
| 27 | generalist | `regnet` | realsense | `generalist/regnet_realsense_generalist.pt` | `final.pt` | — |
| 28 | generalist | `regnet` | kinect | `generalist/regnet_kinect_generalist.pt` | `final.pt` | — |
| 29 | generalist | `se3_dif` | realsense | `generalist/se3_dif_realsense_generalist.pt` | `final.pt` | — |
| 30 | generalist | `se3_dif` | kinect | `generalist/se3_dif_kinect_generalist.pt` | `final.pt` | — |
| 31 | generalist | `sixdof_graspnet` | realsense | `generalist/sixdof_graspnet_realsense_generalist.pt` | `final.pt` | — |
| 32 | generalist | `sixdof_graspnet` | kinect | `generalist/sixdof_graspnet_kinect_generalist.pt` | `final.pt` | — |
| 33 | generalist | `vgn` | realsense | `generalist/vgn_realsense_generalist.pt` | `final.pt` | — |
| 34 | generalist | `vgn` | kinect | `generalist/vgn_kinect_generalist.pt` | `final.pt` | — |
| 35 | generalist | `vn_edge_grasp` | realsense | `generalist/vn_edge_grasp_realsense_generalist.pt` | `final.pt` | — |
| 36 | generalist | `vn_edge_grasp` | kinect | `generalist/vn_edge_grasp_kinect_generalist.pt` | `final.pt` | — |
| 37 | zeroshot | `gehgn` | realsense | `zeroshot/gehgn_realsense_zeroshot.pt` | `final.pt` | — |
| 38 | zeroshot | `gehgn` | kinect | `zeroshot/gehgn_kinect_zeroshot.pt` | `final.pt` | — |
| 39 | zeroshot | `gtg2` | realsense | `zeroshot/gtg2_realsense_zeroshot.pt` | `final.pt` | — |
| 40 | zeroshot | `gtg2` | kinect | `zeroshot/gtg2_kinect_zeroshot.pt` | `final.pt` | — |
| 41 | zeroshot | `neugraspnet` | realsense | `zeroshot/neugraspnet_realsense_zeroshot.pt` | `final.pt` | — |
| 42 | zeroshot | `neugraspnet` | kinect | `zeroshot/neugraspnet_kinect_zeroshot.pt` | `final.pt` | — |
| 43 | zeroshot | `pointnetgpd` | realsense | `zeroshot/pointnetgpd_realsense_zeroshot.pt` | `final.pt` | — |
| 44 | zeroshot | `pointnetgpd` | kinect | `zeroshot/pointnetgpd_kinect_zeroshot.pt` | `final.pt` | — |
| 45 | zeroshot | `giga` | realsense | `zeroshot/giga_realsense_zeroshot.pt` | `final.pt` | — |
| 46 | zeroshot | `giga` | kinect | `zeroshot/giga_kinect_zeroshot.pt` | `final.pt` | — |

> **Note on `pointnetgpd_kinect_generalist.pt`**: This checkpoint is intentionally exported from `final_bn_recal.pt` (BatchNorm statistics recalibrated after training on the 16-detector Kinect generalist pool). All other 45 checkpoints are exported from `final.pt`.

### Fetching & Publishing

```bash
# Download GE-HGN checkpoints across both protocols and cameras
genre fetch --models gehgn --model-protocol all --camera both

# Inspect all 46 canonical checkpoint entries
genre hub list-models

# Maintainer packaging & upload
genre hub pack --dataset both --staging-dir staging/datasets
genre hub pack-models --runs-root outputs/runs --staging-dir staging/models
genre hub upload --staging-dir staging/datasets
genre hub upload-models --staging-dir staging/models
```
