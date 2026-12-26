# Third-Party Notices

All original code, configurations, benchmark datasets (`jibaoyuan/GenRe-Datasets`),
and trained model weights (`jibaoyuan/GenRe-Models`) authored by GenRe contributors
are distributed under the **MIT + NO CLAUDE License (MITNC-1.0)** (see [LICENSE](LICENSE)).

To ensure out-of-the-box reproducibility for all 18 external baseline scorers without
requiring external repository clones or C++/CUDA compilation, `genre/third_party/`
vendors minimal, pure-Python network definitions and tiny geometry descriptors from
the upstream repositories below (zero compiled binaries, zero upstream checkpoints).
Each vendored component retains its original upstream copyright and license notice:

| Directory | Upstream Repository | Commit | Upstream License | Used By Scorers |
| :--- | :--- | :---: | :--- | :--- |
| `Edge-Grasp-Network/` | https://github.com/HaojHuang/Edge-Grasp-Network | `4a38e4a` | MIT | `edge_grasp`, `vn_edge_grasp` |
| `FGC-GraspNet/` | https://github.com/luyh20/FGC-GraspNet | `dedc17c` | MIT (per file header) | `sixdof_graspnet` |
| `pytorch_6dof-graspnet/` | https://github.com/jsll/pytorch_6dof-graspnet | `634a18c` | MIT (code); upstream pretrained weights omitted | `sixdof_graspnet` |
| `GIGA/` | https://github.com/UT-Austin-RPL/GIGA | `c7a98b4` | MIT | `vgn`, `giga`, `neugraspnet` |
| `L2G/` | https://github.com/antoalli/L2G | `a86b1ed` | No explicit license file in upstream repo (research/academic use; verify terms with upstream authors before commercial redistribution) | `l2g` |
| `grasp_diffusion/` | https://github.com/robotgradient/grasp_diffusion | `59b633c` | MIT | `se3_dif` |
| `GraspGenX/` | https://github.com/NVlabs/GraspGenX | `16349a5` | Apache-2.0 (+ asset notices) | `graspgen` |

Optional upstream detector repositories cloned into `external/` by `genre detector setup`
are excluded from version control and remain governed solely by their upstream licenses.
