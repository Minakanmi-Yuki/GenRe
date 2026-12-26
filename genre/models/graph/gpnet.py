"""GPNet Dual-Branch Antipodal & Grasp Pose Classifier (`gpnet`, 2020, `mode: trainable`).

Reference:
    Wu, Chen, Cao, Zhang, Tai, Sun, Jia, "Grasp Proposal Networks: An End-to-End Solution
    for Visual Learning of Robotic Grasps", arXiv:2009.12606, 2020.
    Official repo: https://github.com/Gorilla-Lab-SCUT/GPNet (`external/GPNet`)

Implements `GraspPoseNet`'s candidate evaluation modules (`lib/gpnet.py` `PointNetFeat`,
`GridFeat`, `AntipodalPredictBatch`, and `GraspClassifier`):
  1. `PointNetFeat` (`4 PointNet++ MSG SA + 4 FP + Conv1d(128, 128)`) encodes the foreground
     / scene point cloud once per frame into `128-D` per-point features.
  2. Dual-branch evaluation per pure `15-D` candidate pose:
     - `AntipodalPredictBatch`: gathers `K=50` local point features around `contact1` +
       `GridFeat(contact2 - contact1)` (`3 -> 64 -> 128`), pooled via `Conv2d(128, 128, (1, K))`
       -> `Conv1d(128 -> 512 -> 256)`.
     - `GraspClassifier`: gathers `K=50` local point features around `grasp_center` +
       `GridFeat([grasp_center, cos_angle])` (`4 -> 64 -> 128`), pooled via
       `Conv2d(128, 128, (1, K))` -> `Conv1d(128 -> 512 -> 256)`.
  3. Concatenates both `256-D` branches (`512-D`) into `ScorerHeadBundle(512)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation
from genre.kernels.geom import knn_3d_streaming_triton
from genre.kernels.obs_ops import voxel_downsample_torch
from genre.kernels.pointnet2 import (
    PointNetFPBlock,
    PointNetSAMSGBlock,
    make_shared_mlp_1d,
)
from genre.models.base import TorchScorer, register_scorer
from genre.models.graph.l2g import poses_to_l2g_contacts_and_cos_angle
from genre.models.heads import ScorerHeadBundle


class _GPNetPointFeat(nn.Module):
    """4-stage PointNet++ MSG + 4-stage FP scene backbone (`GPNet/lib/gpnet.py` `PointNetFeat`)."""

    def __init__(self) -> None:
        super().__init__()
        self.sa0 = PointNetSAMSGBlock(
            npoint=1024,
            radii=[0.05, 0.10],
            nsamples=[16, 32],
            mlps=[[0, 16, 16, 32], [0, 32, 32, 64]],
        )
        self.sa1 = PointNetSAMSGBlock(
            npoint=256,
            radii=[0.10, 0.20],
            nsamples=[16, 32],
            mlps=[[96, 64, 64, 128], [96, 64, 96, 128]],
        )
        self.sa2 = PointNetSAMSGBlock(
            npoint=64,
            radii=[0.20, 0.40],
            nsamples=[16, 32],
            mlps=[[256, 128, 196, 256], [256, 128, 196, 256]],
        )
        self.sa3 = PointNetSAMSGBlock(
            npoint=16,
            radii=[0.40, 0.80],
            nsamples=[16, 32],
            mlps=[[512, 256, 256, 512], [512, 256, 384, 512]],
        )
        self.fp3 = PointNetFPBlock([1024 + 512, 512, 512])
        self.fp2 = PointNetFPBlock([512 + 256, 512, 512])
        self.fp1 = PointNetFPBlock([512 + 96, 256, 256])
        self.fp0 = PointNetFPBlock([256, 128, 128])
        self.fc = make_shared_mlp_1d([128, 128], bn=True)

    def forward(self, pc: Tensor) -> Tensor:
        """Args: `pc (1, N, 3)` -> `(1, 128, N)`."""
        l0_xyz = pc
        l1_xyz, l1_f = self.sa0(l0_xyz, None)
        l2_xyz, l2_f = self.sa1(l1_xyz, l1_f)
        l3_xyz, l3_f = self.sa2(l2_xyz, l2_f)
        l4_xyz, l4_f = self.sa3(l3_xyz, l3_f)

        f3 = self.fp3(l3_xyz, l4_xyz, l3_f, l4_f)
        f2 = self.fp2(l2_xyz, l3_xyz, l2_f, f3)
        f1 = self.fp1(l1_xyz, l2_xyz, l1_f, f2)
        f0 = self.fp0(l0_xyz, l1_xyz, None, f1)
        return self.fc(f0)


class _WeightedProposalBranch(nn.Module):
    """Learned `Conv2d(128, 128, (1, K))` weighted aggregator + `Conv1d(128->512->256)`."""

    def __init__(self, point_num: int = 50) -> None:
        super().__init__()
        self.weighted_mean = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=(1, point_num), padding=0),
            nn.ReLU(inplace=True),
        )
        self.trunk = make_shared_mlp_1d([128, 512, 256], bn=True)

    def forward(self, gather_feat: Tensor) -> Tensor:
        """Args: `gather_feat (C, K, 128)` -> `(C, 256)`."""
        x = gather_feat.permute(2, 0, 1).unsqueeze(0).contiguous()
        pooled = self.weighted_mean(x).squeeze(-1)
        return self.trunk(pooled).squeeze(0).transpose(0, 1).contiguous()


@dataclass(frozen=True)
class _GPNetConfig:
    local_point_num: int = 50
    max_scene_points: int = 2048
    voxel_size: float = 0.004
    dropout: float = 0.1
    batch_size: int = 256


_GPNET_PARAM_KEYS: frozenset[str] = frozenset(_GPNetConfig.__dataclass_fields__)


def _table_up_axis_cam(obs: FrameObservation, device: torch.device) -> Tensor:
    up_np = np.asarray(obs.table_from_cam[2, :3], dtype=np.float32)
    up_norm = float(np.linalg.norm(up_np))
    up_np = (up_np / up_norm) if up_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return torch.from_numpy(up_np).to(device, dtype=torch.float32)


def _pair_knn_indices(
    q1: Tensor,
    q2: Tensor,
    pts_norm: Tensor,
    *,
    local_point_num: int,
) -> tuple[Tensor, Tensor]:
    k_nb = min(local_point_num, pts_norm.shape[0])
    idx1: Tensor | None = None
    idx2: Tensor | None = None
    if pts_norm.is_cuda and k_nb <= 64:
        t1 = knn_3d_streaming_triton(q1, pts_norm, k_nb)
        t2 = knn_3d_streaming_triton(q2, pts_norm, k_nb)
        if t1 is not None and t2 is not None:
            idx1, idx2 = t1[1], t2[1]
    if idx1 is None or idx2 is None:
        d1 = torch.cdist(q1, pts_norm, compute_mode="donot_use_mm_for_euclid_dist")
        idx1 = d1.topk(k_nb, dim=1, largest=False).indices
        d2 = torch.cdist(q2, pts_norm, compute_mode="donot_use_mm_for_euclid_dist")
        idx2 = d2.topk(k_nb, dim=1, largest=False).indices
    if k_nb < local_point_num:
        pad = local_point_num - k_nb
        idx1 = torch.cat([idx1, idx1[:, :1].expand(-1, pad)], dim=1)
        idx2 = torch.cat([idx2, idx2[:, :1].expand(-1, pad)], dim=1)
    return idx1, idx2


@register_scorer("gpnet")
class GPNetScorer(TorchScorer):
    """GPNet (`PointNetFeat MSG + AntipodalPredictBatch + GraspClassifier`) scorer."""

    def __init__(
        self,
        *,
        mode: str = "trainable",
        checkpoint: str | Path | None = None,
        device: str | torch.device | None = None,
        paths: AssetPaths | None = None,
        **params: Any,
    ) -> None:
        super().__init__(mode=mode, device=device, paths=paths)
        unknown = sorted(set(params) - _GPNET_PARAM_KEYS)
        if unknown:
            raise TypeError(f"GPNetScorer got unexpected keyword argument(s): {unknown}")
        cfg = _GPNetConfig(**params)
        self.local_point_num = int(cfg.local_point_num)
        self.max_scene_points = int(cfg.max_scene_points)
        self.voxel_size = float(cfg.voxel_size)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"gpnet: batch_size must be >= 1, got {cfg.batch_size}")

        self.point_feat = _GPNetPointFeat()
        self.grid_feat = make_shared_mlp_1d([3, 64, 128], bn=True)
        self.grid_angle_feat = make_shared_mlp_1d([4, 64, 128], bn=True)
        self.antipodal_branch = _WeightedProposalBranch(point_num=self.local_point_num)
        self.grasp_cls_branch = _WeightedProposalBranch(point_num=self.local_point_num)
        self.heads = ScorerHeadBundle(512, dropout=float(cfg.dropout))
        self._finalize_no_ots_init(checkpoint)

    def _prepare_scene_points(self, obs: FrameObservation) -> Tensor | None:
        fg = obs.foreground_points()
        src_np = fg if len(fg) >= 16 else obs.scene_points()
        if len(src_np) < 8:
            return None
        pts = torch.from_numpy(np.ascontiguousarray(src_np, dtype=np.float32)).to(self.device)
        if self.voxel_size > 0:
            pts = voxel_downsample_torch(pts, self.voxel_size)
        if pts.shape[0] < 8:
            return None
        if pts.shape[0] > self.max_scene_points:
            rng = np.random.default_rng(9000 + obs.scene_id * 1000 + obs.frame_id)
            sel_np = rng.choice(pts.shape[0], size=self.max_scene_points, replace=False)
            pts = pts[torch.from_numpy(sel_np).to(self.device)]
        return pts

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            empty = torch.zeros((0, 512), dtype=torch.float32, device=self.device)
            return self.heads(empty, score_only=score_only)

        pts = self._prepare_scene_points(obs)
        if pts is None:
            return self.heads(torch.zeros((n, 512), device=self.device), score_only=score_only)

        center_mean = pts.mean(dim=0, keepdim=True)
        pts_norm = pts - center_mean
        ap_x = self.point_feat(pts_norm.unsqueeze(0)).squeeze(0).transpose(0, 1).contiguous()

        poses_t = torch.from_numpy(poses_15d).to(self.device, dtype=torch.float32)
        up_axis = _table_up_axis_cam(obs, self.device)
        c1, c2, cos_ang = poses_to_l2g_contacts_and_cos_angle(
            poses_t, center_mean.expand(n, 3), up_axis_cam=up_axis
        )
        g_center = 0.5 * (c1 + c2)
        gf_in = (c2 - c1).transpose(0, 1).unsqueeze(0)
        gf_emb = self.grid_feat(gf_in).squeeze(0).transpose(0, 1)
        gaf_in = torch.cat([g_center, cos_ang], dim=-1).transpose(0, 1).unsqueeze(0)
        gaf_emb = self.grid_angle_feat(gaf_in).squeeze(0).transpose(0, 1)

        eff_bs = (
            max(self.batch_size, 2048)
            if (self.device.type == "cuda" and not self.training)
            else self.batch_size
        )
        out_chunks = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            idx_c1, idx_gc = _pair_knn_indices(
                c1[st:ed], g_center[st:ed], pts_norm, local_point_num=self.local_point_num
            )
            h_ap = self.antipodal_branch(ap_x[idx_c1] + gf_emb[st:ed].unsqueeze(1))
            h_cls = self.grasp_cls_branch(ap_x[idx_gc] + gaf_emb[st:ed].unsqueeze(1))
            out_chunks.append(torch.cat([h_ap, h_cls], dim=-1))

        return self.heads(torch.cat(out_chunks, dim=0), score_only=score_only)
