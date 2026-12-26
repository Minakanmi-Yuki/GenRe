"""Multi-Scale Cylinder Grouping + OperationNet Evaluator (`mscq_opnet`, CoRL 2022).

Reference:
    Ma, Huang, "Towards Scale Balanced 6-DoF Grasp Detection in Cluttered Scenes", CoRL 2022.
    Official repo: https://github.com/mahaoxiang822/Scale-Balanced-Grasp
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation, scene_points_torch
from genre.kernels.crops import crop_multiscale_cylinders_batch
from genre.kernels.obs_ops import voxel_downsample_torch
from genre.kernels.pointnet2 import (
    PointNetFPBlock,
    PointNetSABlock,
    SafeBatchNorm1d,
    make_shared_mlp_2d,
    run_pointnet_mlp_nhwc_amax,
    three_nn_interpolate,
)
from genre.kernels.runtime import choose_training_batch_and_ckpt
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


class _SeedContextBackbone(nn.Module):
    """4-SA + 2-FP PointNet++ scene seed encoder (`Scale-Balanced-Grasp/models/backbone.py`)."""

    def __init__(self) -> None:
        super().__init__()
        self.sa1 = PointNetSABlock(
            npoint=1024, radius=0.04, nsample=32, mlp=[0, 64, 64, 128], normalize_xyz=True
        )
        self.sa2 = PointNetSABlock(
            npoint=512, radius=0.10, nsample=32, mlp=[128, 128, 128, 256], normalize_xyz=True
        )
        self.sa3 = PointNetSABlock(
            npoint=256, radius=0.20, nsample=16, mlp=[256, 128, 128, 256], normalize_xyz=True
        )
        self.sa4 = PointNetSABlock(
            npoint=128, radius=0.30, nsample=16, mlp=[256, 128, 128, 256], normalize_xyz=True
        )
        self.fp1 = PointNetFPBlock([256 + 256, 256, 256])
        self.fp2 = PointNetFPBlock([256 + 256, 256, 256])

    def forward(self, pc: Tensor) -> tuple[Tensor, Tensor]:
        sa1_xyz, sa1_f = self.sa1(pc, None)
        sa2_xyz, sa2_f = self.sa2(sa1_xyz, sa1_f)
        sa3_xyz, sa3_f = self.sa3(sa2_xyz, sa2_f)
        sa4_xyz, sa4_f = self.sa4(sa3_xyz, sa3_f)
        f = self.fp1(sa3_xyz, sa4_xyz, sa3_f, sa4_f)
        f = self.fp2(sa2_xyz, sa3_xyz, sa2_f, f)
        return sa2_xyz, f


class _DepthBranchConv(nn.Module):
    """`OperationNet` / `ToleranceNet` 2-layer `Conv1d(256 -> 128 -> 128)` over depth bands."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(256, 128, 1)
        self.bn1 = SafeBatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 128, 1)
        self.bn2 = SafeBatchNorm1d(128)

    def forward(self, vp_feat: Tensor) -> Tensor:
        x = F.relu(self.bn1(self.conv1(vp_feat)), inplace=True)
        return F.relu(self.bn2(self.conv2(x)), inplace=True)


@dataclass(frozen=True)
class _MSCQConfig:
    cylinder_radius: float = 0.08
    hmin: float = -0.02
    hmax_list: tuple[float, ...] = (0.01, 0.02, 0.03, 0.04)
    nsample: int = 64
    max_scene_points: int = 4096
    voxel_size: float = 0.003
    dropout: float = 0.1
    batch_size: int = 192


_MSCQ_PARAM_KEYS: frozenset[str] = frozenset(_MSCQConfig.__dataclass_fields__)


@register_scorer("mscq_opnet")
class MSCQOperationNetScorer(TorchScorer):
    """Scale-Balanced-Grasp (CoRL 2022) Multi-Scale Cylinder Query + OperationNet scorer."""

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
        unknown = sorted(set(params) - _MSCQ_PARAM_KEYS)
        if unknown:
            raise TypeError(f"MSCQOperationNetScorer got unexpected keyword argument(s): {unknown}")
        cfg = _MSCQConfig(**params)
        r = float(cfg.cylinder_radius)
        self.radii = (0.25 * r, 0.50 * r, 0.75 * r, 1.00 * r)
        self.hmin = float(cfg.hmin)
        self.hmax_list = tuple(float(h) for h in cfg.hmax_list)
        self.nsample = int(cfg.nsample)
        self.max_scene_points = int(cfg.max_scene_points)
        self.voxel_size = float(cfg.voxel_size)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"mscq_opnet: batch_size must be >= 1, got {cfg.batch_size}")

        n_scales = len(self.radii)
        self.backbone = _SeedContextBackbone()
        self.scale_mlps = nn.ModuleList(
            make_shared_mlp_2d([3, 64, 128, 256]) for _ in range(n_scales)
        )
        self.fuse_multi_scale = nn.Sequential(
            nn.Conv1d(256 * n_scales, 256, 1),
            SafeBatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.gate_fusion = nn.Sequential(nn.Conv1d(256, 256, 1), nn.Sigmoid())
        self.operation_branch = _DepthBranchConv()
        self.tolerance_branch = _DepthBranchConv()
        self.register_buffer(
            "depth_anchors",
            torch.tensor(self.hmax_list, dtype=torch.float32),
            persistent=False,
        )
        self.geom_embed = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.readout_proj = nn.Sequential(
            nn.Linear(128 + 128 + 64, 256),
            SafeBatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.heads = ScorerHeadBundle(256, dropout=float(cfg.dropout))
        self._finalize_no_ots_init(checkpoint)

    def obs_voxel_precompute_spec(self) -> tuple[float, float, str] | None:
        return (self.voxel_size, 0.04, "floor") if self.voxel_size > 0.0 else None

    def _prepare_scene_clouds(self, obs: FrameObservation) -> tuple[Tensor, Tensor] | None:
        cached = (
            obs.cached_voxel_points(voxel_size=self.voxel_size, workspace_margin=0.04, mode="floor")
            if self.voxel_size > 0.0
            else None
        )
        if cached is not None:
            if len(cached) < 8:
                return None
            pts_ds = torch.from_numpy(np.ascontiguousarray(cached, dtype=np.float32)).to(
                self.device
            )
        else:
            pts_full = scene_points_torch(obs, self.device)
            if pts_full.shape[0] < 8:
                return None
            pts_ds = (
                voxel_downsample_torch(pts_full, self.voxel_size)
                if self.voxel_size > 0
                else pts_full
            )
            if pts_ds.shape[0] < 8:
                return None

        pts_bb = pts_ds
        if pts_bb.shape[0] > self.max_scene_points:
            rng = np.random.default_rng(5000 + obs.scene_id * 1000 + obs.frame_id)
            pick = rng.choice(pts_bb.shape[0], size=self.max_scene_points, replace=False)
            pts_bb = pts_bb[torch.from_numpy(pick).to(self.device)]
        return pts_ds, pts_bb

    def _select_batch_size(self, n: int) -> int:
        if self.device.type != "cuda":
            return self.batch_size
        if not self.training:
            return max(self.batch_size, 1024)
        is_amp = torch.is_autocast_enabled(self.device.type)
        est_bpc = 2_500_000 if is_amp else 8_000_000
        eff_bs, _ = choose_training_batch_and_ckpt(
            self.device,
            n,
            base_batch_size=self.batch_size,
            est_bytes_per_cand=est_bpc,
            max_batch_size=1024,
            allow_ckpt=False,
        )
        return eff_bs

    def _score_crop_chunk(
        self,
        cyl_chunk: Tensor,
        seed_chunk: Tensor,
        poses_chunk: Tensor,
    ) -> Tensor:
        c_sz = cyl_chunk.shape[0]
        n_depths = len(self.hmax_list)
        cyl_nhwc = cyl_chunk.permute(1, 0, 2, 4, 3).contiguous()
        scale_outs = [
            run_pointnet_mlp_nhwc_amax(cyl_nhwc[s_idx], mlp, training=self.training)
            for s_idx, mlp in enumerate(self.scale_mlps)
        ]
        fused = self.fuse_multi_scale(torch.cat(scale_outs, dim=1))
        vp_feat = fused + seed_chunk.expand(c_sz, 256, n_depths)
        op_f = self.operation_branch(vp_feat)
        tol_f = self.tolerance_branch(vp_feat)

        d_cand = poses_chunk[:, 2:3]
        d_w = F.softmax(
            -((d_cand - self.depth_anchors.unsqueeze(0)) / 0.012).pow(2), dim=-1
        ).unsqueeze(1)
        op_pool = (op_f * d_w).sum(dim=-1)
        tol_pool = (tol_f * d_w).sum(dim=-1)
        g_emb = self.geom_embed(poses_chunk[:, 0:3])
        return self.readout_proj(torch.cat([op_pool, tol_pool, g_emb], dim=-1))

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            empty = torch.zeros((0, 256), dtype=torch.float32, device=self.device)
            return self.heads(empty, score_only=score_only)

        clouds = self._prepare_scene_clouds(obs)
        if clouds is None:
            return self.heads(torch.zeros((n, 256), device=self.device), score_only=score_only)
        pts_ds, pts_bb = clouds

        seed_xyz, seed_f = self.backbone(pts_bb.unsqueeze(0))
        poses_t = torch.from_numpy(poses_15d).to(self.device, dtype=torch.float32)
        cand_seed_f = (
            three_nn_interpolate(poses_t[:, 12:15].unsqueeze(0), seed_xyz, seed_f)
            .squeeze(0)
            .transpose(0, 1)
            .contiguous()
        )
        cand_seed_1d = cand_seed_f.unsqueeze(-1)
        gated_seed = self.gate_fusion(cand_seed_1d) * cand_seed_1d

        cyl_crops = crop_multiscale_cylinders_batch(
            pts_ds,
            poses_15d,
            radii=self.radii,
            hmin=self.hmin,
            hmax_list=self.hmax_list,
            nsample=self.nsample,
            voxel_size=0.0,
            device=self.device,
        )
        eff_bs = self._select_batch_size(n)
        feat_chunks = [
            self._score_crop_chunk(
                cyl_crops[st : st + eff_bs],
                gated_seed[st : st + eff_bs],
                poses_t[st : st + eff_bs],
            )
            for st in range(0, n, eff_bs)
        ]
        return self.heads(torch.cat(feat_chunks, dim=0), score_only=score_only)
