"""REGNet Stage-3 Gripper-Region Score Evaluation Network (ICRA 2021, `mode: trainable`).

Reference:
    Zhao, Cao, Zhu, Mao, Song, Li, "REGNet: Region-based Grasp Network for End-to-End
    Grasp Detection in Point Clouds", ICRA 2021.
    Official repo: https://github.com/Biran98/REGNet_for_3D_Grasping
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
from genre.datasets.obs import FrameObservation
from genre.kernels.obs_ops import estimate_normals_pca_torch, voxel_downsample_torch
from genre.kernels.pointnet2 import (
    PointNetFPBlock,
    PointNetSABlock,
    SafeBatchNorm1d,
    ball_query_and_group,
    make_shared_mlp_1d,
)
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


class _REGNetSceneEncoder(nn.Module):
    """PointNet++ SA + FP scene encoder matching `multi_model/utils/pointnet2.py`."""

    def __init__(self) -> None:
        super().__init__()
        self.sa1 = PointNetSABlock(
            npoint=512, radius=0.04, nsample=32, mlp=[3, 64, 64, 128], use_xyz=True
        )
        self.sa2 = PointNetSABlock(
            npoint=128, radius=0.12, nsample=32, mlp=[128, 128, 128, 256], use_xyz=True
        )
        self.sa3 = PointNetSABlock(
            npoint=32, radius=0.28, nsample=32, mlp=[256, 256, 512, 512], use_xyz=True
        )
        self.fp3 = PointNetFPBlock([512 + 256, 512, 256])
        self.fp2 = PointNetFPBlock([256 + 128, 256, 256])
        self.fp1 = PointNetFPBlock([256 + 3, 256, 256])

    def forward(self, xyz: Tensor, normals: Tensor) -> Tensor:
        """Args: `xyz (1, N, 3)`, `normals (1, 3, N)` -> `sparse_feature (1, 256, N)`."""
        l1_xyz, l1_f = self.sa1(xyz, normals)
        l2_xyz, l2_f = self.sa2(l1_xyz, l1_f)
        l3_xyz, l3_f = self.sa3(l2_xyz, l2_f)
        f2 = self.fp3(l2_xyz, l3_xyz, l2_f, l3_f)
        f1 = self.fp2(l1_xyz, l2_xyz, l1_f, f2)
        return self.fp1(xyz, l1_xyz, normals, f1)


class _PointNet2RefineTrunk(nn.Module):
    """REGNet Stage-3 `PointNet2Refine` trunk (`384 -> 1024 -> 128`)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv_formal = nn.Conv1d(384, 1024, 1)
        self.bn_formal = SafeBatchNorm1d(1024)
        self.conv_hidden = nn.Conv1d(1024, 128, 1)
        self.bn_hidden = SafeBatchNorm1d(128)

    def forward(self, gripper_feat: Tensor, group_feat: Tensor) -> Tensor:
        x = torch.cat([gripper_feat, group_feat], dim=1).unsqueeze(-1)
        x = F.relu(self.bn_formal(self.conv_formal(x)), inplace=True)
        x = F.relu(self.bn_hidden(self.conv_hidden(x)), inplace=True)
        return x.squeeze(-1)


@dataclass(frozen=True)
class _REGNetConfig:
    max_scene_points: int = 2048
    voxel_size: float = 0.004
    group_radius: float = 0.06
    group_num: int = 128
    gripper_num: int = 64
    dropout: float = 0.1
    batch_size: int = 192


_REGNET_PARAM_KEYS: frozenset[str] = frozenset(_REGNetConfig.__dataclass_fields__)


@register_scorer("regnet")
class REGNetScorer(TorchScorer):
    """REGNet (ICRA 2021) Gripper-Region Score Evaluation Network (`mode: trainable`)."""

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
        unknown = sorted(set(params) - _REGNET_PARAM_KEYS)
        if unknown:
            raise TypeError(f"REGNetScorer got unexpected keyword argument(s): {unknown}")
        cfg = _REGNetConfig(**params)
        self.max_scene_points = int(cfg.max_scene_points)
        self.voxel_size = float(cfg.voxel_size)
        self.group_radius = float(cfg.group_radius)
        self.group_num = int(cfg.group_num)
        self.gripper_num = int(cfg.gripper_num)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"regnet: batch_size must be >= 1, got {cfg.batch_size}")

        self.scene_encoder = _REGNetSceneEncoder()
        self.gripper_point_mlp = make_shared_mlp_1d([6 + 256, 256, 256])
        self.group_point_mlp = make_shared_mlp_1d([3 + 256, 128, 128])
        self.refine_trunk = _PointNet2RefineTrunk()
        self.heads = ScorerHeadBundle(128, dropout=float(cfg.dropout))
        self._finalize_no_ots_init(checkpoint)

    def obs_voxel_precompute_spec(self) -> tuple[float, float, str] | None:
        return (self.voxel_size, 0.04, "floor") if self.voxel_size > 0.0 else None

    def _load_scene_points(self, obs: FrameObservation) -> Tensor | None:
        cached = (
            obs.cached_voxel_points(voxel_size=self.voxel_size, workspace_margin=0.04, mode="floor")
            if self.voxel_size > 0.0
            else None
        )
        if cached is not None:
            if len(cached) < 8:
                return None
            return torch.from_numpy(np.ascontiguousarray(cached, dtype=np.float32)).to(self.device)
        raw_pts = obs.scene_points()
        if len(raw_pts) < 8:
            return None
        pts = torch.from_numpy(np.ascontiguousarray(raw_pts, dtype=np.float32)).to(self.device)
        if self.voxel_size > 0:
            pts = voxel_downsample_torch(pts, self.voxel_size)
        return pts if pts.shape[0] >= 8 else None

    def _prepare_scene_cloud(self, obs: FrameObservation) -> tuple[Tensor, Tensor] | None:
        pts = self._load_scene_points(obs)
        if pts is None:
            return None
        if pts.shape[0] > self.max_scene_points:
            rng = np.random.default_rng(7000 + obs.scene_id * 1000 + obs.frame_id)
            pick = rng.choice(pts.shape[0], size=self.max_scene_points, replace=False)
            pts = pts[torch.from_numpy(pick).to(self.device)]
        return pts, estimate_normals_pca_torch(pts, k=16)

    def _crop_closing_region(
        self,
        pts: Tensor,
        normals: Tensor,
        scene_feat: Tensor,
        poses_t: Tensor,
    ) -> Tensor:
        """Pool `[local_xyz(3), local_nrm(3), feat(256)]` inside the closing box."""
        bsz = poses_t.shape[0]
        n_s = int(pts.shape[0])
        k = self.gripper_num
        k_eff = min(k, n_s)

        with torch.autocast(device_type=pts.device.type, enabled=False):
            p32 = pts.float()
            n32 = normals.float()
            pt32 = poses_t.float()
            widths = pt32[:, 0].clamp_min(0.01)
            heights = pt32[:, 1].clamp_min(0.01)
            depths = pt32[:, 2].clamp_min(0.01)
            rots = pt32[:, 3:12].reshape(bsz, 3, 3)
            trans = pt32[:, 12:15]

            rel = p32.unsqueeze(0) - trans.unsqueeze(1)
            loc_xyz = torch.matmul(rel, rots)
            loc_nrm = torch.matmul(n32.unsqueeze(0), rots)
            in_box = (
                (loc_xyz[:, :, 0] >= -0.01)
                & (loc_xyz[:, :, 0] <= depths.unsqueeze(1))
                & (loc_xyz[:, :, 1].abs() <= 0.5 * widths.unsqueeze(1))
                & (loc_xyz[:, :, 2].abs() <= 0.5 * heights.unsqueeze(1))
            )

            desc_ord = torch.arange(n_s, 0, -1, device=pts.device, dtype=torch.int32).unsqueeze(0)
            prio = in_box.to(torch.int32) * desc_ord
            cnt = in_box.sum(dim=1, keepdim=True)
            has_pts = (cnt > 0).to(dtype=torch.float32)

            top_idx = prio.topk(k_eff, dim=1, largest=True).indices
            slots = torch.arange(k, device=pts.device, dtype=torch.long).unsqueeze(0)
            clamped = slots.clamp(max=max(k_eff - 1, 0)).expand(bsz, -1)
            idx_base = top_idx.gather(1, clamped)
            sel_idx = torch.where(slots < cnt, idx_base, top_idx[:, :1].expand(bsz, k))

            sel_exp3 = sel_idx.unsqueeze(-1).expand(-1, -1, 3)
            g_xyz = torch.gather(loc_xyz, 1, sel_exp3)
            g_nrm = torch.gather(loc_nrm, 1, sel_exp3)
            geom6 = torch.cat([g_xyz, g_nrm], dim=-1).transpose(1, 2)

        feat_s = scene_feat.squeeze(0).transpose(0, 1)
        g_feat = feat_s[sel_idx].transpose(1, 2)
        mask_c = has_pts.to(dtype=g_feat.dtype).unsqueeze(-1)
        crops = torch.cat([geom6.to(g_feat.dtype), g_feat], dim=1) * mask_c
        pooled = self.gripper_point_mlp(crops).max(dim=2).values
        return pooled * has_pts.to(dtype=pooled.dtype)

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            empty = torch.zeros((0, 128), dtype=torch.float32, device=self.device)
            return self.heads(empty, score_only=score_only)

        scene_pack = self._prepare_scene_cloud(obs)
        if scene_pack is None:
            return self.heads(torch.zeros((n, 128), device=self.device), score_only=score_only)

        pts, normals = scene_pack
        scene_feat = self.scene_encoder(pts.unsqueeze(0), normals.transpose(0, 1).unsqueeze(0))

        poses_t = torch.from_numpy(poses_15d).to(self.device, dtype=torch.float32)
        rots = poses_t[:, 3:12].reshape(n, 3, 3)
        centers = poses_t[:, 12:15] + (0.5 * poses_t[:, 2]).unsqueeze(-1) * rots[:, :, 0]

        grouped_ctx = ball_query_and_group(
            pts.unsqueeze(0),
            centers.unsqueeze(0),
            scene_feat,
            radius=self.group_radius,
            nsample=self.group_num,
            use_xyz=True,
        ).squeeze(0)
        grouped_ctx = grouped_ctx.permute(1, 0, 2).contiguous()

        eff_bs = (
            max(self.batch_size, 1024)
            if (self.device.type == "cuda" and not self.training)
            else self.batch_size
        )
        trunk_chunks = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            g_ctx = self.group_point_mlp(grouped_ctx[st:ed]).max(dim=2).values
            g_reg = self._crop_closing_region(pts, normals, scene_feat, poses_t[st:ed])
            trunk_chunks.append(self.refine_trunk(g_reg, g_ctx))

        return self.heads(torch.cat(trunk_chunks, dim=0), score_only=score_only)
