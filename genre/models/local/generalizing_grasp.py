"""Generalizing-Grasp Domain-Prior `GraspScoreNet` Evaluator (CVPR 2024, `mode: trainable`).

Reference:
    Ma, Shi, Gao, Huang, "Generalizing 6-DoF Grasp Detection via Domain Prior Knowledge",
    CVPR 2024.
    Official repo: https://github.com/mahaoxiang822/Generalizing-Grasp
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
from genre.kernels._triton_pn2 import (
    bn_exact_chunk_checkpoint,
    can_use_triton_pn2,
    run_conv1d_bn_mlp_max_triton,
    run_pointnet_mlp_pairs_triton,
)
from genre.kernels.crops import assign_candidates_to_segmented_objects_torch
from genre.kernels.pointnet2 import PointNetSABlock, SafeBatchNorm1d, _extract_1x1_mlp_spec
from genre.kernels.runtime import choose_training_batch_and_ckpt
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


def build_parametric_gripper_surface_points(
    widths: Tensor,
    heights: Tensor,
    depths: Tensor,
) -> Tensor:
    """Synthesize a `64`-point canonical GraspNet gripper surface cloud `(B, 64, 3)`.

    Layout (64 points total, matching `Grasp.to_open3d_geometry().sample_points_uniformly(64)`):
      - Left finger plate  (20 pts): `x in [0, d]`, `y = -w/2`, `z in [-h/2, h/2]`
      - Right finger plate (20 pts): `x in [0, d]`, `y = +w/2`, `z in [-h/2, h/2]`
      - Palm crossbar      (16 pts): `x = -0.02`, `y in [-w/2, w/2]`, `z in [-h/2, h/2]`
      - Wrist stem          (8 pts): `x in [-0.065, -0.02]`, `y = 0`, `z = 0`
    """
    dev = widths.device
    dt = widths.dtype
    b = widths.shape[0]
    w_half = 0.5 * widths.clamp(0.01, 0.12)
    h_half = 0.5 * heights.clamp(0.01, 0.06)
    d_pos = depths.clamp(0.005, 0.06)

    u5 = torch.linspace(0.0, 1.0, 5, device=dev, dtype=dt)
    v4 = torch.linspace(-1.0, 1.0, 4, device=dev, dtype=dt)
    gu, gv = torch.meshgrid(u5, v4, indexing="ij")
    fx = d_pos.unsqueeze(1) * gu.reshape(1, 20)
    fz = h_half.unsqueeze(1) * gv.reshape(1, 20)
    fy_l = -w_half.unsqueeze(1).expand(b, 20)
    fy_r = w_half.unsqueeze(1).expand(b, 20)
    left_f = torch.stack([fx, fy_l, fz], dim=-1)
    right_f = torch.stack([fx, fy_r, fz], dim=-1)

    py8 = torch.linspace(-1.0, 1.0, 8, device=dev, dtype=dt)
    pz2 = torch.linspace(-0.5, 0.5, 2, device=dev, dtype=dt)
    gy, gz = torch.meshgrid(py8, pz2, indexing="ij")
    palm_x = torch.full((b, 16), -0.02, device=dev, dtype=dt)
    palm_y = w_half.unsqueeze(1) * gy.reshape(1, 16)
    palm_z = h_half.unsqueeze(1) * gz.reshape(1, 16)
    palm = torch.stack([palm_x, palm_y, palm_z], dim=-1)

    sx = torch.linspace(-0.065, -0.02, 8, device=dev, dtype=dt).unsqueeze(0).expand(b, 8)
    szero = torch.zeros((b, 8), device=dev, dtype=dt)
    stem = torch.stack([sx, szero, szero], dim=-1)

    return torch.cat([left_f, right_f, palm, stem], dim=1)


class _Pointnet2BackboneCls(nn.Module):
    """`Pointnet2BackboneCls` from `Generalizing-Grasp/models/backbone.py` (`1024-D` output)."""

    def __init__(self, npoint_sa1: int = 256, npoint_sa2: int = 64) -> None:
        super().__init__()
        self.sa1 = PointNetSABlock(
            npoint=npoint_sa1,
            radius=0.20,
            nsample=32,
            mlp=[0, 64, 64, 128],
            use_xyz=True,
            normalize_xyz=True,
        )
        self.sa2 = PointNetSABlock(
            npoint=npoint_sa2,
            radius=0.40,
            nsample=64,
            mlp=[128, 128, 128, 256],
            use_xyz=True,
            normalize_xyz=True,
        )
        self.sa3 = PointNetSABlock(
            npoint=None,
            radius=0.50,
            nsample=None,
            mlp=[256, 256, 512, 1024],
            use_xyz=True,
            normalize_xyz=True,
        )

    def forward(self, pc: Tensor) -> Tensor:
        xyz, f = self.sa1(pc, None)
        xyz, f = self.sa2(xyz, f)
        if can_use_triton_pn2(xyz, int(xyz.shape[1])):
            pairs3 = _extract_1x1_mlp_spec(self.sa3.mlp)
            if pairs3 is not None and all(
                bn is None or (bn.weight is not None and bn.bias is not None) for _, bn in pairs3
            ):
                is_ac = torch.is_autocast_enabled(xyz.device.type)
                ac_dt = torch.get_autocast_dtype(xyz.device.type) if is_ac else xyz.dtype
                rel_nhwc = (xyz / float(self.sa3.radius)).unsqueeze(1).to(ac_dt)
                f_nhwc = f.transpose(1, 2).unsqueeze(1).to(ac_dt)
                grouped3 = torch.cat([rel_nhwc, f_nhwc], dim=-1)
                return run_pointnet_mlp_pairs_triton(
                    grouped3, pairs3, training=self.training
                ).squeeze(-1)
        _, f = self.sa3(xyz, f)
        return f.squeeze(-1)


@dataclass(frozen=True)
class _GeneralizingGraspConfig:
    num_obj_points: int = 512
    npoint_sa1: int = 256
    npoint_sa2: int = 64
    dropout: float = 0.1
    batch_size: int = 96


_GG_PARAM_KEYS: frozenset[str] = frozenset(_GeneralizingGraspConfig.__dataclass_fields__)


@register_scorer("generalizing_grasp")
class GeneralizingGraspScorer(TorchScorer):
    """CVPR 2024 Generalizing-Grasp `GraspScoreNet` evaluator (`mode: trainable`)."""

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
        unknown = sorted(set(params) - _GG_PARAM_KEYS)
        if unknown:
            raise TypeError(
                f"GeneralizingGraspScorer got unexpected keyword argument(s): {unknown}"
            )
        cfg = _GeneralizingGraspConfig(**params)
        self.num_obj_points = int(cfg.num_obj_points)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"generalizing_grasp: batch_size must be >= 1, got {cfg.batch_size}")

        self.backbone = _Pointnet2BackboneCls(
            npoint_sa1=int(cfg.npoint_sa1), npoint_sa2=int(cfg.npoint_sa2)
        )
        self.grasp_encoder = nn.Sequential(
            nn.Conv1d(3, 64, 1),
            SafeBatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1),
            SafeBatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, 1),
        )
        self.score_trunk = nn.Sequential(
            nn.Linear(1024 + 128, 512),
            SafeBatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            SafeBatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.heads = ScorerHeadBundle(256, dropout=float(cfg.dropout))
        self._finalize_no_ots_init(checkpoint)

    def _encode_grasp_points(self, gpts_bpc: Tensor) -> Tensor:
        """Encode transformed gripper cloud `(C, 64, 3)` -> `(C, 128)` via fused NHWC 1D MLP."""
        if can_use_triton_pn2(gpts_bpc, int(gpts_bpc.shape[1])):
            layers = (
                (self.grasp_encoder[0], self.grasp_encoder[1], True),
                (self.grasp_encoder[3], self.grasp_encoder[4], True),
                (self.grasp_encoder[6], None, False),
            )
            return run_conv1d_bn_mlp_max_triton(gpts_bpc, layers, training=self.training)
        grasp_pose_f = self.grasp_encoder(gpts_bpc.transpose(1, 2).contiguous())
        return F.max_pool1d(grasp_pose_f, kernel_size=grasp_pose_f.size(2)).squeeze(-1)

    def _forward_chunk(
        self, region_pc: Tensor, gpts_chunk: Tensor, grasp_emb_pre: Tensor | None = None
    ) -> Tensor:
        region_feat = self.backbone(region_pc)
        grasp_emb = (
            self._encode_grasp_points(gpts_chunk) if grasp_emb_pre is None else grasp_emb_pre
        )
        return self.score_trunk(torch.cat([region_feat, grasp_emb], dim=-1))

    def _select_exec_plan(self, n: int) -> tuple[int, bool]:
        if not self.training:
            eff_bs = max(self.batch_size, 512) if self.device.type == "cuda" else self.batch_size
            return eff_bs, False
        is_amp = bool(self.device.type == "cuda" and torch.is_autocast_enabled(self.device.type))
        est_bpc = 9_800_000 if is_amp else 42_000_000
        return choose_training_batch_and_ckpt(
            self.device,
            n,
            base_batch_size=self.batch_size,
            est_bytes_per_cand=est_bpc,
            max_batch_size=1024,
            min_direct_vram_gb=16.0,
            allow_ckpt=bool(torch.is_grad_enabled()),
        )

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

        obj_clouds_t, obj_means_t, cand_obj_t = assign_candidates_to_segmented_objects_torch(
            obs,
            poses_15d,
            num_obj_points=self.num_obj_points,
            min_obj_points=16,
            seed=4000 + obs.scene_id * 256 + obs.frame_id,
            device=self.device,
        )
        if obj_clouds_t.shape[0] == 0:
            return self.heads(torch.zeros((n, 256), device=self.device), score_only=score_only)

        obj_centered_t = obj_clouds_t - obj_means_t.unsqueeze(1)
        poses_t = torch.from_numpy(poses_15d).to(self.device, dtype=torch.float32)
        rots = poses_t[:, 3:12].reshape(n, 3, 3)
        trans_obj = poses_t[:, 12:15] - obj_means_t[cand_obj_t]
        canon_gpts = build_parametric_gripper_surface_points(
            poses_t[:, 0], poses_t[:, 1], poses_t[:, 2]
        )
        gpts_world = torch.matmul(canon_gpts, rots.transpose(1, 2)) + trans_obj.unsqueeze(1)

        eff_bs, use_ckpt = self._select_exec_plan(n)
        precompute_emb = (not self.training) or (not use_ckpt and eff_bs >= n)
        grasp_emb_all = self._encode_grasp_points(gpts_world) if precompute_emb else None

        feat_chunks = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            gpts_c = gpts_world[st:ed]
            region_pc = torch.cat([obj_centered_t[cand_obj_t[st:ed]], gpts_c], dim=1)
            if use_ckpt:
                feat_chunks.append(
                    bn_exact_chunk_checkpoint(
                        self._forward_chunk,
                        (region_pc, gpts_c),
                        modules=(self.backbone, self.grasp_encoder, self.score_trunk),
                        device=self.device,
                    )
                )
            else:
                g_pre = None if grasp_emb_all is None else grasp_emb_all[st:ed]
                feat_chunks.append(self._forward_chunk(region_pc, gpts_c, grasp_emb_pre=g_pre))

        feats = feat_chunks[0] if len(feat_chunks) == 1 else torch.cat(feat_chunks, dim=0)
        return self.heads(feats, score_only=score_only)
