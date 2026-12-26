"""PointNetGPD local closing-box point-cloud evaluator (ICRA 2019).

Reference:
    Liang et al., "PointNetGPD: Detecting Grasp Configurations from Point Sets", ICRA 2019.
    Official repo: https://github.com/lianghongzhuo/PointNetGPD (`PointNetGPD/model/pointnet.py`)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation, scene_points_torch
from genre.kernels._triton_pn2 import can_use_triton_pn2, run_conv1d_bn_mlp_max_triton
from genre.kernels.crops import crop_gripper_boxes_batch
from genre.kernels.pointnet2 import SafeBatchNorm1d
from genre.kernels.runtime import choose_training_batch_and_ckpt
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle

_ConvBNAct = tuple[nn.Conv1d, nn.BatchNorm1d, bool]


def _run_3layer_conv1d_bn_amax(
    x_bpc: Tensor,
    layers: Sequence[_ConvBNAct],
    *,
    training: bool,
) -> Tensor:
    """Fused NHWC `(B, P, C)` 3-layer Conv1d(1x1)+BN1d+ReLU+max(P) without altering `state_dict`."""
    if x_bpc.ndim == 3 and x_bpc.shape[0] > 0 and can_use_triton_pn2(x_bpc, int(x_bpc.shape[1])):
        return run_conv1d_bn_mlp_max_triton(x_bpc, list(layers), training=training)

    x = x_bpc.transpose(2, 1).contiguous()
    for conv, bn, use_relu in layers:
        x = bn(conv(x))
        if use_relu:
            x = F.relu(x)
    return torch.amax(x, dim=2)


class STN3d(nn.Module):
    """Official PointNetGPD 3x3 spatial transformer network (`STN3d`)."""

    def __init__(self, k: int = 3) -> None:
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = SafeBatchNorm1d(64)
        self.bn2 = SafeBatchNorm1d(128)
        self.bn3 = SafeBatchNorm1d(1024)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.bn4 = SafeBatchNorm1d(512)
        self.bn5 = SafeBatchNorm1d(256)
        self.register_buffer(
            "iden", torch.eye(k, dtype=torch.float32).view(1, k * k), persistent=False
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_bpc(x.transpose(2, 1).contiguous())

    def forward_bpc(self, x_bpc: Tensor) -> Tensor:
        layers: tuple[_ConvBNAct, ...] = (
            (self.conv1, self.bn1, True),
            (self.conv2, self.bn2, True),
            (self.conv3, self.bn3, True),
        )
        x = _run_3layer_conv1d_bn_amax(x_bpc, layers, training=self.training)
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x) + self.iden.to(x.dtype)
        return x.view(-1, self.k, self.k)


class PointNetGPDBackbone(nn.Module):
    """Official PointNetGPD `PointNetCls` feature extractor (`STN3d` + `64-128-1024-512-256`)."""

    out_dim = 256

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.stn = STN3d(k=3)
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = SafeBatchNorm1d(64)
        self.bn2 = SafeBatchNorm1d(128)
        self.bn3 = SafeBatchNorm1d(1024)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, self.out_dim)
        self.bn4 = SafeBatchNorm1d(512)
        self.bn5 = SafeBatchNorm1d(self.out_dim)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

    def forward(self, points: Tensor, cloud_mask: Tensor | None = None) -> Tensor:
        trans = self.stn.forward_bpc(points)
        aligned = torch.bmm(points, trans)
        layers: tuple[_ConvBNAct, ...] = (
            (self.conv1, self.bn1, True),
            (self.conv2, self.bn2, True),
            (self.conv3, self.bn3, False),
        )
        pooled = _run_3layer_conv1d_bn_amax(aligned, layers, training=self.training)
        if cloud_mask is not None:
            has_any = cloud_mask.any(dim=1, keepdim=True)
            pooled = torch.where(has_any, pooled, torch.zeros_like(pooled))
        h = F.relu(self.bn4(self.fc1(pooled)))
        return F.relu(self.bn5(self.dropout(self.fc2(h))))


@dataclass(frozen=True)
class _PointNetGPDConfig:
    num_points: int = 500
    ordinal_bins: int = 1
    dropout: float = 0.1
    batch_size: int = 256


_POINTNETGPD_PARAM_KEYS: frozenset[str] = frozenset(_PointNetGPDConfig.__dataclass_fields__)


@register_scorer("pointnetgpd")
class PointNetGPDScorer(TorchScorer):
    """PointNetGPD (ICRA 2019) closing-box local point-cloud scorer."""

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
        unknown = sorted(set(params) - _POINTNETGPD_PARAM_KEYS)
        if unknown:
            raise TypeError(f"PointNetGPDScorer got unexpected keyword argument(s): {unknown}")
        cfg = _PointNetGPDConfig(**params)
        self.num_points = int(cfg.num_points)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"pointnetgpd: batch_size must be >= 1, got {cfg.batch_size}")
        dropout = float(cfg.dropout)
        self.backbone = PointNetGPDBackbone(dropout=dropout)
        self.heads = ScorerHeadBundle(
            self.backbone.out_dim,
            dropout=dropout,
            ordinal_bins=int(cfg.ordinal_bins),
        )
        self._finalize_no_ots_init(checkpoint)

    def _select_batch_size(self, n: int) -> int:
        if self.device.type != "cuda":
            return self.batch_size
        if not self.training:
            return max(self.batch_size, 1024)
        is_amp = torch.is_autocast_enabled(self.device.type)
        est_bpc = 4_000_000 if is_amp else 12_000_000
        eff_bs, _ = choose_training_batch_and_ckpt(
            self.device,
            n,
            base_batch_size=self.batch_size,
            est_bytes_per_cand=est_bpc,
            max_batch_size=1024,
            allow_ckpt=False,
        )
        return eff_bs

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            empty = torch.zeros((0, self.backbone.out_dim), dtype=torch.float32, device=self.device)
            return self.heads(empty, score_only=score_only)

        scene_pts = scene_points_torch(obs, self.device, workspace_margin=0.03)
        seed = obs.scene_id * 256 + obs.frame_id
        local_cloud, cloud_mask = crop_gripper_boxes_batch(
            scene_pts,
            poses_15d,
            num_points=self.num_points,
            seed=seed,
            device=self.device,
        )
        eff_bs = self._select_batch_size(n)
        chunk_outs = [
            self.backbone(local_cloud[st : st + eff_bs], cloud_mask[st : st + eff_bs])
            for st in range(0, n, eff_bs)
        ]
        feats = chunk_outs[0] if len(chunk_outs) == 1 else torch.cat(chunk_outs, dim=0)
        return self.heads(feats, score_only=score_only)
