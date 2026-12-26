"""GPD 15-channel 3-view orthographic projection CNN evaluator (IJRR 2017).

Reference:
    ten Pas, Gualtieri, Saenko, Platt, "Grasp Pose Detection in Point Clouds", IJRR 2017.
    Official repo: https://github.com/atenpas/gpd (`caffe/lenet_15channels.prototxt` & `torch/`)
"""

from __future__ import annotations

import types as _types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation
from genre.kernels.crops import project_gpd_15ch_batch
from genre.kernels.geom import can_use_triton
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle

_ConvBlockParams = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, float]
_FcBlockParams = tuple[Tensor, Tensor, Tensor, Tensor, float]
_CompileCacheKey = tuple[bool, bool, float, bool, torch.dtype | None, torch.dtype, torch.dtype]
_COMPILED_GPD_BB_CACHE: dict[_CompileCacheKey, object] = {}


def _get_compiled_gpd_backbone_fn(
    key: _CompileCacheKey,
    *,
    eff_training: bool,
    dropout_p: float,
) -> object:
    fn = _COMPILED_GPD_BB_CACHE.get(key)
    if fn is not None:
        return fn

    train_flag = bool(eff_training)
    drop_p = float(dropout_p)

    def _gpd_backbone_cl(
        images: Tensor,
        conv1: _ConvBlockParams,
        conv2: _ConvBlockParams,
        fc1: _FcBlockParams,
        fc2: _FcBlockParams,
    ) -> Tensor:
        w1, b1, g1, be1, rm1, rv1, m1, e1 = conv1
        w2, b2, g2, be2, rm2, rv2, m2, e2 = conv2
        fw1, fb1, ln1w, ln1b, ln1e = fc1
        fw2, fb2, ln2w, ln2b, ln2e = fc2
        x = images.to(memory_format=torch.channels_last)
        x = F.conv2d(x, w1, b1, stride=1, padding=0)
        x = F.batch_norm(x, rm1, rv1, g1, be1, training=train_flag, momentum=m1, eps=e1)
        x = F.max_pool2d(F.relu(x), kernel_size=2, stride=2)
        x = F.conv2d(x, w2, b2, stride=1, padding=0)
        x = F.batch_norm(x, rm2, rv2, g2, be2, training=train_flag, momentum=m2, eps=e2)
        x = F.max_pool2d(F.relu(x), kernel_size=2, stride=2)
        x = x.reshape(x.shape[0], -1)
        x = F.relu(F.layer_norm(F.linear(x, fw1, fb1), (ln1w.shape[0],), ln1w, ln1b, ln1e))
        if drop_p > 0.0:
            x = F.dropout(x, p=drop_p, training=True)
        return F.relu(F.layer_norm(F.linear(x, fw2, fb2), (ln2w.shape[0],), ln2w, ln2b, ln2e))

    uname = f"_gpd_backbone_cl_{len(_COMPILED_GPD_BB_CACHE)}"
    _gpd_backbone_cl = _types.FunctionType(
        _gpd_backbone_cl.__code__.replace(co_name=uname),
        _gpd_backbone_cl.__globals__,
        uname,
        _gpd_backbone_cl.__defaults__,
        _gpd_backbone_cl.__closure__,
    )
    compiled = torch.compile(_gpd_backbone_cl, dynamic=True)
    _COMPILED_GPD_BB_CACHE[key] = compiled
    return compiled


def _update_bn_momentum(bn: nn.BatchNorm2d, *, eff_tr: bool) -> float:
    mom = 0.0 if bn.momentum is None else float(bn.momentum)
    if eff_tr and bn.track_running_stats and bn.num_batches_tracked is not None:
        bn.num_batches_tracked.add_(1)
        if bn.momentum is None:
            mom = 1.0 / float(bn.num_batches_tracked.item())
    return mom


class GPD15ChannelBackbone(nn.Module):
    """Official GPD 4-stage 2D LeNet encoder over `(B, 15, 60, 60)` multi-view projections."""

    out_dim = 100

    def __init__(self, in_channels: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 20, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 60 -> 28
            nn.Conv2d(20, 50, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm2d(50),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28 -> 12
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(50 * 12 * 12, 500),
            nn.LayerNorm(500),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(500, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.ReLU(inplace=True),
        )

    def _forward_compiled(self, images: Tensor) -> Tensor:
        c1, bn1, c2, bn2 = self.conv[0], self.conv[1], self.conv[4], self.conv[5]
        fc1, ln1, drop, fc2, ln2 = self.fc[1], self.fc[2], self.fc[4], self.fc[5], self.fc[6]
        h2 = ((int(images.shape[2]) - 4) // 2) - 4
        w2 = ((int(images.shape[3]) - 4) // 2) - 4
        bn2_elems_per_ch = int(images.shape[0]) * max(h2, 0) * max(w2, 0)
        eff_tr = bool(self.training and bn2_elems_per_ch >= 4)

        m1 = _update_bn_momentum(bn1, eff_tr=eff_tr)
        m2 = _update_bn_momentum(bn2, eff_tr=eff_tr)
        drop_p = (
            float(getattr(drop, "p", 0.0))
            if (self.training and isinstance(drop, nn.Dropout))
            else 0.0
        )
        is_ac = torch.is_autocast_enabled(images.device.type)
        ac_dt = torch.get_autocast_dtype(images.device.type) if is_ac else None
        key: _CompileCacheKey = (
            torch.is_grad_enabled(),
            eff_tr,
            drop_p,
            is_ac,
            ac_dt,
            images.dtype,
            c1.weight.dtype,
        )
        fn = _get_compiled_gpd_backbone_fn(key, eff_training=eff_tr, dropout_p=drop_p)
        conv1_p: _ConvBlockParams = (
            c1.weight,
            c1.bias,
            bn1.weight,
            bn1.bias,
            bn1.running_mean,
            bn1.running_var,
            m1,
            float(bn1.eps),
        )
        conv2_p: _ConvBlockParams = (
            c2.weight,
            c2.bias,
            bn2.weight,
            bn2.bias,
            bn2.running_mean,
            bn2.running_var,
            m2,
            float(bn2.eps),
        )
        fc1_p: _FcBlockParams = (fc1.weight, fc1.bias, ln1.weight, ln1.bias, float(ln1.eps))
        fc2_p: _FcBlockParams = (fc2.weight, fc2.bias, ln2.weight, ln2.bias, float(ln2.eps))
        return fn(images, conv1_p, conv2_p, fc1_p, fc2_p)  # type: ignore[operator]

    def forward(self, images: Tensor) -> Tensor:
        if can_use_triton(images) and images.ndim == 4 and images.shape[0] > 0:
            return self._forward_compiled(images)
        return self.fc(self.conv(images))


@dataclass(frozen=True)
class _GPDConfig:
    grid_size: int = 60
    voxel_size: float = 0.003
    dropout: float = 0.1
    batch_size: int = 128


_GPD_PARAM_KEYS: frozenset[str] = frozenset(_GPDConfig.__dataclass_fields__)


@register_scorer("gpd")
class GPDScorer(TorchScorer):
    """Trainable 15-channel orthographic projection CNN scorer following GPD (IJRR 2017)."""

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
        unknown = sorted(set(params) - _GPD_PARAM_KEYS)
        if unknown:
            raise TypeError(f"GPDScorer got unexpected keyword argument(s): {unknown}")
        cfg = _GPDConfig(**params)
        self.grid_size = int(cfg.grid_size)
        self.voxel_size = float(cfg.voxel_size)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"gpd: batch_size must be >= 1, got {cfg.batch_size}")
        dropout = float(cfg.dropout)
        self.backbone = GPD15ChannelBackbone(in_channels=15, dropout=dropout)
        self.heads = ScorerHeadBundle(self.backbone.out_dim, dropout=dropout)
        self._finalize_no_ots_init(checkpoint)

    def obs_voxel_precompute_spec(self) -> tuple[float, float, str] | None:
        return (self.voxel_size, 0.03, "floor") if self.voxel_size > 0.0 else None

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

        cached = (
            obs.cached_voxel_points(voxel_size=self.voxel_size, workspace_margin=0.03, mode="floor")
            if self.voxel_size > 0.0
            else None
        )
        if cached is not None:
            scene_pts = cached
            eff_vs = 0.0
        else:
            scene_pts = obs.scene_points(workspace_margin=0.03)
            eff_vs = self.voxel_size
        images = project_gpd_15ch_batch(
            scene_pts,
            poses_15d,
            grid_size=self.grid_size,
            voxel_size=eff_vs,
            device=self.device,
            chunk_size=min(self.batch_size, 64),
        )
        feats_list = [
            self.backbone(images[st : st + self.batch_size]) for st in range(0, n, self.batch_size)
        ]
        feats = torch.cat(feats_list, dim=0)
        return self.heads(feats, score_only=score_only)
