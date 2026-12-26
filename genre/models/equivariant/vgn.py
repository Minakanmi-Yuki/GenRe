"""Volumetric Grasping Network (`vgn`, CoRL 2020, `mode: trainable`).

Reference:
    Breyer, Chung, Ott, Siegwart, Nieto, "Volumetric Grasping Network: Real-Time 6 DOF
    Grasp Detection in Clutter", CoRL 2020.
    Official repo: https://github.com/ethz-asl/vgn (`ConvNet` 3D CNN in `GIGA/src/vgn/networks.py`)

Evaluates arbitrary pure `15-D` 6-DoF grasp candidates against VGN's dense `40^3` 3D-CNN
TSDF volume (`Encoder(1, [16, 32, 64]) + Decoder(64, [64, 32, 16])`), trilinearly querying
dense volumetric features at grasp center + left/right fingertips alongside C2-symmetric
orientation & width consistency features.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths, resolve_third_party_dir
from genre.core.pose import R_Z_APPROACH_Y_CLOSING_TO_GRASPNET
from genre.datasets.obs import FrameObservation
from genre.kernels.pointnet2 import (
    SafeBatchNorm1d,
    build_tabletop_tsdf_cubes,
    graspnet_poses_to_tsdf_torch,
    rotmat_to_quat_xyzw_torch,
)
from genre.models._compat import ensure_giga_stubs
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


@dataclass(frozen=True)
class _VGNConfig:
    tsdf_size: float = 0.30
    resolution: int = 40
    table_height: float = 0.05
    align_camera_phi_deg: float = -90.0
    tip_offset_m: float = 0.045
    dropout: float = 0.1


_VGN_PARAM_KEYS = frozenset(_VGNConfig.__dataclass_fields__)


def _parse_vgn_config(params: dict[str, Any]) -> _VGNConfig:
    unknown = sorted(set(params) - _VGN_PARAM_KEYS)
    if unknown:
        raise TypeError(f"VGNScorer got unexpected keyword argument(s): {unknown}")
    return _VGNConfig(**params)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def _build_voxel_centers(resolution: int, voxel_size: float) -> Tensor:
    lin = (torch.arange(resolution, dtype=torch.float32) + 0.5) * voxel_size
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def _sample_3d_grid(vol: Tensor, coords_norm: Tensor) -> Tensor:
    """Trilinearly sample `vol (1, C, X, Y, Z)` at `(N, 3)` in `[-0.5, 0.5]^3` -> `(N, C)`."""
    zyx = (2.0 * coords_norm[:, [2, 1, 0]]).clamp(-1.0, 1.0).view(1, -1, 1, 1, 3)
    sampled = F.grid_sample(vol, zyx, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.squeeze(0).squeeze(-1).squeeze(-1).transpose(0, 1).contiguous()


def _sort_cube_assignments(
    best_k_t: Tensor,
    *,
    k_cubes: int,
    n: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, list[int]]:
    if k_cubes <= 1:
        return best_k_t, best_k_t, [n]
    order = torch.argsort(best_k_t, stable=True)
    counts = torch.bincount(best_k_t, minlength=k_cubes).tolist()
    inv = torch.empty_like(order)
    inv[order] = torch.arange(n, device=device, dtype=torch.long)
    return order, inv, counts


def _sample_3d_grid_multi_gpu(
    vol: Tensor,
    coords_norm: Tensor,
    *,
    order: Tensor,
    inv: Tensor,
    counts: list[int],
) -> Tensor:
    """Trilinearly sample batched `vol (K, C, X, Y, Z)` at `(N, 3)` or `(N, S, 3)`."""
    k_cnt = int(vol.shape[0])
    extra = coords_norm.ndim == 3
    s_pts = int(coords_norm.shape[1]) if extra else 1
    if k_cnt == 1:
        out = _sample_3d_grid(vol, coords_norm.reshape(-1, 3))
        return out.view(coords_norm.shape[0], s_pts, -1) if extra else out
    parts: list[Tensor] = []
    cursor = 0
    for k, n_k in enumerate(counts):
        if n_k == 0:
            continue
        idx_t = order[cursor : cursor + n_k]
        cursor += n_k
        out_k = _sample_3d_grid(vol[k : k + 1], coords_norm[idx_t].reshape(-1, 3))
        parts.append(out_k.view(n_k, s_pts, -1) if extra else out_k)
    if not parts:
        c_dim = int(vol.shape[1])
        shape = (coords_norm.shape[0], s_pts, c_dim) if extra else (coords_norm.shape[0], c_dim)
        return vol.new_zeros(shape)
    return torch.cat(parts, dim=0)[inv]


def _compute_c2_rot_align(rots_tsdf: Tensor, q_pred: Tensor) -> Tensor:
    q_cand = rotmat_to_quat_xyzw_torch(rots_tsdf)
    q_flip = torch.stack([q_cand[:, 1], -q_cand[:, 0], q_cand[:, 3], -q_cand[:, 2]], dim=-1)
    return torch.maximum(
        torch.abs(torch.sum(q_cand * q_pred, dim=-1, keepdim=True)),
        torch.abs(torch.sum(q_flip * q_pred, dim=-1, keepdim=True)),
    )


@register_scorer("vgn")
class VGNScorer(TorchScorer):
    """CoRL 2020 VGN dense 3D-CNN TSDF volumetric grasp scorer (`mode: trainable`)."""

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
        cfg = _parse_vgn_config(params)
        self.tsdf_size = float(cfg.tsdf_size)
        self.resolution = int(cfg.resolution)
        self.voxel_size = self.tsdf_size / float(self.resolution)
        self.table_height = float(cfg.table_height)
        self.align_phi_deg = float(cfg.align_camera_phi_deg)
        self.tip_offset_m = float(cfg.tip_offset_m)

        ensure_giga_stubs()
        _prepend_sys_path(resolve_third_party_dir("GIGA/src"))
        from vgn.networks import get_network

        self.vgn_net = get_network("vgn")
        self.register_buffer(
            "voxel_centers",
            _build_voxel_centers(self.resolution, self.voxel_size),
            persistent=False,
        )

        # 3 * 16 (center, left_tip, right_tip voxel feats)
        # + 3 (qual, C2_rot_align, width_diff) + 11 (pos3 + rot6d + w + d) = 62
        self.readout_mlp = nn.Sequential(
            nn.Linear(62, 128),
            SafeBatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            SafeBatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.heads = ScorerHeadBundle(128, dropout=float(cfg.dropout))
        self._finalize_no_ots_init(checkpoint)

    def requires_raw_depth(self) -> bool:
        return True

    def supports_cross_detector_batching(self, obs: Any = None) -> bool:
        return bool(obs is not None and obs.seg_mask is not None and obs.seg_mask.any())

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

        tsdf_pack = build_tabletop_tsdf_cubes(
            obs,
            self.voxel_centers,
            resolution=self.resolution,
            tsdf_size=self.tsdf_size,
            table_height=self.table_height,
            align_phi_deg=self.align_phi_deg,
            device=self.device,
            poses_15d=poses_15d,
        )
        if tsdf_pack is None:
            return self.heads(torch.zeros((n, 128), device=self.device), score_only=score_only)

        tsdf_vols, t_tsdf_cams = tsdf_pack  # (K, R, R, R), (K, 4, 4)
        dec_vol = self.vgn_net.decoder(self.vgn_net.encoder(tsdf_vols.unsqueeze(1)))
        qual_vol = torch.sigmoid(self.vgn_net.conv_qual(dec_vol))
        rot_vol = F.normalize(self.vgn_net.conv_rot(dec_vol), dim=1)
        width_vol = self.vgn_net.conv_width(dec_vol)

        poses_t, best_k_t, pos_tsdf, rots_tsdf, p_c, _ = graspnet_poses_to_tsdf_torch(
            poses_15d,
            t_tsdf_cams,
            basis_to_graspnet=R_Z_APPROACH_Y_CLOSING_TO_GRASPNET,
            tip_offset_m=self.tip_offset_m,
            tsdf_size=self.tsdf_size,
            device=self.device,
        )

        w_t, d_t = poses_t[:, 0:1], poses_t[:, 2:3]
        y_axis, z_axis = rots_tsdf[:, :, 1], rots_tsdf[:, :, 2]
        tip_c = pos_tsdf + self.tip_offset_m * z_axis
        p_l = ((tip_c - 0.5 * w_t * y_axis) / self.tsdf_size) - 0.5
        p_r = ((tip_c + 0.5 * w_t * y_axis) / self.tsdf_size) - 0.5

        order, inv, counts = _sort_cube_assignments(
            best_k_t, k_cubes=int(tsdf_vols.shape[0]), n=n, device=self.device
        )

        # Fuse 6 trilinear sampling calls into 2 batched calls (`dec_vol` @ 3 tips, `aux_vol` @ c).
        f_clr = _sample_3d_grid_multi_gpu(
            dec_vol, torch.stack([p_c, p_l, p_r], dim=1), order=order, inv=inv, counts=counts
        )
        aux_vol = torch.cat([rot_vol, qual_vol, width_vol], dim=1)
        aux_s = _sample_3d_grid_multi_gpu(aux_vol, p_c, order=order, inv=inv, counts=counts)
        q_pred = F.normalize(aux_s[:, :4], dim=-1)
        qual_s = aux_s[:, 4:5]
        w_pred = aux_s[:, 5:6] * self.voxel_size

        rot_align = _compute_c2_rot_align(rots_tsdf, q_pred)
        rot6d = rots_tsdf[:, :, :2].reshape(n, 6)
        w_diff = torch.abs(w_t - w_pred)
        in_vec = torch.cat(
            [
                f_clr.reshape(n, 48),
                qual_s,
                rot_align,
                w_diff,
                p_c.clamp(-1.0, 1.0),
                rot6d,
                w_t,
                d_t,
            ],
            dim=-1,
        )
        return self.heads(self.readout_mlp(in_vec), score_only=score_only)
