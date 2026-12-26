"""GIGA ConvONet implicit neural field affordance & TSDF scorer (RSS 2021).

Reference:
    Jiang, Zhu, Svetlik, Fang, Zhu, "Synergies Between Affordance and Geometry:
    6-DoF Grasp Detection via Implicit Representations" (GIGA), RSS 2021.
    Official repo: https://github.com/UT-Austin-RPL/GIGA (`GIGA`)
    Local official weights: `checkpoints/giga/giga_pile.pt`
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from genre.core.paths import AssetPaths, resolve_third_party_dir
from genre.core.pose import R_Z_APPROACH_Y_CLOSING_TO_GRASPNET
from genre.datasets.obs import FrameObservation
from genre.kernels.pointnet2 import (
    build_tabletop_tsdf_cubes,
    graspnet_poses_to_tsdf_torch,
    rotmat_to_quat_xyzw_torch,
)
from genre.models._compat import ensure_giga_stubs
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


@dataclass(frozen=True)
class _GIGAConfig:
    tsdf_size: float = 0.30
    resolution: int = 40
    table_height: float = 0.05
    align_camera_phi_deg: float = -90.0
    tip_offset_m: float = 0.045
    dropout: float = 0.1


_GIGA_PARAM_KEYS = frozenset(_GIGAConfig.__dataclass_fields__)


def _parse_giga_config(params: dict[str, Any]) -> _GIGAConfig:
    unknown = sorted(set(params) - _GIGA_PARAM_KEYS)
    if unknown:
        raise TypeError(f"GIGAScorer got unexpected keyword argument(s): {unknown}")
    return _GIGAConfig(**params)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def _build_voxel_centers(resolution: int, voxel_size: float) -> Tensor:
    lin = (torch.arange(resolution, dtype=torch.float32) + 0.5) * voxel_size
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def _sort_cube_assignments(
    best_k_t: Tensor,
    *,
    k_cubes: int,
    n: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, list[int]]:
    order = torch.argsort(best_k_t, stable=True)
    counts = torch.bincount(best_k_t, minlength=k_cubes).tolist()
    inv_t = torch.empty_like(order)
    inv_t[order] = torch.arange(n, device=device, dtype=torch.long)
    return order, inv_t, counts


def _decode_pretrained_cubes(
    net: nn.Module,
    p_query_all: Tensor,
    *,
    l_tip_t: Tensor,
    r_tip_t: Tensor,
    c_planes: dict[str, Tensor],
    best_k_t: Tensor,
    k_cubes: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    n = int(p_query_all.shape[0])
    if k_cubes == 1:
        qual_pred, rot_pred, _ = net.decode(p_query_all.unsqueeze(0), c_planes)
        tips_q = torch.cat([l_tip_t, r_tip_t], dim=0).unsqueeze(0)
        occ_logits = net.decoder_tsdf(tips_q, c_planes).reshape(2 * n)
        free_prob = torch.sigmoid(-occ_logits[:n]) * torch.sigmoid(-occ_logits[n:])
        return qual_pred.reshape(n), rot_pred.reshape(n, 4), free_prob

    order, inv_t, counts = _sort_cube_assignments(best_k_t, k_cubes=k_cubes, n=n, device=device)
    qual_parts: list[Tensor] = []
    rot_parts: list[Tensor] = []
    free_parts: list[Tensor] = []
    cursor = 0
    for k, n_k in enumerate(counts):
        if n_k == 0:
            continue
        idx_t = order[cursor : cursor + n_k]
        cursor += n_k
        c_k = {pl: feat[k : k + 1] for pl, feat in c_planes.items()}
        qual_k, rot_k, _ = net.decode(p_query_all[idx_t].unsqueeze(0), c_k)
        tips_k = torch.cat([l_tip_t[idx_t], r_tip_t[idx_t]], dim=0).unsqueeze(0)
        occ_k = net.decoder_tsdf(tips_k, c_k).reshape(2 * n_k)
        qual_parts.append(qual_k.reshape(n_k))
        rot_parts.append(rot_k.reshape(n_k, 4))
        free_parts.append(torch.sigmoid(-occ_k[:n_k]) * torch.sigmoid(-occ_k[n_k:]))
    return (
        torch.cat(qual_parts, dim=0)[inv_t],
        torch.cat(rot_parts, dim=0)[inv_t],
        torch.cat(free_parts, dim=0)[inv_t],
    )


def _sample_triplane_features(
    sample_plane: Callable[..., Tensor],
    pts_3: Tensor,
    *,
    c_planes: dict[str, Tensor],
    best_k_t: Tensor,
    k_cubes: int,
    device: torch.device,
) -> Tensor:
    n = int(pts_3.shape[0])
    planes = tuple(pl for pl in ("xz", "xy", "yz") if pl in c_planes)
    if k_cubes == 1:
        flat_q = pts_3.reshape(1, 3 * n, 3)
        tri_feats = [sample_plane(flat_q, c_planes[pl], plane=pl) for pl in planes]
        return torch.cat(tri_feats, dim=1).transpose(1, 2).reshape(n, 288)

    order, inv_t, counts = _sort_cube_assignments(best_k_t, k_cubes=k_cubes, n=n, device=device)
    f_parts: list[Tensor] = []
    cursor = 0
    for k, n_k in enumerate(counts):
        if n_k == 0:
            continue
        idx_t = order[cursor : cursor + n_k]
        cursor += n_k
        flat_qk = pts_3[idx_t].reshape(1, 3 * n_k, 3)
        tri_k = [sample_plane(flat_qk, c_planes[pl][k : k + 1], plane=pl) for pl in planes]
        f_parts.append(torch.cat(tri_k, dim=1).transpose(1, 2).reshape(n_k, 288))
    return torch.cat(f_parts, dim=0)[inv_t]


def _load_giga_checkpoint(
    scorer: GIGAScorer,
    checkpoint: str | Path | None,
    default_ckpt: Path,
) -> None:
    ckpt_path: Path | None = None
    if checkpoint is not None:
        ckpt_path = scorer.resolve_checkpoint_path(checkpoint, allow_dir=False)
    elif scorer.mode == "pretrained":
        ckpt_path = scorer.resolve_checkpoint_path(default_ckpt, allow_dir=False)
    if ckpt_path is None:
        return

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "scorer_name" in payload and "state_dict" in payload:
        scorer.load_scorer_checkpoint(ckpt_path)
        return
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    if scorer.net is not None:
        scorer.net.load_state_dict(sd, strict=True)
        return
    assert scorer.tsdf_encoder is not None
    enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
    scorer.tsdf_encoder.load_state_dict(enc_sd, strict=True)


def _build_pose_mlp(dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(288 + 11, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        _ResidualPreLNBlock(256, dropout=dropout),
        _ResidualPreLNBlock(256, dropout=dropout),
        nn.Linear(256, 128),
        nn.LayerNorm(128),
        nn.GELU(),
    )


class _ResidualPreLNBlock(nn.Module):
    """Pre-LayerNorm residual MLP block for nonlinear pose x tri-plane decoding."""

    def __init__(self, dim: int = 256, *, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


@register_scorer("giga")
class GIGAScorer(TorchScorer):
    """GIGA (RSS 2021) tri-plane ConvONet continuous affordance & implicit TSDF scorer."""

    def __init__(
        self,
        *,
        mode: str = "pretrained",
        checkpoint: str | Path | None = None,
        device: str | torch.device | None = None,
        paths: AssetPaths | None = None,
        **params: Any,
    ) -> None:
        super().__init__(mode=mode, device=device, paths=paths)
        cfg = _parse_giga_config(params)
        self.tsdf_size = float(cfg.tsdf_size)
        self.resolution = int(cfg.resolution)
        self.voxel_size = self.tsdf_size / float(self.resolution)
        self.sdf_trunc = 4.0 * self.voxel_size
        self.table_height = float(cfg.table_height)
        self.align_phi_deg = float(cfg.align_camera_phi_deg)
        self.tip_offset_m = float(cfg.tip_offset_m)

        ensure_giga_stubs()
        _prepend_sys_path(resolve_third_party_dir("GIGA/src"))
        from vgn.networks import get_network

        conv_onet = get_network("giga")
        if self.mode == "pretrained":
            self.net: nn.Module | None = conv_onet
            self.tsdf_encoder: nn.Module | None = None
            self._sample_plane: Callable[..., Tensor] | None = None
        else:
            self.net = None
            self.tsdf_encoder = conv_onet.encoder
            self._sample_plane = conv_onet.decoder_qual.sample_plane_feature
        self.register_buffer(
            "voxel_centers",
            _build_voxel_centers(self.resolution, self.voxel_size),
            persistent=False,
        )

        # Tri-plane features queried at center + left/right fingertips (`3 * 96 = 288-D`)
        # concatenated with 11-D local pose `[pos_norm(3), rot6d(6), width(1), depth(1)]`.
        is_train = self.mode == "trainable"
        self.pose_mlp: nn.Sequential | None = (
            _build_pose_mlp(float(cfg.dropout)) if is_train else None
        )
        self.heads: ScorerHeadBundle | None = (
            ScorerHeadBundle(128, dropout=float(cfg.dropout)) if is_train else None
        )

        default_ckpt = self.paths.checkpoints_dir / "giga" / "giga_pile.pt"
        _load_giga_checkpoint(self, checkpoint, default_ckpt)

        self.to(self.device)
        if self.mode == "pretrained":
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    def requires_raw_depth(self) -> bool:
        return True

    def supports_cross_detector_batching(self, obs: Any = None) -> bool:
        return bool(obs is not None and obs.seg_mask is not None and obs.seg_mask.any())

    def _empty_output(self, n: int, *, score_only: bool) -> dict[str, Tensor]:
        if self.heads is not None:
            zeros = torch.zeros((n, 128), dtype=torch.float32, device=self.device)
            return self.heads(zeros, score_only=score_only)
        return {"score": torch.zeros((n,), dtype=torch.float32, device=self.device)}

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            return self._empty_output(0, score_only=score_only)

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
            return self._empty_output(n, score_only=score_only)

        tsdf_vols, t_tsdf_cams = tsdf_pack
        k_cubes = int(tsdf_vols.shape[0])
        poses_t, best_k_t, pos_tsdf, rots_tsdf, pos_norm, _ = graspnet_poses_to_tsdf_torch(
            poses_15d,
            t_tsdf_cams,
            basis_to_graspnet=R_Z_APPROACH_Y_CLOSING_TO_GRASPNET,
            tip_offset_m=self.tip_offset_m,
            tsdf_size=self.tsdf_size,
            device=self.device,
        )

        # Normalized query positions in `[-0.5, 0.5]^3` expected by ConvONet `LocalDecoder`.
        in_cube_t = ((pos_norm >= -0.5) & (pos_norm <= 0.5)).all(dim=1)
        p_query_all = pos_norm.clamp(-0.499, 0.499)

        if self.net is not None:
            c_planes = self.net.encode_inputs(tsdf_vols)
        else:
            assert self.tsdf_encoder is not None
            c_planes = self.tsdf_encoder(tsdf_vols)

        widths_t = poses_t[:, 0:1]
        y_axis, z_axis = rots_tsdf[:, :, 1], rots_tsdf[:, :, 2]
        tip_c = pos_tsdf + self.tip_offset_m * z_axis
        l_tip_t = (((tip_c - 0.5 * widths_t * y_axis) / self.tsdf_size) - 0.5).clamp(-0.499, 0.499)
        r_tip_t = (((tip_c + 0.5 * widths_t * y_axis) / self.tsdf_size) - 0.5).clamp(-0.499, 0.499)

        if self.mode == "pretrained":
            assert self.net is not None
            qual, q_pred, free_prob = _decode_pretrained_cubes(
                self.net,
                p_query_all,
                l_tip_t=l_tip_t,
                r_tip_t=r_tip_t,
                c_planes=c_planes,
                best_k_t=best_k_t,
                k_cubes=k_cubes,
                device=self.device,
            )
            # Parallel-jaw C2 symmetry on GPU (zero SciPy CPU overhead).
            q_cand = rotmat_to_quat_xyzw_torch(rots_tsdf)
            q_flip = torch.stack([q_cand[:, 1], -q_cand[:, 0], q_cand[:, 3], -q_cand[:, 2]], dim=-1)
            align = torch.maximum(
                torch.abs(torch.sum(q_cand * q_pred, dim=-1)),
                torch.abs(torch.sum(q_flip * q_pred, dim=-1)),
            )
            score = torch.where(
                in_cube_t, qual * (0.5 + 0.5 * align) * (0.5 + 0.5 * free_prob), qual * 0.05
            )
            return {"score": score}

        assert (
            self.pose_mlp is not None and self.heads is not None and self._sample_plane is not None
        )
        pts_3 = torch.stack([p_query_all, l_tip_t, r_tip_t], dim=1)
        feat_288 = _sample_triplane_features(
            self._sample_plane,
            pts_3,
            c_planes=c_planes,
            best_k_t=best_k_t,
            k_cubes=k_cubes,
            device=self.device,
        )
        rot6d = rots_tsdf[:, :, :2].reshape(n, 6)
        pose_vec = torch.cat([p_query_all, rot6d, widths_t, poses_t[:, 2:3]], dim=-1)
        h = self.pose_mlp(torch.cat([feat_288, pose_vec], dim=-1))
        return self.heads(h, score_only=score_only)
