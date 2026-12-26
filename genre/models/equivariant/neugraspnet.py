"""NeuGraspNet Tri-Plane Neural Surface + DGCNN/PointNet Evaluator (RSS 2023, `mode: trainable`).

Reference:
    Jauhri, Lunawat, Chalvatzaki, "NeuGraspNet: Learning Any-View 6DoF Robotic Grasping
    in Cluttered Scenes via Neural Surface Rendering", RSS 2023.
    Official repo: https://github.com/pearl-robot-lab/neugraspnet (`neugraspnet`)

Implements `PickedPointDecoder` + `DGCNN` / `PointNet` (`src/network/conv_onet/models/decoder.py`
& `dgcnn_cls.py`):
  1. Encodes the single-view tabletop TSDF volume once per frame into `xz, xy, yz` tri-plane
     implicit feature maps (`3 x 32 = 96-D`).
  2. Crops up to `local_points=64` surface points inside each candidate's closing volume,
     computing both canonical gripper-frame coordinates `grasps_pc_local` and TSDF-normalized
     coordinates `grasps_pc`.
  3. Bilinearly queries tri-plane features at every local surface point (`96-D`), zeroes empty
     padding slots, appends `grasps_pc_local (3-D) -> 99-D`, prepends the global pose token
     `fc_g([pos_norm(3), quat_xyzw(4)]) -> (B, 1, 99)`, and evaluates the `(B, 99, 1+K)` surface
     set with 4-layer EdgeConv `DGCNN` (or `PointNet`) + `ScorerHeadBundle(256)`.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths, resolve_third_party_dir
from genre.core.pose import R_Z_APPROACH_Y_CLOSING_TO_GRASPNET
from genre.datasets.obs import FrameObservation, scene_points_torch
from genre.kernels._triton_pn2 import (
    can_use_triton_pn2,
    run_conv1d_bn_lrelu_max_mean_triton,
    run_dgcnn_edge_conv_bnc_triton,
    run_linear_bn_act_grouped,
)
from genre.kernels.crops import crop_gripper_boxes_batch
from genre.kernels.geom import cdist_sq_nd_triton
from genre.kernels.pointnet2 import (
    SafeBatchNorm1d,
    SafeBatchNorm2d,
    build_tabletop_tsdf_cubes,
    graspnet_poses_to_tsdf_torch,
    make_shared_mlp_1d,
    rotmat_to_quat_xyzw_torch,
)
from genre.kernels.runtime import choose_training_batch_and_ckpt
from genre.models._compat import ensure_giga_stubs
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


@dataclass(frozen=True)
class _NeuGraspNetConfig:
    point_network: str = "dgcnn"
    local_points: int = 64
    n_knn: int = 16
    tsdf_size: float = 0.30
    resolution: int = 40
    table_height: float = 0.05
    align_camera_phi_deg: float = -90.0
    tip_offset_m: float = 0.045
    dropout: float = 0.1
    batch_size: int = 128


_NEUGRASPNET_PARAM_KEYS = frozenset(_NeuGraspNetConfig.__dataclass_fields__)


def _parse_neugraspnet_config(params: dict[str, Any]) -> _NeuGraspNetConfig:
    unknown = sorted(set(params) - _NEUGRASPNET_PARAM_KEYS)
    if unknown:
        raise TypeError(f"NeuGraspNetScorer got unexpected keyword argument(s): {unknown}")
    return _NeuGraspNetConfig(**params)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def _build_voxel_centers(resolution: int, voxel_size: float) -> Tensor:
    lin = (torch.arange(resolution, dtype=torch.float32) + 0.5) * voxel_size
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def _build_triplane_scatter_matrix(encoder: nn.Module, resolution: int) -> Tensor:
    """Exact 1-D separable scatter-mean matrix matching `LocalVoxelEncoder`."""
    enc_pad = float(getattr(encoder, "padding", 0.1))
    reso_plane = int(getattr(encoder, "reso_plane", resolution))
    coord_1d = torch.linspace(-0.5, 0.5, resolution, dtype=torch.float32)
    c_norm = (coord_1d / (1.0 + enc_pad + 10e-6)) + 0.5
    c_norm = torch.where(c_norm >= 1.0, c_norm.new_tensor(1.0 - 10e-6), c_norm).clamp_min(0.0)
    bins_1d = (c_norm * reso_plane).long().clamp(0, reso_plane - 1)
    p_mat = torch.zeros((reso_plane, resolution), dtype=torch.float32)
    for i_bin in range(resolution):
        p_mat[int(bins_1d[i_bin]), i_bin] = 1.0
    return p_mat / p_mat.sum(dim=1, keepdim=True).clamp_min(1.0)


def _run_dgcnn_edge_conv_bnc(
    x_bnc: Tensor,
    conv_seq: nn.Sequential,
    k: int,
    *,
    num_bn_chunks: int = 1,
    training: bool,
    fp32_proj: bool = False,
) -> Tensor:
    """Zero-4D exact EdgeConv on `(B, N, C)` using Triton sqdist + fused BN/Act/MaxK."""
    _, n_pts, _ = x_bnc.shape
    kk = min(int(k), n_pts)
    with torch.no_grad(), torch.autocast(device_type=x_bnc.device.type, enabled=False):
        d2 = cdist_sq_nd_triton(x_bnc.detach())
        if d2 is None:
            xf = x_bnc.detach().float()
            d2 = torch.cdist(xf, xf, compute_mode="donot_use_mm_for_euclid_dist")
        idx = d2.topk(kk, dim=-1, largest=False).indices

    conv2d, bn2d, lrelu = conv_seq[0], conv_seq[1], conv_seq[2]
    assert isinstance(conv2d, nn.Conv2d) and isinstance(bn2d, nn.modules.batchnorm._BatchNorm)
    return run_dgcnn_edge_conv_bnc_triton(
        x_bnc,
        idx,
        conv2d,
        bn2d,
        neg_slope=float(getattr(lrelu, "negative_slope", 0.2)),
        apply_act=True,
        num_bn_chunks=num_bn_chunks,
        training=training,
        fp32_proj=fp32_proj,
    )


def _knn_edge_feature(x: Tensor, k: int = 20) -> Tensor:
    """Construct `(B, 2*C, N, k)` dynamic graph edge features `[x_j - x_i, x_i]`."""
    bsz, ch, n_pts = x.shape
    kk = min(int(k), n_pts)
    xt = x.transpose(1, 2).contiguous()
    with torch.autocast(device_type=x.device.type, enabled=False):
        dists = torch.cdist(xt.float(), xt.float(), compute_mode="donot_use_mm_for_euclid_dist")
        idx = dists.topk(kk, dim=-1, largest=False).indices

    flat_idx = idx.reshape(bsz, n_pts * kk)
    gathered = torch.gather(xt, 1, flat_idx.unsqueeze(-1).expand(-1, -1, ch)).view(
        bsz, n_pts, kk, ch
    )
    central = xt.unsqueeze(2).expand(-1, -1, kk, -1)
    edge = torch.cat([gathered - central, central], dim=-1)
    return edge.permute(0, 3, 1, 2).contiguous()


def _run_grouped_fc_trunk(
    fc_trunk: nn.Sequential,
    pooled: Tensor,
    *,
    num_bn_chunks: int,
    training: bool,
) -> Tensor:
    fc1, bnf1, lrf1, fc2, bnf2, lrf2 = fc_trunk
    assert isinstance(fc1, nn.Linear) and isinstance(bnf1, nn.modules.batchnorm._BatchNorm)
    assert isinstance(fc2, nn.Linear) and isinstance(bnf2, nn.modules.batchnorm._BatchNorm)
    h_fc = run_linear_bn_act_grouped(
        pooled,
        fc1,
        bnf1,
        neg_slope=float(getattr(lrf1, "negative_slope", 0.2)),
        num_bn_chunks=num_bn_chunks,
        training=training,
    )
    return run_linear_bn_act_grouped(
        h_fc,
        fc2,
        bnf2,
        neg_slope=float(getattr(lrf2, "negative_slope", 0.2)),
        num_bn_chunks=num_bn_chunks,
        training=training,
    )


def _hemi_quat_xyzw(q: Tensor) -> Tensor:
    w, z, x, y = q[:, 3], q[:, 2], q[:, 0], q[:, 1]
    neg = torch.where(
        w.abs() > 1e-6,
        w < 0.0,
        torch.where(
            z.abs() > 1e-6,
            z < 0.0,
            torch.where(x.abs() > 1e-6, x < 0.0, y < 0.0),
        ),
    )
    return torch.where(neg.unsqueeze(-1), -q, q)


def _canonicalize_c2_quats(rots_tsdf: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    """Canonicalize rotations strictly C2-invariantly around `+Z_tsdf` on GPU."""
    n = int(rots_tsdf.shape[0])
    with torch.autocast(device_type=device.type, enabled=False):
        q_raw = rotmat_to_quat_xyzw_torch(rots_tsdf)
        q_rot_pi = torch.stack([q_raw[:, 1], -q_raw[:, 0], q_raw[:, 3], -q_raw[:, 2]], dim=-1)
        q0 = _hemi_quat_xyzw(q_raw)
        q1 = _hemi_quat_xyzw(q_rot_pi)
        use_flip_t = torch.zeros(n, dtype=torch.bool, device=device)
        decided = torch.zeros(n, dtype=torch.bool, device=device)
        for col in (3, 2, 0, 1):
            diff = q1[:, col] - q0[:, col]
            gt = (~decided) & (diff > 1e-6)
            lt = (~decided) & (diff < -1e-6)
            use_flip_t = use_flip_t | gt
            decided = decided | gt | lt
        quats_t = torch.where(use_flip_t.unsqueeze(-1), q1, q0)
    return quats_t, use_flip_t


def _sample_plane_set(
    planes_3: Tensor,
    v_xyz: Tensor,
    *,
    local_points: int,
    sample_mode: str,
) -> Tensor:
    n_k = int(v_xyz.shape[0])
    g_3 = torch.stack(
        [v_xyz[:, :, (0, 2)], v_xyz[:, :, (0, 1)], v_xyz[:, :, (1, 2)]], dim=0
    ).reshape(3, n_k * local_points, 1, 2)
    sampled = F.grid_sample(
        planes_3,
        g_3.to(planes_3.dtype),
        padding_mode="border",
        align_corners=True,
        mode=sample_mode,
    ).squeeze(-1)
    return sampled.view(3, 32, n_k, local_points).permute(2, 3, 0, 1).reshape(n_k, local_points, 96)


def _sample_triplanes_batched(
    c_planes_3: Tensor,
    v_xyz: Tensor,
    *,
    best_k_t: Tensor,
    k_cubes: int,
    local_points: int,
    sample_mode: str,
) -> Tensor:
    if k_cubes == 1:
        return _sample_plane_set(
            c_planes_3[:, 0], v_xyz, local_points=local_points, sample_mode=sample_mode
        )
    n = int(v_xyz.shape[0])
    order = torch.argsort(best_k_t, stable=True)
    counts = torch.bincount(best_k_t, minlength=k_cubes).tolist()
    c_parts: list[Tensor] = []
    cursor = 0
    for k, n_k in enumerate(counts):
        if n_k == 0:
            continue
        idx_t = order[cursor : cursor + n_k]
        cursor += n_k
        sk = _sample_plane_set(
            c_planes_3[:, k], v_xyz[idx_t], local_points=local_points, sample_mode=sample_mode
        )
        c_parts.append(sk)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(n, device=v_xyz.device, dtype=torch.long)
    return torch.cat(c_parts, dim=0)[inv]


class _NeuGraspDGCNN(nn.Module):
    """4-layer EdgeConv `DGCNN` trunk (`in -> 64 -> 64 -> 128 -> 256 -> 1024 -> 512 -> 256`)."""

    def __init__(self, input_dim: int = 99, n_knn: int = 16) -> None:
        super().__init__()
        self.n_knn = int(n_knn)
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_dim * 2, 64, 1, bias=False),
            SafeBatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, 1, bias=False),
            SafeBatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64 * 2, 128, 1, bias=False),
            SafeBatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128 * 2, 256, 1, bias=False),
            SafeBatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, 1024, 1, bias=False),
            SafeBatchNorm1d(1024),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_trunk = nn.Sequential(
            nn.Linear(2048, 512, bias=False),
            SafeBatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            SafeBatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward_bnc(self, x_bnc: Tensor, *, num_bn_chunks: int = 1) -> Tensor:
        kk = min(self.n_knn, int(x_bnc.shape[1]))
        if not can_use_triton_pn2(x_bnc, kk):
            return self.forward(x_bnc.transpose(1, 2).contiguous())

        x1 = _run_dgcnn_edge_conv_bnc(
            x_bnc.contiguous(),
            self.conv1,
            self.n_knn,
            num_bn_chunks=num_bn_chunks,
            training=self.training,
            fp32_proj=True,
        )
        x2 = _run_dgcnn_edge_conv_bnc(
            x1, self.conv2, self.n_knn, num_bn_chunks=num_bn_chunks, training=self.training
        )
        x3 = _run_dgcnn_edge_conv_bnc(
            x2, self.conv3, self.n_knn, num_bn_chunks=num_bn_chunks, training=self.training
        )
        x4 = _run_dgcnn_edge_conv_bnc(
            x3, self.conv4, self.n_knn, num_bn_chunks=num_bn_chunks, training=self.training
        )
        h_cat = torch.cat([x1, x2, x3, x4], dim=2).contiguous()
        c5, bn5, lr5 = self.conv5[0], self.conv5[1], self.conv5[2]
        assert isinstance(c5, nn.Conv1d) and isinstance(bn5, nn.modules.batchnorm._BatchNorm)
        pooled = run_conv1d_bn_lrelu_max_mean_triton(
            h_cat,
            c5,
            bn5,
            neg_slope=float(getattr(lr5, "negative_slope", 0.2)),
            num_bn_chunks=num_bn_chunks,
            training=self.training,
        )
        if num_bn_chunks > 1:
            return _run_grouped_fc_trunk(
                self.fc_trunk, pooled, num_bn_chunks=num_bn_chunks, training=self.training
            )
        return self.fc_trunk(pooled)

    def forward(self, x: Tensor) -> Tensor:
        kk = min(self.n_knn, int(x.shape[2]))
        if can_use_triton_pn2(x, kk):
            return self.forward_bnc(x.transpose(1, 2).contiguous())

        x1 = self.conv1(_knn_edge_feature(x, self.n_knn)).max(dim=-1).values
        x2 = self.conv2(_knn_edge_feature(x1, self.n_knn)).max(dim=-1).values
        x3 = self.conv3(_knn_edge_feature(x2, self.n_knn)).max(dim=-1).values
        x4 = self.conv4(_knn_edge_feature(x3, self.n_knn)).max(dim=-1).values
        h = self.conv5(torch.cat([x1, x2, x3, x4], dim=1))
        pooled = torch.cat([h.max(dim=-1).values, h.mean(dim=-1)], dim=1)
        return self.fc_trunk(pooled)


class _NeuGraspPointNet(nn.Module):
    """PointNet local surface trunk (`point_network='pointnet'`)."""

    def __init__(self, input_dim: int = 99) -> None:
        super().__init__()
        self.pt_mlp = make_shared_mlp_1d([input_dim, 128, 256, 512], bn=True)
        self.fc_trunk = nn.Sequential(
            nn.Linear(1024, 256),
            SafeBatchNorm1d(256),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.pt_mlp(x)
        pooled = torch.cat([h.max(dim=-1).values, h.mean(dim=-1)], dim=1)
        return self.fc_trunk(pooled)


@register_scorer("neugraspnet")
class NeuGraspNetScorer(TorchScorer):
    """RSS 2023 NeuGraspNet (`Tri-Plane UNet + PickedPointDecoder + DGCNN/PointNet`) scorer."""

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
        cfg = _parse_neugraspnet_config(params)
        self.local_points = int(cfg.local_points)
        self.tsdf_size = float(cfg.tsdf_size)
        self.resolution = int(cfg.resolution)
        self.table_height = float(cfg.table_height)
        self.align_phi_deg = float(cfg.align_camera_phi_deg)
        self.tip_offset_m = float(cfg.tip_offset_m)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"neugraspnet: batch_size must be >= 1, got {cfg.batch_size}")

        ensure_giga_stubs()
        _prepend_sys_path(resolve_third_party_dir("GIGA/src"))
        from vgn.networks import get_network

        conv_onet = get_network("giga")
        self.tsdf_encoder = conv_onet.encoder
        self._sample_plane = conv_onet.decoder_qual.sample_plane_feature

        voxel_size = self.tsdf_size / float(self.resolution)
        self.register_buffer(
            "voxel_centers",
            _build_voxel_centers(self.resolution, voxel_size),
            persistent=False,
        )
        p_mat = _build_triplane_scatter_matrix(self.tsdf_encoder, self.resolution)
        self.register_buffer("_triplane_scatter_p", p_mat, persistent=False)
        self.register_buffer("_triplane_scatter_pt", p_mat.t().contiguous(), persistent=False)

        c_dim = 3 * 32 + 3  # 96 tri-plane + 3 local xyz = 99
        self.c_dim = c_dim
        self.triplane_norm: nn.Module = nn.LayerNorm(96)
        self.fc_g = nn.Linear(9, c_dim)
        pnet = str(cfg.point_network).strip().lower()
        if pnet == "dgcnn":
            self.point_network: nn.Module = _NeuGraspDGCNN(input_dim=c_dim, n_knn=int(cfg.n_knn))
        elif pnet == "pointnet":
            self.point_network = _NeuGraspPointNet(input_dim=c_dim)
        else:
            raise ValueError(
                f"Unknown NeuGraspNet point_network={cfg.point_network!r}; "
                "expected 'dgcnn' or 'pointnet'."
            )

        self.heads = ScorerHeadBundle(256, dropout=float(cfg.dropout))
        self._finalize_no_ots_init(checkpoint)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        has_norm_keys = ("triplane_norm.weight" in state_dict) or (
            "triplane_norm.bias" in state_dict
        )
        if not has_norm_keys:
            if not isinstance(self.triplane_norm, nn.Identity):
                self.triplane_norm = nn.Identity()
        elif not isinstance(self.triplane_norm, nn.LayerNorm):
            ref_param = next(self.parameters(), None)
            target_device = ref_param.device if ref_param is not None else self._device
            target_dtype = ref_param.dtype if ref_param is not None else torch.float32
            self.triplane_norm = nn.LayerNorm(96, device=target_device, dtype=target_dtype)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def requires_raw_depth(self) -> bool:
        return True

    def supports_cross_detector_batching(self, obs: Any = None) -> bool:
        return bool(obs is not None and obs.seg_mask is not None and obs.seg_mask.any())

    def obs_voxel_precompute_spec(self) -> tuple[float, float, str] | None:
        return (0.003, 0.04, "floor")

    def _encode_tsdf_triplanes(self, tsdf_vols: Tensor) -> Tensor:
        """Exact batched tri-plane encoder returning `(3, K, C, R, R)` in `[xz, xy, yz]` order."""
        enc = self.tsdf_encoder
        can_batch = (
            self.device.type == "cuda"
            and getattr(enc, "unet", None) is not None
            and getattr(enc, "conv_in", None) is not None
            and tuple(getattr(enc, "plane_type", ())) == ("xz", "xy", "yz")
            and tsdf_vols.shape[1:] == (self.resolution, self.resolution, self.resolution)
        )
        if can_batch:
            k_cubes = int(tsdf_vols.shape[0])
            c = enc.actvn(enc.conv_in(tsdf_vols.unsqueeze(1)))
            planes_raw = torch.cat(
                [
                    c.mean(dim=3).transpose(-2, -1),  # xz -> (K, C, z, x)
                    c.mean(dim=4).transpose(-2, -1),  # xy -> (K, C, y, x)
                    c.mean(dim=2).transpose(-2, -1),  # yz -> (K, C, z, y)
                ],
                dim=0,
            )
            p = self._triplane_scatter_p.to(dtype=planes_raw.dtype)
            pt = self._triplane_scatter_pt.to(dtype=planes_raw.dtype)
            planes_out = enc.unet(torch.matmul(torch.matmul(p, planes_raw), pt))
            return planes_out.view(
                3, k_cubes, planes_out.shape[1], planes_out.shape[2], planes_out.shape[3]
            )

        c_planes = enc(tsdf_vols)
        return torch.stack([c_planes["xz"], c_planes["xy"], c_planes["yz"]], dim=0)

    def _resolve_eval_batch_size(self, n: int) -> int:
        if self.device.type != "cuda":
            return self.batch_size
        if not self.training:
            return max(self.batch_size, 1024)
        if torch.is_autocast_enabled(self.device.type):
            eff_bs, _ = choose_training_batch_and_ckpt(
                self.device,
                n,
                base_batch_size=self.batch_size,
                est_bytes_per_cand=1_600_000,
                max_batch_size=1024,
                allow_ckpt=False,
            )
            return eff_bs
        return self.batch_size

    def _run_point_trunk(self, queries_bnc: Tensor, eff_bs: int) -> Tensor:
        n = int(queries_bnc.shape[0])
        if not isinstance(self.point_network, _NeuGraspDGCNN):
            queries = queries_bnc.transpose(1, 2).contiguous()
            chunks = [self.point_network(queries[st : st + eff_bs]) for st in range(0, n, eff_bs)]
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

        kk = min(self.point_network.n_knn, int(queries_bnc.shape[1]))
        use_grouped = self.training and eff_bs < n and can_use_triton_pn2(queries_bnc, kk)
        if not use_grouped:
            chunks = [
                self.point_network.forward_bnc(queries_bnc[st : st + eff_bs])
                for st in range(0, n, eff_bs)
            ]
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

        n_full_chunks = n // eff_bs
        n_full = n_full_chunks * eff_bs
        chunks: list[Tensor] = []
        if n_full_chunks >= 2:
            chunks.append(
                self.point_network.forward_bnc(queries_bnc[:n_full], num_bn_chunks=n_full_chunks)
            )
        elif n_full > 0:
            chunks.append(self.point_network.forward_bnc(queries_bnc[:n_full]))
        if n > n_full:
            chunks.append(self.point_network.forward_bnc(queries_bnc[n_full:]))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _crop_local_cloud(
        self, obs: FrameObservation, poses_15d: np.ndarray
    ) -> tuple[Tensor, Tensor]:
        cached_vox = obs.cached_voxel_points(voxel_size=0.003, workspace_margin=0.04, mode="floor")
        if cached_vox is not None:
            scene_pts, eff_vs = cached_vox, 0.0
        else:
            scene_pts, eff_vs = scene_points_torch(obs, self.device), 0.003
        return crop_gripper_boxes_batch(
            scene_pts,
            poses_15d,
            num_points=self.local_points,
            rear_x=-0.02,
            voxel_size=eff_vs,
            seed=8000 + obs.scene_id * 256 + obs.frame_id,
            device=self.device,
        )

    def _build_surface_queries(
        self,
        *,
        c_planes_3: Tensor,
        local_cloud: Tensor,
        cloud_mask: Tensor,
        poses_t: Tensor,
        best_k_t: Tensor,
        rots_tsdf: Tensor,
        pos_norm_t: Tensor,
        t_tc_all: Tensor,
    ) -> Tensor:
        n = int(poses_t.shape[0])
        rots_gn = poses_t[:, 3:12].reshape(n, 3, 3)
        trans_gn = poses_t[:, 12:15]
        pts_cam = torch.matmul(local_cloud, rots_gn.transpose(1, 2)) + trans_gn.unsqueeze(1)
        t_tc_cand = t_tc_all[best_k_t]
        pts_tsdf = torch.bmm(pts_cam, t_tc_cand[:, :3, :3].transpose(1, 2)) + t_tc_cand[
            :, :3, 3
        ].unsqueeze(1)
        pts_norm = ((pts_tsdf / self.tsdf_size) - 0.5).clamp(-0.499, 0.499)

        sample_owner = getattr(self._sample_plane, "__self__", None)
        denom = 1.0 + float(getattr(sample_owner, "padding", 0.1)) + 1e-5
        sample_mode = str(getattr(sample_owner, "sample_mode", "bilinear"))
        with torch.autocast(device_type=self.device.type, enabled=False):
            p_unit = (pts_norm.float() / denom) + 0.5
            p_unit = torch.where(p_unit >= 1.0, p_unit.new_tensor(1.0 - 1e-5), p_unit).clamp_min(
                0.0
            )
            v_xyz = 2.0 * p_unit - 1.0

        c_sampled = _sample_triplanes_batched(
            c_planes_3,
            v_xyz,
            best_k_t=best_k_t,
            k_cubes=int(c_planes_3.shape[1]),
            local_points=self.local_points,
            sample_mode=sample_mode,
        )
        raw_dtype = c_sampled.dtype
        c_normed = self.triplane_norm(c_sampled).to(raw_dtype)
        valid_f = cloud_mask.unsqueeze(-1).to(raw_dtype)
        c_sampled = c_normed * valid_f
        local_masked = local_cloud.to(raw_dtype) * valid_f

        quats_t, use_flip_t = _canonicalize_c2_quats(rots_tsdf, self.device)
        local_canon = torch.cat(
            [
                local_masked[:, :, :1],
                torch.where(
                    use_flip_t.view(n, 1, 1), -local_masked[:, :, 1:3], local_masked[:, :, 1:3]
                ),
            ],
            dim=-1,
        )
        pose_9d = torch.cat(
            [pos_norm_t.clamp(-0.5, 0.5), quats_t, poses_t[:, 0:1], poses_t[:, 2:3]], dim=-1
        ).unsqueeze(1)
        return torch.cat([self.fc_g(pose_9d), torch.cat([local_canon, c_sampled], dim=-1)], dim=1)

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
            return self.heads(torch.zeros((n, 256), device=self.device), score_only=score_only)

        tsdf_vols, t_tsdf_cams = tsdf_pack
        c_planes_3 = self._encode_tsdf_triplanes(tsdf_vols)
        poses_t, best_k_t, _pos_tsdf, rots_tsdf, pos_norm_t, t_tc_all = (
            graspnet_poses_to_tsdf_torch(
                poses_15d,
                t_tsdf_cams,
                basis_to_graspnet=R_Z_APPROACH_Y_CLOSING_TO_GRASPNET,
                tip_offset_m=self.tip_offset_m,
                tsdf_size=self.tsdf_size,
                device=self.device,
            )
        )
        local_cloud, cloud_mask = self._crop_local_cloud(obs, poses_15d)
        queries_bnc = self._build_surface_queries(
            c_planes_3=c_planes_3,
            local_cloud=local_cloud,
            cloud_mask=cloud_mask,
            poses_t=poses_t,
            best_k_t=best_k_t,
            rots_tsdf=rots_tsdf,
            pos_norm_t=pos_norm_t,
            t_tc_all=t_tc_all,
        )
        feats = self._run_point_trunk(queries_bnc, self._resolve_eval_batch_size(n))
        return self.heads(feats, score_only=score_only)
