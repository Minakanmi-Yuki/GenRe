"""Device-aware (CPU & CUDA) PointNet++ SA/MSG/FP blocks and shared tabletop TSDF builder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from numba import njit as _njit
except ImportError:
    _njit = None

from genre.kernels.crops import fps_batched_torch

if TYPE_CHECKING:
    from genre.datasets.obs import FrameObservation


class SafeBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d that falls back to running stats when per-channel spatial elements `< 4`."""

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.ndim >= 2 and x.shape[1] > 0:
            elems_per_ch = x.numel() // x.shape[1]
            if elems_per_ch == 0:
                return x
            if elems_per_ch < 4:
                return F.batch_norm(
                    x,
                    self.running_mean,
                    self.running_var,
                    self.weight,
                    self.bias,
                    training=False,
                    momentum=0.0,
                    eps=self.eps,
                )
        return super().forward(x)


class SafeBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d that falls back to running stats when per-channel spatial elements `< 4`."""

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.ndim >= 2 and x.shape[1] > 0:
            elems_per_ch = x.numel() // x.shape[1]
            if elems_per_ch == 0:
                return x
            if elems_per_ch < 4:
                return F.batch_norm(
                    x,
                    self.running_mean,
                    self.running_var,
                    self.weight,
                    self.bias,
                    training=False,
                    momentum=0.0,
                    eps=self.eps,
                )
        return super().forward(x)


def make_shared_mlp_2d(channels: list[int], *, bn: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(channels) - 1):
        layers.append(nn.Conv2d(channels[i], channels[i + 1], kernel_size=1, bias=not bn))
        if bn:
            layers.append(SafeBatchNorm2d(channels[i + 1]))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def make_shared_mlp_1d(
    channels: list[int], *, bn: bool = True, last_relu: bool = True
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(channels) - 1):
        is_last = i == len(channels) - 2
        use_bn = bn and (last_relu or not is_last)
        layers.append(nn.Conv1d(channels[i], channels[i + 1], kernel_size=1, bias=not use_bn))
        if use_bn:
            layers.append(SafeBatchNorm1d(channels[i + 1]))
        if last_relu or not is_last:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def _ball_query_indices(
    xyz: Tensor,
    new_xyz: Tensor,
    *,
    radius: float,
    nsample: int,
) -> Tensor:
    """Exact nearest-`nsample` ball query indices `(B, M, nsample)` within `radius`."""
    n_src = xyz.shape[1]
    k = min(int(nsample), n_src)
    with torch.autocast(device_type=xyz.device.type, enabled=False):
        idx = None
        if xyz.is_cuda:
            from genre.kernels.geom import ball_query_3d_triton

            idx = ball_query_3d_triton(new_xyz, xyz, radius=float(radius), nsample=int(nsample))
        if idx is None:
            if xyz.is_cuda and torch.are_deterministic_algorithms_enabled():
                # Stable smallest-index tie-breaking matching CPU & Triton when deterministic mode is requested
                diff = new_xyz.float().unsqueeze(2) - xyz.float().unsqueeze(1)
                dists = torch.sqrt((diff[..., 0] ** 2 + diff[..., 2] ** 2) + diff[..., 1] ** 2)
                idx_top = torch.argsort(dists, dim=-1, stable=True)[:, :, :k]
                d_top = torch.gather(dists, -1, idx_top)
            else:
                dists = torch.cdist(
                    new_xyz.float(), xyz.float(), compute_mode="donot_use_mm_for_euclid_dist"
                )  # (B, M, N)
                d_top, idx_top = torch.topk(dists, k=k, dim=-1, largest=False)
            in_ball = d_top <= float(radius)
            first_idx = idx_top[:, :, :1].expand_as(idx_top)
            idx = torch.where(in_ball, idx_top, first_idx)
            if k < nsample:
                idx = torch.cat([idx, idx[:, :, :1].expand(-1, -1, nsample - k)], dim=-1)
    return idx


def ball_query_and_group_nhwc(
    xyz: Tensor,
    new_xyz: Tensor,
    features: Tensor | None,
    *,
    radius: float,
    nsample: int,
    use_xyz: bool = True,
    normalize_xyz: bool = False,
) -> Tensor:
    """Ball query & group returning contiguous NHWC `(B, M, nsample, C_in)` directly without NCHW copy."""
    bsz = xyz.shape[0]
    m_cent = new_xyz.shape[1]
    idx = _ball_query_indices(xyz, new_xyz, radius=radius, nsample=nsample)

    flat_idx = idx.reshape(bsz, m_cent * nsample)
    gathered_xyz = torch.gather(xyz, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(
        bsz, m_cent, nsample, 3
    )
    rel_xyz = gathered_xyz - new_xyz.unsqueeze(2)
    if normalize_xyz and radius > 0:
        rel_xyz = rel_xyz / float(radius)

    is_ac = torch.is_autocast_enabled(xyz.device.type)
    ac_dt = torch.get_autocast_dtype(xyz.device.type) if is_ac else None
    if ac_dt is not None and rel_xyz.dtype != ac_dt:
        rel_xyz = rel_xyz.to(ac_dt)

    if features is not None:
        c_dim = features.shape[1]
        feat_t = features.transpose(1, 2).contiguous()  # (B, N, C)
        gathered_f = torch.gather(feat_t, 1, flat_idx.unsqueeze(-1).expand(-1, -1, c_dim)).view(
            bsz, m_cent, nsample, c_dim
        )
        if ac_dt is not None and gathered_f.dtype != ac_dt:
            gathered_f = gathered_f.to(ac_dt)
        return torch.cat([rel_xyz, gathered_f], dim=-1) if use_xyz else gathered_f
    return rel_xyz


def ball_query_and_group(
    xyz: Tensor,
    new_xyz: Tensor,
    features: Tensor | None,
    *,
    radius: float,
    nsample: int,
    use_xyz: bool = True,
    normalize_xyz: bool = False,
) -> Tensor:
    """Pure-PyTorch ball query & group working identically on CPU and CUDA.

    Args:
        xyz: `(B, N, 3)` source coordinates
        new_xyz: `(B, M, 3)` query centroids
        features: `(B, C, N)` optional source features
    Returns:
        grouped: `(B, (3 + C) or C, M, nsample)`
    """
    nhwc = ball_query_and_group_nhwc(
        xyz,
        new_xyz,
        features,
        radius=radius,
        nsample=nsample,
        use_xyz=use_xyz,
        normalize_xyz=normalize_xyz,
    )
    return nhwc.permute(0, 3, 1, 2).contiguous()


_COMPILED_PN2_MLP_CACHE: dict[
    tuple[
        tuple[int, ...],
        tuple[bool, ...],
        tuple[bool, ...],
        bool,
        bool,
        bool,
        torch.dtype | None,
        torch.dtype,
        torch.dtype,
    ],
    object,
] = {}


def _extract_1x1_mlp_spec(
    mlp: nn.Sequential,
) -> list[tuple[nn.Conv2d, nn.modules.batchnorm._BatchNorm | None]] | None:
    """Validate that `mlp` is a standard `(Conv2d(1x1) [+ BN2d] + ReLU)*` stack and extract layer pairs."""
    mods = list(mlp.children())
    pairs: list[tuple[nn.Conv2d, nn.modules.batchnorm._BatchNorm | None]] = []
    i = 0
    while i < len(mods):
        conv = mods[i]
        if (
            not isinstance(conv, nn.Conv2d)
            or conv.kernel_size != (1, 1)
            or conv.stride != (1, 1)
            or conv.padding != (0, 0)
            or conv.groups != 1
        ):
            return None
        i += 1
        bn: nn.modules.batchnorm._BatchNorm | None = None
        if i < len(mods) and isinstance(mods[i], nn.modules.batchnorm._BatchNorm):
            bn = mods[i]
            i += 1
        if i >= len(mods) or not isinstance(mods[i], nn.ReLU):
            return None
        i += 1
        pairs.append((conv, bn))
    return pairs if pairs else None


def _get_compiled_nhwc_mlp_fn(
    channels: tuple[int, ...],
    has_bn: tuple[bool, ...],
    has_bias: tuple[bool, ...],
    grad_enabled: bool,
    eff_training: bool,
    is_autocast: bool,
    autocast_dtype: torch.dtype | None,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
):
    key = (
        channels,
        has_bn,
        has_bias,
        grad_enabled,
        eff_training,
        is_autocast,
        autocast_dtype,
        x_dtype,
        w_dtype,
    )
    fn = _COMPILED_PN2_MLP_CACHE.get(key)
    if fn is not None:
        return fn

    n_layers = len(has_bn)
    train_flag = bool(eff_training)

    def _mlp_nhwc_amax(
        x_nhwc: Tensor,
        *flat_args,
    ) -> Tensor:
        h = x_nhwc
        pos = 0
        for idx in range(n_layers):
            w = flat_args[pos]
            pos += 1
            bias = flat_args[pos] if has_bias[idx] else None
            if has_bias[idx]:
                pos += 1
            h = F.linear(h, w.squeeze(-1).squeeze(-1), bias)
            is_last = idx == (n_layers - 1)
            if has_bn[idx]:
                gamma, beta, rm, rv, mom, eps = flat_args[pos : pos + 6]
                pos += 6
                h_nchw = F.relu(
                    F.batch_norm(
                        h.permute(0, 3, 1, 2),
                        rm,
                        rv,
                        gamma,
                        beta,
                        training=train_flag,
                        momentum=mom,
                        eps=eps,
                    )
                )
                if is_last:
                    return h_nchw.max(dim=3).values.contiguous()
                h = h_nchw.permute(0, 2, 3, 1)
            else:
                h = F.relu(h)
                if is_last:
                    return h.max(dim=2).values.transpose(1, 2).contiguous()
        return h.max(dim=2).values.transpose(1, 2).contiguous()

    # Give each distinct `(channels, bn, bias, grad, train, dtype)` key a unique `__code__` object
    # so `torch._dynamo` never shares a single 8-entry recompile budget across unrelated SA layers.
    import types as _types

    unique_name = f"_mlp_nhwc_amax_{len(_COMPILED_PN2_MLP_CACHE)}"
    _mlp_nhwc_amax = _types.FunctionType(
        _mlp_nhwc_amax.__code__.replace(co_name=unique_name),
        _mlp_nhwc_amax.__globals__,
        unique_name,
        _mlp_nhwc_amax.__defaults__,
        _mlp_nhwc_amax.__closure__,
    )
    compiled = torch.compile(_mlp_nhwc_amax, dynamic=True)
    _COMPILED_PN2_MLP_CACHE[key] = compiled
    return compiled


def run_pointnet_mlp_nhwc_amax(
    x_nhwc: Tensor,
    mlp: nn.Sequential,
    *,
    training: bool,
) -> Tensor:
    """Execute `(Conv2d(1x1) [+ BN2d] + ReLU)* + amax(K)` on NHWC `(B, M, K, C)` without altering `state_dict`."""
    from genre.kernels.geom import can_use_triton

    # Fast fused Triton BN+ReLU+MaxK path on CUDA when Triton is enabled and tensor is non-trivial
    if can_use_triton(x_nhwc):
        pairs = _extract_1x1_mlp_spec(mlp)
        if pairs is not None:
            bsz, m_dim, k_dim, _ = x_nhwc.shape
            elems_per_ch = bsz * m_dim * k_dim
            if elems_per_ch > 0:
                from genre.kernels._triton_pn2 import (
                    can_use_triton_pn2,
                    get_active_replay_buffer,
                    run_pointnet_mlp_pairs_triton,
                )

                use_triton_mlp = bool(
                    can_use_triton_pn2(x_nhwc, k_dim)
                    and (
                        get_active_replay_buffer() is not None
                        or not torch.is_grad_enabled()
                        or elems_per_ch >= 262144
                    )
                    and all(
                        bn is None or (bn.weight is not None and bn.bias is not None)
                        for _, bn in pairs
                    )
                )
                if use_triton_mlp:
                    return run_pointnet_mlp_pairs_triton(x_nhwc, pairs, training=training)

                eff_training = bool(training and elems_per_ch >= 4)
                channels = (int(pairs[0][0].in_channels),) + tuple(
                    int(conv.out_channels) for conv, _ in pairs
                )
                has_bn = tuple(bn is not None for _, bn in pairs)
                has_bias = tuple(conv.bias is not None for conv, _ in pairs)
                flat_args: list[object] = []
                for conv, bn in pairs:
                    flat_args.append(conv.weight)
                    if conv.bias is not None:
                        flat_args.append(conv.bias)
                    if bn is not None:
                        mom = 0.0 if bn.momentum is None else float(bn.momentum)
                        if (
                            eff_training
                            and bn.track_running_stats
                            and bn.num_batches_tracked is not None
                        ):
                            bn.num_batches_tracked.add_(1)
                            if bn.momentum is None:
                                mom = 1.0 / float(bn.num_batches_tracked.item())
                        flat_args.extend(
                            [
                                bn.weight,
                                bn.bias,
                                bn.running_mean,
                                bn.running_var,
                                mom,
                                float(bn.eps),
                            ]
                        )
                is_ac = torch.is_autocast_enabled(x_nhwc.device.type)
                ac_dt = torch.get_autocast_dtype(x_nhwc.device.type) if is_ac else None
                w_dt = pairs[0][0].weight.dtype
                fn = _get_compiled_nhwc_mlp_fn(
                    channels,
                    has_bn,
                    has_bias,
                    torch.is_grad_enabled(),
                    eff_training,
                    is_ac,
                    ac_dt,
                    x_nhwc.dtype,
                    w_dt,
                )
                return fn(x_nhwc.contiguous(), *flat_args)

    # Eager exact fallback (CPU, deterministic golden oracle, or `_USE_TRITON = False`)
    grouped = x_nhwc.permute(0, 3, 1, 2).contiguous()
    return mlp(grouped).amax(dim=3)


class PointNetSABlock(nn.Module):
    """Single-scale PointNet++ Set Abstraction supporting both local ball query and `npoint=None` GroupAll."""

    def __init__(
        self,
        *,
        npoint: int | None,
        radius: float | None,
        nsample: int | None,
        mlp: list[int],
        use_xyz: bool = True,
        normalize_xyz: bool = False,
        bn: bool = True,
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.radius = float(radius) if radius is not None else 1.0
        self.nsample = int(nsample) if nsample is not None else 1
        self.use_xyz = bool(use_xyz)
        self.normalize_xyz = bool(normalize_xyz)
        spec = list(mlp)
        if self.use_xyz:
            spec[0] += 3
        self.mlp = make_shared_mlp_2d(spec, bn=bn)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> tuple[Tensor, Tensor]:
        from genre.kernels._triton_pn2 import (
            can_use_triton_pn2,
            get_active_replay_buffer,
            run_pointnet_sa_grouped_triton,
        )

        xyz_c = xyz.contiguous()
        if self.npoint is None:
            # Global GroupAll (`new_xyz` = origin `(B, 1, 3)`)
            new_xyz = xyz_c.new_zeros((xyz_c.shape[0], 1, 3))
            rel_nhwc = xyz_c.unsqueeze(1)  # (B, 1, N, 3)
            if self.normalize_xyz and self.radius > 0:
                rel_nhwc = rel_nhwc / self.radius
            is_ac = torch.is_autocast_enabled(xyz_c.device.type)
            ac_dt = torch.get_autocast_dtype(xyz_c.device.type) if is_ac else None
            if ac_dt is not None and rel_nhwc.dtype != ac_dt:
                rel_nhwc = rel_nhwc.to(ac_dt)
            if features is not None:
                f_nhwc = features.transpose(1, 2).unsqueeze(1)  # (B, 1, N, C)
                if ac_dt is not None and f_nhwc.dtype != ac_dt:
                    f_nhwc = f_nhwc.to(ac_dt)
                grouped_nhwc = torch.cat([rel_nhwc, f_nhwc], dim=-1) if self.use_xyz else f_nhwc
            else:
                grouped_nhwc = rel_nhwc
            out = run_pointnet_mlp_nhwc_amax(grouped_nhwc, self.mlp, training=self.training)
            return new_xyz, out

        replay_buf = get_active_replay_buffer()
        if replay_buf is not None and replay_buf.mode == "replay":
            fps_idx = replay_buf.next_index()
        else:
            fps_idx = fps_batched_torch(xyz_c, self.npoint)
            if replay_buf is not None and replay_buf.mode == "record":
                replay_buf.record_index(fps_idx)
        new_xyz = torch.gather(xyz_c, 1, fps_idx.unsqueeze(-1).expand(-1, -1, 3)).contiguous()

        elems_sa = int(xyz_c.shape[0] * new_xyz.shape[1] * self.nsample)
        pairs = _extract_1x1_mlp_spec(self.mlp) if can_use_triton_pn2(xyz_c, self.nsample) else None
        if (
            pairs is not None
            and elems_sa > 0
            and (replay_buf is not None or not torch.is_grad_enabled() or elems_sa >= 262144)
            and all(
                bn is None or (bn.weight is not None and bn.bias is not None) for _, bn in pairs
            )
        ):
            if replay_buf is not None and replay_buf.mode == "replay":
                idx = replay_buf.next_index()
            else:
                idx = _ball_query_indices(xyz_c, new_xyz, radius=self.radius, nsample=self.nsample)
                if replay_buf is not None and replay_buf.mode == "record":
                    replay_buf.record_index(idx)
            out = run_pointnet_sa_grouped_triton(
                xyz_c,
                new_xyz,
                features,
                idx,
                pairs,
                radius=self.radius,
                use_xyz=self.use_xyz,
                normalize_xyz=self.normalize_xyz,
                training=self.training,
            )
            return new_xyz, out

        grouped_nhwc = ball_query_and_group_nhwc(
            xyz_c,
            new_xyz,
            features,
            radius=self.radius,
            nsample=self.nsample,
            use_xyz=self.use_xyz,
            normalize_xyz=self.normalize_xyz,
        )
        out = run_pointnet_mlp_nhwc_amax(grouped_nhwc, self.mlp, training=self.training)
        return new_xyz, out


class PointNetSAMSGBlock(nn.Module):
    """Multi-Scale Grouping (`PointnetSAModuleMSG`) block for GPNet & PointNet++ MSG backbones."""

    def __init__(
        self,
        *,
        npoint: int,
        radii: list[float],
        nsamples: list[int],
        mlps: list[list[int]],
        use_xyz: bool = True,
        bn: bool = True,
    ) -> None:
        super().__init__()
        self.npoint = int(npoint)
        self.radii = [float(r) for r in radii]
        self.nsamples = [int(s) for s in nsamples]
        self.use_xyz = bool(use_xyz)
        self.mlps = nn.ModuleList()
        for spec_in in mlps:
            spec = list(spec_in)
            if self.use_xyz:
                spec[0] += 3
            self.mlps.append(make_shared_mlp_2d(spec, bn=bn))

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> tuple[Tensor, Tensor]:
        xyz_c = xyz.contiguous()
        fps_idx = fps_batched_torch(xyz_c, self.npoint)
        new_xyz = torch.gather(xyz_c, 1, fps_idx.unsqueeze(-1).expand(-1, -1, 3)).contiguous()
        outs = []
        for rad, ns, mlp in zip(self.radii, self.nsamples, self.mlps, strict=True):
            grouped_nhwc = ball_query_and_group_nhwc(
                xyz_c, new_xyz, features, radius=rad, nsample=ns, use_xyz=self.use_xyz
            )
            outs.append(run_pointnet_mlp_nhwc_amax(grouped_nhwc, mlp, training=self.training))
        return new_xyz, torch.cat(outs, dim=1)


def three_nn_interpolate(unknown_xyz: Tensor, known_xyz: Tensor, known_feats: Tensor) -> Tensor:
    """Inverse-distance 3-NN feature interpolation from `known_xyz (B, M, 3)` to `unknown_xyz (B, N, 3)`."""
    bsz, n_unk, _ = unknown_xyz.shape
    m_kn = known_xyz.shape[1]
    c_dim = known_feats.shape[1]
    if m_kn == 1:
        return known_feats.expand(bsz, c_dim, n_unk)
    k = min(3, m_kn)
    with torch.autocast(device_type=unknown_xyz.device.type, enabled=False):
        d_top = None
        idx_top = None
        if unknown_xyz.is_cuda and k == 3:
            from genre.kernels.geom import knn3_3d_triton

            tri_3 = knn3_3d_triton(unknown_xyz, known_xyz)
            if tri_3 is not None:
                d_top = torch.sqrt(tri_3[0])
                idx_top = tri_3[1]
        if d_top is None or idx_top is None:
            dists = torch.cdist(
                unknown_xyz.float(), known_xyz.float(), compute_mode="donot_use_mm_for_euclid_dist"
            )  # (B, N, M)
            d_top, idx_top = torch.topk(dists, k=k, dim=-1, largest=False)
        inv_d = 1.0 / (d_top + 1e-8)
        weights = (inv_d / inv_d.sum(dim=-1, keepdim=True)).to(known_feats.dtype)  # (B, N, k)

    feat_t = known_feats.transpose(1, 2).contiguous()  # (B, M, C)
    flat_idx = idx_top.reshape(bsz, n_unk * k)
    gathered = torch.gather(feat_t, 1, flat_idx.unsqueeze(-1).expand(-1, -1, c_dim)).view(
        bsz, n_unk, k, c_dim
    )
    interp = (gathered * weights.unsqueeze(-1)).sum(dim=2)  # (B, N, C)
    return interp.transpose(1, 2).contiguous()


class PointNetFPBlock(nn.Module):
    """PointNet++ Feature Propagation layer (`PointnetFPModule`)."""

    def __init__(self, mlp: list[int], *, bn: bool = True) -> None:
        super().__init__()
        self.mlp = make_shared_mlp_2d(mlp, bn=bn)

    def forward(
        self,
        unknown_xyz: Tensor,
        known_xyz: Tensor,
        unknow_feats: Tensor | None,
        known_feats: Tensor,
    ) -> Tensor:
        interp = three_nn_interpolate(unknown_xyz, known_xyz, known_feats)
        new_feats = torch.cat([interp, unknow_feats], dim=1) if unknow_feats is not None else interp
        return self.mlp(new_feats.unsqueeze(-1)).squeeze(-1)


def _fg_centroid_xy_numba(
    pts: np.ndarray, r: np.ndarray, p: np.ndarray
) -> tuple[np.float32, np.float32]:
    """0.35 ms bit-exact FP32 XY centroid matching `(pts @ R.T + p)[:, :2].mean(axis=0)`."""
    r00, r01, r02 = r[0, 0], r[0, 1], r[0, 2]
    r10, r11, r12 = r[1, 0], r[1, 1], r[1, 2]
    p0, p1 = p[0], p[1]
    sx = np.float32(0.0)
    sy = np.float32(0.0)
    n = pts.shape[0]
    for i in range(n):
        x, y, z = pts[i, 0], pts[i, 1], pts[i, 2]
        sx = np.float32(sx + np.float32(x * r00 + y * r01 + z * r02 + p0))
        sy = np.float32(sy + np.float32(x * r10 + y * r11 + z * r12 + p1))
    nf = np.float32(n)
    return np.float32(sx / nf), np.float32(sy / nf)


def _fg_xy_bounds_numba(
    pts: np.ndarray, r: np.ndarray, p: np.ndarray
) -> tuple[np.float32, np.float32, np.float32, np.float32]:
    """0.35 ms exact XY min/max bounds of `pts @ R[:2, :].T + p[:2]` without GPU H2D copy."""
    r00, r01, r02 = r[0, 0], r[0, 1], r[0, 2]
    r10, r11, r12 = r[1, 0], r[1, 1], r[1, 2]
    p0, p1 = p[0], p[1]
    xmin = np.float32(3.4e38)
    xmax = np.float32(-3.4e38)
    ymin = np.float32(3.4e38)
    ymax = np.float32(-3.4e38)
    n = pts.shape[0]
    for i in range(n):
        x, y, z = pts[i, 0], pts[i, 1], pts[i, 2]
        tx = np.float32(x * r00 + y * r01 + z * r02 + p0)
        ty = np.float32(x * r10 + y * r11 + z * r12 + p1)
        xmin = min(xmin, tx)
        xmax = max(xmax, tx)
        ymin = min(ymin, ty)
        ymax = max(ymax, ty)
    return xmin, xmax, ymin, ymax


if _njit is not None:
    _fg_centroid_xy_numba = _njit(cache=True, nogil=True)(_fg_centroid_xy_numba)
    _fg_xy_bounds_numba = _njit(cache=True, nogil=True)(_fg_xy_bounds_numba)


def _mask_free_tsdf_anchor(
    poses_15d: np.ndarray | None,
    fallback_pts: np.ndarray,
) -> np.ndarray:
    """Mask-free 3D anchor from trimmed `[Q05, Q95]` candidate translations (or full scene cloud)."""
    fallback = (
        np.ascontiguousarray(fallback_pts[:4096], dtype=np.float32)
        if len(fallback_pts) > 0
        else np.zeros((0, 3), dtype=np.float32)
    )
    if poses_15d is None or len(poses_15d) == 0:
        return fallback
    centers = np.ascontiguousarray(poses_15d[:, 12:15], dtype=np.float32)
    centers = centers[np.isfinite(centers).all(axis=1)]
    if len(centers) == 0:
        return fallback
    if len(centers) >= 20:
        lo = np.percentile(centers, 5.0, axis=0)
        hi = np.percentile(centers, 95.0, axis=0)
        inlier = ((centers >= lo) & (centers <= hi)).all(axis=1)
        if int(inlier.sum()) >= 4:
            centers = centers[inlier]
    return np.ascontiguousarray(centers, dtype=np.float32)


def build_tabletop_tsdf_cubes(
    obs: FrameObservation,
    voxel_centers: Tensor,
    *,
    resolution: int = 40,
    tsdf_size: float = 0.30,
    table_height: float = 0.05,
    align_phi_deg: float = -90.0,
    device: torch.device,
    adaptive_tiling: bool = True,
    poses_15d: np.ndarray | None = None,
) -> tuple[Tensor, np.ndarray] | None:
    """Project single-view depth into adaptive tiled `(K, R, R, R)` (`K in {1, 2, 4}`) tabletop TSDF cubes.

    Preserves the native `tsdf_size / resolution` physical voxel scale (e.g. `0.0075 m` for `0.30 m / 40`)
    while covering wide tabletop clutter spans (`> 0.8 * tsdf_size`) along X and/or Y in one batched projection.
    On zero-mask frames (e.g. GraspClutter6D), anchors the cube using trimmed `poses_15d` translations
    (or full valid scene points) while still projecting full unmasked depth.
    Returns `(grids: float32[K, R, R, R], t_tsdf_cams: float32[K, 4, 4])` or `None` if no valid geometry exists.
    """
    fg_pts = obs.foreground_points()
    if len(fg_pts) == 0:
        fg_pts = _mask_free_tsdf_anchor(poses_15d, obs.scene_points())
        if len(fg_pts) == 0:
            return None

    size_f = float(tsdf_size)
    voxel_size = size_f / float(resolution)
    sdf_trunc = 4.0 * voxel_size

    table_trans = obs.table_from_cam.copy()
    fg_c = np.ascontiguousarray(fg_pts, dtype=np.float32)
    with torch.autocast(device_type=device.type, enabled=False):
        if _njit is not None:
            r_tab = np.ascontiguousarray(table_trans[:2, :3], dtype=np.float32)
            p_tab = np.ascontiguousarray(table_trans[:2, 3], dtype=np.float32)
            cx0, cy0 = _fg_centroid_xy_numba(fg_c, r_tab, p_tab)
            cent_xy_np = np.array([cx0, cy0], dtype=np.float32)
        else:
            fg_table_np = fg_c @ table_trans[:3, :3].T + table_trans[:3, 3]
            cent_xy_np = fg_table_np[:, :2].mean(axis=0).astype(np.float32)

        vec = table_trans[:2, 3] - cent_xy_np
        yaw = (
            float(np.radians(align_phi_deg) - np.arctan2(vec[1], vec[0]))
            if float(np.hypot(vec[0], vec[1])) > 1e-4
            else 0.0
        )
        cyaw, syaw = float(np.cos(yaw)), float(np.sin(yaw))
        rz = np.eye(4, dtype=np.float32)
        rz[0, 0], rz[0, 1] = cyaw, -syaw
        rz[1, 0], rz[1, 1] = syaw, cyaw
        t_neg = np.eye(4, dtype=np.float32)
        t_neg[0, 3], t_neg[1, 3] = -float(cent_xy_np[0]), -float(cent_xy_np[1])
        frame_trans = (rz @ t_neg @ table_trans).astype(np.float32)

        if _njit is not None:
            r_ft = np.ascontiguousarray(frame_trans[:2, :3], dtype=np.float32)
            p_ft = np.ascontiguousarray(frame_trans[:2, 3], dtype=np.float32)
            x_min_f, x_max_f, y_min_f, y_max_f = _fg_xy_bounds_numba(fg_c, r_ft, p_ft)
            x_min, x_max, y_min, y_max = (
                float(x_min_f),
                float(x_max_f),
                float(y_min_f),
                float(y_max_f),
            )
        else:
            fg_t = torch.from_numpy(fg_c).to(device)
            ft_t = torch.from_numpy(frame_trans).to(device)
            fg_frame = torch.matmul(fg_t, ft_t[:3, :3].transpose(0, 1)) + ft_t[:3, 3]
            xy_bounds = (
                torch.stack(
                    [
                        fg_frame[:, 0].min(),
                        fg_frame[:, 0].max(),
                        fg_frame[:, 1].min(),
                        fg_frame[:, 1].max(),
                    ]
                )
                .cpu()
                .tolist()
            )
            x_min, x_max, y_min, y_max = (float(v) for v in xy_bounds)
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        x_span = x_max - x_min
        y_span = y_max - y_min

        span_thresh = 0.8 * size_f  # 0.24 m for 0.30 m cube
        max_off = 0.4 * size_f  # 0.12 m for 0.30 m cube
        if adaptive_tiling and x_span > span_thresh:
            off_x = min(max_off, 0.25 * x_span)
            x_centers = (cx - off_x, cx + off_x)
        else:
            x_centers = (cx,)
        if adaptive_tiling and y_span > span_thresh:
            off_y = min(max_off, 0.25 * y_span)
            y_centers = (cy - off_y, cy + off_y)
        else:
            y_centers = (cy,)

        t_tsdf_list: list[np.ndarray] = []
        t_cam_list: list[np.ndarray] = []
        for xc in x_centers:
            for yc in y_centers:
                t_tc = frame_trans.copy()
                t_tc[0, 3] += float(size_f * 0.5 - xc)
                t_tc[1, 3] += float(size_f * 0.5 - yc)
                t_tc[2, 3] += float(table_height)
                t_tsdf_list.append(t_tc)
                t_cam_list.append(np.linalg.inv(t_tc).astype(np.float32))

        k_cubes = len(t_tsdf_list)
        t_tsdf_cams = np.stack(t_tsdf_list, axis=0).astype(np.float32)  # (K, 4, 4)
        t_cam_tsdfs = np.stack(t_cam_list, axis=0).astype(np.float32)  # (K, 4, 4)

        raw_d = obs.depth
        # Ship compact uint16/int32 depth to GPU and divide by tensor scalar for exact IEEE-754 FP32 division
        factor_t = torch.tensor(float(obs.factor_depth), dtype=torch.float32, device=device)
        if raw_d.dtype == np.uint16:
            depth_m = torch.div(
                torch.from_numpy(np.ascontiguousarray(raw_d)).to(device, dtype=torch.float32),
                factor_t,
            )
        else:
            depth_m = torch.div(
                torch.from_numpy(np.ascontiguousarray(raw_d, dtype=np.float32)).to(device), factor_t
            )
        intr = torch.from_numpy(obs.intrinsic.astype(np.float32)).to(device)
        t_ct = torch.from_numpy(t_cam_tsdfs).to(device)  # (K, 4, 4)

        h, w = depth_m.shape
        v_cam = torch.matmul(
            voxel_centers.float().unsqueeze(0), t_ct[:, :3, :3].transpose(1, 2)
        ) + t_ct[:, :3, 3].unsqueeze(1)  # (K, V, 3)
        vx, vy, vz = v_cam[:, :, 0], v_cam[:, :, 1], v_cam[:, :, 2]
        inv_z = 1.0 / vz.clamp(min=1e-4)
        u = torch.round(vx * intr[0, 0] * inv_z + intr[0, 2]).long()
        v = torch.round(vy * intr[1, 1] * inv_z + intr[1, 2]).long()
        in_b = (vz > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        flat = v.clamp(0, h - 1) * w + u.clamp(0, w - 1)
        d_obs = depth_m.reshape(-1)[flat]
        sdf = d_obs - vz
        valid = in_b & (d_obs > 0.05) & (d_obs < 2.0) & (sdf.abs() < 0.98 * sdf_trunc)
        tsdf = torch.clamp(sdf / sdf_trunc, -1.0, 1.0)
        grids = torch.where(valid, (tsdf + 1.0) * 0.5, torch.zeros_like(tsdf))
        return grids.view(k_cubes, resolution, resolution, resolution), t_tsdf_cams


def rotmat_to_quat_xyzw_torch(rots: Tensor) -> Tensor:
    """Exact Shepperd 4-branch `SO(3) -> unit quaternion (x, y, z, w)` on GPU/CPU in FP64 -> FP32."""
    with torch.autocast(device_type=rots.device.type, enabled=False):
        r = rots.to(torch.float64)
        r00, r01, r02 = r[:, 0, 0], r[:, 0, 1], r[:, 0, 2]
        r10, r11, r12 = r[:, 1, 0], r[:, 1, 1], r[:, 1, 2]
        r20, r21, r22 = r[:, 2, 0], r[:, 2, 1], r[:, 2, 2]

        tr = r00 + r11 + r22
        c0 = tr > 0.0
        c1 = (~c0) & (r00 >= r11) & (r00 >= r22)
        c2 = (~c0) & (~c1) & (r11 >= r22)

        s0 = 2.0 * torch.sqrt((1.0 + tr).clamp_min(1e-12))
        q0 = torch.stack([(r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0, 0.25 * s0], dim=-1)

        s1 = 2.0 * torch.sqrt((1.0 + r00 - r11 - r22).clamp_min(1e-12))
        q1 = torch.stack([0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1, (r21 - r12) / s1], dim=-1)

        s2 = 2.0 * torch.sqrt((1.0 + r11 - r00 - r22).clamp_min(1e-12))
        q2 = torch.stack([(r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2, (r02 - r20) / s2], dim=-1)

        s3 = 2.0 * torch.sqrt((1.0 + r22 - r00 - r11).clamp_min(1e-12))
        q3 = torch.stack([(r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3, (r10 - r01) / s3], dim=-1)

        q = torch.where(
            c0.unsqueeze(-1),
            q0,
            torch.where(c1.unsqueeze(-1), q1, torch.where(c2.unsqueeze(-1), q2, q3)),
        )
        q = F.normalize(q, dim=-1)
        return q.to(torch.float32)


def _orthonormalize_rotations_torch(rots: Tensor) -> Tensor:
    """Fast GPU/CPU `SO(3)` projection matching `orthonormalize_rotations` (det=+1) in FP64."""
    r = rots.to(torch.float64)
    eye = torch.eye(3, dtype=torch.float64, device=r.device).unsqueeze(0)
    gram = torch.matmul(r.transpose(1, 2), r)
    max_err = (gram - eye).abs().amax(dim=(1, 2))
    dets = torch.linalg.det(r)
    needs_svd = (max_err > 1e-3) | (dets <= 0.0)
    if not bool(needs_svd.any().item()):
        # Quadratic-convergence Newton-Schulz polish (`1e-4 -> 1e-8 -> 1e-15`) for near-orthonormal inputs
        r = 0.5 * torch.matmul(r, 3.0 * eye - gram)
        gram2 = torch.matmul(r.transpose(1, 2), r)
        return 0.5 * torch.matmul(r, 3.0 * eye - gram2)
    u, _, vh = torch.linalg.svd(r)
    r_svd = torch.matmul(u, vh)
    neg = torch.linalg.det(r_svd) < 0.0
    if bool(neg.any().item()):
        u_fix = u.clone()
        u_fix[neg, :, -1] *= -1.0
        r_svd = torch.matmul(u_fix, vh)
    return r_svd


def graspnet_poses_to_tsdf_torch(
    poses_15d: np.ndarray,
    t_tsdf_cams: np.ndarray,
    *,
    basis_to_graspnet: np.ndarray,
    tip_offset_m: float,
    tsdf_size: float,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """GPU-native replacement for CPU `graspnet_poses_to_se3` + `np.matmul` + nearest-cube selection.

    Returns `(poses_t[N,15], best_k[N], pos_tsdf[N,3], rots_tsdf[N,3,3], pos_norm[N,3], t_tc_all[K,4,4])`
    computed in exact FP64 for pose geometry and returned as FP32/int64 on `device`.
    """
    with torch.autocast(device_type=device.type, enabled=False):
        poses_t = torch.from_numpy(np.ascontiguousarray(poses_15d, dtype=np.float32)).to(device)
        n = int(poses_t.shape[0])
        basis_t_64 = torch.from_numpy(
            np.ascontiguousarray(basis_to_graspnet.T, dtype=np.float64)
        ).to(device)
        t_tc_64 = torch.from_numpy(np.ascontiguousarray(t_tsdf_cams, dtype=np.float64)).to(
            device
        )  # (K, 4, 4)

        r_gn = _orthonormalize_rotations_torch(poses_t[:, 3:12].reshape(n, 3, 3))
        t_gn = poses_t[:, 12:15].to(torch.float64)
        depths = poses_t[:, 2:3].to(torch.float64)
        # Match `graspnet_poses_to_se3`: `R_src = R_gn @ basis.T`, `t_src = t_gn - (tip_offset - depth) * R_gn[:, :, 0]`
        r_cam = torch.matmul(r_gn, basis_t_64).to(torch.float32).to(torch.float64)
        t_cam = (
            (t_gn - (float(tip_offset_m) - depths) * r_gn[:, :, 0])
            .to(torch.float32)
            .to(torch.float64)
        )

        # (K, 1, 3, 3) @ (1, N, 3, 3) -> (K, N, 3, 3) and translation (K, N, 3)
        r_tc = t_tc_64[:, :3, :3]  # (K, 3, 3)
        p_tc = t_tc_64[:, :3, 3]  # (K, 3)
        rots_all = torch.matmul(r_tc.unsqueeze(1), r_cam.unsqueeze(0))  # (K, N, 3, 3)
        pos_all = torch.matmul(t_cam.unsqueeze(0), r_tc.transpose(1, 2)) + p_tc.unsqueeze(
            1
        )  # (K, N, 3)

        pos_norm_all = (pos_all / float(tsdf_size)) - 0.5  # (K, N, 3)
        best_k = pos_norm_all.abs().amax(dim=2).argmin(dim=0)  # (N,)
        idx_n = torch.arange(n, device=device, dtype=torch.long)

        pos_tsdf = pos_all[best_k, idx_n].to(torch.float32)
        rots_tsdf = rots_all[best_k, idx_n].to(torch.float32)
        pos_norm = pos_norm_all[best_k, idx_n].to(torch.float32)
        return poses_t, best_k, pos_tsdf, rots_tsdf, pos_norm, t_tc_64.to(torch.float32)


def graspnet_poses_to_franka_torch(
    poses_15d: np.ndarray,
    *,
    tip_offset_m: float = 0.10527,
    closing_axis: str = "x",
    device: torch.device,
) -> Tensor:
    """GPU-native exact replacement for CPU `graspnet_poses_to_franka` (zero CPU SVD)."""
    from genre.core.pose import R_FRANKA_TO_GRASPNET, R_Z_APPROACH_Y_CLOSING_TO_GRASPNET

    n = int(len(poses_15d))
    if n == 0:
        return torch.zeros((0, 4, 4), dtype=torch.float32, device=device)
    basis = (
        R_FRANKA_TO_GRASPNET if closing_axis.lower() == "x" else R_Z_APPROACH_Y_CLOSING_TO_GRASPNET
    )
    with torch.autocast(device_type=device.type, enabled=False):
        poses_t = torch.from_numpy(np.ascontiguousarray(poses_15d, dtype=np.float32)).to(device)
        basis_t_64 = torch.from_numpy(np.ascontiguousarray(basis.T, dtype=np.float64)).to(device)
        r_gn = _orthonormalize_rotations_torch(poses_t[:, 3:12].reshape(n, 3, 3))
        t_gn = poses_t[:, 12:15].to(torch.float64)
        depths = poses_t[:, 2:3].to(torch.float64)
        r_src = torch.matmul(r_gn, basis_t_64).to(torch.float32)
        t_src = (t_gn - (float(tip_offset_m) - depths) * r_gn[:, :, 0]).to(torch.float32)
        mats = torch.zeros((n, 4, 4), dtype=torch.float32, device=device)
        mats[:, :3, :3] = r_src
        mats[:, :3, 3] = t_src
        mats[:, 3, 3] = 1.0
        return mats


def build_tabletop_tsdf_grid(
    obs: FrameObservation,
    voxel_centers: Tensor,
    *,
    resolution: int = 40,
    tsdf_size: float = 0.30,
    table_height: float = 0.05,
    align_phi_deg: float = -90.0,
    device: torch.device,
    poses_15d: np.ndarray | None = None,
) -> tuple[Tensor, np.ndarray] | None:
    """Backward-compatible single-cube `(1, R, R, R)` tabletop TSDF builder returning `(grid, T_tsdf_cam)`."""
    res = build_tabletop_tsdf_cubes(
        obs,
        voxel_centers,
        resolution=resolution,
        tsdf_size=tsdf_size,
        table_height=table_height,
        align_phi_deg=align_phi_deg,
        device=device,
        adaptive_tiling=False,
        poses_15d=poses_15d,
    )
    if res is None:
        return None
    grids, t_tsdf_cams = res
    return grids, t_tsdf_cams[0]
