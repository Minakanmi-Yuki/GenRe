"""VN-EdgeGraspNet SE(3)-equivariant Vector-Neuron graph scorer (ICRA 2023).

References:
    - Huang, Wang, Walters, Platt, "Edge Grasp Network: A Graph-Based SE(3)-invariant
      Approach to Grasp Detection", ICRA 2023.
    - Deng et al., "Vector Neurons: A General Framework for SO(3)-Equivariant Networks", ICCV 2021.
    Official repo: https://github.com/HaojieH/Edge-Grasp-Network (`Edge-Grasp-Network`)
    Local official weights: `checkpoints/vn_edge_grasp/*-ckpt-105.pt`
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
from genre.datasets.obs import FrameObservation
from genre.kernels.runtime import get_cuda_device_caps
from genre.kernels.vn import (
    build_ball_rev_csr_meta,
    can_use_triton_vn,
    vn_ball_max_pool_csr_3c,
    vn_dot_maxpool_gather_3c,
    vn_edge_conv_maxpool_3c,
    vn_edge_conv_maxpool_pos_3c,
    vn_edge_leaky_relu_3c,
    vn_leaky_relu_3c,
    vn_leaky_relu_packed_3c,
    vn_lrelu_add_ball_csr_3c,
    vn_lrelu_add_ball_csr_packed_3c,
)
from genre.models._compat import ensure_pyg_shim
from genre.models.base import TorchScorer, register_scorer
from genre.models.graph.edge_grasp import (
    build_ball_knn_table,
    prepare_edge_grasp_candidates,
    prepare_edge_grasp_scene,
)
from genre.models.heads import ScorerHeadBundle

_USE_TRITON_VN: bool = True
_CsrMeta = tuple[bool, Tensor, Tensor]
_PackMeta = tuple[int, bool, Tensor | None, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class _VNEdgeGraspConfig:
    ckpt_step: int = 105
    voxel_size: float = 0.0045
    ball_radius: float = 0.05
    max_neighbors: int = 128
    dropout: float = 0.1
    batch_size: int = 256


_VN_EG_PARAM_KEYS = frozenset(_VNEdgeGraspConfig.__dataclass_fields__)


def _parse_vn_eg_config(params: dict[str, Any]) -> _VNEdgeGraspConfig:
    unknown = sorted(set(params) - _VN_EG_PARAM_KEYS)
    if unknown:
        raise TypeError(f"VNEdgeGraspScorer got unexpected keyword argument(s): {unknown}")
    return _VNEdgeGraspConfig(**params)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def _vn_linear_leaky_relu_3c(mod: nn.Module, x_3c: Tensor) -> Tensor:
    """Exact `VNLinearLeakyReLU` in contiguous `(..., 3, C)` layout with fused `[W_f; W_d]` GEMM."""
    w_f = mod.map_to_feat.weight
    w_d = mod.map_to_dir.weight
    if (not mod.ubn) and int(w_f.shape[0]) == int(w_d.shape[0]) and can_use_triton_vn(x_3c):
        pd = F.linear(x_3c, torch.cat((w_f, w_d), dim=0))
        return vn_leaky_relu_packed_3c(pd, float(mod.negative_slope))
    p = F.linear(x_3c, w_f)
    if mod.ubn:
        p = mod.bn(p.transpose(-1, -2)).transpose(-1, -2)
    d = F.linear(x_3c, w_d)
    if d.shape[-1] == 1 and p.shape[-1] != 1:
        d = d.expand_as(p)
    return vn_leaky_relu_3c(p, d, float(mod.negative_slope))


def _vn_leaky_relu_mod_3c(mod: nn.Module, x_3c: Tensor) -> Tensor:
    d = F.linear(x_3c, mod.map_to_dir.weight)
    if d.shape[-1] == 1 and x_3c.shape[-1] != 1:
        d = d.expand_as(x_3c)
    return vn_leaky_relu_3c(x_3c, d, float(mod.negative_slope))


def _prepare_ball_pack_meta(ball_batch: Tensor, n_balls: int) -> _PackMeta:
    """Precompute ball packing indices once per frame for reuse across VNMaxPool layers."""
    dev = ball_batch.device
    batch_l = ball_batch.long()
    n_nodes = int(batch_l.shape[0])
    counts = torch.bincount(batch_l, minlength=n_balls)
    k_max = int(counts.max().item())
    is_sorted = bool((batch_l[1:] >= batch_l[:-1]).all().item()) if n_nodes > 1 else True
    if is_sorted:
        perm: Tensor | None = None
        orig_idx = torch.arange(n_nodes, device=dev, dtype=torch.long)
        b_s = batch_l
    else:
        perm = torch.argsort(batch_l, stable=True)
        orig_idx = perm
        b_s = batch_l[perm]
    offsets = torch.cumsum(counts, dim=0) - counts
    local_pos = torch.arange(n_nodes, device=dev, dtype=torch.long) - offsets[b_s]
    orig_pad = torch.zeros((n_balls, k_max), dtype=torch.long, device=dev)
    orig_pad[b_s, local_pos] = orig_idx
    return k_max, is_sorted, perm, b_s, local_pos, orig_pad


def _prepare_ball_csr_meta(ball_batch: Tensor, n_balls: int) -> _CsrMeta:
    """Compute `(is_sorted, offsets, counts)` once per frame for CSR ball ops."""
    batch_l = ball_batch.long()
    n_nodes = int(batch_l.shape[0])
    counts = torch.bincount(batch_l, minlength=n_balls)
    is_sorted = bool((batch_l[1:] >= batch_l[:-1]).all().item()) if n_nodes > 1 else True
    offsets = torch.cumsum(counts, dim=0) - counts
    return is_sorted, offsets, counts


def _vn_ball_max_pool_3c(
    x_3c: Tensor,
    map_to_dir: nn.Module,
    ball_batch: Tensor,
    n_balls: int,
    *,
    pack_meta: _PackMeta | None = None,
    csr_meta: _CsrMeta | None = None,
) -> Tensor:
    """Exact VNMaxPool over `(N_nodes, 3, C)` grouped by `ball_batch` -> `(n_balls, 3, C)`."""
    with torch.no_grad():
        d_3c = F.linear(x_3c, map_to_dir.map_to_feat.weight)
    if csr_meta is not None and csr_meta[0] and can_use_triton_vn(x_3c):
        _, offsets, counts = csr_meta
        return vn_ball_max_pool_csr_3c(x_3c, d_3c, offsets, counts, n_balls)

    with torch.no_grad():
        dot = (x_3c * d_3c).sum(dim=1)
        c_dim = int(dot.shape[1])
        if pack_meta is None:
            pack_meta = _prepare_ball_pack_meta(ball_batch, n_balls)
        k_max, is_sorted, perm, b_s, local_pos, orig_pad = pack_meta
        dot_s = dot if is_sorted else dot[perm]
        dot_pad = dot.new_full((n_balls, k_max, c_dim), float("-inf"))
        dot_pad[b_s, local_pos] = dot_s
        best_loc = (k_max - 1) - dot_pad.flip(1).argmax(dim=1)
        best_node = torch.gather(
            orig_pad.unsqueeze(-1).expand(-1, -1, c_dim), 1, best_loc.unsqueeze(1)
        ).squeeze(1)
    return torch.gather(x_3c, 0, best_node.unsqueeze(1).expand(-1, 3, -1))


def _can_use_vn_edge_maxpool(
    x_in: Tensor,
    *,
    aggr: str,
    w_dir: Tensor | None,
    k_dim: int,
    c_out: int,
) -> bool:
    return (
        aggr == "max"
        and w_dir is not None
        and can_use_triton_vn(x_in)
        and 1 <= k_dim <= 16
        and c_out in (16, 32, 64, 128)
    )


def _compute_split_edge_terms(
    x_in: Tensor,
    pos_3c: Tensor,
    *,
    w_x: Tensor,
    w_p: Tensor,
    w_r1: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(device_type=x_in.device.type, enabled=False):
        pos_f = pos_3c.float()
        w_pf = w_p.float()
        w_r1f = w_r1.float()
        dst_e = F.linear(pos_f, w_pf)
        src_e = F.linear(x_in.float(), w_x.float()) + dst_e
        dst_d = F.linear(pos_f, torch.matmul(w_r1f, w_pf))
        src_d = F.linear(src_e, w_r1f)
    return src_e, dst_e, src_d, dst_d


def _aggregate_edge_chunk(
    e_out: Tensor,
    *,
    aggr: str,
    w_dir: Tensor | None,
    nb_v: Tensor | None,
) -> Tensor:
    if aggr == "max":
        assert w_dir is not None
        with torch.no_grad():
            d_pool = F.linear(e_out, w_dir)
        return vn_dot_maxpool_gather_3c(e_out, d_pool, nb_v)
    if nb_v is not None:
        vm = nb_v.unsqueeze(-1).unsqueeze(-1).to(e_out.dtype)
        return (e_out * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
    return e_out.mean(dim=1)


@dataclass(frozen=True)
class _VNConvContext:
    balls: Tensor
    pos_3c: Tensor
    pos_2d_f: Tensor
    nb_idx: Tensor
    nb_valid: Tensor | None
    use_edge_split: bool
    node_chunk: int
    rev_meta: dict[str, object] | None


@dataclass(frozen=True)
class _VNLayerWeights:
    w1: Tensor
    w_r1: Tensor
    neg_s1: float
    w2: Tensor
    w_dir: Tensor | None
    aggr: str


def _run_vn_conv_chunked(
    x_in: Tensor,
    ctx: _VNConvContext,
    weights: _VNLayerWeights,
    *,
    split_terms: tuple[Tensor, Tensor, Tensor, Tensor] | None,
    act_dtype: torch.dtype,
) -> Tensor:
    n_nodes = int(x_in.shape[0])
    out_parts: list[Tensor] = []
    for st in range(0, n_nodes, ctx.node_chunk):
        ed = min(n_nodes, st + ctx.node_chunk)
        nb_c = ctx.nb_idx[st:ed]
        if split_terms is not None:
            src_e, dst_e, src_d, dst_d = split_terms
            e_act = vn_edge_leaky_relu_3c(
                src_e, dst_e[st:ed], src_d, dst_d[st:ed], nb_c, weights.neg_s1, out_dtype=act_dtype
            )
        else:
            rel = ctx.pos_3c[nb_c] - ctx.pos_3c[st:ed].unsqueeze(1)
            e_in = F.linear(torch.cat((x_in[nb_c], rel.to(x_in.dtype)), dim=-1), weights.w1)
            d_in = F.linear(e_in, weights.w_r1)
            if d_in.shape[-1] == 1 and e_in.shape[-1] != 1:
                d_in = d_in.expand_as(e_in)
            e_act = vn_leaky_relu_3c(e_in, d_in, weights.neg_s1)
        e_out = F.linear(e_act, weights.w2)
        nb_v = None if ctx.nb_valid is None else ctx.nb_valid[st:ed]
        out_parts.append(
            _aggregate_edge_chunk(e_out, aggr=weights.aggr, w_dir=weights.w_dir, nb_v=nb_v)
        )
    return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)


def _run_vn_conv_layer(
    conv_mod: nn.Module,
    post_relu: nn.Module,
    x_in: Tensor,
    ctx: _VNConvContext,
) -> Tensor:
    aggr = conv_mod.aggr
    weights = _VNLayerWeights(
        w1=conv_mod.vn_linear_1.map_to_feat.weight,
        w_r1=conv_mod.relu_1.map_to_dir.weight,
        neg_s1=float(conv_mod.relu_1.negative_slope),
        w2=conv_mod.vn_linear_2.map_to_feat.weight,
        w_dir=conv_mod.map_to_dir.map_to_feat.weight if aggr == "max" else None,
        aggr=aggr,
    )
    c_out = int(weights.w1.shape[0])
    k_dim = int(ctx.nb_idx.shape[1])
    is_ac = torch.is_autocast_enabled(x_in.device.type)
    act_dtype = torch.get_autocast_dtype(x_in.device.type) if is_ac else x_in.dtype

    split_terms: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
    if ctx.use_edge_split:
        c_in = int(x_in.shape[-1])
        w_x, w_p = weights.w1[:, :c_in], weights.w1[:, c_in:]
        can_max = _can_use_vn_edge_maxpool(
            x_in, aggr=weights.aggr, w_dir=weights.w_dir, k_dim=k_dim, c_out=c_out
        )
        can_pos = (
            can_max
            and not ctx.balls.requires_grad
            and (
                not torch.is_grad_enabled()
                or (act_dtype != torch.float32 and ctx.rev_meta is not None)
            )
        )
        if can_pos:
            assert weights.w_dir is not None
            se = F.linear(x_in, w_x)
            sd = F.linear(se, weights.w_r1)
            with torch.autocast(device_type=x_in.device.type, enabled=False):
                wp_f = w_p.float().reshape(-1)
                wdp_f = torch.matmul(weights.w_r1.float(), wp_f)
            node_h = vn_edge_conv_maxpool_pos_3c(
                se,
                sd,
                ctx.pos_2d_f,
                wp_f,
                wdp_f,
                weights.w2,
                weights.w_dir,
                ctx.nb_idx,
                ctx.nb_valid,
                weights.neg_s1,
                out_dtype=act_dtype,
                rev_meta=ctx.rev_meta,
            )
            return _vn_leaky_relu_mod_3c(post_relu, node_h)

        split_terms = _compute_split_edge_terms(
            x_in, ctx.pos_3c, w_x=w_x, w_p=w_p, w_r1=weights.w_r1
        )
        if can_max:
            assert weights.w_dir is not None
            src_e, dst_e, src_d, dst_d = split_terms
            node_h = vn_edge_conv_maxpool_3c(
                src_e,
                dst_e,
                src_d,
                dst_d,
                weights.w2,
                weights.w_dir,
                ctx.nb_idx,
                ctx.nb_valid,
                weights.neg_s1,
                out_dtype=act_dtype,
                rev_meta=ctx.rev_meta,
            )
            return _vn_leaky_relu_mod_3c(post_relu, node_h)

    node_h = _run_vn_conv_chunked(x_in, ctx, weights, split_terms=split_terms, act_dtype=act_dtype)
    return _vn_leaky_relu_mod_3c(post_relu, node_h)


def _build_vn_rev_meta(
    nb_idx: Tensor,
    nb_valid: Tensor | None,
    csr_meta: _CsrMeta | None,
    balls: Tensor,
) -> dict[str, object] | None:
    if not (torch.is_grad_enabled() and csr_meta is not None and csr_meta[0]):
        return None
    if not can_use_triton_vn(balls):
        return None
    caps = get_cuda_device_caps(balls.device)
    max_chunk = 8192 if (caps is not None and caps.total_memory >= 15 * (1024**3)) else 4096
    return build_ball_rev_csr_meta(nb_idx, nb_valid, csr_meta[2], max_chunk_nodes=max_chunk)


def _forward_local_emd_vn_3c(
    local_emd_model: nn.Module,
    balls: Tensor,
    ball_normals: Tensor,
    ball_batch: Tensor,
    *,
    use_edge_split: bool = True,
    csr_meta: _CsrMeta | None = None,
    ball_k_max: int | None = None,
    ball_min_cnt: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact fast `PointNetSimpleVn` in `(N, 3, C)` layout with W_x/W_p split & Triton VNReLU."""
    pos_3c = balls.unsqueeze(-1).contiguous()
    nrm_3c = ball_normals.unsqueeze(-1).contiguous()
    h = torch.cat((pos_3c, nrm_3c), dim=-1) if local_emd_model.train_with_normal else pos_3c
    nb_idx, nb_valid = build_ball_knn_table(
        balls,
        ball_batch,
        k=int(local_emd_model.k),
        counts=(None if csr_meta is None else csr_meta[2]),
        offsets=(None if csr_meta is None else csr_meta[1]),
        c_max=ball_k_max,
        min_cnt=ball_min_cnt,
        is_sorted=(None if csr_meta is None else csr_meta[0]),
    )
    ctx = _VNConvContext(
        balls=balls,
        pos_3c=pos_3c,
        pos_2d_f=balls.float().contiguous(),
        nb_idx=nb_idx,
        nb_valid=nb_valid,
        use_edge_split=use_edge_split,
        node_chunk=32768 if use_edge_split else 16384,
        rev_meta=_build_vn_rev_meta(nb_idx, nb_valid, csr_meta, balls),
    )
    h1 = _run_vn_conv_layer(local_emd_model.conv1, local_emd_model.relu1, h, ctx)
    h2 = _run_vn_conv_layer(local_emd_model.conv2, local_emd_model.relu2, h1, ctx)
    h3 = _run_vn_conv_layer(local_emd_model.conv3, local_emd_model.relu3, h2, ctx)
    return h1, h2, h3


def _global_vn4_fused(
    model: nn.Module,
    pos_emd_3c: Tensor,
    g: Tensor,
    *,
    radius_p_batch: Tensor,
    use_csr: bool,
    csr_meta: _CsrMeta | None,
) -> tuple[Tensor, int, int]:
    vn4 = model.vn4
    c_x = int(pos_emd_3c.shape[-1])
    w_f, w_d = vn4.map_to_feat.weight, vn4.map_to_dir.weight
    c_mid, c_out5 = int(w_f.shape[0]), int(model.vn5.map_to_feat.weight.shape[0])
    can_pad4 = (
        use_csr
        and not model.ubn
        and not vn4.ubn
        and model.aggr != "mean"
        and int(w_d.shape[0]) == c_mid
    )
    pad4 = (8 - (c_mid % 8)) % 8 if can_pad4 else 0
    can_pad5 = pad4 > 0 or (
        use_csr and not model.ubn and model.aggr != "mean" and (c_out5 % 8) != 0
    )
    pad5 = (8 - (c_out5 % 8)) % 8 if can_pad5 else 0

    w_fx, w_fg = w_f[:, :c_x], w_f[:, c_x:]
    w_dx, w_dg = w_d[:, :c_x], w_d[:, c_x:]
    if pad4 > 0:
        w_fx = F.pad(w_fx, (0, 0, 0, pad4))
        w_fg = F.pad(w_fg, (0, 0, 0, pad4))
        w_dx = F.pad(w_dx, (0, 0, 0, pad4))
        w_dg = F.pad(w_dg, (0, 0, 0, pad4))

    if use_csr and not vn4.ubn and csr_meta is not None and int(w_d.shape[0]) == c_mid:
        pdx = F.linear(pos_emd_3c, torch.cat((w_fx, w_dx), dim=0))
        pdg = F.linear(g, torch.cat((w_fg, w_dg), dim=0))
        out = vn_lrelu_add_ball_csr_packed_3c(
            pdx, pdg, csr_meta[1], csr_meta[2], float(vn4.negative_slope)
        )
        return out, pad4, pad5

    px, pg = F.linear(pos_emd_3c, w_fx), F.linear(g, w_fg)
    dx, dg = F.linear(pos_emd_3c, w_dx), F.linear(g, w_dg)
    if use_csr and not vn4.ubn and csr_meta is not None:
        out = vn_lrelu_add_ball_csr_3c(
            px, pg, dx, dg, csr_meta[1], csr_meta[2], float(vn4.negative_slope)
        )
        return out, pad4, pad5

    p_full = px + pg[radius_p_batch]
    if vn4.ubn:
        p_full = vn4.bn(p_full.transpose(-1, -2)).transpose(-1, -2)
    d_full = dx + dg[radius_p_batch]
    if d_full.shape[-1] == 1 and p_full.shape[-1] != 1:
        d_full = d_full.expand_as(p_full)
    return vn_leaky_relu_3c(p_full, d_full, float(vn4.negative_slope)), pad4, pad5


def _forward_global_emd_vn_3c(
    model: nn.Module,
    pos_emd_3c: Tensor,
    radius_p_batch: Tensor,
    n_balls: int,
    *,
    csr_meta: _CsrMeta | None = None,
) -> Tensor:
    """Exact `GlobalEmdModelVn.forward` in `(N, 3, C)` layout with CSR max-pool."""
    from torch_scatter import scatter

    if csr_meta is None and n_balls > 0:
        csr_meta = _prepare_ball_csr_meta(radius_p_batch, n_balls)
    use_csr = bool(csr_meta is not None and csr_meta[0] and can_use_triton_vn(pos_emd_3c))
    pack_meta = (
        None
        if (model.aggr == "mean" or use_csr)
        else _prepare_ball_pack_meta(radius_p_batch, n_balls)
    )

    g = _vn_linear_leaky_relu_3c(model.vn1, pos_emd_3c)
    g = _vn_linear_leaky_relu_3c(model.vn2, g)
    g = F.linear(g, model.vn3.map_to_feat.weight)
    if model.aggr == "mean":
        g = scatter(g, radius_p_batch, dim=0, reduce="mean")
    else:
        g = _vn_ball_max_pool_3c(
            g, model.map_to_dir_1, radius_p_batch, n_balls, pack_meta=pack_meta, csr_meta=csr_meta
        )
    if model.ubn:
        g = model.bn3(g.transpose(1, 2)).transpose(1, 2)
    g = _vn_leaky_relu_mod_3c(model.relu3, g)

    g, pad4, pad5 = _global_vn4_fused(
        model, pos_emd_3c, g, radius_p_batch=radius_p_batch, use_csr=use_csr, csr_meta=csr_meta
    )
    w5 = model.vn5.map_to_feat.weight
    c_out5 = int(w5.shape[0])
    if pad4 > 0 or pad5 > 0:
        g = F.linear(g, F.pad(w5, (0, pad4, 0, pad5)))
        with torch.no_grad():
            wd2 = model.map_to_dir_2.map_to_feat.weight
            wd2_p = F.pad(wd2, (0, pad5, 0, pad5)) if pad5 > 0 else wd2
            d_3c = F.linear(g, wd2_p)
        assert csr_meta is not None
        g = vn_ball_max_pool_csr_3c(g, d_3c, csr_meta[1], csr_meta[2], n_balls)
        if pad5 > 0:
            g = g[:, :, :c_out5].contiguous()
    else:
        g = F.linear(g, w5)
        if model.aggr == "mean":
            g = scatter(g, radius_p_batch, dim=0, reduce="mean")
        else:
            g = _vn_ball_max_pool_3c(
                g,
                model.map_to_dir_2,
                radius_p_batch,
                n_balls,
                pack_meta=pack_meta,
                csr_meta=csr_meta,
            )

    if model.ubn:
        g = model.bn5(g.transpose(1, 2)).transpose(1, 2)
    return _vn_leaky_relu_mod_3c(model.relu5, g)


def _forward_vn_std_3c(std_mod: nn.Module, x_3c: Tensor) -> Tensor:
    """Exact `VNStdFeature.forward` in contiguous `(B, 3, C)` layout -> `(B, C * 3)`."""
    z0 = _vn_linear_leaky_relu_3c(std_mod.vn1, x_3c)
    z0 = _vn_linear_leaky_relu_3c(std_mod.vn2, z0)
    z0 = F.linear(z0, std_mod.vn_lin.weight)
    if std_mod.normalize_frame:
        x_std, _ = std_mod(x_3c.transpose(1, 2).contiguous())
        return torch.flatten(x_std, start_dim=1)
    return torch.flatten(torch.bmm(x_3c.transpose(1, 2), z0), start_dim=1)


def _scatter_vn_max(g: Tensor, map_to_dir: nn.Module, batch: Tensor, n_balls: int) -> Tensor:
    from torch_scatter import scatter_max

    with torch.no_grad():
        d = map_to_dir(g)
        dotprod = (g * d).sum(2, keepdim=True)
        init = torch.zeros(n_balls, g.size(1), 1, device=d.device, dtype=dotprod.dtype)
        init = init + torch.min(dotprod) - 1.0
        _, idx = scatter_max(dotprod, batch, dim=0, out=init)
    return torch.gather(input=g, dim=0, index=idx.expand(-1, -1, 3))


def _forward_global_emd_vn_fast(
    model: nn.Module,
    pos_emd: Tensor,
    radius_p_batch: Tensor,
    n_balls: int,
) -> Tensor:
    """Vectorized `GlobalEmdModelVn.forward` eliminating per-ball sync loops."""
    if _USE_TRITON_VN and can_use_triton_vn(pos_emd) and not model.ubn:
        return (
            _forward_global_emd_vn_3c(
                model, pos_emd.transpose(1, 2).contiguous(), radius_p_batch, n_balls
            )
            .transpose(1, 2)
            .contiguous()
        )

    from torch_scatter import scatter

    g = model.vn3(model.vn2(model.vn1(pos_emd)))
    if model.aggr == "mean":
        g = scatter(g, radius_p_batch, dim=0, reduce="mean")
    else:
        g = _scatter_vn_max(g, model.map_to_dir_1, radius_p_batch, n_balls)
    g = model.relu3(model.bn3(g)) if model.ubn else model.relu3(g)
    g = model.vn5(model.vn4(torch.cat((pos_emd, g[radius_p_batch]), dim=1)))
    if model.aggr == "mean":
        g = scatter(g, radius_p_batch, dim=0, reduce="mean")
    else:
        g = _scatter_vn_max(g, model.map_to_dir_2, radius_p_batch, n_balls)
    return model.relu5(model.bn5(g)) if model.ubn else model.relu5(g)


def _build_local_emd_model(
    cls: type[nn.Module],
    *,
    mode: str,
    checkpoint: str | Path | None,
) -> nn.Module:
    prev_seed = torch.initial_seed()
    cuda_was_init = torch.cuda.is_initialized()
    fork_devs = list(range(torch.cuda.device_count())) if cuda_was_init else []
    with torch.random.fork_rng(devices=fork_devs):
        model = cls(
            out_channels=(32, 64, 128),
            train_with_norm=True,
            ubn=False,
            aggr="max",
            train_with_all=False,
            k=16,
        )
    if not cuda_was_init and torch.cuda.is_available():
        torch.cuda.manual_seed_all(prev_seed)
    if mode == "trainable" and checkpoint is None:
        for mod in model.modules():
            reset_fn = getattr(mod, "reset_parameters", None)
            if callable(reset_fn):
                reset_fn()
    return model


def _load_vn_edge_grasp_weights(
    scorer: VNEdgeGraspScorer,
    checkpoint: str | Path | None,
    *,
    default_dir: Path,
    ckpt_step: int,
) -> None:
    ckpt_target: Path | None = None
    if checkpoint is not None:
        ckpt_target = scorer.resolve_checkpoint_path(checkpoint, allow_dir=True)
    elif scorer.mode == "pretrained":
        ckpt_target = scorer.resolve_checkpoint_path(default_dir, allow_dir=True)
    if ckpt_target is None:
        return

    if ckpt_target.is_file() and ckpt_target.name.startswith("classifier_model"):
        ckpt_target = ckpt_target.parent
    if not ckpt_target.is_dir():
        scorer.load_scorer_checkpoint(ckpt_target)
        return

    l_p = ckpt_target / f"local_emd_model-ckpt-{ckpt_step}.pt"
    g_p = ckpt_target / f"global_emd_model-ckpt-{ckpt_step}.pt"
    c_p = ckpt_target / f"classifier_model-ckpt-{ckpt_step}.pt"
    s_p = ckpt_target / f"std-ckpt-{ckpt_step}.pt"
    missing = [str(p) for p in (l_p, g_p, c_p, s_p) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"vn_edge_grasp: missing pretrained checkpoint files: {', '.join(missing)}"
        )
    scorer.local_emd_model.load_state_dict(torch.load(l_p, map_location="cpu", weights_only=False))
    scorer.global_emd_model.load_state_dict(torch.load(g_p, map_location="cpu", weights_only=False))
    cls_sd = torch.load(c_p, map_location="cpu", weights_only=False)
    if scorer.mode == "trainable":
        cls_sd = {k: v for k, v in cls_sd.items() if not k.startswith("head.6.")}
    scorer.classifier_fail.load_state_dict(cls_sd, strict=True)
    scorer.std.load_state_dict(torch.load(s_p, map_location="cpu", weights_only=False))


@register_scorer("vn_edge_grasp")
class VNEdgeGraspScorer(TorchScorer):
    """SE(3)-equivariant Vector-Neuron EdgeGraspNet scorer (`pretrained` OTS & `trainable`)."""

    feat_dim = 512 * 3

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
        cfg = _parse_vn_eg_config(params)
        self.voxel_size = float(cfg.voxel_size)
        self.ball_radius = float(cfg.ball_radius)
        self.max_neighbors = int(cfg.max_neighbors)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"vn_edge_grasp: batch_size must be >= 1, got {cfg.batch_size}")

        ensure_pyg_shim()
        _prepend_sys_path(resolve_third_party_dir("Edge-Grasp-Network/models"))
        from vn_pointnetpp import Classifier, GlobalEmdModelVn, PointNetSimpleVn, VNStdFeature

        self.local_emd_model = _build_local_emd_model(
            PointNetSimpleVn, mode=self.mode, checkpoint=checkpoint
        )
        self.global_emd_model = GlobalEmdModelVn(
            input_c=32 + 64 + 128, output_c=381, ubn=False, aggr="max"
        )
        self.std = VNStdFeature(
            in_channels=512, normalize_frame=False, negative_slope=0.0, ubn=False
        )
        self.classifier_fail = Classifier(
            in_channels=self.feat_dim, hidden_channels=(256, 128, 64), ubn=False
        )
        if self.mode == "trainable":
            head_dim = int(self.classifier_fail.head[-1].in_features)
            self.readout_dim = head_dim
            self.classifier_fail.head[-1] = nn.Identity()
            self.heads: ScorerHeadBundle | None = ScorerHeadBundle(
                head_dim, dropout=float(cfg.dropout)
            )
            # Non-differentiable VNMaxPool selectors enter only discrete `scatter_max` indices.
            for selector in (
                self.local_emd_model.conv1.map_to_dir,
                self.local_emd_model.conv2.map_to_dir,
                self.local_emd_model.conv3.map_to_dir,
                self.global_emd_model.map_to_dir_1,
                self.global_emd_model.map_to_dir_2,
            ):
                for p in selector.parameters():
                    p.requires_grad_(False)
        else:
            self.readout_dim = self.feat_dim
            self.heads = None

        _load_vn_edge_grasp_weights(
            self,
            checkpoint,
            default_dir=self.paths.checkpoints_dir / "vn_edge_grasp",
            ckpt_step=int(cfg.ckpt_step),
        )
        self.to(self.device)
        if self.mode == "pretrained":
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    def _empty_output(self, n: int, *, score_only: bool) -> dict[str, Tensor]:
        if self.heads is not None:
            zeros = torch.zeros((n, self.readout_dim), dtype=torch.float32, device=self.device)
            return self.heads(zeros, score_only=score_only)
        return {"score": torch.zeros((n,), dtype=torch.float32, device=self.device)}

    def _encode_edge_flat_triton(
        self,
        prep: dict[str, Any],
        balls: Tensor,
        ball_normals: Tensor,
        ball_batch: Tensor,
    ) -> Tensor:
        reindexes = prep["reindexes"]
        n_balls = int(prep["sample"].numel())
        csr_meta = (
            (bool(prep["ball_sorted"]), prep["ball_offsets"], prep["ball_counts"])
            if n_balls > 0
            else None
        )
        f1_3c, f2_3c, feat_3c = _forward_local_emd_vn_3c(
            self.local_emd_model,
            balls,
            ball_normals,
            ball_batch,
            use_edge_split=(self.mode != "pretrained"),
            csr_meta=csr_meta,
            ball_k_max=int(prep["ball_k_max"]),
            ball_min_cnt=int(prep["ball_min_cnt"]),
        )
        global_3c = _forward_global_emd_vn_3c(
            self.global_emd_model,
            torch.cat((f1_3c, f2_3c, feat_3c), dim=-1),
            ball_batch,
            n_balls,
            csr_meta=csr_meta,
        )
        edge_cat_3c = torch.cat(
            (
                prep["approaches"].unsqueeze(-1),
                balls[reindexes].unsqueeze(-1),
                ball_normals[reindexes].unsqueeze(-1),
                feat_3c[reindexes],
                global_3c[ball_batch[reindexes]],
            ),
            dim=-1,
        )
        return _forward_vn_std_3c(self.std, edge_cat_3c)

    def _encode_edge_flat_fallback(
        self,
        prep: dict[str, Any],
        balls: Tensor,
        ball_normals: Tensor,
        ball_batch: Tensor,
    ) -> Tensor:
        reindexes = prep["reindexes"]
        n_balls = int(prep["sample"].numel())
        f1, f2, features = self.local_emd_model(
            pos=balls.unsqueeze(1), batch=ball_batch, normal=ball_normals.unsqueeze(1)
        )
        global_emd = _forward_global_emd_vn_fast(
            self.global_emd_model, torch.cat((f1, f2, features), dim=1), ball_batch, n_balls
        )
        des_cat = torch.cat(
            (
                balls[reindexes].unsqueeze(1),
                ball_normals[reindexes].unsqueeze(1),
                features[reindexes],
            ),
            dim=1,
        )
        edge_cat_all = torch.cat(
            (prep["approaches"].unsqueeze(1), des_cat, global_emd[ball_batch[reindexes]]), dim=1
        )
        edge_std, _ = self.std(edge_cat_all)
        return torch.flatten(edge_std, start_dim=1)

    def _forward_chunk(
        self,
        poses_chunk: np.ndarray,
        obs: FrameObservation,
        *,
        scene: dict[str, Any] | None = None,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_chunk)
        prep = prepare_edge_grasp_candidates(
            poses_chunk,
            obs,
            device=self.device,
            voxel_size=self.voxel_size,
            ball_radius=self.ball_radius,
            max_neighbors=self.max_neighbors,
            scene=scene,
        )
        if prep is None:
            return self._empty_output(n, score_only=score_only)

        ball_batch = prep["ball_batch"]
        ball_edges = prep["ball_edges"]
        balls = prep["pos"][ball_edges[:, 1]] - prep["pos"][ball_edges[:, 0]]
        ball_normals = prep["normals"][ball_edges[:, 1]]
        use_fast = (
            _USE_TRITON_VN
            and can_use_triton_vn(balls)
            and not self.local_emd_model.ubn
            and not self.global_emd_model.ubn
        )
        if use_fast:
            edge_flat = self._encode_edge_flat_triton(prep, balls, ball_normals, ball_batch)
        else:
            edge_flat = self._encode_edge_flat_fallback(prep, balls, ball_normals, ball_batch)

        if self.mode == "pretrained":
            return {"score": torch.sigmoid(self.classifier_fail(edge_flat).squeeze(-1))}
        assert self.heads is not None
        return self.heads(self.classifier_fail(edge_flat), score_only=score_only)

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
        scene = prepare_edge_grasp_scene(obs, device=self.device, voxel_size=self.voxel_size)
        if scene is None:
            return self._empty_output(n, score_only=score_only)
        return self._forward_chunk(poses_15d, obs, scene=scene, score_only=score_only)
