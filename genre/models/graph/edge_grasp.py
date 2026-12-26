"""EdgeGraspNet contact-edge GNN scorer (ICRA 2023) — Pretrained OTS & Trainable.

Reference:
    Huang, Wang, Walters, Platt, "Edge Grasp Network: A Graph-Based SE(3)-invariant
    Approach to Grasp Detection", ICRA 2023.
    Official repo: https://github.com/HaojieH/Edge-Grasp-Network (`external/Edge-Grasp-Network`)
    Local official weights: `checkpoints/edge_grasp/*-ckpt-180.pt`
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from genre.core.paths import AssetPaths, resolve_third_party_dir
from genre.core.pose import pinch_centers_from_poses
from genre.datasets.obs import FrameObservation, foreground_points_torch
from genre.kernels.edge_grasp import (
    fused_edge_conv_maxpool,
    has_edge_grasp_triton,
    relu_add_ball_csr,
)
from genre.kernels.geom import (
    argmin_sqdist_3d_triton,
    can_use_triton,
    cdist_sq_3d_triton,
    segment_max_csr_triton,
)
from genre.kernels.obs_ops import estimate_normals_pca_torch, voxel_downsample_torch
from genre.kernels.runtime import adaptive_chunk_size
from genre.models._compat import ensure_pyg_shim
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


class _CandidateQueries(NamedTuple):
    app_q: Tensor
    q_plus: Tensor
    q_minus: Tensor
    app_into_obj: Tensor
    closing_y: Tensor
    depths: Tensor


class _BallTables(NamedTuple):
    edge_table: Tensor
    pts_table: Tensor
    select_table: Tensor
    counts: Tensor
    offsets: Tensor
    k_max: int
    min_cnt: int


class _BallKnnMeta(NamedTuple):
    counts: Tensor
    offsets: Tensor
    c_max: int
    min_cnt: int
    is_sorted: bool
    n_balls: int


class _BallKnnBuffers(NamedTuple):
    nb_out: Tensor
    valid_out: Tensor | None
    slot_ids: Tensor | None
    b_sorted: Tensor
    x_sorted: Tensor
    orig_idx: Tensor
    local_pos: Tensor


def prepare_edge_grasp_scene(
    obs: FrameObservation,
    *,
    device: torch.device,
    voxel_size: float = 0.0045,
    table_height: float = 0.05,
) -> dict[str, Any] | None:
    """Transform foreground cloud to tabletop frame, voxelize, and estimate PCA normals."""
    fg_t = foreground_points_torch(obs, device)
    if fg_t.shape[0] < 8:
        return None

    t_table_cam = obs.table_from_cam.copy()
    t_table_cam[2, 3] += float(table_height)
    r_tc = t_table_cam[:3, :3]
    p_tc = t_table_cam[:3, 3]
    cam_in_table = -r_tc.T @ p_tc

    with torch.autocast(device_type=device.type, enabled=False):
        r_tc_t = torch.from_numpy(r_tc.astype(np.float32)).to(device)
        p_tc_t = torch.from_numpy(p_tc.astype(np.float32)).to(device)
        fg_tab = torch.matmul(fg_t, r_tc_t.t()) + p_tc_t
        pos = voxel_downsample_torch(fg_tab, voxel_size)
        if pos.shape[0] < 4:
            return None
        viewpoint = torch.from_numpy(cam_in_table).to(device)
        normals = estimate_normals_pca_torch(pos, k=20, viewpoint=viewpoint)

    return {"pos": pos, "normals": normals, "r_tc": r_tc, "p_tc": p_tc}


def _transform_candidate_queries(
    poses_15d: np.ndarray,
    r_tc: np.ndarray,
    p_tc: np.ndarray,
    device: torch.device,
) -> _CandidateQueries:
    pinch_cam = pinch_centers_from_poses(poses_15d)
    pinch_tab = torch.from_numpy((pinch_cam @ r_tc.T + p_tc).astype(np.float32)).to(device)

    rots_gn = poses_15d[:, 3:12].reshape(-1, 3, 3)
    r_tc_t = torch.from_numpy(r_tc).to(device, dtype=torch.float32)
    rots_tab = torch.matmul(r_tc_t.unsqueeze(0), torch.from_numpy(rots_gn).to(device))
    app_into_obj = rots_tab[:, :, 0]
    closing_y = rots_tab[:, :, 1]
    widths = torch.from_numpy(poses_15d[:, 0]).to(device, dtype=torch.float32)
    depths = torch.from_numpy(poses_15d[:, 2]).to(device, dtype=torch.float32)

    app_q = pinch_tab - depths.clamp(0.005, 0.045).unsqueeze(-1) * app_into_obj
    half_w = (0.5 * widths - 0.012).clamp(0.003, 0.038)
    q_plus = pinch_tab + half_w.unsqueeze(-1) * closing_y
    q_minus = pinch_tab - half_w.unsqueeze(-1) * closing_y
    return _CandidateQueries(app_q, q_plus, q_minus, app_into_obj, closing_y, depths)


def _nearest_anchor_points(app_q: Tensor, pos: Tensor) -> Tensor:
    if pos.is_cuda:
        tri_min = argmin_sqdist_3d_triton(app_q, pos)
        if tri_min is not None:
            return tri_min[1]
    n_cand = int(app_q.shape[0])
    l_chunk = adaptive_chunk_size(int(pos.shape[0]), max_pair_elements=32_000_000, max_chunk=4096)
    if n_cand <= l_chunk:
        return torch.cdist(app_q, pos, compute_mode="donot_use_mm_for_euclid_dist").argmin(dim=1)
    out = torch.empty((n_cand,), dtype=torch.long, device=app_q.device)
    for st in range(0, n_cand, l_chunk):
        ed = min(n_cand, st + l_chunk)
        out[st:ed] = torch.cdist(
            app_q[st:ed], pos, compute_mode="donot_use_mm_for_euclid_dist"
        ).argmin(dim=1)
    return out


def _build_dense_ball_tables(
    pos: Tensor,
    anchor_coords: Tensor,
    ball_batch: Tensor,
    ball_pt_idx: Tensor,
) -> _BallTables:
    device = pos.device
    s_cnt = int(anchor_coords.shape[0])
    n_edges = int(ball_batch.numel())
    counts = torch.bincount(ball_batch, minlength=s_cnt)
    k_max_i, min_cnt_i = torch.stack((counts.max(), counts.min())).cpu().tolist()
    k_max, min_cnt = int(k_max_i), int(min_cnt_i)
    offsets = torch.cumsum(counts, dim=0) - counts
    local_pos = torch.arange(n_edges, device=device, dtype=torch.long) - offsets[ball_batch]

    edge_table = torch.zeros((s_cnt, k_max), dtype=torch.long, device=device)
    pts_table = torch.zeros((s_cnt, k_max, 3), dtype=torch.float32, device=device)
    valid_table = torch.zeros((s_cnt, k_max), dtype=torch.bool, device=device)
    edge_table[ball_batch, local_pos] = torch.arange(n_edges, device=device, dtype=torch.long)
    pts_table[ball_batch, local_pos] = pos[ball_pt_idx]
    valid_table[ball_batch, local_pos] = True

    rel_norm = torch.linalg.vector_norm(pts_table - anchor_coords.unsqueeze(1), dim=-1)
    non_self = valid_table & (rel_norm > 0.003)
    select_table = torch.where(non_self.any(dim=1, keepdim=True), non_self, valid_table)
    return _BallTables(edge_table, pts_table, select_table, counts, offsets, k_max, min_cnt)


def _select_contact_edges(
    cand_ball_id: Tensor,
    tables: _BallTables,
    queries: _CandidateQueries,
) -> Tensor:
    n_cand = int(cand_ball_id.shape[0])
    r_chunk = adaptive_chunk_size(tables.k_max, max_pair_elements=8_000_000, max_chunk=4096)
    reindexes = torch.empty((n_cand,), dtype=torch.long, device=cand_ball_id.device)
    for st in range(0, n_cand, r_chunk):
        ed = min(n_cand, st + r_chunk)
        b_ids = cand_ball_id[st:ed]
        pts_c = tables.pts_table[b_ids]
        val_c = tables.select_table[b_ids]
        diff_p = pts_c - queries.q_plus[st:ed].unsqueeze(1)
        diff_m = pts_c - queries.q_minus[st:ed].unsqueeze(1)
        d_plus = (diff_p * diff_p).sum(dim=-1).masked_fill(~val_c, float("inf"))
        d_minus = (diff_m * diff_m).sum(dim=-1).masked_fill(~val_c, float("inf"))
        min_plus, best_plus = d_plus.min(dim=1)
        min_minus, best_minus = d_minus.min(dim=1)
        cy_c = queries.closing_y[st:ed]
        pos_side = torch.where(
            cy_c[:, 2].abs() > 1e-6,
            cy_c[:, 2] > 0.0,
            torch.where(cy_c[:, 0].abs() > 1e-6, cy_c[:, 0] > 0.0, cy_c[:, 1] >= 0.0),
        )
        use_plus = (min_plus < min_minus) | ((min_plus == min_minus) & pos_side)
        reindexes[st:ed] = tables.edge_table[b_ids, torch.where(use_plus, best_plus, best_minus)]
    return reindexes


def prepare_edge_grasp_candidates(
    poses_15d: np.ndarray,
    obs: FrameObservation,
    *,
    device: torch.device,
    voxel_size: float = 0.0045,
    table_height: float = 0.05,
    ball_radius: float = 0.05,
    max_neighbors: int = 128,
    scene: dict[str, Any] | None = None,
) -> dict[str, Tensor] | None:
    """Map arbitrary pure 15-D GraspNet candidates onto EdgeGraspNet's contact-ball graph."""
    ensure_pyg_shim()
    from torch_geometric.nn import radius

    if len(poses_15d) == 0:
        return None
    if scene is None:
        scene = prepare_edge_grasp_scene(
            obs, device=device, voxel_size=voxel_size, table_height=table_height
        )
        if scene is None:
            return None

    pos: Tensor = scene["pos"]
    normals: Tensor = scene["normals"]
    with torch.autocast(device_type=device.type, enabled=False):
        queries = _transform_candidate_queries(poses_15d, scene["r_tc"], scene["p_tc"], device)
        cand_anchor_pt = _nearest_anchor_points(queries.app_q, pos)
        uniq_anchors, cand_ball_id = torch.unique(cand_anchor_pt, sorted=True, return_inverse=True)
        anchor_coords = pos[uniq_anchors]
        rb = radius(pos, anchor_coords, r=ball_radius, max_num_neighbors=max_neighbors)
        ball_batch, ball_pt_idx = rb[0], rb[1]
        sample_pt_idx = uniq_anchors[ball_batch]
        ball_edges = torch.stack([sample_pt_idx, ball_pt_idx], dim=1)

        tables = _build_dense_ball_tables(pos, anchor_coords, ball_batch, ball_pt_idx)
        reindexes = _select_contact_edges(cand_ball_id, tables, queries)
        approaches_eg = -queries.app_into_obj
        rel_vec = pos[ball_pt_idx[reindexes]] - pos[sample_pt_idx[reindexes]]
        depth_proj = (-torch.sum(rel_vec * approaches_eg, dim=-1)).clamp(min=0.002, max=0.045)
        depth_proj = 0.5 * depth_proj + 0.5 * queries.depths.clamp(0.005, 0.04)

    return {
        "pos": pos,
        "normals": normals,
        "sample": uniq_anchors,
        "ball_batch": ball_batch,
        "ball_edges": ball_edges,
        "reindexes": reindexes,
        "approaches": approaches_eg,
        "depth_proj": depth_proj,
        "ball_counts": tables.counts,
        "ball_offsets": tables.offsets,
        "ball_k_max": tables.k_max,
        "ball_min_cnt": tables.min_cnt,
        "ball_sorted": True,
    }


def _resolve_ball_knn_meta(
    batch_l: Tensor,
    n_total: int,
    *,
    counts: Tensor | None,
    offsets: Tensor | None,
    c_max: int | None,
    min_cnt: int | None,
    is_sorted: bool | None,
) -> _BallKnnMeta:
    if counts is None:
        n_balls = int(batch_l.max().item()) + 1
        counts = torch.bincount(batch_l, minlength=n_balls)
    else:
        n_balls = int(counts.numel())
    if c_max is None or min_cnt is None:
        c_max_i, min_cnt_i = torch.stack((counts.max(), counts.min())).cpu().tolist()
        c_max, min_cnt = int(c_max_i), int(min_cnt_i)
    if is_sorted is None:
        is_sorted = bool((batch_l[1:] >= batch_l[:-1]).all().item()) if n_total > 1 else True
    if offsets is None:
        offsets = torch.cumsum(counts, dim=0) - counts
    return _BallKnnMeta(counts, offsets, int(c_max), int(min_cnt), bool(is_sorted), n_balls)


def _fill_ball_knn_chunk(
    meta: _BallKnnMeta,
    bufs: _BallKnnBuffers,
    *,
    b_st: int,
    b_cnt: int,
    node_st: int,
    node_ed: int,
) -> None:
    dev = bufs.x_sorted.device
    c_max = meta.c_max
    k_top = int(bufs.nb_out.shape[1])
    padded = bufs.x_sorted.new_zeros((b_cnt, c_max, 3))
    valid = torch.zeros((b_cnt, c_max), dtype=torch.bool, device=dev)
    orig_padded = torch.zeros((b_cnt, c_max), dtype=torch.long, device=dev)

    b_loc = bufs.b_sorted[node_st:node_ed] - b_st
    p_loc = bufs.local_pos[node_st:node_ed]
    padded[b_loc, p_loc] = bufs.x_sorted[node_st:node_ed]
    valid[b_loc, p_loc] = True
    orig_padded[b_loc, p_loc] = bufs.orig_idx[node_st:node_ed]

    d = cdist_sq_3d_triton(padded, padded) if padded.is_cuda else None
    if d is None:
        d = torch.cdist(padded, padded, compute_mode="donot_use_mm_for_euclid_dist")
    d.masked_fill_(~valid.unsqueeze(1), float("inf"))
    _, nb = torch.topk(d, k=k_top, dim=2, largest=False)
    src_all = torch.gather(orig_padded.unsqueeze(1).expand(-1, c_max, -1), 2, nb)
    dst_slice = slice(node_st, node_ed) if meta.is_sorted else bufs.orig_idx[node_st:node_ed]
    bufs.nb_out[dst_slice] = src_all[b_loc, p_loc]

    if bufs.valid_out is not None and bufs.slot_ids is not None:
        cnt_c = meta.counts[b_st : b_st + b_cnt].view(b_cnt, 1, 1)
        m_chunk = (bufs.slot_ids < cnt_c).expand(b_cnt, c_max, k_top)[b_loc, p_loc]
        bufs.valid_out[dst_slice] = m_chunk


@torch.no_grad()
def build_ball_knn_table(
    pos: Tensor,
    ball_batch: Tensor,
    *,
    k: int = 16,
    counts: Tensor | None = None,
    offsets: Tensor | None = None,
    c_max: int | None = None,
    min_cnt: int | None = None,
    is_sorted: bool | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Build dense `(N_nodes, k_eff)` incoming kNN table with self-loops for per-ball GNNs."""
    dev = pos.device
    n_total = int(pos.size(0))
    if n_total == 0:
        return torch.empty((0, int(k)), dtype=torch.long, device=dev), None

    with torch.autocast(device_type=dev.type, enabled=False):
        pos32 = pos.float()
        batch_l = ball_batch.long()
        meta = _resolve_ball_knn_meta(
            batch_l,
            n_total,
            counts=counts,
            offsets=offsets,
            c_max=c_max,
            min_cnt=min_cnt,
            is_sorted=is_sorted,
        )
        k_top = min(int(k), meta.c_max)
        if meta.is_sorted:
            orig_idx = torch.arange(n_total, device=dev, dtype=torch.long)
            b_sorted, x_sorted = batch_l, pos32
        else:
            perm = torch.argsort(batch_l, stable=True)
            orig_idx, b_sorted, x_sorted = perm, batch_l[perm], pos32[perm]

        local_pos = torch.arange(n_total, device=dev, dtype=torch.long) - meta.offsets[b_sorted]
        b_chunk = max(1, int(32_000_000 // max(meta.c_max * meta.c_max, 1)))
        offsets_list = meta.offsets.tolist() if meta.n_balls > b_chunk else None
        counts_list = meta.counts.tolist() if meta.n_balls > b_chunk else None

        need_mask = meta.min_cnt < k_top
        bufs = _BallKnnBuffers(
            nb_out=torch.empty((n_total, k_top), dtype=torch.long, device=dev),
            valid_out=(
                torch.empty((n_total, k_top), dtype=torch.bool, device=dev) if need_mask else None
            ),
            slot_ids=(
                torch.arange(k_top, device=dev, dtype=torch.long).view(1, 1, k_top)
                if need_mask
                else None
            ),
            b_sorted=b_sorted,
            x_sorted=x_sorted,
            orig_idx=orig_idx,
            local_pos=local_pos,
        )
        for b_st in range(0, meta.n_balls, b_chunk):
            b_ed = min(meta.n_balls, b_st + b_chunk)
            if offsets_list is None:
                node_st, node_ed = 0, n_total
            else:
                assert counts_list is not None
                node_st = offsets_list[b_st]
                node_ed = offsets_list[b_ed - 1] + counts_list[b_ed - 1]
            if node_ed > node_st:
                _fill_ball_knn_chunk(
                    meta, bufs, b_st=b_st, b_cnt=b_ed - b_st, node_st=node_st, node_ed=node_ed
                )

    return bufs.nb_out, bufs.valid_out


_COMPILED_EG_CONV_CACHE: dict[tuple, Any] = {}


def _edge_conv_chunk_unmasked_eager(
    src_term: Tensor,
    dst_term_c: Tensor,
    nb_c: Tensor,
    w2: Tensor,
    b2: Tensor | None,
) -> Tensor:
    h = F.relu(src_term[nb_c] - dst_term_c.unsqueeze(1))
    return F.relu(F.linear(h, w2, b2).max(dim=1).values)


def _edge_conv_chunk_masked_eager(
    src_term: Tensor,
    dst_term_c: Tensor,
    nb_c: Tensor,
    valid_c: Tensor,
    w2: Tensor,
    b2: Tensor | None,
) -> Tensor:
    h = F.relu(src_term[nb_c] - dst_term_c.unsqueeze(1))
    msg = F.linear(h, w2, b2).masked_fill(~valid_c.unsqueeze(-1), float("-inf"))
    return F.relu(msg.max(dim=1).values)


def _get_compiled_eg_conv_chunk(
    *,
    masked: bool,
    grad_enabled: bool,
    is_autocast: bool,
    autocast_dtype: torch.dtype | None,
    src_dtype: torch.dtype,
    w_dtype: torch.dtype,
    c_mid: int,
    c_out: int,
):
    key = (masked, grad_enabled, is_autocast, autocast_dtype, src_dtype, w_dtype, c_mid, c_out)
    fn = _COMPILED_EG_CONV_CACHE.get(key)
    if fn is None:
        base = _edge_conv_chunk_masked_eager if masked else _edge_conv_chunk_unmasked_eager
        m_tag = "m" if masked else "u"
        g_tag = "g" if grad_enabled else "ng"
        tag = f"eg_conv_{m_tag}_{g_tag}_{c_mid}_{c_out}_{len(_COMPILED_EG_CONV_CACHE)}"
        clone = types.FunctionType(
            base.__code__.replace(co_name=tag),
            base.__globals__,
            tag,
            base.__defaults__,
            base.__closure__,
        )
        fn = torch.compile(clone, dynamic=True)
        _COMPILED_EG_CONV_CACHE[key] = fn
    return fn


def _run_pointnet_simple_conv(
    conv_mod: torch.nn.Module,
    x_in: Tensor,
    pos: Tensor,
    nb_idx: Tensor,
    nb_valid: Tensor | None,
) -> Tensor:
    lin1, lin2 = conv_mod.local_nn[0], conv_mod.local_nn[2]
    c_in = int(x_in.shape[-1])
    with torch.autocast(device_type=pos.device.type, enabled=False):
        p_term = F.linear(pos.float(), lin1.weight[:, c_in:].float())
    src_term = F.linear(x_in, lin1.weight[:, :c_in], lin1.bias).float() + p_term

    c_mid, c_out = int(src_term.shape[-1]), int(lin2.weight.shape[0])
    k_dim = int(nb_idx.shape[1])
    is_ac = torch.is_autocast_enabled(pos.device.type)
    ac_dt = torch.get_autocast_dtype(pos.device.type) if is_ac else None
    if (
        has_edge_grasp_triton()
        and 1 <= k_dim <= 16
        and c_mid in (32, 64, 128)
        and c_out in (32, 64, 128)
    ):
        act_dt = ac_dt if ac_dt is not None else src_term.dtype
        return fused_edge_conv_maxpool(
            src_term, p_term, nb_idx, nb_valid, w2=lin2.weight, b2=lin2.bias, act_dtype=act_dt
        )

    conv_fn = _get_compiled_eg_conv_chunk(
        masked=(nb_valid is not None),
        grad_enabled=torch.is_grad_enabled(),
        is_autocast=is_ac,
        autocast_dtype=ac_dt,
        src_dtype=src_term.dtype,
        w_dtype=lin2.weight.dtype,
        c_mid=c_mid,
        c_out=c_out,
    )
    n_nodes, node_chunk = int(pos.size(0)), 32768
    if n_nodes <= node_chunk:
        if nb_valid is None:
            return conv_fn(src_term, p_term, nb_idx, lin2.weight, lin2.bias)
        return conv_fn(src_term, p_term, nb_idx, nb_valid, lin2.weight, lin2.bias)
    parts: list[Tensor] = []
    for st in range(0, n_nodes, node_chunk):
        ed = min(n_nodes, st + node_chunk)
        if nb_valid is None:
            parts.append(conv_fn(src_term, p_term[st:ed], nb_idx[st:ed], lin2.weight, lin2.bias))
        else:
            parts.append(
                conv_fn(
                    src_term, p_term[st:ed], nb_idx[st:ed], nb_valid[st:ed], lin2.weight, lin2.bias
                )
            )
    return torch.cat(parts, dim=0)


def _forward_pointnet_simple_fast(
    local_emd_model: torch.nn.Module,
    pos: Tensor,
    normal: Tensor,
    ball_batch: Tensor,
    prep: dict[str, Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """Algebraically exact fast `PointNetSimple.forward` via W_x/W_p split + Triton max-pool."""
    if not can_use_triton(pos):
        return local_emd_model(pos=pos, normal=normal, batch=ball_batch)

    h = torch.cat((pos, normal), dim=-1) if local_emd_model.train_with_normal else pos
    nb_idx, nb_valid = build_ball_knn_table(
        pos,
        ball_batch,
        k=16,
        counts=prep["ball_counts"],
        offsets=prep["ball_offsets"],
        c_max=int(prep["ball_k_max"]),
        min_cnt=int(prep["ball_min_cnt"]),
        is_sorted=bool(prep["ball_sorted"]),
    )
    h1 = _run_pointnet_simple_conv(local_emd_model.conv1, h, pos, nb_idx, nb_valid)
    h2 = _run_pointnet_simple_conv(local_emd_model.conv2, h1, pos, nb_idx, nb_valid)
    h3 = _run_pointnet_simple_conv(local_emd_model.conv3, h2, pos, nb_idx, nb_valid)
    return h1, h2, h3


def _import_edge_grasp_modules():
    ensure_pyg_shim()
    eg_models_dir = str(resolve_third_party_dir("Edge-Grasp-Network/models"))
    if eg_models_dir in sys.path:
        sys.path.remove(eg_models_dir)
    sys.path.insert(0, eg_models_dir)
    from edge_grasp_network import Classifier, GlobalEmdModel, PointNetSimple

    return PointNetSimple, GlobalEmdModel, Classifier


def _init_local_emd_model(
    pointnet_cls: type[torch.nn.Module], *, trainable_fresh: bool
) -> torch.nn.Module:
    prev_seed = torch.initial_seed()
    cuda_was_init = torch.cuda.is_initialized()
    fork_devs = list(range(torch.cuda.device_count())) if cuda_was_init else []
    with torch.random.fork_rng(devices=fork_devs):
        model = pointnet_cls(out_channels=(32, 64, 128), train_with_norm=True)
    if not cuda_was_init and torch.cuda.is_available():
        torch.cuda.manual_seed_all(prev_seed)
    if trainable_fresh:
        for mod in model.modules():
            reset_fn = getattr(mod, "reset_parameters", None)
            if callable(reset_fn):
                reset_fn()
    return model


@dataclass(frozen=True)
class _EdgeGraspConfig:
    ckpt_step: int = 180
    voxel_size: float = 0.0045
    ball_radius: float = 0.05
    max_neighbors: int = 128
    dropout: float = 0.1
    batch_size: int = 256


_EDGE_GRASP_PARAM_KEYS: frozenset[str] = frozenset(_EdgeGraspConfig.__dataclass_fields__)


@register_scorer("edge_grasp")
class EdgeGraspScorer(TorchScorer):
    """EdgeGraspNet (ICRA 2023) contact-edge GNN scorer supporting pretrained & trainable modes."""

    feat_dim = 1162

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
        unknown = sorted(set(params) - _EDGE_GRASP_PARAM_KEYS)
        if unknown:
            raise TypeError(f"EdgeGraspScorer got unexpected keyword argument(s): {unknown}")
        cfg = _EdgeGraspConfig(**params)
        self.voxel_size = float(cfg.voxel_size)
        self.ball_radius = float(cfg.ball_radius)
        self.max_neighbors = int(cfg.max_neighbors)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"edge_grasp: batch_size must be >= 1, got {cfg.batch_size}")

        pointnet_cls, global_cls, classifier_cls = _import_edge_grasp_modules()
        self.local_emd_model = _init_local_emd_model(
            pointnet_cls, trainable_fresh=(self.mode == "trainable" and checkpoint is None)
        )
        self.global_emd_model = global_cls(
            input_c=32 + 64 + 128, inter_c=(256, 512, 512), output_c=1024
        )
        self.classifier_fail = classifier_cls(
            in_channels=self.feat_dim, hidden_channels=(512, 256, 128)
        )
        if self.mode == "trainable":
            head_dim = int(self.classifier_fail.head[-1].in_features)
            self.readout_dim = head_dim
            self.classifier_fail.head[-1] = torch.nn.Identity()
            self.heads: ScorerHeadBundle | None = ScorerHeadBundle(
                head_dim, dropout=float(cfg.dropout)
            )
        else:
            self.readout_dim = self.feat_dim
            self.heads = None

        self._load_initial_weights(checkpoint, int(cfg.ckpt_step))
        self.to(self.device)
        if self.mode == "pretrained":
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    def _load_initial_weights(self, checkpoint: str | Path | None, ckpt_step: int) -> None:
        ckpt_target: Path | None = None
        if checkpoint is not None:
            ckpt_target = self.resolve_checkpoint_path(checkpoint, allow_dir=True)
        elif self.mode == "pretrained":
            default_dir = self.paths.checkpoints_dir / "edge_grasp"
            ckpt_target = self.resolve_checkpoint_path(default_dir, allow_dir=True)
        if ckpt_target is None:
            return
        if ckpt_target.is_file() and ckpt_target.name.startswith("classifier_model"):
            ckpt_target = ckpt_target.parent
        if not ckpt_target.is_dir():
            self.load_scorer_checkpoint(ckpt_target)
            return

        l_p = ckpt_target / f"local_emd_model-ckpt-{ckpt_step}.pt"
        g_p = ckpt_target / f"global_emd_model-ckpt-{ckpt_step}.pt"
        c_p = ckpt_target / f"classifier_model-ckpt-{ckpt_step}.pt"
        missing = [str(p) for p in (l_p, g_p, c_p) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"edge_grasp: missing pretrained checkpoint files: {', '.join(missing)}"
            )
        self.local_emd_model.load_state_dict(
            torch.load(l_p, map_location="cpu", weights_only=False)
        )
        self.global_emd_model.load_state_dict(
            torch.load(g_p, map_location="cpu", weights_only=False)
        )
        cls_sd = torch.load(c_p, map_location="cpu", weights_only=False)
        if self.mode == "trainable":
            cls_sd = {k: v for k, v in cls_sd.items() if not k.startswith("head.6.")}
        self.classifier_fail.load_state_dict(cls_sd, strict=True)

    def _encode_global_balls(
        self, des_emd: Tensor, ball_batch: Tensor, prep: dict[str, Tensor]
    ) -> Tensor:
        n_balls = int(prep["sample"].numel())
        if can_use_triton(des_emd) and n_balls > 0 and bool(prep["ball_sorted"]):
            offsets_b, counts_b = prep["ball_offsets"], prep["ball_counts"]
            m1, m2 = self.global_emd_model.mlp1, self.global_emd_model.mlp2
            h_m1 = F.linear(
                F.relu(
                    F.linear(
                        F.relu(F.linear(des_emd, m1[0].weight, m1[0].bias)),
                        m1[2].weight,
                        m1[2].bias,
                    )
                ),
                m1[4].weight,
                m1[4].bias,
            )
            g_mid = segment_max_csr_triton(h_m1, offsets_b, counts_b)
            assert g_mid is not None
            c_x = int(des_emd.shape[-1])
            h_x = F.linear(des_emd, m2[0].weight[:, :c_x], m2[0].bias)
            h_g = F.linear(g_mid, m2[0].weight[:, c_x:])
            h_m2_in = relu_add_ball_csr(h_x, h_g, offsets_b, counts_b)
            h_m2 = F.linear(h_m2_in, m2[2].weight, m2[2].bias)
            global_emd = segment_max_csr_triton(h_m2, offsets_b, counts_b)
            assert global_emd is not None
            return global_emd

        from torch_geometric.nn import global_max_pool

        g_mid = global_max_pool(self.global_emd_model.mlp1(des_emd), ball_batch, size=n_balls)
        g_cat = torch.cat((des_emd, g_mid[ball_batch]), dim=-1)
        return global_max_pool(self.global_emd_model.mlp2(g_cat), ball_batch, size=n_balls)

    def _zero_output(self, n: int, *, score_only: bool) -> dict[str, Tensor]:
        if self.heads is not None:
            empty = torch.zeros((n, self.readout_dim), dtype=torch.float32, device=self.device)
            return self.heads(empty, score_only=score_only)
        return {"score": torch.zeros((n,), dtype=torch.float32, device=self.device)}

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
            return self._zero_output(n, score_only=score_only)

        ball_batch, ball_edges, reindexes = (
            prep["ball_batch"],
            prep["ball_edges"],
            prep["reindexes"],
        )
        balls = prep["pos"][ball_edges[:, 1]] - prep["pos"][ball_edges[:, 0]]
        ball_normals = prep["normals"][ball_edges[:, 1]]
        f1, f2, features = _forward_pointnet_simple_fast(
            self.local_emd_model, balls, ball_normals, ball_batch, prep
        )
        des_emd = torch.cat((f1, f2, features), dim=1)
        global_emd = self._encode_global_balls(des_emd, ball_batch, prep)

        global_emd_valid = global_emd[ball_batch[reindexes]]
        des_cat = torch.cat(
            (balls[reindexes], ball_normals[reindexes], features[reindexes]), dim=-1
        )
        edge_attr = torch.cat((prep["depth_proj"].unsqueeze(-1), prep["approaches"]), dim=-1)
        cat_all = torch.cat((des_cat, global_emd_valid, edge_attr), dim=-1)

        if self.mode == "pretrained":
            return {"score": torch.sigmoid(self.classifier_fail(cat_all).squeeze(-1))}
        assert self.heads is not None
        return self.heads(self.classifier_fail(cat_all), score_only=score_only)

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            return self._zero_output(0, score_only=score_only)
        scene = prepare_edge_grasp_scene(obs, device=self.device, voxel_size=self.voxel_size)
        if scene is None:
            return self._zero_output(n, score_only=score_only)
        return self._forward_chunk(poses_15d, obs, scene=scene, score_only=score_only)
