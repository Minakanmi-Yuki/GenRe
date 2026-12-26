"""Pure-PyTorch shims for optional C++ extensions (`torch_scatter`, `pyg`, `theseus`)."""

from __future__ import annotations

import sys
import types
from typing import Any

import torch
from torch import nn

from genre.kernels.runtime import adaptive_chunk_size


def _broadcast_index(src: torch.Tensor, index: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim += src.dim()
    if index.dim() == 1:
        for _ in range(dim):
            index = index.unsqueeze(0)
    for _ in range(src.dim() - index.dim()):
        index = index.unsqueeze(-1)
    return index.expand_as(src)


def _infer_dim_size(
    src: torch.Tensor, index: torch.Tensor, dim: int, dim_size: int | None
) -> list[int]:
    size = list(src.size())
    size[dim] = (
        int(dim_size)
        if dim_size is not None
        else (int(index.max().item()) + 1 if index.numel() > 0 else 0)
    )
    return size


def scatter_add_pt(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> torch.Tensor:
    if dim < 0:
        dim += src.dim()
    idx = _broadcast_index(src, index.long(), dim)
    if out is None:
        out = src.new_zeros(_infer_dim_size(src, index, dim, dim_size))
    elif out.dtype != src.dtype:
        out = out.to(dtype=src.dtype)
    return out.scatter_add_(dim, idx, src)


def scatter_mean_pt(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> torch.Tensor:
    if dim < 0:
        dim += src.dim()
    out_sum = scatter_add_pt(src, index, dim=dim, out=out, dim_size=dim_size)
    ones = torch.ones_like(index, dtype=src.dtype)
    count_size = list(index.size())
    count_dim = dim if dim < index.dim() else index.dim() - 1
    count_size[count_dim] = out_sum.size(dim)
    count = src.new_zeros(count_size)
    count.scatter_add_(count_dim, index.long(), ones)
    count = count.clamp(min=1.0)
    if index.dim() == 1:
        shape = [1] * out_sum.dim()
        shape[dim] = out_sum.size(dim)
        count = count.reshape(shape)
    else:
        while count.dim() < out_sum.dim():
            count = count.unsqueeze(-1)
    return out_sum / count


def scatter_amax_values_pt(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> torch.Tensor:
    """Value-only max scatter reduction without allocating argmax/mask auxiliary tensors."""
    if dim < 0:
        dim += src.dim()
    idx = _broadcast_index(src, index.long(), dim)
    if out is None:
        size = _infer_dim_size(src, index, dim, dim_size)
        if src.numel() == 0:
            return src.new_zeros(size)
        buf = src.new_full(size, float("-inf"))
        buf.scatter_reduce_(dim, idx, src, reduce="amax", include_self=False)
        return torch.where(torch.isinf(buf), torch.zeros_like(buf), buf)
    if out.dtype != src.dtype:
        out = out.to(dtype=src.dtype)
    if src.numel() == 0:
        return out
    return out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=True)


def scatter_max_pt(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if dim < 0:
        dim += src.dim()
    idx = _broadcast_index(src, index.long(), dim)
    if out is None:
        out = src.new_full(_infer_dim_size(src, index, dim, dim_size), float("-inf"))
        out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=False)
        out_clean = torch.where(torch.isinf(out), torch.zeros_like(out), out)
    else:
        if out.dtype != src.dtype:
            out = out.to(dtype=src.dtype)
        out = out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=True)
        out_clean = out

    is_max = src == torch.gather(out, dim, idx)
    pos_shape = [1] * src.dim()
    pos_shape[dim] = src.size(dim)
    pos_dtype = torch.int32 if src.size(dim) < (1 << 31) else torch.long
    src_pos = (
        torch.arange(src.size(dim), device=src.device, dtype=pos_dtype)
        .view(pos_shape)
        .expand_as(src)
    )
    masked_pos = torch.where(is_max, src_pos, src_pos.new_tensor(-1))
    argmax = torch.full(out.size(), -1, dtype=pos_dtype, device=src.device)
    argmax.scatter_reduce_(dim, idx, masked_pos, reduce="amax", include_self=True)
    return out_clean, argmax.clamp(min=0).to(torch.long)


def scatter_pt(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    *,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    if reduce in ("sum", "add"):
        return scatter_add_pt(src, index, dim=dim, out=out, dim_size=dim_size)
    if reduce == "mean":
        return scatter_mean_pt(src, index, dim=dim, out=out, dim_size=dim_size)
    if reduce == "max":
        return scatter_amax_values_pt(src, index, dim=dim, out=out, dim_size=dim_size)
    raise NotImplementedError(f"Unsupported scatter reduce={reduce!r}")


def radius_pt(
    x: torch.Tensor,
    y: torch.Tensor,
    r: float,
    batch_x: torch.Tensor | None = None,
    batch_y: torch.Tensor | None = None,
    *,
    max_num_neighbors: int = 32,
) -> torch.Tensor:
    """Memory-bounded pure-PyTorch radius graph with guaranteed >=1 neighbor per query."""
    dev = x.device
    m, n = int(y.size(0)), int(x.size(0))
    k_lim = min(int(max_num_neighbors), n)
    if m == 0 or k_lim == 0:
        return torch.empty((2, 0), dtype=torch.long, device=dev)

    has_batches = batch_x is not None or batch_y is not None
    with torch.autocast(device_type=dev.type, enabled=False):
        xf, yf, r_f = x.float(), y.float(), float(r)
        if (
            not has_batches
            and xf.is_cuda
            and xf.shape[1] == 3
            and yf.shape[1] == 3
            and k_lim <= 128
        ):
            from genre.kernels.geom import spatial_radius_3d_triton

            tri_rad = spatial_radius_3d_triton(xf, yf, r_f, k_lim)
            if tri_rad is not None:
                return tri_rad
        bx = (
            None
            if not has_batches
            else (
                torch.zeros(n, dtype=torch.long, device=dev) if batch_x is None else batch_x.long()
            )
        )
        by = (
            None
            if not has_batches
            else (
                torch.zeros(m, dtype=torch.long, device=dev) if batch_y is None else batch_y.long()
            )
        )
        return _radius_chunked_cdist(xf, yf, r_f, k_lim, batch_x=bx, batch_y=by)


def _radius_chunked_cdist(
    xf: torch.Tensor,
    yf: torch.Tensor,
    r_f: float,
    k_lim: int,
    *,
    batch_x: torch.Tensor | None = None,
    batch_y: torch.Tensor | None = None,
) -> torch.Tensor:
    dev = xf.device
    m, n = int(yf.size(0)), int(xf.size(0))
    chunk = adaptive_chunk_size(n, max_pair_elements=32_000_000, max_chunk=4096)
    q_parts: list[torch.Tensor] = []
    nb_parts: list[torch.Tensor] = []
    for st in range(0, m, chunk):
        ed = min(m, st + chunk)
        d = torch.cdist(yf[st:ed], xf, compute_mode="donot_use_mm_for_euclid_dist")
        if batch_x is not None and batch_y is not None:
            d = d.masked_fill(batch_y[st:ed, None] != batch_x[None, :], float("inf"))
        d_top, idx_top = torch.topk(d, k=k_lim, dim=1, largest=False)
        mask = d_top <= r_f
        # Guarantee at least the nearest same-batch point per query so non-empty balls stay valid.
        empty_rows = (~mask.any(dim=1)) & torch.isfinite(d_top[:, 0])
        mask = mask.clone()
        mask[:, 0] = mask[:, 0] | empty_rows
        q_idx = (
            torch.arange(st, ed, device=dev, dtype=torch.long).unsqueeze(1).expand(ed - st, k_lim)
        )[mask]
        q_parts.append(q_idx)
        nb_parts.append(idx_top[mask])
    return torch.stack([torch.cat(q_parts, dim=0), torch.cat(nb_parts, dim=0)], dim=0)


def _knn_unbatched(xf32: torch.Tensor, k: int, *, loop: bool) -> torch.Tensor:
    dev = xf32.device
    n_total = int(xf32.size(0))
    kk = min(int(k), n_total)
    d = torch.cdist(xf32, xf32, compute_mode="donot_use_mm_for_euclid_dist")
    if not loop and n_total > 1:
        d.fill_diagonal_(float("inf"))
    _, nb = torch.topk(d, k=kk, dim=1, largest=False)
    dst = torch.arange(n_total, device=dev).unsqueeze(1).expand(n_total, kk).reshape(-1)
    return torch.stack([nb.reshape(-1), dst], dim=0)


def _sort_by_batch(
    xf32: torch.Tensor, batch_l: torch.Tensor, *, is_sorted: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_sorted:
        orig_idx = torch.arange(xf32.size(0), device=xf32.device, dtype=torch.long)
        return orig_idx, batch_l, xf32
    perm = torch.argsort(batch_l, stable=True)
    return perm, batch_l[perm], xf32[perm]


def _pairwise_dist_batched(padded: torch.Tensor) -> torch.Tensor:
    if padded.is_cuda and padded.size(-1) == 3:
        from genre.kernels.geom import cdist_sq_3d_triton

        d = cdist_sq_3d_triton(padded, padded)
        if d is not None:
            return d
    return torch.cdist(padded, padded, compute_mode="donot_use_mm_for_euclid_dist")


def _knn_batched_compact(
    xf32: torch.Tensor,
    batch_l: torch.Tensor,
    counts: torch.Tensor,
    *,
    k: int,
    c_max: int,
    loop: bool,
    is_sorted: bool,
) -> torch.Tensor:
    dev = xf32.device
    n_total, n_batches = int(xf32.size(0)), int(counts.size(0))
    orig_idx, b_sorted, x_sorted = _sort_by_batch(xf32, batch_l, is_sorted=is_sorted)
    offsets = torch.cumsum(counts, dim=0) - counts
    local_pos = torch.arange(n_total, device=dev, dtype=torch.long) - offsets[b_sorted]
    d_feat, k_top = int(x_sorted.size(-1)), min(int(k), c_max)
    # Keep `(b_cnt, c_max, c_max)` FP32 distance matrix under ~128 MB.
    b_chunk = max(1, int(32_000_000 // max(c_max * c_max, 1)))
    slot_ids = torch.arange(k_top, device=dev, dtype=torch.long).view(1, 1, k_top)
    diag_val = float(torch.finfo(torch.float32).max)
    offsets_list = offsets.tolist() if n_batches > b_chunk else None
    counts_list = counts.tolist() if n_batches > b_chunk else None
    src_parts: list[torch.Tensor] = []
    dst_parts: list[torch.Tensor] = []

    for b_st in range(0, n_batches, b_chunk):
        b_ed = min(n_batches, b_st + b_chunk)
        node_st = 0 if offsets_list is None else offsets_list[b_st]
        node_ed = (
            n_total
            if counts_list is None or offsets_list is None
            else offsets_list[b_ed - 1] + counts_list[b_ed - 1]
        )
        if node_ed <= node_st:
            continue
        b_cnt = b_ed - b_st
        padded = x_sorted.new_zeros((b_cnt, c_max, d_feat))
        valid = torch.zeros((b_cnt, c_max), dtype=torch.bool, device=dev)
        orig_padded = torch.zeros((b_cnt, c_max), dtype=torch.long, device=dev)
        b_loc, p_loc = b_sorted[node_st:node_ed] - b_st, local_pos[node_st:node_ed]
        padded[b_loc, p_loc] = x_sorted[node_st:node_ed]
        valid[b_loc, p_loc] = True
        orig_padded[b_loc, p_loc] = orig_idx[node_st:node_ed]

        d = _pairwise_dist_batched(padded)
        d.masked_fill_(~valid.unsqueeze(1), float("inf"))
        counts_c = counts[b_st:b_ed]
        if not loop:
            # Finite max keeps self-loop behind real neighbors yet ahead of `+inf` padding.
            gt1 = (counts_c > 1).view(b_cnt, 1)
            d.diagonal(dim1=1, dim2=2).masked_fill_(gt1 & valid, diag_val)
        _, nb = torch.topk(d, k=k_top, dim=2, largest=False)
        edge_valid = valid.unsqueeze(2) & (slot_ids < counts_c.view(b_cnt, 1, 1))
        src_all = torch.gather(orig_padded.unsqueeze(1).expand(-1, c_max, -1), 2, nb)
        dst_all = orig_padded.unsqueeze(2).expand(-1, -1, k_top)
        src_parts.append(src_all[edge_valid])
        dst_parts.append(dst_all[edge_valid])

    if not src_parts:
        return torch.empty((2, 0), dtype=torch.long, device=dev)
    return torch.stack([torch.cat(src_parts, dim=0), torch.cat(dst_parts, dim=0)], dim=0)


def _knn_single_group(sub: torch.Tensor, k: int, *, loop: bool) -> tuple[torch.Tensor, int]:
    kk = min(int(k), int(sub.size(0)))
    d = torch.cdist(sub, sub, compute_mode="donot_use_mm_for_euclid_dist")
    if not loop and sub.size(0) > 1:
        d.fill_diagonal_(float("inf"))
    _, nb = torch.topk(d, k=kk, dim=1, largest=False)
    return nb, kk


def _knn_batched_large(
    xf32: torch.Tensor,
    batch_l: torch.Tensor,
    counts: torch.Tensor,
    *,
    k: int,
    loop: bool,
    is_sorted: bool,
) -> torch.Tensor:
    dev = xf32.device
    src_list: list[torch.Tensor] = []
    dst_list: list[torch.Tensor] = []
    if is_sorted:
        offset = 0
        for cnt in counts.tolist():
            if cnt == 0:
                continue
            nb, kk = _knn_single_group(xf32[offset : offset + cnt], k, loop=loop)
            dst = (torch.arange(cnt, device=dev) + offset).unsqueeze(1).expand(cnt, kk).reshape(-1)
            src_list.append((nb + offset).reshape(-1))
            dst_list.append(dst)
            offset += cnt
    else:
        for b in range(int(counts.size(0))):
            idxs = torch.nonzero(batch_l == b, as_tuple=False).squeeze(-1)
            cnt = int(idxs.numel())
            if cnt == 0:
                continue
            nb, kk = _knn_single_group(xf32[idxs], k, loop=loop)
            src_list.append(idxs[nb].reshape(-1))
            dst_list.append(idxs.unsqueeze(1).expand(cnt, kk).reshape(-1))
    if not src_list:
        return torch.empty((2, 0), dtype=torch.long, device=dev)
    return torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0)


def knn_graph_pt(
    x: torch.Tensor,
    k: int,
    batch: torch.Tensor | None = None,
    loop: bool = False,
    flow: str = "source_to_target",
) -> torch.Tensor:
    """Pure-PyTorch batched kNN graph builder (batched cdist+topk when max graph size <= 256)."""
    if flow != "source_to_target":
        raise ValueError(f"Unsupported knn_graph flow={flow!r}; expected 'source_to_target'.")
    dev = x.device
    xf = x.squeeze(1) if x.dim() == 3 and x.size(1) == 1 else x
    n_total = int(xf.size(0))
    if n_total == 0 or int(k) <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=dev)

    with torch.autocast(device_type=dev.type, enabled=False):
        xf32 = xf.float()
        if batch is None:
            return _knn_unbatched(xf32, k, loop=loop)
        batch_l = batch.long()
        n_batches = int(batch_l.max().item()) + 1
        counts = torch.bincount(batch_l, minlength=n_batches)
        c_max = int(counts.max().item())
        if c_max == 0:
            return torch.empty((2, 0), dtype=torch.long, device=dev)
        is_sorted = bool((batch_l[1:] >= batch_l[:-1]).all().item()) if n_total > 1 else True
        if c_max <= 256:
            return _knn_batched_compact(
                xf32, batch_l, counts, k=k, c_max=c_max, loop=loop, is_sorted=is_sorted
            )
        return _knn_batched_large(xf32, batch_l, counts, k=k, loop=loop, is_sorted=is_sorted)


def ensure_torch_scatter_shim() -> None:
    try:
        import torch_scatter  # noqa: F401

        return
    except ImportError:
        pass
    mod = types.ModuleType("torch_scatter")
    mod.scatter_add = scatter_add_pt  # type: ignore[attr-defined]
    mod.scatter_sum = scatter_add_pt  # type: ignore[attr-defined]
    mod.scatter_mean = scatter_mean_pt  # type: ignore[attr-defined]
    mod.scatter_max = scatter_max_pt  # type: ignore[attr-defined]
    mod.scatter = scatter_pt  # type: ignore[attr-defined]
    sys.modules["torch_scatter"] = mod
    sys.modules["torch_scatter.scatter"] = mod


def _build_pyg_point_conv() -> type[nn.Module]:
    class PointConv(nn.Module):
        def __init__(
            self,
            local_nn: nn.Module | None = None,
            global_nn: nn.Module | None = None,
            add_self_loops: bool = True,
        ) -> None:
            super().__init__()
            _ = add_self_loops
            self.local_nn = local_nn
            self.global_nn = global_nn

        def forward(
            self, x: torch.Tensor | None, pos: torch.Tensor, edge_index: torch.Tensor
        ) -> torch.Tensor:
            src, dst = edge_index[0], edge_index[1]
            rel = pos[src] - pos[dst]
            msg = torch.cat([x[src], rel], dim=-1) if x is not None else rel
            if self.local_nn is not None:
                msg = self.local_nn(msg)
            out = scatter_amax_values_pt(msg, dst, dim=0, dim_size=pos.size(0))
            if self.global_nn is not None:
                out = self.global_nn(out)
            return out

    return PointConv


def _knn_interpolate_pt(
    x: torch.Tensor,
    pos_x: torch.Tensor,
    pos_y: torch.Tensor,
    batch_x: torch.Tensor | None = None,
    batch_y: torch.Tensor | None = None,
    *,
    k: int = 3,
) -> torch.Tensor:
    _ = batch_x, batch_y
    with torch.autocast(device_type=pos_x.device.type, enabled=False):
        kk = min(int(k), pos_x.size(0))
        d2_top, nb = None, None
        if pos_x.is_cuda and pos_x.shape[-1] == 3 and pos_y.shape[-1] == 3:
            from genre.kernels.geom import knn_3d_streaming_triton

            tri_k = knn_3d_streaming_triton(pos_y, pos_x, kk)
            if tri_k is not None:
                d2_top, nb = tri_k
        if d2_top is None or nb is None:
            d = torch.cdist(
                pos_y.float(), pos_x.float(), compute_mode="donot_use_mm_for_euclid_dist"
            )
            d_top, nb = torch.topk(d, k=kk, dim=1, largest=False)
            d2_top = d_top.pow(2)
        w = 1.0 / (d2_top + 1e-16)
        w = (w / w.sum(dim=1, keepdim=True)).to(x.dtype)
    return (x[nb] * w.unsqueeze(-1)).sum(dim=1)


def ensure_pyg_shim() -> None:
    ensure_torch_scatter_shim()
    try:
        import torch_geometric.nn  # noqa: F401

        return
    except ImportError:
        pass

    class Data:
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def global_max_pool(
        x: torch.Tensor, batch: torch.Tensor, size: int | None = None
    ) -> torch.Tensor:
        dim_size = (
            int(size)
            if size is not None
            else (int(batch.max().item()) + 1 if batch.numel() > 0 else 0)
        )
        return scatter_amax_values_pt(x, batch, dim=0, dim_size=dim_size)

    point_conv_cls = _build_pyg_point_conv()
    pyg = types.ModuleType("torch_geometric")
    pyg_nn = types.ModuleType("torch_geometric.nn")
    pyg_data = types.ModuleType("torch_geometric.data")
    pyg_nn.PointConv = point_conv_cls  # type: ignore[attr-defined]
    pyg_nn.PPFConv = point_conv_cls  # type: ignore[attr-defined]
    pyg_nn.global_max_pool = global_max_pool  # type: ignore[attr-defined]
    pyg_nn.radius = radius_pt  # type: ignore[attr-defined]
    pyg_nn.knn_graph = knn_graph_pt  # type: ignore[attr-defined]
    pyg_nn.knn_interpolate = _knn_interpolate_pt  # type: ignore[attr-defined]
    pyg_data.Data = Data  # type: ignore[attr-defined]
    pyg.nn = pyg_nn  # type: ignore[attr-defined]
    pyg.data = pyg_data  # type: ignore[attr-defined]
    sys.modules["torch_geometric"] = pyg
    sys.modules["torch_geometric.nn"] = pyg_nn
    sys.modules["torch_geometric.data"] = pyg_data


def ensure_theseus_shim() -> None:
    if "theseus" in sys.modules:
        return
    th_mod = types.ModuleType("theseus")
    th_geo = types.ModuleType("theseus.geometry")
    th_geo.SO3 = object  # type: ignore[attr-defined]
    th_mod.SO3 = object  # type: ignore[attr-defined]
    th_mod.geometry = th_geo  # type: ignore[attr-defined]
    sys.modules["theseus"] = th_mod
    sys.modules["theseus.geometry"] = th_geo


class _ScipyKDTreeStub:
    """Lightweight scipy-backed drop-in for `vgn.ConvONets.utils.libkdtree.KDTree`."""

    def __init__(self, data: Any, leafsize: int = 16) -> None:
        from scipy.spatial import cKDTree

        self._tree = cKDTree(data, leafsize=leafsize)

    def query(self, x: Any, k: int = 1, **kwargs: Any) -> Any:
        return self._tree.query(x, k=k, **kwargs)


def ensure_giga_stubs() -> None:
    import numpy as np

    ensure_torch_scatter_shim()
    for alias, builtin in (("int", int), ("float", float), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, builtin)
    for mod_name, attr_name, val in (
        ("vgn.ConvONets.utils.libmcubes", "marching_cubes", None),
        ("vgn.ConvONets.utils.libmise", "MISE", object),
        ("vgn.ConvONets.utils.libsimplify", "simplify_mesh", None),
        ("vgn.ConvONets.utils.libkdtree", "KDTree", _ScipyKDTreeStub),
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            setattr(m, attr_name, val)
            sys.modules[mod_name] = m
