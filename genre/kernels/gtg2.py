"""Fused Triton CUDA neighbor max-aggregation kernels for GtG 2.0 MaxSAGE layers.

Avoids materializing `(E, C)` gathered edge feature tensors (`x[src]`) and replaces
generic `scatter_reduce_("amax")` with a reusable per-node adjacency table across all
MaxSAGE layers while remaining bit-exact with PyTorch's `scatter_reduce_("amax")` in
both forward and backward (including tie division and NaN propagation).
"""

from __future__ import annotations

from typing import NamedTuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


class NeighborTable(NamedTuple):
    indices: torch.Tensor
    counts: torch.Tensor


if triton is not None:

    @triton.jit
    def _max_with_nan(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _store_neighbors(
        source, target, counts, indices, edges, width: tl.constexpr, block: tl.constexpr
    ):
        edge = tl.program_id(0) * block + tl.arange(0, block)
        active = edge < edges
        src = tl.load(source + edge, active, 0).to(tl.int32)
        dst = tl.load(target + edge, active, 0).to(tl.int32)
        slot = tl.atomic_add(counts + dst, 1, mask=active, sem="relaxed")
        tl.store(indices + dst * width + slot, src, active)

    @triton.jit
    def _pool_neighbors(
        values,
        indices,
        counts,
        output,
        winners,
        nodes,
        channels: tl.constexpr,
        width: tl.constexpr,
        block_rows: tl.constexpr,
        block_edges: tl.constexpr,
        block_channels: tl.constexpr,
        save_winners: tl.constexpr,
    ):
        rows = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
        cols = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
        counts_per_row = tl.load(counts + rows, rows < nodes, 0)
        max_count = tl.max(counts_per_row, axis=0)
        largest = tl.full((block_rows, block_channels), float("-inf"), tl.float32)
        if save_winners:
            ties = tl.full((block_rows, block_channels), 0, tl.int32)
        for begin in range(0, max_count, block_edges):
            edges = begin + tl.arange(0, block_edges)
            valid_edge = edges[None, :] < counts_per_row[:, None]
            source = tl.load(indices + rows[:, None] * width + edges[None, :], valid_edge, 0)
            entries = tl.load(
                values + source[:, :, None] * channels + cols[None, None, :],
                valid_edge[:, :, None] & (cols[None, None, :] < channels),
                float("-inf"),
            ).to(tl.float32)
            tile_max = tl.reduce(entries, axis=1, combine_fn=_max_with_nan)
            new_max = _max_with_nan(largest, tile_max)
            if save_winners:
                tile_ties = tl.sum(
                    (valid_edge[:, :, None] & (entries == tile_max[:, None, :])).to(tl.int32),
                    axis=1,
                )
                ties = tl.where(largest == new_max, ties, 0) + tl.where(
                    tile_max == new_max, tile_ties, 0
                )
            largest = new_max
        active = (rows[:, None] < nodes) & (cols[None, :] < channels)
        offsets = rows[:, None] * channels + cols[None, :]
        if save_winners:
            ties += (largest == float("-inf")).to(tl.int32)
            tl.store(output + offsets, largest, active)
            tl.store(winners + offsets, ties, active)
        else:
            tl.store(output + offsets, tl.where(largest == float("-inf"), 0.0, largest), active)

    @triton.jit
    def _neighbor_edge_grads(
        values,
        source,
        target,
        maximum,
        shares,
        output,
        edges,
        channels: tl.constexpr,
        block_edges: tl.constexpr,
        block_channels: tl.constexpr,
    ):
        rows = tl.program_id(0) * block_edges + tl.arange(0, block_edges)
        cols = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
        active = (rows[:, None] < edges) & (cols[None, :] < channels)
        src = tl.load(source + rows, rows < edges, 0).to(tl.int32)
        dst = tl.load(target + rows, rows < edges, 0).to(tl.int32)
        value = tl.load(values + src[:, None] * channels + cols[None, :], active, 0).to(tl.float32)
        dst_offsets = dst[:, None] * channels + cols[None, :]
        largest = tl.load(maximum + dst_offsets, active, 0).to(tl.float32)
        share = tl.load(shares + dst_offsets, active, 0).to(tl.float32)
        contribution = share * (value == largest).to(tl.float32)
        tl.store(output + rows[:, None] * channels + cols[None, :], contribution, active)

    @triton.jit
    def _pairwise_sqdist_3d_kernel(
        pts_ptr,
        out_ptr,
        n_slots,
        BLOCK_I: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Exact tiled squared Euclidean distance `(B, N, 3) -> (B, N, N)`."""
        b = tl.program_id(0)
        i = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
        j = tl.arange(0, BLOCK_N)
        valid_i = i < n_slots
        valid_j = j < n_slots

        base_p = b * n_slots * 3
        xi = tl.load(pts_ptr + base_p + i * 3 + 0, mask=valid_i, other=0.0).to(tl.float32)
        yi = tl.load(pts_ptr + base_p + i * 3 + 1, mask=valid_i, other=0.0).to(tl.float32)
        zi = tl.load(pts_ptr + base_p + i * 3 + 2, mask=valid_i, other=0.0).to(tl.float32)

        xj = tl.load(pts_ptr + base_p + j * 3 + 0, mask=valid_j, other=0.0).to(tl.float32)
        yj = tl.load(pts_ptr + base_p + j * 3 + 1, mask=valid_j, other=0.0).to(tl.float32)
        zj = tl.load(pts_ptr + base_p + j * 3 + 2, mask=valid_j, other=0.0).to(tl.float32)

        dx = xi[:, None] - xj[None, :]
        dy = yi[:, None] - yj[None, :]
        dz = zi[:, None] - zj[None, :]
        d2 = dx * dx + dy * dy + dz * dz
        out_off = (b * n_slots + i[:, None]) * n_slots + j[None, :]
        tl.store(out_ptr + out_off, d2, mask=valid_i[:, None] & valid_j[None, :])


def prepare_neighbor_table(
    source: torch.Tensor,
    target: torch.Tensor,
    nodes: int,
    points_per_grasp: int,
    *,
    knn_k: int = 5,
) -> NeighborTable | None:
    """Build a per-node incoming-neighbor table on CUDA (returns None when unavailable)."""
    if triton is None or not source.is_cuda or torch.version.hip is not None:
        return None
    width = int(points_per_grasp) + int(knn_k)
    counts = torch.zeros(nodes, dtype=torch.int32, device=source.device)
    indices = torch.empty((nodes, width), dtype=torch.int32, device=source.device)
    if source.numel():
        _store_neighbors[(triton.cdiv(source.numel(), 256),)](
            source,
            target,
            counts,
            indices,
            source.numel(),
            width,
            256,
        )
    return NeighborTable(indices, counts)


def _maximum_neighbors(
    features: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
    winners: torch.Tensor | None = None,
) -> torch.Tensor:
    nodes, channels = features.shape
    result = torch.empty_like(features)
    if nodes:
        _pool_neighbors[(triton.cdiv(nodes, 4), triton.cdiv(channels, 32))](
            features,
            indices,
            counts,
            result,
            winners,
            nodes,
            channels,
            indices.shape[1],
            4,
            16,
            32,
            winners is not None,
        )
    return result


class _MaximumNeighbors(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        features: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        w_dtype = torch.uint8 if indices.shape[1] < 255 else torch.int32
        winners = torch.empty_like(features, dtype=w_dtype)
        maximum = _maximum_neighbors(features, indices, counts, winners)
        ctx.save_for_backward(features, source, target, maximum, winners)
        return maximum.masked_fill(maximum == -torch.inf, 0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        features, source, target, maximum, winners = ctx.saved_tensors
        channels = features.shape[1]
        edges = source.numel()
        grad_input = torch.zeros_like(features)
        if edges:
            shares = grad_output.masked_fill(maximum == -torch.inf, 0) / winners
            grad_edges = features.new_empty((edges, channels))
            _neighbor_edge_grads[(triton.cdiv(edges, 16), triton.cdiv(channels, 32))](
                features,
                source,
                target,
                maximum,
                shares.contiguous(),
                grad_edges,
                edges,
                channels,
                16,
                32,
            )
            grad_input.index_put_((source,), grad_edges, accumulate=True)
        return grad_input, None, None, None, None


def pairwise_sqdist_3d_cuda(xyz: torch.Tensor) -> torch.Tensor | None:
    """Fast exact tiled squared pairwise distance `(B, N, 3) -> (B, N, N)` on CUDA via Triton."""
    if triton is None or not xyz.is_cuda or torch.version.hip is not None:
        return None
    bsz, n_slots, dim = xyz.shape
    if dim != 3 or bsz == 0 or n_slots == 0 or n_slots > 512:
        return None
    pts = xyz.float().contiguous()
    out = torch.empty((bsz, n_slots, n_slots), dtype=torch.float32, device=xyz.device)
    block_i = 16
    block_n = triton.next_power_of_2(max(16, int(n_slots)))
    _pairwise_sqdist_3d_kernel[(bsz, triton.cdiv(n_slots, block_i))](
        pts, out, int(n_slots), BLOCK_I=block_i, BLOCK_N=block_n
    )
    return out


def maximum_neighbors(features: torch.Tensor, table: NeighborTable) -> torch.Tensor:
    return _maximum_neighbors(features.contiguous(), table.indices, table.counts)


def training_maximum_neighbors(
    features: torch.Tensor,
    table: NeighborTable,
    source: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    return _MaximumNeighbors.apply(
        features.contiguous(),
        table.indices,
        table.counts,
        source,
        target,
    )
