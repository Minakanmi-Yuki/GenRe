"""Grasp the Graph 2.0 (GtG 2.0) dual-box MaxSAGE graph scorer (`mode: trainable`).

References:
    - Rashidi et al., "Grasp the Graph 2.0: Graph Neural Networks for 6-DoF Grasp Pose
      Quality Evaluation", arXiv:2505.02664, 2025.
    - Official repo: https://github.com/Ali-Rashidi/GtG2 (`external/GtG2`)
    - Dual-box geometry & MaxSAGE architecture:
      Inner box `[0, 0.06] x [-w/2, w/2] x [-0.015, 0.015]` front-aligned to candidate `depth`,
      outer box expanded by `3cm` excluding inner points, independent `70+70` FPS, `5-D` node
      features `[x, y, z, is_inner, is_outer]`, undirected `k=5` kNN graph, 3-layer `MaxSAGE`,
      gated residual attention, graph max pooling, and configurable `ensemble_size` (`1` or `5`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation
from genre.kernels.crops import crop_gtg2_dual_boxes_batch
from genre.kernels.pointnet2 import SafeBatchNorm1d
from genre.models.base import TorchScorer, register_scorer
from genre.models.graph._gtg_neighbor_pool import (
    NeighborTable,
    maximum_neighbors,
    pairwise_sqdist_3d_cuda,
    prepare_neighbor_table,
    training_maximum_neighbors,
)
from genre.models.heads import ScorerHeadBundle


def _gtg_mlp(
    widths: tuple[int, ...],
    *,
    last_relu: bool = True,
    last_bn: bool | None = None,
) -> nn.Sequential:
    use_last_bn = last_relu if last_bn is None else bool(last_bn)
    layers: list[nn.Module] = []
    for idx, (in_c, out_c) in enumerate(zip(widths, widths[1:], strict=False)):
        is_last = idx == len(widths) - 2
        layers.append(nn.Linear(in_c, out_c))
        if use_last_bn or not is_last:
            layers.append(SafeBatchNorm1d(out_c))
        if last_relu or not is_last:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


@torch.no_grad()
def build_gtg2_knn_edges(
    cloud: Tensor,
    mask: Tensor,
    *,
    k: int = 5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct undirected `k=5` kNN edges over valid nodes of each candidate's graph."""
    bsz, n_slots = mask.shape
    with torch.autocast(device_type=cloud.device.type, enabled=False):
        xyz = cloud[..., :3].float()
        dists = pairwise_sqdist_3d_cuda(xyz)
        if dists is None:
            dists = torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
        dists.masked_fill_(~mask[:, None, :], float("inf"))
        dists.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        d_top, nb = dists.topk(min(int(k), n_slots), dim=-1, largest=False)
        has_edge = mask[:, :, None] & torch.isfinite(d_top)

    packed_idx = (mask.reshape(-1).long().cumsum(0) - 1).reshape_as(mask)
    src = packed_idx[:, :, None].expand_as(nb)[has_edge]
    dst = packed_idx.gather(1, nb.flatten(1)).reshape_as(nb)[has_edge]
    graph_ids = torch.arange(bsz, device=mask.device)[:, None].expand_as(mask)[mask]
    return (
        torch.cat((src, dst), dim=0),
        torch.cat((dst, src), dim=0),
        graph_ids,
    )


def _max_scatter_nodes(values: Tensor, group: Tensor, group_count: int) -> Tensor:
    if group.numel() == 0:
        return values.new_zeros((group_count, values.shape[-1]))
    out = values.new_full((group_count, values.shape[-1]), float("-inf"))
    out.scatter_reduce_(
        0, group[:, None].expand_as(values), values, reduce="amax", include_self=True
    )
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


class MaxSAGELayer(nn.Module):
    """GraphSAGE layer with elementwise max neighborhood aggregation."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.neighbors = nn.Linear(width, width)
        self.root = nn.Linear(width, width, bias=False)
        self.norm = SafeBatchNorm1d(width)

    def forward(
        self,
        x: Tensor,
        src: Tensor,
        dst: Tensor,
        neighbors: NeighborTable | None = None,
    ) -> Tensor:
        if neighbors is None:
            agg = _max_scatter_nodes(x[src], dst, x.shape[0])
        elif torch.is_grad_enabled() and x.requires_grad:
            agg = training_maximum_neighbors(x, neighbors, src, dst)
        else:
            agg = maximum_neighbors(x, neighbors)
        return F.relu(self.norm(self.neighbors(agg) + self.root(x)), inplace=True)


class GtG2Member(nn.Module):
    """Single GtG 2.0 GNN member (`node_encoder -> MaxSAGE -> gated attn -> max pool -> heads`)."""

    def __init__(
        self,
        *,
        hidden_width: int = 64,
        predictor_widths: tuple[int, int] = (256, 128),
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        w = int(hidden_width)
        p1, p2 = int(predictor_widths[0]), int(predictor_widths[1])
        self.output_dim = p2
        self.node_encoder = _gtg_mlp((5, w, w), last_relu=False, last_bn=True)
        self.layers = nn.ModuleList(MaxSAGELayer(w) for _ in range(int(num_layers)))
        self.attention = _gtg_mlp((w, w, w, w), last_relu=False)
        self.gate = nn.Linear(w, w)
        self.bias = nn.Linear(w, w)
        self.predictor = _gtg_mlp((w, p1, p2))
        self.heads = ScorerHeadBundle(p2, dropout=dropout)

    def forward(
        self,
        packed_nodes: Tensor,
        src: Tensor,
        dst: Tensor,
        graph_ids: Tensor,
        *,
        num_graphs: int,
        score_only: bool = False,
        neighbors: NeighborTable | None = None,
        mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        x = self.node_encoder(packed_nodes)
        for layer in self.layers:
            x = layer(x, src, dst, neighbors=neighbors)
        h = self.attention(x)
        x = torch.tanh(self.gate(h)) * (self.bias(h) + x)
        if mask is not None and num_graphs > 0:
            dense = x.new_full((num_graphs, mask.shape[1], x.shape[-1]), float("-inf"))
            dense[mask] = x
            pooled = dense.amax(dim=1)
            pooled = torch.where(torch.isinf(pooled), torch.zeros_like(pooled), pooled)
        else:
            pooled = _max_scatter_nodes(x, graph_ids, num_graphs)
        feat = self.predictor(pooled)
        return self.heads(feat, score_only=score_only)


@dataclass(frozen=True)
class _GtG2Config:
    hidden_width: int = 64
    predictor_widths: tuple[int, int] | list[int] = (256, 128)
    num_layers: int = 3
    knn_k: int = 5
    ensemble_size: int = 1
    c2_augment: bool = False
    gripper_depth: float = 0.06
    gripper_height: float = 0.03
    bound_size: float = 0.03
    max_inner: int = 70
    max_outer: int = 70
    voxel_size: float = 0.005
    dropout: float = 0.1
    batch_size: int = 256
    use_fused_neighbors: bool = True


_GTG2_PARAM_KEYS: frozenset[str] = frozenset(_GtG2Config.__dataclass_fields__)


@register_scorer("gtg2")
class GtG2Scorer(TorchScorer):
    """Grasp the Graph 2.0 scorer supporting single-model and deep ensemble training/inference."""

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
        unknown = sorted(set(params) - _GTG2_PARAM_KEYS)
        if unknown:
            raise TypeError(f"GtG2Scorer got unexpected keyword argument(s): {unknown}")
        cfg = _GtG2Config(**params)
        pw = tuple(int(v) for v in cfg.predictor_widths)
        if len(pw) != 2:
            raise ValueError(f"Expected 2 predictor_widths entries, got {cfg.predictor_widths!r}")

        self.knn_k = int(cfg.knn_k)
        self.ensemble_size = int(cfg.ensemble_size)
        if self.ensemble_size < 1:
            raise ValueError(f"gtg2: ensemble_size must be >= 1, got {cfg.ensemble_size}")
        self.c2_augment = bool(cfg.c2_augment)
        self.gripper_depth = float(cfg.gripper_depth)
        self.gripper_height = float(cfg.gripper_height)
        self.bound_size = float(cfg.bound_size)
        self.max_inner = int(cfg.max_inner)
        self.max_outer = int(cfg.max_outer)
        self.voxel_size = float(cfg.voxel_size)
        self.batch_size = int(cfg.batch_size)
        self.use_fused_neighbors = bool(cfg.use_fused_neighbors)
        if self.batch_size < 1:
            raise ValueError(f"gtg2: batch_size must be >= 1, got {cfg.batch_size}")

        self.members = nn.ModuleList(
            GtG2Member(
                hidden_width=int(cfg.hidden_width),
                predictor_widths=(pw[0], pw[1]),
                num_layers=int(cfg.num_layers),
                dropout=float(cfg.dropout),
            )
            for _ in range(self.ensemble_size)
        )
        self._finalize_no_ots_init(checkpoint)

    def _maybe_c2_flip_nodes(self, packed_base: Tensor, graph_ids: Tensor, n_graphs: int) -> Tensor:
        if not (self.training and self.c2_augment) or packed_base.numel() == 0:
            return packed_base
        flip_g = torch.rand((n_graphs,), device=packed_base.device) < 0.5
        flip_node = flip_g[graph_ids].unsqueeze(-1)
        return torch.cat(
            [
                packed_base[:, :1],
                torch.where(flip_node, -packed_base[:, 1:3], packed_base[:, 1:3]),
                packed_base[:, 3:],
            ],
            dim=-1,
        )

    def preferred_obs_voxel_size(self) -> float | None:
        return self.voxel_size if self.voxel_size > 0 else None

    def _forward_chunk(self, cloud: Tensor, mask: Tensor, *, score_only: bool) -> dict[str, Tensor]:
        src, dst, graph_ids = build_gtg2_knn_edges(cloud, mask, k=self.knn_k)
        packed_base = cloud[mask]
        n_graphs = int(cloud.shape[0])
        neighbors = (
            prepare_neighbor_table(
                src, dst, int(packed_base.shape[0]), int(mask.shape[1]), knn_k=self.knn_k
            )
            if self.use_fused_neighbors
            else None
        )
        pool_mask = mask if self.use_fused_neighbors else None

        if self.ensemble_size == 1:
            nodes_in = self._maybe_c2_flip_nodes(packed_base, graph_ids, n_graphs)
            return self.members[0](
                nodes_in,
                src,
                dst,
                graph_ids,
                num_graphs=n_graphs,
                score_only=score_only,
                neighbors=neighbors,
                mask=pool_mask,
            )

        member_outs = [
            member(
                self._maybe_c2_flip_nodes(packed_base, graph_ids, n_graphs),
                src,
                dst,
                graph_ids,
                num_graphs=n_graphs,
                score_only=score_only,
                neighbors=neighbors,
                mask=pool_mask,
            )
            for member in self.members
        ]
        return {
            key: torch.stack([mo[key] for mo in member_outs], dim=0).mean(dim=0)
            for key in member_outs[0]
        }

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            empty = torch.zeros(
                (0, self.members[0].output_dim), dtype=torch.float32, device=self.device
            )
            return self.members[0].heads(empty, score_only=score_only)

        cached_vox = (
            obs.cached_voxel_points(voxel_size=self.voxel_size, workspace_margin=0.0)
            if self.voxel_size > 0
            else None
        )
        scene_pts = cached_vox if cached_vox is not None else obs.scene_points(workspace_margin=0.0)
        pre_vox = cached_vox is not None

        cloud, mask = crop_gtg2_dual_boxes_batch(
            scene_pts,
            poses_15d,
            gripper_depth=self.gripper_depth,
            gripper_height=self.gripper_height,
            bound_size=self.bound_size,
            max_inner=self.max_inner,
            max_outer=self.max_outer,
            voxel_size=self.voxel_size,
            device=self.device,
            pre_voxelized=pre_vox,
        )

        eff_bs = (
            max(self.batch_size, 2048)
            if (self.device.type == "cuda" and not self.training)
            else self.batch_size
        )
        if n <= eff_bs:
            return self._forward_chunk(cloud, mask, score_only=score_only)

        chunk_dicts = [
            self._forward_chunk(
                cloud[st : st + eff_bs], mask[st : st + eff_bs], score_only=score_only
            )
            for st in range(0, n, eff_bs)
        ]
        return {k: torch.cat([cd[k] for cd in chunk_dicts], dim=0) for k in chunk_dicts[0]}
