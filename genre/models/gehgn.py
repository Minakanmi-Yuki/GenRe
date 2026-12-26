"""Full Geometric Equivariant Heterogeneous Graph Network (GE-HGN) grasp scorer.

Implements the canonical parallel-jaw C2-equivariant local geometry encoder,
antipodal cross-jaw interaction layer (`AntipodalCrossGraph`), four-part jaw
cross-attention readout, and inference-time zero-retrain per-frame camera-distance
centering (`center`).

Training (`model.train()`) keeps raw `||t||` unchanged for full checkpoint
compatibility; inference (`model.eval()`) always applies per-frame centering to
the scalar `translation_norm` fed into the jaw encoder while leaving 3D crops
and viewing directions untouched.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation
from genre.kernels.crops import crop_gtg2_dual_boxes_batch
from genre.kernels.gehgn import (
    can_use_gehgn_triton,
    fused_jaw_packed_attention,
    fused_layernorm_gelu,
    fused_linear_ln_gelu,
    fused_local_graph_aggr,
    fused_local_graph_stack,
    fused_part_interaction_attn4,
    gehgn_antipodal_infer_cuda,
    gehgn_dense_geometry_infer_cuda,
    gehgn_jaw_readout_infer_cuda,
    gehgn_local_mp_infer_cuda,
    gehgn_point_encoder_infer_cuda,
    resolve_gehgn_chunk_size,
)
from genre.kernels.gehgn_pack import pack_encoder_weights
from genre.models._gehgn_geom import (
    GEHGNGeomConfig,
    GEHGNGeometry,
    _compute_centered_t_norm,
    box_sdf,
    build_gehgn_geometry,
)
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle

__all__ = [
    "GEHGNGeomConfig",
    "GEHGNGeometry",
    "box_sdf",
    "build_gehgn_geometry",
    "_compute_centered_t_norm",
    "AntipodalCrossGraph",
    "GEHGNIntraEncoder",
    "GEHGNScorer",
]

_SCORER_DEFAULTS: dict[str, Any] = {
    "width": 104,
    "head_hidden": 112,
    "num_layers": 3,
    "knn_k": 8,
    "use_antipodal": True,
    "k_opp": 4,
    "privileged_mode": "amodal_cad",
    "amodal_cache_dir": None,
    "amodal_teacher_weight": 1.0,
    "amodal_jaw_weight": 0.2,
    "amodal_phys_weight": 0.1,
    "c2_augment": False,
    "train_center_t_norm": False,
    "gripper_depth": 0.06,
    "gripper_height": 0.03,
    "bound_size": 0.03,
    "max_inner": 70,
    "max_outer": 70,
    "voxel_size": 0.005,
    "dropout": 0.1,
    "batch_size": 256,
    "use_fused_kernels": True,
}


def _resolve_infer_work_dtype(device: torch.device, param_dtype: torch.dtype) -> torch.dtype:
    if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return param_dtype


def _tensor_version_key(tensor: Tensor) -> tuple[int, int]:
    """Return `(data_ptr, version)` safe for inference tensors under `torch.inference_mode()`."""
    return (tensor.data_ptr(), -1 if tensor.is_inference() else int(tensor._version))


class _LocalGraphLayer(nn.Module):
    """Edge-gated mean+max message passing block with residual LayerNorm+GELU update."""

    def __init__(self, width: int, *, use_fused_kernels: bool = True) -> None:
        super().__init__()
        self.use_fused_kernels = bool(use_fused_kernels)
        self.node_gate = nn.Linear(width, 2 * width, bias=False)
        self.edge_gate = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.update = nn.Linear(3 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        nodes: Tensor,
        edges: Tensor,
        indices: Tensor,
        valid: Tensor,
        *,
        missing_mean: Tensor | None = None,
        update_mask: Tensor | None = None,
    ) -> Tensor:
        source, neighbor = self.node_gate(nodes).chunk(2, dim=-1)
        val, edge_bias = self.value(nodes), self.edge_gate(edges)
        if self.use_fused_kernels:
            mean, maximum = fused_local_graph_aggr(
                source, neighbor, val, edges, edge_bias, indices, valid, missing_mean=missing_mean
            )
            cat_feat = torch.cat((nodes, mean, maximum), dim=-1)
            residual = fused_layernorm_gelu(
                self.update(cat_feat),
                self.norm.weight,
                self.norm.bias,
                self.norm.eps,
                apply_gelu=True,
            )
        else:
            gate = (source[:, None] + neighbor[indices] + edge_bias).sigmoid()
            messages = gate * (val[indices] + edges)
            count = valid.sum(1, keepdim=True)
            mean = messages.masked_fill(~valid[..., None], 0.0).sum(1) / count.clamp_min(1)
            maximum = (
                messages.masked_fill(~valid[..., None], float("-inf"))
                .amax(1)
                .masked_fill(count == 0, 0.0)
            )
            if missing_mean is not None:
                mean = torch.where(valid.any(1, keepdim=True), mean, missing_mean.to(mean.dtype))
            residual = F.gelu(self.norm(self.update(torch.cat((nodes, mean, maximum), dim=-1))))
        if update_mask is not None:
            residual = residual * update_mask[:, None].to(residual.dtype)
        return nodes + residual


def _compact_antipodal_chunks(
    inner_idx: Tensor, chunk_bounds: tuple[tuple[int, int], ...] | None, n_in: int
) -> tuple[tuple[int, int], ...] | None:
    if n_in <= 32768 or chunk_bounds is None or not inner_idx.is_cuda:
        return None
    b_ends = torch.tensor(
        [r1 for _, r1 in chunk_bounds[:-1]], dtype=torch.long, device=inner_idx.device
    )
    ab: list[tuple[int, int]] = []
    prev = 0
    for s in torch.searchsorted(inner_idx, b_ends, side="left").tolist():
        si = int(s)
        if prev < si < n_in:
            ab.append((prev, si))
            prev = si
    if prev < n_in:
        ab.append((prev, n_in))
    return tuple(ab) if len(ab) > 1 else None


class AntipodalCrossGraph(nn.Module):
    """Cross-jaw antipodal message passing over opposite-side inner contact pairs."""

    def __init__(self, width: int, *, use_fused_kernels: bool = True) -> None:
        super().__init__()
        self.use_fused_kernels = bool(use_fused_kernels)
        self.edge_encoder = nn.Sequential(
            nn.Linear(9, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.layer = _LocalGraphLayer(width, use_fused_kernels=self.use_fused_kernels)
        self.no_opp_token = nn.Parameter(torch.zeros(width))

    def forward(self, nodes: Tensor, geometry: GEHGNGeometry) -> Tensor:
        if geometry.antipodal is None:
            raise ValueError("AntipodalCrossGraph requires geometry.antipodal to be populated.")
        indices, valid, features = geometry.antipodal
        inner = geometry.point[:, 11] > 0.5
        edge_dtype = self.edge_encoder[0].weight.dtype
        if not self.use_fused_kernels:
            edges = self.edge_encoder(features.to(edge_dtype))
            return self.layer(
                nodes, edges, indices, valid, missing_mean=self.no_opp_token, update_mask=inner
            )
        inner_idx = inner.nonzero(as_tuple=False).flatten()
        n_in = int(inner_idx.numel())
        valid_in = valid.index_select(0, inner_idx)
        k_opp = int(valid_in.size(1))
        if n_in > 0:
            global_to_in = torch.zeros((len(nodes),), dtype=torch.long, device=nodes.device)
            global_to_in[inner_idx] = torch.arange(n_in, dtype=torch.long, device=nodes.device)
            indices_in = global_to_in[indices.index_select(0, inner_idx)]
        else:
            indices_in = indices.new_empty((0, k_opp))
        valid_pos = valid_in.reshape(-1).nonzero(as_tuple=False).flatten()
        n_valid = int(valid_pos.numel())
        edge_id = torch.full((n_in * k_opp,), -1, dtype=torch.int32, device=nodes.device)
        if n_valid > 0:
            feat_valid = (
                features.index_select(0, inner_idx).reshape(-1, 9).index_select(0, valid_pos)
            )
            edge_id[valid_pos] = torch.arange(n_valid, dtype=torch.int32, device=nodes.device)
        else:
            feat_valid = features.new_empty((0, 9))
        lin0, ln1, _, lin3 = self.edge_encoder
        h_valid = fused_linear_ln_gelu(
            feat_valid.to(edge_dtype), lin0.weight, lin0.bias, ln1.weight, ln1.bias, ln1.eps
        )
        out = fused_local_graph_stack(
            nodes.index_select(0, inner_idx),
            h_valid,
            lin3,
            [self.layer],
            indices_in,
            valid_in,
            missing_mean=self.no_opp_token,
            edge_id=edge_id.view(n_in, k_opp),
            chunk_bounds=_compact_antipodal_chunks(inner_idx, geometry.chunk_bounds, n_in),
        )
        return nodes.index_copy(0, inner_idx, out.to(nodes.dtype))


class _JawReadout(nn.Module):
    """C2-equivariant 4-part jaw cross-attention readout ([left, right, palm, center])."""

    heads = 4

    def __init__(self, width: int, head_hidden: int, *, use_fused_kernels: bool = True) -> None:
        super().__init__()
        if width % self.heads != 0:
            raise ValueError(f"GE-HGN width ({width}) must be divisible by {self.heads}.")
        self.use_fused_kernels = bool(use_fused_kernels)
        self.jaw_encoder = nn.Linear(9, width)
        self.jaw_type = nn.Embedding(3, width)
        self.register_buffer(
            "part_types", torch.tensor([0, 0, 1, 2], dtype=torch.long), persistent=False
        )
        self.relative_encoder = nn.Linear(6, width)
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.part_interaction = nn.TransformerEncoderLayer(
            width,
            nhead=self.heads,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            norm_first=True,
        )
        self.readout = nn.Sequential(
            nn.Linear(5 * width, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.GELU(),
        )
        self._rel_fold_cache: dict[tuple[Any, ...], tuple[Tensor, Tensor | None]] = {}
        self.register_load_state_dict_post_hook(self._on_load_state_dict)

    @staticmethod
    def _on_load_state_dict(module: nn.Module, incompatible_keys: Any) -> None:
        del incompatible_keys
        module._rel_fold_cache.clear()  # type: ignore[attr-defined]

    def _folded_rel(self, q_dtype: torch.dtype) -> tuple[Tensor, Tensor | None]:
        w_kv = self.key_value.weight
        w_re = self.relative_encoder.weight
        b_re = self.relative_encoder.bias
        if self.training or torch.is_grad_enabled():
            w_rel = (w_kv @ w_re).unflatten(0, (2, self.heads, -1))
            b_rel = (
                F.linear(b_re, w_kv).unflatten(0, (2, self.heads, -1)) if b_re is not None else None
            )
            return w_rel, b_rel
        key = (
            q_dtype,
            _tensor_version_key(w_kv),
            _tensor_version_key(w_re),
            _tensor_version_key(b_re) if b_re is not None else (0, 0),
        )
        cached = self._rel_fold_cache.get(key)
        if cached is not None:
            return cached
        if len(self._rel_fold_cache) >= 4:
            self._rel_fold_cache.clear()
        w_kv_f = w_kv.float()
        w_rel = (w_kv_f @ w_re.float()).unflatten(0, (2, self.heads, -1)).to(q_dtype).contiguous()
        b_rel = (
            F.linear(b_re.float(), w_kv_f)
            .unflatten(0, (2, self.heads, -1))
            .to(q_dtype)
            .contiguous()
            if b_re is not None
            else None
        )
        self._rel_fold_cache[key] = (w_rel, b_rel)
        return w_rel, b_rel

    def _packed_attention(
        self, query: Tensor, nodes: Tensor, geometry: GEHGNGeometry, lengths: Tensor
    ) -> Tensor:
        candidate = geometry.slots // geometry.mask.size(1)
        if not self.use_fused_kernels:
            relative = self.relative_encoder(geometry.relative.to(self.jaw_encoder.weight.dtype))
            kv = self.key_value(nodes[:, None] + relative).unflatten(-1, (2, self.heads, -1))
            key, value = kv.unbind(-3)
            logits = (query[candidate] * key).sum(-1).float() * (key.size(-1) ** -0.5)
            peak = torch.segment_reduce(logits.detach(), "max", lengths=lengths, unsafe=True)
            weights = (logits - peak[candidate]).exp()
            total = torch.segment_reduce(weights, "sum", lengths=lengths, unsafe=True)
            weighted = (weights / total[candidate].clamp_min(1e-12))[..., None] * value.float()
            return torch.segment_reduce(weighted, "sum", lengths=lengths, unsafe=True)
        kv_nodes = self.key_value(nodes).unflatten(-1, (2, self.heads, -1))
        w_rel, b_rel = self._folded_rel(query.dtype)
        return fused_jaw_packed_attention(
            query, kv_nodes, geometry.relative.to(query.dtype), w_rel, b_rel, lengths, candidate
        )

    def forward(
        self, nodes: Tensor, geometry: GEHGNGeometry, hooks: dict[str, Tensor] | None = None
    ) -> Tensor:
        dtype = self.jaw_encoder.weight.dtype
        jaws = self.jaw_encoder(geometry.jaw.to(dtype)) + self.jaw_type(self.part_types).to(dtype)
        query = self.query(jaws).unflatten(-1, (self.heads, -1))
        pooled = self._packed_attention(query, nodes, geometry, geometry.mask.sum(-1))
        jaws = jaws + self.attention_out(pooled.flatten(-2).to(jaws.dtype))
        if self.use_fused_kernels:
            left, right, palm, center = fused_part_interaction_attn4(
                jaws, self.part_interaction
            ).unbind(1)
        else:
            left, right, palm, center = self.part_interaction(jaws.transpose(0, 1)).unbind(0)
        if hooks is not None:
            half_view_y = 0.5 * geometry.jaw[:, 1, 3:4].to(left.dtype)
            midpoint, offset = (left + right) * 0.5, (right - left) * half_view_y
            hooks["jaw_vis_occ"] = torch.stack((midpoint + offset, midpoint - offset), dim=1)
        jaw_cat = torch.cat(
            (left + right, (left - right).abs(), left * right, palm, center), dim=-1
        )
        if self.use_fused_kernels:
            r0, r1 = self.readout[0], self.readout[1]
            return fused_layernorm_gelu(r0(jaw_cat), r1.weight, r1.bias, r1.eps, apply_gelu=True)
        return self.readout(jaw_cat)


class GEHGNIntraEncoder(nn.Module):
    """C2-equivariant heterogeneous graph encoder (`18-D -> Lx Local -> Antipodal -> 4-Part`)."""

    def __init__(
        self,
        *,
        width: int = 104,
        head_hidden: int = 112,
        num_layers: int = 3,
        geom_cfg: GEHGNGeomConfig | None = None,
        use_fused_kernels: bool = True,
    ) -> None:
        super().__init__()
        nl = int(num_layers)
        if nl < 1:
            raise ValueError(f"Full GE-HGN requires num_layers >= 1, got {num_layers}")
        gc = geom_cfg or GEHGNGeomConfig()
        if not gc.use_antipodal:
            raise ValueError("Full GE-HGN requires use_antipodal=True.")
        w, hh = int(width), int(head_hidden)
        self.width, self.head_hidden, self.output_dim, self.num_layers = w, hh, hh, nl
        self.geom_cfg = gc
        self.knn_k, self.use_antipodal, self.k_opp = gc.knn_k, True, gc.k_opp
        self.gripper_depth = gc.gripper_depth
        self.knn_cutoff = gc.knn_cutoff
        self.antipodal_cutoff = gc.antipodal_cutoff
        self.use_fused_kernels = bool(use_fused_kernels)

        self.point_encoder = nn.Sequential(
            nn.Linear(18, w),
            nn.LayerNorm(w),
            nn.GELU(),
            nn.Linear(w, w),
            nn.LayerNorm(w),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(10, w),
            nn.LayerNorm(w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.layers = nn.ModuleList(
            _LocalGraphLayer(w, use_fused_kernels=self.use_fused_kernels) for _ in range(nl)
        )
        self.antipodal = AntipodalCrossGraph(w, use_fused_kernels=self.use_fused_kernels)
        self.jaw_readout = _JawReadout(w, hh, use_fused_kernels=self.use_fused_kernels)
        # Eval-only pre-folded weight cache (excluded from `state_dict()`).
        self._infer_weight_cache: dict[
            torch.dtype, tuple[tuple[tuple[int, int], ...], dict[str, Any]]
        ] = {}
        self.register_load_state_dict_post_hook(self._on_load_state_dict)

    @staticmethod
    def _on_load_state_dict(module: nn.Module, incompatible_keys: Any) -> None:
        del incompatible_keys
        module._infer_weight_cache.clear()  # type: ignore[attr-defined]
        module.jaw_readout._rel_fold_cache.clear()  # type: ignore[attr-defined]

    def _param_version_sig(self) -> tuple[tuple[int, int], ...]:
        return tuple(_tensor_version_key(p) for p in self.parameters())

    def _can_use_dense_infer(self, poses: Tensor, cloud: Tensor, mask: Tensor) -> bool:
        if self.training or torch.is_grad_enabled() or not self.use_fused_kernels:
            return False
        if not can_use_gehgn_triton(poses) or cloud.ndim != 3 or cloud.size(-1) != 5:
            return False
        bsz, p_slots = int(cloud.shape[0]), int(cloud.shape[1])
        ok_shape = mask.shape == cloud.shape[:2] and poses.shape == (bsz, 15) and 0 < p_slots <= 256
        ok_cfg = (
            bsz > 0
            and 1 <= self.width <= 128
            and self.num_layers <= 7
            and 0 < self.knn_k <= 32
            and 0 < self.k_opp <= 16
        )
        pe_w = self.point_encoder[0].weight
        work_dtype = _resolve_infer_work_dtype(poses.device, pe_w.dtype)
        ok_dtype = pe_w.device == poses.device and work_dtype in (torch.float32, torch.bfloat16)
        return ok_shape and ok_cfg and ok_dtype and pe_w.dtype in (torch.float32, torch.bfloat16)

    @torch.no_grad()
    def _get_infer_weights(self, work_dtype: torch.dtype) -> dict[str, Any]:
        sig = self._param_version_sig()
        cached = self._infer_weight_cache.get(work_dtype)
        if cached is not None and cached[0] == sig:
            return cached[1]
        packed = pack_encoder_weights(self, work_dtype)
        if len(self._infer_weight_cache) >= 2:
            self._infer_weight_cache.clear()
        self._infer_weight_cache[work_dtype] = (sig, packed)
        return packed

    @torch.no_grad()
    def _forward_dense_infer(
        self,
        poses: Tensor,
        cloud: Tensor,
        mask: Tensor,
        *,
        translation_norm_override: Tensor | None = None,
    ) -> Tensor:
        work_dtype = _resolve_infer_work_dtype(poses.device, self.point_encoder[0].weight.dtype)
        pw = self._get_infer_weights(work_dtype)
        width, p_slots = int(pw["width"]), int(cloud.shape[1])
        with torch.autocast(device_type="cuda", enabled=False):
            geom = gehgn_dense_geometry_infer_cuda(
                cloud,
                mask,
                poses,
                knn_k=self.knn_k,
                use_antipodal=True,
                k_opp=self.k_opp,
                build_local_edges=True,
                gripper_depth=self.gripper_depth,
                knn_cutoff=self.knn_cutoff,
                antipodal_cutoff=self.antipodal_cutoff,
                translation_norm_override=translation_norm_override,
            )
            flags = geom["flags"]
            assert flags is not None and geom["point"] is not None and geom["jaw"] is not None
            nodes = gehgn_point_encoder_infer_cuda(
                geom["point"],
                flags,
                pw["pe0_w_t"],
                pw["pe0_b"],
                pw["pe1_w"],
                pw["pe1_b"],
                pw["pe1_eps"],
                pw["pe3_w_t"],
                pw["pe3_b"],
                pw["pe4_w"],
                pw["pe4_b"],
                pw["pe4_eps"],
                width=width,
                work_dtype=work_dtype,
            )
            assert (
                geom["edge"] is not None
                and geom["knn_idx"] is not None
                and geom["knn_valid"] is not None
            )
            nodes = gehgn_local_mp_infer_cuda(
                nodes,
                geom["edge"],
                geom["knn_idx"],
                geom["knn_valid"],
                flags,
                width=width,
                work_dtype=work_dtype,
                **pw["local"],
            )
            assert (
                geom["anti_edge"] is not None
                and geom["opp_idx"] is not None
                and geom["opp_valid"] is not None
            )
            nodes = gehgn_antipodal_infer_cuda(
                nodes,
                geom["anti_edge"],
                geom["opp_idx"],
                geom["opp_valid"],
                flags,
                width=width,
                work_dtype=work_dtype,
                **pw["antipodal"],
            )
            assert geom["relative"] is not None
            return gehgn_jaw_readout_infer_cuda(
                nodes,
                geom["jaw"],
                geom["relative"],
                flags,
                p_slots=p_slots,
                work_dtype=work_dtype,
                **pw["readout"],
            )

    def forward(
        self,
        pose_features: Tensor,
        local_cloud: Tensor,
        cloud_mask: Tensor,
        *,
        return_teacher_jaws: bool = False,
        translation_norm_override: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        if (not return_teacher_jaws) and self._can_use_dense_infer(
            pose_features, local_cloud, cloud_mask
        ):
            return self._forward_dense_infer(
                pose_features,
                local_cloud,
                cloud_mask,
                translation_norm_override=translation_norm_override,
            )
        geometry = build_gehgn_geometry(
            local_cloud,
            cloud_mask,
            pose_features,
            cfg=self.geom_cfg,
            translation_norm_override=translation_norm_override,
            use_fused_kernels=self.use_fused_kernels,
        )
        dtype = self.point_encoder[0].weight.dtype
        if self.use_fused_kernels:
            pe0, pe1, _, pe3, pe4 = self.point_encoder
            h_pt = fused_linear_ln_gelu(
                geometry.point.to(dtype), pe0.weight, pe0.bias, pe1.weight, pe1.bias, pe1.eps
            )
            nodes = fused_layernorm_gelu(pe3(h_pt), pe4.weight, pe4.bias, pe4.eps, apply_gelu=False)
            ee0, ee1, _, ee3 = self.edge_encoder
            h_edge = fused_linear_ln_gelu(
                geometry.edge.to(dtype), ee0.weight, ee0.bias, ee1.weight, ee1.bias, ee1.eps
            )
            nodes = fused_local_graph_stack(
                nodes,
                h_edge,
                ee3,
                self.layers,
                geometry.nbr_idx,
                geometry.nbr_mask,
                chunk_bounds=geometry.chunk_bounds,
            )
        else:
            nodes = self.point_encoder(geometry.point.to(dtype))
            edges = self.edge_encoder(geometry.edge.to(dtype))
            for layer in self.layers:
                nodes = layer(nodes, edges, geometry.nbr_idx, geometry.nbr_mask)
        nodes = self.antipodal(nodes, geometry)
        hooks: dict[str, Tensor] | None = {} if return_teacher_jaws else None
        features = self.jaw_readout(nodes, geometry, hooks)
        return features if hooks is None else (features, hooks)


def _parse_scorer_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(kwargs) - set(_SCORER_DEFAULTS))
    if unknown:
        raise ValueError(f"Unsupported GEHGNScorer option(s): {unknown}")
    cfg = {**_SCORER_DEFAULTS, **kwargs}
    if bool(cfg["c2_augment"]):
        raise ValueError(
            "GEHGNScorer requires external synchronized c2_augment; internal flag must be False."
        )
    if not bool(cfg["use_antipodal"]):
        raise ValueError("Full GE-HGN requires use_antipodal=True.")
    if int(cfg["num_layers"]) < 1:
        raise ValueError(f"Full GE-HGN requires num_layers >= 1, got {cfg['num_layers']}.")
    priv = str(cfg["privileged_mode"]).strip().lower()
    if priv != "amodal_cad":
        raise ValueError(f"Full GE-HGN requires privileged_mode='amodal_cad', got {priv!r}.")
    if int(cfg["batch_size"]) < 1:
        raise ValueError(f"gehgn: batch_size must be >= 1, got {cfg['batch_size']}")
    cfg["privileged_mode"] = priv
    return cfg


@register_scorer("gehgn")
class GEHGNScorer(TorchScorer):
    """Full GE-HGN scorer with CAD Amodal distillation and eval/train `t_norm` centering."""

    def __init__(
        self,
        *,
        mode: str = "trainable",
        checkpoint: str | Path | None = None,
        camera_distance_anchor: float | None = None,
        device: str | torch.device | None = None,
        paths: AssetPaths | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(mode=mode, device=device, paths=paths)
        cfg = _parse_scorer_kwargs(kwargs)
        self.camera_distance_anchor = (
            float(camera_distance_anchor) if camera_distance_anchor is not None else None
        )
        self.width = int(cfg["width"])
        self.head_hidden = int(cfg["head_hidden"])
        self.num_layers = int(cfg["num_layers"])
        self.knn_k = int(cfg["knn_k"])
        self.use_antipodal = True
        self.k_opp = int(cfg["k_opp"])
        self.privileged_mode: str = cfg["privileged_mode"]
        self.amodal_cache_dir = Path(cfg["amodal_cache_dir"]) if cfg["amodal_cache_dir"] else None
        self.amodal_teacher_weight = float(cfg["amodal_teacher_weight"])
        self.amodal_jaw_weight = float(cfg["amodal_jaw_weight"])
        self.amodal_phys_weight = float(cfg["amodal_phys_weight"])
        self.c2_augment = False
        self.train_center_t_norm = bool(cfg["train_center_t_norm"])
        self.gripper_depth = float(cfg["gripper_depth"])
        self.gripper_height = float(cfg["gripper_height"])
        self.bound_size = float(cfg["bound_size"])
        self.max_inner = int(cfg["max_inner"])
        self.max_outer = int(cfg["max_outer"])
        self.voxel_size = float(cfg["voxel_size"])
        self.use_fused_kernels = bool(cfg["use_fused_kernels"])
        self._batch_size = int(cfg["batch_size"])
        self._batch_size_locked = self._batch_size < 256

        geom_cfg = GEHGNGeomConfig(
            knn_k=self.knn_k,
            use_antipodal=True,
            k_opp=self.k_opp,
            gripper_depth=self.gripper_depth,
        )
        self.encoder = GEHGNIntraEncoder(
            width=self.width,
            head_hidden=self.head_hidden,
            num_layers=self.num_layers,
            geom_cfg=geom_cfg,
            use_fused_kernels=self.use_fused_kernels,
        )
        self.heads = ScorerHeadBundle(
            self.head_hidden, dropout=float(cfg["dropout"]), distributional=False
        )
        self._finalize_no_ots_init(checkpoint)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        v = int(value)
        if v < 1:
            raise ValueError(f"gehgn: batch_size must be >= 1, got {value}")
        self._batch_size = v
        self._batch_size_locked = v < 256

    def _effective_batch_size(self) -> int:
        if not self.use_fused_kernels:
            return (
                max(self._batch_size, 2048)
                if (self.device.type == "cuda" and not self.training)
                else self._batch_size
            )
        return resolve_gehgn_chunk_size(
            self.device,
            self._batch_size,
            training=self.training,
            explicit_small=self._batch_size_locked,
        )

    def preferred_obs_voxel_size(self) -> float | None:
        return self.voxel_size if self.voxel_size > 0.0 else None

    def supports_cross_detector_batching(self, obs: Any = None) -> bool:
        """Disable cross-detector batching so `frame_med` is computed per detector."""
        del obs
        return False

    def build_privileged_objective(
        self,
        *,
        paths: AssetPaths | None = None,
        camera: str | None = None,
        dataset: str = "graspnet1b",
        datasets: Sequence[str] | None = None,
    ) -> nn.Module | None:
        """Instantiate training-only CAD Amodal distillation held externally by `ScorerTrainer`."""
        del camera
        if self.mode != "trainable":
            return None
        from genre.models.amodal_distill import AmodalCadDistillation, default_amodal_cache_subdir

        asset_paths = paths or self.paths
        raw_ds = list(datasets) if datasets else [dataset]
        ds_list = tuple(dict.fromkeys(str(d).strip().lower() for d in raw_ds if str(d).strip()))
        env_teachers = os.environ.get("GENRE_TEACHERS_DIR")
        teachers_root = (
            Path(env_teachers)
            if env_teachers
            else (
                getattr(asset_paths, "teachers_dir", None) or (asset_paths.assets_root / "teachers")
            )
        )

        def _ds_entry(ds_name: str) -> tuple[Path, Path]:
            ds_root = asset_paths.dataset_root(ds_name)
            if self.amodal_cache_dir is not None:
                c_dir = (
                    self.amodal_cache_dir
                    if len(ds_list) == 1
                    else (self.amodal_cache_dir / ds_name)
                )
            else:
                c_dir = teachers_root / default_amodal_cache_subdir(ds_name)
            return c_dir, ds_root

        primary_ds = ds_list[0]
        primary_cache, primary_root = _ds_entry(primary_ds)
        extra_specs = {ds_name: _ds_entry(ds_name) for ds_name in ds_list[1:]}
        return AmodalCadDistillation(
            cache_dir=primary_cache,
            dataset=primary_ds,
            dataset_root=primary_root,
            dataset_specs=extra_specs or None,
            center_t_norm=self.train_center_t_norm,
            camera_distance_anchor=self.camera_distance_anchor,
            geom_cfg=self.encoder.geom_cfg,
            width=self.width,
            head_hidden=self.head_hidden,
            num_layers=self.num_layers,
            gripper_height=self.gripper_height,
            bound_size=self.bound_size,
            max_inner=self.max_inner,
            max_outer=self.max_outer,
            voxel_size=self.voxel_size,
            teacher_weight=self.amodal_teacher_weight,
            jaw_weight=self.amodal_jaw_weight,
            phys_weight=self.amodal_phys_weight,
            use_fused_kernels=self.use_fused_kernels,
        ).to(self.device)

    def _empty_frame_output(
        self, *, score_only: bool, need_amodal_hooks: bool
    ) -> dict[str, Tensor]:
        empty = torch.zeros((0, self.encoder.output_dim), dtype=torch.float32, device=self.device)
        out = self.heads(empty, score_only=score_only)
        if need_amodal_hooks:
            out["features"] = empty
            out["jaw_vis_occ"] = torch.zeros(
                (0, 2, self.width), dtype=torch.float32, device=self.device
            )
        return out

    def _crop_frame_inputs(
        self, poses_15d: np.ndarray, obs: FrameObservation
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        cached_vox = (
            obs.cached_voxel_points(voxel_size=self.voxel_size, workspace_margin=0.0)
            if self.voxel_size > 0.0
            else None
        )
        scene_pts = cached_vox if cached_vox is not None else obs.scene_points(workspace_margin=0.0)
        poses_t = torch.from_numpy(np.ascontiguousarray(poses_15d, dtype=np.float32)).to(
            self.device, non_blocking=(self.device.type == "cuda")
        )
        cloud, mask = crop_gtg2_dual_boxes_batch(
            scene_pts,
            poses_t if self.use_fused_kernels else poses_15d,
            gripper_depth=self.gripper_depth,
            gripper_height=self.gripper_height,
            bound_size=self.bound_size,
            max_inner=self.max_inner,
            max_outer=self.max_outer,
            voxel_size=self.voxel_size,
            device=self.device,
            pre_voxelized=(cached_vox is not None),
        )
        # Always center at eval(); during training center only when explicitly enabled.
        t_norm_override = (
            _compute_centered_t_norm(
                poses_15d,
                obs.camera,
                anchor_override=self.camera_distance_anchor,
                device=self.device,
            )
            if ((not self.training) or self.train_center_t_norm)
            else None
        )
        return poses_t, cloud, mask, t_norm_override

    def _forward_chunk(
        self,
        poses_t: Tensor,
        cloud: Tensor,
        mask: Tensor,
        *,
        t_norm_override: Tensor | None,
        score_only: bool,
        need_amodal_hooks: bool,
    ) -> dict[str, Tensor]:
        if need_amodal_hooks:
            features, hooks = self.encoder(
                poses_t,
                cloud,
                mask,
                return_teacher_jaws=True,
                translation_norm_override=t_norm_override,
            )
            out = self.heads(features, score_only=score_only)
            out["features"] = features
            out.update(hooks)
            return out
        features = self.encoder(poses_t, cloud, mask, translation_norm_override=t_norm_override)
        assert isinstance(features, Tensor)
        return self.heads(features, score_only=score_only)

    def _forward_packed_batch(
        self,
        poses_t: Tensor,
        cloud: Tensor,
        mask: Tensor,
        *,
        t_norm_override: Tensor | None,
        score_only: bool,
        need_amodal_hooks: bool,
    ) -> dict[str, Tensor]:
        n, eff_bs = int(len(poses_t)), self._effective_batch_size()
        if n <= eff_bs:
            return self._forward_chunk(
                poses_t,
                cloud,
                mask,
                t_norm_override=t_norm_override,
                score_only=score_only,
                need_amodal_hooks=need_amodal_hooks,
            )
        parts = [
            self._forward_chunk(
                poses_t[st:ed],
                cloud[st:ed],
                mask[st:ed],
                t_norm_override=(None if t_norm_override is None else t_norm_override[st:ed]),
                score_only=score_only,
                need_amodal_hooks=need_amodal_hooks,
            )
            for st in range(0, n, eff_bs)
            for ed in (min(n, st + eff_bs),)
        ]
        return {k: torch.cat([cd[k] for cd in parts], dim=0) for k in parts[0]}

    def forward_frame(
        self, poses_15d: np.ndarray, obs: FrameObservation, *, score_only: bool = False
    ) -> dict[str, Tensor]:
        need_hooks = bool(self.training and not score_only)
        if len(poses_15d) == 0:
            return self._empty_frame_output(score_only=score_only, need_amodal_hooks=need_hooks)
        poses_t, cloud, mask, t_norm_override = self._crop_frame_inputs(poses_15d, obs)
        return self._forward_packed_batch(
            poses_t,
            cloud,
            mask,
            t_norm_override=t_norm_override,
            score_only=score_only,
            need_amodal_hooks=need_hooks,
        )

    def forward_frames(
        self,
        frame_inputs: Sequence[tuple[np.ndarray, FrameObservation]],
        *,
        score_only: bool = False,
    ) -> list[dict[str, Tensor]]:
        """Multi-frame merged forward preserving exact per-frame `t_norm` centering."""
        n_frames = len(frame_inputs)
        if n_frames <= 1:
            return [self.forward_frame(p, o, score_only=score_only) for p, o in frame_inputs]
        need_hooks = bool(self.training and not score_only)
        non_empty, sizes, poses_l, cloud_l, mask_l, tnorm_l = [], [], [], [], [], []
        for idx, (poses_15d, obs) in enumerate(frame_inputs):
            if len(poses_15d) == 0:
                continue
            poses_t, cloud, mask, t_ov = self._crop_frame_inputs(poses_15d, obs)
            non_empty.append(idx)
            sizes.append(len(poses_15d))
            poses_l.append(poses_t)
            cloud_l.append(cloud)
            mask_l.append(mask)
            if t_ov is not None:
                tnorm_l.append(t_ov)
        results: list[dict[str, Tensor]] = [
            self._empty_frame_output(score_only=score_only, need_amodal_hooks=need_hooks)
            for _ in range(n_frames)
        ]
        if not non_empty:
            return results
        merged = self._forward_packed_batch(
            torch.cat(poses_l, dim=0),
            torch.cat(cloud_l, dim=0),
            torch.cat(mask_l, dim=0),
            t_norm_override=(torch.cat(tnorm_l, dim=0) if tnorm_l else None),
            score_only=score_only,
            need_amodal_hooks=need_hooks,
        )
        split_map = {k: v.split(sizes, dim=0) for k, v in merged.items()}
        for pos, f_idx in enumerate(non_empty):
            results[f_idx] = {k: parts[pos] for k, parts in split_map.items()}
        return results
