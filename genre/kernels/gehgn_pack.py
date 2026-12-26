"""Eval-only pre-folded weight packers for GE-HGN dense Triton inference kernels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "pack_layer",
    "pack_edge_block",
    "pack_readout",
    "pack_encoder_weights",
]


def _next_pow2_min16(n: int) -> int:
    return 1 << (max(16, int(n)) - 1).bit_length()


def _pad_w_t(weight: Tensor, block_in: int, block_out: int, dtype: torch.dtype) -> Tensor:
    d_out, d_in = int(weight.shape[0]), int(weight.shape[1])
    out = torch.zeros((block_in, block_out), dtype=dtype, device=weight.device)
    out[:d_in, :d_out] = weight.transpose(0, 1).to(dtype)
    return out.contiguous()


def _pad_1d_fp32(vec: Tensor | None, block_out: int, device: torch.device) -> Tensor:
    out = torch.zeros((block_out,), dtype=torch.float32, device=device)
    if vec is not None:
        out[: int(vec.shape[0])] = vec.float()
    return out.contiguous()


def _opt_to(tensor: Tensor | None, dtype: torch.dtype) -> Tensor | None:
    return tensor.to(dtype).contiguous() if tensor is not None else None


def pack_layer(layer: nn.Module, w: int, block_w: int, dtype: torch.dtype) -> tuple[Any, ...]:
    """Pack one `_LocalGraphLayer` into padded transposed weight planes."""
    dev = layer.update.weight.device
    w_ng, w_u = layer.node_gate.weight, layer.update.weight
    w_snv = torch.stack(
        (
            _pad_w_t(w_ng[:w], block_w, block_w, dtype),
            _pad_w_t(w_ng[w:], block_w, block_w, dtype),
            _pad_w_t(layer.value.weight, block_w, block_w, dtype),
        ),
        dim=0,
    ).contiguous()
    w_upd = torch.stack(
        (
            _pad_w_t(w_u[:, :w], block_w, block_w, dtype),
            _pad_w_t(w_u[:, w : 2 * w], block_w, block_w, dtype),
            _pad_w_t(w_u[:, 2 * w : 3 * w], block_w, block_w, dtype),
        ),
        dim=0,
    ).contiguous()
    return (
        w_snv,
        _pad_1d_fp32(layer.value.bias, block_w, dev),
        w_upd,
        _pad_1d_fp32(layer.update.bias, block_w, dev),
        _pad_1d_fp32(layer.norm.weight, block_w, dev),
        _pad_1d_fp32(layer.norm.bias, block_w, dev),
        float(layer.norm.eps),
    )


def pack_edge_block(
    edge_enc: nn.Sequential,
    layers: Sequence[nn.Module],
    block_w: int,
    work_dtype: torch.dtype,
) -> dict[str, Any]:
    """Pre-fold `edge_enc[-1]` into every subsequent layer's `edge_gate`."""
    ee0, ee1, _, ee3 = edge_enc
    dev = ee0.weight.device
    w = int(ee3.weight.shape[0])
    w_e = ee3.weight.float()
    b_e = (
        ee3.bias.float()
        if ee3.bias is not None
        else torch.zeros((w,), dtype=torch.float32, device=dev)
    )
    w_stack = [_pad_w_t(w_e, block_w, block_w, work_dtype)]
    b_stack = [_pad_1d_fp32(b_e, block_w, dev)]
    layer_packs: list[tuple[Any, ...]] = []
    for layer in layers:
        w_eg = layer.edge_gate.weight.float()
        b_eg = (
            layer.edge_gate.bias.float()
            if layer.edge_gate.bias is not None
            else torch.zeros((w,), dtype=torch.float32, device=dev)
        )
        w_stack.append(_pad_w_t(w_eg @ w_e, block_w, block_w, work_dtype))
        b_stack.append(_pad_1d_fp32(F.linear(b_e, w_eg) + b_eg, block_w, dev))
        layer_packs.append(pack_layer(layer, w, block_w, work_dtype))
    return {
        "ee0_w_t": _pad_w_t(ee0.weight, 16, block_w, work_dtype),
        "ee0_b": _pad_1d_fp32(ee0.bias, block_w, dev),
        "ee1_w": _pad_1d_fp32(ee1.weight, block_w, dev),
        "ee1_b": _pad_1d_fp32(ee1.bias, block_w, dev),
        "ee1_eps": float(ee1.eps),
        "w_edge_stack_t": torch.stack(w_stack, dim=0).contiguous(),
        "b_edge_stack": torch.stack(b_stack, dim=0).contiguous(),
        "layer_packs": tuple(layer_packs),
    }


def pack_readout(ro: nn.Module, width: int, work_dtype: torch.dtype) -> dict[str, Any]:
    """Pack `_JawReadout` weights with pre-folded `key_value @ relative_encoder`."""
    dev = ro.jaw_encoder.weight.device
    n_heads, head_dim = int(ro.heads), width // int(ro.heads)
    w_kv_f = ro.key_value.weight.float()
    b_re = ro.relative_encoder.bias
    pi, mha, (ro0, ro1, _) = ro.part_interaction, ro.part_interaction.self_attn, ro.readout
    return {
        "n_heads": n_heads,
        "head_dim": head_dim,
        "w_jaw_enc": ro.jaw_encoder.weight.to(work_dtype).contiguous(),
        "b_jaw_enc": _opt_to(ro.jaw_encoder.bias, work_dtype),
        "jaw_type_bias": ro.jaw_type(ro.part_types).to(work_dtype).contiguous(),
        "w_query": ro.query.weight.to(work_dtype).contiguous(),
        "w_kv": ro.key_value.weight.to(work_dtype).contiguous(),
        "w_rel": (w_kv_f @ ro.relative_encoder.weight.float())
        .unflatten(0, (2, n_heads, head_dim))
        .contiguous(),
        "b_rel": (
            F.linear(b_re.float(), w_kv_f).unflatten(0, (2, n_heads, head_dim)).contiguous()
            if b_re is not None
            else torch.zeros((2, n_heads, head_dim), dtype=torch.float32, device=dev)
        ),
        "w_attn_out": ro.attention_out.weight.to(work_dtype).contiguous(),
        "pi_norm1_w": pi.norm1.weight.float().contiguous(),
        "pi_norm1_b": pi.norm1.bias.float().contiguous(),
        "pi_norm1_eps": float(pi.norm1.eps),
        "pi_in_proj_w": mha.in_proj_weight.to(work_dtype).contiguous(),
        "pi_in_proj_b": _opt_to(mha.in_proj_bias, work_dtype),
        "pi_out_proj_w": mha.out_proj.weight.to(work_dtype).contiguous(),
        "pi_out_proj_b": _opt_to(mha.out_proj.bias, work_dtype),
        "pi_norm2_w": pi.norm2.weight.float().contiguous(),
        "pi_norm2_b": pi.norm2.bias.float().contiguous(),
        "pi_norm2_eps": float(pi.norm2.eps),
        "pi_lin1_w": pi.linear1.weight.to(work_dtype).contiguous(),
        "pi_lin1_b": _opt_to(pi.linear1.bias, work_dtype),
        "pi_lin2_w": pi.linear2.weight.to(work_dtype).contiguous(),
        "pi_lin2_b": _opt_to(pi.linear2.bias, work_dtype),
        "ro_lin_w": ro0.weight.to(work_dtype).contiguous(),
        "ro_lin_b": _opt_to(ro0.bias, work_dtype),
        "ro_ln_w": ro1.weight.float().contiguous(),
        "ro_ln_b": ro1.bias.float().contiguous(),
        "ro_ln_eps": float(ro1.eps),
    }


@torch.no_grad()
def pack_encoder_weights(encoder: nn.Module, work_dtype: torch.dtype) -> dict[str, Any]:
    """Pack a full `GEHGNIntraEncoder` for zero-sync dense Triton inference."""
    pe0, pe1, _, pe3, pe4 = encoder.point_encoder
    block_w, dev = _next_pow2_min16(encoder.width), pe0.weight.device
    anti_pack = pack_edge_block(
        encoder.antipodal.edge_encoder, [encoder.antipodal.layer], block_w, work_dtype
    )
    lp = anti_pack.pop("layer_packs")[0]
    anti_pack.update(
        zip(
            ("w_snv_t", "b_val", "w_upd_t", "b_upd", "ln_w", "ln_b", "ln_eps"),
            lp,
            strict=True,
        )
    )
    anti_pack["no_opp_token"] = encoder.antipodal.no_opp_token.float().contiguous()
    return {
        "width": encoder.width,
        "pe0_w_t": _pad_w_t(pe0.weight, 32, block_w, work_dtype),
        "pe0_b": _pad_1d_fp32(pe0.bias, block_w, dev),
        "pe1_w": _pad_1d_fp32(pe1.weight, block_w, dev),
        "pe1_b": _pad_1d_fp32(pe1.bias, block_w, dev),
        "pe1_eps": float(pe1.eps),
        "pe3_w_t": _pad_w_t(pe3.weight, block_w, block_w, work_dtype),
        "pe3_b": _pad_1d_fp32(pe3.bias, block_w, dev),
        "pe4_w": _pad_1d_fp32(pe4.weight, block_w, dev),
        "pe4_b": _pad_1d_fp32(pe4.bias, block_w, dev),
        "pe4_eps": float(pe4.eps),
        "local": pack_edge_block(encoder.edge_encoder, list(encoder.layers), block_w, work_dtype),
        "antipodal": anti_pack,
        "readout": pack_readout(encoder.jaw_readout, encoder.width, work_dtype),
    }
