"""Pure-PyTorch shims for optional graph/attention libraries (`torch_scatter`, PyG, xformers).

Avoids mutating the shared `genre` conda environment when upstream repositories
import optional C++ extensions that are not needed for evaluation.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _broadcast_index(src: torch.Tensor, index: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim += src.dim()
    if index.dim() == 1:
        for _ in range(dim):
            index = index.unsqueeze(0)
    for _ in range(src.dim() - index.dim()):
        index = index.unsqueeze(-1)
    return index.expand_as(src)


def _scatter_add(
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
        size = list(src.size())
        if dim_size is not None:
            size[dim] = int(dim_size)
        else:
            size[dim] = int(index.max().item()) + 1 if index.numel() > 0 else 0
        out = src.new_zeros(size)
    return out.scatter_add_(dim, idx, src)


def _scatter_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
) -> torch.Tensor:
    if dim < 0:
        dim += src.dim()
    out_sum = _scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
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


def _scatter_max(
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
        size = list(src.size())
        if dim_size is not None:
            size[dim] = int(dim_size)
        else:
            size[dim] = int(index.max().item()) + 1 if index.numel() > 0 else 0
        out = src.new_full(size, float("-inf"))
        out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=False)
        out_clean = torch.where(torch.isinf(out), torch.zeros_like(out), out)
    else:
        out = out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=True)
        out_clean = out

    gathered_max = torch.gather(out, dim, idx)
    pos_shape = [1] * src.dim()
    pos_shape[dim] = src.size(dim)
    src_pos = (
        torch.arange(src.size(dim), device=src.device, dtype=torch.long)
        .view(pos_shape)
        .expand_as(src)
    )
    masked_pos = torch.where(src == gathered_max, src_pos, torch.full_like(src_pos, -1))
    argmax = torch.full(out.size(), -1, dtype=torch.long, device=src.device)
    argmax.scatter_reduce_(dim, idx, masked_pos, reduce="amax", include_self=True)
    return out_clean, argmax.clamp(min=0)


def _scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    *,
    out: torch.Tensor | None = None,
    dim_size: int | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    if reduce in ("sum", "add"):
        return _scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
    if reduce == "mean":
        return _scatter_mean(src, index, dim=dim, out=out, dim_size=dim_size)
    if reduce == "max":
        return _scatter_max(src, index, dim=dim, out=out, dim_size=dim_size)[0]
    raise NotImplementedError(f"Unsupported scatter reduce={reduce!r}")


def install_torch_scatter_shim() -> None:
    """Install a pure-PyTorch `torch_scatter` module if not already installed."""
    if importlib.util.find_spec("torch_scatter") is not None:
        return
    mod = types.ModuleType("torch_scatter")
    mod.scatter_add = _scatter_add
    mod.scatter_sum = _scatter_add
    mod.scatter_mean = _scatter_mean
    mod.scatter_max = _scatter_max
    mod.scatter = _scatter
    sys.modules["torch_scatter"] = mod
    sys.modules["torch_scatter.scatter"] = mod


def _knn_edges(
    sub: torch.Tensor, k: int, loop: bool, offset: int
) -> tuple[torch.Tensor, torch.Tensor]:
    cnt = sub.size(0)
    kk = min(int(k), cnt)
    d = torch.cdist(sub, sub)
    if not loop and cnt > 1:
        d.fill_diagonal_(float("inf"))
    _, nb = torch.topk(d, k=kk, dim=1, largest=False)
    dst = (torch.arange(cnt, device=sub.device) + offset).unsqueeze(1).expand(cnt, kk).reshape(-1)
    src = (nb + offset).reshape(-1)
    return src, dst


def _batched_knn_graph(
    x: torch.Tensor,
    k: int,
    batch: torch.Tensor,
    loop: bool,
) -> torch.Tensor:
    n_batches = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
    src_list: list[torch.Tensor] = []
    dst_list: list[torch.Tensor] = []
    is_sorted = bool((batch[1:] >= batch[:-1]).all().item()) if batch.numel() > 1 else True
    if is_sorted:
        offset = 0
        for cnt in torch.bincount(batch.long(), minlength=n_batches).tolist():
            if cnt == 0:
                continue
            src, dst = _knn_edges(x[offset : offset + cnt], k, loop, offset)
            src_list.append(src)
            dst_list.append(dst)
            offset += cnt
    else:
        for b in range(n_batches):
            idxs = torch.nonzero(batch == b, as_tuple=False).squeeze(-1)
            if idxs.numel() == 0:
                continue
            src, dst = _knn_edges(x[idxs], k, loop, 0)
            src_list.append(idxs[src])
            dst_list.append(idxs[dst])
    return torch.stack([torch.cat(src_list, dim=0), torch.cat(dst_list, dim=0)], dim=0)


class _PygData:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def to(self, device: Any) -> _PygData:
        for k, v in list(self.__dict__.items()):
            if isinstance(v, torch.Tensor):
                setattr(self, k, v.to(device))
        return self


class _PointConv(nn.Module):
    def __init__(
        self,
        local_nn: nn.Module | None = None,
        global_nn: nn.Module | None = None,
        add_self_loops: bool = True,
    ) -> None:
        super().__init__()
        del add_self_loops
        self.local_nn = local_nn
        self.global_nn = global_nn

    def forward(
        self,
        x: torch.Tensor | None,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        rel = pos[src] - pos[dst]
        msg = torch.cat([x[src], rel], dim=-1) if x is not None else rel
        if self.local_nn is not None:
            msg = self.local_nn(msg)
        out = _scatter_max(msg, dst, dim=0, dim_size=pos.size(0))[0]
        return self.global_nn(out) if self.global_nn is not None else out


def _pyg_global_max_pool(
    x: torch.Tensor,
    batch: torch.Tensor,
    size: int | None = None,
) -> torch.Tensor:
    dim_size = (
        int(size) if size is not None else (int(batch.max().item()) + 1 if batch.numel() > 0 else 0)
    )
    return _scatter_max(x, batch, dim=0, dim_size=dim_size)[0]


def _pyg_radius(
    x: torch.Tensor,
    y: torch.Tensor,
    r: float,
    *,
    batch_x: torch.Tensor | None = None,
    batch_y: torch.Tensor | None = None,
    max_num_neighbors: int = 32,
) -> torch.Tensor:
    del batch_x, batch_y
    d = torch.cdist(y, x)
    m, n = d.shape
    k_lim = min(int(max_num_neighbors), n)
    d_top, idx_top = torch.topk(d, k=k_lim, dim=1, largest=False)
    mask = d_top <= float(r)
    q_idx = torch.arange(m, device=x.device).unsqueeze(1).expand(m, k_lim)[mask]
    return torch.stack([q_idx, idx_top[mask]], dim=0)


def _pyg_knn_graph(
    x: torch.Tensor,
    k: int,
    batch: torch.Tensor | None = None,
    loop: bool = False,
    flow: str = "source_to_target",
) -> torch.Tensor:
    del flow
    if batch is None:
        src, dst = _knn_edges(x, k, loop, 0)
        return torch.stack([src, dst], dim=0)
    return _batched_knn_graph(x, k, batch, loop)


def install_pyg_shim() -> None:
    """Install a pure-PyTorch `torch_geometric` shim for EdgeGraspNet & VN-EdgeGraspNet."""
    install_torch_scatter_shim()
    if importlib.util.find_spec("torch_geometric") is not None:
        return

    pyg = types.ModuleType("torch_geometric")
    pyg_nn = types.ModuleType("torch_geometric.nn")
    pyg_nn.PointConv = _PointConv
    pyg_nn.PPFConv = object
    pyg_nn.knn_graph = _pyg_knn_graph
    pyg_nn.radius = _pyg_radius
    pyg_nn.radius_graph = object
    pyg_nn.knn = object
    pyg_nn.knn_interpolate = object
    pyg_nn.global_max_pool = _pyg_global_max_pool

    pyg_data = types.ModuleType("torch_geometric.data")
    pyg_data.Data = _PygData
    pyg_data.Batch = _PygData
    pyg_data.DataLoader = object
    pyg_data.InMemoryDataset = object

    pyg_tf = types.ModuleType("torch_geometric.transforms")
    pyg_tf.Compose = object

    pyg.nn = pyg_nn
    pyg.data = pyg_data
    pyg.transforms = pyg_tf

    for name, mod in (
        ("torch_geometric", pyg),
        ("torch_geometric.nn", pyg_nn),
        ("torch_geometric.data", pyg_data),
        ("torch_geometric.transforms", pyg_tf),
    ):
        sys.modules[name] = mod


class _NormalizationType(str, Enum):
    LayerNorm = "layernorm"
    Skip = "skip"


class _PreNorm(nn.Module):
    def __init__(
        self,
        d_norm: int,
        sublayer: nn.Module,
        normalization: Any = _NormalizationType.LayerNorm,
        use_triton: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del normalization, use_triton, kwargs
        self.norm = nn.LayerNorm(d_norm)
        self.sublayer = sublayer

    def forward(self, inputs: list[torch.Tensor], **kwargs: Any) -> torch.Tensor:
        return self.sublayer(*(self.norm(x) for x in inputs), **kwargs)


class _Residual(nn.Module):
    def __init__(self, layer: nn.Module, scale: float | None = None) -> None:
        super().__init__()
        self.layer = layer
        self.scale = scale

    def forward(self, inputs: list[torch.Tensor], **kwargs: Any) -> torch.Tensor:
        out = self.layer(inputs, **kwargs)
        if self.scale is not None:
            return inputs[0] * self.scale + out
        return inputs[0] + out


class _MLP(nn.Module):
    def __init__(
        self,
        dim_model: int,
        dropout: float = 0.0,
        activation: Any = "gelu",
        hidden_layer_multiplier: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del kwargs
        dim_mlp = int(hidden_layer_multiplier * dim_model)
        act: nn.Module = nn.GELU() if "gelu" in str(activation).lower() else nn.ReLU()
        self.mlp = nn.Sequential(
            nn.Linear(dim_model, dim_mlp),
            act,
            nn.Dropout(dropout),
            nn.Linear(dim_mlp, dim_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _BlockDiagonalMask:
    def __init__(self, q_seqlen: list[int], kv_seqlen: list[int]) -> None:
        self.q_seqlen = [int(x) for x in q_seqlen]
        self.kv_seqlen = [int(x) for x in kv_seqlen]

    @classmethod
    def from_seqlens(
        cls,
        q_seqlen: list[int],
        kv_seqlen: list[int] | None = None,
    ) -> _BlockDiagonalMask:
        return cls(q_seqlen, q_seqlen if kv_seqlen is None else kv_seqlen)


def _memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_bias: Any = None,
    p: float = 0.0,
    scale: float | None = None,
) -> torch.Tensor:
    if isinstance(attn_bias, _BlockDiagonalMask):
        if query.shape[0] != 1:
            raise ValueError("BlockDiagonalMask expects packed B=1 tensor.")
        outs: list[torch.Tensor] = []
        q_off = 0
        k_off = 0
        for ql, kl in zip(attn_bias.q_seqlen, attn_bias.kv_seqlen, strict=True):
            qi = query[:, q_off : q_off + ql].transpose(1, 2)
            ki = key[:, k_off : k_off + kl].transpose(1, 2)
            vi = value[:, k_off : k_off + kl].transpose(1, 2)
            outs.append(
                F.scaled_dot_product_attention(qi, ki, vi, dropout_p=p, scale=scale).transpose(1, 2)
            )
            q_off += ql
            k_off += kl
        return torch.cat(outs, dim=1)
    bias = attn_bias if isinstance(attn_bias, torch.Tensor) else None
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=bias,
        dropout_p=p,
        scale=scale,
    )
    return out.transpose(1, 2)


def install_xformers_shim() -> None:
    """Install a PyTorch-2 SDPA `xformers` shim matching ZeroGrasp's `state_dict` layout."""
    if importlib.util.find_spec("xformers") is not None:
        return

    xf = types.ModuleType("xformers")
    xf_ops = types.ModuleType("xformers.ops")
    xf_ops.memory_efficient_attention = _memory_efficient_attention
    xf_ops.fmha = types.SimpleNamespace(
        BlockDiagonalMask=_BlockDiagonalMask,
        attn_bias=types.SimpleNamespace(BlockDiagonalMask=_BlockDiagonalMask),
    )
    xf_ops.LowerTriangularMask = object
    xf_ops.AttentionBias = object

    xf_comp = types.ModuleType("xformers.components")
    xf_comp.PreNorm = _PreNorm
    xf_comp.Residual = _Residual

    xf_ff = types.ModuleType("xformers.components.feedforward")
    xf_ff_mlp = types.ModuleType("xformers.components.feedforward.mlp")
    xf_ff_mlp.MLP = _MLP

    xf_fac = types.ModuleType("xformers.factory")
    xf_fac_bc = types.ModuleType("xformers.factory.block_configs")
    xf_fac_bc.NormalizationType = _NormalizationType

    xf.ops = xf_ops
    xf.components = xf_comp
    xf.factory = xf_fac

    for name, mod in (
        ("xformers", xf),
        ("xformers.ops", xf_ops),
        ("xformers.components", xf_comp),
        ("xformers.components.feedforward", xf_ff),
        ("xformers.components.feedforward.mlp", xf_ff_mlp),
        ("xformers.factory", xf_fac),
        ("xformers.factory.block_configs", xf_fac_bc),
    ):
        sys.modules[name] = mod
