"""GraRe multi-shell geometric rescorer (`ShellAttn` + Pose-FiLM + Point-MAE + TierTransformer).

Combines a 15-D geometric pose encoder `[width, height, depth, R(9), t(3)]`,
a concentric-shell local point-cloud self-attention encoder (`ShellAttn`) modulated
via zero-initialized Pose-FiLM, an optional `Point-MAE` object encoder over
`label/*.png` foreground segments, and a cross-tier Transformer fusion head.
"""

from __future__ import annotations

import types as _types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation
from genre.kernels.crops import (
    assign_candidates_to_segmented_objects_torch,
    crop_sphere_shells_batch,
    fps_batched_torch,
)
from genre.kernels.geom import can_use_triton, knn_3d_streaming_triton
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


class _MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


_COMPILED_SHELL_POOL_CACHE: dict[
    tuple[int, float, bool, bool, bool, torch.dtype | None, torch.dtype, torch.dtype],
    object,
] = {}


def _apply_ln_relu_drop(
    x: Tensor,
    params: tuple[Tensor, Tensor, Tensor, Tensor],
    eps: float,
    *,
    dropout_p: float,
    training: bool,
) -> Tensor:
    w, b, ln_w, ln_b = params
    y = F.relu(F.layer_norm(F.linear(x, w, b), (ln_w.shape[0],), ln_w, ln_b, eps))
    if dropout_p > 0.0 and training:
        y = F.dropout(y, p=dropout_p, training=True)
    return y


def _get_compiled_shell_point_pool_fn(
    cache_key: tuple[int, float, bool, bool, bool, torch.dtype | None, torch.dtype, torch.dtype],
):
    fn = _COMPILED_SHELL_POOL_CACHE.get(cache_key)
    if fn is not None:
        return fn

    ns = int(cache_key[0])
    dp = float(cache_key[1])
    tr = bool(cache_key[3])

    def _shell_point_mlp_pool(
        local_cloud: Tensor,
        cloud_mask: Tensor,
        shell_ids: Tensor,
        shell_pos: Tensor,
        *,
        p0: tuple[Tensor, Tensor, Tensor, Tensor],
        p1: tuple[Tensor, Tensor, Tensor, Tensor],
        p2: tuple[Tensor, Tensor, Tensor, Tensor],
        eps: tuple[float, float, float],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz, n_pts, _ = local_cloud.shape
        x = local_cloud.reshape(bsz * n_pts, 3)
        x = _apply_ln_relu_drop(x, p0, eps[0], dropout_p=dp, training=tr)
        x = _apply_ln_relu_drop(x, p1, eps[1], dropout_p=dp, training=tr)
        feats = _apply_ln_relu_drop(x, p2, eps[2], dropout_p=dp, training=tr).view(bsz, n_pts, -1)

        neg = torch.full_like(feats[..., :1], -1e4)
        shells_list = []
        alive_list = []
        for s in range(ns):
            m_s = cloud_mask & (shell_ids == s)
            shells_list.append(torch.where(m_s.unsqueeze(-1), feats, neg).max(dim=1).values)
            alive_list.append(m_s.any(dim=1))
        shells = torch.stack(shells_list, dim=1) + shell_pos.unsqueeze(0)
        shell_alive = torch.stack(alive_list, dim=1)
        z_max = torch.where(cloud_mask.unsqueeze(-1), feats, neg).max(dim=1).values
        m = cloud_mask.unsqueeze(-1).float()
        z_mean = (feats * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return shells, shell_alive, z_max, z_mean

    uname = f"_shell_point_mlp_pool_{len(_COMPILED_SHELL_POOL_CACHE)}"
    _shell_point_mlp_pool = _types.FunctionType(
        _shell_point_mlp_pool.__code__.replace(co_name=uname),
        _shell_point_mlp_pool.__globals__,
        uname,
        _shell_point_mlp_pool.__defaults__,
        _shell_point_mlp_pool.__closure__,
    )
    compiled = torch.compile(_shell_point_mlp_pool, dynamic=True)
    _COMPILED_SHELL_POOL_CACHE[cache_key] = compiled
    return compiled


class ShellAttnEncoder(nn.Module):
    """Stratified concentric-shell local point encoder with cross-shell self-attention."""

    def __init__(
        self,
        hidden_dim: int = 128,
        n_shells: int = 4,
        n_heads: int = 4,
        n_attn_layers: int = 1,
        *,
        shell_edges_m: tuple[float, ...] = (0.0, 0.005, 0.015, 0.025, 0.040),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_shells = int(n_shells)
        self.register_buffer(
            "shell_edges", torch.tensor(shell_edges_m, dtype=torch.float32), persistent=False
        )
        self.point_mlp = nn.Sequential(
            _MLPBlock(3, 64, dropout=dropout),
            _MLPBlock(64, self.hidden_dim, dropout=dropout),
            _MLPBlock(self.hidden_dim, self.hidden_dim, dropout=dropout),
        )
        self.shell_pos = nn.Parameter(torch.zeros(self.n_shells, self.hidden_dim))
        nn.init.normal_(self.shell_pos, std=0.02)
        attn_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=int(n_heads),
            dim_feedforward=self.hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.shell_attn = nn.TransformerEncoder(
            attn_layer, num_layers=int(n_attn_layers), enable_nested_tensor=False
        )
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    @staticmethod
    def _masked_max(feats: Tensor, mask: Tensor) -> Tensor:
        neg = torch.full_like(feats[..., :1], -1e4)
        return torch.where(mask.unsqueeze(-1), feats, neg).max(dim=1).values

    @staticmethod
    def _masked_mean(feats: Tensor, mask: Tensor) -> Tensor:
        m = mask.unsqueeze(-1).float()
        return (feats * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def _pool_shells_compiled(
        self, local_cloud: Tensor, cloud_mask: Tensor, shell_ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b0, b1, b2 = self.point_mlp[0].net, self.point_mlp[1].net, self.point_mlp[2].net
        dp = (
            float(getattr(b0[3], "p", 0.0))
            if len(b0) > 3 and isinstance(b0[3], nn.Dropout)
            else 0.0
        )
        is_ac = torch.is_autocast_enabled(local_cloud.device.type)
        ac_dt = torch.get_autocast_dtype(local_cloud.device.type) if is_ac else None
        key = (
            self.n_shells,
            dp,
            torch.is_grad_enabled(),
            bool(self.training),
            is_ac,
            ac_dt,
            local_cloud.dtype,
            b0[0].weight.dtype,
        )
        fn = _get_compiled_shell_point_pool_fn(key)
        p0 = (b0[0].weight, b0[0].bias, b0[1].weight, b0[1].bias)
        p1 = (b1[0].weight, b1[0].bias, b1[1].weight, b1[1].bias)
        p2 = (b2[0].weight, b2[0].bias, b2[1].weight, b2[1].bias)
        eps = (float(b0[1].eps), float(b1[1].eps), float(b2[1].eps))
        return fn(
            local_cloud.contiguous(),
            cloud_mask.contiguous(),
            shell_ids,
            self.shell_pos,
            p0=p0,
            p1=p1,
            p2=p2,
            eps=eps,
        )

    def _pool_shells_eager(
        self, local_cloud: Tensor, cloud_mask: Tensor, shell_ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        feats = self.point_mlp(local_cloud)
        one_hot = F.one_hot(shell_ids, num_classes=self.n_shells).bool()
        shells = torch.stack(
            [self._masked_max(feats, cloud_mask & one_hot[..., s]) for s in range(self.n_shells)],
            dim=1,
        ) + self.shell_pos.unsqueeze(0)
        shell_alive = (cloud_mask.unsqueeze(-1) & one_hot).any(dim=1)
        z_max = self._masked_max(feats, cloud_mask)
        z_mean = self._masked_mean(feats, cloud_mask)
        return shells, shell_alive, z_max, z_mean

    def forward(self, local_cloud: Tensor, cloud_mask: Tensor) -> Tensor:
        edges = self.shell_edges.to(local_cloud.device, dtype=local_cloud.dtype)
        radii = torch.linalg.vector_norm(local_cloud, dim=-1)
        shell_ids = torch.bucketize(radii, edges[1:-1], right=False).clamp_(0, self.n_shells - 1)
        if can_use_triton(local_cloud) and local_cloud.shape[0] > 0:
            shells, shell_alive, z_max, z_mean = self._pool_shells_compiled(
                local_cloud, cloud_mask, shell_ids
            )
        else:
            shells, shell_alive, z_max, z_mean = self._pool_shells_eager(
                local_cloud, cloud_mask, shell_ids
            )

        safe_alive = shell_alive.clone()
        all_empty = ~safe_alive.any(dim=1)
        if bool(all_empty.any()):
            safe_alive[all_empty, 0] = True
        shells = self.shell_attn(shells, src_key_padding_mask=~safe_alive)

        denom = shell_alive.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        z_attn = (shells * shell_alive.unsqueeze(-1).float()).sum(dim=1) / denom
        out = self.proj(torch.cat([z_attn, z_max, z_mean], dim=-1))
        return torch.where(cloud_mask.any(dim=1, keepdim=True), out, torch.zeros_like(out))


class FiLMModulator(nn.Module):
    """Zero-initialized affine feature-wise linear modulation `(1 + gamma) * x + beta`."""

    def __init__(self, target_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.to_gamma = nn.Linear(cond_dim, target_dim)
        self.to_beta = nn.Linear(cond_dim, target_dim)
        nn.init.zeros_(self.to_gamma.weight)
        nn.init.zeros_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight)
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        return x * (1.0 + self.to_gamma(cond)) + self.to_beta(cond)


class PointMAEPatchEncoder(nn.Module):
    def __init__(self, encoder_channel: int = 384) -> None:
        super().__init__()
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, encoder_channel, 1),
        )

    def forward(self, point_groups: Tensor) -> Tensor:
        bs, g, n, _ = point_groups.shape
        pg = point_groups.reshape(bs * g, n, 3)
        f = self.first_conv(pg.transpose(2, 1))
        f_global = torch.max(f, dim=2, keepdim=True)[0]
        f = torch.cat([f_global.expand(-1, -1, n), f], dim=1)
        f = self.second_conv(f)
        return torch.max(f, dim=2)[0].reshape(bs, g, -1)


class PointMAEBlock(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        qkv = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=self.scale)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(self.norm2(x))


def _normalize_mae_state_dict(sd: dict[str, Any], required_keys: set[str]) -> dict[str, Tensor]:
    normalized: dict[str, Tensor] = {}
    for raw_k, v in sd.items():
        k = str(raw_k)
        for prefix in ("module.", "MAE_encoder."):
            if k.startswith(prefix):
                k = k[len(prefix) :]
        k = k.replace("blocks.blocks.", "blocks.")
        if k.startswith("encoder."):
            k = "patch_encoder." + k[len("encoder.") :]
        if k in required_keys:
            normalized[k] = v
    return normalized


def _validate_mae_state_dict(
    path: str,
    own: dict[str, Tensor],
    normalized: dict[str, Tensor],
    required_keys: set[str],
) -> None:
    missing = sorted(required_keys - set(normalized.keys()))
    if missing:
        preview = ", ".join(missing[:10])
        suffix = f" ... (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise ValueError(
            f"Point-MAE checkpoint {path!r} is missing {len(missing)}/{len(required_keys)} "
            f"encoder key(s): {preview}{suffix}"
        )
    mismatched = [
        f"{k}: expected {tuple(own[k].shape)}, got {tuple(normalized[k].shape)}"
        for k in sorted(required_keys)
        if tuple(own[k].shape) != tuple(normalized[k].shape)
    ]
    if mismatched:
        preview = "; ".join(mismatched[:5])
        raise ValueError(f"Point-MAE checkpoint {path!r} has tensor shape mismatch(es): {preview}")


class ObjectEncoderPointMAE(nn.Module):
    """Per-object Point-MAE encoder encoding `K_obj` segmented clouds once per frame."""

    def __init__(
        self,
        out_dim: int = 128,
        num_group: int = 32,
        group_size: int = 32,
        dropout: float = 0.1,
        pretrained_ckpt: str = "",
    ) -> None:
        super().__init__()
        embed_dim = 384
        self.embed_dim = embed_dim
        self.num_group = int(num_group)
        self.group_size = int(group_size)
        self.patch_encoder = PointMAEPatchEncoder(embed_dim)
        self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, embed_dim))
        self.blocks = nn.ModuleList([PointMAEBlock(embed_dim, num_heads=6) for _ in range(12)])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(2 * embed_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self._pretrained_frozen = bool(pretrained_ckpt)
        if pretrained_ckpt:
            ckpt_file = Path(pretrained_ckpt)
            if not ckpt_file.is_file():
                raise FileNotFoundError(f"Point-MAE pretrained checkpoint not found: {ckpt_file}")
            self._load_pretrained(str(ckpt_file))
            for mod in (self.patch_encoder, self.pos_embed, self.blocks, self.norm):
                mod.eval()
                for p in mod.parameters():
                    p.requires_grad_(False)

    def train(self, mode: bool = True) -> ObjectEncoderPointMAE:
        super().train(mode)
        if self._pretrained_frozen:
            for mod in (self.patch_encoder, self.pos_embed, self.blocks, self.norm):
                mod.eval()
        return self

    def _load_pretrained(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError(
                f"Point-MAE checkpoint {path!r} must decode to a mapping, "
                f"got {type(ckpt).__name__}."
            )
        sd = ckpt.get("base_model", ckpt.get("state_dict", ckpt))
        if not isinstance(sd, dict):
            raise ValueError(
                f"Point-MAE checkpoint {path!r} does not contain a state_dict mapping."
            )

        own = self.state_dict()
        required_keys = {k for k in own if not k.startswith("proj.")}
        normalized = _normalize_mae_state_dict(sd, required_keys)
        _validate_mae_state_dict(path, own, normalized, required_keys)

        for prefix, submod in (
            ("patch_encoder.", self.patch_encoder),
            ("pos_embed.", self.pos_embed),
            ("blocks.", self.blocks),
            ("norm.", self.norm),
        ):
            sub_sd = {k[len(prefix) :]: v for k, v in normalized.items() if k.startswith(prefix)}
            submod.load_state_dict(sub_sd, strict=True)

    def _group_patches(self, pts: Tensor) -> tuple[Tensor, Tensor]:
        bsz, p_cnt, _ = pts.shape
        idx = fps_batched_torch(pts, self.num_group)
        centroids = torch.gather(pts, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        k = min(self.group_size, p_cnt)
        knn: Tensor | None = None
        if pts.is_cuda and k <= 64:
            tri_k = knn_3d_streaming_triton(centroids, pts, k)
            if tri_k is not None:
                knn = tri_k[1]
        if knn is None:
            d2 = torch.cdist(centroids, pts, compute_mode="donot_use_mm_for_euclid_dist")
            knn = d2.topk(k, dim=-1, largest=False).indices
        nbr = torch.gather(
            pts.unsqueeze(1).expand(-1, self.num_group, -1, -1),
            2,
            knn.unsqueeze(-1).expand(-1, -1, -1, 3),
        )
        groups = nbr - centroids.unsqueeze(2)
        if k < self.group_size:
            pad = torch.zeros(
                bsz, self.num_group, self.group_size - k, 3, device=pts.device, dtype=pts.dtype
            )
            groups = torch.cat([groups, pad], dim=2)
        return groups, centroids

    def encode_pooled(self, object_cloud: Tensor) -> Tensor:
        bsz, p_cnt, _ = object_cloud.shape
        if bsz == 0 or p_cnt == 0:
            return torch.zeros(
                (bsz, 2 * self.embed_dim), device=object_cloud.device, dtype=object_cloud.dtype
            )
        mask = object_cloud.abs().sum(-1) > 0
        cen = (object_cloud * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        pts = object_cloud - cen.unsqueeze(1)
        scale = (pts.norm(dim=-1) * mask).amax(dim=1, keepdim=True).clamp(min=1e-6)
        groups, centroids = self._group_patches(pts / scale.unsqueeze(-1))

        x = self.patch_encoder(groups) + self.pos_embed(centroids)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=-1)

    def forward(self, object_cloud: Tensor) -> Tensor:
        return self.proj(self.encode_pooled(object_cloud))


class TierTransformerFusion(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_tiers: int,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_tiers = int(num_tiers)
        self.tier_embedding = nn.Embedding(self.num_tiers, hidden_dim)
        nn.init.zeros_(self.tier_embedding.weight)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim // 2)

    def forward(self, tier_feats: list[Tensor]) -> Tensor:
        tokens = torch.stack(tier_feats, dim=1)
        ids = torch.arange(self.num_tiers, device=tokens.device)
        tokens = self.encoder(tokens + self.tier_embedding(ids).unsqueeze(0))
        return self.proj(self.norm(tokens.mean(dim=1)))


@dataclass(frozen=True)
class _GraReConfig:
    hidden_dim: int = 128
    local_points: int = 256
    local_radius: float = 0.04
    use_object_tier: bool = False
    object_points: int = 512
    point_mae_ckpt: str = ""
    dropout: float = 0.1
    batch_size: int = 256


_GRARE_PARAM_KEYS: frozenset[str] = frozenset(_GraReConfig.__dataclass_fields__)


@register_scorer("grare")
class GraReScorer(TorchScorer):
    """Pure-geometry GraRe rescorer (`15-D pose` + `ShellAttn` + optional `Point-MAE` tier)."""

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
        unknown = sorted(set(params) - _GRARE_PARAM_KEYS)
        if unknown:
            raise TypeError(f"GraReScorer got unexpected keyword argument(s): {unknown}")
        cfg = _GraReConfig(**params)
        self.hidden_dim = int(cfg.hidden_dim)
        self.local_points = int(cfg.local_points)
        self.local_radius = float(cfg.local_radius)
        self.use_object_tier = bool(cfg.use_object_tier)
        self.object_points = int(cfg.object_points)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"grare: batch_size must be >= 1, got {cfg.batch_size}")

        dropout = float(cfg.dropout)
        self.pose_encoder = nn.Sequential(
            _MLPBlock(15, 64, dropout=dropout),
            _MLPBlock(64, self.hidden_dim, dropout=dropout),
            _MLPBlock(self.hidden_dim, self.hidden_dim, dropout=dropout),
        )
        self.local_encoder = ShellAttnEncoder(hidden_dim=self.hidden_dim, dropout=dropout)
        self.film_local = FiLMModulator(self.hidden_dim, self.hidden_dim)

        if self.use_object_tier:
            self.object_encoder: ObjectEncoderPointMAE | None = ObjectEncoderPointMAE(
                out_dim=self.hidden_dim,
                dropout=dropout,
                pretrained_ckpt=str(cfg.point_mae_ckpt),
            )
            self.film_object: FiLMModulator | None = FiLMModulator(self.hidden_dim, self.hidden_dim)
        else:
            self.object_encoder = None
            self.film_object = None

        num_tiers = 3 if self.use_object_tier else 2
        self.fusion = TierTransformerFusion(self.hidden_dim, num_tiers=num_tiers, dropout=dropout)
        self.heads = ScorerHeadBundle(self.hidden_dim // 2, dropout=dropout)
        self._finalize_no_ots_init(checkpoint)

    def obs_voxel_precompute_spec(self) -> tuple[float, float, str] | None:
        if self.use_object_tier:
            return None
        return (0.002, 0.04, "floor")

    def _prepare_object_pooled(
        self, obs: FrameObservation, poses_15d: np.ndarray, seed: int
    ) -> Tensor | None:
        if not (self.use_object_tier and self.object_encoder is not None):
            return None
        obj_t, _, cand_obj_t = assign_candidates_to_segmented_objects_torch(
            obs, poses_15d, num_obj_points=self.object_points, seed=seed, device=self.device
        )
        if obj_t.shape[0] > 0:
            pooled_k = self.object_encoder.encode_pooled(obj_t)
            return pooled_k[cand_obj_t]
        return torch.zeros(
            (len(poses_15d), 2 * self.object_encoder.embed_dim),
            dtype=torch.float32,
            device=self.device,
        )

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            empty = torch.zeros((0, self.hidden_dim // 2), dtype=torch.float32, device=self.device)
            return self.heads(empty, score_only=score_only)

        cached = obs.cached_voxel_points(voxel_size=0.002, workspace_margin=0.04, mode="floor")
        scene_pts = cached if cached is not None else obs.scene_points(workspace_margin=0.04)
        eff_vs = 0.0 if cached is not None else 0.002
        seed = obs.scene_id * 256 + obs.frame_id
        local_cloud, cloud_mask = crop_sphere_shells_batch(
            scene_pts,
            poses_15d,
            radius=self.local_radius,
            num_points=self.local_points,
            voxel_size=eff_vs,
            seed=seed,
            device=self.device,
        )
        poses_t = torch.from_numpy(poses_15d).to(self.device, dtype=torch.float32)
        obj_pooled = self._prepare_object_pooled(obs, poses_15d, seed)

        eff_bs = max(self.batch_size, 1024) if self.device.type == "cuda" else self.batch_size
        fused_chunks = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            c_feat = self.pose_encoder(poses_t[st:ed])
            l_feat = self.film_local(
                self.local_encoder(local_cloud[st:ed], cloud_mask[st:ed]), c_feat
            )
            tiers = [c_feat, l_feat]
            if (
                obj_pooled is not None
                and self.object_encoder is not None
                and self.film_object is not None
            ):
                tiers.append(self.film_object(self.object_encoder.proj(obj_pooled[st:ed]), c_feat))
            fused_chunks.append(self.fusion(tiers))

        fused = fused_chunks[0] if len(fused_chunks) == 1 else torch.cat(fused_chunks, dim=0)
        return self.heads(fused, score_only=score_only)
