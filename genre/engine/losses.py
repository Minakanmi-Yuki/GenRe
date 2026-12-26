"""Unified supervision objectives and ranking metrics for GenRe scorers.

Supports all 5 objectives (`bce`, `smooth_l1`, `ranknet`, `listmle`, `hybrid`) with
zero-host-sync capped 3-group outcome balancing, equal detector weighting, cross-detector
ranking, optional distributional Gaussian NLL, and auxiliary geometry losses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_MAX_DET_BUCKETS = 64
_MU_GRID_CACHE: dict[tuple[str, float, float], tuple[Tensor, float, int]] = {}
_NDCG_INV_DISCOUNT_CACHE: dict[tuple[str, int], Tensor] = {}


@dataclass(frozen=True)
class FrameLabels:
    """Bundled per-frame label and optional precomputed target tensors."""

    mu_min: Tensor
    collision: Tensor
    empty: Tensor
    mu_exact: Tensor | None = None
    object_id: Tensor | None = None
    detector_id: Tensor | None = None
    primary_targets: SupervisionTargets | None = None
    rank_targets: SupervisionTargets | None = None


@dataclass(frozen=True)
class SupervisionTargets:
    """Binary, continuous, and outcome-group targets derived from a `LabelShard`."""

    valid_fc: Tensor  # bool[M]: (~collision) & (~empty) & (0.0 <= mu <= tau_mu)
    binary_pos: Tensor  # float32[M]: 1.0 if valid_fc else 0.0
    quality: Tensor  # float32[M]: (1.4 - mu) clamped [0.05, 1.4], 0.0 slip, -0.2 coll/empty
    group_id: Tensor  # int64[M]: 0 = valid, 1 = non-colliding slip fail, 2 = collision/empty


@dataclass
class CriterionConfig:
    """Configuration for `ScorerCriterion`."""

    loss_type: str = "smooth_l1"  # "bce" | "smooth_l1" | "ranknet" | "listmle" | "hybrid"
    mu_mode: str = "auto"  # "auto" | "mu_exact" | "mu_12" | "mu_6"
    tau_mu: float = 1.2
    group_balanced: bool = True
    max_group_weight_ratio: float = 10.0
    detector_balanced: bool = True
    cross_detector_rank: bool = True
    hybrid_rank_weight: float = 0.5
    lambda_collision: float = 0.2
    lambda_empty: float = 0.2
    lambda_obj_id: float = 0.0


def _get_mu_grid(device: torch.device, step: float, max_mu: float) -> tuple[Tensor, float, int]:
    key = (str(device), float(step), float(max_mu))
    cached = _MU_GRID_CACHE.get(key)
    if cached is None:
        n_levels = round(float(max_mu) / float(step))
        if n_levels <= 0:
            raise ValueError(f"Invalid friction quantization: step={step}, max_mu={max_mu}")
        grid = (
            torch.round(
                torch.arange(1, n_levels + 1, device=device, dtype=torch.float64)
                * float(step)
                * 1e6
            )
            / 1e6
        ).to(torch.float32)
        max_grid = round(float(n_levels) * float(step) * 1e6) / 1e6
        if len(_MU_GRID_CACHE) >= 32:
            _MU_GRID_CACHE.clear()
        cached = (grid, max_grid, n_levels)
        _MU_GRID_CACHE[key] = cached
    return cached


def _get_ndcg_inv_discount(device: torch.device, k_eff: int) -> Tensor:
    key = (str(device), int(k_eff))
    cached = _NDCG_INV_DISCOUNT_CACHE.get(key)
    if cached is None:
        cached = 1.0 / torch.log2(
            torch.arange(int(k_eff), device=device, dtype=torch.float32) + 2.0
        )
        if len(_NDCG_INV_DISCOUNT_CACHE) >= 64:
            _NDCG_INV_DISCOUNT_CACHE.clear()
        _NDCG_INV_DISCOUNT_CACHE[key] = cached
    return cached


def quantize_mu_torch(
    mu_exact: Tensor,
    *,
    step: float = 0.1,
    max_mu: float = 1.2,
) -> Tensor:
    """Quantize continuous `mu_exact >= 0` onto `{step, 2*step, ..., max_mu}` (zero host sync)."""
    mu = mu_exact.float()
    grid, max_grid, n_levels = _get_mu_grid(mu.device, step, max_mu)
    valid = (mu >= 0.0) & (mu <= max_grid + 1e-6)
    idx = torch.searchsorted(grid, mu.clamp(min=0.0), right=False).clamp(0, n_levels - 1)
    return torch.where(valid, grid[idx], torch.full_like(mu, -1.0))


def resolve_mu_tensor(
    mu_min: Tensor,
    mu_exact: Tensor | None,
    *,
    mode: str,
    tau_mu: float = 1.2,
) -> Tensor:
    """Resolve concrete friction tensor (`mu_exact` | `mu_12` | `mu_6`)."""
    m = mode.strip().lower()
    if m == "mu_6":
        return mu_min.float()
    if m in ("mu_exact", "mu_12"):
        if mu_exact is None:
            raise ValueError(f"mu_mode={mode!r} requires non-None mu_exact tensor")
        if m == "mu_12":
            max_grid = max(1.2, round(float(tau_mu) * 10.0) / 10.0)
            return quantize_mu_torch(mu_exact, step=0.1, max_mu=max_grid)
        return mu_exact.float()
    raise ValueError(
        f"Unknown concrete friction mode {mode!r}; expected 'mu_exact' | 'mu_12' | 'mu_6'."
    )


def build_supervision_targets(
    mu_min: Tensor,
    collision: Tensor,
    empty: Tensor,
    *,
    tau_mu: float = 1.2,
    mu_exact: Tensor | None = None,
    mu_mode: str = "mu_6",
) -> SupervisionTargets:
    """Convert `LabelShard` tensors into ordered physical supervision targets."""
    mm = mu_mode.strip().lower()
    concrete_mode = ("mu_exact" if mu_exact is not None else "mu_6") if mm == "auto" else mm
    mu = resolve_mu_tensor(mu_min, mu_exact, mode=concrete_mode, tau_mu=tau_mu)

    bad_geom = collision.bool() | empty.bool()
    valid_fc = (~bad_geom) & (mu >= 0.0) & (mu <= float(tau_mu) + 1e-6)
    quality = torch.where(
        valid_fc,
        (1.4 - mu).clamp(0.05, 1.4),
        torch.where(bad_geom, torch.full_like(mu, -0.2), torch.zeros_like(mu)),
    )
    group_id = torch.where(
        valid_fc,
        torch.zeros_like(mu, dtype=torch.long),
        torch.where(
            bad_geom,
            torch.full_like(mu, 2, dtype=torch.long),
            torch.ones_like(mu, dtype=torch.long),
        ),
    )
    return SupervisionTargets(
        valid_fc=valid_fc,
        binary_pos=valid_fc.float(),
        quality=quality,
        group_id=group_id,
    )


def build_supervision_targets_with_rank(
    mu_min: Tensor,
    collision: Tensor,
    empty: Tensor,
    *,
    tau_mu: float = 1.2,
    mu_exact: Tensor | None = None,
    primary_mode: str = "mu_exact",
    rank_mode: str = "mu_12",
) -> tuple[SupervisionTargets, SupervisionTargets]:
    """Compute `(primary_targets, rank_targets)` sharing work when both modes match."""
    primary = build_supervision_targets(
        mu_min, collision, empty, tau_mu=tau_mu, mu_exact=mu_exact, mu_mode=primary_mode
    )
    if primary_mode == rank_mode:
        return primary, primary
    rank = build_supervision_targets(
        mu_min, collision, empty, tau_mu=tau_mu, mu_exact=mu_exact, mu_mode=rank_mode
    )
    return primary, rank


def _capped_group_weights(
    dg_counts: Tensor,
    *,
    max_group_weight_ratio: float | None,
) -> Tensor:
    """Per-(detector, group) sample weights summing to 1.0 per active detector with ratio cap."""
    g_present = dg_counts > 0
    zero = dg_counts.new_zeros(())
    n_g_present = g_present.to(dtype=dg_counts.dtype).sum(dim=1, keepdim=True)
    use_cap = (
        max_group_weight_ratio is not None
        and math.isfinite(float(max_group_weight_ratio))
        and float(max_group_weight_ratio) > 0.0
    )
    if not use_cap:
        return torch.where(
            g_present,
            1.0 / (n_g_present.clamp_min(1.0) * dg_counts.clamp_min(1.0)),
            zero,
        )

    assert max_group_weight_ratio is not None
    cap = float(max_group_weight_ratio) / dg_counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    capped = torch.zeros_like(g_present)
    w_g = torch.zeros_like(dg_counts)
    for _ in range(dg_counts.shape[1]):
        capped_mass = torch.where(capped, dg_counts * cap, zero).sum(dim=1, keepdim=True)
        rem_mass = (1.0 - capped_mass).clamp_min(0.0)
        uncapped = g_present & (~capped)
        n_uncapped = uncapped.to(dtype=dg_counts.dtype).sum(dim=1, keepdim=True)
        w_uncapped = torch.where(
            uncapped,
            rem_mass / (n_uncapped.clamp_min(1.0) * dg_counts.clamp_min(1.0)),
            zero,
        )
        w_g = torch.where(capped, cap, w_uncapped)
        capped = capped | (uncapped & (w_uncapped > cap))

    w_g = torch.where(g_present, w_g, zero)
    mass_sum = (w_g * dg_counts).sum(dim=1, keepdim=True)
    return torch.where(mass_sum > 0.0, w_g / mass_sum.clamp_min(1e-12), zero)


def group_balanced_mean(
    losses: Tensor,
    group_id: Tensor,
    num_groups: int = 3,
    *,
    max_group_weight_ratio: float | None = None,
) -> Tensor:
    """Average per-sample losses giving each present outcome group equal capped weight."""
    if losses.numel() == 0:
        return losses.sum() * 0.0
    ng = max(1, int(num_groups))
    flat_l = losses.reshape(-1)
    flat_g = group_id.long().reshape(-1)
    in_range = (flat_g >= 0) & (flat_g < ng)
    safe_g = flat_g.clamp(0, ng - 1)
    zero = flat_l.new_zeros(())
    counts = flat_l.new_zeros((ng,)).scatter_add(0, safe_g, in_range.to(dtype=flat_l.dtype))
    sums = flat_l.new_zeros((ng,)).scatter_add(0, safe_g, torch.where(in_range, flat_l, zero))
    w_g = _capped_group_weights(
        counts.unsqueeze(0), max_group_weight_ratio=max_group_weight_ratio
    ).squeeze(0)
    return torch.where(counts.sum() > 0, (w_g * sums).sum(), flat_l.mean())


def _pointwise_balanced_mean(
    losses: Tensor,
    group_id: Tensor,
    detector_ids: Tensor | None,
    *,
    group_balanced: bool,
    detector_balanced: bool,
    max_group_weight_ratio: float = 10.0,
) -> Tensor:
    """Average pointwise losses with optional equal detector weighting and 3-group balancing."""
    if losses.numel() == 0:
        return losses.sum() * 0.0
    if not detector_balanced or detector_ids is None:
        if group_balanced:
            return group_balanced_mean(
                losses, group_id, num_groups=3, max_group_weight_ratio=max_group_weight_ratio
            )
        return losses.mean()

    flat_l = losses.reshape(-1)
    b_max = _MAX_DET_BUCKETS
    d_safe = detector_ids.long().reshape(-1).clamp(0, b_max - 1)
    zero = flat_l.new_zeros(())
    det_counts = flat_l.new_zeros((b_max,)).scatter_add(0, d_safe, torch.ones_like(flat_l))
    det_raw_sums = flat_l.new_zeros((b_max,)).scatter_add(0, d_safe, flat_l)
    det_present = det_counts > 0
    fallback = torch.where(det_present, det_raw_sums / det_counts.clamp_min(1.0), zero)

    if not group_balanced:
        n_dets = det_present.to(dtype=flat_l.dtype).sum()
        return torch.where(n_dets > 0, fallback.sum() / n_dets.clamp_min(1.0), flat_l.mean())

    ng = 3
    g = group_id.long().reshape(-1)
    in_range = (g >= 0) & (g < ng)
    dg_idx = d_safe * ng + g.clamp(0, ng - 1)
    dg_counts = (
        flat_l.new_zeros((b_max * ng,))
        .scatter_add(0, dg_idx, in_range.to(dtype=flat_l.dtype))
        .view(b_max, ng)
    )
    dg_sums = (
        flat_l.new_zeros((b_max * ng,))
        .scatter_add(0, dg_idx, torch.where(in_range, flat_l, zero))
        .view(b_max, ng)
    )
    w_g = _capped_group_weights(dg_counts, max_group_weight_ratio=max_group_weight_ratio)
    det_means = torch.where(dg_counts.sum(dim=1) > 0, (w_g * dg_sums).sum(dim=1), fallback)
    n_dets = det_present.to(dtype=flat_l.dtype).sum()
    return torch.where(n_dets > 0, det_means.sum() / n_dets.clamp_min(1.0), flat_l.mean())


def _balanced_bce_with_logits(logits: Tensor, targets: Tensor) -> Tensor:
    """Binary cross-entropy with dynamic clamped `pos_weight` in `[0.1, 10.0]`."""
    l_flat = logits.float().reshape(-1)
    t_flat = targets.float().reshape(-1)
    n = l_flat.numel()
    if n == 0:
        return l_flat.sum() * 0.0
    n_pos = t_flat.sum()
    n_neg = float(n) - n_pos
    has_both = (n_pos > 0.0) & (n_neg > 0.0)
    raw_pw = (n_neg / n_pos.clamp_min(1.0)).clamp(0.1, 10.0)
    pos_weight = torch.where(has_both, raw_pw, l_flat.new_ones(()))
    return F.binary_cross_entropy_with_logits(l_flat, t_flat, pos_weight=pos_weight)


def _ranknet_step(n: int) -> int:
    return n if n <= 2048 else max(64, min(512, 8_000_000 // max(n, 1)))


def ranknet_level_loss(scores: Tensor, target_quality: Tensor) -> Tensor:
    """Exact pairwise RankNet loss with zero host sync and bounded memory."""
    s = scores.float().reshape(-1)
    q = target_quality.float().reshape(-1)
    n = s.numel()
    if n < 2:
        return s.sum() * 0.0
    step = _ranknet_step(n)
    total_loss = s.sum() * 0.0
    total_pairs = torch.zeros((), dtype=torch.float32, device=s.device)
    for st in range(0, n, step):
        ed = min(n, st + step)
        better = q[st:ed, None] > q[None, :]
        total_loss = total_loss + (F.softplus(s[None, :] - s[st:ed, None]) * better).sum()
        total_pairs = total_pairs + better.sum().to(torch.float32)
    return torch.where(total_pairs > 0, total_loss / total_pairs.clamp_min(1.0), s.sum() * 0.0)


def _ranknet_same_det(s: Tensor, q: Tensor, d: Tensor, *, detector_balanced: bool) -> Tensor:
    n = s.numel()
    step = _ranknet_step(n)
    if not detector_balanced:
        total_loss = s.sum() * 0.0
        total_pairs = torch.zeros((), dtype=torch.float32, device=s.device)
        for st in range(0, n, step):
            ed = min(n, st + step)
            better = (d[st:ed, None] == d[None, :]) & (q[st:ed, None] > q[None, :])
            total_loss = total_loss + (F.softplus(s[None, :] - s[st:ed, None]) * better).sum()
            total_pairs = total_pairs + better.sum().to(torch.float32)
        return torch.where(
            total_pairs > 0.0, total_loss / total_pairs.clamp_min(1.0), s.sum() * 0.0
        )

    b_max = _MAX_DET_BUCKETS
    det_loss = s.new_zeros((b_max,))
    det_pairs = s.new_zeros((b_max,))
    for st in range(0, n, step):
        ed = min(n, st + step)
        better = (d[st:ed, None] == d[None, :]) & (q[st:ed, None] > q[None, :])
        row_loss = (F.softplus(s[None, :] - s[st:ed, None]) * better).sum(dim=1)
        row_pairs = better.sum(dim=1).to(torch.float32)
        det_loss = det_loss.scatter_add(0, d[st:ed], row_loss)
        det_pairs = det_pairs.scatter_add(0, d[st:ed], row_pairs)
    active = det_pairs > 0.0
    det_means = torch.where(active, det_loss / det_pairs.clamp_min(1.0), s.new_zeros(()))
    n_active = active.to(torch.float32).sum()
    return torch.where(n_active > 0.0, det_means.sum() / n_active.clamp_min(1.0), s.sum() * 0.0)


def _ranknet_cross_det_balanced(s: Tensor, q: Tensor, d: Tensor) -> Tensor:
    n = s.numel()
    b_max = _MAX_DET_BUCKETS
    det_counts = s.new_zeros((b_max,)).scatter_add(0, d, torch.ones_like(s))
    inv_n = 1.0 / det_counts[d].clamp_min(1.0)
    step = _ranknet_step(n)
    weighted_loss = s.sum() * 0.0
    weight_sum = torch.zeros((), dtype=torch.float32, device=s.device)
    for st in range(0, n, step):
        ed = min(n, st + step)
        better = q[st:ed, None] > q[None, :]
        w_pair = (inv_n[st:ed, None] * inv_n[None, :]) * better
        weighted_loss = weighted_loss + (F.softplus(s[None, :] - s[st:ed, None]) * w_pair).sum()
        weight_sum = weight_sum + w_pair.sum()
    return torch.where(weight_sum > 0.0, weighted_loss / weight_sum.clamp_min(1e-12), s.sum() * 0.0)


def _scoped_ranknet(
    scores: Tensor,
    quality: Tensor,
    detector_ids: Tensor | None,
    *,
    cross_detector: bool,
    detector_balanced: bool = True,
) -> Tensor:
    if detector_ids is None or (not detector_balanced and cross_detector):
        return ranknet_level_loss(scores, quality)
    s = scores.float().reshape(-1)
    q = quality.float().reshape(-1)
    if s.numel() < 2:
        return s.sum() * 0.0
    d = detector_ids.long().reshape(-1).clamp(0, _MAX_DET_BUCKETS - 1)
    if not cross_detector:
        return _ranknet_same_det(s, q, d, detector_balanced=detector_balanced)
    return _ranknet_cross_det_balanced(s, q, d)


def listmle_loss(
    scores: Tensor,
    target_quality: Tensor,
    *,
    seed: int = 0,
    max_list_size: int = 256,
) -> Tensor:
    """Plackett-Luce ListMLE loss with reproducible tie-breaking and optional list cap."""
    s = scores.float().reshape(-1)
    q = target_quality.float().reshape(-1)
    n = s.numel()
    if n < 2:
        return s.sum() * 0.0
    gen = torch.Generator(device=s.device).manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen, device=s.device)
    if max_list_size > 1 and n > max_list_size:
        perm = perm[:max_list_size]
    q_p = q[perm]
    order = torch.argsort(q_p, descending=True, stable=True)
    ordered = s[perm][order]
    log_denom = torch.logcumsumexp(ordered.flip(0), dim=0).flip(0)
    raw_listmle = (log_denom - ordered)[:-1].mean()
    return torch.where(q_p.max() > q_p.min(), raw_listmle, s.sum() * 0.0)


def _listmle_cross_det_balanced(
    s: Tensor,
    q: Tensor,
    d: Tensor,
    *,
    gen: torch.Generator,
    max_list_size: int,
) -> Tensor:
    n = s.numel()
    b_max = _MAX_DET_BUCKETS
    det_counts = s.new_zeros((b_max,)).scatter_add(0, d, torch.ones_like(s))
    if max_list_size > 1 and n > max_list_size:
        u = torch.rand((n,), generator=gen, device=s.device, dtype=torch.float32).clamp(
            1e-6, 1.0 - 1e-6
        )
        keys = -torch.log(-torch.log(u)) - torch.log(det_counts[d].clamp_min(1.0))
        sel = torch.topk(keys, k=int(max_list_size), largest=True).indices
    else:
        sel = torch.randperm(n, generator=gen, device=s.device)

    order = torch.argsort(q[sel], descending=True, stable=True)
    ordered_s = s[sel][order]
    ordered_q = q[sel][order]
    ordered_d = d[sel][order]
    log_denom = torch.logcumsumexp(ordered_s.flip(0), dim=0).flip(0)
    per_pos = (log_denom - ordered_s)[:-1]
    sub_counts = s.new_zeros((b_max,)).scatter_add(0, ordered_d, torch.ones_like(ordered_s))
    w_pos = 1.0 / sub_counts[ordered_d[:-1]].clamp_min(1.0)
    w_eff = torch.where(ordered_q[:-1] > ordered_q[-1], w_pos, s.new_zeros(()))
    w_sum = w_eff.sum()
    return torch.where(w_sum > 0.0, (per_pos * w_eff).sum() / w_sum.clamp_min(1e-12), s.sum() * 0.0)


def _listmle_per_detector(
    s: Tensor,
    q: Tensor,
    d: Tensor,
    *,
    detector_balanced: bool,
    gen: torch.Generator,
    max_list_size: int,
) -> Tensor:
    n = s.numel()
    b_max = _MAX_DET_BUCKETS
    l_cap = max(2, int(max_list_size))
    perm = torch.randperm(n, generator=gen, device=s.device)
    d_order = torch.argsort(d[perm], stable=True)
    d_s = d[perm][d_order]
    s_s = s[perm][d_order]
    q_s = q[perm][d_order]

    counts = torch.zeros((b_max,), dtype=torch.long, device=s.device).scatter_add(
        0, d_s, torch.ones_like(d_s)
    )
    offsets = torch.cumsum(counts, dim=0) - counts
    rank_in_det = torch.arange(n, dtype=torch.long, device=s.device) - offsets[d_s]
    keep = rank_in_det < l_cap
    flat_idx = d_s * (l_cap + 1) + rank_in_det.clamp(max=l_cap)
    zero = s.new_zeros(())
    grid_shape = (b_max, l_cap + 1)

    s_grid = (
        s.new_zeros((b_max * (l_cap + 1),))
        .scatter_add(0, flat_idx, torch.where(keep, s_s, zero))
        .view(grid_shape)[:, :l_cap]
    )
    q_raw = (
        q.new_zeros((b_max * (l_cap + 1),))
        .scatter_add(0, flat_idx, torch.where(keep, q_s, zero))
        .view(grid_shape)[:, :l_cap]
    )
    valid = (
        s.new_zeros((b_max * (l_cap + 1),))
        .scatter_add(0, flat_idx, keep.to(torch.float32))
        .view(grid_shape)[:, :l_cap]
        > 0.5
    )

    q_grid = torch.where(valid, q_raw, q_raw.new_full((), float("-inf")))
    order = torch.argsort(q_grid, dim=1, descending=True, stable=True)
    ordered_s = torch.gather(s_grid, 1, order)
    ordered_q = torch.gather(q_grid, 1, order)
    ordered_v = torch.gather(valid, 1, order)

    lce = torch.logcumsumexp(
        torch.where(ordered_v, ordered_s, ordered_s.new_full((), -1e30)).flip(1), dim=1
    ).flip(1)
    pos_valid = ordered_v[:, :-1] & ordered_v[:, 1:]
    det_loss_sum = torch.where(pos_valid, (lce - ordered_s)[:, :-1], zero).sum(dim=1)
    n_pos_b = pos_valid.to(torch.float32).sum(dim=1)
    q_min = (
        torch.where(ordered_v, ordered_q, ordered_q.new_full((), float("inf"))).min(dim=1).values
    )
    active_b = (ordered_v.sum(dim=1) >= 2) & (ordered_q[:, 0] > q_min)

    if detector_balanced:
        det_means = torch.where(active_b, det_loss_sum / n_pos_b.clamp_min(1.0), zero)
        n_active = active_b.to(torch.float32).sum()
        return torch.where(n_active > 0.0, det_means.sum() / n_active.clamp_min(1.0), s.sum() * 0.0)
    active_pos = torch.where(active_b, n_pos_b, zero).sum()
    return torch.where(
        active_pos > 0.0,
        torch.where(active_b, det_loss_sum, zero).sum() / active_pos.clamp_min(1.0),
        s.sum() * 0.0,
    )


def _scoped_listmle(
    scores: Tensor,
    quality: Tensor,
    detector_ids: Tensor | None,
    *,
    cross_detector: bool,
    detector_balanced: bool = True,
    seed: int = 0,
    max_list_size: int = 256,
) -> Tensor:
    if detector_ids is None or (not detector_balanced and cross_detector):
        return listmle_loss(scores, quality, seed=seed, max_list_size=max_list_size)
    s = scores.float().reshape(-1)
    q = quality.float().reshape(-1)
    if s.numel() < 2:
        return s.sum() * 0.0
    d = detector_ids.long().reshape(-1).clamp(0, _MAX_DET_BUCKETS - 1)
    gen = torch.Generator(device=s.device).manual_seed(int(seed))
    if cross_detector:
        return _listmle_cross_det_balanced(s, q, d, gen=gen, max_list_size=max_list_size)
    return _listmle_per_detector(
        s, q, d, detector_balanced=detector_balanced, gen=gen, max_list_size=max_list_size
    )


@torch.no_grad()
def ndcg_at_k_tensor(
    scores: Tensor,
    mu_min: Tensor,
    collision: Tensor,
    empty: Tensor,
    *,
    k: int = 50,
    tau_mu: float = 1.2,
    mu_exact: Tensor | None = None,
    targets: SupervisionTargets | None = None,
) -> Tensor:
    """Compute NDCG@k as a 0-D device tensor with zero CPU-GPU sync."""
    if scores.numel() == 0:
        return scores.new_zeros((), dtype=torch.float32)
    eff_targets = targets
    if eff_targets is None:
        mode = "mu_exact" if mu_exact is not None else "mu_6"
        eff_targets = build_supervision_targets(
            mu_min, collision, empty, tau_mu=tau_mu, mu_exact=mu_exact, mu_mode=mode
        )
    gain = torch.where(
        eff_targets.valid_fc,
        eff_targets.quality.clamp_min(0.0),
        torch.zeros_like(eff_targets.quality),
    )
    k_eff = min(int(k), scores.numel())
    inv_discount = _get_ndcg_inv_discount(scores.device, k_eff)
    pred_idx = torch.argsort(scores.float(), descending=True, stable=True)[:k_eff]
    ideal_gain = torch.topk(gain, k_eff, largest=True, sorted=True).values
    idcg = (ideal_gain * inv_discount).sum()
    dcg = (gain[pred_idx] * inv_discount).sum()
    return torch.where(idcg > 1e-12, dcg / idcg.clamp_min(1e-12), idcg.new_zeros(()))


@torch.no_grad()
def ndcg_at_k(
    scores: Tensor,
    mu_min: Tensor,
    collision: Tensor,
    empty: Tensor,
    *,
    k: int = 50,
    tau_mu: float = 1.2,
    mu_exact: Tensor | None = None,
) -> float:
    """Compute NDCG@k as a Python float."""
    return float(
        ndcg_at_k_tensor(
            scores, mu_min, collision, empty, k=k, tau_mu=tau_mu, mu_exact=mu_exact
        ).item()
    )


class ScorerCriterion(nn.Module):
    """Unified multi-objective loss with automatic friction target routing."""

    def __init__(self, config: CriterionConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or CriterionConfig()

    def resolve_modes_for_loss(self) -> tuple[str, str]:
        """Return `(primary_mu_mode, rank_mu_mode)` for the configured objective."""
        mm = self.cfg.mu_mode.strip().lower()
        if mm not in ("auto", "mu_exact", "mu_12", "mu_6"):
            raise ValueError(
                f"Unknown mu_mode {self.cfg.mu_mode!r}; expected auto|mu_exact|mu_12|mu_6."
            )
        if mm != "auto":
            return mm, mm
        lt = self.cfg.loss_type.strip().lower()
        if lt in ("bce", "smooth_l1", "listmle"):
            return "mu_exact", "mu_exact"
        if lt == "ranknet":
            return "mu_12", "mu_12"
        if lt == "hybrid":
            return "mu_exact", "mu_12"
        raise ValueError(
            f"Unknown loss_type {self.cfg.loss_type!r}; "
            "expected bce|smooth_l1|ranknet|listmle|hybrid."
        )

    def _pointwise(self, raw: Tensor, group_id: Tensor, detector_ids: Tensor | None) -> Tensor:
        return _pointwise_balanced_mean(
            raw,
            group_id,
            detector_ids,
            group_balanced=self.cfg.group_balanced,
            detector_balanced=self.cfg.detector_balanced,
            max_group_weight_ratio=self.cfg.max_group_weight_ratio,
        )

    def _primary_frame_loss(
        self,
        scores: Tensor,
        targets_primary: SupervisionTargets,
        targets_rank: SupervisionTargets,
        detector_ids: Tensor | None,
        seed: int,
    ) -> Tensor:
        lt = self.cfg.loss_type.strip().lower()
        if lt == "bce":
            raw = F.binary_cross_entropy_with_logits(
                scores.float(), targets_primary.binary_pos, reduction="none"
            )
            return self._pointwise(raw, targets_primary.group_id, detector_ids)
        if lt == "smooth_l1":
            raw = F.smooth_l1_loss(scores.float(), targets_primary.quality, reduction="none")
            return self._pointwise(raw, targets_primary.group_id, detector_ids)
        if lt == "ranknet":
            return _scoped_ranknet(
                scores,
                targets_rank.quality,
                detector_ids,
                cross_detector=self.cfg.cross_detector_rank,
                detector_balanced=self.cfg.detector_balanced,
            )
        if lt == "listmle":
            return _scoped_listmle(
                scores,
                targets_primary.quality,
                detector_ids,
                cross_detector=self.cfg.cross_detector_rank,
                detector_balanced=self.cfg.detector_balanced,
                seed=seed,
            )
        if lt == "hybrid":
            reg_raw = F.smooth_l1_loss(scores.float(), targets_primary.quality, reduction="none")
            reg = self._pointwise(reg_raw, targets_primary.group_id, detector_ids)
            rnk = _scoped_ranknet(
                scores,
                targets_rank.quality,
                detector_ids,
                cross_detector=self.cfg.cross_detector_rank,
                detector_balanced=self.cfg.detector_balanced,
            )
            return reg + float(self.cfg.hybrid_rank_weight) * rnk
        raise ValueError(
            f"Unknown loss_type {self.cfg.loss_type!r}; "
            "expected bce|smooth_l1|ranknet|listmle|hybrid."
        )

    def _compute_score_loss(
        self,
        outputs: dict[str, Tensor],
        targets_primary: SupervisionTargets,
        targets_rank: SupervisionTargets,
        detector_id: Tensor | None,
        seed: int,
    ) -> Tensor:
        lt = self.cfg.loss_type.strip().lower()
        if (
            "quality_mean" in outputs
            and "quality_log_var" in outputs
            and lt in ("smooth_l1", "hybrid")
        ):
            mean = outputs["quality_mean"].float()
            log_var = outputs["quality_log_var"].float().clamp(-6.0, 2.0)
            nll = 0.5 * (
                torch.exp(-log_var)
                * F.smooth_l1_loss(mean, targets_primary.quality, reduction="none")
                + log_var
            )
            score_loss = self._pointwise(nll, targets_primary.group_id, detector_id)
            if lt == "hybrid":
                score_loss = score_loss + float(self.cfg.hybrid_rank_weight) * _scoped_ranknet(
                    mean,
                    targets_rank.quality,
                    detector_id,
                    cross_detector=self.cfg.cross_detector_rank,
                    detector_balanced=self.cfg.detector_balanced,
                )
            return score_loss
        return self._primary_frame_loss(
            outputs["score"], targets_primary, targets_rank, detector_id, seed
        )

    def _resolve_targets(
        self,
        mu_min: Tensor,
        collision: Tensor,
        empty: Tensor,
        *,
        mu_exact: Tensor | None,
        primary_targets: SupervisionTargets | None,
        rank_targets: SupervisionTargets | None,
    ) -> tuple[SupervisionTargets, SupervisionTargets]:
        primary_mode, rank_mode = self.resolve_modes_for_loss()
        if self.cfg.mu_mode.strip().lower() == "auto" and mu_exact is None:
            primary_mode, rank_mode = "mu_6", "mu_6"
        if primary_targets is None and rank_targets is None:
            return build_supervision_targets_with_rank(
                mu_min,
                collision,
                empty,
                tau_mu=self.cfg.tau_mu,
                mu_exact=mu_exact,
                primary_mode=primary_mode,
                rank_mode=rank_mode,
            )
        t_primary = (
            primary_targets
            if primary_targets is not None
            else build_supervision_targets(
                mu_min,
                collision,
                empty,
                tau_mu=self.cfg.tau_mu,
                mu_exact=mu_exact,
                mu_mode=primary_mode,
            )
        )
        if rank_targets is not None:
            return t_primary, rank_targets
        if rank_mode == primary_mode:
            return t_primary, t_primary
        mu_r = resolve_mu_tensor(mu_min, mu_exact, mode=rank_mode, tau_mu=self.cfg.tau_mu)
        bad_geom = t_primary.group_id == 2
        valid_r = (~bad_geom) & (mu_r >= 0.0) & (mu_r <= float(self.cfg.tau_mu) + 1e-6)
        qual_r = torch.where(
            valid_r,
            (1.4 - mu_r).clamp(0.05, 1.4),
            torch.where(bad_geom, torch.full_like(mu_r, -0.2), torch.zeros_like(mu_r)),
        )
        t_rank = SupervisionTargets(
            valid_fc=valid_r,
            binary_pos=t_primary.binary_pos,
            quality=qual_r,
            group_id=t_primary.group_id,
        )
        return t_primary, t_rank

    def _add_aux_losses(
        self,
        total: Tensor,
        result: dict[str, Tensor],
        outputs: dict[str, Tensor],
        *,
        collision: Tensor,
        empty: Tensor,
        object_id: Tensor | None,
    ) -> Tensor:
        if self.cfg.lambda_collision > 0 and "collision_logit" in outputs:
            c_loss = _balanced_bce_with_logits(outputs["collision_logit"], collision)
            total = total + float(self.cfg.lambda_collision) * c_loss
            result["collision_loss"] = c_loss
        if self.cfg.lambda_empty > 0 and "empty_logit" in outputs:
            e_loss = _balanced_bce_with_logits(outputs["empty_logit"], empty)
            total = total + float(self.cfg.lambda_empty) * e_loss
            result["empty_loss"] = e_loss
        if self.cfg.lambda_obj_id > 0 and "obj_id_logit" in outputs and object_id is not None:
            obj_l = object_id.long()
            valid_obj = obj_l >= 0
            safe_obj = torch.where(valid_obj, obj_l, torch.zeros_like(obj_l))
            per_elem = F.cross_entropy(outputs["obj_id_logit"].float(), safe_obj, reduction="none")
            n_valid = valid_obj.sum()
            o_loss = torch.where(
                n_valid > 0,
                (per_elem * valid_obj.to(per_elem.dtype)).sum()
                / n_valid.clamp_min(1).to(per_elem.dtype),
                total * 0.0,
            )
            total = total + float(self.cfg.lambda_obj_id) * o_loss
            result["obj_id_loss"] = o_loss
        return total

    def compute_frame(
        self,
        outputs: dict[str, Tensor],
        labels: FrameLabels,
        *,
        seed: int = 0,
    ) -> dict[str, Tensor]:
        """Compute primary and auxiliary losses from bundled `FrameLabels`."""
        if outputs["score"].numel() == 0:
            zero = outputs["score"].sum() * 0.0
            return {"loss": zero, "score_loss": zero}
        t_primary, t_rank = self._resolve_targets(
            labels.mu_min,
            labels.collision,
            labels.empty,
            mu_exact=labels.mu_exact,
            primary_targets=labels.primary_targets,
            rank_targets=labels.rank_targets,
        )
        score_loss = self._compute_score_loss(outputs, t_primary, t_rank, labels.detector_id, seed)
        result: dict[str, Tensor] = {"score_loss": score_loss}
        result["loss"] = self._add_aux_losses(
            score_loss,
            result,
            outputs,
            collision=labels.collision,
            empty=labels.empty,
            object_id=labels.object_id,
        )
        return result

    def forward(
        self,
        outputs: dict[str, Tensor],
        *,
        mu_min: Tensor,
        collision: Tensor,
        empty: Tensor,
        mu_exact: Tensor | None = None,
        object_id: Tensor | None = None,
        detector_id: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute primary ranking/regression loss plus enabled auxiliary losses."""
        return self.compute_frame(
            outputs,
            FrameLabels(
                mu_min=mu_min,
                collision=collision,
                empty=empty,
                mu_exact=mu_exact,
                object_id=object_id,
                detector_id=detector_id,
            ),
        )
