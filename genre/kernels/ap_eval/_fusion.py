"""Self-contained per-frame Winsorized Z-Score fusion and AP curve helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from genre.core.types import SceneShard
from genre.kernels.ap_eval.fast_kernel import FRICTION_COEFS

EMPTY_BOOL = np.zeros((0,), dtype=bool)


def _soft_unit_bound(delta: np.ndarray) -> np.ndarray:
    """C^1-smooth, strictly increasing map `R -> (-1, 1)` with `g(0)=0, g'(0)=1`."""
    return 0.8 * np.tanh(delta) + 0.2 * (delta / (1.0 + np.abs(delta)))


def winsorized_zscore_1d(
    scores: np.ndarray,
    *,
    min_winsor_count: int = 50,
    q_lo: float = 0.01,
    q_hi: float = 0.99,
    eps_std: float = 1e-8,
) -> np.ndarray:
    """Compute per-frame soft-tail Winsorized Z-Score as `float32[N]`."""
    raw = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = len(raw)
    if not np.isfinite(raw).all():
        raise ValueError("winsorized_zscore_1d received non-finite score values (NaN or Inf).")
    if n <= 1:
        return np.zeros((n,), dtype=np.float32)

    if n >= int(min_winsor_count):
        lo, hi = np.quantile(raw, [float(q_lo), float(q_hi)])
        if hi > lo:
            clipped = np.clip(raw, lo, hi)
            mu_w = float(np.mean(clipped))
            sigma_w = float(np.std(clipped))
            if not np.isfinite(sigma_w) or sigma_w <= eps_std:
                return np.zeros((n,), dtype=np.float32)
            u = (raw - mu_w) / sigma_w
            u_lo = (lo - mu_w) / sigma_w
            u_hi = (hi - mu_w) / sigma_w
            out = u.copy()
            low_mask = u < u_lo
            if np.any(low_mask):
                out[low_mask] = u_lo + _soft_unit_bound(u[low_mask] - u_lo)
            high_mask = u > u_hi
            if np.any(high_mask):
                out[high_mask] = u_hi + _soft_unit_bound(u[high_mask] - u_hi)
            return out.astype(np.float32)

    mu = float(np.mean(raw))
    sigma = float(np.std(raw))
    if not np.isfinite(sigma) or sigma <= eps_std:
        return np.zeros((n,), dtype=np.float32)
    return ((raw - mu) / sigma).astype(np.float32)


def fuse_frame_scores(
    raw_scores: np.ndarray,
    pred_scores: np.ndarray,
    *,
    alpha: float = 0.9,
) -> np.ndarray:
    """Fuse detector raw scores and predicted scorer outputs for a single frame."""
    raw = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
    pred = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    if len(raw) != len(pred):
        raise ValueError(f"Frame score count mismatch: raw={len(raw)} vs pred={len(pred)}")
    w = float(alpha)
    if w == 0.0:
        return raw.copy()
    z_det = winsorized_zscore_1d(raw)
    z_pred = winsorized_zscore_1d(pred)
    if w == 1.0:
        return z_pred
    return ((1.0 - w) * z_det + w * z_pred).astype(np.float32)


def load_and_validate_scores(
    score_path: str | Path,
    cand_offsets: np.ndarray,
    num_grasps: int,
    *,
    required_frames: Sequence[int] | None = None,
) -> np.ndarray:
    """Load predicted scores `.npz` and validate count, `offsets`, and frame coverage."""
    path = Path(score_path)
    expected = np.asarray(cand_offsets, dtype=np.int64).reshape(-1)
    with np.load(path, allow_pickle=False) as sdata:
        key = "scores" if "scores" in sdata.files else sdata.files[0]
        scores = np.asarray(sdata[key], dtype=np.float32).reshape(-1)
        if len(scores) != int(num_grasps):
            raise ValueError(f"Score count mismatch in {path}: {len(scores)} != {int(num_grasps)}")
        if "offsets" in sdata.files:
            score_offsets = np.asarray(sdata["offsets"], dtype=np.int64).reshape(-1)
            if not np.array_equal(score_offsets, expected):
                raise ValueError(
                    f"Score offsets mismatch in {path}: "
                    f"{score_offsets.tolist()} != {expected.tolist()}"
                )
        if "scored_frames" in sdata.files:
            scored = {int(f) for f in np.asarray(sdata["scored_frames"]).reshape(-1).tolist()}
            needed = (
                {int(f) for f in required_frames}
                if required_frames is not None
                else set(range(max(len(expected) - 1, 0)))
            )
            missing = sorted(needed - scored)
            if missing:
                raise ValueError(
                    f"Incomplete score shard {path}: missing {len(missing)} frame(s) "
                    f"(first: {missing[:5]})."
                )
    return scores


def rerank_scene_shard(
    shard: SceneShard,
    predicted_scores: np.ndarray,
    *,
    alpha: float = 0.9,
    score_offsets: np.ndarray | None = None,
) -> SceneShard:
    """Return a copy of `shard` with per-frame Winsorized Z-Score fused scores in `col 0`."""
    pred = np.asarray(predicted_scores, dtype=np.float32).reshape(-1)
    if len(pred) != shard.num_grasps:
        raise ValueError(f"Score count {len(pred)} != shard grasps {shard.num_grasps}")
    if score_offsets is not None:
        s_off = np.asarray(score_offsets, dtype=np.int64).reshape(-1)
        c_off = np.asarray(shard.offsets, dtype=np.int64).reshape(-1)
        if not np.array_equal(s_off, c_off):
            raise ValueError(f"Score offsets mismatch: {s_off.tolist()} != {c_off.tolist()}")

    grasps = shard.grasps.copy()
    w = float(alpha)
    if w == 0.0:
        return SceneShard(grasps=grasps, offsets=shard.offsets.copy())

    for fid in range(shard.num_frames):
        st = int(shard.offsets[fid])
        ed = int(shard.offsets[fid + 1])
        if ed > st:
            grasps[st:ed, 0] = fuse_frame_scores(grasps[st:ed, 0], pred[st:ed], alpha=w)

    return SceneShard(grasps=grasps, offsets=shard.offsets.copy())


def precision_curve_from_sorted_scores(sorted_scores: np.ndarray, top_k: int) -> np.ndarray:
    """Compute `(top_k, len(FRICTION_COEFS))` precision matrix from score-sorted passing mu values."""
    acc = np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32)
    valid = sorted_scores > 0
    limit = min(top_k, len(sorted_scores))
    denom = np.arange(1, limit + 1, dtype=np.float32)
    for fric_idx, fric in enumerate(FRICTION_COEFS):
        pos = ((sorted_scores <= fric) & valid).astype(np.int32)
        cumsum = np.cumsum(pos)
        if limit:
            acc[:limit, fric_idx] = cumsum[:limit] / denom
        if limit < top_k:
            total = int(cumsum[-1]) if cumsum.size else 0
            for k in range(limit, top_k):
                acc[k, fric_idx] = total / float(k + 1)
    return acc


def precision_curve_from_scores(
    all_grasps: np.ndarray,
    all_scores: np.ndarray,
    top_k: int,
) -> np.ndarray:
    """Sort surviving grasps descending by `col 0` and compute precision matrix."""
    order = np.argsort(-all_grasps[:, 0])
    return precision_curve_from_sorted_scores(all_scores[order], top_k=top_k)


def signatures_equal(
    sig_a: tuple[np.ndarray, np.ndarray] | None,
    sig_b: tuple[np.ndarray, np.ndarray],
) -> bool:
    """Compare two `(stable_desc_order, tie_boundaries)` ranking signatures."""
    return (
        sig_a is not None
        and np.array_equal(sig_a[0], sig_b[0])
        and np.array_equal(sig_a[1], sig_b[1])
    )
