# ruff: noqa: PLR0917
"""Shared Numba/NumPy/PyTorch observation geometry, depth, voxel, and PCA normal kernels.

Single source of truth imported by both `genre.kernels.geom` / `genre.kernels.crops`
and `genre.datasets.obs`.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

try:
    from numba import njit
except ImportError:
    njit = None

from genre.kernels.runtime import adaptive_chunk_size

_DEPTH_MIN_M = 0.05
_DEPTH_MAX_M = 2.0
_GPU_RAY_VEC_CACHE: dict[
    tuple[int, int, float, float, float, float, str],
    tuple[torch.Tensor, torch.Tensor],
] = {}


@lru_cache(maxsize=32)
def _normalized_ray_vectors(
    h: int,
    w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cached 1-D normalized camera pixel rays `(u_norm[W], v_norm[H])` in float32."""
    u_1d = np.ascontiguousarray(
        (np.arange(w, dtype=np.float32) - np.float32(cx)) / np.float32(fx),
        dtype=np.float32,
    )
    v_1d = np.ascontiguousarray(
        (np.arange(h, dtype=np.float32) - np.float32(cy)) / np.float32(fy),
        dtype=np.float32,
    )
    return u_1d, v_1d


def _get_gpu_ray_vectors(
    h: int,
    w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached 1-D normalized camera pixel rays on `device` in float32."""
    key = (h, w, fx, fy, cx, cy, str(device))
    cached = _GPU_RAY_VEC_CACHE.get(key)
    if cached is None:
        u_1d, v_1d = _normalized_ray_vectors(h, w, fx, fy, cx, cy)
        cached = (
            torch.from_numpy(u_1d).to(device=device, dtype=torch.float32),
            torch.from_numpy(v_1d).to(device=device, dtype=torch.float32),
        )
        if len(_GPU_RAY_VEC_CACHE) >= 32:
            _GPU_RAY_VEC_CACHE.clear()
        _GPU_RAY_VEC_CACHE[key] = cached
    return cached


@lru_cache(maxsize=16)
def _normalized_ray_grid(
    h: int,
    w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cached 2-D normalized camera pixel ray grids `(u_norm[H, W], v_norm[H, W])`."""
    u_1d, v_1d = _normalized_ray_vectors(h, w, fx, fy, cx, cy)
    u_2d = np.ascontiguousarray(np.broadcast_to(u_1d[None, :], (h, w)), dtype=np.float32)
    v_2d = np.ascontiguousarray(np.broadcast_to(v_1d[:, None], (h, w)), dtype=np.float32)
    return u_2d, v_2d


@lru_cache(maxsize=32)
def _integer_depth_bounds(factor_depth: float) -> tuple[int, int]:
    """Return inclusive raw integer bounds matching `(d > 0) & (0.05 < float(f32(d)/f32(f)) < 2.0)`."""
    f32_factor = np.float32(factor_depth)
    lo = max(1, int(math.floor(_DEPTH_MIN_M * float(factor_depth))))
    while not (float(np.float32(lo) / f32_factor) > _DEPTH_MIN_M):
        lo += 1
    while lo > 1 and float(np.float32(lo - 1) / f32_factor) > _DEPTH_MIN_M:
        lo -= 1

    hi = max(lo - 1, int(math.ceil(_DEPTH_MAX_M * float(factor_depth))))
    while hi >= lo and not (float(np.float32(hi) / f32_factor) < _DEPTH_MAX_M):
        hi -= 1
    while float(np.float32(hi + 1) / f32_factor) < _DEPTH_MAX_M:
        hi += 1
    return lo, hi


def _valid_depth_mask(depth: np.ndarray, factor_depth: float) -> np.ndarray:
    """Compute `(depth > 0) & (0.05 < z < 2.0)` identically for integer and float32 depths.

    Uses float64 threshold comparison on the float32-divided depth values so integer
    depths (via `_integer_depth_bounds`) and float32 depths agree strictly at the
    50 mm / 2.0 m boundaries (avoiding NumPy 2.x NEP 50 float32 promotion of `0.05`).
    """
    if np.issubdtype(depth.dtype, np.integer):
        lo_raw, hi_raw = _integer_depth_bounds(float(factor_depth))
        return (depth >= lo_raw) & (depth <= hi_raw)
    z_f32 = depth.astype(np.float32, copy=False) / np.float32(factor_depth)
    z_cmp = z_f32.astype(np.float64, copy=False)
    return (depth > 0) & (z_cmp > _DEPTH_MIN_M) & (z_cmp < _DEPTH_MAX_M)


def backproject_depth(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    factor_depth: float,
    *,
    organized: bool = True,
) -> np.ndarray:
    """Back-project a uint16/float depth image into camera-frame XYZ (meters)."""
    h, w = depth.shape[:2]
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    u_norm, v_norm = _normalized_ray_grid(h, w, fx, fy, cx, cy)
    z = depth.astype(np.float32) / np.float32(factor_depth)
    cloud = np.empty((h, w, 3), dtype=np.float32)
    np.multiply(u_norm, z, out=cloud[:, :, 0])
    np.multiply(v_norm, z, out=cloud[:, :, 1])
    cloud[:, :, 2] = z
    return cloud if organized else cloud.reshape(-1, 3)


def _extract_valid_cloud_numpy(
    depth: np.ndarray,
    seg_mask: np.ndarray,
    intrinsic: np.ndarray,
    factor_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = depth.shape[:2]
    valid = _valid_depth_mask(depth, factor_depth)
    z_valid = depth[valid].astype(np.float32)
    n_valid = int(z_valid.size)
    if n_valid == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=seg_mask.dtype)
    z_valid /= np.float32(factor_depth)
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    u_norm, v_norm = _normalized_ray_grid(h, w, fx, fy, cx, cy)
    pts = np.empty((n_valid, 3), dtype=np.float32)
    pts[:, 0] = u_norm[valid] * z_valid
    pts[:, 1] = v_norm[valid] * z_valid
    pts[:, 2] = z_valid
    return pts, seg_mask[valid]


def _transform_aabb_bounds(
    fg_pts: np.ndarray,
    r_t: np.ndarray,
    p_t: np.ndarray,
    margin_f32: np.float32,
) -> tuple[np.float32, np.float32, np.float32, np.float32, np.float32, np.float32]:
    fmin0 = fmin1 = fmin2 = np.float32(3.4e38)
    fmax0 = fmax1 = fmax2 = np.float32(-3.4e38)
    for i in range(fg_pts.shape[0]):
        fx, fy, fz = fg_pts[i, 0], fg_pts[i, 1], fg_pts[i, 2]
        tx = fx * r_t[0, 0] + fy * r_t[0, 1] + fz * r_t[0, 2] + p_t[0]
        ty = fx * r_t[1, 0] + fy * r_t[1, 1] + fz * r_t[1, 2] + p_t[1]
        tz = fx * r_t[2, 0] + fy * r_t[2, 1] + fz * r_t[2, 2] + p_t[2]
        fmin0, fmax0 = min(fmin0, tx), max(fmax0, tx)
        fmin1, fmax1 = min(fmin1, ty), max(fmax1, ty)
        fmin2, fmax2 = min(fmin2, tz), max(fmax2, tz)
    lo2 = max(np.float32(-0.02), fmin2 - margin_f32)
    return (
        fmin0 - margin_f32,
        fmax0 + margin_f32,
        fmin1 - margin_f32,
        fmax1 + margin_f32,
        lo2,
        fmax2 + margin_f32,
    )


def _filter_tabletop_numba(
    pts: np.ndarray,
    fg_pts: np.ndarray,
    r_t: np.ndarray,
    p_t: np.ndarray,
    margin_f32: np.float32,
) -> np.ndarray:
    lo0, hi0, lo1, hi1, lo2, hi2 = _transform_aabb_bounds(fg_pts, r_t, p_t, margin_f32)
    n = pts.shape[0]
    out = np.empty((n, 3), dtype=np.float32)
    cnt = 0
    for i in range(n):
        px, py, pz = pts[i, 0], pts[i, 1], pts[i, 2]
        tx = px * r_t[0, 0] + py * r_t[0, 1] + pz * r_t[0, 2] + p_t[0]
        if not (lo0 <= tx <= hi0):
            continue
        ty = px * r_t[1, 0] + py * r_t[1, 1] + pz * r_t[1, 2] + p_t[1]
        if not (lo1 <= ty <= hi1):
            continue
        tz = px * r_t[2, 0] + py * r_t[2, 1] + pz * r_t[2, 2] + p_t[2]
        if lo2 <= tz <= hi2:
            out[cnt, 0], out[cnt, 1], out[cnt, 2] = px, py, pz
            cnt += 1
    return out[:cnt] if cnt * 2 >= n else out[:cnt].copy()


def _depth_table_counts_numba(
    depth: np.ndarray,
    seg_mask: np.ndarray,
    u_1d: np.ndarray,
    v_1d: np.ndarray,
    depth_params: tuple[int, int, np.float32],
    table_params: tuple[np.ndarray, np.ndarray],
) -> tuple[int, int, np.ndarray, np.ndarray]:
    lo_raw, hi_raw, factor_f32 = depth_params
    r_t, p_t = table_params
    h, w = depth.shape
    counts = np.zeros(256, dtype=np.int64)
    bounds = np.array([3.4e38, -3.4e38, 3.4e38, -3.4e38, 3.4e38, -3.4e38], dtype=np.float32)
    n_valid = 0
    n_fg = 0
    for y in range(h):
        vy = v_1d[y]
        for x in range(w):
            d = depth[y, x]
            if not (lo_raw <= d <= hi_raw):
                continue
            n_valid += 1
            s = int(seg_mask[y, x])
            if s <= 0:
                continue
            n_fg += 1
            counts[s] += 1
            z = np.float32(d) / factor_f32
            px, py = u_1d[x] * z, vy * z
            tx = px * r_t[0, 0] + py * r_t[0, 1] + z * r_t[0, 2] + p_t[0]
            ty = px * r_t[1, 0] + py * r_t[1, 1] + z * r_t[1, 2] + p_t[1]
            tz = px * r_t[2, 0] + py * r_t[2, 1] + z * r_t[2, 2] + p_t[2]
            bounds[0], bounds[1] = min(bounds[0], tx), max(bounds[1], tx)
            bounds[2], bounds[3] = min(bounds[2], ty), max(bounds[3], ty)
            bounds[4], bounds[5] = min(bounds[4], tz), max(bounds[5], tz)
    return n_valid, n_fg, counts, bounds


def _build_offsets_numba(
    counts: np.ndarray, include_objects: bool
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(257, dtype=np.int64)
    if not include_objects:
        return offsets, np.zeros(256, dtype=np.int64)
    acc = 0
    for uid in range(256):
        offsets[uid] = acc
        acc += counts[uid]
    offsets[256] = acc
    return offsets, offsets[:-1].copy()


def _precompute_depth_seg_numba(
    depth: np.ndarray,
    seg_mask: np.ndarray,
    u_1d: np.ndarray,
    v_1d: np.ndarray,
    depth_params: tuple[int, int, np.float32],
    table_params: tuple[np.ndarray, np.ndarray, np.float32],
    include_objects: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lo_raw, hi_raw, factor_f32 = depth_params
    r_t, p_t, margin_f32 = table_params
    n_valid, n_fg, counts, bounds = _depth_table_counts_numba(
        depth, seg_mask, u_1d, v_1d, depth_params, (r_t, p_t)
    )
    if n_valid == 0:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty, np.zeros(257, dtype=np.int64)

    do_crop = (n_fg > 0) and (margin_f32 > np.float32(0.0))
    lo0, hi0 = bounds[0] - margin_f32, bounds[1] + margin_f32
    lo1, hi1 = bounds[2] - margin_f32, bounds[3] + margin_f32
    lo2 = max(np.float32(-0.02), bounds[4] - margin_f32)
    hi2 = bounds[5] + margin_f32

    offsets, cursors = _build_offsets_numba(counts, include_objects)
    obj_flat = (
        np.empty((n_fg, 3), dtype=np.float32)
        if include_objects
        else np.zeros((0, 3), dtype=np.float32)
    )
    fg_pts = np.empty((n_fg, 3), dtype=np.float32)
    scene_buf = np.empty((n_valid, 3), dtype=np.float32)
    fi = si = 0
    h, w = depth.shape
    for y in range(h):
        vy = v_1d[y]
        for x in range(w):
            d = depth[y, x]
            if not (lo_raw <= d <= hi_raw):
                continue
            z = np.float32(d) / factor_f32
            px, py = u_1d[x] * z, vy * z
            s = int(seg_mask[y, x])
            if s > 0:
                fg_pts[fi, 0], fg_pts[fi, 1], fg_pts[fi, 2] = px, py, z
                fi += 1
                if include_objects:
                    ci = cursors[s]
                    obj_flat[ci, 0], obj_flat[ci, 1], obj_flat[ci, 2] = px, py, z
                    cursors[s] = ci + 1
            keep = not do_crop
            if not keep:
                tx = px * r_t[0, 0] + py * r_t[0, 1] + z * r_t[0, 2] + p_t[0]
                ty = px * r_t[1, 0] + py * r_t[1, 1] + z * r_t[1, 2] + p_t[1]
                tz = px * r_t[2, 0] + py * r_t[2, 1] + z * r_t[2, 2] + p_t[2]
                keep = (lo0 <= tx <= hi0) and (lo1 <= ty <= hi1) and (lo2 <= tz <= hi2)
            if keep:
                scene_buf[si, 0], scene_buf[si, 1], scene_buf[si, 2] = px, py, z
                si += 1
    scene_out = scene_buf[:si] if si * 2 >= n_valid else scene_buf[:si].copy()
    return scene_out, fg_pts, obj_flat, offsets


def _hash_insert_point_numba(
    ht_keys: np.ndarray,
    ht_sums: np.ndarray,
    ht_cnt: np.ndarray,
    used_slots: np.ndarray,
    state: np.ndarray,
    key: np.int64,
    pt: tuple[np.float32, np.float32, np.float32],
    mask: np.int64,
) -> bool:
    slot = (key * np.int64(2654435761) ^ (key >> np.int64(16))) & mask
    max_load = ht_keys.shape[0] // 2
    while True:
        cur = ht_keys[slot]
        if cur == key:
            ht_sums[slot, 0] += float(pt[0])
            ht_sums[slot, 1] += float(pt[1])
            ht_sums[slot, 2] += float(pt[2])
            ht_cnt[slot] += 1
            return True
        if cur == -1:
            n_used = int(state[0])
            if n_used >= max_load:
                return False
            ht_keys[slot] = key
            ht_sums[slot, 0] = float(pt[0])
            ht_sums[slot, 1] = float(pt[1])
            ht_sums[slot, 2] = float(pt[2])
            ht_cnt[slot] = 1
            used_slots[n_used] = slot
            state[0] = n_used + 1
            return True
        slot = (slot + np.int64(1)) & mask


def _voxelize_points_numba(
    pts: np.ndarray,
    scale_f32: np.float32,
    use_round: bool,
    ht_cap: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float32), 0
    pmin = pts[0].copy()
    pmax = pts[0].copy()
    for i in range(1, n):
        for axis in range(3):
            v = pts[i, axis]
            if v < pmin[axis]:
                pmin[axis] = v
            elif v > pmax[axis]:
                pmax[axis] = v
    bias = np.float32(0.5) if use_round else np.float32(0.0)
    dim1 = np.int64(math.floor(float(np.float32((pmax[1] - pmin[1]) * scale_f32 + bias)))) + 1
    dim2 = np.int64(math.floor(float(np.float32((pmax[2] - pmin[2]) * scale_f32 + bias)))) + 1
    ht_keys = np.full(ht_cap, np.int64(-1), dtype=np.int64)
    ht_sums = np.zeros((ht_cap, 3), dtype=np.float64)
    ht_cnt = np.zeros(ht_cap, dtype=np.int64)
    used_slots = np.empty(ht_cap // 2 + 1, dtype=np.int64)
    state = np.zeros(1, dtype=np.int64)
    mask = np.int64(ht_cap - 1)
    for i in range(n):
        px, py, pz = pts[i, 0], pts[i, 1], pts[i, 2]
        cx = np.int64(math.floor(float(np.float32((px - pmin[0]) * scale_f32 + bias))))
        cy = np.int64(math.floor(float(np.float32((py - pmin[1]) * scale_f32 + bias))))
        cz = np.int64(math.floor(float(np.float32((pz - pmin[2]) * scale_f32 + bias))))
        key = (cx * dim1 + cy) * dim2 + cz
        if not _hash_insert_point_numba(
            ht_keys, ht_sums, ht_cnt, used_slots, state, key, (px, py, pz), mask
        ):
            return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float32), 1
    n_used = int(state[0])
    out_keys = np.empty(n_used, dtype=np.int64)
    out_pts = np.empty((n_used, 3), dtype=np.float32)
    for i in range(n_used):
        s = used_slots[i]
        out_keys[i] = ht_keys[s]
        inv_c = 1.0 / float(ht_cnt[s])
        out_pts[i, 0] = np.float32(ht_sums[s, 0] * inv_c)
        out_pts[i, 1] = np.float32(ht_sums[s, 1] * inv_c)
        out_pts[i, 2] = np.float32(ht_sums[s, 2] * inv_c)
    return out_keys, out_pts, 0


if njit is not None:
    _transform_aabb_bounds = njit(cache=True, nogil=True)(_transform_aabb_bounds)
    _filter_tabletop_numba = njit(cache=True, nogil=True)(_filter_tabletop_numba)
    _depth_table_counts_numba = njit(cache=True, nogil=True)(_depth_table_counts_numba)
    _build_offsets_numba = njit(cache=True, nogil=True)(_build_offsets_numba)
    _precompute_depth_seg_numba = njit(cache=True, nogil=True)(_precompute_depth_seg_numba)
    _hash_insert_point_numba = njit(cache=True, nogil=True)(_hash_insert_point_numba)
    _voxelize_points_numba = njit(cache=True, nogil=True)(_voxelize_points_numba)


def _filter_tabletop_axis_shortcircuit(
    pts: np.ndarray,
    fg_pts: np.ndarray,
    t_tc: np.ndarray,
    workspace_margin: float,
) -> np.ndarray:
    """Axis-by-axis tabletop AABB filter (preserves full cloud when `fg_pts` is empty)."""
    if len(pts) == 0 or len(fg_pts) == 0 or workspace_margin <= 0.0:
        return np.ascontiguousarray(pts, dtype=np.float32)
    r_t = np.ascontiguousarray(t_tc[:3, :3], dtype=np.float32)
    p_t = np.ascontiguousarray(t_tc[:3, 3], dtype=np.float32)
    if njit is not None:
        return np.ascontiguousarray(
            _filter_tabletop_numba(
                np.ascontiguousarray(pts, dtype=np.float32),
                np.ascontiguousarray(fg_pts, dtype=np.float32),
                r_t,
                p_t,
                np.float32(workspace_margin),
            ),
            dtype=np.float32,
        )
    fg_tab = fg_pts @ r_t.T + p_t
    margin_f = np.float32(workspace_margin)
    lo = fg_tab.min(axis=0) - margin_f
    hi = fg_tab.max(axis=0) + margin_f
    lo[2] = max(np.float32(-0.02), lo[2])
    pts_tab = pts @ r_t.T + p_t
    keep = ((pts_tab >= lo) & (pts_tab <= hi)).all(axis=1)
    return np.ascontiguousarray(pts[keep], dtype=np.float32)


def _voxelize_points_numpy(
    points: np.ndarray, voxel_size: float, *, mode: str = "round"
) -> np.ndarray:
    """Voxel-centroid downsampler supporting `'round'` (`floor+0.5`) and `'floor'` modes."""
    if mode not in ("round", "floor"):
        raise ValueError(f"Unknown voxelization mode {mode!r}; expected 'round' or 'floor'.")
    if len(points) == 0 or voxel_size <= 0.0:
        return np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    pts = np.ascontiguousarray(points, dtype=np.float32)
    if njit is not None:
        keys, pts_u, status = _voxelize_points_numba(
            pts, np.float32(1.0 / float(voxel_size)), mode == "round", 262144
        )
        if status == 0:
            order = np.argsort(keys) if len(keys) > 1 else None
            return np.ascontiguousarray(pts_u[order] if order is not None else pts_u)
    pmin = pts.min(axis=0)
    if mode == "floor":
        cells = np.floor((pts - pmin) * np.float32(1.0 / float(voxel_size))).astype(np.int64)
    else:
        cells = np.floor((pts - pmin) / np.float32(voxel_size) + np.float32(0.5)).astype(np.int64)
    dims = cells.max(axis=0) + 1
    keys = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    sums = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(sums, inv, pts.astype(np.float64))
    return np.ascontiguousarray((sums / counts[:, None]).astype(np.float32))


def voxel_downsample_torch(points: torch.Tensor, voxel_size: float) -> torch.Tensor:
    """Device-agnostic (CPU/CUDA) centroid voxel downsampling (`floor` mode)."""
    if points.numel() == 0 or voxel_size <= 0.0:
        return points.reshape(-1, 3)
    with torch.autocast(device_type=points.device.type, enabled=False):
        pts = points.float()
        pmin = pts.min(dim=0, keepdim=True).values
        coords = torch.floor((pts - pmin) / float(voxel_size)).to(torch.int64)
        dims = coords.max(dim=0).values + 1
        keys = (coords[:, 0] * dims[1] + coords[:, 1]) * dims[2] + coords[:, 2]
        uniq, inv = torch.unique(keys, return_inverse=True)
        n_vox = uniq.shape[0]
        sums = torch.zeros((n_vox, 3), device=pts.device, dtype=torch.float64)
        counts = torch.zeros((n_vox, 1), device=pts.device, dtype=torch.float64)
        sums.index_add_(0, inv, pts.to(torch.float64))
        counts.index_add_(
            0, inv, torch.ones((pts.shape[0], 1), device=pts.device, dtype=torch.float64)
        )
        return (sums / counts.clamp_min(1.0)).to(torch.float32)


def _try_triton_knn(q_f: torch.Tensor, pts: torch.Tensor, k_eff: int) -> torch.Tensor | None:
    if not pts.is_cuda:
        return None
    try:
        from genre.kernels.geom import spatial_knn_3d_triton
    except ImportError:
        return None
    return spatial_knn_3d_triton(q_f, pts, k_eff)


@torch.no_grad()
def estimate_normals_pca_torch(
    points: torch.Tensor,
    *,
    k: int = 20,
    viewpoint: torch.Tensor | None = None,
    query_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched k-NN PCA surface normal estimation oriented toward `viewpoint` (default origin)."""
    n = points.shape[0]
    q_pts = points if query_indices is None else points[query_indices]
    n_q = q_pts.shape[0]
    if n_q == 0 or n == 0:
        return torch.zeros((n_q, 3), dtype=torch.float32, device=points.device)
    if n < 3:
        out = torch.zeros((n_q, 3), dtype=torch.float32, device=points.device)
        out[:, 2] = -1.0
        return out

    with torch.autocast(device_type=points.device.type, enabled=False):
        pts = points.float()
        q_f = pts if query_indices is None else q_pts.float()
        k_eff = min(int(k), n)
        nn_idx = _try_triton_knn(q_f, pts, k_eff)
        if nn_idx is None:
            chunk = adaptive_chunk_size(n, max_pair_elements=24_000_000, max_chunk=2048)
            parts = []
            for st in range(0, n_q, chunk):
                d = torch.cdist(
                    q_f[st : st + chunk], pts, compute_mode="donot_use_mm_for_euclid_dist"
                )
                parts.append(torch.topk(d, k=k_eff, dim=1, largest=False).indices)
            nn_idx = torch.cat(parts, dim=0)
        nb = pts[nn_idx]
        centered = nb - nb.mean(dim=1, keepdim=True)
        cov = torch.matmul(centered.transpose(1, 2), centered).float() / float(max(k_eff, 1))
        normals = torch.linalg.eigh(cov).eigenvectors[:, :, 0]
        to_cam = (
            -q_f
            if viewpoint is None
            else viewpoint.to(pts.device, dtype=torch.float32).reshape(1, 3) - q_f
        )
        return torch.where((normals * to_cam).sum(dim=1, keepdim=True) < 0, -normals, normals)


__all__ = [
    "_DEPTH_MAX_M",
    "_DEPTH_MIN_M",
    "_build_offsets_numba",
    "_depth_table_counts_numba",
    "_extract_valid_cloud_numpy",
    "_filter_tabletop_axis_shortcircuit",
    "_filter_tabletop_numba",
    "_get_gpu_ray_vectors",
    "_hash_insert_point_numba",
    "_integer_depth_bounds",
    "_normalized_ray_grid",
    "_normalized_ray_vectors",
    "_precompute_depth_seg_numba",
    "_transform_aabb_bounds",
    "_valid_depth_mask",
    "_voxelize_points_numba",
    "_voxelize_points_numpy",
    "backproject_depth",
    "estimate_normals_pca_torch",
    "voxel_downsample_torch",
]
