"""Fast CPU force-closure & nearest-neighbor kernel matching official graspnetAPI."""

from __future__ import annotations

import math
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from autolab_core import SimilarityTransform
from graspnetAPI.utils import eval_utils
from graspnetAPI.utils.config import get_config
from graspnetAPI.utils.dexnet.grasping.grasp_quality_config import GraspQualityConfigFactory
from graspnetAPI.utils.dexnet.grasping.meshpy.sdf import Sdf3D
from scipy.spatial import cKDTree

from genre.core.types import (
    COLLISION_OTHER,
    COLLISION_SELF,
    COLLISION_TABLE,
)

try:
    from numba import njit, prange
except ImportError:
    njit = None
    prange = range

FRICTION_COEFS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
FC_LIST_DESC = np.array([1.2, 1.0, 0.8, 0.6, 0.4, 0.2], dtype=np.float64)

_OFFICIAL_CLOSEST = eval_utils.compute_closest_points
_OFFICIAL_SCORE = eval_utils.get_grasp_score
_OFFICIAL_DISTANCE = Sdf3D._signed_distance
_TRANSFORM_MATRIX = SimilarityTransform.matrix

_SDF_CORNERS = np.zeros((Sdf3D.num_interpolants, 3), dtype=np.intp)
_SDF_CORNERS[Sdf3D.max_coords_x, 0] = 1
_SDF_CORNERS[Sdf3D.max_coords_y, 1] = 1
_SDF_CORNERS[Sdf3D.max_coords_z, 2] = 1


def build_force_closure_configs(config: dict | None = None) -> dict[float, object]:
    """Pre-build Dex-Net GraspQualityConfig objects for mu in {1.2, 1.0, ..., 0.2}."""
    cfg = get_config() if config is None else config
    result: dict[float, object] = {}
    for mu in FC_LIST_DESC:
        key = round(float(mu), 2)
        cfg["metrics"]["force_closure"]["friction_coef"] = key
        result[key] = GraspQualityConfigFactory.create_config(cfg["metrics"]["force_closure"])
    return result


def closest_points(
    points: np.ndarray,
    scene: np.ndarray,
    *,
    tree: cKDTree | None = None,
) -> np.ndarray:
    """KDTree nearest-neighbor lookup with official first-index tie-break resolution."""
    if len(points) == 0:
        return np.zeros((0,), dtype=np.int64)
    dtype = np.result_type(points.dtype, scene.dtype)
    if (
        len(scene) < 2
        or dtype not in (np.dtype("float32"), np.dtype("float64"))
        or not np.isfinite(points).all()
        or not np.isfinite(scene).all()
    ):
        return _OFFICIAL_CLOSEST(points, scene)

    kd = cKDTree(scene) if tree is None else tree
    distance, candidates = kd.query(points, k=2)
    matched = np.asarray(candidates[:, 0], dtype=np.int64).copy()
    # Resolve exact and floating-point ties using the official O(NM) argmin rule.
    tolerance = 16.0 * np.finfo(dtype).eps * np.maximum(distance[:, 1], 1.0)
    ambiguous = np.flatnonzero(distance[:, 1] - distance[:, 0] <= tolerance)
    for start in range(0, len(ambiguous), 16):
        rows = ambiguous[start : start + 16]
        matched[rows] = _OFFICIAL_CLOSEST(points[rows], scene)
    return matched


def grasp_score(grasp, obj, coefficients, config) -> float:
    """Compute smallest passing friction coef with one finger-close and early stop."""
    frictions = [round(float(value), 2) for value in coefficients]
    params = [config[value] for value in frictions]
    check_approach = params[0].check_approach
    if any(
        p.quality_method != "force_closure" or p.check_approach != check_approach for p in params
    ):
        return _OFFICIAL_SCORE(grasp, obj, coefficients, config)

    found, contacts = grasp.close_fingers(obj, check_approach=check_approach, vis=False)
    if not found:
        return -1.0
    quality = -1.0
    for friction, cfg_at_mu in zip(frictions, params, strict=True):
        if not eval_utils.PointGraspMetrics3D.grasp_quality(
            grasp, obj, cfg_at_mu, contacts=contacts
        ):
            break
        quality = friction
    return quality


def _interpolate_sdf(grid: np.ndarray, coords: np.ndarray) -> float:
    nx, ny, nz = grid.shape
    x, y, z = np.float64(coords[0]), np.float64(coords[1]), np.float64(coords[2])
    if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
        return np.nan
    x, y, z = min(x, nx - 1), min(y, ny - 1), min(z, nz - 1)
    ix, iy, iz = int(x), int(y), int(z)
    value = 0.0
    # Match Dex-Net's exact corner traversal order and arithmetic.
    for corner in _SDF_CORNERS:
        cx, cy, cz = ix + corner[0], iy + corner[1], iz + corner[2]
        weight = (1.0 - abs(cx - x)) * (1.0 - abs(cy - y)) * (1.0 - abs(cz - z))
        sample = grid[cx, cy, cz] if cx < nx and cy < ny and cz < nz else 0.0
        value = value + weight * sample
    return value


def _closest_surface_point(surface: np.ndarray, coords: np.ndarray) -> int:
    nearest = 0
    best = math.inf
    for index in range(len(surface)):
        dx = surface[index, 0] - np.float64(coords[0])
        dy = surface[index, 1] - np.float64(coords[1])
        dz = surface[index, 2] - np.float64(coords[2])
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        if distance < best:
            nearest = index
            best = distance
    return nearest


if njit is not None:
    _interpolate_sdf = njit(cache=True, nogil=True)(_interpolate_sdf)
    _closest_surface_point = njit(cache=True, nogil=True)(_closest_surface_point)


def _signed_distance(sdf: Sdf3D, coords: np.ndarray) -> float:
    if (
        type(sdf) is Sdf3D
        and isinstance(coords, np.ndarray)
        and coords.shape == (3,)
        and coords.dtype.kind == "f"
        and coords.dtype.itemsize in (4, 8)
        and sdf.data_.dtype.kind == "f"
        and sdf.data_.dtype.itemsize in (4, 8)
    ):
        value = _interpolate_sdf(sdf.data_, coords)
        if not math.isnan(value):
            return value
        surface = sdf.surface_for_signed_val
        if (
            np.isfinite(coords).all()
            and (np.any(coords < 0) or np.any(coords >= sdf.dims_))
            and len(surface) > 0
            and surface.dtype == np.int64
        ):
            index = surface[_closest_surface_point(surface, coords)]
            closest = sdf.transform_pt_grid_to_obj(index)
            distance = np.linalg.norm(closest - sdf.transform_pt_grid_to_obj(coords))
            return distance + sdf.data_[tuple(index)]
    return _OFFICIAL_DISTANCE(sdf, coords)


@contextmanager
def accelerated_graspnet_eval(*, dex_models: Iterable[object] = (), compiled_sdf: bool = True):
    """Temporarily accelerate graspnetAPI eval_utils and Dex-Net SDF queries."""
    old_closest = eval_utils.compute_closest_points
    old_score = eval_utils.get_grasp_score
    old_distance = Sdf3D._signed_distance
    old_matrix = SimilarityTransform.matrix

    matrices = {
        id(transform): _TRANSFORM_MATRIX.fget(transform)
        for model in dex_models
        if type(getattr(model, "sdf", None)) is Sdf3D
        for transform in (model.sdf.T_grid_world_, model.sdf.T_world_grid_)
    }

    def cached_matrix(transform: SimilarityTransform) -> np.ndarray:
        cached = matrices.get(id(transform))
        return cached if cached is not None else _TRANSFORM_MATRIX.fget(transform)

    eval_utils.compute_closest_points = closest_points
    eval_utils.get_grasp_score = grasp_score
    if compiled_sdf and njit is not None:
        Sdf3D._signed_distance = _signed_distance
    if matrices:
        SimilarityTransform.matrix = property(cached_matrix)
    try:
        yield
    finally:
        SimilarityTransform.matrix = old_matrix
        Sdf3D._signed_distance = old_distance
        eval_utils.compute_closest_points = old_closest
        eval_utils.get_grasp_score = old_score


def _build_normal_offsets(delta: float = 1.5) -> np.ndarray:
    """Precompute the exact 27-point sphere offsets used by `Sdf3D.surface_normal`."""
    offsets = np.zeros((27, 3), dtype=np.float64)
    idx = 0
    for dx in (-delta, 0.0, delta):
        for dy in (-delta, 0.0, delta):
            for dz in (-delta, 0.0, delta):
                if dx != 0.0 or dy != 0.0 or dz != 0.0:
                    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
                    offsets[idx, 0] = delta * dx / norm
                    offsets[idx, 1] = delta * dy / norm
                    offsets[idx, 2] = delta * dz / norm
                idx += 1
    return offsets


_SURFACE_NORMAL_OFFSETS = _build_normal_offsets(1.5)
_FC_ATAN_DESC = np.array([math.atan(v) for v in FC_LIST_DESC], dtype=np.float64)
_MU_EXACT_CAP = 65500.0


@dataclass(frozen=True)
class SdfNumbaBundle:
    """Contiguous numeric view of a Dex-Net `Sdf3D` for compiled Numba queries."""

    data: np.ndarray  # float64[nx, ny, nz]
    surface: np.ndarray  # int64[S, 3]
    surface_thresh: float
    m_wg: np.ndarray  # float64[3, 4] (world -> grid)
    scale_wg: float
    m_gw: np.ndarray  # float64[3, 4] (grid -> world)
    r_gw: np.ndarray  # float64[3, 3] (grid -> world direction)
    safe_oob_grid_dist: float = math.inf


def extract_sdf_bundle(dex_model: object) -> SdfNumbaBundle:
    """Extract contiguous NumPy arrays from a Dex-Net `GraspableObject3D`."""
    sdf = dex_model.sdf
    data = np.ascontiguousarray(sdf.data_, dtype=np.float64)
    surface = np.ascontiguousarray(sdf.surface_for_signed_val, dtype=np.int64)
    surface_thresh = float(sdf.surface_thresh_)
    scale_wg = float(sdf.T_world_grid_.scale)
    scale_gw = float(sdf.T_grid_world_.scale)

    # Rigorous conservative out-of-bounds skip distance (grid units):
    # Every surface voxel lies inside [0, nx-1] x [0, ny-1] x [0, nz-1]. For any OOB point
    # whose grid distance to that box exceeds `safe_oob_grid_dist`, its world distance to
    # every surface voxel exceeds `surface_thresh + max(0, -min_surf_sdf)`, guaranteeing
    # `_signed_distance_pt_numba(...) > surface_thresh` without running the O(S) surface scan.
    safe_oob_grid_dist = math.inf
    if len(surface) > 0 and scale_gw > 0.0:
        nx, ny, nz = data.shape
        if (
            int(surface[:, 0].min()) >= 0
            and int(surface[:, 0].max()) < nx
            and int(surface[:, 1].min()) >= 0
            and int(surface[:, 1].max()) < ny
            and int(surface[:, 2].min()) >= 0
            and int(surface[:, 2].max()) < nz
        ):
            min_surf_sdf = float(np.min(data[surface[:, 0], surface[:, 1], surface[:, 2]]))
            safe_world = surface_thresh + max(0.0, -min_surf_sdf) + 1e-4
            safe_oob_grid_dist = float(safe_world / scale_gw + 1e-2)

    return SdfNumbaBundle(
        data=data,
        surface=surface,
        surface_thresh=surface_thresh,
        m_wg=np.ascontiguousarray(sdf.T_world_grid_.matrix[:3, :4], dtype=np.float64),
        scale_wg=scale_wg,
        m_gw=np.ascontiguousarray(sdf.T_grid_world_.matrix[:3, :4], dtype=np.float64),
        r_gw=np.ascontiguousarray(sdf.T_grid_world_.rotation, dtype=np.float64),
        safe_oob_grid_dist=safe_oob_grid_dist,
    )


def _oob_definitely_above_thresh_numba(
    x: float,
    y: float,
    z: float,
    nx: int,
    ny: int,
    nz: int,
    safe_oob_grid_dist: float,
) -> bool:
    """Return True iff OOB point `(x, y, z)` is provably beyond `surface_thresh` from the surface."""
    if not math.isfinite(safe_oob_grid_dist):
        return False
    dx = -x if x < 0.0 else (x - (nx - 1.0) if x > nx - 1.0 else 0.0)
    dy = -y if y < 0.0 else (y - (ny - 1.0) if y > ny - 1.0 else 0.0)
    dz = -z if z < 0.0 else (z - (nz - 1.0) if z > nz - 1.0 else 0.0)
    return (dx * dx + dy * dy + dz * dz) > (safe_oob_grid_dist * safe_oob_grid_dist)


def _signed_distance_pt_numba(
    grid: np.ndarray,
    surface: np.ndarray,
    m_gw: np.ndarray,
    x: float,
    y: float,
    z: float,
) -> float:
    """Bit-exact Numba replica of `Sdf3D._signed_distance` for a single 3D grid point."""
    nx, ny, nz = grid.shape
    if 0.0 <= x < nx and 0.0 <= y < ny and 0.0 <= z < nz:
        cx_c = x if x <= nx - 1 else float(nx - 1)
        cy_c = y if y <= ny - 1 else float(ny - 1)
        cz_c = z if z <= nz - 1 else float(nz - 1)
        ix = int(cx_c)
        iy = int(cy_c)
        iz = int(cz_c)
        value = 0.0
        for c_idx in range(8):
            gx = ix + _SDF_CORNERS[c_idx, 0]
            gy = iy + _SDF_CORNERS[c_idx, 1]
            gz = iz + _SDF_CORNERS[c_idx, 2]
            w = (1.0 - abs(gx - cx_c)) * (1.0 - abs(gy - cy_c)) * (1.0 - abs(gz - cz_c))
            sample = grid[gx, gy, gz] if (gx < nx and gy < ny and gz < nz) else 0.0
            value += w * sample
        return value

    # Out-of-bounds fallback matching `Sdf3D._signed_distance`.
    ns = len(surface)
    best_i = 0
    best_d = math.inf
    for idx in range(ns):
        dx = surface[idx, 0] - x
        dy = surface[idx, 1] - y
        dz = surface[idx, 2] - z
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d < best_d:
            best_d = d
            best_i = idx
    sx = np.float32(surface[best_i, 0])
    sy = np.float32(surface[best_i, 1])
    sz = np.float32(surface[best_i, 2])
    qx = np.float32(x)
    qy = np.float32(y)
    qz = np.float32(z)
    ox1 = m_gw[0, 0] * sx + m_gw[0, 1] * sy + m_gw[0, 2] * sz + m_gw[0, 3]
    oy1 = m_gw[1, 0] * sx + m_gw[1, 1] * sy + m_gw[1, 2] * sz + m_gw[1, 3]
    oz1 = m_gw[2, 0] * sx + m_gw[2, 1] * sy + m_gw[2, 2] * sz + m_gw[2, 3]
    ox2 = m_gw[0, 0] * qx + m_gw[0, 1] * qy + m_gw[0, 2] * qz + m_gw[0, 3]
    oy2 = m_gw[1, 0] * qx + m_gw[1, 1] * qy + m_gw[1, 2] * qz + m_gw[1, 3]
    oz2 = m_gw[2, 0] * qx + m_gw[2, 1] * qy + m_gw[2, 2] * qz + m_gw[2, 3]
    ddx = ox1 - ox2
    ddy = oy1 - oy2
    ddz = oz1 - oz2
    return (
        math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
        + grid[surface[best_i, 0], surface[best_i, 1], surface[best_i, 2]]
    )


def _find_zero_crossing_quadratic_numba(
    x1x: float,
    x1y: float,
    x1z: float,
    y1: float,
    x2x: float,
    x2y: float,
    x2z: float,
    y2: float,
    x3x: float,
    x3y: float,
    x3z: float,
    y3: float,
) -> tuple[bool, float, float, float]:
    """Exact Numba replica of `Sdf3D.find_zero_crossing_quadratic(..., eps=1.0)`."""
    dx12 = x2x - x1x
    dy12 = x2y - x1y
    dz12 = x2z - x1z
    norm12 = math.sqrt(dx12 * dx12 + dy12 * dy12 + dz12 * dz12)
    if norm12 == 0.0:
        return False, 0.0, 0.0, 0.0
    vx = dx12 / norm12
    vy = dy12 / norm12
    vz = dz12 / norm12

    if vx != 0.0:
        t2 = dx12 / vx
        t3 = (x3x - x1x) / vx
    elif vy != 0.0:
        t2 = dy12 / vy
        t3 = (x3y - x1y) / vy
    elif vz != 0.0:
        t2 = dz12 / vz
        t3 = (x3z - x1z) / vz
    else:
        return False, 0.0, 0.0, 0.0

    # Solve [[0, 0, 1], [t2^2, t2, 1], [t3^2, t3, 1]] @ [w0, w1, w2] = [y1, y2, y3]
    det = t2 * t3 * (t2 - t3)
    if abs(det) < 1e-18:
        return False, 0.0, 0.0, 0.0
    dy2 = y2 - y1
    dy3 = y3 - y1
    w0 = (dy2 * t3 - dy3 * t2) / det
    w1 = (t2 * t2 * dy3 - t3 * t3 * dy2) / det
    w2 = y1

    if abs(w0) < 1e-10:
        return False, 0.0, 0.0, 0.0

    disc = w1 * w1 - 4.0 * w0 * w2
    has_root = False
    t_zc = 0.0
    if disc >= 0.0:
        sq = math.sqrt(disc)
        r0 = (-w1 + sq) / (2.0 * w0)
        r1 = (-w1 - sq) / (2.0 * w0)
        # Match `np.roots` ordering: larger magnitude first, smaller magnitude second.
        if abs(r0) < abs(r1):
            r0, r1 = r1, r0
        if 0.0 <= r0 <= 10.0:
            t_zc = r0
            has_root = True
        if 0.0 <= r1 <= 10.0:
            t_zc = r1
            has_root = True

    if not has_root:
        t_zc = -w1 / (2.0 * w0)

    if t_zc < -1.0 or t_zc > 1.0:
        return False, 0.0, 0.0, 0.0

    return True, x1x + t_zc * vx, x1y + t_zc * vy, x1z + t_zc * vz


def _compute_contact_normal_numba(
    grid: np.ndarray,
    surface: np.ndarray,
    surface_thresh: float,
    safe_oob_grid_dist: float,
    m_wg: np.ndarray,
    m_gw: np.ndarray,
    r_gw: np.ndarray,
    px_w: float,
    py_w: float,
    pz_w: float,
    in_dx: float,
    in_dy: float,
    in_dz: float,
) -> tuple[bool, float, float, float]:
    """Exact Numba replica of `Contact3D._compute_normal` + `Sdf3D.surface_normal`."""
    pwx = np.float32(px_w)
    pwy = np.float32(py_w)
    pwz = np.float32(pz_w)
    cx = m_wg[0, 0] * pwx + m_wg[0, 1] * pwy + m_wg[0, 2] * pwz + m_wg[0, 3]
    cy = m_wg[1, 0] * pwx + m_wg[1, 1] * pwy + m_wg[1, 2] * pwz + m_wg[1, 3]
    cz = m_wg[2, 0] * pwx + m_wg[2, 1] * pwy + m_wg[2, 2] * pwz + m_wg[2, 3]
    nx, ny, nz = grid.shape
    if not (
        0.0 <= cx < nx and 0.0 <= cy < ny and 0.0 <= cz < nz
    ) and _oob_definitely_above_thresh_numba(cx, cy, cz, nx, ny, nz, safe_oob_grid_dist):
        return False, 0.0, 0.0, 0.0

    sdf_center = _signed_distance_pt_numba(grid, surface, m_gw, cx, cy, cz)
    if abs(sdf_center) >= surface_thresh:
        return False, 0.0, 0.0, 0.0

    pts = np.empty((27, 3), dtype=np.float64)
    vals = np.empty(27, dtype=np.float64)
    count = 0
    for oi in range(27):
        ix = cx + _SURFACE_NORMAL_OFFSETS[oi, 0]
        iy = cy + _SURFACE_NORMAL_OFFSETS[oi, 1]
        iz = cz + _SURFACE_NORMAL_OFFSETS[oi, 2]
        if not (
            0.0 <= ix < nx and 0.0 <= iy < ny and 0.0 <= iz < nz
        ) and _oob_definitely_above_thresh_numba(ix, iy, iz, nx, ny, nz, safe_oob_grid_dist):
            continue
        sv = _signed_distance_pt_numba(grid, surface, m_gw, ix, iy, iz)
        if abs(sv) < surface_thresh:
            pts[count, 0] = ix
            pts[count, 1] = iy
            pts[count, 2] = iz
            vals[count] = sv
            count += 1

    if count == 0:
        return False, 0.0, 0.0, 0.0

    # Insertion-sort by sdf value to match `X.sort(key=lambda x: x[3])`.
    for i in range(1, count):
        kv = vals[i]
        kx, ky, kz = pts[i, 0], pts[i, 1], pts[i, 2]
        j = i - 1
        while j >= 0 and vals[j] > kv:
            vals[j + 1] = vals[j]
            pts[j + 1, 0] = pts[j, 0]
            pts[j + 1, 1] = pts[j, 1]
            pts[j + 1, 2] = pts[j, 2]
            j -= 1
        vals[j + 1] = kv
        pts[j + 1, 0] = kx
        pts[j + 1, 1] = ky
        pts[j + 1, 2] = kz

    mx = 0.0
    my = 0.0
    mz = 0.0
    for i in range(count):
        mx += pts[i, 0]
        my += pts[i, 1]
        mz += pts[i, 2]
    mx /= count
    my /= count
    mz /= count

    a_t = np.empty((3, count), dtype=np.float64)
    for i in range(count):
        a_t[0, i] = pts[i, 0] - mx
        a_t[1, i] = pts[i, 1] - my
        a_t[2, i] = pts[i, 2] - mz

    u, _, _ = np.linalg.svd(a_t)
    nx_n = u[0, 2]
    ny_n = u[1, 2]
    nz_n = u[2, 2]

    sdf_step = _signed_distance_pt_numba(
        grid, surface, m_gw, cx + 0.01 * nx_n, cy + 0.01 * ny_n, cz + 0.01 * nz_n
    )
    if sdf_step < sdf_center:
        nx_n = -nx_n
        ny_n = -ny_n
        nz_n = -nz_n

    # Flip outward if dot(in_direction, normal) > 0 (matching Contact3D._compute_normal).
    if in_dx * nx_n + in_dy * ny_n + in_dz * nz_n > 0.0:
        nx_n = -nx_n
        ny_n = -ny_n
        nz_n = -nz_n

    fnx = np.float32(nx_n)
    fny = np.float32(ny_n)
    fnz = np.float32(nz_n)
    onx = r_gw[0, 0] * fnx + r_gw[0, 1] * fny + r_gw[0, 2] * fnz
    ony = r_gw[1, 0] * fnx + r_gw[1, 1] * fny + r_gw[1, 2] * fnz
    onz = r_gw[2, 0] * fnx + r_gw[2, 1] * fny + r_gw[2, 2] * fnz
    return True, onx, ony, onz


def _find_contact_along_loa_numba(
    grid: np.ndarray,
    surface: np.ndarray,
    surface_thresh: float,
    safe_oob_grid_dist: float,
    m_wg: np.ndarray,
    m_gw: np.ndarray,
    r_gw: np.ndarray,
    gx: float,
    gy: float,
    gz: float,
    ax: float,
    ay: float,
    az: float,
    half_width: float,
    num_samples: int,
) -> tuple[bool, float, float, float, float, float, float]:
    """Exact Numba replica of `create_line_of_action` + `find_contact` (check_approach=False)."""
    step = half_width / float(num_samples - 1)
    nx, ny, nz = grid.shape

    # First and last grid points determine `in_direction` (matching `find_contact`).
    p0x = np.float32(gx)
    p0y = np.float32(gy)
    p0z = np.float32(gz)
    g0x = m_wg[0, 0] * p0x + m_wg[0, 1] * p0y + m_wg[0, 2] * p0z + m_wg[0, 3]
    g0y = m_wg[1, 0] * p0x + m_wg[1, 1] * p0y + m_wg[1, 2] * p0z + m_wg[1, 3]
    g0z = m_wg[2, 0] * p0x + m_wg[2, 1] * p0y + m_wg[2, 2] * p0z + m_wg[2, 3]

    plx = np.float32(gx + half_width * ax)
    ply = np.float32(gy + half_width * ay)
    plz = np.float32(gz + half_width * az)
    glx = m_wg[0, 0] * plx + m_wg[0, 1] * ply + m_wg[0, 2] * plz + m_wg[0, 3]
    gly = m_wg[1, 0] * plx + m_wg[1, 1] * ply + m_wg[1, 2] * plz + m_wg[1, 3]
    glz = m_wg[2, 0] * plx + m_wg[2, 1] * ply + m_wg[2, 2] * plz + m_wg[2, 3]

    contact_found = False
    zc_x = 0.0
    zc_y = 0.0
    zc_z = 0.0

    pt_bb_x = pt_bb_y = pt_bb_z = 0.0
    pt_b_x = pt_b_y = pt_b_z = 0.0
    pt_x = pt_y = pt_z = 0.0
    sdf_bb = 0.0
    sdf_b = 0.0
    sdf_here = 0.0
    has_bb = False
    has_b = False
    has_here = False

    i = 0
    while i < num_samples and not contact_found:
        pt_bb_x, pt_bb_y, pt_bb_z = pt_b_x, pt_b_y, pt_b_z
        pt_b_x, pt_b_y, pt_b_z = pt_x, pt_y, pt_z
        sdf_bb, has_bb = sdf_b, has_b
        sdf_b, has_b = sdf_here, has_here

        t = step * float(i)
        wx = np.float32(gx + t * ax)
        wy = np.float32(gy + t * ay)
        wz = np.float32(gz + t * az)
        pt_x = m_wg[0, 0] * wx + m_wg[0, 1] * wy + m_wg[0, 2] * wz + m_wg[0, 3]
        pt_y = m_wg[1, 0] * wx + m_wg[1, 1] * wy + m_wg[1, 2] * wz + m_wg[1, 3]
        pt_z = m_wg[2, 0] * wx + m_wg[2, 1] * wy + m_wg[2, 2] * wz + m_wg[2, 3]

        if not (
            0.0 <= pt_x < nx and 0.0 <= pt_y < ny and 0.0 <= pt_z < nz
        ) and _oob_definitely_above_thresh_numba(pt_x, pt_y, pt_z, nx, ny, nz, safe_oob_grid_dist):
            has_here = False
            i += 1
            continue

        sdf_here = _signed_distance_pt_numba(grid, surface, m_gw, pt_x, pt_y, pt_z)
        has_here = True
        if abs(sdf_here) < surface_thresh:
            contact_found = True
            if i == 0:
                t1 = step
                w1x = np.float32(gx + t1 * ax)
                w1y = np.float32(gy + t1 * ay)
                w1z = np.float32(gz + t1 * az)
                pa_x = m_wg[0, 0] * w1x + m_wg[0, 1] * w1y + m_wg[0, 2] * w1z + m_wg[0, 3]
                pa_y = m_wg[1, 0] * w1x + m_wg[1, 1] * w1y + m_wg[1, 2] * w1z + m_wg[1, 3]
                pa_z = m_wg[2, 0] * w1x + m_wg[2, 1] * w1y + m_wg[2, 2] * w1z + m_wg[2, 3]
                sdf_after = _signed_distance_pt_numba(grid, surface, m_gw, pa_x, pa_y, pa_z)

                t2 = step * 2.0
                w2x = np.float32(gx + t2 * ax)
                w2y = np.float32(gy + t2 * ay)
                w2z = np.float32(gz + t2 * az)
                paa_x = m_wg[0, 0] * w2x + m_wg[0, 1] * w2y + m_wg[0, 2] * w2z + m_wg[0, 3]
                paa_y = m_wg[1, 0] * w2x + m_wg[1, 1] * w2y + m_wg[1, 2] * w2z + m_wg[1, 3]
                paa_z = m_wg[2, 0] * w2x + m_wg[2, 1] * w2y + m_wg[2, 2] * w2z + m_wg[2, 3]
                sdf_aa = _signed_distance_pt_numba(grid, surface, m_gw, paa_x, paa_y, paa_z)

                ok, zc_x, zc_y, zc_z = _find_zero_crossing_quadratic_numba(
                    pt_x,
                    pt_y,
                    pt_z,
                    sdf_here,
                    pa_x,
                    pa_y,
                    pa_z,
                    sdf_after,
                    paa_x,
                    paa_y,
                    paa_z,
                    sdf_aa,
                )
                if (not ok) or abs(sdf_after) < abs(sdf_here):
                    contact_found = False
            elif i == num_samples - 1:
                if not has_bb:
                    sdf_bb = _signed_distance_pt_numba(
                        grid, surface, m_gw, pt_bb_x, pt_bb_y, pt_bb_z
                    )
                    has_bb = True
                if not has_b:
                    sdf_b = _signed_distance_pt_numba(grid, surface, m_gw, pt_b_x, pt_b_y, pt_b_z)
                    has_b = True
                ok, zc_x, zc_y, zc_z = _find_zero_crossing_quadratic_numba(
                    pt_bb_x,
                    pt_bb_y,
                    pt_bb_z,
                    sdf_bb,
                    pt_b_x,
                    pt_b_y,
                    pt_b_z,
                    sdf_b,
                    pt_x,
                    pt_y,
                    pt_z,
                    sdf_here,
                )
                if not ok:
                    contact_found = False
            else:
                if not has_b:
                    sdf_b = _signed_distance_pt_numba(grid, surface, m_gw, pt_b_x, pt_b_y, pt_b_z)
                    has_b = True
                t1 = step * float(i + 1)
                w1x = np.float32(gx + t1 * ax)
                w1y = np.float32(gy + t1 * ay)
                w1z = np.float32(gz + t1 * az)
                pa_x = m_wg[0, 0] * w1x + m_wg[0, 1] * w1y + m_wg[0, 2] * w1z + m_wg[0, 3]
                pa_y = m_wg[1, 0] * w1x + m_wg[1, 1] * w1y + m_wg[1, 2] * w1z + m_wg[1, 3]
                pa_z = m_wg[2, 0] * w1x + m_wg[2, 1] * w1y + m_wg[2, 2] * w1z + m_wg[2, 3]
                sdf_after = _signed_distance_pt_numba(grid, surface, m_gw, pa_x, pa_y, pa_z)

                ok, zc_x, zc_y, zc_z = _find_zero_crossing_quadratic_numba(
                    pt_b_x,
                    pt_b_y,
                    pt_b_z,
                    sdf_b,
                    pt_x,
                    pt_y,
                    pt_z,
                    sdf_here,
                    pa_x,
                    pa_y,
                    pa_z,
                    sdf_after,
                )
                if (not ok) or abs(sdf_after) < abs(sdf_here):
                    contact_found = False
        i += 1

    if not contact_found:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # Transform zero-crossing to object coordinates & compute normal (exact `find_contact`).
    fzx = np.float32(zc_x)
    fzy = np.float32(zc_y)
    fzz = np.float32(zc_z)
    pw_x = m_gw[0, 0] * fzx + m_gw[0, 1] * fzy + m_gw[0, 2] * fzz + m_gw[0, 3]
    pw_y = m_gw[1, 0] * fzx + m_gw[1, 1] * fzy + m_gw[1, 2] * fzz + m_gw[1, 3]
    pw_z = m_gw[2, 0] * fzx + m_gw[2, 1] * fzy + m_gw[2, 2] * fzz + m_gw[2, 3]

    dgx = glx - g0x
    dgy = gly - g0y
    dgz = glz - g0z
    dg_n = math.sqrt(dgx * dgx + dgy * dgy + dgz * dgz)
    if dg_n == 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    igx = np.float32(dgx / dg_n)
    igy = np.float32(dgy / dg_n)
    igz = np.float32(dgz / dg_n)
    in_dx = r_gw[0, 0] * igx + r_gw[0, 1] * igy + r_gw[0, 2] * igz
    in_dy = r_gw[1, 0] * igx + r_gw[1, 1] * igy + r_gw[1, 2] * igz
    in_dz = r_gw[2, 0] * igx + r_gw[2, 1] * igy + r_gw[2, 2] * igz

    ok_n, onx, ony, onz = _compute_contact_normal_numba(
        grid,
        surface,
        surface_thresh,
        safe_oob_grid_dist,
        m_wg,
        m_gw,
        r_gw,
        pw_x,
        pw_y,
        pw_z,
        in_dx,
        in_dy,
        in_dz,
    )
    if not ok_n:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return True, pw_x, pw_y, pw_z, onx, ony, onz


def _batch_force_closure_l1_numba(
    centers_obj: np.ndarray,
    axes_obj: np.ndarray,
    widths: np.ndarray,
    grid: np.ndarray,
    surface: np.ndarray,
    surface_thresh: float,
    safe_oob_grid_dist: float,
    m_wg: np.ndarray,
    scale_wg: float,
    m_gw: np.ndarray,
    r_gw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled parallel batch Dex-Net force-closure producing exact continuous `mu_exact` + 6-level `mu_min`."""
    k = len(widths)
    out_mu_min = np.full(k, -1.0, dtype=np.float32)
    out_mu_exact = np.full(k, -1.0, dtype=np.float32)
    out_closed_w = np.zeros(k, dtype=np.float32)
    out_no_contact = np.zeros(k, dtype=np.bool_)

    for idx in prange(k):
        w = float(widths[idx])
        cx = float(centers_obj[idx, 0])
        cy = float(centers_obj[idx, 1])
        cz = float(centers_obj[idx, 2])
        ax = float(axes_obj[idx, 0])
        ay = float(axes_obj[idx, 1])
        az = float(axes_obj[idx, 2])

        hw = 0.5 * w
        n_samp = int(2.0 * (scale_wg * w) / 2.0)
        n_samp = max(n_samp, 3)

        g1x = cx - hw * ax
        g1y = cy - hw * ay
        g1z = cz - hw * az
        ok1, p1x, p1y, p1z, n1x, n1y, n1z = _find_contact_along_loa_numba(
            grid,
            surface,
            surface_thresh,
            safe_oob_grid_dist,
            m_wg,
            m_gw,
            r_gw,
            g1x,
            g1y,
            g1z,
            ax,
            ay,
            az,
            hw,
            n_samp,
        )
        if not ok1:
            out_no_contact[idx] = True
            continue

        g2x = cx + hw * ax
        g2y = cy + hw * ay
        g2z = cz + hw * az
        ok2, p2x, p2y, p2z, n2x, n2y, n2z = _find_contact_along_loa_numba(
            grid,
            surface,
            surface_thresh,
            safe_oob_grid_dist,
            m_wg,
            m_gw,
            r_gw,
            g2x,
            g2y,
            g2z,
            -ax,
            -ay,
            -az,
            hw,
            n_samp,
        )
        if not ok2:
            out_no_contact[idx] = True
            continue

        # Exact Nguyen antipodal friction-cone angle (matching `PointGraspMetrics3D.force_closure`).
        if p1x == p2x and p1y == p2y and p1z == p2z:
            out_no_contact[idx] = True
            continue
        dx = p2x - p1x
        dy = p2y - p1y
        dz = p2z - p1z
        d_norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        nn1 = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
        nn2 = math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
        if d_norm == 0.0 or nn1 == 0.0 or nn2 == 0.0:
            out_no_contact[idx] = True
            continue

        out_closed_w[idx] = np.float32(d_norm)
        # Inward normals: -n1, -n2; use_abs_value=True matches official force_closure.
        c1 = abs((-n1x) * dx + (-n1y) * dy + (-n1z) * dz) / (nn1 * d_norm)
        c2 = abs((-n2x) * (-dx) + (-n2y) * (-dy) + (-n2z) * (-dz)) / (nn2 * d_norm)
        c1 = min(c1, 1.0)
        c2 = min(c2, 1.0)
        a1 = math.acos(c1)
        a2 = math.acos(c2)
        alpha = a1 if a1 >= a2 else a2

        mu_ex = math.tan(alpha) if alpha < 1.57078 else _MU_EXACT_CAP
        mu_ex = min(mu_ex, _MU_EXACT_CAP)
        out_mu_exact[idx] = np.float32(mu_ex)

        mu_6 = -1.0
        for fi in range(len(FC_LIST_DESC)):
            if alpha <= _FC_ATAN_DESC[fi]:
                mu_6 = FC_LIST_DESC[fi]
            else:
                break
        out_mu_min[idx] = np.float32(mu_6)

    return out_mu_min, out_mu_exact, out_closed_w, out_no_contact


def _eval_model_grasps_serial_numba(
    grasp_points: np.ndarray,
    grasp_poses: np.ndarray,
    grasp_depths: np.ndarray,
    grasp_widths: np.ndarray,
    workspace: np.ndarray,
    empty_thresh: int,
    pose_inv: np.ndarray,
    obj_rot_t: np.ndarray,
    grid: np.ndarray,
    surface: np.ndarray,
    surface_thresh: float,
    safe_oob_grid_dist: float,
    m_wg: np.ndarray,
    scale_wg: float,
    m_gw: np.ndarray,
    r_gw: np.ndarray,
) -> np.ndarray:
    """Bit-exact serial Numba fused collision + Dex-Net 6-level force-closure evaluator.

    Designed for small per-(detector, frame, object) batches inside multiprocessing workers:
    eliminates NumPy `(n_g, N_ws, 3)` temporary allocations, Python `ParallelJawPtGrasp3D`
    construction, and OpenMP thread-barrier overhead (`~10x` speedup, bit-for-bit identical).
    """
    n_g = len(grasp_depths)
    n_w = len(workspace)
    out = np.full(n_g, -1.0, dtype=np.float64)
    if n_g == 0 or n_w == 0:
        return out

    half_h = 0.01
    depth_base = 0.02
    finger_width = 0.01
    back_x = -(depth_base + finger_width)

    for g in range(n_g):
        px = grasp_points[g, 0]
        py = grasp_points[g, 1]
        pz = grasp_points[g, 2]
        r00 = grasp_poses[g, 0, 0]
        r01 = grasp_poses[g, 0, 1]
        r02 = grasp_poses[g, 0, 2]
        r10 = grasp_poses[g, 1, 0]
        r11 = grasp_poses[g, 1, 1]
        r12 = grasp_poses[g, 1, 2]
        r20 = grasp_poses[g, 2, 0]
        r21 = grasp_poses[g, 2, 1]
        r22 = grasp_poses[g, 2, 2]
        gd = grasp_depths[g]
        w = grasp_widths[g]
        half_w = 0.5 * w
        outer_w = half_w + finger_width

        # Sound world-space AABB pre-filter for orthonormal rotation matrices:
        # for any point inside the rotated gripper box, `|dx| <= |r00|*max_x + |r01|*outer_w + |r02|*half_h`.
        max_x = abs(gd) if abs(gd) > 0.03 else 0.03
        use_aabb = (
            abs(r00 * r00 + r10 * r10 + r20 * r20 - 1.0) < 1e-3
            and abs(r01 * r01 + r11 * r11 + r21 * r21 - 1.0) < 1e-3
            and abs(r02 * r02 + r12 * r12 + r22 * r22 - 1.0) < 1e-3
            and abs(r00 * r01 + r10 * r11 + r20 * r21) < 1e-3
            and abs(r00 * r02 + r10 * r12 + r20 * r22) < 1e-3
            and abs(r01 * r02 + r11 * r12 + r21 * r22) < 1e-3
        )
        if use_aabb:
            bx = abs(r00) * max_x + abs(r01) * outer_w + abs(r02) * half_h + 1e-4
            by = abs(r10) * max_x + abs(r11) * outer_w + abs(r12) * half_h + 1e-4
            bz = abs(r20) * max_x + abs(r21) * outer_w + abs(r22) * half_h + 1e-4
        else:
            bx = 1e9
            by = 1e9
            bz = 1e9

        inner_cnt = 0
        collided = False
        for j in range(n_w):
            dx = workspace[j, 0] - px
            if dx > bx or dx < -bx:
                continue
            dy = workspace[j, 1] - py
            if dy > by or dy < -by:
                continue
            dz = workspace[j, 2] - pz
            if dz > bz or dz < -bz:
                continue
            tz = dx * r02 + dy * r12 + dz * r22
            if not (tz > -half_h and tz < half_h):
                continue
            tx = dx * r00 + dy * r10 + dz * r20
            in_m2 = (tx > -depth_base) and (tx < gd)
            in_m7 = (tx > back_x) and (tx < -depth_base)
            if not (in_m2 or in_m7):
                continue
            ty = dx * r01 + dy * r11 + dz * r21
            if ty > -outer_w and ty < outer_w:
                if in_m7:
                    collided = True
                    break
                if ty < -half_w or ty > half_w:
                    collided = True
                    break
                inner_cnt += 1
        if collided or inner_cnt < empty_thresh:
            continue

        # center_cam = grasp_point + R[:, 0] * depth -> transform to object frame
        ccx = px + r00 * gd
        ccy = py + r10 * gd
        ccz = pz + r20 * gd
        cx = pose_inv[0, 0] * ccx + pose_inv[0, 1] * ccy + pose_inv[0, 2] * ccz + pose_inv[0, 3]
        cy = pose_inv[1, 0] * ccx + pose_inv[1, 1] * ccy + pose_inv[1, 2] * ccz + pose_inv[1, 3]
        cz = pose_inv[2, 0] * ccx + pose_inv[2, 1] * ccy + pose_inv[2, 2] * ccz + pose_inv[2, 3]

        # axis_obj = (obj_pose[:3, :3].T @ R)[:, 1] normalized (matching ParallelJawPtGrasp3D)
        ax = obj_rot_t[0, 0] * r01 + obj_rot_t[0, 1] * r11 + obj_rot_t[0, 2] * r21
        ay = obj_rot_t[1, 0] * r01 + obj_rot_t[1, 1] * r11 + obj_rot_t[1, 2] * r21
        az = obj_rot_t[2, 0] * r01 + obj_rot_t[2, 1] * r11 + obj_rot_t[2, 2] * r21
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if an > 0.0:
            ax /= an
            ay /= an
            az /= an

        hw = 0.5 * w
        n_samp = int(2.0 * (scale_wg * w) / 2.0)
        n_samp = max(n_samp, 3)

        ok1, p1x, p1y, p1z, n1x, n1y, n1z = _find_contact_along_loa_numba(
            grid,
            surface,
            surface_thresh,
            safe_oob_grid_dist,
            m_wg,
            m_gw,
            r_gw,
            cx - hw * ax,
            cy - hw * ay,
            cz - hw * az,
            ax,
            ay,
            az,
            hw,
            n_samp,
        )
        if not ok1:
            continue

        ok2, p2x, p2y, p2z, n2x, n2y, n2z = _find_contact_along_loa_numba(
            grid,
            surface,
            surface_thresh,
            safe_oob_grid_dist,
            m_wg,
            m_gw,
            r_gw,
            cx + hw * ax,
            cy + hw * ay,
            cz + hw * az,
            -ax,
            -ay,
            -az,
            hw,
            n_samp,
        )
        if not ok2:
            continue

        if p1x == p2x and p1y == p2y and p1z == p2z:
            continue
        ddx = p2x - p1x
        ddy = p2y - p1y
        ddz = p2z - p1z
        d_norm = math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
        nn1 = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
        nn2 = math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
        if d_norm == 0.0 or nn1 == 0.0 or nn2 == 0.0:
            continue

        c1 = abs((-n1x) * ddx + (-n1y) * ddy + (-n1z) * ddz) / (nn1 * d_norm)
        c2 = abs((-n2x) * (-ddx) + (-n2y) * (-ddy) + (-n2z) * (-ddz)) / (nn2 * d_norm)
        c1 = min(c1, 1.0)
        c2 = min(c2, 1.0)
        a1 = math.acos(c1)
        a2 = math.acos(c2)
        alpha = a1 if a1 >= a2 else a2

        mu_6 = -1.0
        for fi in range(len(FC_LIST_DESC)):
            if alpha <= _FC_ATAN_DESC[fi]:
                mu_6 = FC_LIST_DESC[fi]
            else:
                break
        out[g] = mu_6

    return out


def _nms_grasp_indices_numba(
    trans: np.ndarray,
    rots: np.ndarray,
    order: np.ndarray,
    t_thresh: float,
    r_thresh: float,
    obj_slots: np.ndarray,
    num_objs: int,
    per_obj_k: int,
    top_k: int,
) -> tuple[np.ndarray, bool]:
    """Bit-exact Numba SE(3) greedy NMS returning kept original indices in `order`.

    When `num_objs > 0` (`len(obj_slots) == len(order)` and scores are strictly
    descending with no ties), also applies per-object Top-`per_obj_k` + global
    Top-`top_k` early termination: returns only the `<= top_k` eligible indices
    in strictly descending order as soon as `top_k` eligible grasps are kept.
    Sets `ambiguous=True` if any candidate pair lies within `1e-11` of either
    threshold so the caller can fall back to `grasp_nms.nms_grasp`.
    """
    n = len(order)
    kept_idx = np.empty(n, dtype=np.int64)
    kt = np.empty((n, 3), dtype=np.float64)
    kr = np.empty((n, 9), dtype=np.float64)
    n_kept = 0

    early_stop = num_objs > 0 and per_obj_k > 0 and top_k > 0
    if early_stop:
        obj_cnt = np.zeros(num_objs, dtype=np.int32)
        elig_idx = np.empty(top_k, dtype=np.int64)
    else:
        obj_cnt = np.zeros(1, dtype=np.int32)
        elig_idx = np.empty(1, dtype=np.int64)
    n_elig = 0

    t_hi = t_thresh + 1e-11
    for pos in range(n):
        idx = order[pos]
        tx = trans[idx, 0]
        ty = trans[idx, 1]
        tz = trans[idx, 2]
        r0 = rots[idx, 0]
        r1 = rots[idx, 1]
        r2 = rots[idx, 2]
        r3 = rots[idx, 3]
        r4 = rots[idx, 4]
        r5 = rots[idx, 5]
        r6 = rots[idx, 6]
        r7 = rots[idx, 7]
        r8 = rots[idx, 8]

        suppressed = False
        for k in range(n_kept):
            dx = tx - kt[k, 0]
            if dx > t_hi or dx < -t_hi:
                continue
            dy = ty - kt[k, 1]
            if dy > t_hi or dy < -t_hi:
                continue
            dz = tz - kt[k, 2]
            if dz > t_hi or dz < -t_hi:
                continue
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if abs(dist - t_thresh) <= 1e-11:
                return kept_idx[:0], True
            if dist < t_thresh:
                tr = (
                    r0 * kr[k, 0]
                    + r1 * kr[k, 1]
                    + r2 * kr[k, 2]
                    + r3 * kr[k, 3]
                    + r4 * kr[k, 4]
                    + r5 * kr[k, 5]
                    + r6 * kr[k, 6]
                    + r7 * kr[k, 7]
                    + r8 * kr[k, 8]
                )
                c = 0.5 * (tr - 1.0)
                if c > 1.0:
                    c = 1.0
                elif c < -1.0:
                    c = -1.0
                ang = math.acos(c)
                if abs(ang - r_thresh) <= 1e-11:
                    return kept_idx[:0], True
                if ang < r_thresh:
                    suppressed = True
                    break

        if not suppressed:
            kept_idx[n_kept] = idx
            kt[n_kept, 0] = tx
            kt[n_kept, 1] = ty
            kt[n_kept, 2] = tz
            kr[n_kept, 0] = r0
            kr[n_kept, 1] = r1
            kr[n_kept, 2] = r2
            kr[n_kept, 3] = r3
            kr[n_kept, 4] = r4
            kr[n_kept, 5] = r5
            kr[n_kept, 6] = r6
            kr[n_kept, 7] = r7
            kr[n_kept, 8] = r8
            n_kept += 1
            if early_stop:
                slot = obj_slots[idx]
                if 0 <= slot < num_objs and obj_cnt[slot] < per_obj_k:
                    obj_cnt[slot] += 1
                    elig_idx[n_elig] = idx
                    n_elig += 1
                    if n_elig >= top_k:
                        return elig_idx[:n_elig], False

    if early_stop:
        return elig_idx[:n_elig], False
    return kept_idx[:n_kept], False


if njit is not None:
    _oob_definitely_above_thresh_numba = njit(cache=True, nogil=True)(
        _oob_definitely_above_thresh_numba
    )
    _signed_distance_pt_numba = njit(cache=True, nogil=True)(_signed_distance_pt_numba)
    _find_zero_crossing_quadratic_numba = njit(cache=True, nogil=True)(
        _find_zero_crossing_quadratic_numba
    )
    _compute_contact_normal_numba = njit(cache=True, nogil=True)(_compute_contact_normal_numba)
    _find_contact_along_loa_numba = njit(cache=True, nogil=True)(_find_contact_along_loa_numba)
    _batch_force_closure_l1_numba = njit(cache=True, nogil=True, parallel=True)(
        _batch_force_closure_l1_numba
    )
    _eval_model_grasps_serial_numba = njit(cache=True, nogil=True)(_eval_model_grasps_serial_numba)
    _nms_grasp_indices_numba = njit(cache=True, nogil=True)(_nms_grasp_indices_numba)


_EMPTY_I32 = np.empty((0,), dtype=np.int32)


def nms_grasp_indices_fast(
    trans: np.ndarray,
    rots: np.ndarray,
    order: np.ndarray,
    translation_thresh: float = 0.03,
    rotation_thresh: float = 30.0 / 180.0 * math.pi,
    *,
    obj_slots: np.ndarray | None = None,
    num_objs: int = 0,
    per_obj_k: int = 10,
    top_k: int = 50,
) -> np.ndarray | None:
    """Bit-exact accelerated SE(3) NMS for strictly-ordered (tie-free) candidate scores.

    Returns `None` if Numba is unavailable or any pair lies within `1e-11` of the
    translation/rotation thresholds so the caller falls back to `grasp_nms.nms_grasp`.
    """
    if njit is None:
        return None
    if len(order) == 0:
        return np.empty((0,), dtype=np.int64)
    slots = (
        _EMPTY_I32
        if (obj_slots is None or num_objs <= 0)
        else np.ascontiguousarray(obj_slots, dtype=np.int32)
    )
    kept, ambiguous = _nms_grasp_indices_numba(
        trans,
        rots,
        np.ascontiguousarray(order, dtype=np.int64),
        float(translation_thresh),
        float(rotation_thresh),
        slots,
        int(num_objs) if obj_slots is not None else 0,
        int(per_obj_k),
        int(top_k),
    )
    if ambiguous:
        return None
    return kept


def eval_uncached_model_grasps_fast(
    g_uncached: np.ndarray,
    workspace: np.ndarray,
    sdf_bundle: SdfNumbaBundle,
    obj_pose: np.ndarray,
    pose_inv: np.ndarray,
    *,
    empty_thresh: int = 10,
) -> np.ndarray:
    """Bit-exact accelerated collision + 6-level Dex-Net force-closure for official AP eval."""
    n_g = len(g_uncached)
    if n_g == 0 or len(workspace) == 0:
        return np.full((n_g,), -1.0, dtype=np.float64)
    grasp_points = np.ascontiguousarray(g_uncached[:, 13:16], dtype=np.float64)
    grasp_poses = np.ascontiguousarray(g_uncached[:, 4:13].reshape(-1, 3, 3), dtype=np.float64)
    grasp_depths = np.ascontiguousarray(g_uncached[:, 3], dtype=np.float64)
    grasp_widths = np.ascontiguousarray(g_uncached[:, 1], dtype=np.float64)
    ws = np.ascontiguousarray(workspace, dtype=np.float64)
    p_inv = np.ascontiguousarray(pose_inv, dtype=np.float64)
    rot_t = np.ascontiguousarray(obj_pose[:3, :3].T, dtype=np.float64)
    return _eval_model_grasps_serial_numba(
        grasp_points,
        grasp_poses,
        grasp_depths,
        grasp_widths,
        ws,
        int(empty_thresh),
        p_inv,
        rot_t,
        sdf_bundle.data,
        sdf_bundle.surface,
        sdf_bundle.surface_thresh,
        sdf_bundle.safe_oob_grid_dist,
        sdf_bundle.m_wg,
        sdf_bundle.scale_wg,
        sdf_bundle.m_gw,
        sdf_bundle.r_gw,
    )


def batch_force_closure_l1(
    grasps: np.ndarray,
    obj_pose: np.ndarray,
    sdf_bundle: SdfNumbaBundle,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute L1 force-closure metrics for a batch of non-colliding grasps on one object.

    Returns `(mu_min_f32, mu_exact_f32, closed_width_f16, no_contacts_bool)`.
    """
    k = len(grasps)
    if k == 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float16),
            np.zeros((0,), dtype=bool),
        )
    # Match `eval_utils.collision_detection` lines 283-288 exact dtypes & order of ops.
    pose_inv = np.linalg.inv(obj_pose)
    r_cam_raw = grasps[:, 4:13].reshape(k, 3, 3)
    t_cam_raw = grasps[:, 13:16]
    depths = grasps[:, 3].astype(np.float64)
    widths = grasps[:, 1].astype(np.float64)

    centers_cam = (
        t_cam_raw.astype(np.float64) + r_cam_raw[:, :, 0].astype(np.float64) * depths[:, None]
    )
    centers_obj = np.ascontiguousarray(
        centers_cam @ pose_inv[:3, :3].T + pose_inv[:3, 3][None, :], dtype=np.float64
    )
    # Exact match to `R = np.dot(obj_pose[:3, :3].T, R_cam); binormal = R[:, 1]` + ParallelJawPtGrasp3D axis norm.
    r_obj_binormal = np.matmul(r_cam_raw[:, :, 1], obj_pose[:3, :3])
    axes_obj = np.ascontiguousarray(r_obj_binormal, dtype=np.float64)
    ax_norms = np.linalg.norm(axes_obj, axis=1, keepdims=True)
    axes_obj = np.where(ax_norms > 0.0, axes_obj / np.maximum(ax_norms, 1e-12), axes_obj)

    mu_min, mu_exact, closed_w, no_contact = _batch_force_closure_l1_numba(
        centers_obj,
        axes_obj,
        widths,
        sdf_bundle.data,
        sdf_bundle.surface,
        sdf_bundle.surface_thresh,
        sdf_bundle.safe_oob_grid_dist,
        sdf_bundle.m_wg,
        sdf_bundle.scale_wg,
        sdf_bundle.m_gw,
        sdf_bundle.r_gw,
    )
    return (
        mu_min,
        mu_exact,
        closed_w.astype(np.float16),
        no_contact,
    )


def collision_detection_batch(
    grasps: np.ndarray,
    model_bounds: tuple[float, float, float, float, float, float],
    collision_scene_points: np.ndarray,
    collision_scene_labels: np.ndarray,
    obj_idx: int,
    *,
    outlier: float = 0.05,
    empty_thresh: int = 10,
    device: object | None = None,
    scene_pts_gpu: object | None = None,
    scene_lbl_gpu: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact FP64 collision detection with L1 source breakdown (`self | other | table`, `collision_pts`).

    Runs on PyTorch CUDA when `device` is a CUDA device (or `scene_pts_gpu` is given),
    otherwise runs in FP64 NumPy on CPU.

    Returns `(collision_bool, empty_bool, collision_type_u8, collision_pts_u16)` where
    `collision` and `empty` are mutually exclusive (`collision = geom_collision & ~empty`),
    matching `labeler.py` and `eval_utils.collision_detection`.
    """
    n = len(grasps)
    if n == 0:
        return (
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint16),
        )

    xmin, xmax, ymin, ymax, zmin, zmax = model_bounds
    height = 0.02
    depth_base = 0.02
    finger_width = 0.01

    use_gpu = scene_pts_gpu is not None or (device is not None and str(device).startswith("cuda"))
    if use_gpu:
        import torch

        dev = scene_pts_gpu.device if scene_pts_gpu is not None else torch.device(device)
        spts = (
            scene_pts_gpu
            if scene_pts_gpu is not None
            else torch.as_tensor(collision_scene_points, dtype=torch.float64, device=dev)
        )
        slbl = (
            scene_lbl_gpu
            if scene_lbl_gpu is not None
            else torch.as_tensor(collision_scene_labels, dtype=torch.int32, device=dev)
        )

        ws_mask = (
            (spts[:, 0] > xmin - outlier)
            & (spts[:, 0] < xmax + outlier)
            & (spts[:, 1] > ymin - outlier)
            & (spts[:, 1] < ymax + outlier)
            & (spts[:, 2] > zmin - outlier)
            & (spts[:, 2] < zmax + outlier)
        )
        ws_pts = spts[ws_mask]
        ws_lbl = slbl[ws_mask]
        n_ws = int(ws_pts.shape[0])
        if n_ws == 0:
            return (
                np.zeros((n,), dtype=bool),
                np.ones((n,), dtype=bool),
                np.zeros((n,), dtype=np.uint8),
                np.zeros((n,), dtype=np.uint16),
            )

        is_self = (ws_lbl == int(obj_idx)).unsqueeze(0)
        is_table = (ws_lbl == -1).unsqueeze(0)
        is_other = (~is_self) & (~is_table)

        g_all = torch.as_tensor(
            np.ascontiguousarray(grasps, dtype=np.float64), dtype=torch.float64, device=dev
        )
        # Cap FP64 workspace tensor (chunk * n_ws * 3 * 8B) to ~384 MB.
        chunk_size = max(64, min(1024, int(16_000_000 // max(n_ws, 1))))

        out_col = np.zeros((n,), dtype=bool)
        out_emp = np.zeros((n,), dtype=bool)
        out_ctype = np.zeros((n,), dtype=np.uint8)
        out_cpts = np.zeros((n,), dtype=np.uint16)

        half_h = height * 0.5
        for st in range(0, n, chunk_size):
            ed = min(n, st + chunk_size)
            gc = g_all[st:ed]
            gp = gc[:, 13:16]
            gr = gc[:, 4:13].view(-1, 3, 3)
            gd = gc[:, 3:4]
            gw = gc[:, 1:2]
            half_w = gw * 0.5

            target = torch.matmul(ws_pts.unsqueeze(0) - gp.unsqueeze(1), gr)
            tx = target[:, :, 0]
            ty = target[:, :, 1]
            tz = target[:, :, 2]

            m1 = (tz > -half_h) & (tz < half_h)
            m2 = (tx > -depth_base) & (tx < gd)
            m3 = ty > -(half_w + finger_width)
            m4 = ty < -half_w
            m5 = ty < (half_w + finger_width)
            m6 = ty > half_w
            m7 = (tx > -(depth_base + finger_width)) & (tx < -depth_base)

            col_any = (m1 & m2 & m3 & m4) | (m1 & m2 & m5 & m6) | (m1 & m3 & m5 & m7)
            inner = m1 & m2 & (~m4) & (~m6)

            emp = inner.sum(dim=1) < empty_thresh
            not_emp = ~emp
            self_c = (col_any & is_self).any(dim=1) & not_emp
            other_c = (col_any & is_other).any(dim=1) & not_emp
            table_c = (col_any & is_table).any(dim=1) & not_emp
            col = self_c | other_c | table_c
            ctype = (
                self_c.to(torch.uint8) * int(COLLISION_SELF)
                + other_c.to(torch.uint8) * int(COLLISION_OTHER)
                + table_c.to(torch.uint8) * int(COLLISION_TABLE)
            )
            cpts = torch.where(col, col_any.sum(dim=1).clamp(max=65535), 0).to(torch.int32)

            out_col[st:ed] = col.cpu().numpy()
            out_emp[st:ed] = emp.cpu().numpy()
            out_ctype[st:ed] = ctype.cpu().numpy()
            out_cpts[st:ed] = cpts.cpu().numpy().astype(np.uint16, copy=False)

        return out_col, out_emp, out_ctype, out_cpts

    # CPU FP64 fallback (identical bit-exact semantics).
    ws_mask = (
        (collision_scene_points[:, 0] > xmin - outlier)
        & (collision_scene_points[:, 0] < xmax + outlier)
        & (collision_scene_points[:, 1] > ymin - outlier)
        & (collision_scene_points[:, 1] < ymax + outlier)
        & (collision_scene_points[:, 2] > zmin - outlier)
        & (collision_scene_points[:, 2] < zmax + outlier)
    )
    ws_pts = collision_scene_points[ws_mask]
    ws_lbl = collision_scene_labels[ws_mask]
    if len(ws_pts) == 0:
        return (
            np.zeros((n,), dtype=bool),
            np.ones((n,), dtype=bool),
            np.zeros((n,), dtype=np.uint8),
            np.zeros((n,), dtype=np.uint16),
        )

    is_self = (ws_lbl == int(obj_idx))[None, :]
    is_table = (ws_lbl == -1)[None, :]
    is_other = (~is_self) & (~is_table)

    out_col = np.zeros((n,), dtype=bool)
    out_emp = np.zeros((n,), dtype=bool)
    out_ctype = np.zeros((n,), dtype=np.uint8)
    out_cpts = np.zeros((n,), dtype=np.uint16)

    chunk_size = 512
    half_h = height * 0.5
    for st in range(0, n, chunk_size):
        ed = min(n, st + chunk_size)
        gc = grasps[st:ed]
        gp = gc[:, 13:16]
        gr = gc[:, 4:13].reshape(-1, 3, 3)
        gd = gc[:, 3:4]
        gw = gc[:, 1:2]
        half_w = gw * 0.5

        target = np.matmul(ws_pts[None, :, :] - gp[:, None, :], gr)
        tx = target[:, :, 0]
        ty = target[:, :, 1]
        tz = target[:, :, 2]

        m1 = (tz > -half_h) & (tz < half_h)
        m2 = (tx > -depth_base) & (tx < gd)
        m3 = ty > -(half_w + finger_width)
        m4 = ty < -half_w
        m5 = ty < (half_w + finger_width)
        m6 = ty > half_w
        m7 = (tx > -(depth_base + finger_width)) & (tx < -depth_base)

        col_any = (m1 & m2 & m3 & m4) | (m1 & m2 & m5 & m6) | (m1 & m3 & m5 & m7)
        inner = m1 & m2 & (~m4) & (~m6)

        emp = np.sum(inner, axis=1) < empty_thresh
        not_emp = ~emp
        self_c = np.any(col_any & is_self, axis=1) & not_emp
        other_c = np.any(col_any & is_other, axis=1) & not_emp
        table_c = np.any(col_any & is_table, axis=1) & not_emp
        col = self_c | other_c | table_c
        ctype = (
            self_c.astype(np.uint8) * COLLISION_SELF
            + other_c.astype(np.uint8) * COLLISION_OTHER
            + table_c.astype(np.uint8) * COLLISION_TABLE
        )
        cpts = np.where(col, np.minimum(np.sum(col_any, axis=1), 65535), 0).astype(np.uint16)

        out_col[st:ed] = col
        out_emp[st:ed] = emp
        out_ctype[st:ed] = ctype
        out_cpts[st:ed] = cpts

    return out_col, out_emp, out_ctype, out_cpts


def eval_grasp_fast(grasps, models, dex_models, poses, config, **kwargs):
    """Drop-in accelerated replacement for `graspnetAPI.utils.eval_utils.eval_grasp`."""
    with accelerated_graspnet_eval(dex_models=dex_models):
        return eval_utils.eval_grasp(grasps, models, dex_models, poses, config, **kwargs)


def warm_up(*, include_parallel: bool = True) -> None:
    """Compile Numba kernels in the parent process before forking worker pools.

    Pass `include_parallel=False` in pure-serial multiprocessing callers (e.g.
    `eval_multi_alpha`) so Numba does not spawn an OpenMP thread pool in the parent
    process before `fork`.
    """
    if njit is not None:
        grid = np.zeros((2, 2, 2), dtype=np.float64)
        surface = np.zeros((2, 3), dtype=np.int64)
        for dtype in (np.float32, np.float64):
            point = np.zeros(3, dtype=dtype)
            _interpolate_sdf(grid, point)
            _closest_surface_point(surface, point)
        centers = np.zeros((1, 3), dtype=np.float64)
        axes = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
        widths = np.array([0.05], dtype=np.float64)
        depths = np.array([0.02], dtype=np.float64)
        poses = np.eye(3, dtype=np.float64)[None, :, :]
        ws = np.zeros((1, 3), dtype=np.float64)
        eye4 = np.eye(4, dtype=np.float64)
        m_id = np.eye(3, 4, dtype=np.float64)
        r_id = np.eye(3, dtype=np.float64)
        _eval_model_grasps_serial_numba(
            centers,
            poses,
            depths,
            widths,
            ws,
            10,
            eye4,
            r_id,
            grid,
            surface,
            0.001,
            1.0,
            m_id,
            100.0,
            m_id,
            r_id,
        )
        _nms_grasp_indices_numba(
            centers,
            poses.reshape(1, 9),
            np.zeros((1,), dtype=np.int64),
            0.03,
            30.0 / 180.0 * math.pi,
            _EMPTY_I32,
            0,
            10,
            50,
        )
        if include_parallel:
            _batch_force_closure_l1_numba(
                centers, axes, widths, grid, surface, 0.001, 1.0, m_id, 100.0, m_id, r_id
            )
