"""FP32 C2-equivariant dual-box geometry builders for Full GE-HGN."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from genre.core.paths import CENTER_T_NORM_CLAMP, default_camera_distance_anchor
from genre.kernels.gehgn import gehgn_geometry_features_cuda, gehgn_neighbors_cuda

__all__ = [
    "GEHGNGeomConfig",
    "GEHGNGeometry",
    "box_sdf",
    "build_gehgn_geometry",
    "_compute_centered_t_norm",
]


@dataclass(frozen=True)
class GEHGNGeomConfig:
    """Geometric hyperparameters for canonical dual-box graph construction."""

    knn_k: int = 8
    use_antipodal: bool = True
    k_opp: int = 4
    gripper_depth: float = 0.06
    knn_cutoff: float = 0.035
    antipodal_cutoff: float = 0.025


@dataclass(frozen=True)
class GEHGNGeometry:
    """FP32 packed gripper-frame geometry derived from a dual-box point crop."""

    point: Tensor  # (N, 18)
    edge: Tensor  # (N, knn_k, 10)
    nbr_idx: Tensor  # (N, knn_k)
    nbr_mask: Tensor  # (N, knn_k)
    jaw: Tensor  # (B, 4, 9) [left, right, palm, center]
    relative: Tensor  # (N, 4, 6)
    slots: Tensor  # (N,) flat slot index in mask
    mask: Tensor  # (B, P)
    antipodal: tuple[Tensor, Tensor, Tensor] | None = None
    chunk_bounds: tuple[tuple[int, int], ...] | None = None


def _compute_centered_t_norm(
    poses_15d: np.ndarray,
    camera: str,
    *,
    anchor_override: float | None,
    device: torch.device,
) -> Tensor:
    """Compute per-frame centered `translation_norm` once across all poses of a frame."""
    d_src = (
        float(anchor_override)
        if anchor_override is not None
        else default_camera_distance_anchor(camera)
    )
    lo, hi = CENTER_T_NORM_CLAMP
    norms = np.linalg.norm(poses_15d[:, 12:15].astype(np.float32), axis=1)
    frame_med = float(np.median(norms)) if len(norms) > 0 else d_src
    if not math.isfinite(frame_med) or frame_med < 0.05:
        frame_med = d_src
    centered = np.clip(d_src + (norms - frame_med), lo, hi).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(centered)).to(
        device, non_blocking=(device.type == "cuda")
    )


def _compute_l2_chunk_bounds(
    cand_counts: Tensor,
    n_nodes: int,
    *,
    target_chunk_nodes: int = 16384,
) -> tuple[tuple[int, int], ...] | None:
    """Compute candidate-aligned `(row_start, row_end)` chunk bounds for backward atomics."""
    bsz = int(cand_counts.numel())
    if (not cand_counts.is_cuda) or n_nodes <= target_chunk_nodes * 2 or bsz < 2:
        return None
    n_chunks = min(bsz, max(2, (n_nodes + target_chunk_nodes - 1) // target_chunk_nodes))
    ends = cand_counts.cumsum(0)
    pick = torch.linspace(0, bsz - 1, steps=n_chunks + 1, device=cand_counts.device).long()[1:-1]
    bounds: list[tuple[int, int]] = []
    prev = 0
    for s in ends[pick].tolist():
        si = int(s)
        if prev < si < n_nodes:
            bounds.append((prev, si))
            prev = si
    if prev < n_nodes:
        bounds.append((prev, n_nodes))
    return tuple(bounds) if len(bounds) > 1 else None


def _signed_distance(q: Tensor) -> Tensor:
    return q.clamp_min(0.0).norm(dim=-1) + q.amax(dim=-1).clamp_max(0.0)


@torch.no_grad()
def box_sdf(points: Tensor, center: Tensor, half_size: Tensor) -> Tensor:
    """Signed distance to axis-aligned boxes (negative in their interior)."""
    return _signed_distance((points.float() - center.float()).abs() - half_size.float())


def _box_distances(xyz: Tensor, width: Tensor, depth: Tensor) -> Tensor:
    """Exact box SDFs to left finger, right finger, palm, and closing region."""
    zero = torch.zeros_like(width)
    inside = width * 0.5
    outside = inside + 0.01
    lo_x = torch.stack((zero - 0.02, zero - 0.02, zero - 0.03, zero - 0.02), dim=-1)
    hi_x = torch.stack((depth, depth, zero - 0.02, depth), dim=-1)
    lo_y = torch.stack((-outside, inside, -outside, -inside), dim=-1)
    hi_y = torch.stack((-inside, outside, outside, inside), dim=-1)
    z = torch.full_like(lo_x, 0.01)
    lo = torch.stack((lo_x, lo_y, -z), dim=-1)
    hi = torch.stack((hi_x, hi_y, z), dim=-1)
    return _signed_distance(torch.maximum(lo - xyz[:, None], xyz[:, None] - hi))


def _stable_smallest(distances: Tensor, degree: int) -> tuple[Tensor, Tensor]:
    k = min(int(distances.size(1)), int(degree))
    if k == 0:
        return (
            torch.empty((distances.size(0), 0), dtype=torch.long, device=distances.device),
            torch.empty((distances.size(0), 0), dtype=distances.dtype, device=distances.device),
        )
    indices = distances.argsort(dim=-1, stable=True)[:, :k]
    return indices, distances.gather(1, indices)


def _top_with_padding(distances: Tensor, degree: int) -> tuple[Tensor, Tensor, Tensor]:
    idx, nearest = _stable_smallest(distances, degree)
    pad = int(degree) - int(idx.size(1))
    valid = nearest.isfinite()
    if pad > 0:
        return (
            F.pad(idx, (0, pad), value=0),
            F.pad(valid, (0, pad), value=False),
            F.pad(nearest, (0, pad), value=float("inf")),
        )
    return idx, valid, nearest


def _nearest(
    xyz: Tensor, mask: Tensor, slots: Tensor, candidate: Tensor, knn_k: int
) -> tuple[Tensor, Tensor]:
    distances = torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
    distances.masked_fill_(~mask[:, None], float("inf"))
    distances.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    neighbors, distance = _stable_smallest(distances.flatten(0, 1)[slots], knn_k)
    pad = int(knn_k) - int(neighbors.size(1))
    if pad > 0:
        distance = F.pad(distance, (0, pad), value=float("inf"))
        neighbors = F.pad(neighbors, (0, pad), value=0)
    packed = mask.flatten().long().cumsum(0) - 1
    idx = packed[candidate[:, None] * mask.size(1) + neighbors]
    self_idx = torch.arange(len(slots), device=xyz.device, dtype=torch.long)
    return torch.where(distance.isfinite(), idx, self_idx[:, None]), distance


def _row_crosses(matrix: Tensor) -> Tensor:
    a, b, c = matrix.unbind(dim=-2)
    return torch.stack(
        (torch.cross(a, b, dim=-1), torch.cross(b, c, dim=-1), torch.cross(c, a, dim=-1)),
        dim=-2,
    )


def _normals(xyz: Tensor, ray: Tensor, rotation: Tensor, idx: Tensor, distance: Tensor) -> Tensor:
    """Analytical 3x3 PCA normals oriented toward camera with C2-equivariant tie-breaking."""
    k_pca = min(5, int(idx.size(1)))
    if k_pca == 0 or len(xyz) == 0:
        return xyz.new_tensor((1.0, 0.0, 0.0)).expand(len(xyz), 3).clone()
    valid = distance[:, :k_pca].isfinite()
    samples = xyz[idx[:, :k_pca]]
    mean = (samples * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
    offsets = (samples - mean[:, None]) * valid[..., None]
    cov = (offsets.unsqueeze(-1) * offsets.unsqueeze(-2)).sum(1)

    eye = torch.eye(3, device=xyz.device, dtype=xyz.dtype)
    q = cov.diagonal(dim1=-2, dim2=-1).mean(-1)
    traceless = cov - q[:, None, None] * eye
    p = (traceless.square().sum(dim=(-1, -2)) / 6.0).sqrt()
    a, b, c = (traceless / p[:, None, None].clamp_min(1e-20)).unbind(dim=1)
    phi = ((a * torch.cross(b, c, dim=-1)).sum(-1) * 0.5).clamp(
        -1.0 + 1e-7, 1.0 - 1e-7
    ).acos() / 3.0
    smallest = q + 2.0 * p * (phi + 2.0 * math.pi / 3.0).cos()

    crosses = _row_crosses(cov - smallest[:, None, None] * eye)
    lengths = crosses.norm(dim=-1)
    best = lengths.argmax(-1, keepdim=True)
    normal = crosses.gather(1, best[..., None].expand(-1, 1, 3)).squeeze(1)
    length = lengths.gather(1, best)
    rank_one = _row_crosses(cov).abs().amax(dim=(1, 2)) <= 1e-6 * cov.square().amax(dim=(1, 2))
    fallback = xyz.new_tensor((1.0, 0.0, 0.0))
    normal = torch.where(
        (length < 1e-10) | rank_one[:, None], fallback, normal / length.clamp_min(1e-20)
    )
    facing = (normal * ray).sum(-1)
    camera_normal = (rotation * normal[:, None]).sum(-1)
    dominant = camera_normal.abs().argmax(-1, keepdim=True)
    sign = torch.where(facing == 0.0, camera_normal.gather(-1, dominant).squeeze(-1), facing)
    return torch.where(
        valid.any(-1, keepdim=True), torch.where(sign[:, None] < 0.0, -normal, normal), fallback
    )


def _edge_features(xyz: Tensor, normal: Tensor, inner: Tensor, idx: Tensor) -> Tensor:
    neighbors = xyz[idx]
    delta = neighbors - xyz[:, None]
    length = delta.norm(dim=-1)
    direction = delta / (length[..., None] + 1e-6)
    y, z = xyz[:, 1:2], xyz[:, 2:3]
    ni, nj = normal[:, None], normal[idx]
    return torch.stack(
        (
            20.0 * delta[..., 0],
            400.0 * y * delta[..., 1],
            400.0 * z * delta[..., 2],
            400.0 * y * neighbors[..., 1],
            20.0 * length,
            (ni * nj).sum(-1),
            (ni * direction).sum(-1),
            (nj * direction).sum(-1),
            inner[:, None].expand_as(length),
            (inner[:, None] != inner[idx]).to(xyz.dtype),
        ),
        dim=-1,
    )


def _jaw_inputs(
    width: Tensor,
    depth: Tensor,
    view: Tensor,
    translation_norm: Tensor,
    inner: Tensor,
    y: Tensor,
) -> Tensor:
    middle = (inner & (y == 0.0)).sum(1) * 0.5
    left = ((inner & (y < 0.0)).sum(1) + middle).log1p() / 5.0
    right = ((inner & (y > 0.0)).sum(1) + middle).log1p() / 5.0
    count = inner.sum(1).float().log1p() / 5.0
    vx, vy, vz = view.unbind(-1)

    def _part(side_view: Tensor, near_count: Tensor, far_count: Tensor) -> Tensor:
        return torch.stack(
            (
                10.0 * width,
                10.0 * depth,
                vx,
                side_view,
                vz.abs(),
                translation_norm,
                count,
                near_count,
                far_count,
            ),
            dim=-1,
        )

    palm = _part(vy.abs(), left + right, (left - right).abs())
    return torch.stack((_part(-vy, left, right), _part(vy, right, left), palm, palm), dim=1)


def _opposite_neighbors_cpu_packed(
    dense_xyz: Tensor,
    dense_inner: Tensor,
    mask: Tensor,
    slots: Tensor,
    candidate: Tensor,
    cfg: GEHGNGeomConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    k, cutoff = int(cfg.k_opp), float(cfg.antipodal_cutoff)
    inner_counts = dense_inner.sum(1)
    columns = int(inner_counts.max().item())
    identity = torch.arange(len(slots), device=slots.device, dtype=torch.long)
    indices = identity[:, None].expand(-1, k).clone()
    distances = dense_xyz.new_full(indices.shape, float("inf"))
    if columns == 0:
        return indices, distances.isfinite(), distances
    row = identity[dense_inner.flatten()[slots]]
    group = candidate[row]
    col = (
        torch.arange(len(row), device=slots.device, dtype=torch.long)
        - (inner_counts.cumsum(0) - inner_counts)[group]
    )
    packed = indices.new_zeros((len(mask), columns))
    packed[group, col] = row
    coords = dense_xyz.flatten(0, 1)[slots[packed]]
    xz = coords[..., ::2].contiguous()
    coax = torch.cdist(xz, xz, compute_mode="donot_use_mm_for_euclid_dist")[group, col]
    y = coords[..., 1]
    other_side = (y[group, col, None] * y[group]) < 0.0
    in_range = torch.arange(columns, device=slots.device) < inner_counts[group, None]
    coax.masked_fill_(~(in_range & other_side & (coax <= cutoff)), float("inf"))
    local, alive, nearest = _top_with_padding(coax, k)
    indices[row] = torch.where(alive, packed[group[:, None], local], row[:, None])
    distances[row] = nearest.masked_fill(~alive, float("inf"))
    return indices, distances.isfinite(), distances


def _opposite_neighbors(
    dense_xyz: Tensor,
    dense_inner: Tensor,
    mask: Tensor,
    slots: Tensor,
    candidate: Tensor,
    cfg: GEHGNGeomConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    if dense_xyz.device.type == "cpu" and len(slots) > 0 and dense_inner.numel() >= 1024:
        return _opposite_neighbors_cpu_packed(dense_xyz, dense_inner, mask, slots, candidate, cfg)
    xz = dense_xyz[..., ::2].contiguous()
    coax = torch.cdist(xz, xz, compute_mode="donot_use_mm_for_euclid_dist")
    y = dense_xyz[..., 1]
    valid_pair = (
        dense_inner[:, :, None]
        & dense_inner[:, None, :]
        & ((y[:, :, None] * y[:, None, :]) < 0.0)
        & (coax <= float(cfg.antipodal_cutoff))
    )
    coax.masked_fill_(~valid_pair, float("inf"))
    local, valid, distance = _top_with_padding(coax.flatten(0, 1)[slots], int(cfg.k_opp))
    packed = mask.flatten().long().cumsum(0) - 1
    idx = packed[candidate[:, None] * mask.size(1) + local]
    self_idx = torch.arange(len(slots), device=slots.device, dtype=torch.long)
    return torch.where(valid, idx, self_idx[:, None]), valid, distance


def _antipodal_features(
    xyz: Tensor,
    normal: Tensor,
    width: Tensor,
    near: Tensor,
    table: tuple[Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    idx, valid, distance = table
    delta = xyz[idx] - xyz[:, None]
    direction = delta / (delta.norm(dim=-1, keepdim=True) + 1e-6)
    ni, nj = normal[:, None], normal[idx]
    edge = torch.stack(
        (
            delta[..., 1].abs() / width[:, None].clamp_min(0.005),
            20.0 * distance.masked_fill(~valid, 0.0),
            20.0 * delta[..., 0],
            400.0 * xyz[:, 2:3] * delta[..., 2],
            -(ni * direction).sum(-1),
            (nj * direction).sum(-1),
            -(ni * nj).sum(-1),
            20.0 * near[:, None].expand_as(distance),
            20.0 * near[idx],
        ),
        dim=-1,
    )
    return idx, valid, edge.masked_fill(~valid[..., None], 0.0)


def _empty_geometry(mask: Tensor, cfg: GEHGNGeomConfig) -> GEHGNGeometry:
    dev = mask.device
    z_k, z_opp = int(cfg.knn_k), int(cfg.k_opp)
    anti = (
        torch.zeros((0, z_opp), dtype=torch.long, device=dev),
        torch.zeros((0, z_opp), dtype=torch.bool, device=dev),
        torch.zeros((0, z_opp, 9), dtype=torch.float32, device=dev),
    )
    return GEHGNGeometry(
        point=torch.zeros((0, 18), dtype=torch.float32, device=dev),
        edge=torch.zeros((0, z_k, 10), dtype=torch.float32, device=dev),
        nbr_idx=torch.zeros((0, z_k), dtype=torch.long, device=dev),
        nbr_mask=torch.zeros((0, z_k), dtype=torch.bool, device=dev),
        jaw=torch.zeros((0, 4, 9), dtype=torch.float32, device=dev),
        relative=torch.zeros((0, 4, 6), dtype=torch.float32, device=dev),
        slots=torch.zeros((0,), dtype=torch.long, device=dev),
        mask=mask.bool(),
        antipodal=anti,
    )


def _assemble_eager_node_geom(
    xyz: Tensor,
    inner_outer: tuple[Tensor, Tensor],
    pose_ctx: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    candidate: Tensor,
    nbr: tuple[Tensor, Tensor],
    opposite: tuple[Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor, Tensor]]:
    inner, outer = inner_outer
    width, depth, origin, view, rotation = pose_ctx
    idx, distances = nbr
    x, y, z = xyz.unbind(-1)
    w, d = width[candidate], depth[candidate]
    ray = origin[candidate] - xyz
    normal = _normals(xyz, ray, rotation[candidate], idx, distances)
    nx, ny, _ = normal.unbind(-1)
    unit_ray = ray / (ray.norm(dim=-1, keepdim=True) + 1e-6)
    sdf = _box_distances(xyz, w, d)
    left_d, right_d, palm_d, center_d = sdf.unbind(-1)
    near, far = torch.minimum(left_d, right_d), torch.maximum(left_d, right_d)
    point = torch.stack(
        (
            20.0 * x,
            20.0 * y.abs(),
            20.0 * z.abs(),
            ((x + 0.02) / (d + 0.02).clamp_min(1e-6)).clamp(-2.0, 3.0),
            (y.abs() / (w * 0.5).clamp_min(0.005)).clamp_max(3.0),
            (100.0 * z.abs()).clamp_max(3.0),
            20.0 * near,
            20.0 * far,
            20.0 * palm_d,
            20.0 * center_d,
            (torch.minimum(near, palm_d) < 0.0).to(xyz.dtype),
            inner,
            outer,
            20.0 * y * view[candidate, 1],
            20.0 * z * view[candidate, 2],
            nx,
            20.0 * y * ny,
            (normal * unit_ray).sum(-1),
        ),
        dim=-1,
    )
    rel_y = torch.stack((-y - w * 0.5, y - w * 0.5, y.abs(), y.abs()), dim=-1)
    relative = torch.stack(
        (
            20.0 * x[:, None].expand_as(sdf),
            20.0 * rel_y,
            20.0 * z.abs()[:, None].expand_as(sdf),
            20.0 * sdf,
            torch.stack((-ny, ny, nx, nx), dim=-1),
            inner[:, None].expand_as(sdf),
        ),
        dim=-1,
    )
    edge = _edge_features(xyz, normal, inner, idx)
    anti = _antipodal_features(xyz, normal, w, near, opposite)
    return point, edge, relative, anti


@torch.no_grad()
def build_gehgn_geometry(
    cloud: Tensor,
    mask: Tensor,
    pose_features: Tensor,
    *,
    cfg: GEHGNGeomConfig | None = None,
    translation_norm_override: Tensor | None = None,
    use_fused_kernels: bool = True,
) -> GEHGNGeometry:
    """Build FP32 C2-equivariant node/edge/antipodal/jaw geometry outside AMP."""
    gc = cfg or GEHGNGeomConfig()
    if not gc.use_antipodal:
        raise ValueError("Full GE-HGN requires use_antipodal=True.")
    if cloud.ndim != 3 or cloud.size(-1) != 5 or mask.shape != cloud.shape[:2]:
        raise ValueError(f"Expected cloud (B,P,5) and mask (B,P), got {cloud.shape} & {mask.shape}")
    if pose_features.shape != (len(cloud), 15):
        raise ValueError(f"Expected (B, 15) pure poses, got {pose_features.shape}")
    dev = cloud.device
    with torch.autocast(device_type=dev.type, enabled=False):
        cloud_f, pose_f = cloud.float(), pose_features.float()
        if len(cloud_f) == 0:
            return _empty_geometry(mask, gc)
        if cloud_f.size(1) == 0:
            cloud_f, mask = F.pad(cloud_f, (0, 0, 0, 1)), F.pad(mask, (0, 1))
        mask_b = mask.bool().clone()
        cloud_f = cloud_f.masked_fill(~mask_b[..., None], 0.0)
        mask_b[:, 0] |= ~mask_b.any(dim=1)
        slots = mask_b.flatten().nonzero(as_tuple=False).flatten()
        chunk_bounds = (
            _compute_l2_chunk_bounds(mask_b.sum(dim=1), int(slots.numel()))
            if use_fused_kernels and dev.type == "cuda"
            else None
        )
        candidate = slots // mask_b.size(1)
        width, depth = pose_f[:, 0], pose_f[:, 2]
        rotation, translation = pose_f[:, 3:12].reshape(-1, 3, 3), pose_f[:, 12:15]
        origin = -(translation[:, :, None] * rotation).sum(1)
        view = origin / (origin.norm(dim=-1, keepdim=True) + 1e-6)
        t_norm = (
            translation.norm(dim=-1)
            if translation_norm_override is None
            else translation_norm_override.float().reshape(len(cloud_f))
        )
        xyz_dense = cloud_f[..., :3].clone()
        xyz_dense[..., 0] += depth[:, None] - float(gc.gripper_depth)
        xyz_dense.masked_fill_(~cloud_f[..., 3:].bool().any(-1, keepdim=True), 0.0)
        dense_inner = cloud_f[..., 3] > 0.5
        tri_nbr = (
            gehgn_neighbors_cuda(
                xyz_dense,
                mask_b,
                dense_inner,
                (mask_b.flatten().to(torch.int32).cumsum(0) - 1).view_as(mask_b),
                len(slots),
                knn_k=gc.knn_k,
                use_antipodal=True,
                k_opp=gc.k_opp,
                antipodal_cutoff=gc.antipodal_cutoff,
            )
            if use_fused_kernels
            else None
        )
        if tri_nbr is not None:
            idx, distances, opposite = tri_nbr
        else:
            idx, distances = _nearest(xyz_dense, mask_b, slots, candidate, gc.knn_k)
            opposite = _opposite_neighbors(xyz_dense, dense_inner, mask_b, slots, candidate, gc)
        assert opposite is not None
        jaw = _jaw_inputs(width, depth, view, t_norm, cloud_f[..., 3].bool(), xyz_dense[..., 1])
        xyz = xyz_dense.flatten(0, 1)[slots]
        inner, outer = cloud_f.flatten(0, 1)[slots, 3:].unbind(-1)
        tri_geom = (
            gehgn_geometry_features_cuda(
                xyz,
                inner,
                outer,
                candidate,
                width,
                depth,
                origin,
                view,
                rotation,
                idx,
                distances,
                opposite,
            )
            if use_fused_kernels
            else None
        )
        if tri_geom is not None:
            point, edge, relative, _, anti = tri_geom
        else:
            point, edge, relative, anti = _assemble_eager_node_geom(
                xyz,
                (inner, outer),
                (width, depth, origin, view, rotation),
                candidate,
                (idx, distances),
                opposite,
            )
        return GEHGNGeometry(
            point=point,
            edge=edge,
            nbr_idx=idx,
            nbr_mask=distances <= float(gc.knn_cutoff),
            jaw=jaw,
            relative=relative,
            slots=slots,
            mask=mask_b,
            antipodal=anti,
            chunk_bounds=chunk_bounds,
        )
