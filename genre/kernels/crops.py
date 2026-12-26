"""Shared batched local point-cloud cropping, orthographic projection, and object association.

All operators run vectorized in PyTorch on either CPU or CUDA, taking pure
15-D grasp poses `[width, height, depth, R(9), t(3)]` without touching `grasps[:, 0]`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial import cKDTree

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]

from genre.core.pose import extract_pure_poses, pinch_centers_from_poses
from genre.kernels.geom import (
    _get_gpu_ray_vectors,
    _integer_depth_bounds,
    estimate_normals_pca_torch,
    voxel_downsample_torch,
)
from genre.kernels.runtime import adaptive_chunk_size, is_triton_disabled_by_env

if TYPE_CHECKING:
    from genre.datasets.obs import FrameObservation, SegmentedObject

_SPHERE_PREFILTER_SLACK_M = 2e-3
_MAX_SPARSE_PAIR_CHUNK = 2_000_000
_USE_TRITON_FPS = True
_USE_ZEROSYNC_DUAL_BOX = True


if triton is not None:

    @triton.jit
    def _fps_farthest_origin_kernel(
        px_ptr,
        py_ptr,
        pz_ptr,
        valid_ptr,
        out_idx_ptr,
        k_max,
        budget,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        in_bounds = offs < k_max
        row_base = row * k_max
        idx = row_base + offs

        valid = tl.load(valid_ptr + idx, mask=in_bounds, other=0) != 0
        x = tl.load(px_ptr + idx, mask=in_bounds, other=0.0).to(tl.float32)
        y = tl.load(py_ptr + idx, mask=in_bounds, other=0.0).to(tl.float32)
        z = tl.load(pz_ptr + idx, mask=in_bounds, other=0.0).to(tl.float32)

        norm2 = tl.where(valid, x * x + y * y + z * z, -1.0)
        cur = tl.argmax(norm2, axis=0, tie_break_left=True)
        out_base = row * budget
        tl.store(out_idx_ptr + out_base, cur.to(tl.int64))

        closest = tl.where(valid, float("inf"), -1.0)
        for slot in range(1, budget):
            lx = tl.load(px_ptr + row_base + cur).to(tl.float32)
            ly = tl.load(py_ptr + row_base + cur).to(tl.float32)
            lz = tl.load(pz_ptr + row_base + cur).to(tl.float32)
            dx = x - lx
            dy = y - ly
            dz = z - lz
            d2 = dx * dx + dy * dy + dz * dz
            closest = tl.minimum(closest, d2)
            cur = tl.argmax(closest, axis=0, tie_break_left=True)
            tl.store(out_idx_ptr + out_base + slot, cur.to(tl.int64))

    @triton.jit
    def _fps_farthest_origin_tiled_kernel(
        px_ptr,
        py_ptr,
        pz_ptr,
        valid_ptr,
        closest_ws_ptr,
        out_idx_ptr,
        k_max,
        budget,
        BLOCK_T: tl.constexpr,
    ):
        """Arbitrary-`k_max` (> 2048) tiled Triton batched FPS seeded at `argmax ||p||_2` (exact left tie-break)."""
        row = tl.program_id(0).to(tl.int64)
        row_base = row * k_max
        out_base = row * budget
        offs = tl.arange(0, BLOCK_T)

        best_val = tl.cast(-2.0, tl.float32)
        best_idx = tl.cast(0, tl.int32)
        st = 0
        while st < k_max:
            idx = st + offs
            ib = idx < k_max
            valid = tl.load(valid_ptr + row_base + idx, mask=ib, other=0) != 0
            x = tl.load(px_ptr + row_base + idx, mask=ib, other=0.0).to(tl.float32)
            y = tl.load(py_ptr + row_base + idx, mask=ib, other=0.0).to(tl.float32)
            z = tl.load(pz_ptr + row_base + idx, mask=ib, other=0.0).to(tl.float32)
            tl.store(
                closest_ws_ptr + row_base + idx,
                tl.where(valid, float("inf"), -1.0),
                mask=ib,
            )
            norm2 = tl.where(valid, x * x + y * y + z * z, -1.0)
            t_max = tl.max(norm2, axis=0)
            if t_max > best_val:
                best_val = t_max
                best_idx = (st + tl.argmax(norm2, axis=0, tie_break_left=True)).to(tl.int32)
            st += BLOCK_T

        cur = best_idx
        tl.store(out_idx_ptr + out_base, cur.to(tl.int64))

        for slot in range(1, budget):
            lx = tl.load(px_ptr + row_base + cur).to(tl.float32)
            ly = tl.load(py_ptr + row_base + cur).to(tl.float32)
            lz = tl.load(pz_ptr + row_base + cur).to(tl.float32)
            best_val = tl.cast(-2.0, tl.float32)
            best_idx = tl.cast(0, tl.int32)
            st = 0
            while st < k_max:
                idx = st + offs
                ib = idx < k_max
                x = tl.load(px_ptr + row_base + idx, mask=ib, other=0.0).to(tl.float32)
                y = tl.load(py_ptr + row_base + idx, mask=ib, other=0.0).to(tl.float32)
                z = tl.load(pz_ptr + row_base + idx, mask=ib, other=0.0).to(tl.float32)
                cl = tl.load(closest_ws_ptr + row_base + idx, mask=ib, other=-1.0).to(tl.float32)
                dx = x - lx
                dy = y - ly
                dz = z - lz
                d2 = dx * dx + dy * dy + dz * dz
                cl = tl.minimum(cl, d2)
                tl.store(closest_ws_ptr + row_base + idx, cl, mask=ib)
                t_max = tl.max(cl, axis=0)
                if t_max > best_val:
                    best_val = t_max
                    best_idx = (st + tl.argmax(cl, axis=0, tie_break_left=True)).to(tl.int32)
                st += BLOCK_T
            cur = best_idx
            tl.store(out_idx_ptr + out_base + slot, cur.to(tl.int64))


def _fps_farthest_origin_cuda(
    p_sub: torch.Tensor,
    v_sub: torch.Tensor,
    budget: int,
) -> torch.Tensor | None:
    """Single-launch fused Triton batched FPS seeded at `argmax ||p||_2` (exact left tie-break, arbitrary `k_max`)."""
    if (
        not _USE_TRITON_FPS
        or is_triton_disabled_by_env()
        or triton is None
        or not p_sub.is_cuda
        or torch.version.hip is not None
    ):
        return None
    nf, k_max, _ = p_sub.shape
    if nf == 0 or budget <= 0 or k_max <= 0:
        return None
    px = p_sub[:, :, 0].contiguous()
    py = p_sub[:, :, 1].contiguous()
    pz = p_sub[:, :, 2].contiguous()
    v_u8 = v_sub.to(torch.uint8).contiguous()
    fidx = torch.empty((nf, int(budget)), dtype=torch.int64, device=p_sub.device)
    if k_max <= 2048:
        block_k = triton.next_power_of_2(max(16, int(k_max)))
        _fps_farthest_origin_kernel[(nf,)](
            px,
            py,
            pz,
            v_u8,
            fidx,
            int(k_max),
            int(budget),
            BLOCK_K=block_k,
        )
    else:
        closest_ws = torch.empty((nf, int(k_max)), dtype=torch.float32, device=p_sub.device)
        _fps_farthest_origin_tiled_kernel[(nf,)](
            px,
            py,
            pz,
            v_u8,
            closest_ws,
            fidx,
            int(k_max),
            int(budget),
            BLOCK_T=1024,
            num_warps=4,
        )
    return fidx


def _transform_sparse_points(
    pts: torch.Tensor,
    rots: torch.Tensor,
    origins: torch.Tensor,
    r_idx: torch.Tensor,
    c_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute `(pts[c_idx] - origins[r_idx]) @ rots[r_idx]` with bounded memory and exact batch invariance."""
    n_pairs = int(r_idx.numel())
    if n_pairs <= _MAX_SPARSE_PAIR_CHUNK:
        rel = pts[c_idx] - origins[r_idx]
        return (rel.unsqueeze(2) * rots[r_idx]).sum(dim=1)
    out = pts.new_empty((n_pairs, 3))
    for st in range(0, n_pairs, _MAX_SPARSE_PAIR_CHUNK):
        ed = min(n_pairs, st + _MAX_SPARSE_PAIR_CHUNK)
        rr = r_idx[st:ed]
        cc = c_idx[st:ed]
        rel = pts[cc] - origins[rr]
        out[st:ed] = (rel.unsqueeze(2) * rots[rr]).sum(dim=1)
    return out


def _rotate_sparse_vectors(
    vecs: torch.Tensor,
    rots: torch.Tensor,
    r_idx: torch.Tensor,
    c_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute `vecs[c_idx] @ rots[r_idx]` with bounded memory and exact batch invariance."""
    n_pairs = int(r_idx.numel())
    if n_pairs <= _MAX_SPARSE_PAIR_CHUNK:
        return (vecs[c_idx].unsqueeze(2) * rots[r_idx]).sum(dim=1)
    out = vecs.new_empty((n_pairs, 3))
    for st in range(0, n_pairs, _MAX_SPARSE_PAIR_CHUNK):
        ed = min(n_pairs, st + _MAX_SPARSE_PAIR_CHUNK)
        rr = r_idx[st:ed]
        cc = c_idx[st:ed]
        out[st:ed] = (vecs[cc].unsqueeze(2) * rots[rr]).sum(dim=1)
    return out


def fps_batched_torch(points: torch.Tensor, budget: int) -> torch.Tensor:
    """Deterministic farthest-point sampling over `(B, N, 3)` starting from farthest norm point."""
    bsz, n, _ = points.shape
    if n == 0 or budget <= 0:
        return torch.zeros((bsz, max(0, budget)), dtype=torch.long, device=points.device)
    if n <= budget:
        idx = torch.arange(n, device=points.device).unsqueeze(0).expand(bsz, -1)
        if n < budget:
            idx = torch.cat([idx, idx[:, -1:].expand(-1, budget - n)], dim=1)
        return idx

    with torch.autocast(device_type=points.device.type, enabled=False):
        pts = points.float()
        if _USE_TRITON_FPS and not is_triton_disabled_by_env() and pts.is_cuda:
            from genre.kernels.geom import fps_unmasked_3d_triton

            tri_out = fps_unmasked_3d_triton(pts, budget)
            if tri_out is not None:
                return tri_out
        out = torch.empty((bsz, budget), dtype=torch.long, device=pts.device)
        dists = torch.full((bsz, n), float("inf"), device=pts.device, dtype=torch.float32)
        seed = (pts * pts).sum(dim=2).argmax(dim=1)
        batch_arange = torch.arange(bsz, device=pts.device)
        out[:, 0] = seed
        last = pts[batch_arange, seed]
        for s in range(1, budget):
            diff = pts - last.unsqueeze(1)
            dists = torch.minimum(dists, (diff * diff).sum(dim=2))
            cur = dists.argmax(dim=1)
            out[:, s] = cur
            last = pts[batch_arange, cur]
        return out


def _sample_indices_deterministic(count: int, budget: int, rng: np.random.Generator) -> np.ndarray:
    if count >= budget:
        return rng.choice(count, size=budget, replace=False)
    base = np.arange(count, dtype=np.int64)
    extra = rng.choice(count, size=budget - count, replace=True)
    return np.concatenate([base, extra], axis=0)


@torch.no_grad()
def crop_gripper_boxes_batch(
    scene_points: np.ndarray | torch.Tensor,
    poses_15d: np.ndarray | torch.Tensor,
    *,
    num_points: int = 500,
    rear_x: float = -0.02,
    voxel_size: float = 0.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched closing-region box crop `[-0.02, d] x [-w/2, w/2] x [-h/2, h/2]` for PointNetGPD.

    Returns
    -------
    local_cloud : float32 Tensor `(B, num_points, 3)` in canonical GraspNet gripper frame
    cloud_mask  : bool Tensor `(B, num_points)` (`False` only on completely empty crops)
    """
    dev = torch.device(device)
    poses_np = extract_pure_poses(
        poses_15d.detach().cpu().numpy() if isinstance(poses_15d, torch.Tensor) else poses_15d
    )
    b_total = len(poses_np)
    out_cloud = torch.zeros((b_total, num_points, 3), dtype=torch.float32, device=dev)
    out_mask = torch.zeros((b_total, num_points), dtype=torch.bool, device=dev)
    if b_total == 0:
        return out_cloud, out_mask

    with torch.autocast(device_type=dev.type, enabled=False):
        pts = (
            scene_points.to(device=dev, dtype=torch.float32)
            if isinstance(scene_points, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(scene_points, dtype=np.float32)).to(dev)
        )
        if voxel_size > 0 and pts.numel() > 0:
            pts = voxel_downsample_torch(pts, voxel_size)
        if pts.shape[0] == 0:
            return out_cloud, out_mask

        poses_t = torch.from_numpy(poses_np).to(dev)
        widths = poses_t[:, 0]
        heights = poses_t[:, 1]
        depths = poses_t[:, 2]
        rots = poses_t[:, 3:12].reshape(-1, 3, 3)
        trans = poses_t[:, 12:15]

        # Candidate-set-invariant random tie-breaker indexed by scene point (before union-box filtering)
        n_scene = int(pts.shape[0])
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        pt_rand_full = (
            1.0 + 0.999 * torch.rand((n_scene,), generator=gen, dtype=torch.float32)
        ).to(dev)

        # Pre-filter scene points to union bounding box of all candidate grippers
        cx = 0.5 * (depths + float(rear_x))
        centers = trans + cx.unsqueeze(-1) * rots[:, :, 0]
        half_ext = 0.5 * torch.stack(
            [
                (depths - float(rear_x)).clamp_min(1e-3),
                widths.clamp_min(1e-3),
                heights.clamp_min(1e-3),
            ],
            dim=-1,
        )
        radii = torch.linalg.vector_norm(half_ext, dim=-1) + 1e-4
        lo = (centers - radii.unsqueeze(-1)).min(dim=0).values
        hi = (centers + radii.unsqueeze(-1)).max(dim=0).values
        keep = ((pts >= lo) & (pts <= hi)).all(dim=-1)
        pts = pts[keep]
        pt_rand = pt_rand_full[keep]
        m_pts = int(pts.shape[0])
        if m_pts == 0:
            return out_cloud, out_mask

        # Fast Triton 3D spatial-grid closing-box crop on CUDA (exact raw-cloud semantics, zero cdist)
        if pts.is_cuda:
            from genre.kernels._triton_crops import crop_gripper_boxes_triton

            tri_box = crop_gripper_boxes_triton(
                pts,
                pt_rand,
                centers,
                trans,
                rots,
                widths,
                heights,
                depths,
                radii + _SPHERE_PREFILTER_SLACK_M,
                num_points=int(num_points),
                rear_x=float(rear_x),
            )
            if tri_box is not None:
                return tri_box

        # `cdist` uses 1 float + 1 bool = 5 B/pair -> 24M pairs ~ 120 MB (< 192 MB)
        c_step = adaptive_chunk_size(
            m_pts, requested=chunk_size, max_pair_elements=24_000_000, max_chunk=256
        )
        slots_full = torch.arange(int(num_points), device=dev).unsqueeze(0)  # (1, num_points)
        radii_safe = radii + _SPHERE_PREFILTER_SLACK_M

        for st in range(0, b_total, c_step):
            ed = min(b_total, st + c_step)
            c_sz = ed - st
            d = torch.cdist(centers[st:ed], pts, compute_mode="use_mm_for_euclid_dist_if_necessary")
            r_idx, c_idx = torch.nonzero(d <= radii_safe[st:ed].unsqueeze(1), as_tuple=True)
            if r_idx.numel() == 0:
                continue

            rots_c = rots[st:ed]
            trans_c = trans[st:ed]
            local = _transform_sparse_points(pts, rots_c, trans_c, r_idx, c_idx)
            in_box = (
                (local[:, 0] >= float(rear_x))
                & (local[:, 0] <= depths[st:ed][r_idx])
                & (local[:, 1].abs() <= 0.5 * widths[st:ed][r_idx])
                & (local[:, 2].abs() <= 0.5 * heights[st:ed][r_idx])
            )
            rr = r_idx[in_box]
            if rr.numel() == 0:
                continue
            cc = c_idx[in_box]
            ll = local[in_box]

            cnt = torch.bincount(rr, minlength=c_sz)
            k_max = int(cnt.max().item())
            offs = torch.cumsum(cnt, dim=0) - cnt
            row_slots = torch.arange(rr.numel(), device=dev, dtype=torch.long) - offs[rr]

            packed_loc = ll.new_zeros((c_sz, k_max, 3))
            packed_prio = ll.new_zeros((c_sz, k_max))
            packed_loc[rr, row_slots] = ll
            packed_prio[rr, row_slots] = pt_rand[cc]

            cnt_col = cnt.unsqueeze(1)  # (C, 1)
            has_any = cnt_col > 0  # (C, 1)
            k_eff = min(int(num_points), k_max)
            top_idx = packed_prio.topk(k_eff, dim=1, largest=True).indices
            wrapped_pos = slots_full % cnt_col.clamp_min(1)
            sel_idx = top_idx.gather(1, wrapped_pos)
            gathered = torch.gather(packed_loc, 1, sel_idx.unsqueeze(-1).expand(-1, -1, 3))
            out_cloud[st:ed] = gathered * has_any.unsqueeze(-1).to(packed_loc.dtype)
            out_mask[st:ed] = has_any.expand(-1, int(num_points))

    return out_cloud, out_mask


@torch.no_grad()
def crop_sphere_shells_batch(
    scene_points: np.ndarray | torch.Tensor,
    poses_15d: np.ndarray | torch.Tensor,
    *,
    radius: float = 0.04,
    num_points: int = 256,
    voxel_size: float = 0.002,
    seed: int = 0,
    device: str | torch.device = "cpu",
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched spherical local crop centered at each candidate's closing midpoint for GraRe `ShellAttn`."""
    dev = torch.device(device)
    poses_np = extract_pure_poses(
        poses_15d.detach().cpu().numpy() if isinstance(poses_15d, torch.Tensor) else poses_15d
    )
    b_total = len(poses_np)
    out_cloud = torch.zeros((b_total, num_points, 3), dtype=torch.float32, device=dev)
    out_mask = torch.zeros((b_total, num_points), dtype=torch.bool, device=dev)
    if b_total == 0:
        return out_cloud, out_mask

    with torch.autocast(device_type=dev.type, enabled=False):
        pts = (
            scene_points.to(device=dev, dtype=torch.float32)
            if isinstance(scene_points, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(scene_points, dtype=np.float32)).to(dev)
        )
        if voxel_size > 0 and pts.numel() > 0:
            pts = voxel_downsample_torch(pts, voxel_size)
        if pts.shape[0] == 0:
            return out_cloud, out_mask

        poses_t = torch.from_numpy(poses_np).to(dev)
        depths = poses_t[:, 2]
        rots = poses_t[:, 3:12].reshape(-1, 3, 3)
        trans = poses_t[:, 12:15]
        # Center local shell sphere at closing midpoint `t + 0.5 * depth * R[:, :, 0]`
        centers = trans + (0.5 * depths).unsqueeze(-1) * rots[:, :, 0]

        n_scene = int(pts.shape[0])
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        pt_rand_full = (
            1.0 + 0.999 * torch.rand((n_scene,), generator=gen, dtype=torch.float32)
        ).to(dev)

        r_val = float(radius)
        r2 = r_val * r_val
        lo = centers.min(dim=0).values - r_val
        hi = centers.max(dim=0).values + r_val
        keep = ((pts >= lo) & (pts <= hi)).all(dim=-1)
        pts = pts[keep]
        pt_rand_1d = pt_rand_full[keep]
        m_pts = int(pts.shape[0])
        if m_pts == 0:
            return out_cloud, out_mask

        # Fast Triton 3D spatial-grid sphere-shell crop on CUDA (exact semantics, zero dense rel alloc)
        if pts.is_cuda:
            from genre.kernels._triton_crops import crop_sphere_shells_triton

            tri_shell = crop_sphere_shells_triton(
                pts,
                pt_rand_1d,
                centers,
                rots,
                radius=r_val,
                num_points=int(num_points),
            )
            if tri_shell is not None:
                return tri_shell

        pt_rand = pt_rand_1d.unsqueeze(0)
        c_step = adaptive_chunk_size(
            m_pts, requested=chunk_size, max_pair_elements=6_000_000, max_chunk=256
        )
        slots_full = torch.arange(int(num_points), device=dev).unsqueeze(0)

        for st in range(0, b_total, c_step):
            ed = min(b_total, st + c_step)
            c_sz = ed - st
            rel = pts.unsqueeze(0) - centers[st:ed].unsqueeze(1)
            d2 = (rel * rel).sum(dim=-1)
            in_ball = d2 <= r2
            active = torch.nonzero(in_ball.any(dim=0), as_tuple=False).squeeze(-1)
            m_act = int(active.numel())
            if m_act == 0:
                continue

            in_act = in_ball[:, active]
            rel_act = rel[:, active]
            rand_act = pt_rand[:, active]
            k_eff = min(int(num_points), m_act)

            cnt = in_act.sum(dim=1, keepdim=True)
            valid_slot = slots_full < cnt
            prio = in_act.to(torch.float32) * rand_act
            top_idx = prio.topk(k_eff, dim=1, largest=True).indices
            clamped_slots = slots_full.clamp(max=max(k_eff - 1, 0)).expand(c_sz, -1)
            sel_idx = top_idx.gather(1, clamped_slots)
            rel_sel = torch.gather(rel_act, 1, sel_idx.unsqueeze(-1).expand(-1, -1, 3))
            # Batch-invariant rotation over only the `num_points` selected points (zero BLAS-tiling drift)
            gathered = (rel_sel.unsqueeze(-1) * rots[st:ed].unsqueeze(1)).sum(dim=2)
            out_cloud[st:ed] = gathered * valid_slot.unsqueeze(-1).to(gathered.dtype)
            out_mask[st:ed] = valid_slot

    return out_cloud, out_mask


@torch.no_grad()
def project_gpd_15ch_batch(
    scene_points: np.ndarray | torch.Tensor,
    poses_15d: np.ndarray | torch.Tensor,
    *,
    grid_size: int = 60,
    voxel_size: float = 0.003,
    rear_x: float = -0.02,
    device: str | torch.device = "cpu",
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Vectorized PyTorch 15-channel 3-view orthographic projection matching GPD (IJRR 2017).

    For each candidate's closing volume `[-0.02, d] x [-w/2, w/2] x [-h/2, h/2]`, projects
    local points and camera-oriented PCA normals onto XY, YZ, and ZX planes (`3 x 5 = 15`
    channels: `[normalized_height, nx, ny, nz, occupancy_mask]`).
    """
    dev = torch.device(device)
    poses_np = extract_pure_poses(
        poses_15d.detach().cpu().numpy() if isinstance(poses_15d, torch.Tensor) else poses_15d
    )
    b_total = len(poses_np)
    g = int(grid_size)
    images = torch.zeros((b_total, 15, g, g), dtype=torch.float32, device=dev)
    if b_total == 0:
        return images

    with torch.autocast(device_type=dev.type, enabled=False):
        pts = (
            scene_points.to(device=dev, dtype=torch.float32)
            if isinstance(scene_points, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(scene_points, dtype=np.float32)).to(dev)
        )
        if voxel_size > 0 and pts.numel() > 0:
            pts = voxel_downsample_torch(pts, voxel_size)
        if pts.shape[0] < 3:
            return images

        poses_t = torch.from_numpy(poses_np).to(dev)
        widths = poses_t[:, 0].clamp_min(0.01)
        heights = poses_t[:, 1].clamp_min(0.01)
        depths = poses_t[:, 2].clamp_min(0.005)
        rots = poses_t[:, 3:12].reshape(-1, 3, 3)
        trans = poses_t[:, 12:15]
        x_span = (depths - float(rear_x)).clamp_min(0.01)

        # Lossless candidate-sphere union filter before exact PCA normals (searching full `pts_full`)
        cx = 0.5 * (depths + float(rear_x))
        centers = trans + cx.unsqueeze(-1) * rots[:, :, 0]
        half_ext = 0.5 * torch.stack([x_span, widths, heights], dim=-1)
        radii = torch.linalg.vector_norm(half_ext, dim=-1) + 1e-4
        radii_safe = radii + _SPHERE_PREFILTER_SLACK_M

        pts_full = pts
        n_full = int(pts_full.shape[0])
        if pts_full.is_cuda:
            from genre.kernels._triton_crops import project_gpd_15ch_triton

            tri_img = project_gpd_15ch_triton(
                pts_full,
                centers,
                trans,
                rots,
                widths,
                heights,
                x_span,
                radii_safe,
                rear_x=float(rear_x),
                grid_size=g,
            )
            if tri_img is not None:
                return tri_img

        near_any = torch.zeros((n_full,), dtype=torch.bool, device=dev)
        pre_step = adaptive_chunk_size(n_full, max_pair_elements=24_000_000, max_chunk=512)
        for st in range(0, b_total, pre_step):
            ed = min(b_total, st + pre_step)
            near_any |= (
                torch.cdist(centers[st:ed], pts_full, compute_mode="donot_use_mm_for_euclid_dist")
                <= radii_safe[st:ed].unsqueeze(1)
            ).any(dim=0)
        active_global = torch.nonzero(near_any, as_tuple=False).squeeze(-1)
        m_pts = int(active_global.numel())
        if m_pts == 0:
            return images

        # Exact normals for active points only, querying the full voxelized cloud `pts_full`
        normals_cam = estimate_normals_pca_torch(pts_full, k=16, query_indices=active_global)
        pts = pts_full[active_global]

        c_step = adaptive_chunk_size(
            m_pts, requested=chunk_size, max_pair_elements=24_000_000, max_chunk=256
        )
        views = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        n_pix = g * g
        trash_idx = n_pix
        neg_two = torch.tensor(-2.0, dtype=torch.float32, device=dev)

        for st in range(0, b_total, c_step):
            ed = min(b_total, st + c_step)
            c_sz = ed - st
            d = torch.cdist(centers[st:ed], pts, compute_mode="use_mm_for_euclid_dist_if_necessary")
            r_idx, c_idx = torch.nonzero(d <= radii_safe[st:ed].unsqueeze(1), as_tuple=True)
            if r_idx.numel() == 0:
                continue

            rots_c = rots[st:ed]
            trans_c = trans[st:ed]
            loc = _transform_sparse_points(pts, rots_c, trans_c, r_idx, c_idx)
            nx = (loc[:, 0] - float(rear_x)) / x_span[st:ed][r_idx]
            ny = loc[:, 1] / widths[st:ed][r_idx] + 0.5
            nz = loc[:, 2] / heights[st:ed][r_idx] + 0.5
            unit = torch.stack([nx, ny, nz], dim=-1)
            in_box = ((unit >= 0.0) & (unit <= 1.0)).all(dim=-1)

            rr = r_idx[in_box]
            if rr.numel() == 0:
                continue
            cc = c_idx[in_box]
            uu = unit[in_box]
            nn_rot = _rotate_sparse_vectors(normals_cam, rots_c, rr, cc)

            # Pack in-box points per candidate into compact `(C, k_max, 3)` preserving ascending scene order
            cnt = torch.bincount(rr, minlength=c_sz)
            k_max = int(cnt.max().item())
            offs = torch.cumsum(cnt, dim=0) - cnt
            row_slots = torch.arange(rr.numel(), device=dev, dtype=torch.long) - offs[rr]

            u_pack = uu.new_zeros((c_sz, k_max, 3))
            n_pack = nn_rot.new_zeros((c_sz, k_max, 3))
            v_pack = torch.zeros((c_sz, k_max), dtype=torch.bool, device=dev)
            u_pack[rr, row_slots] = uu
            n_pack[rr, row_slots] = nn_rot
            v_pack[rr, row_slots] = True

            pix = (u_pack * float(g - 1)).long().clamp(0, g - 1)  # (C, k_max, 3)
            pos_arange = (
                torch.arange(k_max, device=dev, dtype=torch.long).unsqueeze(0).expand(c_sz, -1)
            )

            for v_idx, (ua, va, ha) in enumerate(views):
                ch0 = v_idx * 5
                flat = torch.where(
                    v_pack, pix[:, :, ua] * g + pix[:, :, va], trash_idx
                )  # (C, k_max)
                h_vals = torch.where(v_pack, 1.0 - u_pack[:, :, ha], neg_two)  # (C, k_max)
                # Deterministic frontmost surface point per pixel (highest h_vals, largest original index on tie)
                order = torch.argsort(h_vals, dim=1, stable=True)  # (C, k_max)
                flat_s = torch.gather(flat, 1, order)  # (C, k_max)
                max_pos = torch.full((c_sz, n_pix + 1), -1, dtype=torch.long, device=dev)
                max_pos.scatter_reduce_(1, flat_s, pos_arange, reduce="amax", include_self=True)

                real_pos = max_pos[:, :n_pix]  # (C, g*g)
                valid_pix = real_pos >= 0  # (C, g*g)
                win_m = torch.gather(order, 1, real_pos.clamp_min(0))  # (C, g*g)

                vals4 = torch.cat([h_vals.unsqueeze(-1), n_pack], dim=-1)  # (C, k_max, 4)
                gathered4 = torch.gather(
                    vals4, 1, win_m.unsqueeze(-1).expand(-1, -1, 4)
                )  # (C, g*g, 4)
                valid_f = valid_pix.to(torch.float32).unsqueeze(-1)  # (C, g*g, 1)
                plane = torch.cat([gathered4 * valid_f, valid_f], dim=-1)  # (C, g*g, 5)
                images[st:ed, ch0 : ch0 + 5] = plane.transpose(1, 2).reshape(c_sz, 5, g, g)

    return images


def assign_candidates_to_segmented_objects(
    obs: FrameObservation,
    poses_15d: np.ndarray,
    *,
    num_obj_points: int = 1024,
    min_obj_points: int = 32,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each candidate grasp to its nearest `label/*.png` segmented foreground object.

    Returns
    -------
    obj_clouds : float32 `ndarray[K_obj, num_obj_points, 3]` (camera frame, uncentered)
    obj_means  : float32 `ndarray[K_obj, 3]` (object centroid in camera frame)
    cand_obj   : int64 `ndarray[N_cand]` index in `0 .. K_obj - 1` (`-1` if scene has 0 objects)
    """
    poses = extract_pure_poses(poses_15d)
    n_cand = len(poses)
    seg_objs: list[SegmentedObject] = obs.segmented_objects(min_points=min_obj_points)
    if n_cand == 0 or not seg_objs:
        return (
            np.zeros((0, num_obj_points, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.full((n_cand,), -1, dtype=np.int64),
        )

    rng = np.random.default_rng(int(seed))
    k_obj = len(seg_objs)
    obj_clouds = np.empty((k_obj, num_obj_points, 3), dtype=np.float32)
    obj_means = np.empty((k_obj, 3), dtype=np.float32)
    uniq_counts: list[int] = []

    for idx, obj in enumerate(seg_objs):
        n_raw = len(obj.points_cam)
        sel = _sample_indices_deterministic(n_raw, num_obj_points, rng)
        sub = obj.points_cam[sel].astype(np.float32, copy=False)
        obj_clouds[idx] = sub
        obj_means[idx] = sub.mean(axis=0, dtype=np.float64).astype(np.float32)
        uniq_counts.append(min(n_raw, int(num_obj_points)))

    if k_obj == 1:
        cand_obj = np.zeros((n_cand,), dtype=np.int64)
        return obj_clouds, obj_means, cand_obj

    pinch = pinch_centers_from_poses(poses)  # (N, 3)
    all_full = all(c == int(num_obj_points) for c in uniq_counts)
    if all_full:
        all_uniq_pts = obj_clouds.reshape(k_obj * int(num_obj_points), 3)
        pt_to_obj = None
    else:
        uniq_pts_parts = [obj_clouds[idx, : uniq_counts[idx]] for idx in range(k_obj)]
        pt_to_obj = np.concatenate(
            [np.full((uniq_counts[idx],), idx, dtype=np.int64) for idx in range(k_obj)],
            axis=0,
        )
        all_uniq_pts = np.concatenate(uniq_pts_parts, axis=0)

    # Fast exact Triton 1-NN on CUDA (ascending point order == ascending object index tie-breaking)
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda":
            from genre.kernels.geom import argmin_sqdist_3d_triton, can_use_triton

            pinch_t = (
                torch.from_numpy(np.ascontiguousarray(pinch, dtype=np.float32)).to(dev).unsqueeze(0)
            )
            if can_use_triton(pinch_t):
                pts_t = (
                    torch.from_numpy(np.ascontiguousarray(all_uniq_pts, dtype=np.float32))
                    .to(dev)
                    .unsqueeze(0)
                )
                tri = argmin_sqdist_3d_triton(pinch_t, pts_t)
                if tri is not None:
                    _, nn_t = tri
                    nn_np = nn_t.squeeze(0).cpu().numpy()
                    cand_obj = (
                        (nn_np // int(num_obj_points)).astype(np.int64)
                        if pt_to_obj is None
                        else pt_to_obj[nn_np].copy()
                    )
                    return obj_clouds, obj_means, cand_obj

    # CPU fallback: fast midpoint-split cKDTree over deduplicated object points
    tree = cKDTree(all_uniq_pts, leafsize=64, compact_nodes=False, balanced_tree=False)
    k_q = min(2, len(all_uniq_pts))
    dists, nn_idx = tree.query(pinch, k=k_q)
    if k_q == 1:
        idx_arr = np.asarray(nn_idx, dtype=np.int64)
        cand_obj = (
            (idx_arr // int(num_obj_points)) if pt_to_obj is None else pt_to_obj[idx_arr].copy()
        )
    else:
        if pt_to_obj is None:
            cand_obj = (nn_idx[:, 0] // int(num_obj_points)).astype(np.int64)
            second_obj = (nn_idx[:, 1] // int(num_obj_points)).astype(np.int64)
        else:
            cand_obj = pt_to_obj[nn_idx[:, 0]].copy()
            second_obj = pt_to_obj[nn_idx[:, 1]]
        # Exact float32 tie-break resolution (smaller object index wins) on cross-object near-ties
        tol = 16.0 * float(np.finfo(np.float32).eps) * np.maximum(dists[:, 1], 1.0)
        ambig = np.flatnonzero(
            ((dists[:, 1] - dists[:, 0]) <= tol)
            & ((cand_obj != second_obj) | ((dists[:, 1] == dists[:, 0]) & (cand_obj > 0)))
        )
        if len(ambig) > 0:
            p_amb = pinch[ambig]
            best_d2 = np.full((len(ambig),), np.inf, dtype=np.float32)
            best_id = np.zeros((len(ambig),), dtype=np.int64)
            for idx in range(k_obj):
                pts_i = obj_clouds[idx, : uniq_counts[idx]]
                diff = p_amb[:, None, :] - pts_i[None, :, :]
                min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
                better = min_d2 < best_d2
                best_d2 = np.where(better, min_d2, best_d2)
                best_id = np.where(better, idx, best_id)
            cand_obj[ambig] = best_id

    return obj_clouds, obj_means, cand_obj


@torch.no_grad()
def assign_candidates_to_segmented_objects_torch(
    obs: FrameObservation,
    poses_15d: np.ndarray,
    *,
    num_obj_points: int = 1024,
    min_obj_points: int = 32,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU zero-roundtrip equivalent of `assign_candidates_to_segmented_objects`.

    Preserves exact raster pixel ordering, `np.random.default_rng(seed)` sampled indices,
    and ascending-object-index 1-NN tie-breaking while avoiding CPU backprojection of unused
    pixels and GPU->CPU->GPU round-trips.

    Returns
    -------
    obj_clouds : float32 Tensor `(K_obj, num_obj_points, 3)` on `device`
    obj_means  : float32 Tensor `(K_obj, 3)` on `device`
    cand_obj   : int64 Tensor `(N_cand,)` on `device` (`-1` if scene has 0 objects)
    """
    dev = torch.device(device)
    poses = extract_pure_poses(poses_15d)
    n_cand = len(poses)
    num_pts = int(num_obj_points)
    min_p = int(min_obj_points)
    if n_cand == 0:
        return (
            torch.zeros((0, num_pts, 3), dtype=torch.float32, device=dev),
            torch.zeros((0, 3), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.long, device=dev),
        )

    if dev.type != "cuda":
        obj_clouds, obj_means, cand_obj = assign_candidates_to_segmented_objects(
            obs, poses, num_obj_points=num_pts, min_obj_points=min_p, seed=seed, device=dev
        )
        return (
            torch.from_numpy(obj_clouds).to(dev, dtype=torch.float32),
            torch.from_numpy(obj_means).to(dev, dtype=torch.float32),
            torch.from_numpy(cand_obj).to(dev, dtype=torch.long),
        )

    from genre.kernels.geom import argmin_sqdist_3d_triton, can_use_triton

    with torch.autocast(device_type=dev.type, enabled=False):
        probe = torch.empty((1,), device=dev, dtype=torch.float32)
        if not can_use_triton(probe):
            obj_clouds, obj_means, cand_obj = assign_candidates_to_segmented_objects(
                obs, poses, num_obj_points=num_pts, min_obj_points=min_p, seed=seed, device=dev
            )
            return (
                torch.from_numpy(obj_clouds).to(dev, dtype=torch.float32),
                torch.from_numpy(obj_means).to(dev, dtype=torch.float32),
                torch.from_numpy(cand_obj).to(dev, dtype=torch.long),
            )

        obj_clouds_t: torch.Tensor | None = None
        uniq_counts: list[int] = []
        k_obj = 0

        # Path 1: Fresh uncached integer-depth + uint8-seg FrameObservation -> backproject ONLY sampled pixels on GPU!
        has_cached_objs = ("seg_objs_all" in obs._cache) or (f"seg_objs_{min_p}" in obs._cache)
        if (
            not has_cached_objs
            and obs._depth is not None
            and obs._seg_mask is not None
            and np.issubdtype(obs._depth.dtype, np.integer)
            and obs._seg_mask.dtype == np.uint8
        ):
            depth_np = np.ascontiguousarray(obs._depth)
            seg_np = np.ascontiguousarray(obs._seg_mask)
            h, w = depth_np.shape
            lo_raw, hi_raw = _integer_depth_bounds(obs.factor_depth)

            depth_t = torch.from_numpy(depth_np).to(dev)
            if depth_t.dtype == torch.uint16:
                depth_i = depth_t.to(torch.int32)
            else:
                depth_i = (
                    depth_t.to(torch.int64)
                    if depth_t.dtype == torch.int64
                    else depth_t.to(torch.int32)
                )
            seg_t = torch.from_numpy(seg_np).to(dev)

            valid = (seg_t > 0) & (depth_i >= lo_raw) & (depth_i <= hi_raw)
            fg_idx = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(1)
            if fg_idx.numel() == 0:
                return (
                    torch.zeros((0, num_pts, 3), dtype=torch.float32, device=dev),
                    torch.zeros((0, 3), dtype=torch.float32, device=dev),
                    torch.full((n_cand,), -1, dtype=torch.long, device=dev),
                )

            fg_seg = seg_t.reshape(-1)[fg_idx].long()
            counts_t = torch.bincount(fg_seg, minlength=256)
            counts_cpu = counts_t.cpu().numpy()
            valid_uids = [uid for uid in range(1, 256) if int(counts_cpu[uid]) >= min_p]
            if not valid_uids:
                return (
                    torch.zeros((0, num_pts, 3), dtype=torch.float32, device=dev),
                    torch.zeros((0, 3), dtype=torch.float32, device=dev),
                    torch.full((n_cand,), -1, dtype=torch.long, device=dev),
                )

            k_obj = len(valid_uids)
            rng = np.random.default_rng(int(seed))
            offsets_cpu = np.cumsum(counts_cpu) - counts_cpu
            sel_parts: list[np.ndarray] = []
            for uid in valid_uids:
                n_raw = int(counts_cpu[uid])
                sel = _sample_indices_deterministic(n_raw, num_pts, rng)
                sel_parts.append(sel + int(offsets_cpu[uid]))
                uniq_counts.append(min(n_raw, num_pts))

            order = torch.argsort(fg_seg, stable=True)
            sorted_fg_idx = fg_idx[order]
            global_sel_t = torch.from_numpy(np.concatenate(sel_parts, axis=0)).to(
                dev, dtype=torch.long
            )
            pix_flat = sorted_fg_idx[global_sel_t]
            py_idx = torch.div(pix_flat, w, rounding_mode="trunc")
            px_idx = pix_flat - py_idx * w

            fx, fy = float(obs.intrinsic[0, 0]), float(obs.intrinsic[1, 1])
            cx, cy = float(obs.intrinsic[0, 2]), float(obs.intrinsic[1, 2])
            u_1d_t, v_1d_t = _get_gpu_ray_vectors(h, w, fx, fy, cx, cy, dev)
            factor_t = torch.tensor(float(obs.factor_depth), device=dev, dtype=torch.float32)
            z = torch.div(depth_i.reshape(-1)[pix_flat].to(torch.float32), factor_t)
            obj_clouds_t = torch.stack([u_1d_t[px_idx] * z, v_1d_t[py_idx] * z, z], dim=-1).view(
                k_obj, num_pts, 3
            )

        # Path 2: Precomputed/cached segmented objects (or non-integer depth) -> single H2D upload + GPU mean/1-NN
        if obj_clouds_t is None:
            seg_objs: list[SegmentedObject] = obs.segmented_objects(min_points=min_p)
            if not seg_objs:
                return (
                    torch.zeros((0, num_pts, 3), dtype=torch.float32, device=dev),
                    torch.zeros((0, 3), dtype=torch.float32, device=dev),
                    torch.full((n_cand,), -1, dtype=torch.long, device=dev),
                )
            k_obj = len(seg_objs)
            rng = np.random.default_rng(int(seed))
            obj_clouds_np = np.empty((k_obj, num_pts, 3), dtype=np.float32)
            for idx, obj in enumerate(seg_objs):
                n_raw = len(obj.points_cam)
                sel = _sample_indices_deterministic(n_raw, num_pts, rng)
                obj_clouds_np[idx] = obj.points_cam[sel].astype(np.float32, copy=False)
                uniq_counts.append(min(n_raw, num_pts))
            obj_clouds_t = torch.from_numpy(obj_clouds_np).to(dev)

        obj_means_t = obj_clouds_t.double().mean(dim=1).to(torch.float32)
        if k_obj == 1:
            return obj_clouds_t, obj_means_t, torch.zeros((n_cand,), dtype=torch.long, device=dev)

        poses_t = torch.from_numpy(poses).to(dev, dtype=torch.float32)
        pinch_t = poses_t[:, 12:15] + poses_t[:, 2:3] * poses_t[:, 3:12].view(n_cand, 3, 3)[:, :, 0]

        all_full = all(c == num_pts for c in uniq_counts)
        if all_full:
            all_uniq_t = obj_clouds_t.reshape(1, k_obj * num_pts, 3)
            pt_to_obj_t = None
        else:
            all_uniq_t = torch.cat(
                [obj_clouds_t[i, : uniq_counts[i]] for i in range(k_obj)], dim=0
            ).unsqueeze(0)
            pt_to_obj_t = torch.repeat_interleave(
                torch.arange(k_obj, device=dev, dtype=torch.long),
                torch.tensor(uniq_counts, device=dev, dtype=torch.long),
            )

        tri = argmin_sqdist_3d_triton(pinch_t.unsqueeze(0), all_uniq_t)
        if tri is not None:
            nn_t = tri[1].squeeze(0)
            cand_obj_t = (
                torch.div(nn_t, num_pts, rounding_mode="trunc")
                if pt_to_obj_t is None
                else pt_to_obj_t[nn_t]
            )
            return obj_clouds_t, obj_means_t, cand_obj_t

        # Safe fallback if Triton 1-NN declined
        obj_clouds_np, obj_means_np, cand_obj_np = assign_candidates_to_segmented_objects(
            obs, poses, num_obj_points=num_pts, min_obj_points=min_p, seed=seed, device=dev
        )
        return (
            torch.from_numpy(obj_clouds_np).to(dev, dtype=torch.float32),
            torch.from_numpy(obj_means_np).to(dev, dtype=torch.float32),
            torch.from_numpy(cand_obj_np).to(dev, dtype=torch.long),
        )


def _pack_and_fps_sparse(
    row_ids: torch.Tensor,
    pts_sparse: torch.Tensor,
    c_sz: int,
    budget: int,
    *,
    cnt: torch.Tensor | None = None,
    k_max: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack sparse per-candidate points (already in ascending scene order) and run batched FPS only where `cnt > budget`."""
    dev = pts_sparse.device
    if row_ids.numel() == 0 or budget <= 0:
        return pts_sparse.new_zeros((c_sz, 0, 3)), torch.zeros(
            (c_sz,), dtype=torch.long, device=dev
        )

    if cnt is None:
        cnt = torch.bincount(row_ids, minlength=c_sz)
    if k_max is None:
        k_max = int(cnt.max().item())
    if k_max == 0:
        return pts_sparse.new_zeros((c_sz, 0, 3)), cnt

    offs = torch.cumsum(cnt, dim=0) - cnt
    slots = torch.arange(row_ids.numel(), device=dev, dtype=torch.long) - offs[row_ids]
    packed = pts_sparse.new_zeros((c_sz, k_max, 3))
    pvalid = torch.zeros((c_sz, k_max), dtype=torch.bool, device=dev)
    packed[row_ids, slots] = pts_sparse
    pvalid[row_ids, slots] = True

    k_eff = min(int(budget), k_max)
    # Rows with `cnt <= budget` are already in ascending original order inside `packed[:, :k_eff]`.
    out = packed[:, :k_eff].clone()
    if k_max > int(budget):
        fps_rows = torch.nonzero(cnt > int(budget), as_tuple=False).squeeze(-1)
        if fps_rows.numel() > 0:
            p_sub = packed[fps_rows]
            v_sub = pvalid[fps_rows]
            fidx = _fps_farthest_origin_cuda(p_sub, v_sub, int(budget))
            if fidx is None:
                nf = int(p_sub.shape[0])
                neg_one = p_sub.new_tensor(-1.0)
                norm2 = torch.where(v_sub, (p_sub * p_sub).sum(dim=2), neg_one)
                seed = norm2.argmax(dim=1)
                ar = torch.arange(nf, device=dev, dtype=torch.long)
                fidx = torch.empty((nf, int(budget)), dtype=torch.long, device=dev)
                fidx[:, 0] = seed
                closest = torch.where(v_sub, p_sub.new_full((nf, k_max), float("inf")), neg_one)
                last = p_sub[ar, seed]
                for slot in range(1, int(budget)):
                    diff = p_sub - last.unsqueeze(1)
                    closest = torch.minimum(closest, (diff * diff).sum(dim=2))
                    cur = closest.argmax(dim=1)
                    fidx[:, slot] = cur
                    last = p_sub[ar, cur]
            out[fps_rows] = torch.gather(p_sub, 1, fidx.unsqueeze(-1).expand(-1, -1, 3))
    return out, cnt


def _voxel_means_torch(points: torch.Tensor, voxel_size: float = 0.005) -> torch.Tensor:
    """5 mm voxel centroid downsampling matching GtG 2.0 data preparation."""
    if points.numel() == 0 or voxel_size <= 0:
        return points
    with torch.autocast(device_type=points.device.type, enabled=False):
        pts = points.float()
        pmin = pts.min(dim=0).values
        cells = torch.floor((pts - pmin) / float(voxel_size) + 0.5).to(torch.int64)
        dims = cells.max(dim=0).values + 1
        keys = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
        uniq, inv, counts = torch.unique(keys, sorted=True, return_inverse=True, return_counts=True)
        sums = torch.zeros((uniq.numel(), 3), dtype=torch.float64, device=pts.device)
        sums.scatter_add_(0, inv.unsqueeze(1).expand(-1, 3), pts.to(torch.float64))
        return (sums / counts.to(torch.float64).unsqueeze(1)).to(torch.float32)


@torch.no_grad()
def crop_gtg2_dual_boxes_batch(
    scene_points: np.ndarray | torch.Tensor,
    poses_15d: np.ndarray | torch.Tensor,
    *,
    gripper_depth: float = 0.06,
    gripper_height: float = 0.03,
    bound_size: float = 0.03,
    max_inner: int = 70,
    max_outer: int = 70,
    voxel_size: float = 0.005,
    device: str | torch.device = "cpu",
    chunk_size: int | None = None,
    pre_voxelized: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched GtG 2.0 dual-region box crop following `Ali-Rashidi/GtG2`.

    Geometry specification (15-D geometric poses):
      - Scene cloud is downsampled to `voxel_size=5mm` voxel centroids.
      - Inner box has depth `6cm`, height `3cm`, width = candidate `width`, with front face at
        candidate `depth` and local origin at the rear face (`x in [0, 0.06]`, `|y| <= w/2`, `|z| <= 0.015`).
      - Outer boundary box expands all 6 faces by `3cm` (`[-0.03, 0.09] x [-w/2-0.03, w/2+0.03] x [-0.045, 0.045]`)
        excluding inner points (`~inside`).
      - Up to `70` inner and `70` outer points are independently sampled via deterministic FPS
        seeded at the point farthest from the local origin (`argmax ||p||_2`).
      - Node features are `5-D`: `[x, y, z, is_inner, is_outer]`. Empty crops retain one neutral
        node (`mask[:, 0] = True`) so every candidate produces a valid graph embedding.
    """
    dev = torch.device(device)
    if isinstance(poses_15d, torch.Tensor):
        if poses_15d.ndim != 2 or poses_15d.shape[1] not in (15, 17):
            raise ValueError(
                f"Expected 2-D grasp/pose array of shape (N, 17) or (N, 15), got {tuple(poses_15d.shape)}"
            )
        poses_raw = poses_15d[:, 1:16] if poses_15d.shape[1] == 17 else poses_15d
        b_total = int(poses_raw.shape[0])
        poses_t_pre: torch.Tensor | None = poses_raw.detach().to(
            device=dev, dtype=torch.float32, non_blocking=(dev.type == "cuda")
        )
        poses_np: np.ndarray | None = None
    else:
        poses_np = extract_pure_poses(poses_15d)
        b_total = len(poses_np)
        poses_t_pre = None

    cap_in = int(max_inner)
    cap_out = int(max_outer)
    total_cap = cap_in + cap_out
    if b_total == 0:
        return (
            torch.zeros((0, total_cap, 5), dtype=torch.float32, device=dev),
            torch.zeros((0, total_cap), dtype=torch.bool, device=dev),
        )

    def _empty_result() -> tuple[torch.Tensor, torch.Tensor]:
        oc = torch.zeros((b_total, total_cap, 5), dtype=torch.float32, device=dev)
        om = torch.zeros((b_total, total_cap), dtype=torch.bool, device=dev)
        if total_cap > 0:
            om[:, 0] = True
        return oc, om

    with torch.autocast(device_type=dev.type, enabled=False):
        pts = (
            scene_points.to(device=dev, dtype=torch.float32, non_blocking=(dev.type == "cuda"))
            if isinstance(scene_points, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(scene_points, dtype=np.float32)).to(
                dev, non_blocking=(dev.type == "cuda")
            )
        )
        if pts.numel() == 0:
            return _empty_result()
        if not pre_voxelized:
            pts = _voxel_means_torch(pts, voxel_size=float(voxel_size))
        if pts.shape[0] == 0:
            return _empty_result()

        if poses_t_pre is not None:
            poses_t = poses_t_pre
        else:
            assert poses_np is not None
            poses_t = torch.from_numpy(poses_np).to(dev, non_blocking=(dev.type == "cuda"))

        g_depth = float(gripper_depth)
        g_height = float(gripper_height)
        b_pad = float(bound_size)

        # Fast zero-sync 3D periodic spatial-hash Triton path (shared by GtG2 & GE-HGN;
        # eliminates host syncs on radii max, grid bounds, and per-box hit counts).
        if (
            _USE_TRITON_FPS
            and _USE_ZEROSYNC_DUAL_BOX
            and pts.is_cuda
            and total_cap > 0
            and b_total <= 2048
            and int(pts.shape[0]) <= 262144
        ):
            from genre.kernels._triton_crops import crop_gtg2_dual_boxes_zerosync_triton

            tri_zs = crop_gtg2_dual_boxes_zerosync_triton(
                pts,
                poses_t,
                gripper_depth=g_depth,
                gripper_height=g_height,
                bound_size=b_pad,
                cap_in=cap_in,
                cap_out=cap_out,
                slack=_SPHERE_PREFILTER_SLACK_M,
            )
            if tri_zs is not None:
                return tri_zs

        out_cloud, out_mask = _empty_result()
        widths = poses_t[:, 0].clamp_min(1e-4)
        fronts = poses_t[:, 2]
        rots = poses_t[:, 3:12].reshape(-1, 3, 3)
        trans = poses_t[:, 12:15]

        rears = fronts - g_depth
        half_ext = 0.5 * torch.stack(
            [
                torch.full_like(widths, g_depth),
                widths,
                torch.full_like(widths, g_height),
            ],
            dim=-1,
        )  # (B, 3) = [0.03, w/2, 0.015]
        outer_ext = half_ext + b_pad  # (B, 3) = [0.06, w/2 + 0.03, 0.045]
        center_x = 0.5 * (fronts + rears)
        centers = trans + center_x.unsqueeze(-1) * rots[:, :, 0]
        radii = torch.linalg.vector_norm(outer_ext, dim=-1) + 1e-5
        radii_safe = radii + _SPHERE_PREFILTER_SLACK_M

        # Fast spatial-grid Triton path: when voxelized cloud is already compact (`<= 65536` pts),
        # skip the `pts[union_mask]` `nonzero` sync because the 27-cell CSR scan naturally isolates
        # in-box neighbors while preserving identical ascending scene-index tie-breaking.
        if _USE_TRITON_FPS and pts.is_cuda and total_cap > 0 and int(pts.shape[0]) <= 65536:
            from genre.kernels._triton_crops import crop_gtg2_dual_boxes_triton

            tri_dual = crop_gtg2_dual_boxes_triton(
                pts,
                centers,
                rots,
                half_ext,
                outer_ext,
                radii_safe,
                cap_in=cap_in,
                cap_out=cap_out,
                shift_x=0.5 * g_depth,
            )
            if tri_dual is not None:
                return tri_dual

        lo = (centers - radii.unsqueeze(-1)).min(dim=0).values
        hi = (centers + radii.unsqueeze(-1)).max(dim=0).values
        pts = pts[((pts >= lo) & (pts <= hi)).all(dim=-1)]
        m_pts = int(pts.shape[0])
        if m_pts == 0 or total_cap == 0:
            return out_cloud, out_mask

        c_step = adaptive_chunk_size(
            m_pts, requested=chunk_size, max_pair_elements=24_000_000, max_chunk=1024
        )
        shift_x = half_ext[0, 0]  # +0.03 -> shifts rear face to x = 0.0

        if _USE_TRITON_FPS and pts.is_cuda:
            from genre.kernels._triton_crops import crop_gtg2_dual_boxes_triton

            tri_dual = crop_gtg2_dual_boxes_triton(
                pts,
                centers,
                rots,
                half_ext,
                outer_ext,
                radii_safe,
                cap_in=cap_in,
                cap_out=cap_out,
                shift_x=0.5 * g_depth,
            )
            if tri_dual is not None:
                return tri_dual

        tot_slots = torch.arange(total_cap, device=dev, dtype=torch.long).unsqueeze(0)
        trash_slot = torch.tensor(total_cap, dtype=torch.long, device=dev)

        for st in range(0, b_total, c_step):
            ed = min(b_total, st + c_step)
            c_sz = ed - st
            d = torch.cdist(centers[st:ed], pts, compute_mode="use_mm_for_euclid_dist_if_necessary")
            r_idx, c_idx = torch.nonzero(d <= radii_safe[st:ed].unsqueeze(1), as_tuple=True)
            if r_idx.numel() == 0:
                continue

            local = _transform_sparse_points(pts, rots[st:ed], centers[st:ed], r_idx, c_idx)
            abs_loc = local.abs()
            in_inner = (abs_loc <= half_ext[st:ed][r_idx]).all(dim=-1)
            in_outer = (~in_inner) & (abs_loc <= outer_ext[st:ed][r_idx]).all(dim=-1)
            local[:, 0] = local[:, 0] + shift_x

            r_in = r_idx[in_inner]
            r_out = r_idx[in_outer]
            cnt_in = (
                torch.bincount(r_in, minlength=c_sz)
                if r_in.numel() > 0
                else torch.zeros((c_sz,), dtype=torch.long, device=dev)
            )
            cnt_out = (
                torch.bincount(r_out, minlength=c_sz)
                if r_out.numel() > 0
                else torch.zeros((c_sz,), dtype=torch.long, device=dev)
            )
            k_max_in, k_max_out = torch.stack((cnt_in.max(), cnt_out.max())).tolist()

            in_pts_sel, cnt_in = _pack_and_fps_sparse(
                r_in, local[in_inner], c_sz, cap_in, cnt=cnt_in, k_max=int(k_max_in)
            )
            out_pts_sel, cnt_out = _pack_and_fps_sparse(
                r_out, local[in_outer], c_sz, cap_out, cnt=cnt_out, k_max=int(k_max_out)
            )

            n_in = cnt_in.clamp(max=cap_in)
            n_out = cnt_out.clamp(max=cap_out)
            buf = torch.zeros((c_sz, total_cap + 1, 5), dtype=torch.float32, device=dev)

            k_in = int(in_pts_sel.shape[1])
            if k_in > 0:
                in_slots = torch.arange(k_in, device=dev, dtype=torch.long).unsqueeze(0)
                in_valid = in_slots < n_in.unsqueeze(1)
                in_pos = torch.where(in_valid, in_slots, trash_slot)
                in_feat = torch.zeros((c_sz, k_in, 5), dtype=torch.float32, device=dev)
                in_feat[:, :, :3] = in_pts_sel
                in_feat[:, :, 3] = 1.0
                buf.scatter_(1, in_pos.unsqueeze(-1).expand(-1, -1, 5), in_feat)

            k_out = int(out_pts_sel.shape[1])
            if k_out > 0:
                out_slots = torch.arange(k_out, device=dev, dtype=torch.long).unsqueeze(0)
                out_valid = out_slots < n_out.unsqueeze(1)
                out_pos = torch.where(out_valid, n_in.unsqueeze(1) + out_slots, trash_slot)
                out_feat = torch.zeros((c_sz, k_out, 5), dtype=torch.float32, device=dev)
                out_feat[:, :, :3] = out_pts_sel
                out_feat[:, :, 4] = 1.0
                buf.scatter_(1, out_pos.unsqueeze(-1).expand(-1, -1, 5), out_feat)

            out_cloud[st:ed] = buf[:, :total_cap]
            n_tot = n_in + n_out
            out_mask[st:ed] = (tot_slots < n_tot.unsqueeze(1)) | (tot_slots == 0)

    return out_cloud, out_mask


@torch.no_grad()
def crop_multiscale_cylinders_batch(
    scene_points: np.ndarray | torch.Tensor,
    poses_15d: np.ndarray | torch.Tensor,
    *,
    radii: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08),
    hmin: float = -0.02,
    hmax_list: tuple[float, ...] = (0.01, 0.02, 0.03, 0.04),
    nsample: int = 64,
    voxel_size: float = 0.003,
    device: str | torch.device = "cpu",
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Vectorized Multi-Scale Cylinder Grouping (`MsCG` / `CylinderQueryAndGroup`) on CPU or CUDA.

    Aligns cylinders to each candidate's pure 15-D `(R, t)` frame (`x` = approach height in
    `[hmin, hmax]`, `y^2 + z^2 <= r^2`), normalizes local `xyz` by `r` (`normalize_xyz=True`),
    and returns `(B, num_scales, num_depths, 3, nsample)`.
    """
    dev = torch.device(device)
    poses_np = extract_pure_poses(
        poses_15d.detach().cpu().numpy() if isinstance(poses_15d, torch.Tensor) else poses_15d
    )
    b_total = len(poses_np)
    n_scales = len(radii)
    n_depths = len(hmax_list)
    k = int(nsample)
    out = torch.zeros((b_total, n_scales, n_depths, 3, k), dtype=torch.float32, device=dev)
    if b_total == 0:
        return out

    with torch.autocast(device_type=dev.type, enabled=False):
        pts = (
            scene_points.to(device=dev, dtype=torch.float32)
            if isinstance(scene_points, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(scene_points, dtype=np.float32)).to(dev)
        )
        if voxel_size > 0 and pts.numel() > 0:
            pts = voxel_downsample_torch(pts, voxel_size)
        if pts.shape[0] == 0:
            return out

        poses_t = torch.from_numpy(poses_np).to(dev)
        rots = poses_t[:, 3:12].reshape(-1, 3, 3)
        trans = poses_t[:, 12:15]

        max_r = max(float(r) for r in radii)
        max_hmax = max(float(h) for h in hmax_list)
        max_h = max(abs(float(hmin)), max(abs(float(h)) for h in hmax_list))
        env = float(np.hypot(max_r, max_h)) + 1e-4
        env_safe = env + _SPHERE_PREFILTER_SLACK_M
        lo = trans.min(dim=0).values - env
        hi = trans.max(dim=0).values + env
        pts = pts[((pts >= lo) & (pts <= hi)).all(dim=-1)]
        m_pts = int(pts.shape[0])
        if m_pts == 0:
            return out

        if pts.is_cuda:
            from genre.kernels._triton_crops import crop_multiscale_cylinders_triton

            tri_cyl = crop_multiscale_cylinders_triton(
                pts,
                trans,
                rots,
                radii=tuple(float(r) for r in radii),
                hmin=float(hmin),
                hmax_list=tuple(float(h) for h in hmax_list),
                nsample=k,
                env_safe=env_safe,
            )
            if tri_cyl is not None:
                return tri_cyl

        c_step = adaptive_chunk_size(
            m_pts, requested=chunk_size, max_pair_elements=24_000_000, max_chunk=256
        )
        slots_full = torch.arange(k, device=dev).unsqueeze(0)

        for st in range(0, b_total, c_step):
            ed = min(b_total, st + c_step)
            c_sz = ed - st
            d = torch.cdist(trans[st:ed], pts, compute_mode="donot_use_mm_for_euclid_dist")
            r_idx, c_idx = torch.nonzero(d <= env_safe, as_tuple=True)
            if r_idx.numel() == 0:
                continue

            loc = _transform_sparse_points(pts, rots[st:ed], trans[st:ed], r_idx, c_idx)
            hx = loc[:, 0]
            r2 = loc[:, 1] * loc[:, 1] + loc[:, 2] * loc[:, 2]
            in_max_cyl = (hx > float(hmin)) & (hx < max_hmax) & (r2 <= max_r * max_r)
            rr = r_idx[in_max_cyl]
            if rr.numel() == 0:
                continue

            ll = loc[in_max_cyl]
            hx_e = hx[in_max_cyl]
            r2_e = r2[in_max_cyl]

            # Pack per-candidate max-cylinder hits in ascending original scene-point order
            cnt_max = torch.bincount(rr, minlength=c_sz)
            k_max = int(cnt_max.max().item())
            offs = torch.cumsum(cnt_max, dim=0) - cnt_max
            row_slots = torch.arange(rr.numel(), device=dev, dtype=torch.long) - offs[rr]

            p_loc = ll.new_zeros((c_sz, k_max, 3))
            p_hx = hx_e.new_zeros((c_sz, k_max))
            p_r2 = r2_e.new_zeros((c_sz, k_max))
            p_val = torch.zeros((c_sz, k_max), dtype=torch.bool, device=dev)
            p_loc[rr, row_slots] = ll
            p_hx[rr, row_slots] = hx_e
            p_r2[rr, row_slots] = r2_e
            p_val[rr, row_slots] = True

            k_eff = min(k, k_max)
            clamped = slots_full.clamp(max=max(k_eff - 1, 0)).expand(c_sz, -1)
            desc_ord = torch.arange(k_max, 0, -1, device=dev, dtype=torch.int32).unsqueeze(0)

            for s_idx, rad in enumerate(radii):
                rad_f = float(rad)
                in_rad = p_val & (p_r2 <= rad_f * rad_f)
                loc_norm = p_loc / max(rad_f, 1e-6)
                for d_idx, hmax in enumerate(hmax_list):
                    mask_sd = in_rad & (p_hx < float(hmax))
                    cnt = mask_sd.sum(dim=1, keepdim=True)  # (C, 1)
                    has_any = (cnt > 0).unsqueeze(-1).to(loc_norm.dtype)  # (C, 1, 1)
                    prio = mask_sd.to(torch.int32) * desc_ord
                    top_idx = prio.topk(k_eff, dim=1, largest=True).indices  # (C, k_eff)
                    idx_base = top_idx.gather(1, clamped)
                    sel_idx = torch.where(
                        slots_full < cnt, idx_base, top_idx[:, :1].expand(c_sz, k)
                    )
                    gathered = torch.gather(loc_norm, 1, sel_idx.unsqueeze(-1).expand(-1, -1, 3))
                    out[st:ed, s_idx, d_idx] = (gathered * has_any).transpose(1, 2)

    return out
