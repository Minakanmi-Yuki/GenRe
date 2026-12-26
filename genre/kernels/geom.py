"""Shared exact FP32 Triton CUDA geometric kernels with clean pure-PyTorch CPU fallbacks.

All distance kernels evaluate exact `dx*dx + dy*dy + dz*dz` in FP32 (zero GEMM
`||a||^2 + ||b||^2 - 2 a.b` cancellation drift) and preserve deterministic
smallest-index tie-breaking via packed `(d2_ieee_bits << 32) | idx` 64-bit keys.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from genre.kernels.runtime import is_triton_disabled_by_env

_USE_TRITON: bool = True

# Non-negative FP32 +inf bits (0x7F800000) shifted left by 32 with max 31-bit index sentinel
_INF_KEY_I64: int = (0x7F800000 << 32) | 0x7FFFFFFF


def can_use_triton(tensor: torch.Tensor) -> bool:
    """Return True iff Triton CUDA fast paths are enabled and supported for `tensor`."""
    return bool(
        _USE_TRITON
        and not is_triton_disabled_by_env()
        and triton is not None
        and tensor.is_cuda
        and torch.version.hip is None
    )


if triton is not None:
    _INF_KEY_I64 = tl.constexpr((0x7F800000 << 32) | 0x7FFFFFFF)

    @triton.jit
    def _sqdist_torch_sum_order(dx, dy, dz):
        """Exact IEEE-754 `((dx*dx) + (dz*dz)) + (dy*dy)` matching PyTorch CUDA `(diff*diff).sum(-1)` bit-for-bit."""
        return tl.inline_asm_elementwise(
            asm=(
                "{"
                ".reg .f32 %t0, %t1, %t2;"
                "mul.rn.f32 %t0, $1, $1;"
                "mul.rn.f32 %t1, $2, $2;"
                "mul.rn.f32 %t2, $3, $3;"
                "add.rn.f32 %t0, %t0, %t2;"
                "add.rn.f32 $0, %t0, %t1;"
                "}"
            ),
            constraints="=f,f,f,f",
            args=[dx, dy, dz],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _cdist_sq_3d_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Exact tiled squared Euclidean distance `(B, M, 3) x (B, N, 3) -> (B, M, N)`."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)

        m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        vm = m < M
        vn = n < N

        base_a = pid_b * M * 3
        base_b = pid_b * N * 3
        ax = tl.load(a_ptr + base_a + m * 3 + 0, mask=vm, other=0.0).to(tl.float32)
        ay = tl.load(a_ptr + base_a + m * 3 + 1, mask=vm, other=0.0).to(tl.float32)
        az = tl.load(a_ptr + base_a + m * 3 + 2, mask=vm, other=0.0).to(tl.float32)

        bx = tl.load(b_ptr + base_b + n * 3 + 0, mask=vn, other=0.0).to(tl.float32)
        by = tl.load(b_ptr + base_b + n * 3 + 1, mask=vn, other=0.0).to(tl.float32)
        bz = tl.load(b_ptr + base_b + n * 3 + 2, mask=vn, other=0.0).to(tl.float32)

        dx = ax[:, None] - bx[None, :]
        dy = ay[:, None] - by[None, :]
        dz = az[:, None] - bz[None, :]
        d2 = _sqdist_torch_sum_order(dx, dy, dz)

        out_off = (pid_b * M + m[:, None]) * N + n[None, :]
        tl.store(out_ptr + out_off, d2, mask=vm[:, None] & vn[None, :])

    @triton.jit
    def _argmin_sqdist_3d_kernel(
        q_ptr,
        s_ptr,
        out_d2_ptr,
        out_idx_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Exact streaming 1-NN `(B, M, 3) x (B, N, 3)` without materializing `(B, M, N)`."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)

        m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        vm = m < M

        base_q = pid_b * M * 3
        base_s = pid_b * N * 3
        qx = tl.load(q_ptr + base_q + m * 3 + 0, mask=vm, other=0.0).to(tl.float32)
        qy = tl.load(q_ptr + base_q + m * 3 + 1, mask=vm, other=0.0).to(tl.float32)
        qz = tl.load(q_ptr + base_q + m * 3 + 2, mask=vm, other=0.0).to(tl.float32)

        best_key = tl.full((BLOCK_M,), _INF_KEY_I64, dtype=tl.int64)
        offs_n = tl.arange(0, BLOCK_N)
        for st in range(0, N, BLOCK_N):
            j = st + offs_n
            vn = j < N
            sx = tl.load(s_ptr + base_s + j * 3 + 0, mask=vn, other=0.0).to(tl.float32)
            sy = tl.load(s_ptr + base_s + j * 3 + 1, mask=vn, other=0.0).to(tl.float32)
            sz = tl.load(s_ptr + base_s + j * 3 + 2, mask=vn, other=0.0).to(tl.float32)

            dx = qx[:, None] - sx[None, :]
            dy = qy[:, None] - sy[None, :]
            dz = qz[:, None] - sz[None, :]
            d = tl.sqrt_rn(_sqdist_torch_sum_order(dx, dy, dz)) + 0.0
            d_bits = d.to(tl.int32, bitcast=True).to(tl.int64)
            key = tl.where(vn[None, :], (d_bits << 32) | j[None, :].to(tl.int64), _INF_KEY_I64)
            tile_min = tl.min(key, axis=1)
            best_key = tl.minimum(best_key, tile_min)

        best_d = (best_key >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        best_d2 = best_d * best_d
        best_idx = (best_key & 0x7FFFFFFF).to(tl.int64)
        out_off = pid_b * M + m
        tl.store(out_d2_ptr + out_off, best_d2, mask=vm)
        tl.store(out_idx_ptr + out_off, best_idx, mask=vm)

    @triton.jit
    def _knn3_3d_kernel(
        q_ptr,
        s_ptr,
        out_d2_ptr,
        out_idx_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Exact streaming 3-NN `(B, M, 3) x (B, N, 3)` in 3 scalar key registers per query."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)

        m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        vm = m < M

        base_q = pid_b * M * 3
        base_s = pid_b * N * 3
        qx = tl.load(q_ptr + base_q + m * 3 + 0, mask=vm, other=0.0).to(tl.float32)
        qy = tl.load(q_ptr + base_q + m * 3 + 1, mask=vm, other=0.0).to(tl.float32)
        qz = tl.load(q_ptr + base_q + m * 3 + 2, mask=vm, other=0.0).to(tl.float32)

        k0 = tl.full((BLOCK_M,), _INF_KEY_I64, dtype=tl.int64)
        k1 = tl.full((BLOCK_M,), _INF_KEY_I64, dtype=tl.int64)
        k2 = tl.full((BLOCK_M,), _INF_KEY_I64, dtype=tl.int64)

        offs_n = tl.arange(0, BLOCK_N)
        for st in range(0, N, BLOCK_N):
            j = st + offs_n
            vn = j < N
            sx = tl.load(s_ptr + base_s + j * 3 + 0, mask=vn, other=0.0).to(tl.float32)
            sy = tl.load(s_ptr + base_s + j * 3 + 1, mask=vn, other=0.0).to(tl.float32)
            sz = tl.load(s_ptr + base_s + j * 3 + 2, mask=vn, other=0.0).to(tl.float32)

            dx = qx[:, None] - sx[None, :]
            dy = qy[:, None] - sy[None, :]
            dz = qz[:, None] - sz[None, :]
            d = tl.sqrt_rn(_sqdist_torch_sum_order(dx, dy, dz)) + 0.0
            d_bits = d.to(tl.int32, bitcast=True).to(tl.int64)
            keys = tl.where(vn[None, :], (d_bits << 32) | j[None, :].to(tl.int64), _INF_KEY_I64)

            # Extract top-3 smallest keys from tile and insert into (k0 <= k1 <= k2)
            t0 = tl.min(keys, axis=1)
            keys1 = tl.where(keys == t0[:, None], _INF_KEY_I64, keys)
            t1 = tl.min(keys1, axis=1)
            keys2 = tl.where(keys1 == t1[:, None], _INF_KEY_I64, keys1)
            t2 = tl.min(keys2, axis=1)

            # Insert t0
            c0 = t0 < k0
            c1 = (~c0) & (t0 < k1)
            c2 = (~c0) & (~c1) & (t0 < k2)
            k2 = tl.where(c0, k1, tl.where(c1, k1, tl.where(c2, t0, k2)))
            k1 = tl.where(c0, k0, tl.where(c1, t0, k1))
            k0 = tl.where(c0, t0, k0)

            # Insert t1 (guaranteed t1 >= t0, so can only enter k1 or k2)
            c1 = t1 < k1
            c2 = (~c1) & (t1 < k2)
            k2 = tl.where(c1, k1, tl.where(c2, t1, k2))
            k1 = tl.where(c1, t1, k1)

            # Insert t2 (guaranteed t2 >= t1 >= t0, so can only enter k2)
            k2 = tl.minimum(k2, t2)

        base_out = (pid_b * M + m) * 3
        d0 = (k0 >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        d1 = (k1 >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        d2_val = (k2 >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        tl.store(out_d2_ptr + base_out + 0, d0 * d0, mask=vm)
        tl.store(out_d2_ptr + base_out + 1, d1 * d1, mask=vm)
        tl.store(out_d2_ptr + base_out + 2, d2_val * d2_val, mask=vm)
        tl.store(out_idx_ptr + base_out + 0, (k0 & 0x7FFFFFFF).to(tl.int64), mask=vm)
        tl.store(out_idx_ptr + base_out + 1, (k1 & 0x7FFFFFFF).to(tl.int64), mask=vm)
        tl.store(out_idx_ptr + base_out + 2, (k2 & 0x7FFFFFFF).to(tl.int64), mask=vm)

    @triton.jit(do_not_specialize=("M", "N"))
    def _knn_streaming_3d_kernel(
        q_ptr,
        s_ptr,
        out_d2_ptr,
        out_idx_ptr,
        M,
        N,
        K_OUT: tl.constexpr,
        K_PAD: tl.constexpr,
        APPLY_RADIUS: tl.constexpr,
        RADIUS: tl.constexpr,
    ):
        """Exact streaming top-K (`K_PAD <= 64`) per query via bitonic merge with exact tile sort-skip."""
        pid_b = tl.program_id(0)
        m = tl.program_id(1)
        if m >= M:
            return

        base_q = pid_b * M * 3 + m * 3
        base_s = pid_b * N * 3
        qx = tl.load(q_ptr + base_q + 0).to(tl.float32)
        qy = tl.load(q_ptr + base_q + 1).to(tl.float32)
        qz = tl.load(q_ptr + base_q + 2).to(tl.float32)

        best = tl.full((K_PAD,), _INF_KEY_I64, dtype=tl.int64)
        offs = tl.arange(0, K_PAD)
        best_max = _INF_KEY_I64
        first_key = _INF_KEY_I64
        for st in range(0, N, K_PAD):
            j = st + offs
            vn = j < N
            sx = tl.load(s_ptr + base_s + j * 3 + 0, mask=vn, other=0.0).to(tl.float32)
            sy = tl.load(s_ptr + base_s + j * 3 + 1, mask=vn, other=0.0).to(tl.float32)
            sz = tl.load(s_ptr + base_s + j * 3 + 2, mask=vn, other=0.0).to(tl.float32)

            dx = qx - sx
            dy = qy - sy
            dz = qz - sz
            d = tl.sqrt_rn(_sqdist_torch_sum_order(dx, dy, dz)) + 0.0
            d_bits = d.to(tl.int32, bitcast=True).to(tl.int64)
            raw_key = tl.where(vn, (d_bits << 32) | j.to(tl.int64), _INF_KEY_I64)
            if APPLY_RADIUS:
                first_key = tl.minimum(first_key, tl.min(raw_key, axis=0))
                cand = tl.where(vn & (d <= RADIUS), raw_key, _INF_KEY_I64)
            else:
                cand = raw_key
            if tl.min(cand, axis=0) < best_max:
                merged = tl.reshape(tl.join(best, cand), (2 * K_PAD,))
                merged = tl.sort(merged)
                best, _ = tl.split(tl.reshape(merged, (2, K_PAD)).trans())
                best_max = tl.min(tl.where(offs == (K_OUT - 1), best, _INF_KEY_I64), axis=0)

        d_out = (best >> 32).to(tl.int32).to(tl.float32, bitcast=True)
        idx_out = (best & 0x7FFFFFFF).to(tl.int64)

        if APPLY_RADIUS:
            # Broadcast slot-0 (exact global nearest neighbor) to replace out-of-radius or invalid slots
            first_idx = (first_key & 0x7FFFFFFF).to(tl.int64)
            valid_hit = (best != _INF_KEY_I64) & (d_out <= RADIUS)
            idx_out = tl.where(valid_hit, idx_out, first_idx)

        out_base = (pid_b * M + m) * K_OUT
        vm = offs < K_OUT
        if not APPLY_RADIUS:
            tl.store(out_d2_ptr + out_base + offs, d_out * d_out, mask=vm)
        tl.store(out_idx_ptr + out_base + offs, idx_out, mask=vm)

    @triton.jit
    def _spatial_knn_3d_kernel(
        q_ptr,
        s_pts_ptr,
        s_orig_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        out_idx_ptr,
        needs_fb_ptr,
        M,
        xmin,
        ymin,
        zmin,
        inv_cell,
        cell_size,
        gx,
        gy,
        gz,
        K_OUT: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        """Exact 27-cell uniform-grid k-NN with mathematical distance-certificate verification."""
        m = tl.program_id(0)
        if m >= M:
            return

        qx = tl.load(q_ptr + m * 3 + 0).to(tl.float32)
        qy = tl.load(q_ptr + m * 3 + 1).to(tl.float32)
        qz = tl.load(q_ptr + m * 3 + 2).to(tl.float32)

        fx = tl.floor((qx - xmin) * inv_cell).to(tl.int32)
        fy = tl.floor((qy - ymin) * inv_cell).to(tl.int32)
        fz = tl.floor((qz - zmin) * inv_cell).to(tl.int32)

        out_x = (fx < 0) | (fx >= gx)
        out_y = (fy < 0) | (fy >= gy)
        out_z = (fz < 0) | (fz >= gz)
        if out_x | out_y | out_z:
            tl.store(needs_fb_ptr + m, 1)
            return

        best = tl.full((K_PAD,), _INF_KEY_I64, dtype=tl.int64)
        offs = tl.arange(0, K_PAD)
        total_found = 0

        for dx_c in range(-1, 2):
            cx = fx + dx_c
            if cx >= 0 and cx < gx:
                for dy_c in range(-1, 2):
                    cy = fy + dy_c
                    if cy >= 0 and cy < gy:
                        cz_lo = tl.maximum(fz - 1, 0)
                        cz_hi = tl.minimum(fz + 1, gz - 1)
                        # Contiguous z-slice `[cz_lo, cz_hi]` forms a single contiguous range in CSR!
                        c_start_id = (cx * gy + cy) * gz + cz_lo
                        c_end_id = (cx * gy + cy) * gz + cz_hi
                        p_st = tl.load(cell_starts_ptr + c_start_id)
                        p_ed = tl.load(cell_ends_ptr + c_end_id)
                        cnt = p_ed - p_st
                        total_found += cnt
                        for st in range(p_st, p_ed, K_PAD):
                            p = st + offs
                            vp = p < p_ed
                            sx = tl.load(s_pts_ptr + p * 3 + 0, mask=vp, other=0.0).to(tl.float32)
                            sy = tl.load(s_pts_ptr + p * 3 + 1, mask=vp, other=0.0).to(tl.float32)
                            sz = tl.load(s_pts_ptr + p * 3 + 2, mask=vp, other=0.0).to(tl.float32)
                            orig_j = tl.load(s_orig_ptr + p, mask=vp, other=0).to(tl.int64)
                            ddx = qx - sx
                            ddy = qy - sy
                            ddz = qz - sz
                            d = tl.sqrt_rn(_sqdist_torch_sum_order(ddx, ddy, ddz)) + 0.0
                            d_bits = d.to(tl.int32, bitcast=True).to(tl.int64)
                            cand = tl.where(vp, (d_bits << 32) | orig_j, _INF_KEY_I64)
                            merged = tl.reshape(tl.join(best, cand), (2 * K_PAD,))
                            merged = tl.sort(merged)
                            best, _ = tl.split(tl.reshape(merged, (2, K_PAD)).trans())

        # Exactness certificate: minimum possible distance to ANY point outside the 3x3x3 cube
        inf_f = 1e30
        rx_lo = tl.where(fx >= 2, qx - (xmin + (fx - 1).to(tl.float32) * cell_size), inf_f)
        rx_hi = tl.where(fx <= gx - 3, (xmin + (fx + 2).to(tl.float32) * cell_size) - qx, inf_f)
        ry_lo = tl.where(fy >= 2, qy - (ymin + (fy - 1).to(tl.float32) * cell_size), inf_f)
        ry_hi = tl.where(fy <= gy - 3, (ymin + (fy + 2).to(tl.float32) * cell_size) - qy, inf_f)
        rz_lo = tl.where(fz >= 2, qz - (zmin + (fz - 1).to(tl.float32) * cell_size), inf_f)
        rz_hi = tl.where(fz <= gz - 3, (zmin + (fz + 2).to(tl.float32) * cell_size) - qz, inf_f)
        r_cert = (
            tl.minimum(
                tl.minimum(tl.minimum(rx_lo, rx_hi), tl.minimum(ry_lo, ry_hi)),
                tl.minimum(rz_lo, rz_hi),
            )
            - 1e-5
        )

        # Extract the (K_OUT - 1)-th distance in `best`
        k_last_key = tl.max(tl.where(offs == (K_OUT - 1), best, 0), axis=0)
        k_last_d = (k_last_key >> 32).to(tl.int32).to(tl.float32, bitcast=True)

        need_fb = (total_found < K_OUT) | (k_last_key == _INF_KEY_I64) | (k_last_d >= r_cert)
        if need_fb:
            tl.store(needs_fb_ptr + m, 1)
            return

        tl.store(needs_fb_ptr + m, 0)
        idx_out = (best & 0x7FFFFFFF).to(tl.int64)
        tl.store(out_idx_ptr + m * K_OUT + offs, idx_out, mask=(offs < K_OUT))

    @triton.jit
    def _spatial_radius_3d_kernel(
        q_ptr,
        s_pts_ptr,
        s_orig_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        out_idx_ptr,
        out_valid_ptr,
        needs_orphan_ptr,
        M,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        radius,
        K_OUT: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        """Exact 27-cell uniform-grid radius search returning sorted nearest `<= K_OUT` hits within `radius`."""
        m = tl.program_id(0)
        if m >= M:
            return

        qx = tl.load(q_ptr + m * 3 + 0).to(tl.float32)
        qy = tl.load(q_ptr + m * 3 + 1).to(tl.float32)
        qz = tl.load(q_ptr + m * 3 + 2).to(tl.float32)

        fx = tl.floor((qx - xmin) * inv_cell).to(tl.int32)
        fy = tl.floor((qy - ymin) * inv_cell).to(tl.int32)
        fz = tl.floor((qz - zmin) * inv_cell).to(tl.int32)

        best = tl.full((K_PAD,), _INF_KEY_I64, dtype=tl.int64)
        offs = tl.arange(0, K_PAD)

        for dx_c in range(-1, 2):
            cx = fx + dx_c
            if cx >= 0 and cx < gx:
                for dy_c in range(-1, 2):
                    cy = fy + dy_c
                    if cy >= 0 and cy < gy:
                        cz_lo = tl.maximum(fz - 1, 0)
                        cz_hi = tl.minimum(fz + 1, gz - 1)
                        if cz_lo <= cz_hi:
                            c_start_id = (cx * gy + cy) * gz + cz_lo
                            c_end_id = (cx * gy + cy) * gz + cz_hi
                            p_st = tl.load(cell_starts_ptr + c_start_id)
                            p_ed = tl.load(cell_ends_ptr + c_end_id)
                            for st in range(p_st, p_ed, K_PAD):
                                p = st + offs
                                vp = p < p_ed
                                sx = tl.load(s_pts_ptr + p * 3 + 0, mask=vp, other=0.0).to(
                                    tl.float32
                                )
                                sy = tl.load(s_pts_ptr + p * 3 + 1, mask=vp, other=0.0).to(
                                    tl.float32
                                )
                                sz = tl.load(s_pts_ptr + p * 3 + 2, mask=vp, other=0.0).to(
                                    tl.float32
                                )
                                orig_j = tl.load(s_orig_ptr + p, mask=vp, other=0).to(tl.int64)
                                ddx = qx - sx
                                ddy = qy - sy
                                ddz = qz - sz
                                d = tl.sqrt_rn(_sqdist_torch_sum_order(ddx, ddy, ddz)) + 0.0
                                in_r = vp & (d <= radius)
                                d_bits = d.to(tl.int32, bitcast=True).to(tl.int64)
                                cand = tl.where(in_r, (d_bits << 32) | orig_j, _INF_KEY_I64)
                                merged = tl.reshape(tl.join(best, cand), (2 * K_PAD,))
                                merged = tl.sort(merged)
                                best, _ = tl.split(tl.reshape(merged, (2, K_PAD)).trans())

        valid_hit = (best != _INF_KEY_I64) & (offs < K_OUT)
        has_any = tl.max(valid_hit.to(tl.int32), axis=0)
        tl.store(needs_orphan_ptr + m, tl.where(has_any > 0, 0, 1))
        idx_out = (best & 0x7FFFFFFF).to(tl.int64)
        vm = offs < K_OUT
        tl.store(out_idx_ptr + m * K_OUT + offs, idx_out, mask=vm)
        tl.store(out_valid_ptr + m * K_OUT + offs, valid_hit.to(tl.int8), mask=vm)

    @triton.jit
    def _fps_unmasked_3d_kernel(
        pts_ptr,
        out_ptr,
        n_pts,
        budget,
        BLOCK_N: tl.constexpr,
    ):
        """Single-launch bit-exact unmasked FPS over `(B, N, 3)` (`argmax ||p||_2^2`, left tie-break)."""
        b = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        valid = offs < n_pts
        base_p = b * n_pts * 3
        px = tl.load(pts_ptr + base_p + offs * 3 + 0, mask=valid, other=0.0).to(tl.float32)
        py = tl.load(pts_ptr + base_p + offs * 3 + 1, mask=valid, other=0.0).to(tl.float32)
        pz = tl.load(pts_ptr + base_p + offs * 3 + 2, mask=valid, other=0.0).to(tl.float32)

        norm2 = tl.where(valid, _sqdist_torch_sum_order(px, py, pz), -1.0)
        cur = tl.argmax(norm2, axis=0, tie_break_left=True)
        out_base = b * budget
        tl.store(out_ptr + out_base, cur.to(tl.int64))

        closest = tl.where(valid, float("inf"), -1.0)
        for slot in range(1, budget):
            lx = tl.load(pts_ptr + base_p + cur * 3 + 0).to(tl.float32)
            ly = tl.load(pts_ptr + base_p + cur * 3 + 1).to(tl.float32)
            lz = tl.load(pts_ptr + base_p + cur * 3 + 2).to(tl.float32)
            dx = px - lx
            dy = py - ly
            dz = pz - lz
            d2 = _sqdist_torch_sum_order(dx, dy, dz)
            closest = tl.where(valid, tl.minimum(closest, d2), -1.0)
            cur = tl.argmax(closest, axis=0, tie_break_left=True)
            tl.store(out_ptr + out_base + slot, cur.to(tl.int64))

    @triton.jit
    def _cdist_sq_nd_kernel(
        x_ptr,
        out_ptr,
        N,
        C,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Exact tiled FP32 self-pairwise squared Euclidean distance `(B, N, C) -> (B, N, N)`."""
        b = tl.program_id(0)
        pm = tl.program_id(1)
        pn = tl.program_id(2)
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        vm = rm < N
        vn = rn < N

        base_x = b * N * C
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, C, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            vk = rk < C
            a = tl.load(
                x_ptr + base_x + rm[:, None] * C + rk[None, :],
                mask=vm[:, None] & vk[None, :],
                other=0.0,
            ).to(tl.float32)  # (BM, BK)
            bv = tl.load(
                x_ptr + base_x + rn[:, None] * C + rk[None, :],
                mask=vn[:, None] & vk[None, :],
                other=0.0,
            ).to(tl.float32)  # (BN, BK)
            # Exact diff^2 accumulation (zero ||a||^2 + ||b||^2 - 2a.b cancellation!)
            diff = a[:, None, :] - bv[None, :, :]  # (BM, BN, BK)
            acc += tl.sum(diff * diff, axis=2)

        out_off = b * N * N + rm[:, None] * N + rn[None, :]
        tl.store(out_ptr + out_off, acc, mask=vm[:, None] & vn[None, :])

    @triton.jit
    def _cdist_sq_nd_tc_kernel(
        x_ptr,
        out_ptr,
        N,
        C,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Tensor-Core BF16/FP16 self-pairwise squared Euclidean distance `(B, N, C) -> FP32 (B, N, N)`."""
        b = tl.program_id(0).to(tl.int64)
        pm = tl.program_id(1)
        pn = tl.program_id(2)
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        vm = rm < N
        vn = rn < N
        n64 = tl.cast(N, tl.int64)
        c64 = tl.cast(C, tl.int64)

        base_x = b * n64 * c64
        dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        na = tl.zeros((BLOCK_M,), dtype=tl.float32)
        nb = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, C, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            vk = rk < C
            a = tl.load(
                x_ptr + base_x + rm[:, None].to(tl.int64) * c64 + rk[None, :].to(tl.int64),
                mask=vm[:, None] & vk[None, :],
                other=0.0,
            )
            bv = tl.load(
                x_ptr + base_x + rn[:, None].to(tl.int64) * c64 + rk[None, :].to(tl.int64),
                mask=vn[:, None] & vk[None, :],
                other=0.0,
            )
            dot = tl.dot(a, tl.trans(bv), dot)
            af = a.to(tl.float32)
            bf = bv.to(tl.float32)
            na += tl.sum(af * af, axis=1)
            nb += tl.sum(bf * bf, axis=1)

        d2 = tl.maximum(na[:, None] + nb[None, :] - 2.0 * dot, 0.0)
        d2 = tl.where(rm[:, None] == rn[None, :], 0.0, d2)
        out_off = b * n64 * n64 + rm[:, None].to(tl.int64) * n64 + rn[None, :].to(tl.int64)
        tl.store(out_ptr + out_off, d2, mask=vm[:, None] & vn[None, :])

    @triton.jit
    def _segment_max_csr_fwd_kernel(
        x_ptr,
        offsets_ptr,
        counts_ptr,
        out_ptr,
        argmax_ptr,
        C,
        BLOCK_C: tl.constexpr,
    ):
        """Exact CSR contiguous-segment max-pool forward over `(N, C)` -> `(B, C)` + `argmax`."""
        b = tl.program_id(0)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C

        st = tl.load(offsets_ptr + b)
        cnt = tl.load(counts_ptr + b)
        out_off = b.to(tl.int64) * C + c.to(tl.int64)
        if cnt <= 0:
            tl.store(out_ptr + out_off, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=vc)
            tl.store(argmax_ptr + out_off, tl.full((BLOCK_C,), -1, dtype=tl.int32), mask=vc)
            return

        best_v = tl.load(x_ptr + st.to(tl.int64) * C + c.to(tl.int64), mask=vc, other=0.0).to(
            tl.float32
        )
        best_i = tl.full((BLOCK_C,), st, dtype=tl.int32)
        ed = st + cnt
        r = st + 1
        while r < ed:
            val = tl.load(x_ptr + r.to(tl.int64) * C + c.to(tl.int64), mask=vc, other=0.0).to(
                tl.float32
            )
            better = val > best_v
            best_v = tl.where(better, val, best_v)
            best_i = tl.where(better, r, best_i)
            r += 1
        tl.store(out_ptr + out_off, best_v, mask=vc)
        tl.store(argmax_ptr + out_off, best_i, mask=vc)

    @triton.jit
    def _segment_max_csr_bwd_kernel(
        go_ptr,
        argmax_ptr,
        gx_ptr,
        C,
        BLOCK_C: tl.constexpr,
    ):
        """Collision-free CSR segment-max backward scatter into disjoint row ranges."""
        b = tl.program_id(0)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        off = b.to(tl.int64) * C + c.to(tl.int64)
        idx = tl.load(argmax_ptr + off, mask=vc, other=-1)
        valid = vc & (idx >= 0)
        gv = tl.load(go_ptr + off, mask=valid, other=0.0)
        tl.store(gx_ptr + idx.to(tl.int64) * C + c.to(tl.int64), gv, mask=valid)


def cdist_sq_3d_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    """Exact tiled squared Euclidean distance in FP32 on CUDA via Triton (`(B,M,3)x(B,N,3)` or `(M,3)x(N,3)`)."""
    if not (can_use_triton(a) and b.is_cuda):
        return None
    if a.ndim == 2 and b.ndim == 2:
        if a.shape[1] != 3 or b.shape[1] != 3 or a.shape[0] == 0 or b.shape[0] == 0:
            return None
        res = cdist_sq_3d_triton(a.unsqueeze(0), b.unsqueeze(0))
        return None if res is None else res.squeeze(0)
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != 3 or b.shape[2] != 3:
        return None
    bsz, m, _ = a.shape
    n = b.shape[1]
    if bsz == 0 or m == 0 or n == 0:
        return None

    af = a.float().contiguous()
    bf = b.float().contiguous()
    out = torch.empty((bsz, m, n), dtype=torch.float32, device=a.device)
    bm = 32
    bn = 64
    grid = (bsz, triton.cdiv(m, bm), triton.cdiv(n, bn))
    _cdist_sq_3d_kernel[grid](af, bf, out, m, n, BLOCK_M=bm, BLOCK_N=bn)
    return out


def argmin_sqdist_3d_triton(
    query: torch.Tensor, source: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Exact streaming 1-NN returning `(d2_min, idx_min)` with smallest-index tie-breaking."""
    if not (can_use_triton(query) and source.is_cuda):
        return None
    if query.ndim == 2 and source.ndim == 2:
        if (
            query.shape[1] != 3
            or source.shape[1] != 3
            or query.shape[0] == 0
            or source.shape[0] == 0
        ):
            return None
        res = argmin_sqdist_3d_triton(query.unsqueeze(0), source.unsqueeze(0))
        return None if res is None else (res[0].squeeze(0), res[1].squeeze(0))
    if query.ndim != 3 or source.ndim != 3 or query.shape[0] != source.shape[0]:
        return None
    if query.shape[2] != 3 or source.shape[2] != 3:
        return None
    bsz, m, _ = query.shape
    n = source.shape[1]
    if bsz == 0 or m == 0 or n == 0:
        return None

    qf = query.float().contiguous()
    sf = source.float().contiguous()
    out_d2 = torch.empty((bsz, m), dtype=torch.float32, device=query.device)
    out_idx = torch.empty((bsz, m), dtype=torch.long, device=query.device)
    if bsz == 1 and m >= 256 and n >= 4096:
        bm, bn, nw = 8, 128, 2
    else:
        bm, bn, nw = 32, 64, 4
    grid = (bsz, triton.cdiv(m, bm))
    _argmin_sqdist_3d_kernel[grid](
        qf, sf, out_d2, out_idx, m, n, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw
    )
    return out_d2, out_idx


def knn3_3d_triton(
    query: torch.Tensor, source: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Exact streaming 3-NN returning `(d2_top3, idx_top3)` for `three_nn_interpolate` / `knn_interpolate`."""
    if not (can_use_triton(query) and source.is_cuda):
        return None
    if query.ndim == 2 and source.ndim == 2:
        res = knn3_3d_triton(query.unsqueeze(0), source.unsqueeze(0))
        return None if res is None else (res[0].squeeze(0), res[1].squeeze(0))
    if query.ndim != 3 or source.ndim != 3 or query.shape[0] != source.shape[0]:
        return None
    if query.shape[2] != 3 or source.shape[2] != 3:
        return None
    bsz, m, _ = query.shape
    n = source.shape[1]
    if bsz == 0 or m == 0 or n < 3:
        return None

    qf = query.float().contiguous()
    sf = source.float().contiguous()
    out_d2 = torch.empty((bsz, m, 3), dtype=torch.float32, device=query.device)
    out_idx = torch.empty((bsz, m, 3), dtype=torch.long, device=query.device)
    bm = 32
    bn = 64
    grid = (bsz, triton.cdiv(m, bm))
    _knn3_3d_kernel[grid](qf, sf, out_d2, out_idx, m, n, BLOCK_M=bm, BLOCK_N=bn)
    return out_d2, out_idx


def knn_3d_streaming_triton(
    query: torch.Tensor,
    source: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Exact streaming top-K (`1 <= k <= 64`) returning `(d2_top, idx_top)` without `(B, M, N)` VRAM."""
    if not (can_use_triton(query) and source.is_cuda):
        return None
    k_i = int(k)
    if k_i == 1:
        res1 = argmin_sqdist_3d_triton(query, source)
        return None if res1 is None else (res1[0].unsqueeze(-1), res1[1].unsqueeze(-1))
    if k_i == 3 and (source.shape[-2] >= 3):
        return knn3_3d_triton(query, source)
    if k_i < 1 or k_i > 64:
        return None
    if query.ndim == 2 and source.ndim == 2:
        res = knn_3d_streaming_triton(query.unsqueeze(0), source.unsqueeze(0), k_i)
        return None if res is None else (res[0].squeeze(0), res[1].squeeze(0))
    if query.ndim != 3 or source.ndim != 3 or query.shape[0] != source.shape[0]:
        return None
    if query.shape[2] != 3 or source.shape[2] != 3:
        return None
    bsz, m, _ = query.shape
    n = source.shape[1]
    if bsz == 0 or m == 0 or n < k_i:
        return None

    k_pad = max(16, triton.next_power_of_2(k_i))
    qf = query.float().contiguous()
    sf = source.float().contiguous()
    out_d2 = torch.empty((bsz, m, k_i), dtype=torch.float32, device=query.device)
    out_idx = torch.empty((bsz, m, k_i), dtype=torch.long, device=query.device)
    _knn_streaming_3d_kernel[(bsz, m)](
        qf,
        sf,
        out_d2,
        out_idx,
        m,
        n,
        K_OUT=k_i,
        K_PAD=k_pad,
        APPLY_RADIUS=False,
        RADIUS=0.0,
        num_warps=1,
    )
    return out_d2, out_idx


def ball_query_3d_triton(
    query: torch.Tensor,
    source: torch.Tensor,
    *,
    radius: float,
    nsample: int,
) -> torch.Tensor | None:
    """Exact nearest-`nsample` ball query within `radius` matching `ball_query_and_group`."""
    if not (can_use_triton(query) and source.is_cuda):
        return None
    if query.ndim != 3 or source.ndim != 3 or query.shape[0] != source.shape[0]:
        return None
    if query.shape[2] != 3 or source.shape[2] != 3:
        return None
    bsz, m, _ = query.shape
    n = source.shape[1]
    ns = int(nsample)
    if bsz == 0 or m == 0 or n == 0 or ns < 1:
        return None

    k_eff = min(ns, n)
    if k_eff <= 64 and ns <= 64:
        k_pad = max(16, triton.next_power_of_2(ns))
        qf = query.float().contiguous()
        sf = source.float().contiguous()
        dummy_d2 = torch.empty((1,), dtype=torch.float32, device=query.device)
        out_idx = torch.empty((bsz, m, ns), dtype=torch.long, device=query.device)
        _knn_streaming_3d_kernel[(bsz, m)](
            qf,
            sf,
            dummy_d2,
            out_idx,
            m,
            n,
            K_OUT=ns,
            K_PAD=k_pad,
            APPLY_RADIUS=True,
            RADIUS=float(radius),
            num_warps=1,
        )
        return out_idx

    # For larger `nsample > 64` (e.g. REGNet `group_num=128`), use exact tiled sqdist + topk
    d2 = cdist_sq_3d_triton(query, source)
    if d2 is None:
        return None
    d2_top, idx_top = torch.topk(d2, k=k_eff, dim=-1, largest=False)
    in_ball = torch.sqrt(d2_top) <= float(radius)
    first_idx = idx_top[:, :, :1].expand_as(idx_top)
    idx = torch.where(in_ball, idx_top, first_idx)
    if k_eff < ns:
        idx = torch.cat([idx, idx[:, :, :1].expand(-1, -1, ns - k_eff)], dim=-1)
    return idx


def _build_uniform_grid_csr(
    source: torch.Tensor,
    cell_size: float,
    *,
    max_cells: int = 524_288,
) -> (
    tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float, float, int, int, int
    ]
    | None
):
    """Bin `source (N, 3)` into a dense 3D CSR grid on GPU if `gx*gy*gz <= max_cells`."""
    n = int(source.shape[0])
    if n == 0 or cell_size <= 0.0:
        return None
    sf = source.float().contiguous()
    pmin = sf.min(dim=0).values
    pmax = sf.max(dim=0).values
    bounds = torch.cat([pmin, pmax], dim=0).cpu().tolist()
    xmin, ymin, zmin, xmax, ymax, zmax = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (xmin, ymin, zmin, xmax, ymax, zmax)):
        return None

    inv_c = 1.0 / float(cell_size)
    gx = int(math.floor((xmax - xmin) * inv_c)) + 1
    gy = int(math.floor((ymax - ymin) * inv_c)) + 1
    gz = int(math.floor((zmax - zmin) * inv_c)) + 1
    if gx <= 0 or gy <= 0 or gz <= 0 or (gx * gy * gz) > max_cells:
        return None

    cx = torch.floor((sf[:, 0] - xmin) * inv_c).to(torch.int64).clamp_(0, gx - 1)
    cy = torch.floor((sf[:, 1] - ymin) * inv_c).to(torch.int64).clamp_(0, gy - 1)
    cz = torch.floor((sf[:, 2] - zmin) * inv_c).to(torch.int64).clamp_(0, gz - 1)
    flat_cell = (cx * gy + cy) * gz + cz

    order = torch.argsort(flat_cell)
    s_pts = sf[order].contiguous()
    s_orig = order.to(torch.int32).contiguous()
    n_cells = gx * gy * gz
    counts = torch.bincount(flat_cell, minlength=n_cells).to(torch.int32)
    cell_ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    cell_starts = cell_ends - counts
    return s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz


def spatial_knn_3d_triton(
    query: torch.Tensor,
    source: torch.Tensor,
    k: int,
    *,
    cell_size: float | None = None,
) -> torch.Tensor | None:
    """Provably exact 3D spatial-grid k-NN (`k <= 64`) on CUDA with automatic outlier fallback."""
    if not (can_use_triton(query) and source.is_cuda):
        return None
    if query.ndim != 2 or source.ndim != 2 or query.shape[1] != 3 or source.shape[1] != 3:
        return None
    m = int(query.shape[0])
    n = int(source.shape[0])
    k_i = int(k)
    if m == 0 or n < k_i or k_i < 1 or k_i > 64:
        return None

    # For small clouds, direct streaming k-NN is already sub-millisecond with zero grid overhead
    if n <= 2048:
        res = knn_3d_streaming_triton(query, source, k_i)
        return None if res is None else res[1]

    qf = query.float().contiguous()
    sf = source.float().contiguous()

    if cell_size is None:
        # Estimate 2D surface density cell size so 27-cell neighborhood covers ~2-4x k points
        pmin = sf.min(dim=0).values
        pmax = sf.max(dim=0).values
        spans = (pmax - pmin).clamp_min(1e-3).cpu().tolist()
        s_sorted = sorted(float(v) for v in spans)
        area_est = max(s_sorted[1] * s_sorted[2], 1e-4)
        c_est = math.sqrt((area_est / float(max(n, 1))) * float(max(k_i, 16)) * 3.5)
        cell_f = max(0.015, min(0.08, c_est))
    else:
        cell_f = float(cell_size)

    grid_pack = _build_uniform_grid_csr(sf, cell_f)
    if grid_pack is None:
        res = knn_3d_streaming_triton(qf, sf, k_i)
        return None if res is None else res[1]

    s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz = grid_pack
    k_pad = max(16, triton.next_power_of_2(k_i))
    out_idx = torch.empty((m, k_i), dtype=torch.long, device=query.device)
    needs_fb = torch.empty((m,), dtype=torch.int8, device=query.device)

    _spatial_knn_3d_kernel[(m,)](
        qf,
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        out_idx,
        needs_fb,
        m,
        xmin,
        ymin,
        zmin,
        1.0 / cell_f,
        cell_f,
        gx,
        gy,
        gz,
        K_OUT=k_i,
        K_PAD=k_pad,
        num_warps=2 if k_pad <= 32 else 4,
    )

    fb_idx = torch.nonzero(needs_fb, as_tuple=False).squeeze(-1)
    if fb_idx.numel() > 0:
        fb_res = knn_3d_streaming_triton(qf[fb_idx], sf, k_i)
        if fb_res is None:
            return None
        out_idx[fb_idx] = fb_res[1]
    return out_idx


def spatial_radius_3d_triton(
    source: torch.Tensor,
    query: torch.Tensor,
    radius: float,
    max_num_neighbors: int,
) -> torch.Tensor | None:
    """Provably exact 3D spatial-grid radius search matching `radius_pt` (`>= 1` neighbor guaranteed)."""
    if not (can_use_triton(source) and query.is_cuda):
        return None
    if source.ndim != 2 or query.ndim != 2 or source.shape[1] != 3 or query.shape[1] != 3:
        return None
    n = int(source.shape[0])
    m = int(query.shape[0])
    k_lim = min(int(max_num_neighbors), n)
    if m == 0 or k_lim == 0:
        return torch.empty((2, 0), dtype=torch.long, device=source.device)
    if k_lim > 128:
        return None

    r_f = float(radius)
    if r_f <= 0.0:
        return None
    # Slight safety margin on cell size guarantees FP32 floor boundary points remain inside 3x3x3 neighborhood
    cell_f = r_f * 1.0005
    sf = source.float().contiguous()
    qf = query.float().contiguous()

    grid_pack = _build_uniform_grid_csr(sf, cell_f)
    if grid_pack is None:
        return None

    s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz = grid_pack
    k_pad = max(16, triton.next_power_of_2(k_lim))
    out_idx = torch.empty((m, k_lim), dtype=torch.long, device=source.device)
    out_valid = torch.empty((m, k_lim), dtype=torch.int8, device=source.device)
    needs_orphan = torch.empty((m,), dtype=torch.int8, device=source.device)

    _spatial_radius_3d_kernel[(m,)](
        qf,
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        out_idx,
        out_valid,
        needs_orphan,
        m,
        xmin,
        ymin,
        zmin,
        1.0 / cell_f,
        gx,
        gy,
        gz,
        r_f,
        K_OUT=k_lim,
        K_PAD=k_pad,
        num_warps=2 if k_pad <= 32 else 4,
    )

    orphan_idx = torch.nonzero(needs_orphan, as_tuple=False).squeeze(-1)
    if orphan_idx.numel() > 0:
        nearest = argmin_sqdist_3d_triton(qf[orphan_idx], sf)
        if nearest is None:
            return None
        out_idx[orphan_idx, 0] = nearest[1]
        out_valid[orphan_idx, 0] = 1

    valid_mask = out_valid.bool()
    q_ids = (
        torch.arange(m, device=source.device, dtype=torch.long)
        .unsqueeze(1)
        .expand(m, k_lim)[valid_mask]
    )
    nb_ids = out_idx[valid_mask]
    return torch.stack([q_ids, nb_ids], dim=0)


def fps_unmasked_3d_triton(points: torch.Tensor, budget: int) -> torch.Tensor | None:
    """Single-launch bit-exact Triton FPS for `fps_batched_torch` (`N <= 4096`)."""
    if not can_use_triton(points):
        return None
    if points.ndim != 3 or points.shape[2] != 3:
        return None
    bsz, n, _ = points.shape
    b_i = int(budget)
    if bsz == 0 or n == 0 or b_i <= 0 or n <= b_i or n > 4096:
        return None

    pts = points.float().contiguous()
    out = torch.empty((bsz, b_i), dtype=torch.long, device=pts.device)
    block_n = triton.next_power_of_2(max(32, n))
    num_warps = 4 if block_n <= 1024 else 8
    _fps_unmasked_3d_kernel[(bsz,)](pts, out, n, b_i, BLOCK_N=block_n, num_warps=num_warps)
    return out


def cdist_sq_nd_triton(x: torch.Tensor) -> torch.Tensor | None:
    """Tiled self-pairwise squared L2 distance `(B, N, C) -> FP32 (B, N, N)` (TC for BF16/FP16, exact FP32 otherwise)."""
    if not can_use_triton(x) or x.ndim != 3:
        return None
    bsz, n, c_dim = x.shape
    if bsz == 0 or n == 0 or c_dim == 0:
        return None
    out = torch.empty((bsz, n, n), dtype=torch.float32, device=x.device)
    if x.dtype in (torch.bfloat16, torch.float16) and c_dim >= 16:
        # Mean-center each point set in FP32 before BF16/FP16 TC distance (`na + nb - 2*dot` is translation-invariant).
        xf = x.float()
        xc = (xf - xf.mean(dim=1, keepdim=True)).to(x.dtype).contiguous()
        bm, bn, bk = 32, 32, 32
        grid = (bsz, triton.cdiv(n, bm), triton.cdiv(n, bn))
        _cdist_sq_nd_tc_kernel[grid](
            xc, out, n, c_dim, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4
        )
        return out
    xf = x.float().contiguous()
    bm, bn, bk = 16, 16, 16
    grid = (bsz, triton.cdiv(n, bm), triton.cdiv(n, bn))
    _cdist_sq_nd_kernel[grid](xf, out, n, c_dim, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4)
    return out


class _SegmentMaxCSRFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, offsets: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        offs_i32 = offsets.to(torch.int32).contiguous()
        cnts_i32 = counts.to(torch.int32).contiguous()
        n_rows, c_dim = int(xc.shape[0]), int(xc.shape[1])
        b_sz = int(offs_i32.shape[0])
        out = torch.empty((b_sz, c_dim), dtype=xc.dtype, device=xc.device)
        argmax = torch.empty((b_sz, c_dim), dtype=torch.int32, device=xc.device)
        if b_sz > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            grid = (b_sz, triton.cdiv(c_dim, block_c))
            _segment_max_csr_fwd_kernel[grid](
                xc,
                offs_i32,
                cnts_i32,
                out,
                argmax,
                c_dim,
                BLOCK_C=block_c,
                num_warps=4,
            )
        ctx.save_for_backward(argmax)
        ctx.n_rows = n_rows
        ctx.c_dim = c_dim
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (argmax,) = ctx.saved_tensors
        go = grad_output.contiguous()
        b_sz, c_dim = int(go.shape[0]), int(ctx.c_dim)
        gx = torch.zeros((ctx.n_rows, c_dim), dtype=go.dtype, device=go.device)
        if b_sz > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            grid = (b_sz, triton.cdiv(c_dim, block_c))
            _segment_max_csr_bwd_kernel[grid](
                go,
                argmax,
                gx,
                c_dim,
                BLOCK_C=block_c,
                num_warps=4,
            )
        return gx, None, None


def segment_max_csr_triton(
    x: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor | None:
    """Zero-allocation CSR segment max-pool (`(N, C) -> (B, C)`) for sorted contiguous segment batches."""
    if not can_use_triton(x) or x.ndim != 2:
        return None
    if int(x.shape[0]) >= 0x7FFFFFFF:
        return None
    return _SegmentMaxCSRFn.apply(x, offsets, counts)


from genre.kernels.obs_ops import (  # noqa: E402, F401
    _DEPTH_MAX_M,
    _DEPTH_MIN_M,
    _get_gpu_ray_vectors,
    _integer_depth_bounds,
    _normalized_ray_grid,
    _normalized_ray_vectors,
    _valid_depth_mask,
    backproject_depth,
    estimate_normals_pca_torch,
    voxel_downsample_torch,
)
