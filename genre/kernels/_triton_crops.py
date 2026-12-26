"""Fused Triton CUDA spatial-grid crop & rasterization kernels for GPD, PointNetGPD, and MSCQ-OpNet.

All kernels preserve exact mathematical, geometric, and tie-breaking equivalence with the pure-PyTorch
reference paths in `genre/data/crop_ops.py`, returning `None` cleanly whenever Triton or CUDA is
unavailable so CPU and reference fallbacks stay 100% intact.
"""

from __future__ import annotations

import torch

from genre.kernels.geom import _build_uniform_grid_csr, _sqdist_torch_sum_order, can_use_triton

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_USE_TRITON_CROPS: bool = True


def can_use_triton_crops(tensor: torch.Tensor) -> bool:
    return bool(_USE_TRITON_CROPS and can_use_triton(tensor))


if triton is not None:
    _SENTINEL_I32 = tl.constexpr(0x7FFFFFFF)

    @triton.jit
    def _matvec3_col_order(rx, ry, rz, c0, c1, c2):
        """Exact IEEE-754 `((rx*c0) + (ry*c1)) + (rz*c2)` matching `(rel.unsqueeze(2) * R).sum(dim=1)`."""
        return tl.inline_asm_elementwise(
            asm=(
                "{"
                ".reg .f32 %t0, %t1, %t2;"
                "mul.rn.f32 %t0, $1, $4;"
                "mul.rn.f32 %t1, $2, $5;"
                "mul.rn.f32 %t2, $3, $6;"
                "add.rn.f32 %t0, %t0, %t1;"
                "add.rn.f32 $0, %t0, %t2;"
                "}"
            ),
            constraints="=f,f,f,f,f,f,f",
            args=[rx, ry, rz, c0, c1, c2],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _gpd_mark_active_grid_kernel(
        centers_ptr,
        trans_ptr,
        rots_ptr,
        widths_ptr,
        heights_ptr,
        x_span_ptr,
        s_pts_ptr,
        s_orig_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        active_ptr,
        rear_x,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P: tl.constexpr,
    ):
        """Mark original scene points falling inside candidate `c`'s closing box via 27-cell CSR scan."""
        c = tl.program_id(0)
        cx_w = tl.load(centers_ptr + c * 3 + 0)
        cy_w = tl.load(centers_ptr + c * 3 + 1)
        cz_w = tl.load(centers_ptr + c * 3 + 2)

        tx = tl.load(trans_ptr + c * 3 + 0)
        ty = tl.load(trans_ptr + c * 3 + 1)
        tz = tl.load(trans_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        w_c = tl.load(widths_ptr + c)
        h_c = tl.load(heights_ptr + c)
        xs_c = tl.load(x_span_ptr + c)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx_w - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy_w - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz_w - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        offs = tl.arange(0, BLOCK_P)
        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - tx
                                    ry = py - ty
                                    rz = pz - tz
                                    lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                    ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                    lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                    ux = tl.div_rn(lx - rear_x, xs_c)
                                    uy = tl.div_rn(ly, w_c) + 0.5
                                    uz = tl.div_rn(lz, h_c) + 0.5
                                    in_b = (
                                        v
                                        & (ux >= 0.0)
                                        & (ux <= 1.0)
                                        & (uy >= 0.0)
                                        & (uy <= 1.0)
                                        & (uz >= 0.0)
                                        & (uz <= 1.0)
                                    )
                                    orig = tl.load(s_orig_ptr + idx, mask=in_b, other=0)
                                    tl.store(active_ptr + orig, 1, mask=in_b)
                                    p += BLOCK_P

    @triton.jit
    def _gpd_zbuf_grid_kernel(
        centers_ptr,
        trans_ptr,
        rots_ptr,
        widths_ptr,
        heights_ptr,
        x_span_ptr,
        s_pts_ptr,
        s_orig_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        zbuf_ptr,
        rear_x,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        G: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Build exact 3-view max-height z-buffer packed as `(h_bits << 32) | orig_idx` per candidate."""
        c = tl.program_id(0)
        cx_w = tl.load(centers_ptr + c * 3 + 0)
        cy_w = tl.load(centers_ptr + c * 3 + 1)
        cz_w = tl.load(centers_ptr + c * 3 + 2)

        tx = tl.load(trans_ptr + c * 3 + 0)
        ty = tl.load(trans_ptr + c * 3 + 1)
        tz = tl.load(trans_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        w_c = tl.load(widths_ptr + c)
        h_c = tl.load(heights_ptr + c)
        xs_c = tl.load(x_span_ptr + c)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx_w - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy_w - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz_w - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        n_pix = G * G
        zbase0 = c * (3 * n_pix)
        zbase1 = zbase0 + n_pix
        zbase2 = zbase1 + n_pix
        g_m1_f = float(G - 1)
        offs = tl.arange(0, BLOCK_P)

        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - tx
                                    ry = py - ty
                                    rz = pz - tz
                                    lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                    ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                    lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                    ux = tl.div_rn(lx - rear_x, xs_c)
                                    uy = tl.div_rn(ly, w_c) + 0.5
                                    uz = tl.div_rn(lz, h_c) + 0.5
                                    in_b = (
                                        v
                                        & (ux >= 0.0)
                                        & (ux <= 1.0)
                                        & (uy >= 0.0)
                                        & (uy <= 1.0)
                                        & (uz >= 0.0)
                                        & (uz <= 1.0)
                                    )
                                    orig = tl.load(s_orig_ptr + idx, mask=in_b, other=0).to(
                                        tl.int64
                                    )
                                    # Exact truncation `(u * (G-1)).long().clamp(0, G-1)` (u >= 0 -> floor == trunc)
                                    ix_p = tl.minimum(
                                        tl.maximum((ux * g_m1_f).to(tl.int32), 0), G - 1
                                    )
                                    iy_p = tl.minimum(
                                        tl.maximum((uy * g_m1_f).to(tl.int32), 0), G - 1
                                    )
                                    iz_p = tl.minimum(
                                        tl.maximum((uz * g_m1_f).to(tl.int32), 0), G - 1
                                    )

                                    h0 = 1.0 - uz
                                    h1 = 1.0 - ux
                                    h2 = 1.0 - uy
                                    k0 = (h0.to(tl.int32, bitcast=True).to(tl.int64) << 32) | orig
                                    k1 = (h1.to(tl.int32, bitcast=True).to(tl.int64) << 32) | orig
                                    k2 = (h2.to(tl.int32, bitcast=True).to(tl.int64) << 32) | orig

                                    tl.atomic_max(
                                        zbuf_ptr + zbase0 + ix_p * G + iy_p, k0, mask=in_b
                                    )
                                    tl.atomic_max(
                                        zbuf_ptr + zbase1 + iy_p * G + iz_p, k1, mask=in_b
                                    )
                                    tl.atomic_max(
                                        zbuf_ptr + zbase2 + iz_p * G + ix_p, k2, mask=in_b
                                    )
                                    p += BLOCK_P

    @triton.jit
    def _gpd_unpack_zbuf_kernel(
        zbuf_ptr,
        rots_ptr,
        normals_ptr,
        images_ptr,
        n_pix,
        BLOCK_PIX: tl.constexpr,
    ):
        """Unpack packed 3-view z-buffer into `(B, 15, G*G)` with rotated camera normals."""
        c = tl.program_id(0)
        v_idx = tl.program_id(1)
        pix = tl.program_id(2) * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        vp = pix < n_pix

        z_off = (c * 3 + v_idx) * n_pix + pix
        key = tl.load(zbuf_ptr + z_off, mask=vp, other=-1)
        valid = vp & (key >= 0)

        h_bits = ((key >> 32) & 0xFFFFFFFF).to(tl.int32)
        h_val = tl.where(valid, h_bits.to(tl.float32, bitcast=True), 0.0)
        orig = tl.where(valid, (key & 0xFFFFFFFF).to(tl.int32), 0)

        nx = tl.load(normals_ptr + orig * 3 + 0, mask=valid, other=0.0)
        ny = tl.load(normals_ptr + orig * 3 + 1, mask=valid, other=0.0)
        nz = tl.load(normals_ptr + orig * 3 + 2, mask=valid, other=0.0)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        rnx = tl.where(valid, _matvec3_col_order(nx, ny, nz, r00, r10, r20), 0.0)
        rny = tl.where(valid, _matvec3_col_order(nx, ny, nz, r01, r11, r21), 0.0)
        rnz = tl.where(valid, _matvec3_col_order(nx, ny, nz, r02, r12, r22), 0.0)
        occ = tl.where(valid, 1.0, 0.0)

        img_base = (c * 15 + v_idx * 5) * n_pix + pix
        tl.store(images_ptr + img_base + 0 * n_pix, h_val, mask=vp)
        tl.store(images_ptr + img_base + 1 * n_pix, rnx, mask=vp)
        tl.store(images_ptr + img_base + 2 * n_pix, rny, mask=vp)
        tl.store(images_ptr + img_base + 3 * n_pix, rnz, mask=vp)
        tl.store(images_ptr + img_base + 4 * n_pix, occ, mask=vp)

    @triton.jit(do_not_specialize=("gx", "gy", "gz", "n_depths"))
    def _mscq_cylinders_grid_kernel(
        trans_ptr,
        rots_ptr,
        radii_ptr,
        hmax_ptr,
        pts_raw_ptr,
        s_pts_ptr,
        s_orig_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        out_ptr,
        hmin,
        n_depths,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        K_OUT: tl.constexpr,
        K_PAD: tl.constexpr,
    ):
        """Exact multi-scale cylinder grouping selecting the first `K_OUT` ascending scene-index hits."""
        c = tl.program_id(0)
        sd = tl.program_id(1)
        s_idx = sd // n_depths
        d_idx = sd - s_idx * n_depths

        rad = tl.load(radii_ptr + s_idx)
        rad2 = rad * rad
        inv_rad = tl.div_rn(1.0, tl.maximum(rad, 1e-6))
        hmax = tl.load(hmax_ptr + d_idx)

        tx = tl.load(trans_ptr + c * 3 + 0)
        ty = tl.load(trans_ptr + c * 3 + 1)
        tz = tl.load(trans_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        ix0 = tl.minimum(tl.maximum(tl.floor((tx - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((ty - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((tz - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        offs = tl.arange(0, K_PAD)
        best = tl.full([K_PAD], _SENTINEL_I32, dtype=tl.int32)

        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - tx
                                    ry = py - ty
                                    rz = pz - tz
                                    lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                    ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                    lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                    r2 = ly * ly + lz * lz
                                    in_c = v & (lx > hmin) & (lx < hmax) & (r2 <= rad2)
                                    if tl.sum(in_c.to(tl.int32), axis=0) > 0:
                                        orig = tl.load(
                                            s_orig_ptr + idx, mask=in_c, other=_SENTINEL_I32
                                        )
                                        cand = tl.where(in_c, orig, _SENTINEL_I32)
                                        merged = tl.sort(
                                            tl.reshape(tl.join(best, cand), [2 * K_PAD])
                                        )
                                        best, _ = tl.split(
                                            tl.reshape(merged, [2, K_PAD]).trans(1, 0)
                                        )
                                    p += K_PAD

        first_hit = tl.min(best, axis=0)
        has_any = first_hit < _SENTINEL_I32
        win_idx = tl.where(best < _SENTINEL_I32, best, first_hit)
        vmask = offs < K_OUT
        load_mask = vmask & has_any

        wx = tl.load(pts_raw_ptr + win_idx * 3 + 0, mask=load_mask, other=0.0)
        wy = tl.load(pts_raw_ptr + win_idx * 3 + 1, mask=load_mask, other=0.0)
        wz = tl.load(pts_raw_ptr + win_idx * 3 + 2, mask=load_mask, other=0.0)
        rx = wx - tx
        ry = wy - ty
        rz = wz - tz
        lx = tl.where(has_any, _matvec3_col_order(rx, ry, rz, r00, r10, r20) * inv_rad, 0.0)
        ly = tl.where(has_any, _matvec3_col_order(rx, ry, rz, r01, r11, r21) * inv_rad, 0.0)
        lz = tl.where(has_any, _matvec3_col_order(rx, ry, rz, r02, r12, r22) * inv_rad, 0.0)

        out_base = (c * (tl.num_programs(1)) + sd) * (3 * K_OUT) + offs
        tl.store(out_ptr + out_base + 0 * K_OUT, lx, mask=vmask)
        tl.store(out_ptr + out_base + 1 * K_OUT, ly, mask=vmask)
        tl.store(out_ptr + out_base + 2 * K_OUT, lz, mask=vmask)

    @triton.jit(do_not_specialize=("gx", "gy", "gz"))
    def _box_count_grid_kernel(
        centers_ptr,
        trans_ptr,
        rots_ptr,
        widths_ptr,
        heights_ptr,
        depths_ptr,
        s_pts_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        counts_ptr,
        rear_x,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P: tl.constexpr,
    ):
        """Count exact in-box points per candidate via 27-cell CSR grid scan."""
        c = tl.program_id(0)
        cx_w = tl.load(centers_ptr + c * 3 + 0)
        cy_w = tl.load(centers_ptr + c * 3 + 1)
        cz_w = tl.load(centers_ptr + c * 3 + 2)

        tx = tl.load(trans_ptr + c * 3 + 0)
        ty = tl.load(trans_ptr + c * 3 + 1)
        tz = tl.load(trans_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        hw = 0.5 * tl.load(widths_ptr + c)
        hh = 0.5 * tl.load(heights_ptr + c)
        dc = tl.load(depths_ptr + c)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx_w - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy_w - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz_w - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        offs = tl.arange(0, BLOCK_P)
        total = 0
        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - tx
                                    ry = py - ty
                                    rz = pz - tz
                                    lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                    ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                    lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                    in_b = (
                                        v
                                        & (lx >= rear_x)
                                        & (lx <= dc)
                                        & (tl.abs(ly) <= hw)
                                        & (tl.abs(lz) <= hh)
                                    )
                                    total += tl.sum(in_b.to(tl.int32), axis=0)
                                    p += BLOCK_P
        tl.store(counts_ptr + c, total)

    @triton.jit(do_not_specialize=("k_max", "gx", "gy", "gz"))
    def _box_fill_grid_kernel(
        centers_ptr,
        trans_ptr,
        rots_ptr,
        widths_ptr,
        heights_ptr,
        depths_ptr,
        s_pts_ptr,
        s_orig_ptr,
        s_rand_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        packed_loc_ptr,
        packed_key_ptr,
        k_max,
        rear_x,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P: tl.constexpr,
    ):
        """Fill compact `(B, k_max, 3)` local coords & tie-exact `int64` priority keys per candidate."""
        c = tl.program_id(0)
        cx_w = tl.load(centers_ptr + c * 3 + 0)
        cy_w = tl.load(centers_ptr + c * 3 + 1)
        cz_w = tl.load(centers_ptr + c * 3 + 2)

        tx = tl.load(trans_ptr + c * 3 + 0)
        ty = tl.load(trans_ptr + c * 3 + 1)
        tz = tl.load(trans_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        hw = 0.5 * tl.load(widths_ptr + c)
        hh = 0.5 * tl.load(heights_ptr + c)
        dc = tl.load(depths_ptr + c)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx_w - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy_w - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz_w - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        offs = tl.arange(0, BLOCK_P)
        row_base = c * k_max
        cursor = 0
        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - tx
                                    ry = py - ty
                                    rz = pz - tz
                                    lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                    ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                    lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                    in_b = (
                                        v
                                        & (lx >= rear_x)
                                        & (lx <= dc)
                                        & (tl.abs(ly) <= hw)
                                        & (tl.abs(lz) <= hh)
                                    )
                                    in_i = in_b.to(tl.int32)
                                    n_hit = tl.sum(in_i, axis=0)
                                    if n_hit > 0:
                                        # Exclusive prefix sum gives exact compact slot for every hit in this tile
                                        slot_off = tl.cumsum(in_i, axis=0) - in_i
                                        out_slot = row_base + cursor + slot_off
                                        prio_f = tl.load(s_rand_ptr + idx, mask=in_b, other=0.0)
                                        orig = tl.load(s_orig_ptr + idx, mask=in_b, other=0).to(
                                            tl.int64
                                        )
                                        # Higher `pt_rand` wins; on exact tie, smaller `orig_idx` wins
                                        key = (
                                            prio_f.to(tl.int32, bitcast=True).to(tl.int64) << 32
                                        ) | (0x7FFFFFFF - orig)
                                        tl.store(packed_loc_ptr + out_slot * 3 + 0, lx, mask=in_b)
                                        tl.store(packed_loc_ptr + out_slot * 3 + 1, ly, mask=in_b)
                                        tl.store(packed_loc_ptr + out_slot * 3 + 2, lz, mask=in_b)
                                        tl.store(packed_key_ptr + out_slot, key, mask=in_b)
                                        cursor += n_hit
                                    p += BLOCK_P

    @triton.jit
    def _sphere_shell_count_grid_kernel(
        centers_ptr,
        s_pts_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        counts_ptr,
        r2,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P: tl.constexpr,
    ):
        """Count exact in-sphere points per candidate via 27-cell CSR grid scan."""
        c = tl.program_id(0)
        cx_w = tl.load(centers_ptr + c * 3 + 0)
        cy_w = tl.load(centers_ptr + c * 3 + 1)
        cz_w = tl.load(centers_ptr + c * 3 + 2)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx_w - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy_w - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz_w - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        offs = tl.arange(0, BLOCK_P)
        total = 0
        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - cx_w
                                    ry = py - cy_w
                                    rz = pz - cz_w
                                    d2 = _matvec3_col_order(rx, ry, rz, rx, ry, rz)
                                    in_s = v & (d2 <= r2)
                                    total += tl.sum(in_s.to(tl.int32), axis=0)
                                    p += BLOCK_P
        tl.store(counts_ptr + c, total)

    @triton.jit
    def _sphere_shell_fill_grid_kernel(
        centers_ptr,
        rots_ptr,
        s_pts_ptr,
        s_orig_ptr,
        s_rand_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        packed_loc_ptr,
        packed_key_ptr,
        k_max,
        r2,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P: tl.constexpr,
    ):
        """Fill compact `(B, k_max, 3)` rotated local sphere coords & tie-exact `int64` priority keys."""
        c = tl.program_id(0)
        cx_w = tl.load(centers_ptr + c * 3 + 0)
        cy_w = tl.load(centers_ptr + c * 3 + 1)
        cz_w = tl.load(centers_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx_w - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy_w - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz_w - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        offs = tl.arange(0, BLOCK_P)
        row_base = c * k_max
        cursor = 0
        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - cx_w
                                    ry = py - cy_w
                                    rz = pz - cz_w
                                    d2 = _matvec3_col_order(rx, ry, rz, rx, ry, rz)
                                    in_s = v & (d2 <= r2)
                                    in_i = in_s.to(tl.int32)
                                    n_hit = tl.sum(in_i, axis=0)
                                    if n_hit > 0:
                                        slot_off = tl.cumsum(in_i, axis=0) - in_i
                                        out_slot = row_base + cursor + slot_off
                                        lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                        ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                        lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                        prio_f = tl.load(s_rand_ptr + idx, mask=in_s, other=0.0)
                                        orig = tl.load(s_orig_ptr + idx, mask=in_s, other=0).to(
                                            tl.int64
                                        )
                                        key = (
                                            prio_f.to(tl.int32, bitcast=True).to(tl.int64) << 32
                                        ) | (0x7FFFFFFF - orig)
                                        tl.store(packed_loc_ptr + out_slot * 3 + 0, lx, mask=in_s)
                                        tl.store(packed_loc_ptr + out_slot * 3 + 1, ly, mask=in_s)
                                        tl.store(packed_loc_ptr + out_slot * 3 + 2, lz, mask=in_s)
                                        tl.store(packed_key_ptr + out_slot, key, mask=in_s)
                                        cursor += n_hit
                                    p += BLOCK_P

    @triton.jit(do_not_specialize=("gx", "gy", "gz"))
    def _dual_box_count_grid_kernel(
        centers_ptr,
        rots_ptr,
        half_ext_ptr,
        outer_ext_ptr,
        s_pts_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        cnt_in_ptr,
        cnt_out_ptr,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P: tl.constexpr,
    ):
        """Count exact inner and outer dual-box hits per candidate via 27-cell CSR grid scan."""
        c = tl.program_id(0)
        cx = tl.load(centers_ptr + c * 3 + 0)
        cy = tl.load(centers_ptr + c * 3 + 1)
        cz = tl.load(centers_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        hx = tl.load(half_ext_ptr + c * 3 + 0)
        hy = tl.load(half_ext_ptr + c * 3 + 1)
        hz = tl.load(half_ext_ptr + c * 3 + 2)
        ox = tl.load(outer_ext_ptr + c * 3 + 0)
        oy = tl.load(outer_ext_ptr + c * 3 + 1)
        oz = tl.load(outer_ext_ptr + c * 3 + 2)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        offs = tl.arange(0, BLOCK_P)
        tot_in = 0
        tot_out = 0
        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - cx
                                    ry = py - cy
                                    rz = pz - cz
                                    lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                    ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                    lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                    ax = tl.abs(lx)
                                    ay = tl.abs(ly)
                                    az = tl.abs(lz)
                                    in_i = v & (ax <= hx) & (ay <= hy) & (az <= hz)
                                    in_o = v & (~in_i) & (ax <= ox) & (ay <= oy) & (az <= oz)
                                    tot_in += tl.sum(in_i.to(tl.int32), axis=0)
                                    tot_out += tl.sum(in_o.to(tl.int32), axis=0)
                                    p += BLOCK_P
        tl.store(cnt_in_ptr + c, tot_in)
        tl.store(cnt_out_ptr + c, tot_out)

    @triton.jit(do_not_specialize=("gx", "gy", "gz"))
    def _dual_box_fill_csr_kernel(
        centers_ptr,
        rots_ptr,
        half_ext_ptr,
        outer_ext_ptr,
        s_pts_ptr,
        s_orig_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        offs_in_ptr,
        offs_out_ptr,
        in_x_ptr,
        in_y_ptr,
        in_z_ptr,
        in_orig_ptr,
        out_x_ptr,
        out_y_ptr,
        out_z_ptr,
        out_orig_ptr,
        shift_x,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P: tl.constexpr,
        STORE_IN: tl.constexpr,
        STORE_OUT: tl.constexpr,
    ):
        """Compact SoA CSR fill of inner & outer dual-box hits with exact local coordinates & scene indices."""
        c = tl.program_id(0)
        cx = tl.load(centers_ptr + c * 3 + 0)
        cy = tl.load(centers_ptr + c * 3 + 1)
        cz = tl.load(centers_ptr + c * 3 + 2)

        rbase = c * 9
        r00 = tl.load(rots_ptr + rbase + 0)
        r01 = tl.load(rots_ptr + rbase + 1)
        r02 = tl.load(rots_ptr + rbase + 2)
        r10 = tl.load(rots_ptr + rbase + 3)
        r11 = tl.load(rots_ptr + rbase + 4)
        r12 = tl.load(rots_ptr + rbase + 5)
        r20 = tl.load(rots_ptr + rbase + 6)
        r21 = tl.load(rots_ptr + rbase + 7)
        r22 = tl.load(rots_ptr + rbase + 8)

        hx = tl.load(half_ext_ptr + c * 3 + 0)
        hy = tl.load(half_ext_ptr + c * 3 + 1)
        hz = tl.load(half_ext_ptr + c * 3 + 2)
        ox = tl.load(outer_ext_ptr + c * 3 + 0)
        oy = tl.load(outer_ext_ptr + c * 3 + 1)
        oz = tl.load(outer_ext_ptr + c * 3 + 2)

        ix0 = tl.minimum(tl.maximum(tl.floor((cx - xmin) * inv_cell).to(tl.int32), 0), gx - 1)
        iy0 = tl.minimum(tl.maximum(tl.floor((cy - ymin) * inv_cell).to(tl.int32), 0), gy - 1)
        iz0 = tl.minimum(tl.maximum(tl.floor((cz - zmin) * inv_cell).to(tl.int32), 0), gz - 1)

        base_in = tl.load(offs_in_ptr + c).to(tl.int64)
        base_out = tl.load(offs_out_ptr + c).to(tl.int64)
        cur_in = tl.cast(0, tl.int64)
        cur_out = tl.cast(0, tl.int64)
        offs = tl.arange(0, BLOCK_P)

        for dx_i in range(-1, 2):
            nx_i = ix0 + dx_i
            if (nx_i >= 0) & (nx_i < gx):
                for dy_i in range(-1, 2):
                    ny_i = iy0 + dy_i
                    if (ny_i >= 0) & (ny_i < gy):
                        for dz_i in range(-1, 2):
                            nz_i = iz0 + dz_i
                            if (nz_i >= 0) & (nz_i < gz):
                                cid = (nx_i * gy + ny_i) * gz + nz_i
                                st = tl.load(cell_starts_ptr + cid)
                                ed = tl.load(cell_ends_ptr + cid)
                                p = st
                                while p < ed:
                                    idx = p + offs
                                    v = idx < ed
                                    px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0)
                                    py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0)
                                    pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0)
                                    rx = px - cx
                                    ry = py - cy
                                    rz = pz - cz
                                    lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                                    ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                                    lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                                    ax = tl.abs(lx)
                                    ay = tl.abs(ly)
                                    az = tl.abs(lz)
                                    in_i = v & (ax <= hx) & (ay <= hy) & (az <= hz)
                                    in_o = v & (~in_i) & (ax <= ox) & (ay <= oy) & (az <= oz)
                                    in_i32 = in_i.to(tl.int32)
                                    in_o32 = in_o.to(tl.int32)
                                    n_in = tl.sum(in_i32, axis=0)
                                    n_out = tl.sum(in_o32, axis=0)
                                    if (n_in > 0) | (n_out > 0):
                                        lx_s = lx + shift_x
                                        orig = tl.load(
                                            s_orig_ptr + idx, mask=(in_i | in_o), other=0
                                        )
                                        if STORE_IN and n_in > 0:
                                            slot_in = (
                                                base_in
                                                + cur_in
                                                + (tl.cumsum(in_i32, axis=0) - in_i32).to(tl.int64)
                                            )
                                            tl.store(in_x_ptr + slot_in, lx_s, mask=in_i)
                                            tl.store(in_y_ptr + slot_in, ly, mask=in_i)
                                            tl.store(in_z_ptr + slot_in, lz, mask=in_i)
                                            tl.store(in_orig_ptr + slot_in, orig, mask=in_i)
                                            cur_in += n_in.to(tl.int64)
                                        if STORE_OUT and n_out > 0:
                                            slot_out = (
                                                base_out
                                                + cur_out
                                                + (tl.cumsum(in_o32, axis=0) - in_o32).to(tl.int64)
                                            )
                                            tl.store(out_x_ptr + slot_out, lx_s, mask=in_o)
                                            tl.store(out_y_ptr + slot_out, ly, mask=in_o)
                                            tl.store(out_z_ptr + slot_out, lz, mask=in_o)
                                            tl.store(out_orig_ptr + slot_out, orig, mask=in_o)
                                            cur_out += n_out.to(tl.int64)
                                    p += BLOCK_P

    @triton.jit(do_not_specialize=("cap_in", "budget", "total_cap"))
    def _dual_box_select_csr_small_kernel(
        row_ids_ptr,
        offs_ptr,
        cnts_ptr,
        cnt_in_ptr,
        csr_x_ptr,
        csr_y_ptr,
        csr_z_ptr,
        csr_orig_ptr,
        out_cloud_ptr,
        cap_in,
        budget,
        total_cap,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
        IS_INNER: tl.constexpr,
        HAS_ROW_IDS: tl.constexpr,
    ):
        """Bit-exact ascending-order sort (`cnt <= budget`) or FPS (`budget < cnt <= BLOCK_K`) direct to `out_cloud`."""
        pid = tl.program_id(0)
        if HAS_ROW_IDS:  # noqa: SIM108
            c = tl.load(row_ids_ptr + pid).to(tl.int64)
        else:
            c = pid.to(tl.int64)

        cnt = tl.load(cnts_ptr + c).to(tl.int32)
        if cnt <= 0 or budget <= 0:
            return
        off = tl.load(offs_ptr + c).to(tl.int64)
        if IS_INNER:
            dst_base = c * total_cap
        else:
            n_in = tl.minimum(tl.load(cnt_in_ptr + c).to(tl.int32), cap_in).to(tl.int64)
            dst_base = c * total_cap + n_in

        if cnt <= budget:
            offs_b = tl.arange(0, BLOCK_B)
            vm_b = offs_b < cnt
            orig = tl.load(csr_orig_ptr + off + offs_b, mask=vm_b, other=_SENTINEL_I32).to(tl.int64)
            key = (orig << 16) | offs_b.to(tl.int64)
            skey = tl.sort(key)
            src_slot = (skey & 0xFFFF).to(tl.int32)
            px = tl.load(csr_x_ptr + off + src_slot, mask=vm_b, other=0.0)
            py = tl.load(csr_y_ptr + off + src_slot, mask=vm_b, other=0.0)
            pz = tl.load(csr_z_ptr + off + src_slot, mask=vm_b, other=0.0)
            out_off = (dst_base + offs_b.to(tl.int64)) * 5
            tl.store(out_cloud_ptr + out_off + 0, px, mask=vm_b)
            tl.store(out_cloud_ptr + out_off + 1, py, mask=vm_b)
            tl.store(out_cloud_ptr + out_off + 2, pz, mask=vm_b)
            if IS_INNER:
                tl.store(
                    out_cloud_ptr + out_off + 3,
                    tl.full((BLOCK_B,), 1.0, dtype=tl.float32),
                    mask=vm_b,
                )
            else:
                tl.store(
                    out_cloud_ptr + out_off + 4,
                    tl.full((BLOCK_B,), 1.0, dtype=tl.float32),
                    mask=vm_b,
                )
            return

        offs_k = tl.arange(0, BLOCK_K)
        vm_k = offs_k < cnt
        x = tl.load(csr_x_ptr + off + offs_k, mask=vm_k, other=0.0).to(tl.float32)
        y = tl.load(csr_y_ptr + off + offs_k, mask=vm_k, other=0.0).to(tl.float32)
        z = tl.load(csr_z_ptr + off + offs_k, mask=vm_k, other=0.0).to(tl.float32)
        orig = tl.load(csr_orig_ptr + off + offs_k, mask=vm_k, other=_SENTINEL_I32).to(tl.int64)
        inv_orig = _SENTINEL_I32 - orig

        norm2 = _sqdist_torch_sum_order(x, y, z)
        n2_bits = (norm2 + 0.0).to(tl.int32, bitcast=True).to(tl.int64)
        key0 = tl.where(vm_k, (n2_bits << 32) | inv_orig, -1)
        cur = tl.argmax(key0, axis=0)
        lx = tl.load(csr_x_ptr + off + cur).to(tl.float32)
        ly = tl.load(csr_y_ptr + off + cur).to(tl.float32)
        lz = tl.load(csr_z_ptr + off + cur).to(tl.float32)

        o0 = dst_base * 5
        tl.store(out_cloud_ptr + o0 + 0, lx)
        tl.store(out_cloud_ptr + o0 + 1, ly)
        tl.store(out_cloud_ptr + o0 + 2, lz)
        if IS_INNER:
            tl.store(out_cloud_ptr + o0 + 3, 1.0)
        else:
            tl.store(out_cloud_ptr + o0 + 4, 1.0)

        closest = tl.where(vm_k, float("inf"), -1.0)
        for slot in range(1, budget):
            dx = x - lx
            dy = y - ly
            dz = z - lz
            d2 = _sqdist_torch_sum_order(dx, dy, dz)
            closest = tl.minimum(closest, d2)
            c_bits = (closest + 0.0).to(tl.int32, bitcast=True).to(tl.int64)
            key = tl.where(vm_k, (c_bits << 32) | inv_orig, -1)
            cur = tl.argmax(key, axis=0)
            lx = tl.load(csr_x_ptr + off + cur).to(tl.float32)
            ly = tl.load(csr_y_ptr + off + cur).to(tl.float32)
            lz = tl.load(csr_z_ptr + off + cur).to(tl.float32)
            os = (dst_base + slot) * 5
            tl.store(out_cloud_ptr + os + 0, lx)
            tl.store(out_cloud_ptr + os + 1, ly)
            tl.store(out_cloud_ptr + os + 2, lz)
            if IS_INNER:
                tl.store(out_cloud_ptr + os + 3, 1.0)
            else:
                tl.store(out_cloud_ptr + os + 4, 1.0)

    @triton.jit(do_not_specialize=("cap_in", "budget", "total_cap"))
    def _dual_box_select_csr_tiled_kernel(
        row_ids_ptr,
        offs_ptr,
        cnts_ptr,
        cnt_in_ptr,
        ws_offs_ptr,
        closest_ws_ptr,
        csr_x_ptr,
        csr_y_ptr,
        csr_z_ptr,
        csr_orig_ptr,
        out_cloud_ptr,
        cap_in,
        budget,
        total_cap,
        BLOCK_T: tl.constexpr,
        IS_INNER: tl.constexpr,
    ):
        """Arbitrary-`cnt` (> 2048) tiled bit-exact FPS directly from CSR storage into `out_cloud`."""
        pid = tl.program_id(0)
        c = tl.load(row_ids_ptr + pid).to(tl.int64)
        cnt = tl.load(cnts_ptr + c).to(tl.int32)
        if cnt <= 0 or budget <= 0:
            return
        off = tl.load(offs_ptr + c).to(tl.int64)
        ws_off = tl.load(ws_offs_ptr + pid).to(tl.int64)
        if IS_INNER:
            dst_base = c * total_cap
        else:
            n_in = tl.minimum(tl.load(cnt_in_ptr + c).to(tl.int32), cap_in).to(tl.int64)
            dst_base = c * total_cap + n_in

        offs_t = tl.arange(0, BLOCK_T)
        # Step 0: seed at argmax ||p||^2 (smallest orig_idx on tie) & initialize closest=+inf
        best_key = tl.cast(-1, tl.int64)
        best_slot = tl.cast(0, tl.int32)
        st = 0
        while st < cnt:
            idx = st + offs_t
            vm = idx < cnt
            x = tl.load(csr_x_ptr + off + idx, mask=vm, other=0.0).to(tl.float32)
            y = tl.load(csr_y_ptr + off + idx, mask=vm, other=0.0).to(tl.float32)
            z = tl.load(csr_z_ptr + off + idx, mask=vm, other=0.0).to(tl.float32)
            orig = tl.load(csr_orig_ptr + off + idx, mask=vm, other=_SENTINEL_I32).to(tl.int64)
            tl.store(
                closest_ws_ptr + ws_off + idx,
                tl.full((BLOCK_T,), float("inf"), dtype=tl.float32),
                mask=vm,
            )
            norm2 = _sqdist_torch_sum_order(x, y, z)
            n2_bits = (norm2 + 0.0).to(tl.int32, bitcast=True).to(tl.int64)
            key0 = tl.where(vm, (n2_bits << 32) | (_SENTINEL_I32 - orig), -1)
            t_max = tl.max(key0, axis=0)
            if t_max > best_key:
                best_key = t_max
                best_slot = (st + tl.argmax(key0, axis=0)).to(tl.int32)
            st += BLOCK_T

        lx = tl.load(csr_x_ptr + off + best_slot).to(tl.float32)
        ly = tl.load(csr_y_ptr + off + best_slot).to(tl.float32)
        lz = tl.load(csr_z_ptr + off + best_slot).to(tl.float32)
        o0 = dst_base * 5
        tl.store(out_cloud_ptr + o0 + 0, lx)
        tl.store(out_cloud_ptr + o0 + 1, ly)
        tl.store(out_cloud_ptr + o0 + 2, lz)
        if IS_INNER:
            tl.store(out_cloud_ptr + o0 + 3, 1.0)
        else:
            tl.store(out_cloud_ptr + o0 + 4, 1.0)

        for slot in range(1, budget):
            best_key = tl.cast(-1, tl.int64)
            best_slot = tl.cast(0, tl.int32)
            st = 0
            while st < cnt:
                idx = st + offs_t
                vm = idx < cnt
                x = tl.load(csr_x_ptr + off + idx, mask=vm, other=0.0).to(tl.float32)
                y = tl.load(csr_y_ptr + off + idx, mask=vm, other=0.0).to(tl.float32)
                z = tl.load(csr_z_ptr + off + idx, mask=vm, other=0.0).to(tl.float32)
                orig = tl.load(csr_orig_ptr + off + idx, mask=vm, other=_SENTINEL_I32).to(tl.int64)
                cl = tl.load(closest_ws_ptr + ws_off + idx, mask=vm, other=-1.0).to(tl.float32)
                d2 = _sqdist_torch_sum_order(x - lx, y - ly, z - lz)
                cl = tl.minimum(cl, d2)
                tl.store(closest_ws_ptr + ws_off + idx, cl, mask=vm)
                c_bits = (cl + 0.0).to(tl.int32, bitcast=True).to(tl.int64)
                key = tl.where(vm, (c_bits << 32) | (_SENTINEL_I32 - orig), -1)
                t_max = tl.max(key, axis=0)
                if t_max > best_key:
                    best_key = t_max
                    best_slot = (st + tl.argmax(key, axis=0)).to(tl.int32)
                st += BLOCK_T

            lx = tl.load(csr_x_ptr + off + best_slot).to(tl.float32)
            ly = tl.load(csr_y_ptr + off + best_slot).to(tl.float32)
            lz = tl.load(csr_z_ptr + off + best_slot).to(tl.float32)
            os = (dst_base + slot) * 5
            tl.store(out_cloud_ptr + os + 0, lx)
            tl.store(out_cloud_ptr + os + 1, ly)
            tl.store(out_cloud_ptr + os + 2, lz)
            if IS_INNER:
                tl.store(out_cloud_ptr + os + 3, 1.0)
            else:
                tl.store(out_cloud_ptr + os + 4, 1.0)

    # -----------------------------------------------------------------------
    # Zero-Sync 3D Periodic Spatial-Hash Dual-Box Cropper (Shared GtG2 / GE-HGN)
    # -----------------------------------------------------------------------

    _HASH_BUCKETS_3D = tl.constexpr(
        16384
    )  # 32 x 32 x 16 -> 27 neighbors guaranteed distinct mod (32, 32, 16)

    @triton.jit
    def _mul_add_rn(a, b, c):
        """Exact IEEE-754 non-FMA `(a * b) + c` matching PyTorch `c + a * b` bit-for-bit."""
        return tl.inline_asm_elementwise(
            asm=("{.reg .f32 %t0;mul.rn.f32 %t0, $1, $2;add.rn.f32 $0, $3, %t0;}"),
            constraints="=f,f,f,f",
            args=[a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _dual_box_prep_poses_kernel(
        poses_ptr,  # (B, 15) fp32
        centers_ptr,  # (B, 3) fp32
        rots_ptr,  # (B, 9) fp32
        half_ext_ptr,  # (B, 3) fp32
        outer_ext_ptr,  # (B, 3) fp32
        cell_f_ptr,  # (1,) fp32 (zero-init)
        B,
        g_depth,
        g_height,
        b_pad,
        slack,
        BLOCK_B: tl.constexpr,
    ):
        """Single-kernel pose -> dual-box centers/rots/extents + max-radius cell size (zero sync)."""
        b = tl.program_id(0).to(tl.int64) * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        vb = b < B
        pb = b * 15

        w = tl.maximum(tl.load(poses_ptr + pb + 0, mask=vb, other=0.05).to(tl.float32), 1e-4)
        front = tl.load(poses_ptr + pb + 2, mask=vb, other=0.02).to(tl.float32)

        r00 = tl.load(poses_ptr + pb + 3, mask=vb, other=1.0).to(tl.float32)
        r01 = tl.load(poses_ptr + pb + 4, mask=vb, other=0.0).to(tl.float32)
        r02 = tl.load(poses_ptr + pb + 5, mask=vb, other=0.0).to(tl.float32)
        r10 = tl.load(poses_ptr + pb + 6, mask=vb, other=0.0).to(tl.float32)
        r11 = tl.load(poses_ptr + pb + 7, mask=vb, other=1.0).to(tl.float32)
        r12 = tl.load(poses_ptr + pb + 8, mask=vb, other=0.0).to(tl.float32)
        r20 = tl.load(poses_ptr + pb + 9, mask=vb, other=0.0).to(tl.float32)
        r21 = tl.load(poses_ptr + pb + 10, mask=vb, other=0.0).to(tl.float32)
        r22 = tl.load(poses_ptr + pb + 11, mask=vb, other=1.0).to(tl.float32)

        tx = tl.load(poses_ptr + pb + 12, mask=vb, other=0.0).to(tl.float32)
        ty = tl.load(poses_ptr + pb + 13, mask=vb, other=0.0).to(tl.float32)
        tz = tl.load(poses_ptr + pb + 14, mask=vb, other=0.0).to(tl.float32)

        rear = front - g_depth
        cx_loc = 0.5 * (front + rear)
        cx = _mul_add_rn(cx_loc, r00, tx)
        cy = _mul_add_rn(cx_loc, r10, ty)
        cz = _mul_add_rn(cx_loc, r20, tz)

        hx = 0.5 * g_depth
        hy = 0.5 * w
        hz = 0.5 * g_height
        ox = hx + b_pad
        oy = hy + b_pad
        oz = hz + b_pad

        rad = tl.sqrt_rn(ox * ox + oy * oy + oz * oz) + 1e-5 + slack
        blk_max = tl.max(tl.where(vb, rad, 0.0), axis=0)
        tl.atomic_max(cell_f_ptr.to(tl.pointer_type(tl.int32)), blk_max.to(tl.int32, bitcast=True))

        tl.store(centers_ptr + b * 3 + 0, cx, mask=vb)
        tl.store(centers_ptr + b * 3 + 1, cy, mask=vb)
        tl.store(centers_ptr + b * 3 + 2, cz, mask=vb)

        rb = b * 9
        tl.store(rots_ptr + rb + 0, r00, mask=vb)
        tl.store(rots_ptr + rb + 1, r01, mask=vb)
        tl.store(rots_ptr + rb + 2, r02, mask=vb)
        tl.store(rots_ptr + rb + 3, r10, mask=vb)
        tl.store(rots_ptr + rb + 4, r11, mask=vb)
        tl.store(rots_ptr + rb + 5, r12, mask=vb)
        tl.store(rots_ptr + rb + 6, r20, mask=vb)
        tl.store(rots_ptr + rb + 7, r21, mask=vb)
        tl.store(rots_ptr + rb + 8, r22, mask=vb)

        tl.store(half_ext_ptr + b * 3 + 0, tl.full((BLOCK_B,), hx, dtype=tl.float32), mask=vb)
        tl.store(half_ext_ptr + b * 3 + 1, hy, mask=vb)
        tl.store(half_ext_ptr + b * 3 + 2, tl.full((BLOCK_B,), hz, dtype=tl.float32), mask=vb)

        tl.store(outer_ext_ptr + b * 3 + 0, tl.full((BLOCK_B,), ox, dtype=tl.float32), mask=vb)
        tl.store(outer_ext_ptr + b * 3 + 1, oy, mask=vb)
        tl.store(outer_ext_ptr + b * 3 + 2, tl.full((BLOCK_B,), oz, dtype=tl.float32), mask=vb)

    @triton.jit
    def _hash_grid_count_kernel(
        pts_ptr,  # (M, 3) fp32
        cell_f_ptr,  # (1,) fp32
        pt_bkt_ptr,  # (M,) int32
        counts_ptr,  # (16384,) int32 (zero-init)
        M,
        BLOCK_M: tl.constexpr,
    ):
        """Zero-sync 3D periodic spatial-hash binning `(ix&31, iy&31, iz&15)` (27 neighbor buckets distinct)."""
        inv_cell = 1.0 / tl.maximum(tl.load(cell_f_ptr).to(tl.float32), 1e-6)
        p = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        vp = p < M
        px = tl.load(pts_ptr + p * 3 + 0, mask=vp, other=0.0).to(tl.float32)
        py = tl.load(pts_ptr + p * 3 + 1, mask=vp, other=0.0).to(tl.float32)
        pz = tl.load(pts_ptr + p * 3 + 2, mask=vp, other=0.0).to(tl.float32)

        fin = (
            vp
            & (px == px)  # noqa: PLR0124
            & (py == py)  # noqa: PLR0124
            & (pz == pz)  # noqa: PLR0124
            & (tl.abs(px) < 1e6)
            & (tl.abs(py) < 1e6)
            & (tl.abs(pz) < 1e6)
        )
        ix = tl.floor(px * inv_cell).to(tl.int32) & 31
        iy = tl.floor(py * inv_cell).to(tl.int32) & 31
        iz = tl.floor(pz * inv_cell).to(tl.int32) & 15
        bkt = tl.where(fin, (ix << 9) | (iy << 4) | iz, -1)
        tl.store(pt_bkt_ptr + p, bkt, mask=vp)
        tl.atomic_add(counts_ptr + bkt, 1, mask=fin)

    @triton.jit
    def _hash_grid_scatter_kernel(
        pts_ptr,  # (M, 3) fp32
        pt_bkt_ptr,  # (M,) int32
        write_pos_ptr,  # (16384,) int32 (init to cell_starts)
        s_pts_ptr,  # (M, 3) fp32
        s_orig_ptr,  # (M,) int32
        M,
        BLOCK_M: tl.constexpr,
    ):
        """Single-pass parallel counting-sort scatter replacing `torch.argsort` + gather."""
        p = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        vp = p < M
        bkt = tl.load(pt_bkt_ptr + p, mask=vp, other=-1)
        ok = vp & (bkt >= 0)
        px = tl.load(pts_ptr + p * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        py = tl.load(pts_ptr + p * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        pz = tl.load(pts_ptr + p * 3 + 2, mask=ok, other=0.0).to(tl.float32)
        dst = tl.atomic_add(write_pos_ptr + bkt, 1, mask=ok).to(tl.int64)
        tl.store(s_pts_ptr + dst * 3 + 0, px, mask=ok)
        tl.store(s_pts_ptr + dst * 3 + 1, py, mask=ok)
        tl.store(s_pts_ptr + dst * 3 + 2, pz, mask=ok)
        tl.store(s_orig_ptr + dst, p.to(tl.int32), mask=ok)

    @triton.jit(do_not_specialize=("cap_in", "cap_out", "total_cap"))
    def _dual_box_scan_buf_hash_kernel(
        centers_ptr,  # (B, 3)
        rots_ptr,  # (B, 9)
        half_ext_ptr,  # (B, 3)
        outer_ext_ptr,  # (B, 3)
        s_pts_ptr,  # (M, 3)
        s_orig_ptr,  # (M,) int32
        cell_starts_ptr,
        cell_ends_ptr,
        cell_f_ptr,  # (1,) fp32
        in_buf_ptr,  # (B, 4, K_SCRATCH) fp32
        out_buf_ptr,  # (B, 4, K_SCRATCH) fp32
        cnt_in_ptr,  # (B,) int32
        cnt_out_ptr,  # (B,) int32
        overflow_flag_ptr,  # (1,) int32 (zero-init)
        out_mask_ptr,  # (B, total_cap) bool
        shift_x,
        cap_in,
        cap_out,
        total_cap,
        K_SCRATCH: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_CAP: tl.constexpr,
    ):
        """Single-pass 27-bucket hash scan filling SoA scratch buffers, `cnt`, `overflow_flag`, and `out_mask`."""
        c = tl.program_id(0).to(tl.int64)
        inv_cell = 1.0 / tl.maximum(tl.load(cell_f_ptr).to(tl.float32), 1e-6)

        cx_w = tl.load(centers_ptr + c * 3 + 0).to(tl.float32)
        cy_w = tl.load(centers_ptr + c * 3 + 1).to(tl.float32)
        cz_w = tl.load(centers_ptr + c * 3 + 2).to(tl.float32)

        rb = c * 9
        r00 = tl.load(rots_ptr + rb + 0).to(tl.float32)
        r01 = tl.load(rots_ptr + rb + 1).to(tl.float32)
        r02 = tl.load(rots_ptr + rb + 2).to(tl.float32)
        r10 = tl.load(rots_ptr + rb + 3).to(tl.float32)
        r11 = tl.load(rots_ptr + rb + 4).to(tl.float32)
        r12 = tl.load(rots_ptr + rb + 5).to(tl.float32)
        r20 = tl.load(rots_ptr + rb + 6).to(tl.float32)
        r21 = tl.load(rots_ptr + rb + 7).to(tl.float32)
        r22 = tl.load(rots_ptr + rb + 8).to(tl.float32)

        hx = tl.load(half_ext_ptr + c * 3 + 0).to(tl.float32)
        hy = tl.load(half_ext_ptr + c * 3 + 1).to(tl.float32)
        hz = tl.load(half_ext_ptr + c * 3 + 2).to(tl.float32)
        ox = tl.load(outer_ext_ptr + c * 3 + 0).to(tl.float32)
        oy = tl.load(outer_ext_ptr + c * 3 + 1).to(tl.float32)
        oz = tl.load(outer_ext_ptr + c * 3 + 2).to(tl.float32)

        ix0 = tl.floor(cx_w * inv_cell).to(tl.int32)
        iy0 = tl.floor(cy_w * inv_cell).to(tl.int32)
        iz0 = tl.floor(cz_w * inv_cell).to(tl.int32)

        buf_base = c * (4 * K_SCRATCH)
        cur_in = tl.cast(0, tl.int32)
        cur_out = tl.cast(0, tl.int32)
        offs = tl.arange(0, BLOCK_P)

        for dx_i in tl.static_range(-1, 2):
            bx = (ix0 + dx_i) & 31
            for dy_i in tl.static_range(-1, 2):
                by = (iy0 + dy_i) & 31
                for dz_i in tl.static_range(-1, 2):
                    bz = (iz0 + dz_i) & 15
                    cid = (bx << 9) | (by << 4) | bz
                    st = tl.load(cell_starts_ptr + cid)
                    ed = tl.load(cell_ends_ptr + cid)
                    p = st
                    while p < ed:
                        idx = (p + offs).to(tl.int64)
                        v = (p + offs) < ed
                        px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0).to(tl.float32)
                        py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0).to(tl.float32)
                        pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0).to(tl.float32)
                        rx = px - cx_w
                        ry = py - cy_w
                        rz = pz - cz_w
                        lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                        ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                        lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                        ax = tl.abs(lx)
                        ay = tl.abs(ly)
                        az = tl.abs(lz)
                        in_i = v & (ax <= hx) & (ay <= hy) & (az <= hz)
                        in_o = v & (~in_i) & (ax <= ox) & (ay <= oy) & (az <= oz)
                        in_i32 = in_i.to(tl.int32)
                        in_o32 = in_o.to(tl.int32)
                        n_in = tl.sum(in_i32, axis=0)
                        n_out = tl.sum(in_o32, axis=0)
                        if (n_in > 0) | (n_out > 0):
                            lx_s = lx + shift_x
                            orig = tl.load(s_orig_ptr + idx, mask=(in_i | in_o), other=0)
                            if n_in > 0 and cap_in > 0:
                                slot_in = cur_in + (tl.cumsum(in_i32, axis=0) - in_i32)
                                m_in = in_i & (slot_in < K_SCRATCH)
                                s64 = slot_in.to(tl.int64)
                                tl.store(
                                    in_buf_ptr + buf_base + 0 * K_SCRATCH + s64, lx_s, mask=m_in
                                )
                                tl.store(in_buf_ptr + buf_base + 1 * K_SCRATCH + s64, ly, mask=m_in)
                                tl.store(in_buf_ptr + buf_base + 2 * K_SCRATCH + s64, lz, mask=m_in)
                                tl.store(
                                    in_buf_ptr + buf_base + 3 * K_SCRATCH + s64,
                                    orig.to(tl.float32, bitcast=True),
                                    mask=m_in,
                                )
                                cur_in += n_in
                            elif n_in > 0:
                                cur_in += n_in
                            if n_out > 0 and cap_out > 0:
                                slot_out = cur_out + (tl.cumsum(in_o32, axis=0) - in_o32)
                                m_out = in_o & (slot_out < K_SCRATCH)
                                s64 = slot_out.to(tl.int64)
                                tl.store(
                                    out_buf_ptr + buf_base + 0 * K_SCRATCH + s64, lx_s, mask=m_out
                                )
                                tl.store(
                                    out_buf_ptr + buf_base + 1 * K_SCRATCH + s64, ly, mask=m_out
                                )
                                tl.store(
                                    out_buf_ptr + buf_base + 2 * K_SCRATCH + s64, lz, mask=m_out
                                )
                                tl.store(
                                    out_buf_ptr + buf_base + 3 * K_SCRATCH + s64,
                                    orig.to(tl.float32, bitcast=True),
                                    mask=m_out,
                                )
                                cur_out += n_out
                            elif n_out > 0:
                                cur_out += n_out
                        p += BLOCK_P

        tl.store(cnt_in_ptr + c, cur_in)
        tl.store(cnt_out_ptr + c, cur_out)
        if ((cap_in > 0) & (cur_in > K_SCRATCH)) | ((cap_out > 0) & (cur_out > K_SCRATCH)):
            tl.store(overflow_flag_ptr, 1)

        n_tot = tl.minimum(cur_in, cap_in) + tl.minimum(cur_out, cap_out)
        t = tl.arange(0, BLOCK_CAP)
        vt = t < total_cap
        m_out = (t < n_tot) | (t == 0)
        tl.store(out_mask_ptr + c * total_cap + t, m_out, mask=vt)

    @triton.jit(do_not_specialize=("cap_in", "cap_out", "total_cap"))
    def _dual_box_fps_fast_hash_kernel(
        in_buf_ptr,
        out_buf_ptr,
        cnt_in_ptr,
        cnt_out_ptr,
        out_cloud_ptr,
        cap_in,
        cap_out,
        total_cap,
        K_SCRATCH: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Clean register-only parallel `(B, 2)` inner+outer exact sort/FPS kernel (`cnt <= K_SCRATCH`)."""
        c = tl.program_id(0).to(tl.int64)
        is_in = tl.program_id(1) == 0

        c_in = tl.load(cnt_in_ptr + c).to(tl.int32)
        c_out = tl.load(cnt_out_ptr + c).to(tl.int32)
        cnt = tl.where(is_in, c_in, c_out)
        budget = tl.where(is_in, cap_in, cap_out)
        skip = (cnt <= 0) | (budget <= 0) | (cnt > K_SCRATCH)
        if skip:
            return

        n_in = tl.minimum(c_in, cap_in).to(tl.int64)
        dst_base = c * total_cap + tl.where(is_in, tl.cast(0, tl.int64), n_in)
        buf_ptr = in_buf_ptr if is_in else out_buf_ptr
        buf_base = c * (4 * K_SCRATCH)
        ch_in = tl.where(is_in, 1.0, 0.0)
        ch_out = tl.where(is_in, 0.0, 1.0)

        if cnt <= budget:
            offs_b = tl.arange(0, BLOCK_B)
            vm_b = offs_b < cnt
            orig_f = tl.load(buf_ptr + buf_base + 3 * K_SCRATCH + offs_b, mask=vm_b, other=0.0)
            orig = tl.where(vm_b, orig_f.to(tl.int32, bitcast=True), _SENTINEL_I32).to(tl.int64)
            key = (orig << 16) | offs_b.to(tl.int64)
            skey = tl.sort(key)
            src_slot = (skey & 0xFFFF).to(tl.int64)
            px = tl.load(buf_ptr + buf_base + 0 * K_SCRATCH + src_slot, mask=vm_b, other=0.0)
            py = tl.load(buf_ptr + buf_base + 1 * K_SCRATCH + src_slot, mask=vm_b, other=0.0)
            pz = tl.load(buf_ptr + buf_base + 2 * K_SCRATCH + src_slot, mask=vm_b, other=0.0)
            out_off = (dst_base + offs_b.to(tl.int64)) * 5
            tl.store(out_cloud_ptr + out_off + 0, px, mask=vm_b)
            tl.store(out_cloud_ptr + out_off + 1, py, mask=vm_b)
            tl.store(out_cloud_ptr + out_off + 2, pz, mask=vm_b)
            tl.store(
                out_cloud_ptr + out_off + 3, tl.full((BLOCK_B,), ch_in, dtype=tl.float32), mask=vm_b
            )
            tl.store(
                out_cloud_ptr + out_off + 4,
                tl.full((BLOCK_B,), ch_out, dtype=tl.float32),
                mask=vm_b,
            )
            return

        offs_k = tl.arange(0, K_SCRATCH)
        vm_k = offs_k < cnt
        x = tl.load(buf_ptr + buf_base + 0 * K_SCRATCH + offs_k, mask=vm_k, other=0.0).to(
            tl.float32
        )
        y = tl.load(buf_ptr + buf_base + 1 * K_SCRATCH + offs_k, mask=vm_k, other=0.0).to(
            tl.float32
        )
        z = tl.load(buf_ptr + buf_base + 2 * K_SCRATCH + offs_k, mask=vm_k, other=0.0).to(
            tl.float32
        )
        orig_f = tl.load(buf_ptr + buf_base + 3 * K_SCRATCH + offs_k, mask=vm_k, other=0.0)
        orig = tl.where(vm_k, orig_f.to(tl.int32, bitcast=True), _SENTINEL_I32).to(tl.int64)
        inv_orig = _SENTINEL_I32 - orig

        norm2 = _sqdist_torch_sum_order(x, y, z)
        n2_bits = (norm2 + 0.0).to(tl.int32, bitcast=True).to(tl.int64)
        key0 = tl.where(vm_k, (n2_bits << 32) | inv_orig, -1)
        cur = tl.argmax(key0, axis=0)
        lx = tl.load(buf_ptr + buf_base + 0 * K_SCRATCH + cur).to(tl.float32)
        ly = tl.load(buf_ptr + buf_base + 1 * K_SCRATCH + cur).to(tl.float32)
        lz = tl.load(buf_ptr + buf_base + 2 * K_SCRATCH + cur).to(tl.float32)

        o0 = dst_base * 5
        tl.store(out_cloud_ptr + o0 + 0, lx)
        tl.store(out_cloud_ptr + o0 + 1, ly)
        tl.store(out_cloud_ptr + o0 + 2, lz)
        tl.store(out_cloud_ptr + o0 + 3, ch_in)
        tl.store(out_cloud_ptr + o0 + 4, ch_out)

        closest = tl.where(vm_k, float("inf"), -1.0)
        for slot in range(1, budget):
            d2 = _sqdist_torch_sum_order(x - lx, y - ly, z - lz)
            closest = tl.minimum(closest, d2)
            c_bits = (closest + 0.0).to(tl.int32, bitcast=True).to(tl.int64)
            key = tl.where(vm_k, (c_bits << 32) | inv_orig, -1)
            cur = tl.argmax(key, axis=0)
            lx = tl.load(buf_ptr + buf_base + 0 * K_SCRATCH + cur).to(tl.float32)
            ly = tl.load(buf_ptr + buf_base + 1 * K_SCRATCH + cur).to(tl.float32)
            lz = tl.load(buf_ptr + buf_base + 2 * K_SCRATCH + cur).to(tl.float32)
            os = (dst_base + slot) * 5
            tl.store(out_cloud_ptr + os + 0, lx)
            tl.store(out_cloud_ptr + os + 1, ly)
            tl.store(out_cloud_ptr + os + 2, lz)
            tl.store(out_cloud_ptr + os + 3, ch_in)
            tl.store(out_cloud_ptr + os + 4, ch_out)

    @triton.jit(do_not_specialize=("cap_in", "cap_out", "total_cap"))
    def _dual_box_fps_overflow_hash_kernel(
        overflow_flag_ptr,
        cnt_in_ptr,
        cnt_out_ptr,
        centers_ptr,
        rots_ptr,
        half_ext_ptr,
        outer_ext_ptr,
        s_pts_ptr,
        s_orig_ptr,
        cell_starts_ptr,
        cell_ends_ptr,
        cell_f_ptr,
        out_cloud_ptr,
        shift_x,
        cap_in,
        cap_out,
        total_cap,
        K_SCRATCH: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Zero-sync decoupled exact fallback for rare `cnt > K_SCRATCH` boxes (~1.5us no-op when flag == 0)."""
        if tl.load(overflow_flag_ptr) == 0:
            return
        c = tl.program_id(0).to(tl.int64)
        is_in = tl.program_id(1) == 0

        c_in = tl.load(cnt_in_ptr + c).to(tl.int32)
        c_out = tl.load(cnt_out_ptr + c).to(tl.int32)
        cnt = tl.where(is_in, c_in, c_out)
        budget = tl.where(is_in, cap_in, cap_out)
        if cnt <= K_SCRATCH or budget <= 0:
            return

        n_in = tl.minimum(c_in, cap_in).to(tl.int64)
        dst_base = c * total_cap + tl.where(is_in, tl.cast(0, tl.int64), n_in)
        ch_in = tl.where(is_in, 1.0, 0.0)
        ch_out = tl.where(is_in, 0.0, 1.0)

        inv_cell = 1.0 / tl.maximum(tl.load(cell_f_ptr).to(tl.float32), 1e-6)
        cx_w = tl.load(centers_ptr + c * 3 + 0).to(tl.float32)
        cy_w = tl.load(centers_ptr + c * 3 + 1).to(tl.float32)
        cz_w = tl.load(centers_ptr + c * 3 + 2).to(tl.float32)
        rb = c * 9
        r00 = tl.load(rots_ptr + rb + 0).to(tl.float32)
        r01 = tl.load(rots_ptr + rb + 1).to(tl.float32)
        r02 = tl.load(rots_ptr + rb + 2).to(tl.float32)
        r10 = tl.load(rots_ptr + rb + 3).to(tl.float32)
        r11 = tl.load(rots_ptr + rb + 4).to(tl.float32)
        r12 = tl.load(rots_ptr + rb + 5).to(tl.float32)
        r20 = tl.load(rots_ptr + rb + 6).to(tl.float32)
        r21 = tl.load(rots_ptr + rb + 7).to(tl.float32)
        r22 = tl.load(rots_ptr + rb + 8).to(tl.float32)
        hx = tl.load(half_ext_ptr + c * 3 + 0).to(tl.float32)
        hy = tl.load(half_ext_ptr + c * 3 + 1).to(tl.float32)
        hz = tl.load(half_ext_ptr + c * 3 + 2).to(tl.float32)
        ox = tl.load(outer_ext_ptr + c * 3 + 0).to(tl.float32)
        oy = tl.load(outer_ext_ptr + c * 3 + 1).to(tl.float32)
        oz = tl.load(outer_ext_ptr + c * 3 + 2).to(tl.float32)
        ix0 = tl.floor(cx_w * inv_cell).to(tl.int32)
        iy0 = tl.floor(cy_w * inv_cell).to(tl.int32)
        iz0 = tl.floor(cz_w * inv_cell).to(tl.int32)
        offs = tl.arange(0, BLOCK_P)

        for slot in range(0, budget):
            best_key = tl.cast(-1, tl.int64)
            best_x = tl.cast(0.0, tl.float32)
            best_y = tl.cast(0.0, tl.float32)
            best_z = tl.cast(0.0, tl.float32)
            for dx_i in tl.static_range(-1, 2):
                bx = (ix0 + dx_i) & 31
                for dy_i in tl.static_range(-1, 2):
                    by = (iy0 + dy_i) & 31
                    for dz_i in tl.static_range(-1, 2):
                        bz = (iz0 + dz_i) & 15
                        cid = (bx << 9) | (by << 4) | bz
                        st = tl.load(cell_starts_ptr + cid)
                        ed = tl.load(cell_ends_ptr + cid)
                        p = st
                        while p < ed:
                            idx = (p + offs).to(tl.int64)
                            v = (p + offs) < ed
                            px = tl.load(s_pts_ptr + idx * 3 + 0, mask=v, other=0.0).to(tl.float32)
                            py = tl.load(s_pts_ptr + idx * 3 + 1, mask=v, other=0.0).to(tl.float32)
                            pz = tl.load(s_pts_ptr + idx * 3 + 2, mask=v, other=0.0).to(tl.float32)
                            rx = px - cx_w
                            ry = py - cy_w
                            rz = pz - cz_w
                            lx = _matvec3_col_order(rx, ry, rz, r00, r10, r20)
                            ly = _matvec3_col_order(rx, ry, rz, r01, r11, r21)
                            lz = _matvec3_col_order(rx, ry, rz, r02, r12, r22)
                            ax = tl.abs(lx)
                            ay = tl.abs(ly)
                            az = tl.abs(lz)
                            in_i = v & (ax <= hx) & (ay <= hy) & (az <= hz)
                            ok = (
                                in_i
                                if is_in
                                else (v & (~in_i) & (ax <= ox) & (ay <= oy) & (az <= oz))
                            )
                            if tl.max(ok.to(tl.int32), axis=0) > 0:
                                lx_s = lx + shift_x
                                orig = tl.load(s_orig_ptr + idx, mask=ok, other=_SENTINEL_I32).to(
                                    tl.int64
                                )
                                if slot == 0:
                                    metric = _sqdist_torch_sum_order(lx_s, ly, lz)
                                else:
                                    metric = tl.full((BLOCK_P,), float("inf"), dtype=tl.float32)
                                    for prev in range(0, slot):
                                        po = (dst_base + prev) * 5
                                        sx = tl.load(out_cloud_ptr + po + 0).to(tl.float32)
                                        sy = tl.load(out_cloud_ptr + po + 1).to(tl.float32)
                                        sz = tl.load(out_cloud_ptr + po + 2).to(tl.float32)
                                        metric = tl.minimum(
                                            metric,
                                            _sqdist_torch_sum_order(lx_s - sx, ly - sy, lz - sz),
                                        )
                                mb = (metric + 0.0).to(tl.int32, bitcast=True).to(tl.int64)
                                key = tl.where(ok, (mb << 32) | (_SENTINEL_I32 - orig), -1)
                                t_max = tl.max(key, axis=0)
                                if t_max > best_key:
                                    best_key = t_max
                                    win = tl.argmax(key, axis=0)
                                    w_idx = (p + win).to(tl.int64)
                                    wpx = tl.load(s_pts_ptr + w_idx * 3 + 0).to(tl.float32) - cx_w
                                    wpy = tl.load(s_pts_ptr + w_idx * 3 + 1).to(tl.float32) - cy_w
                                    wpz = tl.load(s_pts_ptr + w_idx * 3 + 2).to(tl.float32) - cz_w
                                    best_x = (
                                        _matvec3_col_order(wpx, wpy, wpz, r00, r10, r20) + shift_x
                                    )
                                    best_y = _matvec3_col_order(wpx, wpy, wpz, r01, r11, r21)
                                    best_z = _matvec3_col_order(wpx, wpy, wpz, r02, r12, r22)
                            p += BLOCK_P
            os = (dst_base + slot) * 5
            tl.store(out_cloud_ptr + os + 0, best_x)
            tl.store(out_cloud_ptr + os + 1, best_y)
            tl.store(out_cloud_ptr + os + 2, best_z)
            tl.store(out_cloud_ptr + os + 3, ch_in)
            tl.store(out_cloud_ptr + os + 4, ch_out)


def project_gpd_15ch_triton(
    pts_full: torch.Tensor,
    centers: torch.Tensor,
    trans: torch.Tensor,
    rots: torch.Tensor,
    widths: torch.Tensor,
    heights: torch.Tensor,
    x_span: torch.Tensor,
    radii_safe: torch.Tensor,
    *,
    rear_x: float,
    grid_size: int,
) -> torch.Tensor | None:
    """Fused Triton 3D spatial-grid active filter + exact 3-view z-buffer rasterization for GPD."""
    if not can_use_triton_crops(pts_full):
        return None
    b_total = int(centers.shape[0])
    n_full = int(pts_full.shape[0])
    if b_total == 0 or n_full < 3 or n_full >= 0x7FFFFFFF:
        return None

    cell_f = float(radii_safe.max().item())
    if cell_f <= 0.0:
        return None
    grid_pack = _build_uniform_grid_csr(pts_full, cell_f)
    if grid_pack is None:
        return None
    s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz = grid_pack
    inv_cell = 1.0 / cell_f

    c_c = centers.float().contiguous()
    t_c = trans.float().contiguous()
    r_c = rots.float().contiguous()
    w_c = widths.float().contiguous()
    h_c = heights.float().contiguous()
    xs_c = x_span.float().contiguous()
    g = int(grid_size)
    n_pix = g * g

    # 1. Exact box-active scene point marking (strict subset of sphere prefilter -> faster exact PCA normals)
    active_u8 = torch.zeros((n_full,), dtype=torch.uint8, device=pts_full.device)
    _gpd_mark_active_grid_kernel[(b_total,)](
        c_c,
        t_c,
        r_c,
        w_c,
        h_c,
        xs_c,
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        active_u8,
        float(rear_x),
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P=128,
    )
    active_global = torch.nonzero(active_u8, as_tuple=False).squeeze(-1)
    if active_global.numel() == 0:
        return torch.zeros((b_total, 15, g, g), dtype=torch.float32, device=pts_full.device)

    # 2. Exact PCA normals on `pts_full` queried only for active in-box points
    from genre.kernels.geom import estimate_normals_pca_torch

    normals_act = estimate_normals_pca_torch(pts_full, k=16, query_indices=active_global)
    normals_full = torch.zeros((n_full, 3), dtype=torch.float32, device=pts_full.device)
    normals_full[active_global] = normals_act

    # 3. Single-launch packed 3-view z-buffer + unpack to `(B, 15, G, G)`
    zbuf = torch.full((b_total, 3, n_pix), -1, dtype=torch.int64, device=pts_full.device)
    _gpd_zbuf_grid_kernel[(b_total,)](
        c_c,
        t_c,
        r_c,
        w_c,
        h_c,
        xs_c,
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        zbuf,
        float(rear_x),
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        G=g,
        BLOCK_P=128,
    )

    images = torch.empty((b_total, 15, g, g), dtype=torch.float32, device=pts_full.device)
    block_pix = 256
    _gpd_unpack_zbuf_kernel[(b_total, 3, triton.cdiv(n_pix, block_pix))](
        zbuf,
        r_c,
        normals_full,
        images,
        n_pix,
        BLOCK_PIX=block_pix,
    )
    return images


def crop_multiscale_cylinders_triton(
    pts: torch.Tensor,
    trans: torch.Tensor,
    rots: torch.Tensor,
    *,
    radii: tuple[float, ...],
    hmin: float,
    hmax_list: tuple[float, ...],
    nsample: int,
    env_safe: float,
) -> torch.Tensor | None:
    """Single-launch fused Triton 3D spatial-grid multi-scale cylinder grouping for MSCQ-OpNet."""
    if not can_use_triton_crops(pts):
        return None
    b_total = int(trans.shape[0])
    n_pts = int(pts.shape[0])
    k_out = int(nsample)
    n_scales = len(radii)
    n_depths = len(hmax_list)
    if b_total == 0 or n_pts == 0 or k_out <= 0 or k_out > 128 or n_pts >= 0x7FFFFFFF:
        return None

    cell_f = float(env_safe)
    if cell_f <= 0.0:
        return None
    grid_pack = _build_uniform_grid_csr(pts, cell_f)
    if grid_pack is None:
        return None
    s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz = grid_pack
    inv_cell = 1.0 / cell_f

    k_pad = max(16, triton.next_power_of_2(k_out))
    radii_t = torch.tensor(radii, dtype=torch.float32, device=pts.device)
    hmax_t = torch.tensor(hmax_list, dtype=torch.float32, device=pts.device)
    out = torch.empty(
        (b_total, n_scales, n_depths, 3, k_out), dtype=torch.float32, device=pts.device
    )

    _mscq_cylinders_grid_kernel[(b_total, n_scales * n_depths)](
        trans.float().contiguous(),
        rots.float().contiguous(),
        radii_t,
        hmax_t,
        pts.float().contiguous(),
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        out,
        float(hmin),
        n_depths,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        K_OUT=k_out,
        K_PAD=k_pad,
        num_warps=4 if k_pad >= 64 else 2,
    )
    return out


def crop_gripper_boxes_triton(
    pts: torch.Tensor,
    pt_rand: torch.Tensor,
    centers: torch.Tensor,
    trans: torch.Tensor,
    rots: torch.Tensor,
    widths: torch.Tensor,
    heights: torch.Tensor,
    depths: torch.Tensor,
    radii_safe: torch.Tensor,
    *,
    num_points: int,
    rear_x: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused Triton 3D spatial-grid closing-box cropper for PointNetGPD (`voxel_size=0.0` lossless)."""
    if not can_use_triton_crops(pts):
        return None
    b_total = int(centers.shape[0])
    m_pts = int(pts.shape[0])
    if b_total == 0 or m_pts == 0 or m_pts >= 0x7FFFFFFF:
        return None

    cell_f = float(radii_safe.max().item())
    if cell_f <= 0.0:
        return None
    grid_pack = _build_uniform_grid_csr(pts, cell_f)
    if grid_pack is None:
        return None
    s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz = grid_pack
    inv_cell = 1.0 / cell_f

    c_c = centers.float().contiguous()
    t_c = trans.float().contiguous()
    r_c = rots.float().contiguous()
    w_c = widths.float().contiguous()
    h_c = heights.float().contiguous()
    d_c = depths.float().contiguous()

    cnt = torch.empty((b_total,), dtype=torch.int32, device=pts.device)
    _box_count_grid_kernel[(b_total,)](
        c_c,
        t_c,
        r_c,
        w_c,
        h_c,
        d_c,
        s_pts,
        cell_starts,
        cell_ends,
        cnt,
        float(rear_x),
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P=128,
    )
    k_max = int(cnt.max().item())
    out_cloud = torch.zeros((b_total, int(num_points), 3), dtype=torch.float32, device=pts.device)
    out_mask = torch.zeros((b_total, int(num_points)), dtype=torch.bool, device=pts.device)
    if k_max == 0:
        return out_cloud, out_mask

    s_rand = pt_rand[s_orig.long()].float().contiguous()
    slots_full = torch.arange(int(num_points), device=pts.device).unsqueeze(0)

    def _fill_and_topk(
        sub_c: torch.Tensor,
        sub_t: torch.Tensor,
        sub_r: torch.Tensor,
        sub_w: torch.Tensor,
        sub_h: torch.Tensor,
        sub_d: torch.Tensor,
        sub_cnt: torch.Tensor,
        sub_k_max: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub_n = int(sub_cnt.shape[0])
        packed_loc = torch.zeros((sub_n, sub_k_max, 3), dtype=torch.float32, device=pts.device)
        packed_key = torch.zeros((sub_n, sub_k_max), dtype=torch.int64, device=pts.device)
        _box_fill_grid_kernel[(sub_n,)](
            sub_c,
            sub_t,
            sub_r,
            sub_w,
            sub_h,
            sub_d,
            s_pts,
            s_orig,
            s_rand,
            cell_starts,
            cell_ends,
            packed_loc,
            packed_key,
            sub_k_max,
            float(rear_x),
            xmin,
            ymin,
            zmin,
            inv_cell,
            gx,
            gy,
            gz,
            BLOCK_P=128,
        )
        cnt_col = sub_cnt.long().unsqueeze(1)
        has_any = cnt_col > 0
        k_eff = min(int(num_points), sub_k_max)
        top_idx = packed_key.topk(k_eff, dim=1, largest=True).indices
        wrapped_pos = slots_full % cnt_col.clamp_min(1)
        sel_idx = top_idx.gather(1, wrapped_pos)
        gathered = torch.gather(packed_loc, 1, sel_idx.unsqueeze(-1).expand(-1, -1, 3))
        return gathered * has_any.unsqueeze(-1).to(packed_loc.dtype), has_any.expand(
            -1, int(num_points)
        )

    # Fast single-launch path when total padded workspace is compact (`<= 4M` elements ~ 80 MB)
    if b_total * k_max <= 4_000_000:
        return _fill_and_topk(c_c, t_c, r_c, w_c, h_c, d_c, cnt, k_max)

    # Bucket normal (`<= 2048` hits) vs dense (`> 2048` hits) boxes so a handful of huge closing boxes
    # never inflate `packed_key.topk` or trigger the slow `cdist(1024, 600k)` fallback!
    max_ws_elems = 4_000_000
    for bucket_mask in ((cnt > 0) & (cnt <= 2048), cnt > 2048):
        sub_ids = torch.nonzero(bucket_mask, as_tuple=False).squeeze(1)
        sub_tot = int(sub_ids.numel())
        if sub_tot == 0:
            continue
        sub_cnt_all = cnt[sub_ids]
        sub_k_max = int(sub_cnt_all.max().item())
        step = max(1, max_ws_elems // max(1, sub_k_max))
        for st in range(0, sub_tot, step):
            ids = sub_ids[st : st + step]
            sc = cnt[ids]
            sk = sub_k_max if (st == 0 and step >= sub_tot) else int(sc.max().item())
            if sk <= 0:
                continue
            oc, om = _fill_and_topk(
                c_c[ids].contiguous(),
                t_c[ids].contiguous(),
                r_c[ids].contiguous(),
                w_c[ids].contiguous(),
                h_c[ids].contiguous(),
                d_c[ids].contiguous(),
                sc.contiguous(),
                sk,
            )
            out_cloud[ids] = oc
            out_mask[ids] = om
    return out_cloud, out_mask


def crop_sphere_shells_triton(
    pts: torch.Tensor,
    pt_rand: torch.Tensor,
    centers: torch.Tensor,
    rots: torch.Tensor,
    *,
    radius: float,
    num_points: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused Triton 3D spatial-grid spherical local cropper for GraRe `ShellAttn`."""
    if not can_use_triton_crops(pts):
        return None
    b_total = int(centers.shape[0])
    m_pts = int(pts.shape[0])
    r_val = float(radius)
    if b_total == 0 or m_pts == 0 or r_val <= 0.0 or m_pts >= 0x7FFFFFFF:
        return None

    cell_f = r_val * 1.01
    grid_pack = _build_uniform_grid_csr(pts, cell_f)
    if grid_pack is None:
        return None
    s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz = grid_pack
    inv_cell = 1.0 / cell_f
    r2 = r_val * r_val

    c_c = centers.float().contiguous()
    r_c = rots.float().contiguous()

    cnt = torch.empty((b_total,), dtype=torch.int32, device=pts.device)
    _sphere_shell_count_grid_kernel[(b_total,)](
        c_c,
        s_pts,
        cell_starts,
        cell_ends,
        cnt,
        r2,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P=128,
    )
    k_max = int(cnt.max().item())
    out_cloud = torch.zeros((b_total, int(num_points), 3), dtype=torch.float32, device=pts.device)
    out_mask = torch.zeros((b_total, int(num_points)), dtype=torch.bool, device=pts.device)
    if k_max == 0:
        return out_cloud, out_mask

    if b_total * k_max > 12_000_000:
        return None

    s_rand = pt_rand[s_orig.long()].float().contiguous()
    packed_loc = torch.zeros((b_total, k_max, 3), dtype=torch.float32, device=pts.device)
    packed_key = torch.zeros((b_total, k_max), dtype=torch.int64, device=pts.device)
    _sphere_shell_fill_grid_kernel[(b_total,)](
        c_c,
        r_c,
        s_pts,
        s_orig,
        s_rand,
        cell_starts,
        cell_ends,
        packed_loc,
        packed_key,
        k_max,
        r2,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P=128,
    )

    cnt_col = cnt.long().unsqueeze(1)
    slots_full = torch.arange(int(num_points), device=pts.device).unsqueeze(0)
    valid_slot = slots_full < cnt_col
    k_eff = min(int(num_points), k_max)
    top_idx = packed_key.topk(k_eff, dim=1, largest=True).indices
    clamped_slots = slots_full.clamp(max=max(k_eff - 1, 0)).expand(b_total, -1)
    sel_idx = top_idx.gather(1, clamped_slots)
    gathered = torch.gather(packed_loc, 1, sel_idx.unsqueeze(-1).expand(-1, -1, 3))
    out_cloud = gathered * valid_slot.unsqueeze(-1).to(packed_loc.dtype)
    out_mask = valid_slot
    return out_cloud, out_mask


def crop_gtg2_dual_boxes_triton(
    pts: torch.Tensor,
    centers: torch.Tensor,
    rots: torch.Tensor,
    half_ext: torch.Tensor,
    outer_ext: torch.Tensor,
    radii_safe: torch.Tensor,
    *,
    cap_in: int,
    cap_out: int,
    shift_x: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Bit-exact 3D spatial-grid CSR + fused SoA FPS dual-box cropper for GtG2 / GE-HGN."""
    if not can_use_triton_crops(pts):
        return None
    b_total = int(centers.shape[0])
    m_pts = int(pts.shape[0])
    total_cap = int(cap_in) + int(cap_out)
    if b_total == 0 or m_pts == 0 or total_cap <= 0 or m_pts >= 0x7FFFFFFF:
        return None
    if cap_in > 4096 or cap_out > 4096:
        return None

    cell_f = float(radii_safe.max().item())
    if cell_f <= 0.0:
        return None
    grid_pack = _build_uniform_grid_csr(pts, cell_f)
    if grid_pack is None:
        return None
    s_pts, s_orig, cell_starts, cell_ends, xmin, ymin, zmin, gx, gy, gz = grid_pack
    inv_cell = 1.0 / cell_f

    dev = pts.device
    c_c = centers.float().contiguous()
    r_c = rots.float().contiguous()
    h_c = half_ext.float().contiguous()
    o_c = outer_ext.float().contiguous()

    cnt_in = torch.empty((b_total,), dtype=torch.int32, device=dev)
    cnt_out = torch.empty((b_total,), dtype=torch.int32, device=dev)
    _dual_box_count_grid_kernel[(b_total,)](
        c_c,
        r_c,
        h_c,
        o_c,
        s_pts,
        cell_starts,
        cell_ends,
        cnt_in,
        cnt_out,
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P=128,
        num_warps=4,
    )

    stats = torch.stack(
        (
            cnt_in.max().to(torch.int64),
            cnt_out.max().to(torch.int64),
            cnt_in.sum(dtype=torch.int64),
            cnt_out.sum(dtype=torch.int64),
        )
    ).tolist()
    k_max_in, k_max_out, tot_in, tot_out = (
        int(stats[0]),
        int(stats[1]),
        int(stats[2]),
        int(stats[3]),
    )

    out_cloud = torch.zeros((b_total, total_cap, 5), dtype=torch.float32, device=dev)
    tot_slots = torch.arange(total_cap, device=dev, dtype=torch.int32).unsqueeze(0)
    n_tot = cnt_in.clamp(max=int(cap_in)) + cnt_out.clamp(max=int(cap_out))
    out_mask = (tot_slots < n_tot.unsqueeze(1)) | (tot_slots == 0)
    if (tot_in == 0 or cap_in <= 0) and (tot_out == 0 or cap_out <= 0):
        return out_cloud, out_mask

    store_in = tot_in > 0 and cap_in > 0
    store_out = tot_out > 0 and cap_out > 0
    offs_in = (
        torch.cumsum(cnt_in.to(torch.int64), dim=0) - cnt_in.to(torch.int64)
        if store_in
        else torch.zeros((b_total,), dtype=torch.int64, device=dev)
    )
    offs_out = (
        torch.cumsum(cnt_out.to(torch.int64), dim=0) - cnt_out.to(torch.int64)
        if store_out
        else torch.zeros((b_total,), dtype=torch.int64, device=dev)
    )

    in_sz = max(1, tot_in if store_in else 1)
    out_sz = max(1, tot_out if store_out else 1)
    in_x = torch.empty((in_sz,), dtype=torch.float32, device=dev)
    in_y = torch.empty((in_sz,), dtype=torch.float32, device=dev)
    in_z = torch.empty((in_sz,), dtype=torch.float32, device=dev)
    in_orig = torch.empty((in_sz,), dtype=torch.int32, device=dev)
    out_x = torch.empty((out_sz,), dtype=torch.float32, device=dev)
    out_y = torch.empty((out_sz,), dtype=torch.float32, device=dev)
    out_z = torch.empty((out_sz,), dtype=torch.float32, device=dev)
    out_orig = torch.empty((out_sz,), dtype=torch.int32, device=dev)

    _dual_box_fill_csr_kernel[(b_total,)](
        c_c,
        r_c,
        h_c,
        o_c,
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        offs_in,
        offs_out,
        in_x,
        in_y,
        in_z,
        in_orig,
        out_x,
        out_y,
        out_z,
        out_orig,
        float(shift_x),
        xmin,
        ymin,
        zmin,
        inv_cell,
        gx,
        gy,
        gz,
        BLOCK_P=128,
        STORE_IN=store_in,
        STORE_OUT=store_out,
        num_warps=4,
    )

    dummy_ids = torch.empty((1,), dtype=torch.int32, device=dev)

    def _dispatch_select(
        cnts: torch.Tensor,
        offs: torch.Tensor,
        cx_p: torch.Tensor,
        cy_p: torch.Tensor,
        cz_p: torch.Tensor,
        co_p: torch.Tensor,
        k_max: int,
        budget: int,
        is_inner: bool,
    ) -> None:
        if k_max <= 0 or budget <= 0:
            return
        block_b = triton.next_power_of_2(max(16, int(budget)))
        if k_max <= 2048:
            block_k = triton.next_power_of_2(max(16, k_max))
            _dual_box_select_csr_small_kernel[(b_total,)](
                dummy_ids,
                offs,
                cnts,
                cnt_in,
                cx_p,
                cy_p,
                cz_p,
                co_p,
                out_cloud,
                int(cap_in),
                int(budget),
                int(total_cap),
                BLOCK_B=block_b,
                BLOCK_K=block_k,
                IS_INNER=is_inner,
                HAS_ROW_IDS=False,
                num_warps=4 if block_k <= 1024 else 8,
            )
            return

        # Rare dense frames (`k_max > 2048`): run small rows in register tiles and huge rows via tiled FPS
        small_ids = (
            torch.nonzero((cnts > 0) & (cnts <= 2048), as_tuple=False).squeeze(1).to(torch.int32)
        )
        n_small = int(small_ids.numel())
        if n_small > 0:
            small_k_max = int(cnts[small_ids.long()].max().item())
            blk_k = triton.next_power_of_2(max(16, small_k_max))
            _dual_box_select_csr_small_kernel[(n_small,)](
                small_ids,
                offs,
                cnts,
                cnt_in,
                cx_p,
                cy_p,
                cz_p,
                co_p,
                out_cloud,
                int(cap_in),
                int(budget),
                int(total_cap),
                BLOCK_B=block_b,
                BLOCK_K=blk_k,
                IS_INNER=is_inner,
                HAS_ROW_IDS=True,
                num_warps=4 if blk_k <= 1024 else 8,
            )

        big_ids = torch.nonzero(cnts > 2048, as_tuple=False).squeeze(1).to(torch.int32)
        n_big = int(big_ids.numel())
        if n_big > 0:
            big_cnts = cnts[big_ids.long()].to(torch.int64)
            ws_offs = torch.cumsum(big_cnts, dim=0) - big_cnts
            ws_tot = int(big_cnts.sum().item())
            closest_ws = torch.empty((ws_tot,), dtype=torch.float32, device=dev)
            _dual_box_select_csr_tiled_kernel[(n_big,)](
                big_ids,
                offs,
                cnts,
                cnt_in,
                ws_offs,
                closest_ws,
                cx_p,
                cy_p,
                cz_p,
                co_p,
                out_cloud,
                int(cap_in),
                int(budget),
                int(total_cap),
                BLOCK_T=1024,
                IS_INNER=is_inner,
                num_warps=4,
            )

    if store_in:
        _dispatch_select(cnt_in, offs_in, in_x, in_y, in_z, in_orig, k_max_in, int(cap_in), True)
    if store_out:
        _dispatch_select(
            cnt_out, offs_out, out_x, out_y, out_z, out_orig, k_max_out, int(cap_out), False
        )
    return out_cloud, out_mask


def crop_gtg2_dual_boxes_zerosync_triton(
    pts: torch.Tensor,
    poses_t: torch.Tensor,
    *,
    gripper_depth: float,
    gripper_height: float,
    bound_size: float,
    cap_in: int,
    cap_out: int,
    slack: float = 2e-3,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Zero-sync bit-exact 3D periodic spatial-hash dual-box cropper for GtG2 / GE-HGN."""
    if not can_use_triton_crops(pts) or not poses_t.is_cuda:
        return None
    b_total = int(poses_t.shape[0])
    m_pts = int(pts.shape[0])
    c_in = int(cap_in)
    c_out = int(cap_out)
    total_cap = c_in + c_out
    if (
        b_total == 0
        or m_pts == 0
        or total_cap <= 0
        or b_total > 2048
        or m_pts >= 0x7FFFFFFF
        or c_in > 1024
        or c_out > 1024
        or total_cap > 2048
    ):
        return None

    dev = pts.device
    pts_c = pts.float().contiguous()
    poses_c = poses_t.float().contiguous()
    g_depth = float(gripper_depth)
    g_height = float(gripper_height)
    b_pad = float(bound_size)
    shift_x = 0.5 * g_depth

    centers = torch.empty((b_total, 3), dtype=torch.float32, device=dev)
    rots = torch.empty((b_total, 9), dtype=torch.float32, device=dev)
    half_ext = torch.empty((b_total, 3), dtype=torch.float32, device=dev)
    outer_ext = torch.empty((b_total, 3), dtype=torch.float32, device=dev)
    cell_f = torch.zeros((1,), dtype=torch.float32, device=dev)
    _dual_box_prep_poses_kernel[(triton.cdiv(b_total, 128),)](
        poses_c,
        centers,
        rots,
        half_ext,
        outer_ext,
        cell_f,
        b_total,
        g_depth,
        g_height,
        b_pad,
        float(slack),
        BLOCK_B=128,
        num_warps=4,
    )

    n_buckets = 16384
    pt_bkt = torch.empty((m_pts,), dtype=torch.int32, device=dev)
    counts = torch.zeros((n_buckets,), dtype=torch.int32, device=dev)
    _hash_grid_count_kernel[(triton.cdiv(m_pts, 256),)](
        pts_c,
        cell_f,
        pt_bkt,
        counts,
        m_pts,
        BLOCK_M=256,
        num_warps=4,
    )
    cell_ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    cell_starts = cell_ends - counts
    write_pos = cell_starts.clone()
    s_pts = torch.empty((m_pts, 3), dtype=torch.float32, device=dev)
    s_orig = torch.empty((m_pts,), dtype=torch.int32, device=dev)
    _hash_grid_scatter_kernel[(triton.cdiv(m_pts, 256),)](
        pts_c,
        pt_bkt,
        write_pos,
        s_pts,
        s_orig,
        m_pts,
        BLOCK_M=256,
        num_warps=4,
    )

    k_scratch = 2048 if b_total <= 1024 else 1024
    in_buf = torch.empty((b_total, 4, k_scratch), dtype=torch.float32, device=dev)
    out_buf = torch.empty((b_total, 4, k_scratch), dtype=torch.float32, device=dev)
    cnt_in = torch.empty((b_total,), dtype=torch.int32, device=dev)
    cnt_out = torch.empty((b_total,), dtype=torch.int32, device=dev)
    overflow_flag = torch.zeros((1,), dtype=torch.int32, device=dev)
    out_mask = torch.empty((b_total, total_cap), dtype=torch.bool, device=dev)
    block_cap = triton.next_power_of_2(max(16, total_cap))
    _dual_box_scan_buf_hash_kernel[(b_total,)](
        centers,
        rots,
        half_ext,
        outer_ext,
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        cell_f,
        in_buf,
        out_buf,
        cnt_in,
        cnt_out,
        overflow_flag,
        out_mask,
        shift_x,
        c_in,
        c_out,
        total_cap,
        K_SCRATCH=k_scratch,
        BLOCK_P=128,
        BLOCK_CAP=block_cap,
        num_warps=4,
    )

    out_cloud = torch.zeros((b_total, total_cap, 5), dtype=torch.float32, device=dev)
    block_b = triton.next_power_of_2(max(16, max(c_in, c_out)))
    _dual_box_fps_fast_hash_kernel[(b_total, 2)](
        in_buf,
        out_buf,
        cnt_in,
        cnt_out,
        out_cloud,
        c_in,
        c_out,
        total_cap,
        K_SCRATCH=k_scratch,
        BLOCK_B=block_b,
        num_warps=4,
    )
    _dual_box_fps_overflow_hash_kernel[(b_total, 2)](
        overflow_flag,
        cnt_in,
        cnt_out,
        centers,
        rots,
        half_ext,
        outer_ext,
        s_pts,
        s_orig,
        cell_starts,
        cell_ends,
        cell_f,
        out_cloud,
        shift_x,
        c_in,
        c_out,
        total_cap,
        K_SCRATCH=k_scratch,
        BLOCK_P=128,
        num_warps=4,
    )
    return out_cloud, out_mask
