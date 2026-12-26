"""Fused Triton CUDA Vector-Neuron (`VNLeakyReLU`) forward & exact analytic backward.

Operates on contiguous `(..., 3, C)` tensors with exact equivalence to upstream
`Edge-Grasp-Network/models/vn_pointnetpp.py::VNLeakyReLU` while avoiding 8
intermediate `(E, C, 3)` allocations and 14 kernel launches per layer.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from genre.kernels.runtime import (
    choose_reduction_grid_blocks,
    is_triton_disabled_by_env,
)

_USE_TRITON_VN: bool = True
_VN_EPS: float = 1e-7


def can_use_triton_vn(x: Tensor) -> bool:
    return bool(
        _USE_TRITON_VN
        and not is_triton_disabled_by_env()
        and triton is not None
        and x.is_cuda
        and torch.version.hip is None
    )


if triton is not None:

    @triton.jit
    def _dot3_torch_sum_order(a0, a1, a2, b0, b1, b2):
        """Exact IEEE-754 `((a0*b0) + (a1*b1)) + (a2*b2)` matching PyTorch CUDA strided `(a*b).sum(2)` bit-for-bit."""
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
            args=[a0, a1, a2, b0, b1, b2],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _sub_mul_rn(a, b, c):
        """Exact non-FMA IEEE-754 `a - (b * c)` matching PyTorch eager rounding."""
        return tl.inline_asm_elementwise(
            asm=("{.reg .f32 %t0;mul.rn.f32 %t0, $2, $3;sub.rn.f32 $0, $1, %t0;}"),
            constraints="=f,f,f,f",
            args=[a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _vn_lrelu_fwd_kernel(
        x_ptr,
        d_ptr,
        y_ptr,
        M,
        C,
        neg_slope,
        eps,
        PACKED_PD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused exact-IEEE-754 VNLeakyReLU forward tiled over `(BLOCK_M, 3, BLOCK_C)` (supports packed `[p, d]`)."""
        m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (m[:, None] < M) & (c[None, :] < C)
        c64 = tl.cast(C, tl.int64)
        y_base = m[:, None].to(tl.int64) * (3 * c64) + c[None, :].to(tl.int64)

        if PACKED_PD:
            s64 = 2 * c64
            x_base = m[:, None].to(tl.int64) * (3 * s64) + c[None, :].to(tl.int64)
            x0 = tl.load(x_ptr + x_base + 0 * s64, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_base + 1 * s64, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 2 * s64, mask=mask, other=0.0).to(tl.float32)
            d0 = tl.load(x_ptr + x_base + 0 * s64 + c64, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(x_ptr + x_base + 1 * s64 + c64, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(x_ptr + x_base + 2 * s64 + c64, mask=mask, other=0.0).to(tl.float32)
        else:
            x0 = tl.load(x_ptr + y_base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + y_base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + y_base + 2 * c64, mask=mask, other=0.0).to(tl.float32)
            d0 = tl.load(d_ptr + y_base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(d_ptr + y_base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(d_ptr + y_base + 2 * c64, mask=mask, other=0.0).to(tl.float32)

        dot = _dot3_torch_sum_order(x0, x1, x2, d0, d1, d2)
        dn2 = _dot3_torch_sum_order(d0, d1, d2, d0, d1, d2) + eps
        ratio = tl.div_rn(dot, dn2)
        neg = dot < 0.0
        p0 = _sub_mul_rn(x0, ratio, d0)
        p1 = _sub_mul_rn(x1, ratio, d1)
        p2 = _sub_mul_rn(x2, ratio, d2)
        a = 1.0 - neg_slope
        y0 = tl.where(neg, neg_slope * x0 + a * p0, x0)
        y1 = tl.where(neg, neg_slope * x1 + a * p1, x1)
        y2 = tl.where(neg, neg_slope * x2 + a * p2, x2)

        tl.store(y_ptr + y_base + 0 * c64, y0, mask=mask)
        tl.store(y_ptr + y_base + 1 * c64, y1, mask=mask)
        tl.store(y_ptr + y_base + 2 * c64, y2, mask=mask)

    @triton.jit
    def _vn_lrelu_bwd_kernel(
        gy_ptr,
        x_ptr,
        d_ptr,
        gx_ptr,
        gd_ptr,
        M,
        C,
        neg_slope,
        eps,
        PACKED_PD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Exact analytic VNLeakyReLU backward tiled over `(BLOCK_M, 3, BLOCK_C)` (supports packed `[p, d]`)."""
        m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (m[:, None] < M) & (c[None, :] < C)
        c64 = tl.cast(C, tl.int64)
        base = m[:, None].to(tl.int64) * (3 * c64) + c[None, :].to(tl.int64)

        gy0 = tl.load(gy_ptr + base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
        gy1 = tl.load(gy_ptr + base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
        gy2 = tl.load(gy_ptr + base + 2 * c64, mask=mask, other=0.0).to(tl.float32)

        if PACKED_PD:
            s64 = 2 * c64
            pd_base = m[:, None].to(tl.int64) * (3 * s64) + c[None, :].to(tl.int64)
            x0 = tl.load(x_ptr + pd_base + 0 * s64, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + pd_base + 1 * s64, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + pd_base + 2 * s64, mask=mask, other=0.0).to(tl.float32)
            d0 = tl.load(x_ptr + pd_base + 0 * s64 + c64, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(x_ptr + pd_base + 1 * s64 + c64, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(x_ptr + pd_base + 2 * s64 + c64, mask=mask, other=0.0).to(tl.float32)
        else:
            x0 = tl.load(x_ptr + base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base + 2 * c64, mask=mask, other=0.0).to(tl.float32)
            d0 = tl.load(d_ptr + base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(d_ptr + base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(d_ptr + base + 2 * c64, mask=mask, other=0.0).to(tl.float32)

        dot = x0 * d0 + x1 * d1 + x2 * d2
        neg = dot < 0.0
        dn2 = d0 * d0 + d1 * d1 + d2 * d2 + eps
        inv_dn2 = 1.0 / dn2
        alpha = dot * inv_dn2
        g_dot_d = gy0 * d0 + gy1 * d1 + gy2 * d2
        a = 1.0 - neg_slope
        coef_g = a * g_dot_d * inv_dn2
        coef_a = a * alpha

        gx0 = tl.where(neg, gy0 - coef_g * d0, gy0)
        gx1 = tl.where(neg, gy1 - coef_g * d1, gy1)
        gx2 = tl.where(neg, gy2 - coef_g * d2, gy2)

        gd0 = tl.where(neg, -coef_a * gy0 - coef_g * (x0 - 2.0 * alpha * d0), 0.0)
        gd1 = tl.where(neg, -coef_a * gy1 - coef_g * (x1 - 2.0 * alpha * d1), 0.0)
        gd2 = tl.where(neg, -coef_a * gy2 - coef_g * (x2 - 2.0 * alpha * d2), 0.0)

        if PACKED_PD:
            s64 = 2 * c64
            pd_base = m[:, None].to(tl.int64) * (3 * s64) + c[None, :].to(tl.int64)
            tl.store(gx_ptr + pd_base + 0 * s64, gx0, mask=mask)
            tl.store(gx_ptr + pd_base + 1 * s64, gx1, mask=mask)
            tl.store(gx_ptr + pd_base + 2 * s64, gx2, mask=mask)
            tl.store(gx_ptr + pd_base + 0 * s64 + c64, gd0, mask=mask)
            tl.store(gx_ptr + pd_base + 1 * s64 + c64, gd1, mask=mask)
            tl.store(gx_ptr + pd_base + 2 * s64 + c64, gd2, mask=mask)
        else:
            tl.store(gx_ptr + base + 0 * c64, gx0, mask=mask)
            tl.store(gx_ptr + base + 1 * c64, gx1, mask=mask)
            tl.store(gx_ptr + base + 2 * c64, gx2, mask=mask)
            tl.store(gd_ptr + base + 0 * c64, gd0, mask=mask)
            tl.store(gd_ptr + base + 1 * c64, gd1, mask=mask)
            tl.store(gd_ptr + base + 2 * c64, gd2, mask=mask)

    @triton.jit
    def _vn_edge_lrelu_fwd_kernel(
        src_e_ptr,
        dst_e_ptr,
        src_d_ptr,
        dst_d_ptr,
        nb_ptr,
        y_ptr,
        C_n,
        K,
        C,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        BLOCK_MK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused gather-sub + exact VNLeakyReLU forward: never materializes `(C_n, K, 3, C)` `e_in` or `d_in`."""
        row = tl.program_id(0) * BLOCK_MK + tl.arange(0, BLOCK_MK)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        n_rows = C_n * K
        vr = row < n_rows
        vc = c < C
        mask = vr[:, None] & vc[None, :]

        n_i = row // K
        nb = tl.load(nb_ptr + row, mask=vr, other=0).to(tl.int64)
        c64 = tl.cast(C, tl.int64)
        se_base = nb[:, None] * (3 * c64) + c[None, :].to(tl.int64)
        de_base = n_i[:, None].to(tl.int64) * (3 * c64) + c[None, :].to(tl.int64)

        x0 = tl.load(src_e_ptr + se_base + 0 * c64, mask=mask, other=0.0).to(tl.float32) - tl.load(
            dst_e_ptr + de_base + 0 * c64, mask=mask, other=0.0
        ).to(tl.float32)
        x1 = tl.load(src_e_ptr + se_base + 1 * c64, mask=mask, other=0.0).to(tl.float32) - tl.load(
            dst_e_ptr + de_base + 1 * c64, mask=mask, other=0.0
        ).to(tl.float32)
        x2 = tl.load(src_e_ptr + se_base + 2 * c64, mask=mask, other=0.0).to(tl.float32) - tl.load(
            dst_e_ptr + de_base + 2 * c64, mask=mask, other=0.0
        ).to(tl.float32)

        if SHARE_DIR:
            sd_base = nb[:, None] * 3
            dd_base = n_i[:, None].to(tl.int64) * 3
            d0 = tl.load(src_d_ptr + sd_base + 0, mask=vr[:, None], other=0.0).to(
                tl.float32
            ) - tl.load(dst_d_ptr + dd_base + 0, mask=vr[:, None], other=0.0).to(tl.float32)
            d1 = tl.load(src_d_ptr + sd_base + 1, mask=vr[:, None], other=0.0).to(
                tl.float32
            ) - tl.load(dst_d_ptr + dd_base + 1, mask=vr[:, None], other=0.0).to(tl.float32)
            d2 = tl.load(src_d_ptr + sd_base + 2, mask=vr[:, None], other=0.0).to(
                tl.float32
            ) - tl.load(dst_d_ptr + dd_base + 2, mask=vr[:, None], other=0.0).to(tl.float32)
        else:
            d0 = tl.load(src_d_ptr + se_base + 0 * c64, mask=mask, other=0.0).to(
                tl.float32
            ) - tl.load(dst_d_ptr + de_base + 0 * c64, mask=mask, other=0.0).to(tl.float32)
            d1 = tl.load(src_d_ptr + se_base + 1 * c64, mask=mask, other=0.0).to(
                tl.float32
            ) - tl.load(dst_d_ptr + de_base + 1 * c64, mask=mask, other=0.0).to(tl.float32)
            d2 = tl.load(src_d_ptr + se_base + 2 * c64, mask=mask, other=0.0).to(
                tl.float32
            ) - tl.load(dst_d_ptr + de_base + 2 * c64, mask=mask, other=0.0).to(tl.float32)

        dot = _dot3_torch_sum_order(x0, x1, x2, d0, d1, d2)
        dn2 = _dot3_torch_sum_order(d0, d1, d2, d0, d1, d2) + eps
        ratio = tl.div_rn(dot, dn2)
        neg = dot < 0.0
        p0 = _sub_mul_rn(x0, ratio, d0)
        p1 = _sub_mul_rn(x1, ratio, d1)
        p2 = _sub_mul_rn(x2, ratio, d2)
        a = 1.0 - neg_slope
        y0 = tl.where(neg, neg_slope * x0 + a * p0, x0)
        y1 = tl.where(neg, neg_slope * x1 + a * p1, x1)
        y2 = tl.where(neg, neg_slope * x2 + a * p2, x2)

        y_base = row[:, None].to(tl.int64) * (3 * c64) + c[None, :].to(tl.int64)
        tl.store(y_ptr + y_base + 0 * c64, y0, mask=mask)
        tl.store(y_ptr + y_base + 1 * c64, y1, mask=mask)
        tl.store(y_ptr + y_base + 2 * c64, y2, mask=mask)

    @triton.jit
    def _vn_edge_lrelu_bwd_kernel(
        gy_ptr,
        src_e_ptr,
        dst_e_ptr,
        src_d_ptr,
        dst_d_ptr,
        nb_ptr,
        g_src_e_ptr,
        g_dst_e_ptr,
        g_src_d_ptr,
        g_dst_d_ptr,
        K,
        C,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused exact analytic VN-edge backward: recomputes `e, d` on the fly, zero saved edge tensors."""
        n_i = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)
        de_base = n_i * (3 * c64) + c_i64

        de0 = tl.load(dst_e_ptr + de_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
        de1 = tl.load(dst_e_ptr + de_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
        de2 = tl.load(dst_e_ptr + de_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

        if SHARE_DIR:
            dd_base = n_i * 3
            dd0 = tl.load(dst_d_ptr + dd_base + 0).to(tl.float32)
            dd1 = tl.load(dst_d_ptr + dd_base + 1).to(tl.float32)
            dd2 = tl.load(dst_d_ptr + dd_base + 2).to(tl.float32)
        else:
            dd0 = tl.load(dst_d_ptr + de_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            dd1 = tl.load(dst_d_ptr + de_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            dd2 = tl.load(dst_d_ptr + de_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

        acc_de0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_de1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_de2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dd0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dd1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dd2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        a = 1.0 - neg_slope
        k = 0
        while k < K:
            row = n_i * K + k
            nb = tl.load(nb_ptr + row).to(tl.int64)
            se_base = nb * (3 * c64) + c_i64
            gy_base = row * (3 * c64) + c_i64

            gy0 = tl.load(gy_ptr + gy_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            gy1 = tl.load(gy_ptr + gy_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            gy2 = tl.load(gy_ptr + gy_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

            x0 = tl.load(src_e_ptr + se_base + 0 * c64, mask=vc, other=0.0).to(tl.float32) - de0
            x1 = tl.load(src_e_ptr + se_base + 1 * c64, mask=vc, other=0.0).to(tl.float32) - de1
            x2 = tl.load(src_e_ptr + se_base + 2 * c64, mask=vc, other=0.0).to(tl.float32) - de2

            if SHARE_DIR:
                sd_base = nb * 3
                d0 = tl.load(src_d_ptr + sd_base + 0).to(tl.float32) - dd0
                d1 = tl.load(src_d_ptr + sd_base + 1).to(tl.float32) - dd1
                d2 = tl.load(src_d_ptr + sd_base + 2).to(tl.float32) - dd2
            else:
                d0 = tl.load(src_d_ptr + se_base + 0 * c64, mask=vc, other=0.0).to(tl.float32) - dd0
                d1 = tl.load(src_d_ptr + se_base + 1 * c64, mask=vc, other=0.0).to(tl.float32) - dd1
                d2 = tl.load(src_d_ptr + se_base + 2 * c64, mask=vc, other=0.0).to(tl.float32) - dd2

            dot = x0 * d0 + x1 * d1 + x2 * d2
            neg = dot < 0.0
            dn2 = d0 * d0 + d1 * d1 + d2 * d2 + eps
            inv_dn2 = 1.0 / dn2
            alpha = dot * inv_dn2
            g_dot_d = gy0 * d0 + gy1 * d1 + gy2 * d2
            coef_g = a * g_dot_d * inv_dn2
            coef_a = a * alpha

            gx0 = tl.where(neg, gy0 - coef_g * d0, gy0)
            gx1 = tl.where(neg, gy1 - coef_g * d1, gy1)
            gx2 = tl.where(neg, gy2 - coef_g * d2, gy2)

            gd0 = tl.where(neg, -coef_a * gy0 - coef_g * (x0 - 2.0 * alpha * d0), 0.0)
            gd1 = tl.where(neg, -coef_a * gy1 - coef_g * (x1 - 2.0 * alpha * d1), 0.0)
            gd2 = tl.where(neg, -coef_a * gy2 - coef_g * (x2 - 2.0 * alpha * d2), 0.0)

            acc_de0 -= gx0
            acc_de1 -= gx1
            acc_de2 -= gx2
            acc_dd0 -= gd0
            acc_dd1 -= gd1
            acc_dd2 -= gd2

            tl.atomic_add(g_src_e_ptr + se_base + 0 * c64, gx0, mask=vc)
            tl.atomic_add(g_src_e_ptr + se_base + 1 * c64, gx1, mask=vc)
            tl.atomic_add(g_src_e_ptr + se_base + 2 * c64, gx2, mask=vc)

            if SHARE_DIR:
                sd_base = nb * 3
                tl.atomic_add(g_src_d_ptr + sd_base + 0, tl.sum(tl.where(vc, gd0, 0.0), axis=0))
                tl.atomic_add(g_src_d_ptr + sd_base + 1, tl.sum(tl.where(vc, gd1, 0.0), axis=0))
                tl.atomic_add(g_src_d_ptr + sd_base + 2, tl.sum(tl.where(vc, gd2, 0.0), axis=0))
            else:
                tl.atomic_add(g_src_d_ptr + se_base + 0 * c64, gd0, mask=vc)
                tl.atomic_add(g_src_d_ptr + se_base + 1 * c64, gd1, mask=vc)
                tl.atomic_add(g_src_d_ptr + se_base + 2 * c64, gd2, mask=vc)
            k += 1

        tl.store(g_dst_e_ptr + de_base + 0 * c64, acc_de0, mask=vc)
        tl.store(g_dst_e_ptr + de_base + 1 * c64, acc_de1, mask=vc)
        tl.store(g_dst_e_ptr + de_base + 2 * c64, acc_de2, mask=vc)
        if SHARE_DIR:
            dd_base = n_i * 3
            tl.atomic_add(g_dst_d_ptr + dd_base + 0, tl.sum(tl.where(vc, acc_dd0, 0.0), axis=0))
            tl.atomic_add(g_dst_d_ptr + dd_base + 1, tl.sum(tl.where(vc, acc_dd1, 0.0), axis=0))
            tl.atomic_add(g_dst_d_ptr + dd_base + 2, tl.sum(tl.where(vc, acc_dd2, 0.0), axis=0))
        else:
            tl.store(g_dst_d_ptr + de_base + 0 * c64, acc_dd0, mask=vc)
            tl.store(g_dst_d_ptr + de_base + 1 * c64, acc_dd1, mask=vc)
            tl.store(g_dst_d_ptr + de_base + 2 * c64, acc_dd2, mask=vc)

    @triton.jit
    def _vn_dot_argmax_gather_fwd_kernel(
        e_ptr,
        d_ptr,
        valid_ptr,
        out_ptr,
        bk_ptr,
        K,
        C,
        HAS_VALID: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused VNMaxPool over `(C_n, K, 3, C)`: exact `dot >= best_dot` (last-index tie) + direct gather."""
        n_i = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)

        best_dot = tl.full((BLOCK_C,), -3.4028235e38, dtype=tl.float32)
        best_k = tl.zeros((BLOCK_C,), dtype=tl.int32)
        win0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        win1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        win2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        k = 0
        while k < K:
            row = n_i * K + k
            is_v = True
            if HAS_VALID:
                is_v = tl.load(valid_ptr + row) != 0
            if is_v:
                base = row * (3 * c64) + c_i64
                e0 = tl.load(e_ptr + base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                e1 = tl.load(e_ptr + base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                e2 = tl.load(e_ptr + base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
                d0 = tl.load(d_ptr + base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                d1 = tl.load(d_ptr + base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                d2 = tl.load(d_ptr + base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
                dot = _dot3_torch_sum_order(e0, e1, e2, d0, d1, d2)
                better = dot >= best_dot
                best_dot = tl.where(better, dot, best_dot)
                best_k = tl.where(better, k, best_k)
                win0 = tl.where(better, e0, win0)
                win1 = tl.where(better, e1, win1)
                win2 = tl.where(better, e2, win2)
            k += 1

        out_base = n_i * (3 * c64) + c_i64
        tl.store(out_ptr + out_base + 0 * c64, win0, mask=vc)
        tl.store(out_ptr + out_base + 1 * c64, win1, mask=vc)
        tl.store(out_ptr + out_base + 2 * c64, win2, mask=vc)
        tl.store(bk_ptr + n_i * c64 + c_i64, best_k.to(tl.int8), mask=vc)

    @triton.jit
    def _vn_maxpool_scatter_bwd_kernel(
        gp_ptr,
        bk_ptr,
        ge_ptr,
        C_n,
        K,
        C,
        BLOCK_MK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Coalesced zero-atomic backward for VNMaxPool gather: writes `gp` at `k == best_k`, `0` elsewhere."""
        row = tl.program_id(0) * BLOCK_MK + tl.arange(0, BLOCK_MK)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        n_rows = C_n * K
        vr = row < n_rows
        vc = c < C
        mask = vr[:, None] & vc[None, :]

        n_i = (row // K).to(tl.int64)
        k_i = (row % K).to(tl.int8)
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)

        bk = tl.load(bk_ptr + n_i[:, None] * c64 + c_i64[None, :], mask=mask, other=-1)
        hit = mask & (bk == k_i[:, None])

        gp_base = n_i[:, None] * (3 * c64) + c_i64[None, :]
        g0 = tl.load(gp_ptr + gp_base + 0 * c64, mask=hit, other=0.0)
        g1 = tl.load(gp_ptr + gp_base + 1 * c64, mask=hit, other=0.0)
        g2 = tl.load(gp_ptr + gp_base + 2 * c64, mask=hit, other=0.0)

        ge_base = row[:, None].to(tl.int64) * (3 * c64) + c_i64[None, :]
        tl.store(ge_ptr + ge_base + 0 * c64, g0, mask=mask)
        tl.store(ge_ptr + ge_base + 1 * c64, g1, mask=mask)
        tl.store(ge_ptr + ge_base + 2 * c64, g2, mask=mask)

    @triton.jit
    def _vn_edge_conv_maxpool_fwd_kernel(
        src_e_ptr,
        dst_e_ptr,
        src_d_ptr,
        dst_d_ptr,
        nb_ptr,
        valid_ptr,
        w2_ptr,
        wdir_ptr,
        out_ptr,
        bk_ptr,
        K: tl.constexpr,
        C: tl.constexpr,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        HAS_VALID: tl.constexpr,
        SAVE_BK: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Mega-fused VNEdgeConv+VNMaxPool forward: zero e_in/d_in/e_act/e_out/d_pool HBM traffic."""
        n_i = tl.program_id(0).to(tl.int64)
        offs_k = tl.arange(0, 16)
        offs_c = tl.arange(0, C)
        mk = offs_k < K
        c64 = tl.cast(C, tl.int64)
        c_i64 = offs_c.to(tl.int64)

        de_base = n_i * (3 * c64) + c_i64
        de0 = tl.load(dst_e_ptr + de_base + 0 * c64).to(tl.float32)
        de1 = tl.load(dst_e_ptr + de_base + 1 * c64).to(tl.float32)
        de2 = tl.load(dst_e_ptr + de_base + 2 * c64).to(tl.float32)

        nb = tl.load(nb_ptr + n_i * K + offs_k, mask=mk, other=0).to(tl.int64)
        se_base = nb[:, None] * (3 * c64) + c_i64[None, :]
        x0 = (
            tl.load(src_e_ptr + se_base + 0 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
            - de0[None, :]
        )
        x1 = (
            tl.load(src_e_ptr + se_base + 1 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
            - de1[None, :]
        )
        x2 = (
            tl.load(src_e_ptr + se_base + 2 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
            - de2[None, :]
        )

        if SHARE_DIR:
            dd_base = n_i * 3
            dd0 = tl.load(dst_d_ptr + dd_base + 0).to(tl.float32)
            dd1 = tl.load(dst_d_ptr + dd_base + 1).to(tl.float32)
            dd2 = tl.load(dst_d_ptr + dd_base + 2).to(tl.float32)
            sd_base = nb[:, None] * 3
            d0 = tl.load(src_d_ptr + sd_base + 0, mask=mk[:, None], other=0.0).to(tl.float32) - dd0
            d1 = tl.load(src_d_ptr + sd_base + 1, mask=mk[:, None], other=0.0).to(tl.float32) - dd1
            d2 = tl.load(src_d_ptr + sd_base + 2, mask=mk[:, None], other=0.0).to(tl.float32) - dd2
        else:
            dd0 = tl.load(dst_d_ptr + de_base + 0 * c64).to(tl.float32)
            dd1 = tl.load(dst_d_ptr + de_base + 1 * c64).to(tl.float32)
            dd2 = tl.load(dst_d_ptr + de_base + 2 * c64).to(tl.float32)
            d0 = (
                tl.load(src_d_ptr + se_base + 0 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                - dd0[None, :]
            )
            d1 = (
                tl.load(src_d_ptr + se_base + 1 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                - dd1[None, :]
            )
            d2 = (
                tl.load(src_d_ptr + se_base + 2 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                - dd2[None, :]
            )

        dot = _dot3_torch_sum_order(x0, x1, x2, d0, d1, d2)
        dn2 = _dot3_torch_sum_order(d0, d1, d2, d0, d1, d2) + eps
        ratio = tl.div_rn(dot, dn2)
        neg = dot < 0.0
        p0 = _sub_mul_rn(x0, ratio, d0)
        p1 = _sub_mul_rn(x1, ratio, d1)
        p2 = _sub_mul_rn(x2, ratio, d2)
        a = 1.0 - neg_slope
        ea0 = tl.where(neg, neg_slope * x0 + a * p0, x0).to(w2_ptr.dtype.element_ty)
        ea1 = tl.where(neg, neg_slope * x1 + a * p1, x1).to(w2_ptr.dtype.element_ty)
        ea2 = tl.where(neg, neg_slope * x2 + a * p2, x2).to(w2_ptr.dtype.element_ty)

        w2t = tl.load(w2_ptr + c_i64[None, :] * c64 + c_i64[:, None])
        if DOT_IEEE:
            e0_q = tl.dot(ea0, w2t, input_precision="ieee").to(w2_ptr.dtype.element_ty)
            e1_q = tl.dot(ea1, w2t, input_precision="ieee").to(w2_ptr.dtype.element_ty)
            e2_q = tl.dot(ea2, w2t, input_precision="ieee").to(w2_ptr.dtype.element_ty)
        else:
            e0_q = tl.dot(ea0, w2t).to(w2_ptr.dtype.element_ty)
            e1_q = tl.dot(ea1, w2t).to(w2_ptr.dtype.element_ty)
            e2_q = tl.dot(ea2, w2t).to(w2_ptr.dtype.element_ty)

        wdt = tl.load(wdir_ptr + c_i64[None, :] * c64 + c_i64[:, None])
        if DOT_IEEE:
            dp0 = (
                tl.dot(e0_q, wdt, input_precision="ieee").to(w2_ptr.dtype.element_ty).to(tl.float32)
            )
            dp1 = (
                tl.dot(e1_q, wdt, input_precision="ieee").to(w2_ptr.dtype.element_ty).to(tl.float32)
            )
            dp2 = (
                tl.dot(e2_q, wdt, input_precision="ieee").to(w2_ptr.dtype.element_ty).to(tl.float32)
            )
        else:
            dp0 = tl.dot(e0_q, wdt).to(w2_ptr.dtype.element_ty).to(tl.float32)
            dp1 = tl.dot(e1_q, wdt).to(w2_ptr.dtype.element_ty).to(tl.float32)
            dp2 = tl.dot(e2_q, wdt).to(w2_ptr.dtype.element_ty).to(tl.float32)

        e0 = e0_q.to(tl.float32)
        e1 = e1_q.to(tl.float32)
        e2 = e2_q.to(tl.float32)
        pdot = _dot3_torch_sum_order(e0, e1, e2, dp0, dp1, dp2)
        if HAS_VALID:
            v = (tl.load(valid_ptr + n_i * K + offs_k, mask=mk, other=0) != 0) & mk
            pdot = tl.where(v[:, None], pdot, -3.4028235e38)
            valid_k = v
        else:
            pdot = tl.where(mk[:, None], pdot, -3.4028235e38)
            valid_k = mk

        max_dot = tl.max(pdot, axis=0)
        is_max = (pdot == max_dot[None, :]) & valid_k[:, None]
        best_k = tl.max(tl.where(is_max, offs_k[:, None], -1), axis=0)
        win_mask = offs_k[:, None] == best_k[None, :]
        win0 = tl.sum(tl.where(win_mask, e0, 0.0), axis=0)
        win1 = tl.sum(tl.where(win_mask, e1, 0.0), axis=0)
        win2 = tl.sum(tl.where(win_mask, e2, 0.0), axis=0)

        out_base = n_i * (3 * c64) + c_i64
        tl.store(out_ptr + out_base + 0 * c64, win0)
        tl.store(out_ptr + out_base + 1 * c64, win1)
        tl.store(out_ptr + out_base + 2 * c64, win2)
        if SAVE_BK:
            tl.store(bk_ptr + n_i * c64 + c_i64, best_k.to(tl.int8))

    @triton.jit
    def _vn_sparse_ge_w2_bwd_kernel(
        gp_ptr,
        bk_ptr,
        w2_ptr,
        gy_ptr,
        node_offset,
        K: tl.constexpr,
        C: tl.constexpr,
        BLOCK_CI: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Fused `gy = sparse_scatter(gp, best_k) @ W2`: zero `ge` HBM traffic."""
        n_loc = tl.program_id(0).to(tl.int64)
        n_g = n_loc + node_offset
        pid_ci = tl.program_id(1)
        offs_k = tl.arange(0, 16)
        offs_co = tl.arange(0, C)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mk = offs_k < K
        mci = offs_ci < C
        c64 = tl.cast(C, tl.int64)

        bk = tl.load(bk_ptr + n_g * c64 + offs_co.to(tl.int64))
        hit = offs_k[:, None] == bk[None, :]
        gp_base = n_g * (3 * c64) + offs_co.to(tl.int64)
        gp0 = tl.load(gp_ptr + gp_base + 0 * c64).to(w2_ptr.dtype.element_ty)
        gp1 = tl.load(gp_ptr + gp_base + 1 * c64).to(w2_ptr.dtype.element_ty)
        gp2 = tl.load(gp_ptr + gp_base + 2 * c64).to(w2_ptr.dtype.element_ty)

        zero = tl.zeros((16, C), dtype=w2_ptr.dtype.element_ty)
        ge0 = tl.where(hit, gp0[None, :], zero)
        ge1 = tl.where(hit, gp1[None, :], zero)
        ge2 = tl.where(hit, gp2[None, :], zero)

        w2 = tl.load(
            w2_ptr + offs_co[:, None].to(tl.int64) * c64 + offs_ci[None, :].to(tl.int64),
            mask=mci[None, :],
            other=0.0,
        )
        if DOT_IEEE:
            gy0 = tl.dot(ge0, w2, input_precision="ieee")
            gy1 = tl.dot(ge1, w2, input_precision="ieee")
            gy2 = tl.dot(ge2, w2, input_precision="ieee")
        else:
            gy0 = tl.dot(ge0, w2)
            gy1 = tl.dot(ge1, w2)
            gy2 = tl.dot(ge2, w2)

        gy_base = (
            n_loc * (K * 3 * c64)
            + offs_k[:, None].to(tl.int64) * (3 * c64)
            + offs_ci[None, :].to(tl.int64)
        )
        mstore = mk[:, None] & mci[None, :]
        tl.store(gy_ptr + gy_base + 0 * c64, gy0, mask=mstore)
        tl.store(gy_ptr + gy_base + 1 * c64, gy1, mask=mstore)
        tl.store(gy_ptr + gy_base + 2 * c64, gy2, mask=mstore)

    @triton.jit
    def _vn_edge_conv_maxpool_pos_fwd_kernel(
        se_ptr,
        sd_ptr,
        pos_ptr,
        wp_ptr,
        wdp_ptr,
        nb_ptr,
        valid_ptr,
        w2_ptr,
        wdir_ptr,
        out_ptr,
        bk_ptr,
        K: tl.constexpr,
        C: tl.constexpr,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        HAS_VALID: tl.constexpr,
        SAVE_BK: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Mega-fused VNEdgeConv+VNMaxPool forward on BF16 `(S_e, S_d)` + FP32 `(pos, w_p, w_dp)` (zero `dst_e`/`dst_d`)."""
        n_i = tl.program_id(0).to(tl.int64)
        offs_k = tl.arange(0, 16)
        offs_c = tl.arange(0, C)
        mk = offs_k < K
        c64 = tl.cast(C, tl.int64)
        c_i64 = offs_c.to(tl.int64)

        pn0 = tl.load(pos_ptr + n_i * 3 + 0).to(tl.float32)
        pn1 = tl.load(pos_ptr + n_i * 3 + 1).to(tl.float32)
        pn2 = tl.load(pos_ptr + n_i * 3 + 2).to(tl.float32)
        wp = tl.load(wp_ptr + c_i64).to(tl.float32)

        nb = tl.load(nb_ptr + n_i * K + offs_k, mask=mk, other=0).to(tl.int64)
        dp0 = tl.load(pos_ptr + nb * 3 + 0, mask=mk, other=0.0).to(tl.float32) - pn0
        dp1 = tl.load(pos_ptr + nb * 3 + 1, mask=mk, other=0.0).to(tl.float32) - pn1
        dp2 = tl.load(pos_ptr + nb * 3 + 2, mask=mk, other=0.0).to(tl.float32) - pn2

        se_base = nb[:, None] * (3 * c64) + c_i64[None, :]
        x0 = (
            tl.load(se_ptr + se_base + 0 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
            + dp0[:, None] * wp[None, :]
        )
        x1 = (
            tl.load(se_ptr + se_base + 1 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
            + dp1[:, None] * wp[None, :]
        )
        x2 = (
            tl.load(se_ptr + se_base + 2 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
            + dp2[:, None] * wp[None, :]
        )

        if SHARE_DIR:
            wdp0 = tl.load(wdp_ptr).to(tl.float32)
            sd_base = nb * 3
            d0 = (tl.load(sd_ptr + sd_base + 0, mask=mk, other=0.0).to(tl.float32) + dp0 * wdp0)[
                :, None
            ]
            d1 = (tl.load(sd_ptr + sd_base + 1, mask=mk, other=0.0).to(tl.float32) + dp1 * wdp0)[
                :, None
            ]
            d2 = (tl.load(sd_ptr + sd_base + 2, mask=mk, other=0.0).to(tl.float32) + dp2 * wdp0)[
                :, None
            ]
        else:
            wdp = tl.load(wdp_ptr + c_i64).to(tl.float32)
            d0 = (
                tl.load(sd_ptr + se_base + 0 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                + dp0[:, None] * wdp[None, :]
            )
            d1 = (
                tl.load(sd_ptr + se_base + 1 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                + dp1[:, None] * wdp[None, :]
            )
            d2 = (
                tl.load(sd_ptr + se_base + 2 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                + dp2[:, None] * wdp[None, :]
            )

        dot = _dot3_torch_sum_order(x0, x1, x2, d0, d1, d2)
        dn2 = _dot3_torch_sum_order(d0, d1, d2, d0, d1, d2) + eps
        ratio = tl.div_rn(dot, dn2)
        neg = dot < 0.0
        p0 = _sub_mul_rn(x0, ratio, d0)
        p1 = _sub_mul_rn(x1, ratio, d1)
        p2 = _sub_mul_rn(x2, ratio, d2)
        a = 1.0 - neg_slope
        ea0 = tl.where(neg, neg_slope * x0 + a * p0, x0).to(w2_ptr.dtype.element_ty)
        ea1 = tl.where(neg, neg_slope * x1 + a * p1, x1).to(w2_ptr.dtype.element_ty)
        ea2 = tl.where(neg, neg_slope * x2 + a * p2, x2).to(w2_ptr.dtype.element_ty)

        w2t = tl.load(w2_ptr + c_i64[None, :] * c64 + c_i64[:, None])
        if DOT_IEEE:
            e0_q = tl.dot(ea0, w2t, input_precision="ieee").to(w2_ptr.dtype.element_ty)
            e1_q = tl.dot(ea1, w2t, input_precision="ieee").to(w2_ptr.dtype.element_ty)
            e2_q = tl.dot(ea2, w2t, input_precision="ieee").to(w2_ptr.dtype.element_ty)
        else:
            e0_q = tl.dot(ea0, w2t).to(w2_ptr.dtype.element_ty)
            e1_q = tl.dot(ea1, w2t).to(w2_ptr.dtype.element_ty)
            e2_q = tl.dot(ea2, w2t).to(w2_ptr.dtype.element_ty)

        wdt = tl.load(wdir_ptr + c_i64[None, :] * c64 + c_i64[:, None])
        if DOT_IEEE:
            dp_0 = (
                tl.dot(e0_q, wdt, input_precision="ieee").to(w2_ptr.dtype.element_ty).to(tl.float32)
            )
            dp_1 = (
                tl.dot(e1_q, wdt, input_precision="ieee").to(w2_ptr.dtype.element_ty).to(tl.float32)
            )
            dp_2 = (
                tl.dot(e2_q, wdt, input_precision="ieee").to(w2_ptr.dtype.element_ty).to(tl.float32)
            )
        else:
            dp_0 = tl.dot(e0_q, wdt).to(w2_ptr.dtype.element_ty).to(tl.float32)
            dp_1 = tl.dot(e1_q, wdt).to(w2_ptr.dtype.element_ty).to(tl.float32)
            dp_2 = tl.dot(e2_q, wdt).to(w2_ptr.dtype.element_ty).to(tl.float32)

        e0 = e0_q.to(tl.float32)
        e1 = e1_q.to(tl.float32)
        e2 = e2_q.to(tl.float32)
        pdot = _dot3_torch_sum_order(e0, e1, e2, dp_0, dp_1, dp_2)
        if HAS_VALID:
            v = (tl.load(valid_ptr + n_i * K + offs_k, mask=mk, other=0) != 0) & mk
            pdot = tl.where(v[:, None], pdot, -3.4028235e38)
            valid_k = v
        else:
            pdot = tl.where(mk[:, None], pdot, -3.4028235e38)
            valid_k = mk

        max_dot = tl.max(pdot, axis=0)
        is_max = (pdot == max_dot[None, :]) & valid_k[:, None]
        best_k = tl.max(tl.where(is_max, offs_k[:, None], -1), axis=0)
        win_mask = offs_k[:, None] == best_k[None, :]
        win0 = tl.sum(tl.where(win_mask, e0, 0.0), axis=0)
        win1 = tl.sum(tl.where(win_mask, e1, 0.0), axis=0)
        win2 = tl.sum(tl.where(win_mask, e2, 0.0), axis=0)

        out_base = n_i * (3 * c64) + c_i64
        tl.store(out_ptr + out_base + 0 * c64, win0)
        tl.store(out_ptr + out_base + 1 * c64, win1)
        tl.store(out_ptr + out_base + 2 * c64, win2)
        if SAVE_BK:
            tl.store(bk_ptr + n_i * c64 + c_i64, best_k.to(tl.int8))

    @triton.jit
    def _vn_edge_bwd_rev_pos_kernel(
        buf_ptr,
        se_ptr,
        sd_ptr,
        pos_ptr,
        wp_ptr,
        wdp_ptr,
        rev_off_ptr,
        rev_cnt_ptr,
        rev_edge_ptr,
        g_se_ptr,
        g_sd_ptr,
        g_wp_ptr,
        g_wdp_ptr,
        node_offset,
        K: tl.constexpr,
        C: tl.constexpr,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        SHARDS: tl.constexpr,
    ):
        """Single-pass zero-atomic rev-CSR VNEdgeConv backward for `(g_se, g_sd, g_wp, g_wdp)` reading L2 `buf`."""
        j_loc = tl.program_id(0).to(tl.int64)
        j = j_loc + node_offset
        c = tl.arange(0, C)
        c64 = tl.cast(C, tl.int64)
        ci64 = c.to(tl.int64)
        j_base = j * (3 * c64) + ci64

        se0 = tl.load(se_ptr + j_base + 0 * c64).to(tl.float32)
        se1 = tl.load(se_ptr + j_base + 1 * c64).to(tl.float32)
        se2 = tl.load(se_ptr + j_base + 2 * c64).to(tl.float32)
        if SHARE_DIR:
            sd0 = tl.load(sd_ptr + j * 3 + 0).to(tl.float32)
            sd1 = tl.load(sd_ptr + j * 3 + 1).to(tl.float32)
            sd2 = tl.load(sd_ptr + j * 3 + 2).to(tl.float32)
            wdp = tl.load(wdp_ptr).to(tl.float32)
        else:
            sd0 = tl.load(sd_ptr + j_base + 0 * c64).to(tl.float32)
            sd1 = tl.load(sd_ptr + j_base + 1 * c64).to(tl.float32)
            sd2 = tl.load(sd_ptr + j_base + 2 * c64).to(tl.float32)
            wdp = tl.load(wdp_ptr + ci64).to(tl.float32)

        pj0 = tl.load(pos_ptr + j * 3 + 0).to(tl.float32)
        pj1 = tl.load(pos_ptr + j * 3 + 1).to(tl.float32)
        pj2 = tl.load(pos_ptr + j * 3 + 2).to(tl.float32)
        wp = tl.load(wp_ptr + ci64).to(tl.float32)

        acc_se0 = tl.zeros((C,), dtype=tl.float32)
        acc_se1 = tl.zeros((C,), dtype=tl.float32)
        acc_se2 = tl.zeros((C,), dtype=tl.float32)
        acc_sd0 = tl.zeros((C,), dtype=tl.float32)
        acc_sd1 = tl.zeros((C,), dtype=tl.float32)
        acc_sd2 = tl.zeros((C,), dtype=tl.float32)
        acc_wp = tl.zeros((C,), dtype=tl.float32)
        acc_wdp = tl.zeros((C,), dtype=tl.float32)

        off = tl.load(rev_off_ptr + j).to(tl.int64)
        cnt = tl.load(rev_cnt_ptr + j).to(tl.int32)
        a = 1.0 - neg_slope
        r = 0
        while r < cnt:
            e = tl.load(rev_edge_ptr + off + r).to(tl.int64)
            n = e // K
            dp0 = pj0 - tl.load(pos_ptr + n * 3 + 0).to(tl.float32)
            dp1 = pj1 - tl.load(pos_ptr + n * 3 + 1).to(tl.float32)
            dp2 = pj2 - tl.load(pos_ptr + n * 3 + 2).to(tl.float32)

            gy_base = (e - node_offset * K) * (3 * c64) + ci64
            gy0 = tl.load(buf_ptr + gy_base + 0 * c64).to(tl.float32)
            gy1 = tl.load(buf_ptr + gy_base + 1 * c64).to(tl.float32)
            gy2 = tl.load(buf_ptr + gy_base + 2 * c64).to(tl.float32)

            x0 = se0 + dp0 * wp
            x1 = se1 + dp1 * wp
            x2 = se2 + dp2 * wp
            d0 = sd0 + dp0 * wdp
            d1 = sd1 + dp1 * wdp
            d2 = sd2 + dp2 * wdp

            dot = x0 * d0 + x1 * d1 + x2 * d2
            neg = dot < 0.0
            inv_dn2 = 1.0 / (d0 * d0 + d1 * d1 + d2 * d2 + eps)
            alpha = dot * inv_dn2
            coef_g = a * (gy0 * d0 + gy1 * d1 + gy2 * d2) * inv_dn2
            coef_a = a * alpha

            gx0 = tl.where(neg, gy0 - coef_g * d0, gy0)
            gx1 = tl.where(neg, gy1 - coef_g * d1, gy1)
            gx2 = tl.where(neg, gy2 - coef_g * d2, gy2)
            gd0 = tl.where(neg, -coef_a * gy0 - coef_g * (x0 - 2.0 * alpha * d0), 0.0)
            gd1 = tl.where(neg, -coef_a * gy1 - coef_g * (x1 - 2.0 * alpha * d1), 0.0)
            gd2 = tl.where(neg, -coef_a * gy2 - coef_g * (x2 - 2.0 * alpha * d2), 0.0)

            acc_se0 += gx0
            acc_se1 += gx1
            acc_se2 += gx2
            acc_sd0 += gd0
            acc_sd1 += gd1
            acc_sd2 += gd2
            acc_wp += gx0 * dp0 + gx1 * dp1 + gx2 * dp2
            acc_wdp += gd0 * dp0 + gd1 * dp1 + gd2 * dp2
            r += 1

        tl.store(g_se_ptr + j_base + 0 * c64, acc_se0)
        tl.store(g_se_ptr + j_base + 1 * c64, acc_se1)
        tl.store(g_se_ptr + j_base + 2 * c64, acc_se2)
        slot = j_loc & (SHARDS - 1)
        tl.atomic_add(g_wp_ptr + slot * c64 + ci64, acc_wp)
        if SHARE_DIR:
            tl.store(g_sd_ptr + j * 3 + 0, tl.sum(acc_sd0))
            tl.store(g_sd_ptr + j * 3 + 1, tl.sum(acc_sd1))
            tl.store(g_sd_ptr + j * 3 + 2, tl.sum(acc_sd2))
            tl.atomic_add(g_wdp_ptr + slot, tl.sum(acc_wdp))
        else:
            tl.store(g_sd_ptr + j_base + 0 * c64, acc_sd0)
            tl.store(g_sd_ptr + j_base + 1 * c64, acc_sd1)
            tl.store(g_sd_ptr + j_base + 2 * c64, acc_sd2)
            tl.atomic_add(g_wdp_ptr + slot * c64 + ci64, acc_wdp)

    @triton.jit
    def _vn_sparse_grad_w2_pos_kernel(
        gp_ptr,
        bk_ptr,
        se_ptr,
        sd_ptr,
        pos_ptr,
        wp_ptr,
        wdp_ptr,
        nb_ptr,
        gw2_part_ptr,
        N,
        NODES_PER_CTA,
        K: tl.constexpr,
        C: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_CI: tl.constexpr,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Zero-`buf` online sparse `grad_w2` on BF16 `(S_e, S_d)` + FP32 `(pos, w_p, w_dp)`."""
        pid_g = tl.program_id(0)
        pid_co = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_k = tl.arange(0, 16)
        offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mk = offs_k < K
        c64 = tl.cast(C, tl.int64)
        co64 = offs_co.to(tl.int64)
        ci64 = offs_ci.to(tl.int64)

        n_st = pid_g * NODES_PER_CTA
        n_ed = tl.minimum(n_st + NODES_PER_CTA, N)
        acc = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)
        out_ty = gp_ptr.dtype.element_ty
        zero_ge = tl.zeros((BLOCK_CO, 16), dtype=out_ty)
        wp = tl.load(wp_ptr + ci64).to(tl.float32)
        wdp = (
            tl.load(wdp_ptr).to(tl.float32) if SHARE_DIR else tl.load(wdp_ptr + ci64).to(tl.float32)
        )
        a = 1.0 - neg_slope

        for n in range(n_st, n_ed):
            n64 = tl.cast(n, tl.int64)
            bk = tl.load(bk_ptr + n64 * c64 + co64)
            hit = bk[:, None] == offs_k[None, :]
            gp_base = n64 * (3 * c64) + co64
            gp0 = tl.load(gp_ptr + gp_base + 0 * c64).to(out_ty)
            gp1 = tl.load(gp_ptr + gp_base + 1 * c64).to(out_ty)
            gp2 = tl.load(gp_ptr + gp_base + 2 * c64).to(out_ty)

            pn0 = tl.load(pos_ptr + n64 * 3 + 0).to(tl.float32)
            pn1 = tl.load(pos_ptr + n64 * 3 + 1).to(tl.float32)
            pn2 = tl.load(pos_ptr + n64 * 3 + 2).to(tl.float32)
            nb = tl.load(nb_ptr + n64 * K + offs_k, mask=mk, other=0).to(tl.int64)
            dp0 = tl.load(pos_ptr + nb * 3 + 0, mask=mk, other=0.0).to(tl.float32) - pn0
            dp1 = tl.load(pos_ptr + nb * 3 + 1, mask=mk, other=0.0).to(tl.float32) - pn1
            dp2 = tl.load(pos_ptr + nb * 3 + 2, mask=mk, other=0.0).to(tl.float32) - pn2

            se_base = nb[:, None] * (3 * c64) + ci64[None, :]
            x0 = (
                tl.load(se_ptr + se_base + 0 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                + dp0[:, None] * wp[None, :]
            )
            x1 = (
                tl.load(se_ptr + se_base + 1 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                + dp1[:, None] * wp[None, :]
            )
            x2 = (
                tl.load(se_ptr + se_base + 2 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                + dp2[:, None] * wp[None, :]
            )

            if SHARE_DIR:
                sd_base = nb * 3
                d0 = (tl.load(sd_ptr + sd_base + 0, mask=mk, other=0.0).to(tl.float32) + dp0 * wdp)[
                    :, None
                ]
                d1 = (tl.load(sd_ptr + sd_base + 1, mask=mk, other=0.0).to(tl.float32) + dp1 * wdp)[
                    :, None
                ]
                d2 = (tl.load(sd_ptr + sd_base + 2, mask=mk, other=0.0).to(tl.float32) + dp2 * wdp)[
                    :, None
                ]
            else:
                d0 = (
                    tl.load(sd_ptr + se_base + 0 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                    + dp0[:, None] * wdp[None, :]
                )
                d1 = (
                    tl.load(sd_ptr + se_base + 1 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                    + dp1[:, None] * wdp[None, :]
                )
                d2 = (
                    tl.load(sd_ptr + se_base + 2 * c64, mask=mk[:, None], other=0.0).to(tl.float32)
                    + dp2[:, None] * wdp[None, :]
                )

            dot = x0 * d0 + x1 * d1 + x2 * d2
            scale = tl.where(dot < 0.0, a * dot / (d0 * d0 + d1 * d1 + d2 * d2 + eps), 0.0)
            ea0 = tl.where(mk[:, None], x0 - scale * d0, 0.0).to(out_ty)
            ea1 = tl.where(mk[:, None], x1 - scale * d1, 0.0).to(out_ty)
            ea2 = tl.where(mk[:, None], x2 - scale * d2, 0.0).to(out_ty)

            ge0 = tl.where(hit, gp0[:, None], zero_ge)
            ge1 = tl.where(hit, gp1[:, None], zero_ge)
            ge2 = tl.where(hit, gp2[:, None], zero_ge)
            if DOT_IEEE:
                acc = tl.dot(ge0, ea0, acc, input_precision="ieee")
                acc = tl.dot(ge1, ea1, acc, input_precision="ieee")
                acc = tl.dot(ge2, ea2, acc, input_precision="ieee")
            else:
                acc = tl.dot(ge0, ea0, acc)
                acc = tl.dot(ge1, ea1, acc)
                acc = tl.dot(ge2, ea2, acc)

        out_base = pid_g.to(tl.int64) * (c64 * c64) + co64[:, None] * c64 + ci64[None, :]
        tl.store(gw2_part_ptr + out_base, acc)

    @triton.jit
    def _vn_sparse_grad_w2_kernel(
        gp_ptr,
        bk_ptr,
        ea_ptr,
        gw2_part_ptr,
        node_offset,
        C_n,
        NODES_PER_CTA,
        K: tl.constexpr,
        C: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_CI: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Fused `grad_w2 += sparse_scatter(gp, best_k)^T @ e_act` accumulated across chunks."""
        pid_g = tl.program_id(0)
        pid_co = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_k = tl.arange(0, 16)
        offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mk = offs_k < K
        c64 = tl.cast(C, tl.int64)

        n_st = pid_g * NODES_PER_CTA
        n_ed = tl.minimum(n_st + NODES_PER_CTA, C_n)
        acc = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)
        zero_ge = tl.zeros((BLOCK_CO, 16), dtype=ea_ptr.dtype.element_ty)

        for n_loc in range(n_st, n_ed):
            n_loc64 = tl.cast(n_loc, tl.int64)
            n_g = n_loc64 + node_offset
            bk = tl.load(bk_ptr + n_g * c64 + offs_co.to(tl.int64))
            hit = bk[:, None] == offs_k[None, :]
            gp_base = n_g * (3 * c64) + offs_co.to(tl.int64)
            gp0 = tl.load(gp_ptr + gp_base + 0 * c64).to(ea_ptr.dtype.element_ty)
            gp1 = tl.load(gp_ptr + gp_base + 1 * c64).to(ea_ptr.dtype.element_ty)
            gp2 = tl.load(gp_ptr + gp_base + 2 * c64).to(ea_ptr.dtype.element_ty)

            ea_base = (
                n_loc64 * (K * 3 * c64)
                + offs_k[:, None].to(tl.int64) * (3 * c64)
                + offs_ci[None, :].to(tl.int64)
            )
            ea0 = tl.load(ea_ptr + ea_base + 0 * c64, mask=mk[:, None], other=0.0)
            ea1 = tl.load(ea_ptr + ea_base + 1 * c64, mask=mk[:, None], other=0.0)
            ea2 = tl.load(ea_ptr + ea_base + 2 * c64, mask=mk[:, None], other=0.0)

            ge0 = tl.where(hit, gp0[:, None], zero_ge)
            ge1 = tl.where(hit, gp1[:, None], zero_ge)
            ge2 = tl.where(hit, gp2[:, None], zero_ge)
            if DOT_IEEE:
                acc = tl.dot(ge0, ea0, acc, input_precision="ieee")
                acc = tl.dot(ge1, ea1, acc, input_precision="ieee")
                acc = tl.dot(ge2, ea2, acc, input_precision="ieee")
            else:
                acc = tl.dot(ge0, ea0, acc)
                acc = tl.dot(ge1, ea1, acc)
                acc = tl.dot(ge2, ea2, acc)

        out_base = (
            pid_g.to(tl.int64) * (c64 * c64)
            + offs_co[:, None].to(tl.int64) * c64
            + offs_ci[None, :].to(tl.int64)
        )
        prev = tl.load(gw2_part_ptr + out_base)
        tl.store(gw2_part_ptr + out_base, prev + acc)

    @triton.jit
    def _vn_edge_lrelu_bwd_dst_kernel(
        gy_ptr,
        src_e_ptr,
        dst_e_ptr,
        src_d_ptr,
        dst_d_ptr,
        nb_ptr,
        valid_ptr,
        g_dst_e_ptr,
        g_dst_d_ptr,
        node_offset,
        K,
        C,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        HAS_VALID: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic destination-node backward pass over local chunk `gy`."""
        n_loc = tl.program_id(0).to(tl.int64)
        n_g = n_loc + node_offset
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)
        de_base = n_g * (3 * c64) + c_i64

        de0 = tl.load(dst_e_ptr + de_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
        de1 = tl.load(dst_e_ptr + de_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
        de2 = tl.load(dst_e_ptr + de_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
        if SHARE_DIR:
            dd_base = n_g * 3
            dd0 = tl.load(dst_d_ptr + dd_base + 0).to(tl.float32)
            dd1 = tl.load(dst_d_ptr + dd_base + 1).to(tl.float32)
            dd2 = tl.load(dst_d_ptr + dd_base + 2).to(tl.float32)
        else:
            dd0 = tl.load(dst_d_ptr + de_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            dd1 = tl.load(dst_d_ptr + de_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            dd2 = tl.load(dst_d_ptr + de_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

        acc_de0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_de1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_de2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dd0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dd1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dd2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        a = 1.0 - neg_slope
        k = 0
        while k < K:
            is_v = True
            if HAS_VALID:
                is_v = tl.load(valid_ptr + n_g * K + k) != 0
            if is_v:
                nb = tl.load(nb_ptr + n_g * K + k).to(tl.int64)
                se_base = nb * (3 * c64) + c_i64
                gy_base = (n_loc * K + k) * (3 * c64) + c_i64

                gy0 = tl.load(gy_ptr + gy_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                gy1 = tl.load(gy_ptr + gy_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                gy2 = tl.load(gy_ptr + gy_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

                x0 = tl.load(src_e_ptr + se_base + 0 * c64, mask=vc, other=0.0).to(tl.float32) - de0
                x1 = tl.load(src_e_ptr + se_base + 1 * c64, mask=vc, other=0.0).to(tl.float32) - de1
                x2 = tl.load(src_e_ptr + se_base + 2 * c64, mask=vc, other=0.0).to(tl.float32) - de2
                if SHARE_DIR:
                    sd_base = nb * 3
                    d0 = tl.load(src_d_ptr + sd_base + 0).to(tl.float32) - dd0
                    d1 = tl.load(src_d_ptr + sd_base + 1).to(tl.float32) - dd1
                    d2 = tl.load(src_d_ptr + sd_base + 2).to(tl.float32) - dd2
                else:
                    d0 = (
                        tl.load(src_d_ptr + se_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                        - dd0
                    )
                    d1 = (
                        tl.load(src_d_ptr + se_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                        - dd1
                    )
                    d2 = (
                        tl.load(src_d_ptr + se_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
                        - dd2
                    )

                dot = x0 * d0 + x1 * d1 + x2 * d2
                neg = dot < 0.0
                inv_dn2 = 1.0 / (d0 * d0 + d1 * d1 + d2 * d2 + eps)
                alpha = dot * inv_dn2
                g_dot_d = gy0 * d0 + gy1 * d1 + gy2 * d2
                coef_g = a * g_dot_d * inv_dn2
                coef_a = a * alpha

                acc_de0 -= tl.where(neg, gy0 - coef_g * d0, gy0)
                acc_de1 -= tl.where(neg, gy1 - coef_g * d1, gy1)
                acc_de2 -= tl.where(neg, gy2 - coef_g * d2, gy2)
                acc_dd0 -= tl.where(neg, -coef_a * gy0 - coef_g * (x0 - 2.0 * alpha * d0), 0.0)
                acc_dd1 -= tl.where(neg, -coef_a * gy1 - coef_g * (x1 - 2.0 * alpha * d1), 0.0)
                acc_dd2 -= tl.where(neg, -coef_a * gy2 - coef_g * (x2 - 2.0 * alpha * d2), 0.0)
            k += 1

        tl.store(g_dst_e_ptr + de_base + 0 * c64, acc_de0, mask=vc)
        tl.store(g_dst_e_ptr + de_base + 1 * c64, acc_de1, mask=vc)
        tl.store(g_dst_e_ptr + de_base + 2 * c64, acc_de2, mask=vc)
        if SHARE_DIR:
            dd_base = n_g * 3
            tl.atomic_add(g_dst_d_ptr + dd_base + 0, tl.sum(tl.where(vc, acc_dd0, 0.0), axis=0))
            tl.atomic_add(g_dst_d_ptr + dd_base + 1, tl.sum(tl.where(vc, acc_dd1, 0.0), axis=0))
            tl.atomic_add(g_dst_d_ptr + dd_base + 2, tl.sum(tl.where(vc, acc_dd2, 0.0), axis=0))
        else:
            tl.store(g_dst_d_ptr + de_base + 0 * c64, acc_dd0, mask=vc)
            tl.store(g_dst_d_ptr + de_base + 1 * c64, acc_dd1, mask=vc)
            tl.store(g_dst_d_ptr + de_base + 2 * c64, acc_dd2, mask=vc)

    @triton.jit
    def _vn_edge_lrelu_bwd_src_rev_kernel(
        gy_ptr,
        src_e_ptr,
        dst_e_ptr,
        src_d_ptr,
        dst_d_ptr,
        rev_off_ptr,
        rev_cnt_ptr,
        rev_edge_ptr,
        g_src_e_ptr,
        g_src_d_ptr,
        node_offset,
        K,
        C,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic source-node backward pass using valid-only intra-ball reverse CSR."""
        j_loc = tl.program_id(0).to(tl.int64)
        j_g = j_loc + node_offset
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)
        se_base = j_g * (3 * c64) + c_i64

        se0 = tl.load(src_e_ptr + se_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
        se1 = tl.load(src_e_ptr + se_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
        se2 = tl.load(src_e_ptr + se_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
        if SHARE_DIR:
            sd_base = j_g * 3
            sd0 = tl.load(src_d_ptr + sd_base + 0).to(tl.float32)
            sd1 = tl.load(src_d_ptr + sd_base + 1).to(tl.float32)
            sd2 = tl.load(src_d_ptr + sd_base + 2).to(tl.float32)
        else:
            sd0 = tl.load(src_d_ptr + se_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            sd1 = tl.load(src_d_ptr + se_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            sd2 = tl.load(src_d_ptr + se_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

        acc_se0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_se1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_se2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_sd0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_sd1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_sd2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        off = tl.load(rev_off_ptr + j_g).to(tl.int64)
        cnt = tl.load(rev_cnt_ptr + j_g).to(tl.int32)
        a = 1.0 - neg_slope
        t = 0
        while t < cnt:
            edge_g = tl.load(rev_edge_ptr + off + t).to(tl.int64)
            i_g = edge_g // K
            k_i = edge_g % K
            i_loc = i_g - node_offset
            de_base = i_g * (3 * c64) + c_i64
            gy_base = (i_loc * K + k_i) * (3 * c64) + c_i64

            gy0 = tl.load(gy_ptr + gy_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            gy1 = tl.load(gy_ptr + gy_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            gy2 = tl.load(gy_ptr + gy_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

            x0 = se0 - tl.load(dst_e_ptr + de_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            x1 = se1 - tl.load(dst_e_ptr + de_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            x2 = se2 - tl.load(dst_e_ptr + de_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
            if SHARE_DIR:
                dd_base = i_g * 3
                d0 = sd0 - tl.load(dst_d_ptr + dd_base + 0).to(tl.float32)
                d1 = sd1 - tl.load(dst_d_ptr + dd_base + 1).to(tl.float32)
                d2 = sd2 - tl.load(dst_d_ptr + dd_base + 2).to(tl.float32)
            else:
                d0 = sd0 - tl.load(dst_d_ptr + de_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                d1 = sd1 - tl.load(dst_d_ptr + de_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                d2 = sd2 - tl.load(dst_d_ptr + de_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

            dot = x0 * d0 + x1 * d1 + x2 * d2
            neg = dot < 0.0
            inv_dn2 = 1.0 / (d0 * d0 + d1 * d1 + d2 * d2 + eps)
            alpha = dot * inv_dn2
            g_dot_d = gy0 * d0 + gy1 * d1 + gy2 * d2
            coef_g = a * g_dot_d * inv_dn2
            coef_a = a * alpha

            acc_se0 += tl.where(neg, gy0 - coef_g * d0, gy0)
            acc_se1 += tl.where(neg, gy1 - coef_g * d1, gy1)
            acc_se2 += tl.where(neg, gy2 - coef_g * d2, gy2)
            acc_sd0 += tl.where(neg, -coef_a * gy0 - coef_g * (x0 - 2.0 * alpha * d0), 0.0)
            acc_sd1 += tl.where(neg, -coef_a * gy1 - coef_g * (x1 - 2.0 * alpha * d1), 0.0)
            acc_sd2 += tl.where(neg, -coef_a * gy2 - coef_g * (x2 - 2.0 * alpha * d2), 0.0)
            t += 1

        tl.store(g_src_e_ptr + se_base + 0 * c64, acc_se0, mask=vc)
        tl.store(g_src_e_ptr + se_base + 1 * c64, acc_se1, mask=vc)
        tl.store(g_src_e_ptr + se_base + 2 * c64, acc_se2, mask=vc)
        if SHARE_DIR:
            sd_base = j_g * 3
            tl.atomic_add(g_src_d_ptr + sd_base + 0, tl.sum(tl.where(vc, acc_sd0, 0.0), axis=0))
            tl.atomic_add(g_src_d_ptr + sd_base + 1, tl.sum(tl.where(vc, acc_sd1, 0.0), axis=0))
            tl.atomic_add(g_src_d_ptr + sd_base + 2, tl.sum(tl.where(vc, acc_sd2, 0.0), axis=0))
        else:
            tl.store(g_src_d_ptr + se_base + 0 * c64, acc_sd0, mask=vc)
            tl.store(g_src_d_ptr + se_base + 1 * c64, acc_sd1, mask=vc)
            tl.store(g_src_d_ptr + se_base + 2 * c64, acc_sd2, mask=vc)

    @triton.jit
    def _vn_ball_max_pool_csr_fwd_kernel(
        x_ptr,
        d_ptr,
        off_ptr,
        cnt_ptr,
        out_ptr,
        bnode_ptr,
        C,
        SAVE_IDX: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-pass CSR VNMaxPool over `(N_nodes, 3, C)` -> `(n_balls, 3, C)` with exact last-index tie."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)

        off = tl.load(off_ptr + b).to(tl.int64)
        cnt = tl.load(cnt_ptr + b).to(tl.int32)

        best_dot = tl.full((BLOCK_C,), -3.4028235e38, dtype=tl.float32)
        best_n = tl.full((BLOCK_C,), -1, dtype=tl.int32)
        win0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        win1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        win2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        t = 0
        while t < cnt:
            node = off + t
            base = node * (3 * c64) + c_i64
            x0 = tl.load(x_ptr + base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
            d0 = tl.load(d_ptr + base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            d1 = tl.load(d_ptr + base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            d2 = tl.load(d_ptr + base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
            dot = _dot3_torch_sum_order(x0, x1, x2, d0, d1, d2)
            better = dot >= best_dot
            best_dot = tl.where(better, dot, best_dot)
            best_n = tl.where(better, node.to(tl.int32), best_n)
            win0 = tl.where(better, x0, win0)
            win1 = tl.where(better, x1, win1)
            win2 = tl.where(better, x2, win2)
            t += 1

        out_base = b * (3 * c64) + c_i64
        tl.store(out_ptr + out_base + 0 * c64, win0, mask=vc)
        tl.store(out_ptr + out_base + 1 * c64, win1, mask=vc)
        tl.store(out_ptr + out_base + 2 * c64, win2, mask=vc)
        if SAVE_IDX:
            tl.store(bnode_ptr + b * c64 + c_i64, best_n, mask=vc)

    @triton.jit
    def _vn_ball_max_pool_csr_bwd_kernel(
        gy_ptr,
        bnode_ptr,
        off_ptr,
        cnt_ptr,
        gx_ptr,
        C,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic single-pass CSR backward for `_vn_ball_max_pool_csr_fwd_kernel`."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)

        off = tl.load(off_ptr + b).to(tl.int64)
        cnt = tl.load(cnt_ptr + b).to(tl.int32)
        bn = tl.load(bnode_ptr + b * c64 + c_i64, mask=vc, other=-1)

        gy_base = b * (3 * c64) + c_i64
        g0 = tl.load(gy_ptr + gy_base + 0 * c64, mask=vc, other=0.0)
        g1 = tl.load(gy_ptr + gy_base + 1 * c64, mask=vc, other=0.0)
        g2 = tl.load(gy_ptr + gy_base + 2 * c64, mask=vc, other=0.0)
        zero = tl.zeros((BLOCK_C,), dtype=gy_ptr.dtype.element_ty)

        t = 0
        while t < cnt:
            node = off + t
            hit = bn == node.to(tl.int32)
            base = node * (3 * c64) + c_i64
            tl.store(gx_ptr + base + 0 * c64, tl.where(hit, g0, zero), mask=vc)
            tl.store(gx_ptr + base + 1 * c64, tl.where(hit, g1, zero), mask=vc)
            tl.store(gx_ptr + base + 2 * c64, tl.where(hit, g2, zero), mask=vc)
            t += 1

    @triton.jit
    def _vn_lrelu_add_ball_csr_fwd_kernel(
        px_ptr,
        pg_ptr,
        dx_ptr,
        dg_ptr,
        off_ptr,
        cnt_ptr,
        y_ptr,
        C,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        PACKED_PD: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused `VNLeakyReLU(px + pg[b], dx + dg[b])` over CSR ball segments (supports packed `[p, d]`)."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)

        off = tl.load(off_ptr + b).to(tl.int64)
        cnt = tl.load(cnt_ptr + b).to(tl.int32)

        if PACKED_PD:
            s64 = 2 * c64
            gb = b * (3 * s64) + c_i64
            pg0 = tl.load(pg_ptr + gb + 0 * s64, mask=vc, other=0.0).to(tl.float32)
            pg1 = tl.load(pg_ptr + gb + 1 * s64, mask=vc, other=0.0).to(tl.float32)
            pg2 = tl.load(pg_ptr + gb + 2 * s64, mask=vc, other=0.0).to(tl.float32)
            dg0 = tl.load(pg_ptr + gb + 0 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
            dg1 = tl.load(pg_ptr + gb + 1 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
            dg2 = tl.load(pg_ptr + gb + 2 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
        else:
            gb = b * (3 * c64) + c_i64
            pg0 = tl.load(pg_ptr + gb + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            pg1 = tl.load(pg_ptr + gb + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            pg2 = tl.load(pg_ptr + gb + 2 * c64, mask=vc, other=0.0).to(tl.float32)
            if SHARE_DIR:
                dgb = b * 3
                dg0 = tl.load(dg_ptr + dgb + 0).to(tl.float32)
                dg1 = tl.load(dg_ptr + dgb + 1).to(tl.float32)
                dg2 = tl.load(dg_ptr + dgb + 2).to(tl.float32)
            else:
                dg0 = tl.load(dg_ptr + gb + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                dg1 = tl.load(dg_ptr + gb + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                dg2 = tl.load(dg_ptr + gb + 2 * c64, mask=vc, other=0.0).to(tl.float32)

        a = 1.0 - neg_slope
        t = 0
        while t < cnt:
            node = off + t
            y_base = node * (3 * c64) + c_i64
            if PACKED_PD:
                s64 = 2 * c64
                p_base = node * (3 * s64) + c_i64
                x0 = (
                    (tl.load(px_ptr + p_base + 0 * s64, mask=vc, other=0.0).to(tl.float32) + pg0)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x1 = (
                    (tl.load(px_ptr + p_base + 1 * s64, mask=vc, other=0.0).to(tl.float32) + pg1)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x2 = (
                    (tl.load(px_ptr + p_base + 2 * s64, mask=vc, other=0.0).to(tl.float32) + pg2)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                d0 = (
                    (
                        tl.load(px_ptr + p_base + 0 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
                        + dg0
                    )
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                d1 = (
                    (
                        tl.load(px_ptr + p_base + 1 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
                        + dg1
                    )
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                d2 = (
                    (
                        tl.load(px_ptr + p_base + 2 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
                        + dg2
                    )
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
            else:
                x0 = (
                    (tl.load(px_ptr + y_base + 0 * c64, mask=vc, other=0.0).to(tl.float32) + pg0)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x1 = (
                    (tl.load(px_ptr + y_base + 1 * c64, mask=vc, other=0.0).to(tl.float32) + pg1)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x2 = (
                    (tl.load(px_ptr + y_base + 2 * c64, mask=vc, other=0.0).to(tl.float32) + pg2)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                if SHARE_DIR:
                    db = node * 3
                    d0 = (
                        (tl.load(dx_ptr + db + 0).to(tl.float32) + dg0)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d1 = (
                        (tl.load(dx_ptr + db + 1).to(tl.float32) + dg1)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d2 = (
                        (tl.load(dx_ptr + db + 2).to(tl.float32) + dg2)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                else:
                    d0 = (
                        (
                            tl.load(dx_ptr + y_base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                            + dg0
                        )
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d1 = (
                        (
                            tl.load(dx_ptr + y_base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                            + dg1
                        )
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d2 = (
                        (
                            tl.load(dx_ptr + y_base + 2 * c64, mask=vc, other=0.0).to(tl.float32)
                            + dg2
                        )
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )

            dot = _dot3_torch_sum_order(x0, x1, x2, d0, d1, d2)
            dn2 = _dot3_torch_sum_order(d0, d1, d2, d0, d1, d2) + eps
            ratio = tl.div_rn(dot, dn2)
            neg = dot < 0.0
            p0 = _sub_mul_rn(x0, ratio, d0)
            p1 = _sub_mul_rn(x1, ratio, d1)
            p2 = _sub_mul_rn(x2, ratio, d2)
            y0 = tl.where(neg, neg_slope * x0 + a * p0, x0)
            y1 = tl.where(neg, neg_slope * x1 + a * p1, x1)
            y2 = tl.where(neg, neg_slope * x2 + a * p2, x2)

            tl.store(y_ptr + y_base + 0 * c64, y0, mask=vc)
            tl.store(y_ptr + y_base + 1 * c64, y1, mask=vc)
            tl.store(y_ptr + y_base + 2 * c64, y2, mask=vc)
            t += 1

    @triton.jit
    def _vn_lrelu_add_ball_csr_bwd_kernel(
        gy_ptr,
        px_ptr,
        pg_ptr,
        dx_ptr,
        dg_ptr,
        off_ptr,
        cnt_ptr,
        gpx_ptr,
        gpg_ptr,
        gdx_ptr,
        gdg_ptr,
        C,
        neg_slope,
        eps,
        SHARE_DIR: tl.constexpr,
        PACKED_PD: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic CSR backward for `_vn_lrelu_add_ball_csr_fwd_kernel` (supports packed `[p, d]`)."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        c_i64 = c.to(tl.int64)

        off = tl.load(off_ptr + b).to(tl.int64)
        cnt = tl.load(cnt_ptr + b).to(tl.int32)

        if PACKED_PD:
            s64 = 2 * c64
            gb = b * (3 * s64) + c_i64
            pg0 = tl.load(pg_ptr + gb + 0 * s64, mask=vc, other=0.0).to(tl.float32)
            pg1 = tl.load(pg_ptr + gb + 1 * s64, mask=vc, other=0.0).to(tl.float32)
            pg2 = tl.load(pg_ptr + gb + 2 * s64, mask=vc, other=0.0).to(tl.float32)
            dg0 = tl.load(pg_ptr + gb + 0 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
            dg1 = tl.load(pg_ptr + gb + 1 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
            dg2 = tl.load(pg_ptr + gb + 2 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
        else:
            gb = b * (3 * c64) + c_i64
            pg0 = tl.load(pg_ptr + gb + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            pg1 = tl.load(pg_ptr + gb + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            pg2 = tl.load(pg_ptr + gb + 2 * c64, mask=vc, other=0.0).to(tl.float32)
            if SHARE_DIR:
                dgb = b * 3
                dg0 = tl.load(dg_ptr + dgb + 0).to(tl.float32)
                dg1 = tl.load(dg_ptr + dgb + 1).to(tl.float32)
                dg2 = tl.load(dg_ptr + dgb + 2).to(tl.float32)
            else:
                dg0 = tl.load(dg_ptr + gb + 0 * c64, mask=vc, other=0.0).to(tl.float32)
                dg1 = tl.load(dg_ptr + gb + 1 * c64, mask=vc, other=0.0).to(tl.float32)
                dg2 = tl.load(dg_ptr + gb + 2 * c64, mask=vc, other=0.0).to(tl.float32)

        acc_pg0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_pg1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_pg2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dg0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dg1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dg2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        a = 1.0 - neg_slope
        t = 0
        while t < cnt:
            node = off + t
            base = node * (3 * c64) + c_i64
            gy0 = tl.load(gy_ptr + base + 0 * c64, mask=vc, other=0.0).to(tl.float32)
            gy1 = tl.load(gy_ptr + base + 1 * c64, mask=vc, other=0.0).to(tl.float32)
            gy2 = tl.load(gy_ptr + base + 2 * c64, mask=vc, other=0.0).to(tl.float32)

            if PACKED_PD:
                s64 = 2 * c64
                p_base = node * (3 * s64) + c_i64
                x0 = (
                    (tl.load(px_ptr + p_base + 0 * s64, mask=vc, other=0.0).to(tl.float32) + pg0)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x1 = (
                    (tl.load(px_ptr + p_base + 1 * s64, mask=vc, other=0.0).to(tl.float32) + pg1)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x2 = (
                    (tl.load(px_ptr + p_base + 2 * s64, mask=vc, other=0.0).to(tl.float32) + pg2)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                d0 = (
                    (
                        tl.load(px_ptr + p_base + 0 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
                        + dg0
                    )
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                d1 = (
                    (
                        tl.load(px_ptr + p_base + 1 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
                        + dg1
                    )
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                d2 = (
                    (
                        tl.load(px_ptr + p_base + 2 * s64 + c64, mask=vc, other=0.0).to(tl.float32)
                        + dg2
                    )
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
            else:
                x0 = (
                    (tl.load(px_ptr + base + 0 * c64, mask=vc, other=0.0).to(tl.float32) + pg0)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x1 = (
                    (tl.load(px_ptr + base + 1 * c64, mask=vc, other=0.0).to(tl.float32) + pg1)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                x2 = (
                    (tl.load(px_ptr + base + 2 * c64, mask=vc, other=0.0).to(tl.float32) + pg2)
                    .to(px_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                if SHARE_DIR:
                    db = node * 3
                    d0 = (
                        (tl.load(dx_ptr + db + 0).to(tl.float32) + dg0)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d1 = (
                        (tl.load(dx_ptr + db + 1).to(tl.float32) + dg1)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d2 = (
                        (tl.load(dx_ptr + db + 2).to(tl.float32) + dg2)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                else:
                    d0 = (
                        (tl.load(dx_ptr + base + 0 * c64, mask=vc, other=0.0).to(tl.float32) + dg0)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d1 = (
                        (tl.load(dx_ptr + base + 1 * c64, mask=vc, other=0.0).to(tl.float32) + dg1)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    d2 = (
                        (tl.load(dx_ptr + base + 2 * c64, mask=vc, other=0.0).to(tl.float32) + dg2)
                        .to(dx_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )

            dot = x0 * d0 + x1 * d1 + x2 * d2
            neg = dot < 0.0
            inv_dn2 = 1.0 / (d0 * d0 + d1 * d1 + d2 * d2 + eps)
            alpha = dot * inv_dn2
            g_dot_d = gy0 * d0 + gy1 * d1 + gy2 * d2
            coef_g = a * g_dot_d * inv_dn2
            coef_a = a * alpha

            gx0 = tl.where(neg, gy0 - coef_g * d0, gy0)
            gx1 = tl.where(neg, gy1 - coef_g * d1, gy1)
            gx2 = tl.where(neg, gy2 - coef_g * d2, gy2)
            gd0 = tl.where(neg, -coef_a * gy0 - coef_g * (x0 - 2.0 * alpha * d0), 0.0)
            gd1 = tl.where(neg, -coef_a * gy1 - coef_g * (x1 - 2.0 * alpha * d1), 0.0)
            gd2 = tl.where(neg, -coef_a * gy2 - coef_g * (x2 - 2.0 * alpha * d2), 0.0)

            acc_pg0 += gx0
            acc_pg1 += gx1
            acc_pg2 += gx2
            acc_dg0 += gd0
            acc_dg1 += gd1
            acc_dg2 += gd2

            if PACKED_PD:
                s64 = 2 * c64
                p_base = node * (3 * s64) + c_i64
                tl.store(gpx_ptr + p_base + 0 * s64, gx0, mask=vc)
                tl.store(gpx_ptr + p_base + 1 * s64, gx1, mask=vc)
                tl.store(gpx_ptr + p_base + 2 * s64, gx2, mask=vc)
                tl.store(gpx_ptr + p_base + 0 * s64 + c64, gd0, mask=vc)
                tl.store(gpx_ptr + p_base + 1 * s64 + c64, gd1, mask=vc)
                tl.store(gpx_ptr + p_base + 2 * s64 + c64, gd2, mask=vc)
            else:
                tl.store(gpx_ptr + base + 0 * c64, gx0, mask=vc)
                tl.store(gpx_ptr + base + 1 * c64, gx1, mask=vc)
                tl.store(gpx_ptr + base + 2 * c64, gx2, mask=vc)
                if SHARE_DIR:
                    db = node * 3
                    tl.atomic_add(gdx_ptr + db + 0, tl.sum(tl.where(vc, gd0, 0.0), axis=0))
                    tl.atomic_add(gdx_ptr + db + 1, tl.sum(tl.where(vc, gd1, 0.0), axis=0))
                    tl.atomic_add(gdx_ptr + db + 2, tl.sum(tl.where(vc, gd2, 0.0), axis=0))
                else:
                    tl.store(gdx_ptr + base + 0 * c64, gd0, mask=vc)
                    tl.store(gdx_ptr + base + 1 * c64, gd1, mask=vc)
                    tl.store(gdx_ptr + base + 2 * c64, gd2, mask=vc)
            t += 1

        if PACKED_PD:
            s64 = 2 * c64
            gb = b * (3 * s64) + c_i64
            tl.store(gpg_ptr + gb + 0 * s64, acc_pg0, mask=vc)
            tl.store(gpg_ptr + gb + 1 * s64, acc_pg1, mask=vc)
            tl.store(gpg_ptr + gb + 2 * s64, acc_pg2, mask=vc)
            tl.store(gpg_ptr + gb + 0 * s64 + c64, acc_dg0, mask=vc)
            tl.store(gpg_ptr + gb + 1 * s64 + c64, acc_dg1, mask=vc)
            tl.store(gpg_ptr + gb + 2 * s64 + c64, acc_dg2, mask=vc)
        else:
            tl.store(gpg_ptr + gb + 0 * c64, acc_pg0, mask=vc)
            tl.store(gpg_ptr + gb + 1 * c64, acc_pg1, mask=vc)
            tl.store(gpg_ptr + gb + 2 * c64, acc_pg2, mask=vc)
            if SHARE_DIR:
                dgb = b * 3
                tl.atomic_add(gdg_ptr + dgb + 0, tl.sum(tl.where(vc, acc_dg0, 0.0), axis=0))
                tl.atomic_add(gdg_ptr + dgb + 1, tl.sum(tl.where(vc, acc_dg1, 0.0), axis=0))
                tl.atomic_add(gdg_ptr + dgb + 2, tl.sum(tl.where(vc, acc_dg2, 0.0), axis=0))
            else:
                tl.store(gdg_ptr + gb + 0 * c64, acc_dg0, mask=vc)
                tl.store(gdg_ptr + gb + 1 * c64, acc_dg1, mask=vc)
                tl.store(gdg_ptr + gb + 2 * c64, acc_dg2, mask=vc)


class _FusedVNLeakyReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, d: Tensor, neg_slope: float, eps: float) -> Tensor:
        orig_shape = x.shape
        c_dim = int(orig_shape[-1])
        m_dim = int(x.numel() // (3 * c_dim))
        xc = x.contiguous()
        dc = d.contiguous()
        y = torch.empty_like(xc)
        if m_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            block_m = 16 if block_c <= 32 else (8 if block_c <= 64 else 4)
            grid = (triton.cdiv(m_dim, block_m), triton.cdiv(c_dim, block_c))
            _vn_lrelu_fwd_kernel[grid](
                xc,
                dc,
                y,
                m_dim,
                c_dim,
                float(neg_slope),
                float(eps),
                PACKED_PD=False,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
            )
        ctx.save_for_backward(xc, dc)
        ctx.neg_slope = float(neg_slope)
        ctx.eps = float(eps)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, Tensor, None, None]:
        xc, dc = ctx.saved_tensors
        orig_shape = xc.shape
        c_dim = int(orig_shape[-1])
        m_dim = int(xc.numel() // (3 * c_dim))
        gy = grad_output.contiguous()
        gx = torch.empty_like(xc)
        gd = torch.empty_like(dc)
        if m_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            block_m = 16 if block_c <= 32 else (8 if block_c <= 64 else 4)
            grid = (triton.cdiv(m_dim, block_m), triton.cdiv(c_dim, block_c))
            _vn_lrelu_bwd_kernel[grid](
                gy,
                xc,
                dc,
                gx,
                gd,
                m_dim,
                c_dim,
                ctx.neg_slope,
                ctx.eps,
                PACKED_PD=False,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
            )
        return gx.view(orig_shape), gd.view(orig_shape), None, None


class _FusedVNLeakyReLUPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pd: Tensor, neg_slope: float, eps: float) -> Tensor:
        pdc = pd.contiguous()
        orig_shape = pdc.shape
        c_dim = int(orig_shape[-1]) // 2
        m_dim = int(pdc.numel() // (6 * c_dim))
        out_shape = (*orig_shape[:-1], c_dim)
        y = torch.empty(out_shape, dtype=pdc.dtype, device=pdc.device)
        if m_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            block_m = 16 if block_c <= 32 else (8 if block_c <= 64 else 4)
            grid = (triton.cdiv(m_dim, block_m), triton.cdiv(c_dim, block_c))
            _vn_lrelu_fwd_kernel[grid](
                pdc,
                pdc,
                y,
                m_dim,
                c_dim,
                float(neg_slope),
                float(eps),
                PACKED_PD=True,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
            )
        ctx.save_for_backward(pdc)
        ctx.neg_slope = float(neg_slope)
        ctx.eps = float(eps)
        return y

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None]:
        (pdc,) = ctx.saved_tensors
        orig_shape = pdc.shape
        c_dim = int(orig_shape[-1]) // 2
        m_dim = int(pdc.numel() // (6 * c_dim))
        gy = grad_output.contiguous()
        gpd = torch.empty_like(pdc)
        if m_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            block_m = 16 if block_c <= 32 else (8 if block_c <= 64 else 4)
            grid = (triton.cdiv(m_dim, block_m), triton.cdiv(c_dim, block_c))
            _vn_lrelu_bwd_kernel[grid](
                gy,
                pdc,
                pdc,
                gpd,
                gpd,
                m_dim,
                c_dim,
                ctx.neg_slope,
                ctx.eps,
                PACKED_PD=True,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
            )
        return gpd, None, None


def vn_leaky_relu_packed_3c(
    pd: Tensor,
    negative_slope: float = 0.0,
    *,
    eps: float = _VN_EPS,
) -> Tensor:
    """Zero-copy VNLeakyReLU on packed `(..., 3, 2*C)` `[p, d]` tensors."""
    if can_use_triton_vn(pd) and (int(pd.shape[-1]) % 2 == 0):
        return _FusedVNLeakyReLUPackedFn.apply(pd, float(negative_slope), float(eps))
    c_dim = int(pd.shape[-1]) // 2
    return vn_leaky_relu_3c(pd[..., :c_dim], pd[..., c_dim:], negative_slope, eps=eps)


def vn_leaky_relu_3c(
    x: Tensor,
    d: Tensor,
    negative_slope: float = 0.0,
    *,
    eps: float = _VN_EPS,
) -> Tensor:
    """Exact VNLeakyReLU on `(..., 3, C)` tensors using fused Triton on CUDA or pure PyTorch fallback."""
    if can_use_triton_vn(x) and d.is_cuda and x.shape == d.shape:
        return _FusedVNLeakyReLUFn.apply(x, d, float(negative_slope), float(eps))
    dot = (x * d).sum(dim=-2, keepdim=True)
    dn2 = (d * d).sum(dim=-2, keepdim=True) + float(eps)
    proj = x - (dot / dn2) * d
    act = torch.where(dot >= 0.0, x, proj)
    if negative_slope == 0.0:
        return act
    return float(negative_slope) * x + (1.0 - float(negative_slope)) * act


class _VNDotMaxPoolGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e_out: Tensor, d_pool: Tensor, nb_valid: Tensor | None) -> Tensor:
        ec = e_out.contiguous()
        dc = d_pool.contiguous()
        c_n, k_dim, _, c_dim = ec.shape
        out = torch.empty((c_n, 3, c_dim), dtype=ec.dtype, device=ec.device)
        best_k = torch.empty((c_n, c_dim), dtype=torch.int8, device=ec.device)
        has_valid = nb_valid is not None
        v_u8 = nb_valid.to(torch.uint8).contiguous() if has_valid else best_k
        if c_n > 0 and k_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            grid = (c_n, triton.cdiv(c_dim, block_c))
            _vn_dot_argmax_gather_fwd_kernel[grid](
                ec,
                dc,
                v_u8,
                out,
                best_k,
                k_dim,
                c_dim,
                HAS_VALID=has_valid,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        ctx.save_for_backward(best_k)
        ctx.k_dim = int(k_dim)
        ctx.e_dtype = ec.dtype
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (best_k,) = ctx.saved_tensors
        gp = grad_output.contiguous()
        c_n, _, c_dim = gp.shape
        k_dim = int(ctx.k_dim)
        ge = torch.empty((c_n, k_dim, 3, c_dim), dtype=gp.dtype, device=gp.device)
        if c_n > 0 and k_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            block_mk = 16 if block_c <= 32 else (8 if block_c <= 64 else 4)
            grid = (triton.cdiv(c_n * k_dim, block_mk), triton.cdiv(c_dim, block_c))
            _vn_maxpool_scatter_bwd_kernel[grid](
                gp,
                best_k,
                ge,
                c_n,
                k_dim,
                c_dim,
                BLOCK_MK=block_mk,
                BLOCK_C=block_c,
            )
        return ge.to(ctx.e_dtype), None, None


def vn_dot_maxpool_gather_3c(
    e_out: Tensor,
    d_pool: Tensor,
    nb_valid: Tensor | None = None,
) -> Tensor:
    """Fused VNMaxPool over `(C_n, K, 3, C)` -> `(C_n, 3, C)` with exact last-index tie & coalesced backward."""
    k_dim = int(e_out.shape[1])
    if can_use_triton_vn(e_out) and d_pool.is_cuda and k_dim <= 127:
        return _VNDotMaxPoolGatherFn.apply(e_out, d_pool, nb_valid)
    with torch.no_grad():
        dot = (e_out * d_pool).sum(dim=2)
        if nb_valid is not None:
            dot = dot.masked_fill(~nb_valid.unsqueeze(-1), float("-inf"))
        best_k = (k_dim - 1) - dot.flip(1).argmax(dim=1)
    idx_g = best_k.unsqueeze(1).unsqueeze(2).expand(-1, 1, 3, -1)
    return torch.gather(e_out, 1, idx_g).squeeze(1)


class _FusedVNEdgeLeakyReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        src_e: Tensor,
        dst_e: Tensor,
        src_d: Tensor,
        dst_d: Tensor,
        nb_idx: Tensor,
        neg_slope: float,
        out_dtype: torch.dtype,
    ) -> Tensor:
        se = src_e.contiguous()
        de = dst_e.contiguous()
        sd = src_d.contiguous()
        dd = dst_d.contiguous()
        nb = nb_idx.contiguous()
        c_n, k_dim = int(nb.shape[0]), int(nb.shape[1])
        c_dim = int(se.shape[2])
        share_dir = int(sd.shape[2]) == 1 and c_dim != 1
        y = torch.empty((c_n, k_dim, 3, c_dim), dtype=out_dtype, device=se.device)
        if c_n > 0 and k_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            block_mk = 16 if block_c <= 32 else (8 if block_c <= 64 else 4)
            grid = (triton.cdiv(c_n * k_dim, block_mk), triton.cdiv(c_dim, block_c))
            _vn_edge_lrelu_fwd_kernel[grid](
                se,
                de,
                sd,
                dd,
                nb,
                y,
                c_n,
                k_dim,
                c_dim,
                float(neg_slope),
                _VN_EPS,
                SHARE_DIR=share_dir,
                BLOCK_MK=block_mk,
                BLOCK_C=block_c,
            )
        ctx.save_for_backward(se, de, sd, dd, nb)
        ctx.neg_slope = float(neg_slope)
        ctx.share_dir = share_dir
        return y

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        se, de, sd, dd, nb = ctx.saved_tensors
        gy = grad_output.contiguous()
        c_n, k_dim = int(nb.shape[0]), int(nb.shape[1])
        c_dim = int(se.shape[2])
        g_se = torch.zeros(se.shape, dtype=torch.float32, device=se.device)
        g_de = torch.empty(de.shape, dtype=torch.float32, device=de.device)
        g_sd = torch.zeros(sd.shape, dtype=torch.float32, device=sd.device)
        g_dd = (
            torch.zeros(dd.shape, dtype=torch.float32, device=dd.device)
            if ctx.share_dir
            else torch.empty(dd.shape, dtype=torch.float32, device=dd.device)
        )
        if c_n > 0 and k_dim > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            grid = (c_n, triton.cdiv(c_dim, block_c))
            _vn_edge_lrelu_bwd_kernel[grid](
                gy,
                se,
                de,
                sd,
                dd,
                nb,
                g_se,
                g_de,
                g_sd,
                g_dd,
                k_dim,
                c_dim,
                ctx.neg_slope,
                _VN_EPS,
                SHARE_DIR=ctx.share_dir,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return (
            g_se.to(se.dtype),
            g_de.to(de.dtype),
            g_sd.to(sd.dtype),
            g_dd.to(dd.dtype),
            None,
            None,
            None,
        )


def vn_edge_leaky_relu_3c(
    src_e: Tensor,
    dst_e: Tensor,
    src_d: Tensor,
    dst_d: Tensor,
    nb_idx: Tensor,
    negative_slope: float = 0.0,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Fused node-split edge VNLeakyReLU: computes `VNLeakyReLU(src_e[nb] - dst_e, src_d[nb] - dst_d)`."""
    dt = src_e.dtype if out_dtype is None else out_dtype
    if can_use_triton_vn(src_e):
        return _FusedVNEdgeLeakyReLUFn.apply(
            src_e, dst_e, src_d, dst_d, nb_idx, float(negative_slope), dt
        )
    e = src_e[nb_idx] - dst_e.unsqueeze(1)
    d = src_d[nb_idx] - dst_d.unsqueeze(1)
    if d.shape[-1] == 1 and e.shape[-1] != 1:
        d = d.expand_as(e)
    return vn_leaky_relu_3c(e, d, negative_slope).to(dt)


@torch.no_grad()
def build_ball_rev_csr_meta(
    nb_idx: Tensor,
    nb_valid: Tensor | None,
    ball_counts: Tensor,
    *,
    max_chunk_nodes: int = 8192,
) -> dict[str, object] | None:
    """Build valid-only intra-ball reverse CSR + L2-resident ball-aligned chunk ranges once per frame."""
    n_nodes, k_dim = int(nb_idx.shape[0]), int(nb_idx.shape[1])
    if n_nodes == 0 or k_dim == 0:
        return None
    flat_nb = nb_idx.reshape(-1)
    if nb_valid is not None:
        v_flat = nb_valid.reshape(-1)
        valid_eids = torch.nonzero(v_flat, as_tuple=False).squeeze(1)
        valid_nb = flat_nb[valid_eids]
        order = torch.argsort(valid_nb)
        rev_edge = valid_eids[order].to(torch.int32).contiguous()
        rev_cnt = torch.zeros((n_nodes,), dtype=torch.int32, device=nb_idx.device)
        rev_cnt.scatter_add_(0, valid_nb, torch.ones_like(valid_nb, dtype=torch.int32))
    else:
        rev_edge = torch.argsort(flat_nb).to(torch.int32).contiguous()
        rev_cnt = torch.zeros((n_nodes,), dtype=torch.int32, device=nb_idx.device)
        rev_cnt.scatter_add_(0, flat_nb, torch.ones_like(flat_nb, dtype=torch.int32))
    rev_off = (torch.cumsum(rev_cnt.long(), dim=0) - rev_cnt.long()).to(torch.int32).contiguous()

    if n_nodes <= int(max_chunk_nodes):
        chunks: list[tuple[int, int]] = [(0, n_nodes)]
    else:
        chunks = []
        st = 0
        acc = 0
        for cnt in ball_counts.tolist():
            if acc > 0 and acc + cnt > int(max_chunk_nodes):
                chunks.append((st, st + acc))
                st += acc
                acc = 0
            acc += cnt
        if acc > 0:
            chunks.append((st, st + acc))
    if not chunks:
        return None
    max_chunk = max(ed - s for s, ed in chunks)
    return {
        "chunks": chunks,
        "max_chunk": max_chunk,
        "rev_off": rev_off,
        "rev_cnt": rev_cnt,
        "rev_edge": rev_edge,
    }


class _FusedVNEdgeConvMaxPoolFn(torch.autograd.Function):
    """Mega-fused VNEdgeConv + VNMaxPool: zero saved edge activations (`4.2GB -> 26MB`) & zero-atomic reverse-CSR bwd."""

    @staticmethod
    def forward(
        ctx,
        src_e: Tensor,
        dst_e: Tensor,
        src_d: Tensor,
        dst_d: Tensor,
        w2: Tensor,
        w_dir: Tensor,
        nb_idx: Tensor,
        nb_valid: Tensor | None,
        neg_slope: float,
        out_dtype: torch.dtype,
        rev_meta: dict[str, object] | None,
    ) -> Tensor:
        se = src_e.contiguous()
        de = dst_e.contiguous()
        sd = src_d.contiguous()
        dd = dst_d.contiguous()
        nb = nb_idx.contiguous()
        w2_c = w2.to(out_dtype).contiguous()
        wd_c = w_dir.to(out_dtype).contiguous()
        n_nodes, k_dim = int(nb.shape[0]), int(nb.shape[1])
        c_dim = int(se.shape[2])
        share_dir = int(sd.shape[2]) == 1 and c_dim != 1
        has_valid = nb_valid is not None
        v_u8 = nb_valid.to(torch.uint8).contiguous() if has_valid else nb
        dot_ieee = out_dtype == torch.float32

        out = torch.empty((n_nodes, 3, c_dim), dtype=out_dtype, device=se.device)
        best_k = torch.empty((n_nodes, c_dim), dtype=torch.int8, device=se.device)
        if n_nodes > 0 and k_dim > 0 and c_dim > 0:
            _vn_edge_conv_maxpool_fwd_kernel[(n_nodes,)](
                se,
                de,
                sd,
                dd,
                nb,
                v_u8,
                w2_c,
                wd_c,
                out,
                best_k,
                K=k_dim,
                C=c_dim,
                neg_slope=float(neg_slope),
                eps=_VN_EPS,
                SHARE_DIR=share_dir,
                HAS_VALID=has_valid,
                SAVE_BK=True,
                DOT_IEEE=dot_ieee,
                num_warps=4 if c_dim <= 64 else 8,
            )
        ctx.save_for_backward(
            se,
            de,
            sd,
            dd,
            w2_c,
            nb,
            best_k,
            v_u8 if has_valid else torch.empty(0, device=se.device, dtype=torch.uint8),
        )
        ctx.neg_slope = float(neg_slope)
        ctx.share_dir = share_dir
        ctx.has_valid = has_valid
        ctx.out_dtype = out_dtype
        ctx.w2_dtype = w2.dtype
        ctx.dot_ieee = dot_ieee
        ctx.rev_meta = rev_meta
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        se, de, sd, dd, w2_c, nb, best_k, v_u8 = ctx.saved_tensors
        gp = grad_output.contiguous()
        n_nodes, k_dim = int(nb.shape[0]), int(nb.shape[1])
        c_dim = int(se.shape[2])
        neg_slope = float(ctx.neg_slope)
        share_dir = bool(ctx.share_dir)
        has_valid = bool(ctx.has_valid)
        out_dtype = ctx.out_dtype
        dot_ieee = bool(ctx.dot_ieee)
        rev_meta = ctx.rev_meta

        need_gw2 = bool(ctx.needs_input_grad[4])
        g_se = (
            torch.zeros(se.shape, dtype=torch.float32, device=se.device)
            if rev_meta is None
            else torch.empty(se.shape, dtype=torch.float32, device=se.device)
        )
        g_de = torch.empty(de.shape, dtype=torch.float32, device=de.device)
        g_sd = (
            torch.zeros(sd.shape, dtype=torch.float32, device=sd.device)
            if (share_dir or rev_meta is None)
            else torch.empty(sd.shape, dtype=torch.float32, device=sd.device)
        )
        g_dd = (
            torch.zeros(dd.shape, dtype=torch.float32, device=dd.device)
            if share_dir
            else torch.empty(dd.shape, dtype=torch.float32, device=dd.device)
        )
        g_w2 = None

        if n_nodes > 0 and k_dim > 0 and c_dim > 0:
            if rev_meta is not None:
                chunks: list[tuple[int, int]] = rev_meta["chunks"]  # type: ignore[assignment]
                max_chunk = int(rev_meta["max_chunk"])  # type: ignore[arg-type]
                rev_off: Tensor = rev_meta["rev_off"]  # type: ignore[assignment]
                rev_cnt: Tensor = rev_meta["rev_cnt"]  # type: ignore[assignment]
                rev_edge: Tensor = rev_meta["rev_edge"]  # type: ignore[assignment]
            else:
                max_chunk = min(n_nodes, 8192)
                chunks = [(st, min(n_nodes, st + max_chunk)) for st in range(0, n_nodes, max_chunk)]
                rev_off = rev_cnt = rev_edge = nb

            # Single L2-resident reusable edge buffer (`<= 96 MB` for C=128)
            buf = torch.empty((max_chunk, k_dim, 3, c_dim), dtype=out_dtype, device=se.device)
            bco = min(64, c_dim)
            bci = min(64, c_dim)
            block_mk = 16 if c_dim <= 32 else (8 if c_dim <= 64 else 4)
            g_split = choose_reduction_grid_blocks(
                se.device,
                max_chunk,
                min_items_per_cta=16,
                target_waves=2,
                max_cap=512,
                divisor=(c_dim // bco) * (c_dim // bci),
            )
            gw2_part = (
                torch.zeros((g_split, c_dim, c_dim), dtype=torch.float32, device=se.device)
                if need_gw2
                else None
            )

            for st, ed in chunks:
                c_n = ed - st
                if need_gw2 and gw2_part is not None:
                    _vn_edge_lrelu_fwd_kernel[(triton.cdiv(c_n * k_dim, block_mk), 1)](
                        se,
                        de[st:ed],
                        sd,
                        dd[st:ed],
                        nb[st:ed],
                        buf,
                        c_n,
                        k_dim,
                        c_dim,
                        neg_slope,
                        _VN_EPS,
                        SHARE_DIR=share_dir,
                        BLOCK_MK=block_mk,
                        BLOCK_C=c_dim,
                    )
                    npc = (c_n + g_split - 1) // g_split
                    grid_g = triton.cdiv(c_n, npc)
                    _vn_sparse_grad_w2_kernel[(grid_g, c_dim // bco, c_dim // bci)](
                        gp,
                        best_k,
                        buf,
                        gw2_part,
                        st,
                        c_n,
                        npc,
                        K=k_dim,
                        C=c_dim,
                        BLOCK_CO=bco,
                        BLOCK_CI=bci,
                        DOT_IEEE=dot_ieee,
                        num_warps=4,
                    )

                _vn_sparse_ge_w2_bwd_kernel[(c_n, c_dim // bci)](
                    gp,
                    best_k,
                    w2_c,
                    buf,
                    st,
                    K=k_dim,
                    C=c_dim,
                    BLOCK_CI=bci,
                    DOT_IEEE=dot_ieee,
                    num_warps=4,
                )

                if rev_meta is not None:
                    _vn_edge_lrelu_bwd_dst_kernel[(c_n, 1)](
                        buf,
                        se,
                        de,
                        sd,
                        dd,
                        nb,
                        v_u8,
                        g_de,
                        g_dd,
                        st,
                        k_dim,
                        c_dim,
                        neg_slope,
                        _VN_EPS,
                        SHARE_DIR=share_dir,
                        HAS_VALID=has_valid,
                        BLOCK_C=c_dim,
                        num_warps=4 if c_dim >= 64 else 2,
                    )
                    _vn_edge_lrelu_bwd_src_rev_kernel[(c_n, 1)](
                        buf,
                        se,
                        de,
                        sd,
                        dd,
                        rev_off,
                        rev_cnt,
                        rev_edge,
                        g_se,
                        g_sd,
                        st,
                        k_dim,
                        c_dim,
                        neg_slope,
                        _VN_EPS,
                        SHARE_DIR=share_dir,
                        BLOCK_C=c_dim,
                        num_warps=4 if c_dim >= 64 else 2,
                    )
                else:
                    _vn_edge_lrelu_bwd_kernel[(c_n, 1)](
                        buf,
                        se,
                        de[st:ed],
                        sd,
                        dd[st:ed],
                        nb[st:ed],
                        g_se,
                        g_de[st:ed],
                        g_sd,
                        g_dd[st:ed],
                        k_dim,
                        c_dim,
                        neg_slope,
                        _VN_EPS,
                        SHARE_DIR=share_dir,
                        BLOCK_C=c_dim,
                        num_warps=4 if c_dim >= 64 else 2,
                    )

            if need_gw2 and gw2_part is not None:
                g_w2 = gw2_part.sum(dim=0).to(ctx.w2_dtype)
        elif need_gw2:
            g_w2 = torch.zeros_like(w2_c, dtype=ctx.w2_dtype)

        return (
            g_se.to(se.dtype),
            g_de.to(de.dtype),
            g_sd.to(sd.dtype),
            g_dd.to(dd.dtype),
            g_w2,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def vn_edge_conv_maxpool_3c(
    src_e: Tensor,
    dst_e: Tensor,
    src_d: Tensor,
    dst_d: Tensor,
    w2: Tensor,
    w_dir: Tensor,
    nb_idx: Tensor,
    nb_valid: Tensor | None,
    negative_slope: float,
    *,
    out_dtype: torch.dtype,
    rev_meta: dict[str, object] | None = None,
) -> Tensor:
    """Mega-fused VNEdgeConv+VNMaxPool for `K <= 16, C in {16, 32, 64, 128}`."""
    n_nodes, k_dim = int(nb_idx.shape[0]), int(nb_idx.shape[1])
    c_dim = int(src_e.shape[2])
    if not torch.is_grad_enabled():
        se = src_e.contiguous()
        de = dst_e.contiguous()
        sd = src_d.contiguous()
        dd = dst_d.contiguous()
        nb = nb_idx.contiguous()
        w2_c = w2.to(out_dtype).contiguous()
        wd_c = w_dir.to(out_dtype).contiguous()
        share_dir = int(sd.shape[2]) == 1 and c_dim != 1
        has_valid = nb_valid is not None
        v_u8 = nb_valid.to(torch.uint8).contiguous() if has_valid else nb
        out = torch.empty((n_nodes, 3, c_dim), dtype=out_dtype, device=se.device)
        if n_nodes > 0 and k_dim > 0 and c_dim > 0:
            _vn_edge_conv_maxpool_fwd_kernel[(n_nodes,)](
                se,
                de,
                sd,
                dd,
                nb,
                v_u8,
                w2_c,
                wd_c,
                out,
                out,  # unused when SAVE_BK=False
                K=k_dim,
                C=c_dim,
                neg_slope=float(negative_slope),
                eps=_VN_EPS,
                SHARE_DIR=share_dir,
                HAS_VALID=has_valid,
                SAVE_BK=False,
                DOT_IEEE=(out_dtype == torch.float32),
                num_warps=4 if c_dim <= 64 else 8,
            )
        return out
    return _FusedVNEdgeConvMaxPoolFn.apply(
        src_e,
        dst_e,
        src_d,
        dst_d,
        w2,
        w_dir,
        nb_idx,
        nb_valid,
        float(negative_slope),
        out_dtype,
        rev_meta,
    )


class _FusedVNEdgeConvMaxPoolPosFn(torch.autograd.Function):
    """Mega-fused VNEdgeConv+VNMaxPool on BF16 `(S_e, S_d)` + FP32 `(pos, w_p, w_dp)` with zero-atomic rev-CSR bwd."""

    @staticmethod
    def forward(
        ctx,
        se: Tensor,
        sd: Tensor,
        pos_f: Tensor,
        wp_f: Tensor,
        wdp_f: Tensor,
        w2: Tensor,
        w_dir: Tensor,
        nb_idx: Tensor,
        nb_valid: Tensor | None,
        neg_slope: float,
        out_dtype: torch.dtype,
        rev_meta: dict[str, object],
    ) -> Tensor:
        se_c = se.contiguous()
        sd_c = sd.contiguous()
        pos_c = pos_f.contiguous()
        wp_c = wp_f.contiguous()
        wdp_c = wdp_f.contiguous()
        nb = nb_idx.contiguous()
        w2_c = w2.to(out_dtype).contiguous()
        wd_c = w_dir.to(out_dtype).contiguous()
        n_nodes, k_dim = int(nb.shape[0]), int(nb.shape[1])
        c_dim = int(se_c.shape[2])
        share_dir = int(sd_c.shape[2]) == 1 and c_dim != 1
        has_valid = nb_valid is not None
        v_u8 = nb_valid.to(torch.uint8).contiguous() if has_valid else nb
        dot_ieee = out_dtype == torch.float32

        out = torch.empty((n_nodes, 3, c_dim), dtype=out_dtype, device=se_c.device)
        best_k = torch.empty((n_nodes, c_dim), dtype=torch.int8, device=se_c.device)
        if n_nodes > 0 and k_dim > 0 and c_dim > 0:
            _vn_edge_conv_maxpool_pos_fwd_kernel[(n_nodes,)](
                se_c,
                sd_c,
                pos_c,
                wp_c,
                wdp_c,
                nb,
                v_u8,
                w2_c,
                wd_c,
                out,
                best_k,
                K=k_dim,
                C=c_dim,
                neg_slope=float(neg_slope),
                eps=_VN_EPS,
                SHARE_DIR=share_dir,
                HAS_VALID=has_valid,
                SAVE_BK=True,
                DOT_IEEE=dot_ieee,
                num_warps=4 if c_dim <= 64 else 8,
            )
        ctx.save_for_backward(se_c, sd_c, pos_c, wp_c, wdp_c, w2_c, nb, best_k)
        ctx.neg_slope = float(neg_slope)
        ctx.share_dir = share_dir
        ctx.out_dtype = out_dtype
        ctx.w2_dtype = w2.dtype
        ctx.wp_dtype = wp_f.dtype
        ctx.wdp_dtype = wdp_f.dtype
        ctx.dot_ieee = dot_ieee
        ctx.rev_meta = rev_meta
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        se_c, sd_c, pos_c, wp_c, wdp_c, w2_c, nb, best_k = ctx.saved_tensors
        gp = grad_output.contiguous()
        n_nodes, k_dim = int(nb.shape[0]), int(nb.shape[1])
        c_dim = int(se_c.shape[2])
        neg_slope = float(ctx.neg_slope)
        share_dir = bool(ctx.share_dir)
        out_dtype = ctx.out_dtype
        dot_ieee = bool(ctx.dot_ieee)
        rev_meta = ctx.rev_meta

        need_gw2 = bool(ctx.needs_input_grad[5])
        g_se = torch.empty_like(se_c)
        g_sd = torch.empty_like(sd_c)
        n_shards = 64
        g_wp_sh = torch.zeros((n_shards, *wp_c.shape), dtype=torch.float32, device=se_c.device)
        g_wdp_sh = torch.zeros((n_shards, *wdp_c.shape), dtype=torch.float32, device=se_c.device)
        g_w2 = None

        if n_nodes > 0 and k_dim > 0 and c_dim > 0:
            chunks: list[tuple[int, int]] = rev_meta["chunks"]  # type: ignore[assignment]
            max_chunk = int(rev_meta["max_chunk"])  # type: ignore[arg-type]
            rev_off: Tensor = rev_meta["rev_off"]  # type: ignore[assignment]
            rev_cnt: Tensor = rev_meta["rev_cnt"]  # type: ignore[assignment]
            rev_edge: Tensor = rev_meta["rev_edge"]  # type: ignore[assignment]

            # L2-resident edge buffer (`<= 96 MB` for C=128 at max_chunk=8192)
            buf = torch.empty((max_chunk, k_dim, 3, c_dim), dtype=out_dtype, device=se_c.device)
            bci_ge = min(64, c_dim)
            nw_rev = 4 if c_dim >= 64 else 2

            for st, ed in chunks:
                c_n = ed - st
                _vn_sparse_ge_w2_bwd_kernel[(c_n, c_dim // bci_ge)](
                    gp,
                    best_k,
                    w2_c,
                    buf,
                    st,
                    K=k_dim,
                    C=c_dim,
                    BLOCK_CI=bci_ge,
                    DOT_IEEE=dot_ieee,
                    num_warps=4,
                )
                _vn_edge_bwd_rev_pos_kernel[(c_n,)](
                    buf,
                    se_c,
                    sd_c,
                    pos_c,
                    wp_c,
                    wdp_c,
                    rev_off,
                    rev_cnt,
                    rev_edge,
                    g_se,
                    g_sd,
                    g_wp_sh,
                    g_wdp_sh,
                    st,
                    K=k_dim,
                    C=c_dim,
                    neg_slope=neg_slope,
                    eps=_VN_EPS,
                    SHARE_DIR=share_dir,
                    SHARDS=n_shards,
                    num_warps=nw_rev,
                )
            del buf

            if need_gw2:
                bco_w2 = min(128, c_dim)
                bci_w2 = min(128, c_dim)
                g_split = choose_reduction_grid_blocks(
                    se_c.device,
                    n_nodes,
                    min_items_per_cta=32,
                    target_waves=2 if (c_dim >= 128) else 4,
                    max_cap=512,
                    divisor=(c_dim // bco_w2) * (c_dim // bci_w2),
                )
                npc = (n_nodes + g_split - 1) // g_split
                grid_g = triton.cdiv(n_nodes, npc)
                gw2_part = torch.empty(
                    (grid_g, c_dim, c_dim), dtype=torch.float32, device=se_c.device
                )
                _vn_sparse_grad_w2_pos_kernel[(grid_g, c_dim // bco_w2, c_dim // bci_w2)](
                    gp,
                    best_k,
                    se_c,
                    sd_c,
                    pos_c,
                    wp_c,
                    wdp_c,
                    nb,
                    gw2_part,
                    n_nodes,
                    npc,
                    K=k_dim,
                    C=c_dim,
                    BLOCK_CO=bco_w2,
                    BLOCK_CI=bci_w2,
                    neg_slope=neg_slope,
                    eps=_VN_EPS,
                    SHARE_DIR=share_dir,
                    DOT_IEEE=dot_ieee,
                    num_warps=4,
                )
                g_w2 = gw2_part.sum(dim=0).to(ctx.w2_dtype)
        elif need_gw2:
            g_w2 = torch.zeros_like(w2_c, dtype=ctx.w2_dtype)

        g_wp = g_wp_sh.sum(dim=0)
        g_wdp = g_wdp_sh.sum(dim=0)
        return (
            g_se,
            g_sd,
            None,
            g_wp.to(ctx.wp_dtype),
            g_wdp.to(ctx.wdp_dtype),
            g_w2,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def vn_edge_conv_maxpool_pos_3c(
    se: Tensor,
    sd: Tensor,
    pos_f: Tensor,
    wp_f: Tensor,
    wdp_f: Tensor,
    w2: Tensor,
    w_dir: Tensor,
    nb_idx: Tensor,
    nb_valid: Tensor | None,
    negative_slope: float,
    *,
    out_dtype: torch.dtype,
    rev_meta: dict[str, object] | None = None,
) -> Tensor:
    """Mega-fused VNEdgeConv+VNMaxPool using BF16 `(S_e, S_d)` + FP32 `(pos, w_p, w_dp)` (zero `dst_e`/`dst_d`)."""
    n_nodes, k_dim = int(nb_idx.shape[0]), int(nb_idx.shape[1])
    c_dim = int(se.shape[2])
    if not torch.is_grad_enabled():
        se_c = se.contiguous()
        sd_c = sd.contiguous()
        pos_c = pos_f.contiguous()
        wp_c = wp_f.contiguous()
        wdp_c = wdp_f.contiguous()
        nb = nb_idx.contiguous()
        w2_c = w2.to(out_dtype).contiguous()
        wd_c = w_dir.to(out_dtype).contiguous()
        share_dir = int(sd_c.shape[2]) == 1 and c_dim != 1
        has_valid = nb_valid is not None
        v_u8 = nb_valid.to(torch.uint8).contiguous() if has_valid else nb
        out = torch.empty((n_nodes, 3, c_dim), dtype=out_dtype, device=se_c.device)
        if n_nodes > 0 and k_dim > 0 and c_dim > 0:
            _vn_edge_conv_maxpool_pos_fwd_kernel[(n_nodes,)](
                se_c,
                sd_c,
                pos_c,
                wp_c,
                wdp_c,
                nb,
                v_u8,
                w2_c,
                wd_c,
                out,
                out,  # unused when SAVE_BK=False
                K=k_dim,
                C=c_dim,
                neg_slope=float(negative_slope),
                eps=_VN_EPS,
                SHARE_DIR=share_dir,
                HAS_VALID=has_valid,
                SAVE_BK=False,
                DOT_IEEE=(out_dtype == torch.float32),
                num_warps=4 if c_dim <= 64 else 8,
            )
        return out
    assert rev_meta is not None
    return _FusedVNEdgeConvMaxPoolPosFn.apply(
        se,
        sd,
        pos_f,
        wp_f,
        wdp_f,
        w2,
        w_dir,
        nb_idx,
        nb_valid,
        float(negative_slope),
        out_dtype,
        rev_meta,
    )


class _VNBallMaxPoolCSRFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_3c: Tensor,
        d_3c: Tensor,
        offsets: Tensor,
        counts: Tensor,
        n_balls: int,
    ) -> Tensor:
        xc = x_3c.contiguous()
        dc = d_3c.contiguous()
        off = offsets.contiguous()
        cnt = counts.contiguous()
        c_dim = int(xc.shape[2])
        out = torch.empty((n_balls, 3, c_dim), dtype=xc.dtype, device=xc.device)
        bnode = torch.empty((n_balls, c_dim), dtype=torch.int32, device=xc.device)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_ball_max_pool_csr_fwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                xc,
                dc,
                off,
                cnt,
                out,
                bnode,
                c_dim,
                SAVE_IDX=True,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        ctx.save_for_backward(bnode, off, cnt)
        ctx.n_nodes = int(xc.shape[0])
        ctx.x_dtype = xc.dtype
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        bnode, off, cnt = ctx.saved_tensors
        gy = grad_output.contiguous()
        n_balls, _, c_dim = gy.shape
        gx = torch.empty((ctx.n_nodes, 3, c_dim), dtype=gy.dtype, device=gy.device)
        if n_balls > 0 and c_dim > 0 and ctx.n_nodes > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_ball_max_pool_csr_bwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                gy,
                bnode,
                off,
                cnt,
                gx,
                c_dim,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return gx.to(ctx.x_dtype), None, None, None, None


def vn_ball_max_pool_csr_3c(
    x_3c: Tensor,
    d_3c: Tensor,
    offsets: Tensor,
    counts: Tensor,
    n_balls: int,
) -> Tensor:
    """Single-pass CSR VNMaxPool over sorted `ball_batch` with exact last-index tie-breaking."""
    if not torch.is_grad_enabled():
        xc = x_3c.contiguous()
        dc = d_3c.contiguous()
        c_dim = int(xc.shape[2])
        out = torch.empty((n_balls, 3, c_dim), dtype=xc.dtype, device=xc.device)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_ball_max_pool_csr_fwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                xc,
                dc,
                offsets.contiguous(),
                counts.contiguous(),
                out,
                out,  # unused when SAVE_IDX=False
                c_dim,
                SAVE_IDX=False,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return out
    return _VNBallMaxPoolCSRFn.apply(x_3c, d_3c, offsets, counts, int(n_balls))


class _VNLReLUAddBallCSRFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        px: Tensor,
        pg: Tensor,
        dx: Tensor,
        dg: Tensor,
        offsets: Tensor,
        counts: Tensor,
        neg_slope: float,
    ) -> Tensor:
        pxc = px.contiguous()
        pgc = pg.contiguous()
        dxc = dx.contiguous()
        dgc = dg.contiguous()
        off = offsets.contiguous()
        cnt = counts.contiguous()
        n_balls = int(pgc.shape[0])
        c_dim = int(pxc.shape[2])
        share_dir = int(dxc.shape[2]) == 1 and c_dim != 1
        y = torch.empty_like(pxc)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_lrelu_add_ball_csr_fwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                pxc,
                pgc,
                dxc,
                dgc,
                off,
                cnt,
                y,
                c_dim,
                float(neg_slope),
                _VN_EPS,
                SHARE_DIR=share_dir,
                PACKED_PD=False,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        ctx.save_for_backward(pxc, pgc, dxc, dgc, off, cnt)
        ctx.neg_slope = float(neg_slope)
        ctx.share_dir = share_dir
        return y

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        pxc, pgc, dxc, dgc, off, cnt = ctx.saved_tensors
        gy = grad_output.contiguous()
        n_balls = int(pgc.shape[0])
        c_dim = int(pxc.shape[2])
        share_dir = bool(ctx.share_dir)
        gpx = torch.empty_like(pxc)
        gpg = torch.empty_like(pgc)
        gdx = (
            torch.zeros(dxc.shape, dtype=torch.float32, device=dxc.device)
            if share_dir
            else torch.empty_like(dxc)
        )
        gdg = (
            torch.zeros(dgc.shape, dtype=torch.float32, device=dgc.device)
            if share_dir
            else torch.empty_like(dgc)
        )
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_lrelu_add_ball_csr_bwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                gy,
                pxc,
                pgc,
                dxc,
                dgc,
                off,
                cnt,
                gpx,
                gpg,
                gdx,
                gdg,
                c_dim,
                float(ctx.neg_slope),
                _VN_EPS,
                SHARE_DIR=share_dir,
                PACKED_PD=False,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return gpx, gpg, gdx.to(dxc.dtype), gdg.to(dgc.dtype), None, None, None


class _VNLReLUAddBallCSRPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        pdx: Tensor,
        pdg: Tensor,
        offsets: Tensor,
        counts: Tensor,
        neg_slope: float,
    ) -> Tensor:
        pdxc = pdx.contiguous()
        pdgc = pdg.contiguous()
        off = offsets.contiguous()
        cnt = counts.contiguous()
        n_balls = int(pdgc.shape[0])
        c_dim = int(pdxc.shape[2]) // 2
        y = torch.empty((pdxc.shape[0], 3, c_dim), dtype=pdxc.dtype, device=pdxc.device)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_lrelu_add_ball_csr_fwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                pdxc,
                pdgc,
                pdxc,
                pdgc,
                off,
                cnt,
                y,
                c_dim,
                float(neg_slope),
                _VN_EPS,
                SHARE_DIR=False,
                PACKED_PD=True,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        ctx.save_for_backward(pdxc, pdgc, off, cnt)
        ctx.neg_slope = float(neg_slope)
        return y

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        pdxc, pdgc, off, cnt = ctx.saved_tensors
        gy = grad_output.contiguous()
        n_balls = int(pdgc.shape[0])
        c_dim = int(pdxc.shape[2]) // 2
        gpdx = torch.empty_like(pdxc)
        gpdg = torch.empty_like(pdgc)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_lrelu_add_ball_csr_bwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                gy,
                pdxc,
                pdgc,
                pdxc,
                pdgc,
                off,
                cnt,
                gpdx,
                gpdg,
                gpdx,
                gpdg,
                c_dim,
                float(ctx.neg_slope),
                _VN_EPS,
                SHARE_DIR=False,
                PACKED_PD=True,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return gpdx, gpdg, None, None, None


def vn_lrelu_add_ball_csr_packed_3c(
    pdx: Tensor,
    pdg: Tensor,
    offsets: Tensor,
    counts: Tensor,
    negative_slope: float = 0.0,
) -> Tensor:
    """Zero-copy fused CSR `VNLeakyReLU(px + pg[b], dx + dg[b])` on packed `(..., 3, 2*C)` `[p, d]` tensors."""
    if not torch.is_grad_enabled():
        pdxc = pdx.contiguous()
        pdgc = pdg.contiguous()
        n_balls = int(pdgc.shape[0])
        c_dim = int(pdxc.shape[2]) // 2
        y = torch.empty((pdxc.shape[0], 3, c_dim), dtype=pdxc.dtype, device=pdxc.device)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_lrelu_add_ball_csr_fwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                pdxc,
                pdgc,
                pdxc,
                pdgc,
                offsets.contiguous(),
                counts.contiguous(),
                y,
                c_dim,
                float(negative_slope),
                _VN_EPS,
                SHARE_DIR=False,
                PACKED_PD=True,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return y
    return _VNLReLUAddBallCSRPackedFn.apply(pdx, pdg, offsets, counts, float(negative_slope))


def vn_lrelu_add_ball_csr_3c(
    px: Tensor,
    pg: Tensor,
    dx: Tensor,
    dg: Tensor,
    offsets: Tensor,
    counts: Tensor,
    negative_slope: float = 0.0,
) -> Tensor:
    """Fused CSR `VNLeakyReLU(px + pg[b], dx + dg[b])` avoiding `g_cat` and `p`/`d` materializations."""
    if not torch.is_grad_enabled():
        pxc = px.contiguous()
        pgc = pg.contiguous()
        dxc = dx.contiguous()
        dgc = dg.contiguous()
        n_balls = int(pgc.shape[0])
        c_dim = int(pxc.shape[2])
        share_dir = int(dxc.shape[2]) == 1 and c_dim != 1
        y = torch.empty_like(pxc)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _vn_lrelu_add_ball_csr_fwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                pxc,
                pgc,
                dxc,
                dgc,
                offsets.contiguous(),
                counts.contiguous(),
                y,
                c_dim,
                float(negative_slope),
                _VN_EPS,
                SHARE_DIR=share_dir,
                PACKED_PD=False,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return y
    return _VNLReLUAddBallCSRFn.apply(px, pg, dx, dg, offsets, counts, float(negative_slope))
