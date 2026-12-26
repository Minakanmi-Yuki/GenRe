"""Isolated Triton kernels for L2G DeCo low-rank edge-conditioned graph convolutions."""

from __future__ import annotations

import torch
from torch import Tensor

from genre.kernels._triton_pn2 import can_use_triton_pn2

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _deco_gconv_contract_fwd_kernel(
        th_all_ptr,
        x1_ptr,
        d_labels_ptr,
        b_th1_ptr,
        b_th2_ptr,
        b_thl_ptr,
        out_ptr,
        p_ptr,
        q_ptr,
        BN,
        K_nn: tl.constexpr,
        F_in: tl.constexpr,
        F_out: tl.constexpr,
        R_th: tl.constexpr,
        STRIDE_E: tl.constexpr,
        C1_OFF: tl.constexpr,
        C2_OFF: tl.constexpr,
        SAVE_PQ: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_FI: tl.constexpr,
        BLOCK_FO: tl.constexpr,
    ):
        """Fused low-rank GConv contraction + exp-weighted neighbor sum directly over `th_all`."""
        pid_n = tl.program_id(0)
        offs_r = tl.arange(0, BLOCK_R)
        offs_fi = tl.arange(0, BLOCK_FI)
        offs_fo = tl.arange(0, BLOCK_FO)
        mr = offs_r < R_th
        mfi = offs_fi < F_in
        mfo = offs_fo < F_out
        m_rfi = mr[:, None] & mfi[None, :]
        m_rfo = mr[:, None] & mfo[None, :]

        b1 = tl.load(
            b_th1_ptr + offs_r[:, None] * F_in + offs_fi[None, :], mask=m_rfi, other=0.0
        ).to(tl.float32)
        b2 = tl.load(
            b_th2_ptr + offs_r[:, None] * F_out + offs_fo[None, :], mask=m_rfo, other=0.0
        ).to(tl.float32)
        bl = tl.load(b_thl_ptr + offs_r, mask=mr, other=0.0).to(tl.float32)

        out_acc = tl.zeros((BLOCK_FO,), dtype=tl.float32)
        e_base = pid_n * K_nn
        for k in range(0, K_nn):
            e = e_base + k
            th_e = e * STRIDE_E
            x1 = tl.load(x1_ptr + e * F_in + offs_fi, mask=mfi, other=0.0).to(tl.float32)
            dl = tl.load(d_labels_ptr + e).to(tl.float32)
            w_exp = tl.exp(-dl * 0.1)

            th1 = (
                tl.load(
                    th_all_ptr + th_e + offs_r[:, None] * F_in + offs_fi[None, :],
                    mask=m_rfi,
                    other=0.0,
                ).to(tl.float32)
                + b1
            )
            p_vec = tl.sum(th1 * x1[None, :], axis=1)
            thl = (
                tl.load(th_all_ptr + th_e + C2_OFF + offs_r, mask=mr, other=0.0).to(tl.float32) + bl
            )
            q_vec = p_vec * thl * w_exp
            if SAVE_PQ:
                tl.store(p_ptr + e * R_th + offs_r, p_vec, mask=mr)
                tl.store(q_ptr + e * R_th + offs_r, q_vec, mask=mr)

            th2 = (
                tl.load(
                    th_all_ptr + th_e + C1_OFF + offs_r[:, None] * F_out + offs_fo[None, :],
                    mask=m_rfo,
                    other=0.0,
                ).to(tl.float32)
                + b2
            )
            out_acc += tl.sum(q_vec[:, None] * th2, axis=0)

        tl.store(out_ptr + pid_n * F_out + offs_fo, out_acc, mask=mfo)

    @triton.jit
    def _deco_gconv_contract_bwd_kernel(
        g_out_ptr,
        th_all_ptr,
        x1_ptr,
        d_labels_ptr,
        b_th1_ptr,
        b_th2_ptr,
        b_thl_ptr,
        p_ptr,
        q_ptr,
        g_th_all_ptr,
        g_x1_ptr,
        g_d_labels_ptr,
        g_p_ptr,
        N_e,
        K_nn: tl.constexpr,
        F_in: tl.constexpr,
        F_out: tl.constexpr,
        R_th: tl.constexpr,
        STRIDE_E: tl.constexpr,
        C1_OFF: tl.constexpr,
        C2_OFF: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_FI: tl.constexpr,
        BLOCK_FO: tl.constexpr,
    ):
        """Single-kernel backward for low-rank GConv contraction writing directly into `g_th_all`."""
        e = tl.program_id(0)
        node_idx = e // K_nn
        offs_r = tl.arange(0, BLOCK_R)
        offs_fi = tl.arange(0, BLOCK_FI)
        offs_fo = tl.arange(0, BLOCK_FO)
        mr = offs_r < R_th
        mfi = offs_fi < F_in
        mfo = offs_fo < F_out
        m_rfi = mr[:, None] & mfi[None, :]
        m_rfo = mr[:, None] & mfo[None, :]

        th_e = e * STRIDE_E
        go = tl.load(g_out_ptr + node_idx * F_out + offs_fo, mask=mfo, other=0.0).to(tl.float32)
        dl = tl.load(d_labels_ptr + e).to(tl.float32)
        w_exp = tl.exp(-dl * 0.1)
        p_vec = tl.load(p_ptr + e * R_th + offs_r, mask=mr, other=0.0).to(tl.float32)
        q_vec = tl.load(q_ptr + e * R_th + offs_r, mask=mr, other=0.0).to(tl.float32)

        b2 = tl.load(
            b_th2_ptr + offs_r[:, None] * F_out + offs_fo[None, :], mask=m_rfo, other=0.0
        ).to(tl.float32)
        th2 = (
            tl.load(
                th_all_ptr + th_e + C1_OFF + offs_r[:, None] * F_out + offs_fo[None, :],
                mask=m_rfo,
                other=0.0,
            ).to(tl.float32)
            + b2
        )
        g_q = tl.sum(th2 * go[None, :], axis=1)
        g_th2 = q_vec[:, None] * go[None, :]
        tl.store(
            g_th_all_ptr + th_e + C1_OFF + offs_r[:, None] * F_out + offs_fo[None, :],
            g_th2,
            mask=m_rfo,
        )

        bl = tl.load(b_thl_ptr + offs_r, mask=mr, other=0.0).to(tl.float32)
        thl = tl.load(th_all_ptr + th_e + C2_OFF + offs_r, mask=mr, other=0.0).to(tl.float32) + bl
        g_p = g_q * thl * w_exp
        g_thl = g_q * p_vec * w_exp
        g_dl = -0.1 * tl.sum(tl.where(mr, g_q * q_vec, 0.0), axis=0)
        tl.store(g_th_all_ptr + th_e + C2_OFF + offs_r, g_thl, mask=mr)
        tl.store(g_p_ptr + e * R_th + offs_r, g_p, mask=mr)
        tl.store(g_d_labels_ptr + e, g_dl)

        x1 = tl.load(x1_ptr + e * F_in + offs_fi, mask=mfi, other=0.0).to(tl.float32)
        b1 = tl.load(
            b_th1_ptr + offs_r[:, None] * F_in + offs_fi[None, :], mask=m_rfi, other=0.0
        ).to(tl.float32)
        th1 = (
            tl.load(
                th_all_ptr + th_e + offs_r[:, None] * F_in + offs_fi[None, :],
                mask=m_rfi,
                other=0.0,
            ).to(tl.float32)
            + b1
        )
        g_x1 = tl.sum(th1 * g_p[:, None], axis=0)
        g_th1 = g_p[:, None] * x1[None, :]
        tl.store(g_x1_ptr + e * F_in + offs_fi, g_x1, mask=mfi)
        tl.store(g_th_all_ptr + th_e + offs_r[:, None] * F_in + offs_fi[None, :], g_th1, mask=m_rfi)


class _TritonDecoGConvContractFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        th_all: Tensor,
        x1_flat: Tensor,
        d_labels: Tensor,
        b_th1: Tensor,
        b_th2: Tensor,
        b_thl: Tensor,
        bsz: int,
        n_pts: int,
        k_nn: int,
        f_in: int,
        f_out: int,
        r_th: int,
    ) -> Tensor:
        th_c = th_all.contiguous()
        x1_c = x1_flat.contiguous()
        dl_c = d_labels.reshape(-1).contiguous()
        b1_c = b_th1.contiguous()
        b2_c = b_th2.contiguous()
        bl_c = b_thl.contiguous()
        bn = bsz * n_pts
        n_e = bn * k_nn
        c1_off = r_th * f_in
        c2_off = c1_off + r_th * f_out
        stride_e = c2_off + r_th

        out_2d = torch.empty((bn, f_out), device=th_c.device, dtype=th_c.dtype)
        p_buf = torch.empty((n_e, r_th), device=th_c.device, dtype=torch.float32)
        q_buf = torch.empty((n_e, r_th), device=th_c.device, dtype=torch.float32)
        block_r = max(16, triton.next_power_of_2(r_th))
        block_fi = max(16, triton.next_power_of_2(f_in))
        block_fo = max(16, triton.next_power_of_2(f_out))

        _deco_gconv_contract_fwd_kernel[(bn,)](
            th_c,
            x1_c,
            dl_c,
            b1_c,
            b2_c,
            bl_c,
            out_2d,
            p_buf,
            q_buf,
            bn,
            k_nn,
            f_in,
            f_out,
            r_th,
            stride_e,
            c1_off,
            c2_off,
            SAVE_PQ=True,
            BLOCK_R=block_r,
            BLOCK_FI=block_fi,
            BLOCK_FO=block_fo,
            num_warps=4,
        )
        ctx.save_for_backward(th_c, x1_c, dl_c, b1_c, b2_c, bl_c, p_buf, q_buf)
        ctx.meta = (
            bsz,
            n_pts,
            k_nn,
            f_in,
            f_out,
            r_th,
            stride_e,
            c1_off,
            c2_off,
            d_labels.shape,
            d_labels.dtype,
            b_th1.shape,
            b_th1.dtype,
            b_th2.shape,
            b_th2.dtype,
            b_thl.shape,
            b_thl.dtype,
        )
        return out_2d.reshape(bsz, f_out, n_pts)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        th_c, x1_c, dl_c, b1_c, b2_c, bl_c, p_buf, q_buf = ctx.saved_tensors
        (
            bsz,
            n_pts,
            k_nn,
            f_in,
            f_out,
            r_th,
            stride_e,
            c1_off,
            c2_off,
            dl_shape,
            dl_dt,
            b1_shape,
            b1_dt,
            b2_shape,
            b2_dt,
            bl_shape,
            bl_dt,
        ) = ctx.meta
        bn = bsz * n_pts
        n_e = bn * k_nn
        go_2d = grad_out.reshape(bn, f_out).contiguous()

        g_th_all = torch.empty_like(th_c)
        g_x1 = torch.empty_like(x1_c)
        g_dl = torch.empty((n_e,), device=th_c.device, dtype=torch.float32)
        g_p = torch.empty((n_e, r_th), device=th_c.device, dtype=torch.float32)

        block_r = max(16, triton.next_power_of_2(r_th))
        block_fi = max(16, triton.next_power_of_2(f_in))
        block_fo = max(16, triton.next_power_of_2(f_out))
        _deco_gconv_contract_bwd_kernel[(n_e,)](
            go_2d,
            th_c,
            x1_c,
            dl_c,
            b1_c,
            b2_c,
            bl_c,
            p_buf,
            q_buf,
            g_th_all,
            g_x1,
            g_dl,
            g_p,
            n_e,
            k_nn,
            f_in,
            f_out,
            r_th,
            stride_e,
            c1_off,
            c2_off,
            BLOCK_R=block_r,
            BLOCK_FI=block_fi,
            BLOCK_FO=block_fo,
            num_warps=4,
        )
        g_b1 = torch.matmul(g_p.t(), x1_c.float()).to(b1_dt).view(b1_shape)
        q_node = q_buf.view(bn, k_nn, r_th).sum(dim=1)
        g_b2 = torch.matmul(q_node.t(), go_2d.float()).to(b2_dt).view(b2_shape)
        g_bl = g_th_all[:, c2_off:].sum(dim=0, dtype=torch.float32).to(bl_dt).view(bl_shape)
        return (
            g_th_all,
            g_x1,
            g_dl.to(dl_dt).view(dl_shape),
            g_b1,
            g_b2,
            g_bl,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def deco_gconv_contract_cuda(
    th_all: Tensor,
    x1_flat: Tensor,
    d_labels: Tensor,
    b_th1: Tensor,
    b_th2: Tensor,
    b_thl: Tensor,
    *,
    bsz: int,
    n_pts: int,
    k_nn: int,
    f_in: int,
    f_out: int,
    r_th: int,
) -> Tensor | None:
    """Run fused Triton low-rank DeCo GConv contraction when supported, else return `None`."""
    if not (
        _HAS_TRITON
        and can_use_triton_pn2(th_all, k_nn)
        and r_th <= 32
        and f_in <= 256
        and f_out <= 256
    ):
        return None
    if not torch.is_grad_enabled():
        th_c = th_all.contiguous()
        x1_c = x1_flat.contiguous()
        dl_c = d_labels.reshape(-1).contiguous()
        bn = bsz * n_pts
        c1_off = r_th * f_in
        c2_off = c1_off + r_th * f_out
        stride_e = c2_off + r_th
        out_2d = torch.empty((bn, f_out), device=th_c.device, dtype=th_c.dtype)
        _deco_gconv_contract_fwd_kernel[(bn,)](
            th_c,
            x1_c,
            dl_c,
            b_th1.contiguous(),
            b_th2.contiguous(),
            b_thl.contiguous(),
            out_2d,
            out_2d,  # unused when SAVE_PQ=False
            out_2d,  # unused when SAVE_PQ=False
            bn,
            k_nn,
            f_in,
            f_out,
            r_th,
            stride_e,
            c1_off,
            c2_off,
            SAVE_PQ=False,
            BLOCK_R=max(16, triton.next_power_of_2(r_th)),
            BLOCK_FI=max(16, triton.next_power_of_2(f_in)),
            BLOCK_FO=max(16, triton.next_power_of_2(f_out)),
            num_warps=4,
        )
        return out_2d.reshape(bsz, f_out, n_pts)
    return _TritonDecoGConvContractFn.apply(
        th_all,
        x1_flat,
        d_labels,
        b_th1,
        b_th2,
        b_thl,
        bsz,
        n_pts,
        k_nn,
        f_in,
        f_out,
        r_th,
    )
