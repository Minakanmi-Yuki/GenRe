"""Isolated Triton kernels for EdgeGraspNet CSR ReLU-add and online EdgeConv MaxPool."""

from __future__ import annotations

import torch
from torch import Tensor

from genre.kernels.runtime import choose_reduction_grid_blocks

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


if triton is not None:

    @triton.jit
    def _relu_add_ball_csr_fwd_kernel(
        hx_ptr,
        hg_ptr,
        off_ptr,
        cnt_ptr,
        y_ptr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused `y[n, c] = ReLU(hx[n, c] + hg[b, c])` over CSR ball segments."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        ci64 = c.to(tl.int64)
        off = tl.load(off_ptr + b).to(tl.int64)
        cnt = tl.load(cnt_ptr + b).to(tl.int32)
        hg = tl.load(hg_ptr + b * c64 + ci64, mask=vc, other=0.0).to(tl.float32)
        t = 0
        while t < cnt:
            node = off + t
            base = node * c64 + ci64
            hx = tl.load(hx_ptr + base, mask=vc, other=0.0).to(tl.float32)
            y = tl.maximum(hx + hg, 0.0)
            tl.store(y_ptr + base, y.to(y_ptr.dtype.element_ty), mask=vc)
            t += 1

    @triton.jit
    def _relu_add_ball_csr_bwd_kernel(
        gy_ptr,
        y_ptr,
        off_ptr,
        cnt_ptr,
        ghx_ptr,
        ghg_ptr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic CSR backward for `y = ReLU(hx + hg[b])` saving only `y`."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        vc = c < C
        c64 = tl.cast(C, tl.int64)
        ci64 = c.to(tl.int64)
        off = tl.load(off_ptr + b).to(tl.int64)
        cnt = tl.load(cnt_ptr + b).to(tl.int32)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        t = 0
        while t < cnt:
            node = off + t
            base = node * c64 + ci64
            yv = tl.load(y_ptr + base, mask=vc, other=0.0).to(tl.float32)
            gy = tl.load(gy_ptr + base, mask=vc, other=0.0).to(tl.float32)
            g = tl.where(yv > 0.0, gy, 0.0)
            tl.store(ghx_ptr + base, g.to(ghx_ptr.dtype.element_ty), mask=vc)
            acc += g
            t += 1
        tl.store(ghg_ptr + b * c64 + ci64, acc.to(ghg_ptr.dtype.element_ty), mask=vc)

    @triton.jit
    def _eg_conv_maxpool_fwd_kernel(
        src_ptr,
        dst_ptr,
        nb_ptr,
        valid_ptr,
        w2_ptr,
        b2_ptr,
        out_ptr,
        bk_ptr,
        K: tl.constexpr,
        C_MID: tl.constexpr,
        C_OUT: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_VALID: tl.constexpr,
        SAVE_BK: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Online zero-3D `ReLU(max_k (ReLU(src[nb[n,k]] - dst[n]) @ W2^T + b2))`."""
        n = tl.program_id(0).to(tl.int64)
        offs_k = tl.arange(0, 16)
        offs_ci = tl.arange(0, C_MID)
        mk = offs_k < K

        nb_k = tl.load(nb_ptr + n * K + offs_k, mask=mk, other=0).to(tl.int64)
        if HAS_VALID:  # noqa: SIM108
            vk = mk & (tl.load(valid_ptr + n * K + offs_k, mask=mk, other=0) != 0)
        else:
            vk = mk
        dst_row = tl.load(dst_ptr + n * C_MID + offs_ci).to(tl.float32)
        src_tile = tl.load(
            src_ptr + nb_k[:, None] * C_MID + offs_ci[None, :],
            mask=mk[:, None],
            other=0.0,
        ).to(tl.float32)
        e_tile = tl.maximum(src_tile - dst_row[None, :], 0.0).to(w2_ptr.dtype.element_ty)

        for co_st in tl.static_range(0, C_OUT, BLOCK_CO):
            offs_co = co_st + tl.arange(0, BLOCK_CO)
            w2_t = tl.load(w2_ptr + offs_co[None, :] * C_MID + offs_ci[:, None])
            if DOT_IEEE:  # noqa: SIM108
                y = tl.dot(e_tile, w2_t, input_precision="ieee")
            else:
                y = tl.dot(e_tile, w2_t)
            if HAS_BIAS:
                b2_v = tl.load(b2_ptr + offs_co).to(tl.float32)
                y = y + b2_v[None, :]
            y = tl.where(vk[:, None], y, -float("inf"))
            best_v, best_k = tl.max(y, axis=0, return_indices=True)
            out_v = tl.maximum(best_v, 0.0)
            tl.store(out_ptr + n * C_OUT + offs_co, out_v.to(out_ptr.dtype.element_ty))
            if SAVE_BK:
                bk_val = tl.where(
                    best_v > 0.0, best_k.to(tl.int8), tl.full((BLOCK_CO,), -1, dtype=tl.int8)
                )
                tl.store(bk_ptr + n * C_OUT + offs_co, bk_val)

    @triton.jit
    def _eg_conv_bwd_ge_dst_src_kernel(
        gout_ptr,
        bk_ptr,
        w2_ptr,
        src_ptr,
        dst_ptr,
        nb_ptr,
        valid_ptr,
        g_src_ptr,
        g_dst_ptr,
        K: tl.constexpr,
        C_MID: tl.constexpr,
        C_OUT: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        HAS_VALID: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Zero-3D backward computing `g_dst` (zero-atomic) and `g_src` (FP32 atomic)."""
        n = tl.program_id(0).to(tl.int64)
        offs_k = tl.arange(0, 16)
        offs_ci = tl.arange(0, C_MID)
        mk = offs_k < K
        if HAS_VALID:  # noqa: SIM108
            vk = mk & (tl.load(valid_ptr + n * K + offs_k, mask=mk, other=0) != 0)
        else:
            vk = mk

        ge = tl.zeros((16, C_MID), dtype=tl.float32)
        for co_st in tl.static_range(0, C_OUT, BLOCK_CO):
            offs_co = co_st + tl.arange(0, BLOCK_CO)
            bk = tl.load(bk_ptr + n * C_OUT + offs_co).to(tl.int32)
            go = tl.load(gout_ptr + n * C_OUT + offs_co).to(tl.float32)
            hit = (bk[None, :] == offs_k[:, None]) & vk[:, None]
            s_mat = tl.where(hit, go[None, :], 0.0).to(w2_ptr.dtype.element_ty)
            w2_tile = tl.load(w2_ptr + offs_co[:, None] * C_MID + offs_ci[None, :])
            if DOT_IEEE:
                ge = tl.dot(s_mat, w2_tile, ge, input_precision="ieee")
            else:
                ge = tl.dot(s_mat, w2_tile, ge)

        nb_k = tl.load(nb_ptr + n * K + offs_k, mask=mk, other=0).to(tl.int64)
        dst_row = tl.load(dst_ptr + n * C_MID + offs_ci).to(tl.float32)
        src_tile = tl.load(
            src_ptr + nb_k[:, None] * C_MID + offs_ci[None, :],
            mask=mk[:, None],
            other=0.0,
        ).to(tl.float32)
        pre_e = src_tile - dst_row[None, :]
        ge = tl.where((pre_e > 0.0) & vk[:, None], ge, 0.0)

        tl.store(g_dst_ptr + n * C_MID + offs_ci, -tl.sum(ge, axis=0))
        tl.atomic_add(
            g_src_ptr + nb_k[:, None] * C_MID + offs_ci[None, :],
            ge,
            mask=vk[:, None],
        )

    @triton.jit
    def _eg_conv_bwd_dw2_kernel(
        gout_ptr,
        bk_ptr,
        src_ptr,
        dst_ptr,
        nb_ptr,
        part_dw2_ptr,
        N,
        NODES_PER_CTA,
        K: tl.constexpr,
        C_MID: tl.constexpr,
        C_OUT: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_CI: tl.constexpr,
        DOT_IEEE: tl.constexpr,
    ):
        """Zero-atomic sparse winner weight gradient `dw2 = sum_n S_n^T @ ReLU(src[nb_n] - dst_n)`."""
        pid_g = tl.program_id(0)
        pid_co = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_k = tl.arange(0, 16)
        offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mk = offs_k < K

        n_st = pid_g * NODES_PER_CTA
        n_ed = tl.minimum(n_st + NODES_PER_CTA, N)
        acc = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)
        zero_s = tl.zeros((BLOCK_CO, 16), dtype=gout_ptr.dtype.element_ty)

        for n in range(n_st, n_ed):
            n64 = tl.cast(n, tl.int64)
            bk = tl.load(bk_ptr + n64 * C_OUT + offs_co).to(tl.int32)
            go = tl.load(gout_ptr + n64 * C_OUT + offs_co).to(gout_ptr.dtype.element_ty)
            hit = (bk[:, None] == offs_k[None, :]) & mk[None, :]
            s_mat = tl.where(hit, go[:, None], zero_s)

            nb_k = tl.load(nb_ptr + n64 * K + offs_k, mask=mk, other=0).to(tl.int64)
            dst_row = tl.load(dst_ptr + n64 * C_MID + offs_ci).to(tl.float32)
            src_tile = tl.load(
                src_ptr + nb_k[:, None] * C_MID + offs_ci[None, :],
                mask=mk[:, None],
                other=0.0,
            ).to(tl.float32)
            e_tile = tl.maximum(src_tile - dst_row[None, :], 0.0).to(gout_ptr.dtype.element_ty)
            if DOT_IEEE:
                acc = tl.dot(s_mat, e_tile, acc, input_precision="ieee")
            else:
                acc = tl.dot(s_mat, e_tile, acc)

        out_base = (
            pid_g.to(tl.int64) * (C_OUT * C_MID)
            + offs_co[:, None].to(tl.int64) * C_MID
            + offs_ci[None, :].to(tl.int64)
        )
        tl.store(part_dw2_ptr + out_base, acc)


class _ReLUAddBallCSRFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hx: Tensor, hg: Tensor, offsets: Tensor, counts: Tensor) -> Tensor:
        hxc = hx.contiguous()
        hgc = hg.contiguous()
        off = offsets.contiguous()
        cnt = counts.contiguous()
        n_balls, c_dim = int(hgc.shape[0]), int(hgc.shape[1])
        y = torch.empty_like(hxc)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _relu_add_ball_csr_fwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                hxc, hgc, off, cnt, y, C=c_dim, BLOCK_C=block_c, num_warps=4 if block_c >= 64 else 2
            )
        ctx.save_for_backward(y, off, cnt)
        ctx.hg_shape = hgc.shape
        ctx.hg_dtype = hgc.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        y, off, cnt = ctx.saved_tensors
        gy = grad_out.contiguous()
        n_balls, c_dim = int(ctx.hg_shape[0]), int(ctx.hg_shape[1])
        ghx = torch.empty_like(y)
        ghg = torch.empty(ctx.hg_shape, dtype=ctx.hg_dtype, device=y.device)
        if n_balls > 0 and c_dim > 0:
            block_c = min(128, triton.next_power_of_2(max(32, c_dim)))
            _relu_add_ball_csr_bwd_kernel[(n_balls, triton.cdiv(c_dim, block_c))](
                gy,
                y,
                off,
                cnt,
                ghx,
                ghg,
                C=c_dim,
                BLOCK_C=block_c,
                num_warps=4 if block_c >= 64 else 2,
            )
        return ghx, ghg, None, None


class _FusedEdgeConvMaxPoolFn(torch.autograd.Function):
    """Zero-3D online Triton EdgeConv + MaxPool (`ReLU(max_k(ReLU(src[nb]-dst)@W2^T + b2))`)."""

    @staticmethod
    def forward(
        ctx,
        src_term: Tensor,
        dst_term: Tensor,
        nb_idx: Tensor,
        nb_valid: Tensor | None,
        w2: Tensor,
        b2: Tensor | None,
        act_dtype: torch.dtype,
    ) -> Tensor:
        src_c = src_term.contiguous()
        dst_c = dst_term.contiguous()
        nb_c = nb_idx.contiguous()
        n_nodes, k_dim = int(nb_c.shape[0]), int(nb_c.shape[1])
        c_mid = int(src_c.shape[1])
        c_out = int(w2.shape[0])
        w2_c = w2.to(act_dtype).contiguous()
        has_bias = b2 is not None
        b2_c = b2.float().contiguous() if has_bias else w2_c
        has_valid = nb_valid is not None
        v_u8 = nb_valid.to(torch.uint8).contiguous() if has_valid else nb_c
        dot_ieee = act_dtype == torch.float32
        need_save = bool(any(ctx.needs_input_grad))

        out = torch.empty((n_nodes, c_out), dtype=act_dtype, device=src_c.device)
        bk = (
            torch.empty((n_nodes, c_out), dtype=torch.int8, device=src_c.device)
            if need_save
            else out
        )
        if n_nodes > 0:
            block_co = min(64, c_out)
            _eg_conv_maxpool_fwd_kernel[(n_nodes,)](
                src_c,
                dst_c,
                nb_c,
                v_u8,
                w2_c,
                b2_c,
                out,
                bk,
                K=k_dim,
                C_MID=c_mid,
                C_OUT=c_out,
                BLOCK_CO=block_co,
                HAS_BIAS=has_bias,
                HAS_VALID=has_valid,
                SAVE_BK=need_save,
                DOT_IEEE=dot_ieee,
                num_warps=4,
            )
        if need_save:
            saved_v = v_u8 if has_valid else torch.empty(0, device=src_c.device, dtype=torch.uint8)
            ctx.save_for_backward(src_c, dst_c, nb_c, saved_v, w2_c, bk)
            ctx.meta = (
                k_dim,
                c_mid,
                c_out,
                has_bias,
                has_valid,
                dot_ieee,
                act_dtype,
                w2.dtype,
                b2.dtype if has_bias else None,
            )
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        src_c, dst_c, nb_c, v_u8, w2_c, bk = ctx.saved_tensors
        k_dim, c_mid, c_out, has_bias, has_valid, dot_ieee, act_dtype, w2_dtype, b2_dtype = ctx.meta
        n_nodes = int(nb_c.shape[0])
        gout_c = grad_out.to(act_dtype).contiguous()

        g_src = torch.zeros_like(src_c, dtype=torch.float32)
        g_dst = torch.empty_like(dst_c, dtype=torch.float32)
        if n_nodes > 0:
            block_co = min(64, c_out)
            _eg_conv_bwd_ge_dst_src_kernel[(n_nodes,)](
                gout_c,
                bk,
                w2_c,
                src_c,
                dst_c,
                nb_c,
                v_u8 if has_valid else nb_c,
                g_src,
                g_dst,
                K=k_dim,
                C_MID=c_mid,
                C_OUT=c_out,
                BLOCK_CO=block_co,
                HAS_VALID=has_valid,
                DOT_IEEE=dot_ieee,
                num_warps=4,
            )

        g_w2 = None
        if ctx.needs_input_grad[4]:
            if n_nodes > 0:
                bco = min(128, c_out)
                bci = min(128, c_mid)
                g_split = choose_reduction_grid_blocks(
                    src_c.device,
                    n_nodes,
                    min_items_per_cta=32,
                    target_waves=2 if (c_out >= 128 and c_mid >= 128) else 4,
                    max_cap=512,
                    divisor=(c_out // bco) * (c_mid // bci),
                )
                npc = (n_nodes + g_split - 1) // g_split
                grid_g = triton.cdiv(n_nodes, npc)
                part_dw2 = torch.empty(
                    (grid_g, c_out, c_mid), dtype=torch.float32, device=src_c.device
                )
                _eg_conv_bwd_dw2_kernel[(grid_g, c_out // bco, c_mid // bci)](
                    gout_c,
                    bk,
                    src_c,
                    dst_c,
                    nb_c,
                    part_dw2,
                    n_nodes,
                    npc,
                    K=k_dim,
                    C_MID=c_mid,
                    C_OUT=c_out,
                    BLOCK_CO=bco,
                    BLOCK_CI=bci,
                    DOT_IEEE=dot_ieee,
                    num_warps=4,
                )
                g_w2 = part_dw2.sum(dim=0).to(w2_dtype)
            else:
                g_w2 = torch.zeros((c_out, c_mid), dtype=w2_dtype, device=src_c.device)

        g_b2 = None
        if has_bias and ctx.needs_input_grad[5]:
            g_b2 = torch.where(bk >= 0, gout_c.float(), 0.0).sum(dim=0).to(b2_dtype)

        return g_src.to(src_c.dtype), g_dst.to(dst_c.dtype), None, None, g_w2, g_b2, None


def has_edge_grasp_triton() -> bool:
    """Return True if Triton is importable for EdgeGraspNet CUDA kernels."""
    return triton is not None


def relu_add_ball_csr(hx: Tensor, hg: Tensor, offsets: Tensor, counts: Tensor) -> Tensor:
    """Run fused CSR `ReLU(hx + hg[b])` across ball segments."""
    return _ReLUAddBallCSRFn.apply(hx, hg, offsets, counts)


def fused_edge_conv_maxpool(
    src_term: Tensor,
    dst_term: Tensor,
    nb_idx: Tensor,
    nb_valid: Tensor | None,
    *,
    w2: Tensor,
    b2: Tensor | None,
    act_dtype: torch.dtype,
) -> Tensor:
    """Run online zero-3D Triton EdgeConv + MaxPool."""
    return _FusedEdgeConvMaxPoolFn.apply(src_term, dst_term, nb_idx, nb_valid, w2, b2, act_dtype)
