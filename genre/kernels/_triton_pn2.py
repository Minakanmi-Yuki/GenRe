"""Fused Triton PointNet++ Set Abstraction kernels and BN-exact chunk checkpointing.

Provides drop-in, state_dict-preserving CUDA acceleration for PointNet++ SA/MLP stacks:
  - Single-pass Chan/Welford tiled 2D BatchNorm statistics on contiguous `(N, C)` activations.
  - Fused `BN + ReLU` forward/backward without reading saved `y` in backward.
  - Fused `BN [+ ReLU] + max(dim=K)` forward/backward over contiguous `(K, C)` neighbor tiles,
    eliminating the 4D post-BN activation write and sparse scatter-zero backward allocation.
  - Exact algebraic `W_xyz / W_f` Layer-0 split (`u[idx] - v`) eliminating 16x-32x redundant
    GEMM FLOPs and 4D grouped feature buffers in `SA2+` and `eval()` inference.
  - Exact `eval()` BN-into-Linear weight folding for zero-BN inference.
  - `bn_exact_chunk_checkpoint`: general multi-chunk activation checkpointing that updates
    every BatchNorm's `running_mean / running_var / num_batches_tracked` exactly once during
    forward, caches discrete `FPS / ball_query` indices and per-BN `(mean, invstd)` statistics,
    and replays 1 chunk at a time during backward so peak training VRAM stays `< 3 GB`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.kernels.geom import can_use_triton
from genre.kernels.runtime import (
    choose_reduction_grid_blocks,
    choose_triton_gemm_tile,
    get_cuda_device_caps,
)


def _bn_tile_n(block_c: int) -> int:
    """Use `BLOCK_N=128` for maximum HBM streaming throughput across BN kernels."""
    return 128


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# BN-exact chunk checkpoint replay buffer (thread-local context)
# ---------------------------------------------------------------------------

_REPLAY_TLS = threading.local()


@dataclass
class ChunkReplayBuffer:
    """Caches discrete indices and per-BN `(mean, invstd)` across a single chunk's record -> replay."""

    mode: str = "record"  # "record" | "replay"
    indices: list[Tensor] = field(default_factory=list)
    bn_stats: list[tuple[Tensor, Tensor]] = field(default_factory=list)
    _idx_cursor: int = 0
    _bn_cursor: int = 0

    def reset_for_replay(self) -> None:
        self.mode = "replay"
        self._idx_cursor = 0
        self._bn_cursor = 0

    def clear(self) -> None:
        self.indices.clear()
        self.bn_stats.clear()
        self._idx_cursor = 0
        self._bn_cursor = 0

    def record_index(self, t: Tensor) -> Tensor:
        self.indices.append(t.detach())
        return t

    def next_index(self) -> Tensor:
        out = self.indices[self._idx_cursor]
        self._idx_cursor += 1
        return out

    def record_bn_stats(self, mean: Tensor, invstd: Tensor) -> None:
        self.bn_stats.append((mean.detach(), invstd.detach()))

    def next_bn_stats(self) -> tuple[Tensor, Tensor]:
        out = self.bn_stats[self._bn_cursor]
        self._bn_cursor += 1
        return out


def get_active_replay_buffer() -> ChunkReplayBuffer | None:
    return getattr(_REPLAY_TLS, "buf", None)


@contextmanager
def _use_replay_buffer(buf: ChunkReplayBuffer | None):
    prev = getattr(_REPLAY_TLS, "buf", None)
    _REPLAY_TLS.buf = buf
    try:
        yield buf
    finally:
        _REPLAY_TLS.buf = prev


def _snapshot_bn_states(
    bn_modules: Sequence[nn.modules.batchnorm._BatchNorm],
) -> list[tuple[Tensor | None, Tensor | None, Tensor | None]]:
    return [
        (
            None if bn.running_mean is None else bn.running_mean.detach().clone(),
            None if bn.running_var is None else bn.running_var.detach().clone(),
            None if bn.num_batches_tracked is None else bn.num_batches_tracked.detach().clone(),
        )
        for bn in bn_modules
    ]


def _restore_bn_states(
    bn_modules: Sequence[nn.modules.batchnorm._BatchNorm],
    snap: Sequence[tuple[Tensor | None, Tensor | None, Tensor | None]],
) -> None:
    for bn, (rm, rv, nbt) in zip(bn_modules, snap, strict=True):
        if rm is not None and bn.running_mean is not None:
            bn.running_mean.copy_(rm)
        if rv is not None and bn.running_var is not None:
            bn.running_var.copy_(rv)
        if nbt is not None and bn.num_batches_tracked is not None:
            bn.num_batches_tracked.copy_(nbt)


class _BNExactChunkCheckpointFn(torch.autograd.Function):
    """Autograd function executing one chunk under `no_grad` in forward and replaying 1 chunk at a time in backward."""

    @staticmethod
    def forward(
        ctx,
        run_chunk_fn: Callable[..., Tensor],
        bn_modules: tuple[nn.modules.batchnorm._BatchNorm, ...],
        device: torch.device,
        n_inputs: int,
        *all_tensors: Tensor,
    ) -> Tensor:
        inputs = all_tensors[:n_inputs]
        params = all_tensors[n_inputs:]

        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        bn_pre = _snapshot_bn_states(bn_modules)
        replay_buf = ChunkReplayBuffer(mode="record")

        with torch.no_grad(), _use_replay_buffer(replay_buf):
            out = run_chunk_fn(*inputs)

        ctx.run_chunk_fn = run_chunk_fn
        ctx.bn_modules = bn_modules
        ctx.bn_pre = bn_pre
        ctx.device = device
        ctx.n_inputs = n_inputs
        ctx.replay_buf = replay_buf
        ctx.cpu_rng = cpu_rng
        ctx.cuda_rng = cuda_rng
        ctx.autocast_enabled = torch.is_autocast_enabled(device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(device.type) if ctx.autocast_enabled else None
        ctx.params = params
        ctx.save_for_backward(*inputs)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        inputs = ctx.saved_tensors
        params: tuple[Tensor, ...] = ctx.params
        detached_inputs = tuple(
            t.detach().requires_grad_(t.requires_grad) if isinstance(t, Tensor) else t
            for t in inputs
        )

        # Save post-forward BN stats so replay never double-updates running buffers,
        # while restoring pre-chunk stats so any `eff_training=False` BN sees identical stats.
        bn_post = _snapshot_bn_states(ctx.bn_modules)
        _restore_bn_states(ctx.bn_modules, ctx.bn_pre)

        cpu_rng_now = torch.random.get_rng_state()
        cuda_rng_now = torch.cuda.get_rng_state(ctx.device) if ctx.device.type == "cuda" else None
        torch.random.set_rng_state(ctx.cpu_rng)
        if ctx.cuda_rng is not None:
            torch.cuda.set_rng_state(ctx.cuda_rng, ctx.device)

        ctx.replay_buf.reset_for_replay()
        ac_ctx = (
            torch.autocast(device_type=ctx.device.type, dtype=ctx.autocast_dtype)
            if ctx.autocast_enabled
            else nullcontext()
        )
        req_input_pos = [
            i for i, t in enumerate(detached_inputs) if isinstance(t, Tensor) and t.requires_grad
        ]
        req_param_pos = [i for i, p in enumerate(params) if p.requires_grad]
        grad_targets = [detached_inputs[i] for i in req_input_pos] + [
            params[i] for i in req_param_pos
        ]

        out: Tensor | None = None
        try:
            with torch.enable_grad(), ac_ctx, _use_replay_buffer(ctx.replay_buf):
                out = ctx.run_chunk_fn(*detached_inputs)
                computed = (
                    torch.autograd.grad(out, grad_targets, grad_out, allow_unused=True)
                    if grad_targets
                    else ()
                )
        finally:
            _restore_bn_states(ctx.bn_modules, bn_post)
            torch.random.set_rng_state(cpu_rng_now)
            if cuda_rng_now is not None:
                torch.cuda.set_rng_state(cuda_rng_now, ctx.device)
            ctx.replay_buf.clear()
            del out

        in_grads: list[Tensor | None] = [None] * ctx.n_inputs
        for idx, g in zip(req_input_pos, computed[: len(req_input_pos)], strict=True):
            in_grads[idx] = g
        param_grads: list[Tensor | None] = [None] * len(params)
        for idx, g in zip(req_param_pos, computed[len(req_input_pos) :], strict=True):
            param_grads[idx] = g
        return (None, None, None, None, *in_grads, *param_grads)


def bn_exact_chunk_checkpoint(
    run_chunk_fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    *,
    modules: Sequence[nn.Module],
    device: torch.device,
) -> Tensor:
    """Run one chunk with BN-exact activation checkpointing (1-chunk peak VRAM, 1x BN running-stat update)."""
    # Exclude BNs handled by Triton replay buffer when all chunks run in training mode
    bn_list: list[nn.modules.batchnorm._BatchNorm] = []
    seen_bn: set[int] = set()
    params_list: list[Tensor] = []
    seen_p: set[int] = set()
    for mod in modules:
        for sub in mod.modules():
            if (
                isinstance(sub, nn.modules.batchnorm._BatchNorm)
                and not getattr(sub, "_genre_triton_replay_bn", False)
                and id(sub) not in seen_bn
            ):
                seen_bn.add(id(sub))
                bn_list.append(sub)
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen_p:
                seen_p.add(id(p))
                params_list.append(p)

    if not params_list and not any(t.requires_grad for t in inputs):
        return run_chunk_fn(*inputs)

    return _BNExactChunkCheckpointFn.apply(
        run_chunk_fn,
        tuple(bn_list),
        device,
        len(inputs),
        *inputs,
        *params_list,
    )


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _bn_chan_stats_kernel(
        x_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        N,
        C,
        ROWS_PER_CTA,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-pass shifted-sum parallel BN statistics on contiguous `(G, N, C)` (`G = grid(2)`)."""
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_g = tl.program_id(2)
        g_n_blocks = tl.num_programs(0)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C

        start_row = pid_n * ROWS_PER_CTA
        end_row = tl.minimum(start_row + ROWS_PER_CTA, N)
        n_cta = tl.maximum(end_row - start_row, 0)
        stat_idx = pid_g * g_n_blocks + pid_n

        if n_cta == 0:
            if pid_c == 0:
                tl.store(cnt_ptr + stat_idx, 0.0)
            tl.store(
                mean_ptr + stat_idx * C + offs_c, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=mc
            )
            tl.store(
                m2_ptr + stat_idx * C + offs_c, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=mc
            )
            return

        x_base = pid_g * (N * C)
        # Shift all rows in this CTA by its first row so sum(x_s^2) - sum(x_s)^2 / n is cancellation-proof.
        x0 = tl.load(x_ptr + x_base + start_row * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        acc_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for r in range(start_row, end_row, BLOCK_N):
            offs_n = r + tl.arange(0, BLOCK_N)
            mn = offs_n < end_row
            mask = mn[:, None] & mc[None, :]
            vals = tl.load(
                x_ptr + x_base + offs_n[:, None] * C + offs_c[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            xs = tl.where(mn[:, None], vals - x0[None, :], 0.0)
            acc_s += tl.sum(xs, axis=0)
            acc_sq += tl.sum(xs * xs, axis=0)

        nf = n_cta.to(tl.float32)
        mean_s = acc_s / nf
        m2_cta = tl.maximum(acc_sq - acc_s * mean_s, 0.0)
        if pid_c == 0:
            tl.store(cnt_ptr + stat_idx, nf)
        tl.store(mean_ptr + stat_idx * C + offs_c, x0 + mean_s, mask=mc)
        tl.store(m2_ptr + stat_idx * C + offs_c, m2_cta, mask=mc)

    @triton.jit
    def _bn_relu_fwd_kernel(
        x_ptr,
        y_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        beta_ptr,
        N,
        C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_NEG_SLOPE: tl.constexpr = False,
        neg_slope: tl.float32 = 0.0,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_g = tl.program_id(2)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        mask = (offs_n[:, None] < N) & mc[None, :]
        m = tl.load(mean_ptr + pid_g * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        iv = tl.load(invstd_ptr + pid_g * C + offs_c, mask=mc, other=1.0).to(tl.float32)
        g = tl.load(gamma_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        b = tl.load(beta_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        scale = g * iv
        shift = b - m * scale
        idx = pid_g * (N * C) + offs_n[:, None] * C + offs_c[None, :]
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        pre = x * scale[None, :] + shift[None, :]
        if HAS_NEG_SLOPE:  # noqa: SIM108
            y = tl.where(pre > 0.0, pre, pre * neg_slope)
        else:
            y = tl.maximum(pre, 0.0)
        tl.store(y_ptr + idx, y, mask=mask)

    @triton.jit
    def _bn_relu_bwd_stats_kernel(
        dy_ptr,
        x_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        beta_ptr,
        ps_dy_ptr,
        ps_dyx_ptr,
        N,
        C,
        ROWS_PER_CTA,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_NEG_SLOPE: tl.constexpr = False,
        neg_slope: tl.float32 = 0.0,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_g = tl.program_id(2)
        g_n_blocks = tl.num_programs(0)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        m = tl.load(mean_ptr + pid_g * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        iv = tl.load(invstd_ptr + pid_g * C + offs_c, mask=mc, other=1.0).to(tl.float32)
        g = tl.load(gamma_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        b = tl.load(beta_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        acc_dy = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dyx = tl.zeros((BLOCK_C,), dtype=tl.float32)
        start_row = pid_n * ROWS_PER_CTA
        end_row = tl.minimum(start_row + ROWS_PER_CTA, N)
        x_base = pid_g * (N * C)
        for r in range(start_row, end_row, BLOCK_N):
            offs_n = r + tl.arange(0, BLOCK_N)
            mask = (offs_n[:, None] < end_row) & mc[None, :]
            idx = x_base + offs_n[:, None] * C + offs_c[None, :]
            x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            xhat = (x - m[None, :]) * iv[None, :]
            pre = xhat * g[None, :] + b[None, :]
            if HAS_NEG_SLOPE:
                dy = tl.where(pre > 0.0, dy, dy * neg_slope)
            else:
                dy = tl.where(pre > 0.0, dy, 0.0)
            acc_dy += tl.sum(dy, axis=0)
            acc_dyx += tl.sum(dy * xhat, axis=0)
        stat_idx = pid_g * g_n_blocks + pid_n
        tl.store(ps_dy_ptr + stat_idx * C + offs_c, acc_dy, mask=mc)
        tl.store(ps_dyx_ptr + stat_idx * C + offs_c, acc_dyx, mask=mc)

    @triton.jit
    def _bn_relu_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        dx_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        beta_ptr,
        sum_dy_ptr,
        sum_dyx_ptr,
        N,
        C,
        inv_N,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_NEG_SLOPE: tl.constexpr = False,
        neg_slope: tl.float32 = 0.0,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_g = tl.program_id(2)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        mask = (offs_n[:, None] < N) & mc[None, :]
        m = tl.load(mean_ptr + pid_g * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        iv = tl.load(invstd_ptr + pid_g * C + offs_c, mask=mc, other=1.0).to(tl.float32)
        g = tl.load(gamma_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        b = tl.load(beta_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        sdy = tl.load(sum_dy_ptr + pid_g * C + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        sdyx = tl.load(sum_dyx_ptr + pid_g * C + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        g_iv = g * iv
        idx = pid_g * (N * C) + offs_n[:, None] * C + offs_c[None, :]
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        xhat = (x - m[None, :]) * iv[None, :]
        pre = xhat * g[None, :] + b[None, :]
        if HAS_NEG_SLOPE:
            dy = tl.where(pre > 0.0, dy, dy * neg_slope)
        else:
            dy = tl.where(pre > 0.0, dy, 0.0)
        dx = g_iv[None, :] * (dy - sdy[None, :] - xhat * sdyx[None, :])
        tl.store(dx_ptr + idx, dx, mask=mask)

    @triton.jit
    def _bn_relu_maxk_fwd_kernel(
        x_ptr,
        out_ptr,
        argmax_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        beta_ptr,
        BM,
        K,
        C,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        SAVE_ARGMAX: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        m = tl.load(mean_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        iv = tl.load(invstd_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        g = tl.load(gamma_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        b = tl.load(beta_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        scale = g * iv
        shift = b - m * scale

        best_v = tl.full((BLOCK_C,), -float("inf"), dtype=tl.float32)
        best_k = tl.zeros((BLOCK_C,), dtype=tl.int32)
        base = pid_bm * (K * C)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            xv = tl.load(
                x_ptr + base + offs_k[:, None] * C + offs_c[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            yv = xv * scale[None, :] + shift[None, :]
            if APPLY_RELU:
                yv = tl.maximum(yv, 0.0)
            yv = tl.where(mk[:, None], yv, -float("inf"))
            if SAVE_ARGMAX:
                cur_v, cur_rel_k = tl.max(yv, axis=0, return_indices=True)
                better = cur_v > best_v
                best_v = tl.where(better, cur_v, best_v)
                best_k = tl.where(better, k_st + cur_rel_k.to(tl.int32), best_k)
            else:
                cur_v = tl.max(yv, axis=0)
                best_v = tl.maximum(best_v, cur_v)

        tl.store(out_ptr + pid_bm * C + offs_c, best_v, mask=mc)
        if SAVE_ARGMAX:
            tl.store(argmax_ptr + pid_bm * C + offs_c, best_k.to(tl.int16), mask=mc)

    @triton.jit
    def _bn_relu_maxk_bwd_dx_kernel(
        gout_ptr,
        ywin_ptr,
        argmax_ptr,
        x_ptr,
        dx_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        sum_dy_ptr,
        sum_dyx_ptr,
        BM,
        K,
        C,
        inv_N,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        APPLY_RELU: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        m = tl.load(mean_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        iv = tl.load(invstd_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        g = tl.load(gamma_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        sdy = tl.load(sum_dy_ptr + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        sdyx = tl.load(sum_dyx_ptr + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        g_iv = g * iv

        bm_idx = pid_bm * C + offs_c
        gout = tl.load(gout_ptr + bm_idx, mask=mc, other=0.0).to(tl.float32)
        if APPLY_RELU:
            ywin = tl.load(ywin_ptr + bm_idx, mask=mc, other=0.0).to(tl.float32)
            dy_win = tl.where(ywin > 0.0, gout, 0.0)
        else:
            dy_win = gout
        k_win = tl.load(argmax_ptr + bm_idx, mask=mc, other=-1).to(tl.int32)

        base = pid_bm * (K * C)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            idx = base + offs_k[:, None] * C + offs_c[None, :]
            xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            xhat = (xv - m[None, :]) * iv[None, :]
            dy_k = tl.where(offs_k[:, None] == k_win[None, :], dy_win[None, :], 0.0)
            dx = g_iv[None, :] * (dy_k - sdy[None, :] - xhat * sdyx[None, :])
            tl.store(dx_ptr + idx, dx, mask=mask)

    @triton.jit
    def _relu_maxk_fwd_kernel(
        x_ptr,
        out_ptr,
        argmax_ptr,
        BM,
        K,
        C,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        SAVE_ARGMAX: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        best_v = tl.full((BLOCK_C,), -float("inf"), dtype=tl.float32)
        best_k = tl.zeros((BLOCK_C,), dtype=tl.int32)
        base = pid_bm * (K * C)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            xv = tl.load(
                x_ptr + base + offs_k[:, None] * C + offs_c[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            if APPLY_RELU:
                xv = tl.maximum(xv, 0.0)
            xv = tl.where(mk[:, None], xv, -float("inf"))
            if SAVE_ARGMAX:
                cur_v, cur_rel_k = tl.max(xv, axis=0, return_indices=True)
                better = cur_v > best_v
                best_v = tl.where(better, cur_v, best_v)
                best_k = tl.where(better, k_st + cur_rel_k.to(tl.int32), best_k)
            else:
                best_v = tl.maximum(best_v, tl.max(xv, axis=0))
        tl.store(out_ptr + pid_bm * C + offs_c, best_v, mask=mc)
        if SAVE_ARGMAX:
            tl.store(argmax_ptr + pid_bm * C + offs_c, best_k.to(tl.int16), mask=mc)

    @triton.jit
    def _relu_maxk_bwd_kernel(
        gout_ptr,
        ywin_ptr,
        argmax_ptr,
        dx_ptr,
        BM,
        K,
        C,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        APPLY_RELU: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        bm_idx = pid_bm * C + offs_c
        gout = tl.load(gout_ptr + bm_idx, mask=mc, other=0.0).to(tl.float32)
        if APPLY_RELU:
            ywin = tl.load(ywin_ptr + bm_idx, mask=mc, other=0.0).to(tl.float32)
            dy_win = tl.where(ywin > 0.0, gout, 0.0)
        else:
            dy_win = gout
        k_win = tl.load(argmax_ptr + bm_idx, mask=mc, other=-1).to(tl.int32)
        base = pid_bm * (K * C)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            dx = tl.where(offs_k[:, None] == k_win[None, :], dy_win[None, :], 0.0)
            tl.store(dx_ptr + base + offs_k[:, None] * C + offs_c[None, :], dx, mask=mask)

    @triton.jit
    def _gather_sub_fwd_kernel(
        u_ptr,
        v_ptr,
        idx_ptr,
        out_ptr,
        B,
        N_src,
        M,
        K,
        C,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        APPLY_RELU: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bm // M
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        v = tl.load(v_ptr + pid_bm * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        u_base = b * N_src * C
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            src_ids = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
            u_vals = tl.load(
                u_ptr + u_base + src_ids[:, None] * C + offs_c[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            val = u_vals - v[None, :]
            if APPLY_RELU:
                val = tl.maximum(val, 0.0)
            tl.store(
                out_ptr + pid_bm * (K * C) + offs_k[:, None] * C + offs_c[None, :], val, mask=mask
            )

    @triton.jit
    def _gather_sub_bwd_kernel(
        dx_ptr,
        idx_ptr,
        du_ptr,
        dv_ptr,
        B,
        N_src,
        M,
        K,
        C,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bm // M
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        u_base = b * N_src * C
        acc_v = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            src_ids = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
            dx = tl.load(
                dx_ptr + pid_bm * (K * C) + offs_k[:, None] * C + offs_c[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            acc_v -= tl.sum(dx, axis=0)
            tl.atomic_add(du_ptr + u_base + src_ids[:, None] * C + offs_c[None, :], dx, mask=mask)
        tl.store(dv_ptr + pid_bm * C + offs_c, acc_v, mask=mc)

    @triton.jit
    def _gather_add_act_maxk_kernel(
        u_ptr,
        v_ptr,
        idx_ptr,
        out_ptr,
        argmax_ptr,
        B,
        N_src,
        M,
        K,
        C,
        neg_slope,
        APPLY_ACT: tl.constexpr,
        HAS_NEG_SLOPE: tl.constexpr,
        SAVE_ARGMAX: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-4D fused `max_k(act(u[b, idx[b, i, k], c] + v[b, i, c]))` kernel."""
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bm // M
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        v_row = tl.load(v_ptr + pid_bm * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        u_base = b * N_src * C
        best_v = tl.full((BLOCK_C,), -float("inf"), dtype=tl.float32)
        best_k = tl.zeros((BLOCK_C,), dtype=tl.int32)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            src_ids = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
            u_vals = tl.load(
                u_ptr + u_base + src_ids[:, None] * C + offs_c[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            z = u_vals + v_row[None, :]
            if APPLY_ACT:
                if HAS_NEG_SLOPE:  # noqa: SIM108
                    z = tl.where(z > 0.0, z, z * neg_slope)
                else:
                    z = tl.maximum(z, 0.0)
            z = tl.where(mk[:, None], z, -float("inf"))
            if SAVE_ARGMAX:
                cur_v, cur_rel_k = tl.max(z, axis=0, return_indices=True)
                better = cur_v > best_v
                best_v = tl.where(better, cur_v, best_v)
                best_k = tl.where(better, k_st + cur_rel_k.to(tl.int32), best_k)
            else:
                best_v = tl.maximum(best_v, tl.max(z, axis=0))
        tl.store(out_ptr + pid_bm * C + offs_c, best_v, mask=mc)
        if SAVE_ARGMAX:
            tl.store(argmax_ptr + pid_bm * C + offs_c, best_k.to(tl.int16), mask=mc)

    @triton.jit
    def _gather_add_stats_maxmin_kernel(
        u_ptr,
        v_ptr,
        idx_ptr,
        gamma_ptr,
        zwin_ptr,
        kwin_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        B_per_chunk,
        N_src,
        M,
        K,
        C,
        BM_PER_CTA,
        SAVE_ARGMAX: tl.constexpr,
        SINGLE_K_TILE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-pass zero-4D Chan/Welford stats + sign-aware `(z_win, k_win)` across `G = grid(2)` chunks."""
        pid_p = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_chunk = tl.program_id(2)
        g_p = tl.num_programs(0)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        bm_chunk = B_per_chunk * M
        start_bm = pid_p * BM_PER_CTA
        end_bm = tl.minimum(start_bm + BM_PER_CTA, bm_chunk)
        n_bm = tl.maximum(end_bm - start_bm, 0)
        stat_idx = pid_chunk * g_p + pid_p

        if n_bm == 0:
            if pid_c == 0:
                tl.store(cnt_ptr + stat_idx, 0.0)
            tl.store(
                mean_ptr + stat_idx * C + offs_c, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=mc
            )
            tl.store(
                m2_ptr + stat_idx * C + offs_c, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=mc
            )
            return

        g_val = tl.load(gamma_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        gamma_neg = g_val < 0.0
        chunk_bm_off = pid_chunk * bm_chunk

        # Shift by CTA's first element for cancellation-proof variance.
        bm0 = chunk_bm_off + start_bm
        b0 = bm0 // M
        src0 = tl.load(idx_ptr + bm0 * K).to(tl.int64)
        x0 = tl.load(u_ptr + b0 * N_src * C + src0 * C + offs_c, mask=mc, other=0.0).to(
            tl.float32
        ) + tl.load(v_ptr + bm0 * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        # Accumulate 2D `(BLOCK_K, BLOCK_C)` in registers -> ONLY 1 cross-warp sum reduction after loop!
        acc_s_2d = tl.zeros((BLOCK_K, BLOCK_C), dtype=tl.float32)
        acc_sq_2d = tl.zeros((BLOCK_K, BLOCK_C), dtype=tl.float32)

        if SINGLE_K_TILE:
            offs_k = tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            for bm_local in range(start_bm, end_bm):
                bm_i = chunk_bm_off + bm_local
                b = bm_i // M
                v_row = tl.load(v_ptr + bm_i * C + offs_c, mask=mc, other=0.0).to(tl.float32)
                u_base = b * N_src * C
                src_ids = tl.load(idx_ptr + bm_i * K + offs_k, mask=mk, other=0).to(tl.int64)
                u_vals = tl.load(
                    u_ptr + u_base + src_ids[:, None] * C + offs_c[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                z = u_vals + v_row[None, :]
                zs = tl.where(mk[:, None], z - x0[None, :], 0.0)
                acc_s_2d += zs
                acc_sq_2d += zs * zs
                z_signed = tl.where(gamma_neg[None, :], -z, z)
                z_signed = tl.where(mk[:, None], z_signed, -float("inf"))
                if SAVE_ARGMAX:
                    cur_s, cur_k = tl.max(z_signed, axis=0, return_indices=True)
                    z_win = tl.where(gamma_neg, -cur_s, cur_s)
                    tl.store(zwin_ptr + bm_i * C + offs_c, z_win, mask=mc)
                    tl.store(kwin_ptr + bm_i * C + offs_c, cur_k.to(tl.int16), mask=mc)
                else:
                    cur_s = tl.max(z_signed, axis=0)
                    z_win = tl.where(gamma_neg, -cur_s, cur_s)
                    tl.store(zwin_ptr + bm_i * C + offs_c, z_win, mask=mc)
        else:
            for bm_local in range(start_bm, end_bm):
                bm_i = chunk_bm_off + bm_local
                b = bm_i // M
                v_row = tl.load(v_ptr + bm_i * C + offs_c, mask=mc, other=0.0).to(tl.float32)
                u_base = b * N_src * C
                best_s = tl.full((BLOCK_C,), -float("inf"), dtype=tl.float32)
                best_k = tl.zeros((BLOCK_C,), dtype=tl.int32)
                for k_st in range(0, K, BLOCK_K):
                    offs_k = k_st + tl.arange(0, BLOCK_K)
                    mk = offs_k < K
                    mask = mk[:, None] & mc[None, :]
                    src_ids = tl.load(idx_ptr + bm_i * K + offs_k, mask=mk, other=0).to(tl.int64)
                    u_vals = tl.load(
                        u_ptr + u_base + src_ids[:, None] * C + offs_c[None, :],
                        mask=mask,
                        other=0.0,
                    ).to(tl.float32)
                    z = u_vals + v_row[None, :]
                    zs = tl.where(mk[:, None], z - x0[None, :], 0.0)
                    acc_s_2d += zs
                    acc_sq_2d += zs * zs
                    z_signed = tl.where(gamma_neg[None, :], -z, z)
                    z_signed = tl.where(mk[:, None], z_signed, -float("inf"))
                    if SAVE_ARGMAX:
                        cur_s, rel_k = tl.max(z_signed, axis=0, return_indices=True)
                        better = cur_s > best_s
                        best_s = tl.where(better, cur_s, best_s)
                        best_k = tl.where(better, k_st + rel_k.to(tl.int32), best_k)
                    else:
                        best_s = tl.maximum(best_s, tl.max(z_signed, axis=0))
                z_win = tl.where(gamma_neg, -best_s, best_s)
                tl.store(zwin_ptr + bm_i * C + offs_c, z_win, mask=mc)
                if SAVE_ARGMAX:
                    tl.store(kwin_ptr + bm_i * C + offs_c, best_k.to(tl.int16), mask=mc)

        acc_s = tl.sum(acc_s_2d, axis=0)
        acc_sq = tl.sum(acc_sq_2d, axis=0)
        nf = (n_bm * K).to(tl.float32)
        mean_s = acc_s / nf
        m2_cta = tl.maximum(acc_sq - acc_s * mean_s, 0.0)
        if pid_c == 0:
            tl.store(cnt_ptr + stat_idx, nf)
        tl.store(mean_ptr + stat_idx * C + offs_c, x0 + mean_s, mask=mc)
        tl.store(m2_ptr + stat_idx * C + offs_c, m2_cta, mask=mc)

    @triton.jit
    def _gather_sum_kernel(
        src_ptr,
        idx_ptr,
        out_ptr,
        B,
        N_src,
        M,
        K,
        C,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Compute `out[b, i, c] = sum_{k=0..K-1} src[b, idx[b, i, k], c]` in FP32 without 4D buffers."""
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bm // M
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        u_base = b * N_src * C
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            src_ids = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
            vals = tl.load(
                src_ptr + u_base + src_ids[:, None] * C + offs_c[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(vals, axis=0)
        tl.store(out_ptr + pid_bm * C + offs_c, acc, mask=mc)

    @triton.jit
    def _dgcnn_build_adj_deg_kernel(
        idx_ptr,
        adj_ptr,
        deg_ptr,
        B,
        M,
        N_src,
        K,
        BLOCK_K: tl.constexpr,
    ):
        """Build `(B, M, N_src)` kNN adjacency matrix & `(B, N_src)` in-degree directly without `scatter_add_`."""
        pid_bm = tl.program_id(0).to(tl.int64)
        b = pid_bm // M
        m = pid_bm - b * M
        offs_k = tl.arange(0, BLOCK_K)
        mk = offs_k < K
        j = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
        adj_base = (b * M + m) * N_src
        # Note: kNN indices per row (b, m) are distinct (`topk` without replacement), so atomic_add is exact even on duplicates!
        tl.atomic_add(adj_ptr + adj_base + j, tl.where(mk, 1.0, 0.0), mask=mk)
        tl.atomic_add(deg_ptr + b * N_src + j, tl.where(mk, 1.0, 0.0), mask=mk)

    @triton.jit
    def _dgcnn_bwd_du_init_kernel(
        u_ptr,
        v_sum_ptr,
        deg_ptr,
        a_ptr,
        b_ptr,
        du_ptr,
        B_per_chunk,
        N_src,
        C,
        BLOCK_C: tl.constexpr,
    ):
        """Fused `du = -deg * (a * u + b) - a * v_sum` directly in FP32 without intermediate copies."""
        pid_bn = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        c64 = tl.cast(C, tl.int64)
        b = pid_bn // N_src
        g = b // B_per_chunk
        deg = tl.load(deg_ptr + pid_bn).to(tl.float32)
        a_val = tl.load(a_ptr + g * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + g * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        u_val = tl.load(u_ptr + pid_bn * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        vs_val = tl.load(v_sum_ptr + pid_bn * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        du_val = -deg * (a_val * u_val + b_val) - a_val * vs_val
        tl.store(du_ptr + pid_bn * c64 + offs_c, du_val, mask=mc)

    @triton.jit
    def _dgcnn_bwd_dv_and_scatter_du_kernel(
        gout_ptr,
        out_ptr,
        v_ptr,
        u_sum_ptr,
        idx_ptr,
        kwin_ptr,
        g_iv_ptr,
        a_ptr,
        b_ptr,
        dv_ptr,
        du_ptr,
        B_per_chunk,
        N_src,
        M,
        K,
        C,
        neg_slope,
        APPLY_ACT: tl.constexpr,
        HAS_NS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused `dv` write + winning-neighbor `du` scatter-add without materializing `dy_win`/`g_dy`/`win_j`."""
        pid_bm = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        c64 = tl.cast(C, tl.int64)
        b = pid_bm // M
        g = b // B_per_chunk

        go = tl.load(gout_ptr + pid_bm * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        if APPLY_ACT:
            ov = tl.load(out_ptr + pid_bm * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
            dy = tl.where(ov > 0.0, go, go * neg_slope if HAS_NS else 0.0)
        else:
            dy = go

        g_iv = tl.load(g_iv_ptr + g * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        a_val = tl.load(a_ptr + g * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + g * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        v_val = tl.load(v_ptr + pid_bm * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)
        us_val = tl.load(u_sum_ptr + pid_bm * c64 + offs_c, mask=mc, other=0.0).to(tl.float32)

        g_dy = g_iv * dy
        kf = tl.cast(K, tl.float32)
        dv_val = g_dy - (kf * b_val) - (kf * a_val) * v_val - a_val * us_val
        tl.store(dv_ptr + pid_bm * c64 + offs_c, dv_val, mask=mc)

        kw = tl.load(kwin_ptr + pid_bm * c64 + offs_c, mask=mc, other=0).to(tl.int64)
        win_j = tl.load(idx_ptr + pid_bm * K + kw, mask=mc, other=0).to(tl.int64)
        tl.atomic_add(du_ptr + (b * N_src + win_j) * c64 + offs_c, g_dy, mask=mc)

    @triton.jit
    def _scatter_add_v_kernel(
        v_ptr,
        idx_ptr,
        out_ptr,
        B,
        N_src,
        M,
        K,
        C,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fallback `out[b, idx[b, i, k], c] += v[b, i, c]` for large `B*N*N` graphs."""
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bm // M
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        v_row = tl.load(v_ptr + pid_bm * C + offs_c, mask=mc, other=0.0).to(tl.float32)
        out_base = b * N_src * C
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            src_ids = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
            tl.atomic_add(
                out_ptr + out_base + src_ids[:, None] * C + offs_c[None, :],
                v_row[None, :],
                mask=mask,
            )

    @triton.jit
    def _gather_group_nhwc_kernel(
        xyz_ptr,
        new_xyz_ptr,
        feat_ptr,
        idx_ptr,
        out_ptr,
        B,
        N_src,
        M,
        K,
        C_feat,
        inv_radius,
        HAS_FEAT: tl.constexpr,
        USE_XYZ: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused gather of `(xyz[idx] - new_xyz) * inv_radius` and optional small `feat[idx]` into contiguous NHWC."""
        pid_bm = tl.program_id(0)
        b = pid_bm // M
        c_out = (3 if USE_XYZ else 0) + (C_feat if HAS_FEAT else 0)
        cx = tl.load(new_xyz_ptr + pid_bm * 3 + 0).to(tl.float32)
        cy = tl.load(new_xyz_ptr + pid_bm * 3 + 1).to(tl.float32)
        cz = tl.load(new_xyz_ptr + pid_bm * 3 + 2).to(tl.float32)
        xyz_base = b * N_src * 3
        feat_base = b * N_src * C_feat
        out_base = pid_bm * K * c_out

        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            src_ids = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
            if USE_XYZ:
                px = tl.load(xyz_ptr + xyz_base + src_ids * 3 + 0, mask=mk, other=0.0).to(
                    tl.float32
                )
                py = tl.load(xyz_ptr + xyz_base + src_ids * 3 + 1, mask=mk, other=0.0).to(
                    tl.float32
                )
                pz = tl.load(xyz_ptr + xyz_base + src_ids * 3 + 2, mask=mk, other=0.0).to(
                    tl.float32
                )
                tl.store(out_ptr + out_base + offs_k * c_out + 0, (px - cx) * inv_radius, mask=mk)
                tl.store(out_ptr + out_base + offs_k * c_out + 1, (py - cy) * inv_radius, mask=mk)
                tl.store(out_ptr + out_base + offs_k * c_out + 2, (pz - cz) * inv_radius, mask=mk)
            if HAS_FEAT:
                f_off = 3 if USE_XYZ else 0
                for c in range(0, C_feat):
                    fv = tl.load(feat_ptr + feat_base + src_ids * C_feat + c, mask=mk, other=0.0)
                    tl.store(out_ptr + out_base + offs_k * c_out + (f_off + c), fv, mask=mk)

    @triton.jit
    def _fused_linear_relu_eval_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        N,
        C_in: tl.constexpr,
        C_out,
        HAS_BIAS: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mm = offs_m < N
        mn = offs_n < C_out

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ci_st in range(0, C_in, BLOCK_CI):
            offs_ci = ci_st + tl.arange(0, BLOCK_CI)
            mci = offs_ci < C_in
            a = tl.load(
                h_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                mask=mm[:, None] & mci[None, :],
                other=0.0,
            )
            b_mat = tl.load(
                w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                mask=mci[:, None] & mn[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b_mat, acc)
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        if APPLY_RELU:
            acc = tl.maximum(acc, 0.0)
        tl.store(
            y_ptr + offs_m[:, None] * C_out + offs_n[None, :], acc, mask=mm[:, None] & mn[None, :]
        )

    @triton.jit
    def _fused_linear_relu_maxk_eval_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out,
        HAS_BIAS: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)

        best_v = tl.full((BLOCK_N,), 0.0 if APPLY_RELU else -float("inf"), dtype=tl.float32)
        h_base = pid_bm * (K * C_in)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
            for ci_st in range(0, C_in, BLOCK_CI):
                offs_ci = ci_st + tl.arange(0, BLOCK_CI)
                mci = offs_ci < C_in
                a = tl.load(
                    h_ptr + h_base + offs_k[:, None] * C_in + offs_ci[None, :],
                    mask=mk[:, None] & mci[None, :],
                    other=0.0,
                )
                b_mat = tl.load(
                    w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                    mask=mci[:, None] & mn[None, :],
                    other=0.0,
                )
                acc = tl.dot(a, b_mat, acc)
            if HAS_BIAS:
                acc = acc + bias[None, :]
            acc = acc.to(h_ptr.dtype.element_ty).to(tl.float32)
            acc = tl.where(mk[:, None], acc, -float("inf"))
            best_v = tl.maximum(best_v, tl.max(acc, axis=0))
        tl.store(out_ptr + pid_bm * C_out + offs_n, best_v, mask=mn)

    @triton.jit
    def _fused_linear_stats_record_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        z_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        N,
        C_in: tl.constexpr,
        C_out,
        ROWS_PER_CTA,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)

        start_row = pid_g * ROWS_PER_CTA
        end_row = tl.minimum(start_row + ROWS_PER_CTA, N)
        n_a = 0.0
        m_a = tl.zeros((BLOCK_N,), dtype=tl.float32)
        m2_a = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for r in range(start_row, end_row, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < end_row
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for ci_st in range(0, C_in, BLOCK_CI):
                offs_ci = ci_st + tl.arange(0, BLOCK_CI)
                mci = offs_ci < C_in
                a = tl.load(
                    h_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                    mask=mm[:, None] & mci[None, :],
                    other=0.0,
                )
                b_mat = tl.load(
                    w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                    mask=mci[:, None] & mn[None, :],
                    other=0.0,
                )
                acc = tl.dot(a, b_mat, acc)
            if HAS_BIAS:
                acc = acc + bias[None, :]
            acc_q = acc.to(z_ptr.dtype.element_ty)
            tl.store(
                z_ptr + offs_m[:, None] * C_out + offs_n[None, :],
                acc_q,
                mask=mm[:, None] & mn[None, :],
            )
            acc = acc_q.to(tl.float32)
            n_b = tl.minimum(BLOCK_M, end_row - r).to(tl.float32)
            acc_m = tl.where(mm[:, None], acc, 0.0)
            m_b = tl.sum(acc_m, axis=0) / n_b
            diff_b = tl.where(mm[:, None], acc - m_b[None, :], 0.0)
            m2_b = tl.sum(diff_b * diff_b, axis=0)
            n_new = n_a + n_b
            delta = m_b - m_a
            m_a = tl.where(n_a == 0.0, m_b, m_a + delta * (n_b / n_new))
            m2_a = tl.where(n_a == 0.0, m2_b, m2_a + m2_b + delta * delta * (n_a * n_b / n_new))
            n_a = n_new

        if pid_n == 0:
            tl.store(cnt_ptr + pid_g, n_a)
        tl.store(mean_ptr + pid_g * C_out + offs_n, m_a, mask=mn)
        tl.store(m2_ptr + pid_g * C_out + offs_n, m2_a, mask=mn)

    @triton.jit
    def _fused_linear_stats_maxmin_record_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        z_ptr,
        zmax_ptr,
        zmin_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out,
        BM_PER_CTA,
        HAS_BIAS: tl.constexpr,
        STORE_Z: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)

        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, BM)
        n_a = 0.0
        m_a = tl.zeros((BLOCK_N,), dtype=tl.float32)
        m2_a = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for bm in range(bm_st, bm_ed):
            best_max = tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32)
            best_min = tl.full((BLOCK_N,), float("inf"), dtype=tl.float32)
            h_base = bm * (K * C_in)
            z_base = bm * (K * C_out)
            for k_st in range(0, K, BLOCK_K):
                offs_k = k_st + tl.arange(0, BLOCK_K)
                mk = offs_k < K
                acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
                for ci_st in range(0, C_in, BLOCK_CI):
                    offs_ci = ci_st + tl.arange(0, BLOCK_CI)
                    mci = offs_ci < C_in
                    a = tl.load(
                        h_ptr + h_base + offs_k[:, None] * C_in + offs_ci[None, :],
                        mask=mk[:, None] & mci[None, :],
                        other=0.0,
                    )
                    b_mat = tl.load(
                        w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                        mask=mci[:, None] & mn[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(a, b_mat, acc)
                if HAS_BIAS:
                    acc = acc + bias[None, :]
                acc_q = acc.to(h_ptr.dtype.element_ty)
                if STORE_Z:
                    tl.store(
                        z_ptr + z_base + offs_k[:, None] * C_out + offs_n[None, :],
                        acc_q,
                        mask=mk[:, None] & mn[None, :],
                    )
                acc = acc_q.to(tl.float32)
                n_b = tl.minimum(BLOCK_K, K - k_st).to(tl.float32)
                acc_m = tl.where(mk[:, None], acc, 0.0)
                m_b = tl.sum(acc_m, axis=0) / n_b
                diff_b = tl.where(mk[:, None], acc - m_b[None, :], 0.0)
                m2_b = tl.sum(diff_b * diff_b, axis=0)
                n_new = n_a + n_b
                delta = m_b - m_a
                m_a = tl.where(n_a == 0.0, m_b, m_a + delta * (n_b / n_new))
                m2_a = tl.where(n_a == 0.0, m2_b, m2_a + m2_b + delta * delta * (n_a * n_b / n_new))
                n_a = n_new
                if not STORE_Z:
                    best_max = tl.maximum(
                        best_max, tl.max(tl.where(mk[:, None], acc, -float("inf")), axis=0)
                    )
                    best_min = tl.minimum(
                        best_min, tl.min(tl.where(mk[:, None], acc, float("inf")), axis=0)
                    )
            if not STORE_Z:
                tl.store(zmax_ptr + bm * C_out + offs_n, best_max, mask=mn)
                tl.store(zmin_ptr + bm * C_out + offs_n, best_min, mask=mn)

        if pid_n == 0:
            tl.store(cnt_ptr + pid_g, n_a)
        tl.store(mean_ptr + pid_g * C_out + offs_n, m_a, mask=mn)
        tl.store(m2_ptr + pid_g * C_out + offs_n, m2_a, mask=mn)

    @triton.jit
    def _fused_linear_stats_maxk_sparse_fwd_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        gamma_ptr,
        zwin_ptr,
        kwin_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out,
        BM_PER_CTA,
        HAS_BIAS: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-`z` fused `Linear + ChanStats + sign-aware (z_win, k_win)` for large-`K` MaxK layers."""
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g_val = tl.load(gamma_ptr + offs_n, mask=mn, other=1.0).to(tl.float32)
        gamma_neg = g_val < 0.0

        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, BM)
        n_a = 0.0
        m_a = tl.zeros((BLOCK_N,), dtype=tl.float32)
        m2_a = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for bm in range(bm_st, bm_ed):
            best_s = tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32)
            best_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
            h_base = bm * (K * C_in)
            for k_st in range(0, K, BLOCK_K):
                offs_k = k_st + tl.arange(0, BLOCK_K)
                mk = offs_k < K
                acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
                for ci_st in range(0, C_in, BLOCK_CI):
                    offs_ci = ci_st + tl.arange(0, BLOCK_CI)
                    mci = offs_ci < C_in
                    a = tl.load(
                        h_ptr + h_base + offs_k[:, None] * C_in + offs_ci[None, :],
                        mask=mk[:, None] & mci[None, :],
                        other=0.0,
                    )
                    b_mat = tl.load(
                        w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                        mask=mci[:, None] & mn[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(a, b_mat, acc)
                if HAS_BIAS:
                    acc = acc + bias[None, :]
                acc = acc.to(h_ptr.dtype.element_ty).to(tl.float32)
                n_b = tl.minimum(BLOCK_K, K - k_st).to(tl.float32)
                acc_m = tl.where(mk[:, None], acc, 0.0)
                m_b = tl.sum(acc_m, axis=0) / n_b
                diff_b = tl.where(mk[:, None], acc - m_b[None, :], 0.0)
                m2_b = tl.sum(diff_b * diff_b, axis=0)
                n_new = n_a + n_b
                delta = m_b - m_a
                m_a = tl.where(n_a == 0.0, m_b, m_a + delta * (n_b / n_new))
                m2_a = tl.where(n_a == 0.0, m2_b, m2_a + m2_b + delta * delta * (n_a * n_b / n_new))
                n_a = n_new

                z_signed = tl.where(gamma_neg[None, :], -acc, acc)
                z_signed = tl.where(mk[:, None], z_signed, -float("inf"))
                cur_s, rel_k = tl.max(z_signed, axis=0, return_indices=True)
                better = cur_s > best_s
                best_s = tl.where(better, cur_s, best_s)
                best_k = tl.where(better, k_st + rel_k.to(tl.int32), best_k)

            z_win = tl.where(gamma_neg, -best_s, best_s)
            tl.store(zwin_ptr + bm * C_out + offs_n, z_win, mask=mn)
            tl.store(kwin_ptr + bm * C_out + offs_n, best_k.to(tl.int16), mask=mn)

        if pid_n == 0:
            tl.store(cnt_ptr + pid_g, n_a)
        tl.store(mean_ptr + pid_g * C_out + offs_n, m_a, mask=mn)
        tl.store(m2_ptr + pid_g * C_out + offs_n, m2_a, mask=mn)

    @triton.jit
    def _sparse_maxk_dw_kernel(
        h_ptr,
        s_ptr,
        kwin_ptr,
        out_ptr,
        BM,
        K,
        C_in,
        C_out,
        BM_PER_CTA,
        BLOCK_C: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-atomic sparse winner weight-gradient `sum_bm s[bm, c] * h[bm, k_win[bm, c], ci]`."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mc = offs_c < C_out
        mci = offs_ci < C_in
        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, BM)
        acc = tl.zeros((BLOCK_C, BLOCK_CI), dtype=tl.float32)
        for bm in range(bm_st, bm_ed):
            sv = tl.load(s_ptr + bm * C_out + offs_c, mask=mc, other=0.0).to(tl.float32)
            kw = tl.load(kwin_ptr + bm * C_out + offs_c, mask=mc, other=0).to(tl.int64)
            h_rows = tl.load(
                h_ptr + (bm * K + kw[:, None]) * C_in + offs_ci[None, :],
                mask=mc[:, None] & mci[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += sv[:, None] * h_rows
        out_base = pid_g * (C_out * C_in)
        tl.store(
            out_ptr + out_base + offs_c[:, None] * C_in + offs_ci[None, :],
            acc,
            mask=mc[:, None] & mci[None, :],
        )

    @triton.jit
    def _sparse_maxk_dh_atomic_kernel(
        s_ptr,
        kwin_ptr,
        w_ptr,
        dh_ptr,
        BM,
        K,
        C_in,
        C_out,
        BLOCK_C: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Sparse winner input-gradient `dh[bm, k_win[bm, c], ci] += s[bm, c] * W[c, ci]` for large `K`."""
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mci = offs_ci < C_in
        c_st = pid_c * BLOCK_C
        c_ed = tl.minimum(c_st + BLOCK_C, C_out)
        bm_base = pid_bm * K
        for c in range(c_st, c_ed):
            sv = tl.load(s_ptr + pid_bm * C_out + c).to(tl.float32)
            if sv != 0.0:
                kw = tl.load(kwin_ptr + pid_bm * C_out + c).to(tl.int64)
                w_row = tl.load(w_ptr + c * C_in + offs_ci, mask=mci, other=0.0).to(tl.float32)
                tl.atomic_add(dh_ptr + (bm_base + kw) * C_in + offs_ci, sv * w_row, mask=mci)

    @triton.jit
    def _col_sum_fp32_kernel(
        x_ptr,
        out_ptr,
        N,
        C,
        ROWS_PER_CTA,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fast bandwidth-bound FP32 column sum over `(N, C)`."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for r in range(st, ed, BLOCK_N):
            offs_n = r + tl.arange(0, BLOCK_N)
            mask = (offs_n[:, None] < ed) & mc[None, :]
            vals = tl.load(x_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            acc += tl.sum(vals, axis=0)
        tl.store(out_ptr + pid_g * C + offs_c, acc, mask=mc)

    @triton.jit
    def _sparse_maxk_dh_direct_kernel(
        h_ptr,
        neg_m_ptr,
        neg_v0_ptr,
        s_ptr,
        kwin_ptr,
        w_ptr,
        dh_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-atomic single-pass `dh[bm,k,ci] = -h@M - v0 + sum_{c:k_win==k} s[bm,c]*W[c,ci]` for `K <= 128`."""
        pid_bm = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mk = offs_k < K
        mci = offs_ci < C_in

        v0 = tl.load(neg_v0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(v0[None, :], (BLOCK_K, BLOCK_CI))

        # Term 1: `-h[bm, k, :] @ M[:, ci]` (eliminates separate `torch.addmm` + `dh` read-modify-write)
        h_row_base = (pid_bm * K + offs_k[:, None]) * C_in
        for ci2_st in range(0, C_in, BLOCK_CI):
            offs_ci2 = ci2_st + tl.arange(0, BLOCK_CI)
            mci2 = offs_ci2 < C_in
            h_tile = tl.load(
                h_ptr + h_row_base + offs_ci2[None, :],
                mask=mk[:, None] & mci2[None, :],
                other=0.0,
            )
            m_tile = tl.load(
                neg_m_ptr + offs_ci2[:, None] * C_in + offs_ci[None, :],
                mask=mci2[:, None] & mci[None, :],
                other=0.0,
            )
            acc = tl.dot(h_tile.to(m_tile.dtype), m_tile, acc)

        # Term 2: sparse winner scatter via Tensor-Core `S @ W`
        s_base = pid_bm * C_out
        for c_st in range(0, C_out, BLOCK_C):
            offs_c = c_st + tl.arange(0, BLOCK_C)
            mc = offs_c < C_out
            sv = tl.load(s_ptr + s_base + offs_c, mask=mc, other=0.0).to(tl.float32)
            kw = tl.load(kwin_ptr + s_base + offs_c, mask=mc, other=-1).to(tl.int32)
            hit = (kw[None, :] == offs_k[:, None]) & mk[:, None] & mc[None, :]
            s_mat = tl.where(hit, sv[None, :], 0.0).to(w_ptr.dtype.element_ty)
            w_tile = tl.load(
                w_ptr + offs_c[:, None] * C_in + offs_ci[None, :],
                mask=mc[:, None] & mci[None, :],
                other=0.0,
            )
            acc = tl.dot(s_mat, w_tile, acc)

        dh_offs = (pid_bm * K + offs_k[:, None]) * C_in + offs_ci[None, :]
        tl.store(dh_ptr + dh_offs, acc.to(dh_ptr.dtype.element_ty), mask=mk[:, None] & mci[None, :])

    @triton.jit
    def _fused_bn_relu_bwd_dh_dw_kernel(
        dy_ptr,
        z_ptr,
        h_ptr,
        w_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        beta_ptr,
        sum_dy_ptr,
        sum_dyx_ptr,
        dh_ptr,
        part_dw_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        inv_N,
        ROWS_PER_CTA,
        NEED_DH: tl.constexpr,
        NEED_DW: tl.constexpr,
        TWO_CO: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-`dz` fused `BN+ReLU backward + dh = dz @ W + dw = dz^T @ h` for `C_out <= 128`."""
        pid_g = tl.program_id(0)
        pid_ci = tl.program_id(1)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mci = offs_ci < C_in

        co0 = tl.arange(0, BLOCK_CO)
        mc0 = co0 < C_out
        m0 = tl.load(mean_ptr + co0, mask=mc0, other=0.0).to(tl.float32)
        iv0 = tl.load(invstd_ptr + co0, mask=mc0, other=1.0).to(tl.float32)
        g0 = tl.load(gamma_ptr + co0, mask=mc0, other=1.0).to(tl.float32)
        b0 = tl.load(beta_ptr + co0, mask=mc0, other=0.0).to(tl.float32)
        sdy0 = tl.load(sum_dy_ptr + co0, mask=mc0, other=0.0).to(tl.float32) * inv_N
        sdyx0 = tl.load(sum_dyx_ptr + co0, mask=mc0, other=0.0).to(tl.float32) * inv_N
        giv0 = g0 * iv0
        if NEED_DH:
            w0 = tl.load(
                w_ptr + co0[:, None] * C_in + offs_ci[None, :],
                mask=mc0[:, None] & mci[None, :],
                other=0.0,
            )
        if NEED_DW:
            acc_dw0 = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)

        if TWO_CO:
            co1 = BLOCK_CO + tl.arange(0, BLOCK_CO)
            mc1 = co1 < C_out
            m1 = tl.load(mean_ptr + co1, mask=mc1, other=0.0).to(tl.float32)
            iv1 = tl.load(invstd_ptr + co1, mask=mc1, other=1.0).to(tl.float32)
            g1 = tl.load(gamma_ptr + co1, mask=mc1, other=1.0).to(tl.float32)
            b1 = tl.load(beta_ptr + co1, mask=mc1, other=0.0).to(tl.float32)
            sdy1 = tl.load(sum_dy_ptr + co1, mask=mc1, other=0.0).to(tl.float32) * inv_N
            sdyx1 = tl.load(sum_dyx_ptr + co1, mask=mc1, other=0.0).to(tl.float32) * inv_N
            giv1 = g1 * iv1
            if NEED_DH:
                w1 = tl.load(
                    w_ptr + co1[:, None] * C_in + offs_ci[None, :],
                    mask=mc1[:, None] & mci[None, :],
                    other=0.0,
                )
            if NEED_DW:
                acc_dw1 = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)

        start_row = pid_g * ROWS_PER_CTA
        end_row = tl.minimum(start_row + ROWS_PER_CTA, N)
        for r in range(start_row, end_row, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < end_row
            if NEED_DW:
                h_tile = tl.load(
                    h_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                    mask=mm[:, None] & mci[None, :],
                    other=0.0,
                )

            mask0 = mm[:, None] & mc0[None, :]
            idx0 = offs_m[:, None] * C_out + co0[None, :]
            z0 = tl.load(z_ptr + idx0, mask=mask0, other=0.0).to(tl.float32)
            dy0 = tl.load(dy_ptr + idx0, mask=mask0, other=0.0).to(tl.float32)
            xhat0 = (z0 - m0[None, :]) * iv0[None, :]
            pre0 = xhat0 * g0[None, :] + b0[None, :]
            dy0 = tl.where(pre0 > 0.0, dy0, 0.0)
            dz0_f = tl.where(
                mask0, giv0[None, :] * (dy0 - sdy0[None, :] - xhat0 * sdyx0[None, :]), 0.0
            )
            dz0 = dz0_f.to(z_ptr.dtype.element_ty)

            if NEED_DH:
                acc_dh = tl.dot(dz0, w0)
            if NEED_DW:
                acc_dw0 = tl.dot(tl.trans(dz0), h_tile, acc_dw0)

            if TWO_CO:
                mask1 = mm[:, None] & mc1[None, :]
                idx1 = offs_m[:, None] * C_out + co1[None, :]
                z1 = tl.load(z_ptr + idx1, mask=mask1, other=0.0).to(tl.float32)
                dy1 = tl.load(dy_ptr + idx1, mask=mask1, other=0.0).to(tl.float32)
                xhat1 = (z1 - m1[None, :]) * iv1[None, :]
                pre1 = xhat1 * g1[None, :] + b1[None, :]
                dy1 = tl.where(pre1 > 0.0, dy1, 0.0)
                dz1_f = tl.where(
                    mask1, giv1[None, :] * (dy1 - sdy1[None, :] - xhat1 * sdyx1[None, :]), 0.0
                )
                dz1 = dz1_f.to(z_ptr.dtype.element_ty)
                if NEED_DH:
                    acc_dh = tl.dot(dz1, w1, acc_dh)
                if NEED_DW:
                    acc_dw1 = tl.dot(tl.trans(dz1), h_tile, acc_dw1)

            if NEED_DH:
                tl.store(
                    dh_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                    acc_dh.to(dh_ptr.dtype.element_ty),
                    mask=mm[:, None] & mci[None, :],
                )

        if NEED_DW:
            dw_base = pid_g * (C_out * C_in)
            tl.store(
                part_dw_ptr + dw_base + co0[:, None] * C_in + offs_ci[None, :],
                acc_dw0,
                mask=mc0[:, None] & mci[None, :],
            )
            if TWO_CO:
                tl.store(
                    part_dw_ptr + dw_base + co1[:, None] * C_in + offs_ci[None, :],
                    acc_dw1,
                    mask=mc1[:, None] & mci[None, :],
                )

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _small_in_linear_stats_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        z_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        ROWS_PER_CTA,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused small-`C_in` Linear + Chan/Welford stats writing `z` in one HBM pass."""
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)

        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        n_cta = tl.maximum(ed - st, 0)
        if n_cta == 0:
            if pid_n == 0:
                tl.store(cnt_ptr + pid_g, 0.0)
            tl.store(
                mean_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            tl.store(
                m2_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            return

        z0 = bias
        for ci in tl.static_range(C_in):
            xv0 = tl.load(x_ptr + st * C_in + ci).to(tl.float32)
            wv = tl.load(w_ptr + offs_n * C_in + ci, mask=mn, other=0.0).to(tl.float32)
            z0 = z0 + xv0 * wv
        x0 = z0.to(z_ptr.dtype.element_ty).to(tl.float32)

        acc_s = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            acc = tl.broadcast_to(bias[None, :], (BLOCK_M, BLOCK_N))
            for ci in tl.static_range(C_in):
                xv = tl.load(x_ptr + offs_m * C_in + ci, mask=mm, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + offs_n * C_in + ci, mask=mn, other=0.0).to(tl.float32)
                acc += xv[:, None] * wv[None, :]
            acc_q = acc.to(z_ptr.dtype.element_ty)
            tl.store(
                z_ptr + offs_m[:, None] * C_out + offs_n[None, :],
                acc_q,
                mask=mm[:, None] & mn[None, :],
            )
            zf = acc_q.to(tl.float32)
            zs = tl.where(mm[:, None], zf - x0[None, :], 0.0)
            acc_s += tl.sum(zs, axis=0)
            acc_sq += tl.sum(zs * zs, axis=0)

        nf = n_cta.to(tl.float32)
        mean_s = acc_s / nf
        m2_cta = tl.maximum(acc_sq - acc_s * mean_s, 0.0)
        if pid_n == 0:
            tl.store(cnt_ptr + pid_g, nf)
        tl.store(mean_ptr + pid_g * C_out + offs_n, x0 + mean_s, mask=mn)
        tl.store(m2_ptr + pid_g * C_out + offs_n, m2_cta, mask=mn)

    @triton.jit(do_not_specialize=("B", "N_src", "M", "K", "BM_PER_CTA"))
    def _gather_sub_stats_fwd_kernel(
        u_ptr,
        v_ptr,
        idx_ptr,
        z_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        B,
        N_src,
        M,
        K,
        C: tl.constexpr,
        BM_PER_CTA,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused `z = u[idx] - v` + shifted-sum Chan/Welford stats in one HBM write pass."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        bm_total = B * M
        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, bm_total)
        n_bm = tl.maximum(bm_ed - bm_st, 0)
        if n_bm == 0:
            if pid_c == 0:
                tl.store(cnt_ptr + pid_g, 0.0)
            tl.store(mean_ptr + pid_g * C + offs_c, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=mc)
            tl.store(m2_ptr + pid_g * C + offs_c, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=mc)
            return

        b0 = bm_st // M
        src0 = tl.load(idx_ptr + bm_st * K).to(tl.int64)
        x0 = (
            (
                tl.load(u_ptr + b0 * N_src * C + src0 * C + offs_c, mask=mc, other=0.0).to(
                    tl.float32
                )
                - tl.load(v_ptr + bm_st * C + offs_c, mask=mc, other=0.0).to(tl.float32)
            )
            .to(z_ptr.dtype.element_ty)
            .to(tl.float32)
        )

        acc_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for bm in range(bm_st, bm_ed):
            b = bm // M
            v_row = tl.load(v_ptr + bm * C + offs_c, mask=mc, other=0.0).to(tl.float32)
            u_base = b * N_src * C
            z_base = bm * (K * C)
            for k_st in range(0, K, BLOCK_K):
                offs_k = k_st + tl.arange(0, BLOCK_K)
                mk = offs_k < K
                mask = mk[:, None] & mc[None, :]
                src_ids = tl.load(idx_ptr + bm * K + offs_k, mask=mk, other=0).to(tl.int64)
                u_vals = tl.load(
                    u_ptr + u_base + src_ids[:, None] * C + offs_c[None, :], mask=mask, other=0.0
                ).to(tl.float32)
                zq = (u_vals - v_row[None, :]).to(z_ptr.dtype.element_ty)
                tl.store(z_ptr + z_base + offs_k[:, None] * C + offs_c[None, :], zq, mask=mask)
                zf = zq.to(tl.float32)
                zs = tl.where(mk[:, None], zf - x0[None, :], 0.0)
                acc_s += tl.sum(zs, axis=0)
                acc_sq += tl.sum(zs * zs, axis=0)

        nf = (n_bm * K).to(tl.float32)
        mean_s = acc_s / nf
        m2_cta = tl.maximum(acc_sq - acc_s * mean_s, 0.0)
        if pid_c == 0:
            tl.store(cnt_ptr + pid_g, nf)
        tl.store(mean_ptr + pid_g * C + offs_c, x0 + mean_s, mask=mc)
        tl.store(m2_ptr + pid_g * C + offs_c, m2_cta, mask=mc)

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _fused_bn_relu_linear_stats_fwd_kernel(
        zprev_ptr,
        sprev_ptr,
        shprev_ptr,
        w_ptr,
        b_ptr,
        z_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        ROWS_PER_CTA,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-`y` fused `ReLU(BN_prev(z_prev)) @ W^T + b` + shifted-sum Chan/Welford stats (pinned W)."""
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)

        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        n_cta = tl.maximum(ed - st, 0)
        if n_cta == 0:
            if pid_n == 0:
                tl.store(cnt_ptr + pid_g, 0.0)
            tl.store(
                mean_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            tl.store(
                m2_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            return

        SINGLE_CI: tl.constexpr = C_in <= BLOCK_CI
        TWO_CI: tl.constexpr = (C_in > BLOCK_CI) and (C_in <= 2 * BLOCK_CI)
        if SINGLE_CI or TWO_CI:
            offs_ci0 = tl.arange(0, BLOCK_CI)
            mci0 = offs_ci0 < C_in
            sc0 = tl.load(sprev_ptr + offs_ci0, mask=mci0, other=1.0).to(tl.float32)
            sh0 = tl.load(shprev_ptr + offs_ci0, mask=mci0, other=0.0).to(tl.float32)
            w0 = tl.load(
                w_ptr + offs_n[None, :] * C_in + offs_ci0[:, None],
                mask=mci0[:, None] & mn[None, :],
                other=0.0,
            )
            if TWO_CI:
                offs_ci1 = BLOCK_CI + tl.arange(0, BLOCK_CI)
                mci1 = offs_ci1 < C_in
                sc1 = tl.load(sprev_ptr + offs_ci1, mask=mci1, other=1.0).to(tl.float32)
                sh1 = tl.load(shprev_ptr + offs_ci1, mask=mci1, other=0.0).to(tl.float32)
                w1 = tl.load(
                    w_ptr + offs_n[None, :] * C_in + offs_ci1[:, None],
                    mask=mci1[:, None] & mn[None, :],
                    other=0.0,
                )

        acc_s = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        w_ty = w_ptr.dtype.element_ty

        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            if SINGLE_CI or TWO_CI:
                zp0 = tl.load(
                    zprev_ptr + offs_m[:, None] * C_in + offs_ci0[None, :],
                    mask=mm[:, None] & mci0[None, :],
                    other=0.0,
                ).to(tl.float32)
                a0 = tl.maximum(zp0 * sc0[None, :] + sh0[None, :], 0.0).to(w_ty)
                acc = tl.dot(a0, w0)
                if TWO_CI:
                    zp1 = tl.load(
                        zprev_ptr + offs_m[:, None] * C_in + offs_ci1[None, :],
                        mask=mm[:, None] & mci1[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    a1 = tl.maximum(zp1 * sc1[None, :] + sh1[None, :], 0.0).to(w_ty)
                    acc = tl.dot(a1, w1, acc)
            else:
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for ci_st in range(0, C_in, BLOCK_CI):
                    offs_ci = ci_st + tl.arange(0, BLOCK_CI)
                    mci = offs_ci < C_in
                    sc = tl.load(sprev_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
                    sh = tl.load(shprev_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
                    zp = tl.load(
                        zprev_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                        mask=mm[:, None] & mci[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    a = tl.maximum(zp * sc[None, :] + sh[None, :], 0.0).to(w_ty)
                    b_mat = tl.load(
                        w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                        mask=mci[:, None] & mn[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(a, b_mat, acc)
            if HAS_BIAS:
                acc = acc + bias[None, :]
            acc_q = acc.to(z_ptr.dtype.element_ty)
            tl.store(
                z_ptr + offs_m[:, None] * C_out + offs_n[None, :],
                acc_q,
                mask=mm[:, None] & mn[None, :],
            )
            acc = acc_q.to(tl.float32)
            if r == st:
                x0 = tl.sum(tl.where(mm[:, None], acc, 0.0), axis=0) / tl.minimum(
                    BLOCK_M, ed - r
                ).to(tl.float32)
            zs = tl.where(mm[:, None], acc - x0[None, :], 0.0)
            acc_s += tl.sum(zs, axis=0)
            acc_sq += tl.sum(zs * zs, axis=0)

        nf = n_cta.to(tl.float32)
        mean_s = acc_s / nf
        m2_cta = tl.maximum(acc_sq - acc_s * mean_s, 0.0)
        if pid_n == 0:
            tl.store(cnt_ptr + pid_g, nf)
        tl.store(mean_ptr + pid_g * C_out + offs_n, x0 + mean_s, mask=mn)
        tl.store(m2_ptr + pid_g * C_out + offs_n, m2_cta, mask=mn)

    @triton.jit(do_not_specialize=("BM", "K", "BM_PER_CTA"))
    def _fused_bn_relu_linear_maxk_from_z_fwd_kernel(
        zprev_ptr,
        sprev_ptr,
        shprev_ptr,
        w_ptr,
        b_ptr,
        gamma_ptr,
        zwin_ptr,
        kwin_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        part_hsum_ptr,
        part_hth_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        BM_PER_CTA,
        HAS_BIAS: tl.constexpr,
        DO_HTH: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-`y`/zero-`z` fused `ReLU(BN_prev(z_prev)) @ W^T + ChanStats + MaxK + h_sum (+ h^T h)`."""
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g_val = tl.load(gamma_ptr + offs_n, mask=mn, other=1.0).to(tl.float32)
        gamma_neg = g_val < 0.0

        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, BM)
        n_bm = tl.maximum(bm_ed - bm_st, 0)
        SINGLE_CI: tl.constexpr = C_in <= BLOCK_CI
        offs_ci0 = tl.arange(0, BLOCK_CI)
        mci0 = offs_ci0 < C_in
        offs_ci1 = BLOCK_CI + tl.arange(0, BLOCK_CI)
        mci1 = offs_ci1 < C_in

        if n_bm == 0:
            if pid_n == 0:
                tl.store(cnt_ptr + pid_g, 0.0)
                tl.store(
                    part_hsum_ptr + pid_g * C_in + offs_ci0,
                    tl.zeros((BLOCK_CI,), dtype=tl.float32),
                    mask=mci0,
                )
                if not SINGLE_CI:
                    tl.store(
                        part_hsum_ptr + pid_g * C_in + offs_ci1,
                        tl.zeros((BLOCK_CI,), dtype=tl.float32),
                        mask=mci1,
                    )
                if SINGLE_CI and DO_HTH:
                    tl.store(
                        part_hth_ptr
                        + pid_g * (C_in * C_in)
                        + offs_ci0[:, None] * C_in
                        + offs_ci0[None, :],
                        tl.zeros((BLOCK_CI, BLOCK_CI), dtype=tl.float32),
                        mask=mci0[:, None] & mci0[None, :],
                    )
            tl.store(
                mean_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            tl.store(
                m2_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            return

        sc0 = tl.load(sprev_ptr + offs_ci0, mask=mci0, other=1.0).to(tl.float32)
        sh0 = tl.load(shprev_ptr + offs_ci0, mask=mci0, other=0.0).to(tl.float32)
        w0 = tl.load(
            w_ptr + offs_n[None, :] * C_in + offs_ci0[:, None],
            mask=mci0[:, None] & mn[None, :],
            other=0.0,
        )
        acc_hs0 = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        acc_hth = tl.zeros((BLOCK_CI, BLOCK_CI), dtype=tl.float32)
        if not SINGLE_CI:
            sc1 = tl.load(sprev_ptr + offs_ci1, mask=mci1, other=1.0).to(tl.float32)
            sh1 = tl.load(shprev_ptr + offs_ci1, mask=mci1, other=0.0).to(tl.float32)
            w1 = tl.load(
                w_ptr + offs_n[None, :] * C_in + offs_ci1[:, None],
                mask=mci1[:, None] & mn[None, :],
                other=0.0,
            )
            acc_hs1 = tl.zeros((BLOCK_CI,), dtype=tl.float32)

        acc_s = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x0 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for bm in range(bm_st, bm_ed):
            best_s = tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32)
            best_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
            h_base = bm * (K * C_in)
            for k_st in range(0, K, BLOCK_K):
                offs_k = k_st + tl.arange(0, BLOCK_K)
                mk = offs_k < K
                zp0 = tl.load(
                    zprev_ptr + h_base + offs_k[:, None] * C_in + offs_ci0[None, :],
                    mask=mk[:, None] & mci0[None, :],
                    other=0.0,
                ).to(tl.float32)
                a0 = tl.where(
                    mk[:, None], tl.maximum(zp0 * sc0[None, :] + sh0[None, :], 0.0), 0.0
                ).to(w_ptr.dtype.element_ty)
                acc = tl.dot(a0, w0)
                if pid_n == 0:
                    acc_hs0 += tl.sum(a0.to(tl.float32), axis=0)
                    if SINGLE_CI and DO_HTH:
                        acc_hth = tl.dot(tl.trans(a0), a0, acc_hth)
                if not SINGLE_CI:
                    zp1 = tl.load(
                        zprev_ptr + h_base + offs_k[:, None] * C_in + offs_ci1[None, :],
                        mask=mk[:, None] & mci1[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    a1 = tl.where(
                        mk[:, None], tl.maximum(zp1 * sc1[None, :] + sh1[None, :], 0.0), 0.0
                    ).to(w_ptr.dtype.element_ty)
                    acc = tl.dot(a1, w1, acc)
                    if pid_n == 0:
                        acc_hs1 += tl.sum(a1.to(tl.float32), axis=0)
                if HAS_BIAS:
                    acc = acc + bias[None, :]
                acc = acc.to(zprev_ptr.dtype.element_ty).to(tl.float32)
                if bm == bm_st and k_st == 0:
                    x0 = tl.sum(tl.where(mk[:, None], acc, 0.0), axis=0) / tl.minimum(
                        BLOCK_K, K
                    ).to(tl.float32)
                zs = tl.where(mk[:, None], acc - x0[None, :], 0.0)
                acc_s += tl.sum(zs, axis=0)
                acc_sq += tl.sum(zs * zs, axis=0)

                z_signed = tl.where(gamma_neg[None, :], -acc, acc)
                z_signed = tl.where(mk[:, None], z_signed, -float("inf"))
                cur_s, rel_k = tl.max(z_signed, axis=0, return_indices=True)
                better = cur_s > best_s
                best_s = tl.where(better, cur_s, best_s)
                best_k = tl.where(better, k_st + rel_k.to(tl.int32), best_k)

            z_win = tl.where(gamma_neg, -best_s, best_s)
            tl.store(zwin_ptr + bm * C_out + offs_n, z_win, mask=mn)
            tl.store(kwin_ptr + bm * C_out + offs_n, best_k.to(tl.int16), mask=mn)

        nf = (n_bm * K).to(tl.float32)
        mean_s = acc_s / nf
        m2_cta = tl.maximum(acc_sq - acc_s * mean_s, 0.0)
        if pid_n == 0:
            tl.store(cnt_ptr + pid_g, nf)
            tl.store(part_hsum_ptr + pid_g * C_in + offs_ci0, acc_hs0, mask=mci0)
            if not SINGLE_CI:
                tl.store(part_hsum_ptr + pid_g * C_in + offs_ci1, acc_hs1, mask=mci1)
            if SINGLE_CI and DO_HTH:
                tl.store(
                    part_hth_ptr
                    + pid_g * (C_in * C_in)
                    + offs_ci0[:, None] * C_in
                    + offs_ci0[None, :],
                    acc_hth,
                    mask=mci0[:, None] & mci0[None, :],
                )
        tl.store(mean_ptr + pid_g * C_out + offs_n, x0 + mean_s, mask=mn)
        tl.store(m2_ptr + pid_g * C_out + offs_n, m2_cta, mask=mn)

    @triton.jit(do_not_specialize=("BM", "K", "BM_PER_CTA"))
    def _fused_bn_relu_linear_maxk_from_z_sa2_fwd_kernel(
        zprev_ptr,
        sprev_ptr,
        shprev_ptr,
        w_ptr,
        b_ptr,
        gamma_ptr,
        zwin_ptr,
        kwin_ptr,
        cnt_ptr,
        mean_ptr,
        m2_ptr,
        part_hsum_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        BM_PER_CTA,
        HAS_BIAS: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-spill MaxK fwd for two-tile `C_in` (`64 < C_in <= 128`, e.g. SA2 `128 -> 256`)."""
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g_val = tl.load(gamma_ptr + offs_n, mask=mn, other=1.0).to(tl.float32)
        gamma_neg = g_val < 0.0

        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, BM)
        n_bm = tl.maximum(bm_ed - bm_st, 0)
        offs_ci0 = tl.arange(0, BLOCK_CI)
        mci0 = offs_ci0 < C_in
        offs_ci1 = BLOCK_CI + tl.arange(0, BLOCK_CI)
        mci1 = offs_ci1 < C_in
        if n_bm == 0:
            if pid_n == 0:
                tl.store(cnt_ptr + pid_g, 0.0)
                tl.store(
                    part_hsum_ptr + pid_g * C_in + offs_ci0,
                    tl.zeros((BLOCK_CI,), dtype=tl.float32),
                    mask=mci0,
                )
                tl.store(
                    part_hsum_ptr + pid_g * C_in + offs_ci1,
                    tl.zeros((BLOCK_CI,), dtype=tl.float32),
                    mask=mci1,
                )
            tl.store(
                mean_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            tl.store(
                m2_ptr + pid_g * C_out + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float32), mask=mn
            )
            return

        sc0 = tl.load(sprev_ptr + offs_ci0, mask=mci0, other=1.0).to(tl.float32)
        sh0 = tl.load(shprev_ptr + offs_ci0, mask=mci0, other=0.0).to(tl.float32)
        sc1 = tl.load(sprev_ptr + offs_ci1, mask=mci1, other=1.0).to(tl.float32)
        sh1 = tl.load(shprev_ptr + offs_ci1, mask=mci1, other=0.0).to(tl.float32)
        acc_hs0 = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        acc_hs1 = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        acc_s = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x0 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for bm in range(bm_st, bm_ed):
            best_s = tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32)
            best_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
            h_base = bm * (K * C_in)
            for k_st in range(0, K, BLOCK_K):
                offs_k = k_st + tl.arange(0, BLOCK_K)
                mk = offs_k < K
                zp0 = tl.load(
                    zprev_ptr + h_base + offs_k[:, None] * C_in + offs_ci0[None, :],
                    mask=mk[:, None] & mci0[None, :],
                    other=0.0,
                ).to(tl.float32)
                a0 = tl.where(
                    mk[:, None], tl.maximum(zp0 * sc0[None, :] + sh0[None, :], 0.0), 0.0
                ).to(w_ptr.dtype.element_ty)
                w0 = tl.load(
                    w_ptr + offs_n[None, :] * C_in + offs_ci0[:, None],
                    mask=mci0[:, None] & mn[None, :],
                    other=0.0,
                )
                acc = tl.dot(a0, w0)
                if pid_n == 0:
                    acc_hs0 += tl.sum(a0.to(tl.float32), axis=0)

                zp1 = tl.load(
                    zprev_ptr + h_base + offs_k[:, None] * C_in + offs_ci1[None, :],
                    mask=mk[:, None] & mci1[None, :],
                    other=0.0,
                ).to(tl.float32)
                a1 = tl.where(
                    mk[:, None], tl.maximum(zp1 * sc1[None, :] + sh1[None, :], 0.0), 0.0
                ).to(w_ptr.dtype.element_ty)
                w1 = tl.load(
                    w_ptr + offs_n[None, :] * C_in + offs_ci1[:, None],
                    mask=mci1[:, None] & mn[None, :],
                    other=0.0,
                )
                acc = tl.dot(a1, w1, acc)
                if pid_n == 0:
                    acc_hs1 += tl.sum(a1.to(tl.float32), axis=0)

                if HAS_BIAS:
                    acc = acc + bias[None, :]
                acc = acc.to(zprev_ptr.dtype.element_ty).to(tl.float32)
                if bm == bm_st and k_st == 0:
                    x0 = tl.sum(tl.where(mk[:, None], acc, 0.0), axis=0) / tl.minimum(
                        BLOCK_K, K
                    ).to(tl.float32)
                zs = tl.where(mk[:, None], acc - x0[None, :], 0.0)
                acc_s += tl.sum(zs, axis=0)
                acc_sq += tl.sum(zs * zs, axis=0)

                z_signed = tl.where(gamma_neg[None, :], -acc, acc)
                z_signed = tl.where(mk[:, None], z_signed, -float("inf"))
                cur_s, rel_k = tl.max(z_signed, axis=0, return_indices=True)
                better = cur_s > best_s
                best_s = tl.where(better, cur_s, best_s)
                best_k = tl.where(better, k_st + rel_k.to(tl.int32), best_k)

            z_win = tl.where(gamma_neg, -best_s, best_s)
            tl.store(zwin_ptr + bm * C_out + offs_n, z_win, mask=mn)
            tl.store(kwin_ptr + bm * C_out + offs_n, best_k.to(tl.int16), mask=mn)

        nf = (n_bm * K).to(tl.float32)
        mean_s = acc_s / nf
        m2_cta = tl.maximum(acc_sq - acc_s * mean_s, 0.0)
        if pid_n == 0:
            tl.store(cnt_ptr + pid_g, nf)
            tl.store(part_hsum_ptr + pid_g * C_in + offs_ci0, acc_hs0, mask=mci0)
            tl.store(part_hsum_ptr + pid_g * C_in + offs_ci1, acc_hs1, mask=mci1)
        tl.store(mean_ptr + pid_g * C_out + offs_n, x0 + mean_s, mask=mn)
        tl.store(m2_ptr + pid_g * C_out + offs_n, m2_cta, mask=mn)

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _bn_relu_gram_128_single_read_kernel(
        z_ptr,
        scale_ptr,
        shift_ptr,
        part_hth_ptr,
        N,
        C: tl.constexpr,
        ROWS_PER_CTA,
        BLOCK_M: tl.constexpr,
    ):
        """Single-read symmetric Gram `y^T @ y` for `64 < C <= 128` reading `z` only once."""
        pid_g = tl.program_id(0)
        c0 = tl.arange(0, 64)
        c1 = 64 + tl.arange(0, 64)
        m0 = c0 < C
        m1 = c1 < C
        s0 = tl.load(scale_ptr + c0, mask=m0, other=1.0).to(tl.float32)
        sh0 = tl.load(shift_ptr + c0, mask=m0, other=0.0).to(tl.float32)
        s1 = tl.load(scale_ptr + c1, mask=m1, other=1.0).to(tl.float32)
        sh1 = tl.load(shift_ptr + c1, mask=m1, other=0.0).to(tl.float32)
        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        a00 = tl.zeros((64, 64), dtype=tl.float32)
        a01 = tl.zeros((64, 64), dtype=tl.float32)
        a11 = tl.zeros((64, 64), dtype=tl.float32)
        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            z0 = tl.load(
                z_ptr + offs_m[:, None] * C + c0[None, :], mask=mm[:, None] & m0[None, :], other=0.0
            ).to(tl.float32)
            y0 = tl.where(mm[:, None], tl.maximum(z0 * s0[None, :] + sh0[None, :], 0.0), 0.0).to(
                z_ptr.dtype.element_ty
            )
            z1 = tl.load(
                z_ptr + offs_m[:, None] * C + c1[None, :], mask=mm[:, None] & m1[None, :], other=0.0
            ).to(tl.float32)
            y1 = tl.where(mm[:, None], tl.maximum(z1 * s1[None, :] + sh1[None, :], 0.0), 0.0).to(
                z_ptr.dtype.element_ty
            )
            a00 = tl.dot(tl.trans(y0), y0, a00)
            a01 = tl.dot(tl.trans(y0), y1, a01)
            a11 = tl.dot(tl.trans(y1), y1, a11)
        base = pid_g * (C * C)
        tl.store(
            part_hth_ptr + base + c0[:, None] * C + c0[None, :], a00, mask=m0[:, None] & m0[None, :]
        )
        tl.store(
            part_hth_ptr + base + c0[:, None] * C + c1[None, :], a01, mask=m0[:, None] & m1[None, :]
        )
        tl.store(
            part_hth_ptr + base + c1[:, None] * C + c0[None, :],
            tl.trans(a01),
            mask=m1[:, None] & m0[None, :],
        )
        tl.store(
            part_hth_ptr + base + c1[:, None] * C + c1[None, :], a11, mask=m1[:, None] & m1[None, :]
        )

    @triton.jit(do_not_specialize=("N",))
    def _bn_bwd_dz_from_masked_kernel(
        dy_m_ptr,
        z_ptr,
        dz_ptr,
        m_ptr,
        iv_ptr,
        g_ptr,
        sdy_ptr,
        sdyx_ptr,
        N,
        C_out: tl.constexpr,
        inv_N,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """In-place-safe `dz = g * iv * (dy_masked - sdy/N - xhat * sdyx/N)`."""
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mn = offs_n < N
        mc = offs_c < C_out
        mask = mn[:, None] & mc[None, :]
        m = tl.load(m_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        iv = tl.load(iv_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        g = tl.load(g_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        sdy = tl.load(sdy_ptr + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        sdyx = tl.load(sdyx_ptr + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        giv = g * iv
        idx = offs_n[:, None] * C_out + offs_c[None, :]
        z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        xh = (z - m[None, :]) * iv[None, :]
        dz = giv[None, :] * (dy - sdy[None, :] - xh * sdyx[None, :])
        tl.store(dz_ptr + idx, dz.to(dz_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _fused_bn_dz_and_dh_prev_stats_sa2_kernel(
        dy1_m_ptr,
        z1_ptr,
        z0_ptr,
        w1_ptr,
        m1_ptr,
        iv1_ptr,
        g1_ptr,
        sdy1_ptr,
        sdyx1_ptr,
        m0_ptr,
        iv0_ptr,
        g0_ptr,
        b0_ptr,
        dy0_m_ptr,
        ps_dy0_ptr,
        ps_dyx0_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        inv_N,
        ROWS_PER_CTA,
        BLOCK_M: tl.constexpr,
        BLOCK_CO: tl.constexpr,
    ):
        """Fused in-place `dz1` write + single-read `dy0_m = ReLU'(z0) * (dz1 @ W1)` + `(sdy0, sdyx0)` for `C_in <= 128`."""
        pid_g = tl.program_id(0)
        offs_ci = tl.arange(0, 128)
        mci = offs_ci < C_in

        m0 = tl.load(m0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        iv0 = tl.load(iv0_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        g0 = tl.load(g0_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        b0 = tl.load(b0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        acc_sdy0 = tl.zeros((128,), dtype=tl.float32)
        acc_sdyx0 = tl.zeros((128,), dtype=tl.float32)
        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        dt = dy1_m_ptr.dtype.element_ty

        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            acc_dh = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
            for co_st in range(0, C_out, BLOCK_CO):
                offs_co = co_st + tl.arange(0, BLOCK_CO)
                mco = offs_co < C_out
                mask_co = mm[:, None] & mco[None, :]
                m1 = tl.load(m1_ptr + offs_co, mask=mco, other=0.0).to(tl.float32)
                iv1 = tl.load(iv1_ptr + offs_co, mask=mco, other=1.0).to(tl.float32)
                g1 = tl.load(g1_ptr + offs_co, mask=mco, other=1.0).to(tl.float32)
                sdy1 = tl.load(sdy1_ptr + offs_co, mask=mco, other=0.0).to(tl.float32) * inv_N
                sdyx1 = tl.load(sdyx1_ptr + offs_co, mask=mco, other=0.0).to(tl.float32) * inv_N
                giv1 = g1 * iv1
                idx = offs_m[:, None] * C_out + offs_co[None, :]
                z1 = tl.load(z1_ptr + idx, mask=mask_co, other=0.0).to(tl.float32)
                dy1 = tl.load(dy1_m_ptr + idx, mask=mask_co, other=0.0).to(tl.float32)
                xh1 = (z1 - m1[None, :]) * iv1[None, :]
                dz1 = tl.where(
                    mask_co, giv1[None, :] * (dy1 - sdy1[None, :] - xh1 * sdyx1[None, :]), 0.0
                ).to(dt)
                tl.store(dy1_m_ptr + idx, dz1, mask=mask_co)
                w_t = tl.load(
                    w1_ptr + offs_co[:, None] * C_in + offs_ci[None, :],
                    mask=mco[:, None] & mci[None, :],
                    other=0.0,
                )
                acc_dh = tl.dot(dz1, w_t, acc_dh)
            z0 = tl.load(
                z0_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                mask=mm[:, None] & mci[None, :],
                other=0.0,
            ).to(tl.float32)
            xhat0 = (z0 - m0[None, :]) * iv0[None, :]
            pre0 = xhat0 * g0[None, :] + b0[None, :]
            dy0_m = tl.where((pre0 > 0.0) & mm[:, None], acc_dh, 0.0)
            acc_sdy0 += tl.sum(dy0_m, axis=0)
            acc_sdyx0 += tl.sum(dy0_m * xhat0, axis=0)
            tl.store(
                dy0_m_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                dy0_m.to(dt),
                mask=mm[:, None] & mci[None, :],
            )

        tl.store(ps_dy0_ptr + pid_g * C_in + offs_ci, acc_sdy0, mask=mci)
        tl.store(ps_dyx0_ptr + pid_g * C_in + offs_ci, acc_sdyx0, mask=mci)

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _dz_to_dh_and_prev_stats_kernel(
        dz1_ptr,
        z0_ptr,
        w1_ptr,
        m0_ptr,
        iv0_ptr,
        g0_ptr,
        b0_ptr,
        dy0_m_ptr,
        ps_dy0_ptr,
        ps_dyx0_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        ROWS_PER_CTA,
        BLOCK_M: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-spill fused `dy0_m = ReLU'(z0) * (dz1 @ W1)` + `(sdy0, sdyx0)` for wide `C_out > 64`."""
        pid_g = tl.program_id(0)
        pid_ci = tl.program_id(1)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mci = offs_ci < C_in
        m0 = tl.load(m0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        iv0 = tl.load(iv0_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        g0 = tl.load(g0_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        b0 = tl.load(b0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        acc_sdy0 = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        acc_sdyx0 = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            acc_dh = tl.zeros((BLOCK_M, BLOCK_CI), dtype=tl.float32)
            for co_st in range(0, C_out, BLOCK_CO):
                offs_co = co_st + tl.arange(0, BLOCK_CO)
                mco = offs_co < C_out
                dz1 = tl.load(
                    dz1_ptr + offs_m[:, None] * C_out + offs_co[None, :],
                    mask=mm[:, None] & mco[None, :],
                    other=0.0,
                )
                w_t = tl.load(
                    w1_ptr + offs_co[:, None] * C_in + offs_ci[None, :],
                    mask=mco[:, None] & mci[None, :],
                    other=0.0,
                )
                acc_dh = tl.dot(dz1, w_t, acc_dh)
            z0 = tl.load(
                z0_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                mask=mm[:, None] & mci[None, :],
                other=0.0,
            ).to(tl.float32)
            xhat0 = (z0 - m0[None, :]) * iv0[None, :]
            pre0 = xhat0 * g0[None, :] + b0[None, :]
            dy0_m = tl.where((pre0 > 0.0) & mm[:, None], acc_dh, 0.0)
            acc_sdy0 += tl.sum(dy0_m, axis=0)
            acc_sdyx0 += tl.sum(dy0_m * xhat0, axis=0)
            tl.store(
                dy0_m_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                dy0_m.to(dy0_m_ptr.dtype.element_ty),
                mask=mm[:, None] & mci[None, :],
            )
        tl.store(ps_dy0_ptr + pid_g * C_in + offs_ci, acc_sdy0, mask=mci)
        tl.store(ps_dyx0_ptr + pid_g * C_in + offs_ci, acc_sdyx0, mask=mci)

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _dz_to_dw_from_z0_kernel(
        dz1_ptr,
        z0_ptr,
        sc0_ptr,
        sh0_ptr,
        part_dw1_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        ROWS_PER_CTA,
        BLOCK_M: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-spill `dw1 = dz1^T @ ReLU(BN0(z0))` for wide `C_out > 64`."""
        pid_g = tl.program_id(0)
        pid_co = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mco = offs_co < C_out
        mci = offs_ci < C_in
        sc0 = tl.load(sc0_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        sh0 = tl.load(sh0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        acc = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)
        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            dz1 = tl.load(
                dz1_ptr + offs_m[:, None] * C_out + offs_co[None, :],
                mask=mm[:, None] & mco[None, :],
                other=0.0,
            )
            z0 = tl.load(
                z0_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                mask=mm[:, None] & mci[None, :],
                other=0.0,
            ).to(tl.float32)
            y0 = tl.where(mm[:, None], tl.maximum(z0 * sc0[None, :] + sh0[None, :], 0.0), 0.0).to(
                dz1_ptr.dtype.element_ty
            )
            acc = tl.dot(tl.trans(dz1), y0, acc)
        dw_base = pid_g * (C_out * C_in)
        tl.store(
            part_dw1_ptr + dw_base + offs_co[:, None] * C_in + offs_ci[None, :],
            acc,
            mask=mco[:, None] & mci[None, :],
        )

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _bn_relu_gram_sym_kernel(
        z_ptr,
        scale_ptr,
        shift_ptr,
        part_hth_ptr,
        N,
        C: tl.constexpr,
        ROWS_PER_CTA,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Upper-triangle symmetric Gram `y^T @ y` directly from `z` without materializing `y` (`C <= 128`)."""
        pid_g = tl.program_id(0)
        pid_a = tl.program_id(1)
        pid_b = tl.program_id(2)
        if pid_a > pid_b:
            return
        offs_a = pid_a * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_b = pid_b * BLOCK_C + tl.arange(0, BLOCK_C)
        ma = offs_a < C
        mb = offs_b < C
        sa = tl.load(scale_ptr + offs_a, mask=ma, other=1.0).to(tl.float32)
        sha = tl.load(shift_ptr + offs_a, mask=ma, other=0.0).to(tl.float32)
        sb = tl.load(scale_ptr + offs_b, mask=mb, other=1.0).to(tl.float32)
        shb = tl.load(shift_ptr + offs_b, mask=mb, other=0.0).to(tl.float32)

        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        acc = tl.zeros((BLOCK_C, BLOCK_C), dtype=tl.float32)
        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            za = tl.load(
                z_ptr + offs_m[:, None] * C + offs_a[None, :],
                mask=mm[:, None] & ma[None, :],
                other=0.0,
            ).to(tl.float32)
            ya = tl.where(mm[:, None], tl.maximum(za * sa[None, :] + sha[None, :], 0.0), 0.0).to(
                z_ptr.dtype.element_ty
            )
            if pid_a == pid_b:
                yb = ya
            else:
                zb = tl.load(
                    z_ptr + offs_m[:, None] * C + offs_b[None, :],
                    mask=mm[:, None] & mb[None, :],
                    other=0.0,
                ).to(tl.float32)
                yb = tl.where(
                    mm[:, None], tl.maximum(zb * sb[None, :] + shb[None, :], 0.0), 0.0
                ).to(z_ptr.dtype.element_ty)
            acc = tl.dot(tl.trans(ya), yb, acc)

        base = pid_g * (C * C)
        tl.store(
            part_hth_ptr + base + offs_a[:, None] * C + offs_b[None, :],
            acc,
            mask=ma[:, None] & mb[None, :],
        )
        if pid_a != pid_b:
            tl.store(
                part_hth_ptr + base + offs_b[:, None] * C + offs_a[None, :],
                tl.trans(acc),
                mask=mb[:, None] & ma[None, :],
            )

    @triton.jit(do_not_specialize=("BM", "K", "BM_PER_CTA"))
    def _sparse_maxk_dh_from_z_bwd_kernel(
        z1_ptr,
        m1_ptr,
        iv1_ptr,
        g1_ptr,
        b1_ptr,
        neg_m_ptr,
        neg_v0_ptr,
        s_ptr,
        kwin_ptr,
        w2_ptr,
        dy1_ptr,
        ps_dy1_ptr,
        ps_dyx1_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        BM_PER_CTA,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_CI: tl.constexpr,
        PIN_W2: tl.constexpr,
    ):
        """Persistent zero-atomic `dy1_masked` + fused L1 BN backward stats `(sum_dy1, sum_dyx1)` from `z1`."""
        pid_g = tl.program_id(0)
        pid_ci = tl.program_id(1)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mci = offs_ci < C_in

        m1 = tl.load(m1_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        iv1 = tl.load(iv1_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        g1 = tl.load(g1_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        b1 = tl.load(b1_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        v0 = tl.load(neg_v0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)

        SINGLE_CI: tl.constexpr = C_in <= BLOCK_CI
        if SINGLE_CI:
            m_tile0 = tl.load(
                neg_m_ptr + offs_ci[:, None] * C_in + offs_ci[None, :],
                mask=mci[:, None] & mci[None, :],
                other=0.0,
            )
        if PIN_W2:
            oc0 = tl.arange(0, BLOCK_C)
            mc0 = oc0 < C_out
            w2_p0 = tl.load(
                w2_ptr + oc0[:, None] * C_in + offs_ci[None, :],
                mask=mc0[:, None] & mci[None, :],
                other=0.0,
            )
            if C_out > BLOCK_C:
                oc1 = BLOCK_C + tl.arange(0, BLOCK_C)
                mc1 = oc1 < C_out
                w2_p1 = tl.load(
                    w2_ptr + oc1[:, None] * C_in + offs_ci[None, :],
                    mask=mc1[:, None] & mci[None, :],
                    other=0.0,
                )

        acc_sdy = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        acc_sdyx = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        w_ty = w2_ptr.dtype.element_ty
        zero_s = tl.zeros((BLOCK_K, BLOCK_C), dtype=w_ty)

        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, BM)
        for bm in range(bm_st, bm_ed):
            s_base = bm * C_out
            for k_st in range(0, K, BLOCK_K):
                offs_k = k_st + tl.arange(0, BLOCK_K)
                mk = offs_k < K
                acc = tl.broadcast_to(v0[None, :], (BLOCK_K, BLOCK_CI))
                row_base = (bm * K + offs_k[:, None]) * C_in

                if SINGLE_CI:
                    z1 = tl.load(
                        z1_ptr + row_base + offs_ci[None, :],
                        mask=mk[:, None] & mci[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    xhat1 = (z1 - m1[None, :]) * iv1[None, :]
                    pre1 = xhat1 * g1[None, :] + b1[None, :]
                    y1 = tl.maximum(pre1, 0.0).to(w_ty)
                    acc = tl.dot(y1, m_tile0, acc)
                else:
                    xhat1 = tl.zeros((BLOCK_K, BLOCK_CI), dtype=tl.float32)
                    pre1 = tl.zeros((BLOCK_K, BLOCK_CI), dtype=tl.float32)
                    for ci2_st in range(0, C_in, BLOCK_CI):
                        offs_ci2 = ci2_st + tl.arange(0, BLOCK_CI)
                        mci2 = offs_ci2 < C_in
                        m1_2 = tl.load(m1_ptr + offs_ci2, mask=mci2, other=0.0).to(tl.float32)
                        iv1_2 = tl.load(iv1_ptr + offs_ci2, mask=mci2, other=1.0).to(tl.float32)
                        g1_2 = tl.load(g1_ptr + offs_ci2, mask=mci2, other=1.0).to(tl.float32)
                        b1_2 = tl.load(b1_ptr + offs_ci2, mask=mci2, other=0.0).to(tl.float32)
                        z1_2 = tl.load(
                            z1_ptr + row_base + offs_ci2[None, :],
                            mask=mk[:, None] & mci2[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        xh_2 = (z1_2 - m1_2[None, :]) * iv1_2[None, :]
                        pr_2 = xh_2 * g1_2[None, :] + b1_2[None, :]
                        y1_2 = tl.maximum(pr_2, 0.0).to(w_ty)
                        m_tile = tl.load(
                            neg_m_ptr + offs_ci2[:, None] * C_in + offs_ci[None, :],
                            mask=mci2[:, None] & mci[None, :],
                            other=0.0,
                        )
                        acc = tl.dot(y1_2, m_tile, acc)
                        if ci2_st == pid_ci * BLOCK_CI:
                            xhat1 = xh_2
                            pre1 = pr_2

                if PIN_W2:
                    sv0 = tl.load(s_ptr + s_base + oc0, mask=mc0, other=0.0).to(w_ty)
                    kw0 = tl.load(kwin_ptr + s_base + oc0, mask=mc0, other=-1).to(tl.int32)
                    s_mat0 = tl.where(
                        (kw0[None, :] == offs_k[:, None]) & mk[:, None] & mc0[None, :],
                        sv0[None, :],
                        zero_s,
                    )
                    acc = tl.dot(s_mat0, w2_p0, acc)
                    if C_out > BLOCK_C:
                        sv1 = tl.load(s_ptr + s_base + oc1, mask=mc1, other=0.0).to(w_ty)
                        kw1 = tl.load(kwin_ptr + s_base + oc1, mask=mc1, other=-1).to(tl.int32)
                        s_mat1 = tl.where(
                            (kw1[None, :] == offs_k[:, None]) & mk[:, None] & mc1[None, :],
                            sv1[None, :],
                            zero_s,
                        )
                        acc = tl.dot(s_mat1, w2_p1, acc)
                else:
                    for c_st in range(0, C_out, BLOCK_C):
                        offs_c = c_st + tl.arange(0, BLOCK_C)
                        mc = offs_c < C_out
                        sv = tl.load(s_ptr + s_base + offs_c, mask=mc, other=0.0).to(w_ty)
                        kw = tl.load(kwin_ptr + s_base + offs_c, mask=mc, other=-1).to(tl.int32)
                        hit = (kw[None, :] == offs_k[:, None]) & mk[:, None] & mc[None, :]
                        s_mat = tl.where(hit, sv[None, :], zero_s)
                        w_tile = tl.load(
                            w2_ptr + offs_c[:, None] * C_in + offs_ci[None, :],
                            mask=mc[:, None] & mci[None, :],
                            other=0.0,
                        )
                        acc = tl.dot(s_mat, w_tile, acc)

                dy1_m = tl.where((pre1 > 0.0) & mk[:, None], acc, 0.0)
                acc_sdy += tl.sum(dy1_m, axis=0)
                acc_sdyx += tl.sum(dy1_m * xhat1, axis=0)
                tl.store(
                    dy1_ptr + row_base + offs_ci[None, :],
                    dy1_m.to(dy1_ptr.dtype.element_ty),
                    mask=mk[:, None] & mci[None, :],
                )

        tl.store(ps_dy1_ptr + pid_g * C_in + offs_ci, acc_sdy, mask=mci)
        tl.store(ps_dyx1_ptr + pid_g * C_in + offs_ci, acc_sdyx, mask=mci)

    @triton.jit(do_not_specialize=("BM", "K", "BM_PER_CTA"))
    def _sparse_maxk_dw_from_z_kernel(
        z1_ptr,
        scale1_ptr,
        shift1_ptr,
        s_ptr,
        kwin_ptr,
        out_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        BM_PER_CTA,
        BLOCK_C: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Zero-atomic sparse winner `dw2` reading `z1` and applying `ReLU(BN1)` on the fly."""
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_ci = tl.program_id(2)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mc = offs_c < C_out
        mci = offs_ci < C_in
        sc1 = tl.load(scale1_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        sh1 = tl.load(shift1_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        bm_st = pid_g * BM_PER_CTA
        bm_ed = tl.minimum(bm_st + BM_PER_CTA, BM)
        acc = tl.zeros((BLOCK_C, BLOCK_CI), dtype=tl.float32)
        for bm in range(bm_st, bm_ed):
            sv = tl.load(s_ptr + bm * C_out + offs_c, mask=mc, other=0.0).to(tl.float32)
            kw = tl.load(kwin_ptr + bm * C_out + offs_c, mask=mc, other=0).to(tl.int64)
            z_rows = tl.load(
                z1_ptr + (bm * K + kw[:, None]) * C_in + offs_ci[None, :],
                mask=mc[:, None] & mci[None, :],
                other=0.0,
            ).to(tl.float32)
            h_rows = (
                tl.maximum(z_rows * sc1[None, :] + sh1[None, :], 0.0)
                .to(z1_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            acc += sv[:, None] * h_rows
        out_base = pid_g * (C_out * C_in)
        tl.store(
            out_ptr + out_base + offs_c[:, None] * C_in + offs_ci[None, :],
            acc,
            mask=mc[:, None] & mci[None, :],
        )

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _fused_l1_bwd_dh_dw_prev_stats_kernel(
        dy1_m_ptr,
        z1_ptr,
        z0_ptr,
        w1_ptr,
        m1_ptr,
        iv1_ptr,
        g1_ptr,
        sdy1_ptr,
        sdyx1_ptr,
        m0_ptr,
        iv0_ptr,
        g0_ptr,
        b0_ptr,
        dy0_m_ptr,
        part_dw1_ptr,
        ps_dy0_ptr,
        ps_dyx0_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        inv_N,
        ROWS_PER_CTA,
        TWO_CO: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        """Fused L1 bwd (`dy1_masked -> dz1 -> dw1, dy0_masked`) + L0 BN bwd stats `(sum_dy0, sum_dyx0)`."""
        pid_g = tl.program_id(0)
        pid_ci = tl.program_id(1)
        offs_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
        mci = offs_ci < C_in

        m0 = tl.load(m0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        iv0 = tl.load(iv0_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        g0 = tl.load(g0_ptr + offs_ci, mask=mci, other=1.0).to(tl.float32)
        b0 = tl.load(b0_ptr + offs_ci, mask=mci, other=0.0).to(tl.float32)
        acc_sdy0 = tl.zeros((BLOCK_CI,), dtype=tl.float32)
        acc_sdyx0 = tl.zeros((BLOCK_CI,), dtype=tl.float32)

        co0 = tl.arange(0, BLOCK_CO)
        mc0 = co0 < C_out
        m1_0 = tl.load(m1_ptr + co0, mask=mc0, other=0.0).to(tl.float32)
        iv1_0 = tl.load(iv1_ptr + co0, mask=mc0, other=1.0).to(tl.float32)
        g1_0 = tl.load(g1_ptr + co0, mask=mc0, other=1.0).to(tl.float32)
        sdy1_0 = tl.load(sdy1_ptr + co0, mask=mc0, other=0.0).to(tl.float32) * inv_N
        sdyx1_0 = tl.load(sdyx1_ptr + co0, mask=mc0, other=0.0).to(tl.float32) * inv_N
        giv1_0 = g1_0 * iv1_0
        w0 = tl.load(
            w1_ptr + co0[:, None] * C_in + offs_ci[None, :],
            mask=mc0[:, None] & mci[None, :],
            other=0.0,
        )
        acc_dw0 = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)

        if TWO_CO:
            co1 = BLOCK_CO + tl.arange(0, BLOCK_CO)
            mc1 = co1 < C_out
            m1_1 = tl.load(m1_ptr + co1, mask=mc1, other=0.0).to(tl.float32)
            iv1_1 = tl.load(iv1_ptr + co1, mask=mc1, other=1.0).to(tl.float32)
            g1_1 = tl.load(g1_ptr + co1, mask=mc1, other=1.0).to(tl.float32)
            sdy1_1 = tl.load(sdy1_ptr + co1, mask=mc1, other=0.0).to(tl.float32) * inv_N
            sdyx1_1 = tl.load(sdyx1_ptr + co1, mask=mc1, other=0.0).to(tl.float32) * inv_N
            giv1_1 = g1_1 * iv1_1
            w1 = tl.load(
                w1_ptr + co1[:, None] * C_in + offs_ci[None, :],
                mask=mc1[:, None] & mci[None, :],
                other=0.0,
            )
            acc_dw1 = tl.zeros((BLOCK_CO, BLOCK_CI), dtype=tl.float32)

        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            z0 = tl.load(
                z0_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                mask=mm[:, None] & mci[None, :],
                other=0.0,
            ).to(tl.float32)
            xhat0 = (z0 - m0[None, :]) * iv0[None, :]
            pre0 = xhat0 * g0[None, :] + b0[None, :]
            y0_tile = tl.maximum(pre0, 0.0).to(w1_ptr.dtype.element_ty)

            mask0 = mm[:, None] & mc0[None, :]
            idx0 = offs_m[:, None] * C_out + co0[None, :]
            z1_0 = tl.load(z1_ptr + idx0, mask=mask0, other=0.0).to(tl.float32)
            dy1_0 = tl.load(dy1_m_ptr + idx0, mask=mask0, other=0.0).to(tl.float32)
            xh1_0 = (z1_0 - m1_0[None, :]) * iv1_0[None, :]
            dz1_0 = tl.where(
                mask0, giv1_0[None, :] * (dy1_0 - sdy1_0[None, :] - xh1_0 * sdyx1_0[None, :]), 0.0
            ).to(w1_ptr.dtype.element_ty)
            acc_dh = tl.dot(dz1_0, w0)
            acc_dw0 = tl.dot(tl.trans(dz1_0), y0_tile, acc_dw0)

            if TWO_CO:
                mask1 = mm[:, None] & mc1[None, :]
                idx1 = offs_m[:, None] * C_out + co1[None, :]
                z1_1 = tl.load(z1_ptr + idx1, mask=mask1, other=0.0).to(tl.float32)
                dy1_1 = tl.load(dy1_m_ptr + idx1, mask=mask1, other=0.0).to(tl.float32)
                xh1_1 = (z1_1 - m1_1[None, :]) * iv1_1[None, :]
                dz1_1 = tl.where(
                    mask1,
                    giv1_1[None, :] * (dy1_1 - sdy1_1[None, :] - xh1_1 * sdyx1_1[None, :]),
                    0.0,
                ).to(w1_ptr.dtype.element_ty)
                acc_dh = tl.dot(dz1_1, w1, acc_dh)
                acc_dw1 = tl.dot(tl.trans(dz1_1), y0_tile, acc_dw1)

            dy0_m = tl.where((pre0 > 0.0) & mm[:, None], acc_dh, 0.0)
            acc_sdy0 += tl.sum(dy0_m, axis=0)
            acc_sdyx0 += tl.sum(dy0_m * xhat0, axis=0)
            tl.store(
                dy0_m_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                dy0_m.to(dy0_m_ptr.dtype.element_ty),
                mask=mm[:, None] & mci[None, :],
            )

        dw_base = pid_g * (C_out * C_in)
        tl.store(
            part_dw1_ptr + dw_base + co0[:, None] * C_in + offs_ci[None, :],
            acc_dw0,
            mask=mc0[:, None] & mci[None, :],
        )
        if TWO_CO:
            tl.store(
                part_dw1_ptr + dw_base + co1[:, None] * C_in + offs_ci[None, :],
                acc_dw1,
                mask=mc1[:, None] & mci[None, :],
            )
        tl.store(ps_dy0_ptr + pid_g * C_in + offs_ci, acc_sdy0, mask=mci)
        tl.store(ps_dyx0_ptr + pid_g * C_in + offs_ci, acc_sdyx0, mask=mci)

    @triton.jit(do_not_specialize=("N", "ROWS_PER_CTA"))
    def _small_in_l0_bwd_dw_kernel(
        dy0_m_ptr,
        z0_ptr,
        x_ptr,
        m0_ptr,
        iv0_ptr,
        g0_ptr,
        sdy0_ptr,
        sdyx0_ptr,
        part_dw0_ptr,
        N,
        C_in: tl.constexpr,
        C_out: tl.constexpr,
        inv_N,
        ROWS_PER_CTA,
        BLOCK_M: tl.constexpr,
        BLOCK_CO: tl.constexpr,
    ):
        """Zero-`dz0` small-`C_in` L0 `dw0` kernel reading pre-masked `dy0_m`."""
        pid_g = tl.program_id(0)
        pid_co = tl.program_id(1)
        offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
        mco = offs_co < C_out

        m0 = tl.load(m0_ptr + offs_co, mask=mco, other=0.0).to(tl.float32)
        iv0 = tl.load(iv0_ptr + offs_co, mask=mco, other=1.0).to(tl.float32)
        g0 = tl.load(g0_ptr + offs_co, mask=mco, other=1.0).to(tl.float32)
        sdy0 = tl.load(sdy0_ptr + offs_co, mask=mco, other=0.0).to(tl.float32) * inv_N
        sdyx0 = tl.load(sdyx0_ptr + offs_co, mask=mco, other=0.0).to(tl.float32) * inv_N
        giv0 = g0 * iv0

        st = pid_g * ROWS_PER_CTA
        ed = tl.minimum(st + ROWS_PER_CTA, N)
        offs_ci = tl.arange(0, 16)
        mci = offs_ci < C_in
        acc_dw = tl.zeros((BLOCK_CO, 16), dtype=tl.float32)

        for r in range(st, ed, BLOCK_M):
            offs_m = r + tl.arange(0, BLOCK_M)
            mm = offs_m < ed
            mask = mm[:, None] & mco[None, :]
            idx = offs_m[:, None] * C_out + offs_co[None, :]
            z0 = tl.load(z0_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            dy0 = tl.load(dy0_m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            xh0 = (z0 - m0[None, :]) * iv0[None, :]
            dz0 = tl.where(
                mask, giv0[None, :] * (dy0 - sdy0[None, :] - xh0 * sdyx0[None, :]), 0.0
            ).to(z0_ptr.dtype.element_ty)
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                mask=mm[:, None] & mci[None, :],
                other=0.0,
            )
            acc_dw = tl.dot(tl.trans(dz0), x_tile, acc_dw)

        dw_base = pid_g * (C_out * C_in)
        tl.store(
            part_dw0_ptr + dw_base + offs_co[:, None] * C_in + offs_ci[None, :],
            acc_dw,
            mask=mco[:, None] & mci[None, :],
        )

    @triton.jit(do_not_specialize=("B", "N_src", "M", "K"))
    def _fused_bn_relu_gather_sub_bwd_kernel(
        dy0_m_ptr,
        z0_ptr,
        idx_ptr,
        m0_ptr,
        iv0_ptr,
        g0_ptr,
        sdy0_ptr,
        sdyx0_ptr,
        du_ptr,
        dv_ptr,
        B,
        N_src,
        M,
        K,
        C: tl.constexpr,
        inv_N,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-`dz0` fused `BN0_bwd + GatherSub_bwd` computing `du` and `dv` in one pass."""
        pid_bm = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bm // M
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C

        m0 = tl.load(m0_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        iv0 = tl.load(iv0_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        g0 = tl.load(g0_ptr + offs_c, mask=mc, other=1.0).to(tl.float32)
        sdy0 = tl.load(sdy0_ptr + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        sdyx0 = tl.load(sdyx0_ptr + offs_c, mask=mc, other=0.0).to(tl.float32) * inv_N
        giv0 = g0 * iv0

        u_base = b * N_src * C
        z_base = pid_bm * (K * C)
        acc_v = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            mask = mk[:, None] & mc[None, :]
            src_ids = tl.load(idx_ptr + pid_bm * K + offs_k, mask=mk, other=0).to(tl.int64)
            off = z_base + offs_k[:, None] * C + offs_c[None, :]
            z0 = tl.load(z0_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy0 = tl.load(dy0_m_ptr + off, mask=mask, other=0.0).to(tl.float32)
            xh0 = (z0 - m0[None, :]) * iv0[None, :]
            dz0 = giv0[None, :] * (dy0 - sdy0[None, :] - xh0 * sdyx0[None, :])
            acc_v -= tl.sum(tl.where(mk[:, None], dz0, 0.0), axis=0)
            tl.atomic_add(du_ptr + u_base + src_ids[:, None] * C + offs_c[None, :], dz0, mask=mask)
        tl.store(dv_ptr + pid_bm * C + offs_c, acc_v, mask=mc)

    @triton.jit
    def _fused_linear_bn_relu_replay_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        z_ptr,
        y_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        beta_ptr,
        N,
        C_in: tl.constexpr,
        C_out,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mm = offs_m < N
        mn = offs_n < C_out

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ci_st in range(0, C_in, BLOCK_CI):
            offs_ci = ci_st + tl.arange(0, BLOCK_CI)
            mci = offs_ci < C_in
            a = tl.load(
                h_ptr + offs_m[:, None] * C_in + offs_ci[None, :],
                mask=mm[:, None] & mci[None, :],
                other=0.0,
            )
            b_mat = tl.load(
                w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                mask=mci[:, None] & mn[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b_mat, acc)
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        idx = offs_m[:, None] * C_out + offs_n[None, :]
        mask = mm[:, None] & mn[None, :]
        acc_q = acc.to(z_ptr.dtype.element_ty)
        tl.store(z_ptr + idx, acc_q, mask=mask)
        acc = acc_q.to(tl.float32)

        m = tl.load(mean_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        iv = tl.load(invstd_ptr + offs_n, mask=mn, other=1.0).to(tl.float32)
        g = tl.load(gamma_ptr + offs_n, mask=mn, other=1.0).to(tl.float32)
        bt = tl.load(beta_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        scale = g * iv
        shift = bt - m * scale
        y = tl.maximum(acc * scale[None, :] + shift[None, :], 0.0)
        tl.store(y_ptr + idx, y, mask=mask)

    @triton.jit
    def _fused_linear_bn_relu_maxk_replay_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        z_ptr,
        out_ptr,
        argmax_ptr,
        mean_ptr,
        invstd_ptr,
        gamma_ptr,
        beta_ptr,
        BM,
        K,
        C_in: tl.constexpr,
        C_out,
        HAS_BIAS: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_CI: tl.constexpr,
    ):
        pid_bm = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = offs_n < C_out
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros((BLOCK_N,), dtype=tl.float32)
        m = tl.load(mean_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        iv = tl.load(invstd_ptr + offs_n, mask=mn, other=1.0).to(tl.float32)
        g = tl.load(gamma_ptr + offs_n, mask=mn, other=1.0).to(tl.float32)
        bt = tl.load(beta_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        scale = g * iv
        shift = bt - m * scale

        best_v = tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32)
        best_k = tl.zeros((BLOCK_N,), dtype=tl.int32)
        h_base = pid_bm * (K * C_in)
        z_base = pid_bm * (K * C_out)
        for k_st in range(0, K, BLOCK_K):
            offs_k = k_st + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
            for ci_st in range(0, C_in, BLOCK_CI):
                offs_ci = ci_st + tl.arange(0, BLOCK_CI)
                mci = offs_ci < C_in
                a = tl.load(
                    h_ptr + h_base + offs_k[:, None] * C_in + offs_ci[None, :],
                    mask=mk[:, None] & mci[None, :],
                    other=0.0,
                )
                b_mat = tl.load(
                    w_ptr + offs_n[None, :] * C_in + offs_ci[:, None],
                    mask=mci[:, None] & mn[None, :],
                    other=0.0,
                )
                acc = tl.dot(a, b_mat, acc)
            if HAS_BIAS:
                acc = acc + bias[None, :]
            acc_q = acc.to(z_ptr.dtype.element_ty)
            tl.store(
                z_ptr + z_base + offs_k[:, None] * C_out + offs_n[None, :],
                acc_q,
                mask=mk[:, None] & mn[None, :],
            )
            acc = acc_q.to(tl.float32)
            yv = acc * scale[None, :] + shift[None, :]
            if APPLY_RELU:
                yv = tl.maximum(yv, 0.0)
            yv = tl.where(mk[:, None], yv, -float("inf"))
            cur_v, cur_rel_k = tl.max(yv, axis=0, return_indices=True)
            better = cur_v > best_v
            best_v = tl.where(better, cur_v, best_v)
            best_k = tl.where(better, k_st + cur_rel_k.to(tl.int32), best_k)
        tl.store(out_ptr + pid_bm * C_out + offs_n, best_v, mask=mn)
        tl.store(argmax_ptr + pid_bm * C_out + offs_n, best_k.to(tl.int16), mask=mn)


# ---------------------------------------------------------------------------
# Python wrappers + autograd Functions
# ---------------------------------------------------------------------------


def _update_bn_running_stats_grouped(
    means_gc: Tensor,
    vars_unbiased_gc: Tensor,
    bn: nn.modules.batchnorm._BatchNorm,
) -> None:
    """Update BN running buffers identically to `G` sequential forward passes over chunks `0 .. G-1`."""
    if not (bn.track_running_stats and bn.running_mean is not None and bn.running_var is not None):
        return
    g_chunks = int(means_gc.shape[0])
    if bn.momentum is not None:
        mom = float(bn.momentum)
        if bn.num_batches_tracked is not None:
            bn.num_batches_tracked.add_(g_chunks)
        with torch.no_grad():
            if g_chunks == 1:
                bn.running_mean.mul_(1.0 - mom).add_(
                    means_gc[0].to(bn.running_mean.dtype), alpha=mom
                )
                bn.running_var.mul_(1.0 - mom).add_(
                    vars_unbiased_gc[0].to(bn.running_var.dtype), alpha=mom
                )
            else:
                keep = 1.0 - mom
                exps = torch.arange(
                    g_chunks - 1, -1, -1, device=means_gc.device, dtype=torch.float32
                )
                w = (mom * (keep**exps)).unsqueeze(1)  # (G, 1)
                rm_delta = (w * means_gc.float()).sum(dim=0)
                rv_delta = (w * vars_unbiased_gc.float()).sum(dim=0)
                keep_g = keep**g_chunks
                bn.running_mean.mul_(keep_g).add_(rm_delta.to(bn.running_mean.dtype))
                bn.running_var.mul_(keep_g).add_(rv_delta.to(bn.running_var.dtype))
    else:
        n0 = int(bn.num_batches_tracked.item()) if bn.num_batches_tracked is not None else 0
        if bn.num_batches_tracked is not None:
            bn.num_batches_tracked.add_(g_chunks)
        with torch.no_grad():
            for g in range(g_chunks):
                mom = 1.0 / float(n0 + g + 1)
                bn.running_mean.mul_(1.0 - mom).add_(
                    means_gc[g].to(bn.running_mean.dtype), alpha=mom
                )
                bn.running_var.mul_(1.0 - mom).add_(
                    vars_unbiased_gc[g].to(bn.running_var.dtype), alpha=mom
                )


def _finalize_chan_stats_and_update_grouped(
    cnt: Tensor,
    means: Tensor,
    m2s: Tensor,
    n_rows_per_chunk: int,
    bn: nn.modules.batchnorm._BatchNorm,
    *,
    num_chunks: int = 1,
    replay_buf: ChunkReplayBuffer | None,
) -> tuple[Tensor, Tensor]:
    """Finalize exact Chan/Welford stats for `num_chunks` independent BN chunks (`(G, C)`)."""
    g_chunks = int(num_chunks)
    c_dim = int(means.shape[-1])
    # Reduce the tiny `(G, g_p, C)` CTA partial sums in FP64 for exact IEEE `1/sqrt(var+eps)` precision.
    cnt_g = cnt.view(g_chunks, -1, 1).double()
    means_g = means.view(g_chunks, -1, c_dim).double()
    m2s_g = m2s.view(g_chunks, -1, c_dim).double()
    total_n = float(n_rows_per_chunk)
    mean_d = (means_g * cnt_g).sum(dim=1) / total_n  # (G, C)
    delta = means_g - mean_d.unsqueeze(1)
    m2_tot = (m2s_g + (delta * delta) * cnt_g).sum(dim=1).clamp_min(0.0)  # (G, C)
    var_biased = m2_tot / total_n
    mean_gc = mean_d.float()
    invstd_gc = (1.0 / torch.sqrt(var_biased + float(bn.eps))).float()
    var_unbiased = (m2_tot / max(total_n - 1.0, 1.0)).float()
    _update_bn_running_stats_grouped(mean_gc, var_unbiased, bn)

    if replay_buf is not None and replay_buf.mode == "record":
        if not getattr(bn, "_genre_triton_replay_bn", False):
            bn._genre_triton_replay_bn = True  # type: ignore[attr-defined]
        replay_buf.record_bn_stats(mean_gc, invstd_gc)
    return mean_gc, invstd_gc


def _compute_bn_stats_and_update_grouped(
    x_2d: Tensor,
    bn: nn.modules.batchnorm._BatchNorm,
    *,
    num_chunks: int = 1,
    replay_buf: ChunkReplayBuffer | None,
) -> tuple[Tensor, Tensor]:
    """Compute exact per-chunk Chan/Welford `(mean, invstd)` of shape `(G, C)` and update BN buffers."""
    if replay_buf is not None and replay_buf.mode == "replay":
        return replay_buf.next_bn_stats()

    g_chunks = int(num_chunks)
    n_total, c_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    assert n_total % g_chunks == 0
    n_per = n_total // g_chunks
    block_c = min(128, triton.next_power_of_2(c_dim))
    block_n = _bn_tile_n(block_c)
    g_n = choose_reduction_grid_blocks(
        x_2d.device, n_per, min_items_per_cta=512, target_waves=4, max_cap=512, divisor=g_chunks
    )
    rows_per_cta = (n_per + g_n - 1) // g_n
    cnt = torch.empty((g_chunks, g_n), device=x_2d.device, dtype=torch.float32)
    means = torch.empty((g_chunks, g_n, c_dim), device=x_2d.device, dtype=torch.float32)
    m2s = torch.empty((g_chunks, g_n, c_dim), device=x_2d.device, dtype=torch.float32)
    _bn_chan_stats_kernel[(g_n, triton.cdiv(c_dim, block_c), g_chunks)](
        x_2d,
        cnt,
        means,
        m2s,
        n_per,
        c_dim,
        rows_per_cta,
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return _finalize_chan_stats_and_update_grouped(
        cnt, means, m2s, n_per, bn, num_chunks=g_chunks, replay_buf=replay_buf
    )


def _finalize_chan_stats_and_update(
    cnt: Tensor,
    means: Tensor,
    m2s: Tensor,
    n_rows: int,
    bn: nn.modules.batchnorm._BatchNorm,
    *,
    replay_buf: ChunkReplayBuffer | None,
    running_mean_offset: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    # Reduce the tiny `(g_n, C)` CTA partial sums in FP64 to eliminate 1-ULP FP32 cancellation variance.
    cnt_col = cnt.unsqueeze(1).double()
    means_d = means.double()
    m2s_d = m2s.double()
    total_n = float(n_rows)
    mean_d = (means_d * cnt_col).sum(dim=0) / total_n
    delta = means_d - mean_d.unsqueeze(0)
    m2_tot = (m2s_d + (delta * delta) * cnt_col).sum(dim=0).clamp_min(0.0)
    var_biased = m2_tot / total_n
    mean = mean_d.float()
    invstd = (1.0 / torch.sqrt(var_biased + float(bn.eps))).float()

    if bn.track_running_stats and bn.running_mean is not None and bn.running_var is not None:
        mom = 0.0 if bn.momentum is None else float(bn.momentum)
        if bn.num_batches_tracked is not None:
            bn.num_batches_tracked.add_(1)
            if bn.momentum is None:
                mom = 1.0 / float(bn.num_batches_tracked.item())
        var_unbiased = (m2_tot / max(total_n - 1.0, 1.0)).float()
        mean_for_running = (
            (mean_d + running_mean_offset.detach().double()).float()
            if running_mean_offset is not None
            else mean
        )
        with torch.no_grad():
            bn.running_mean.mul_(1.0 - mom).add_(
                mean_for_running.to(bn.running_mean.dtype), alpha=mom
            )
            bn.running_var.mul_(1.0 - mom).add_(var_unbiased.to(bn.running_var.dtype), alpha=mom)

    if replay_buf is not None and replay_buf.mode == "record":
        if not getattr(bn, "_genre_triton_replay_bn", False):
            bn._genre_triton_replay_bn = True  # type: ignore[attr-defined]
        replay_buf.record_bn_stats(mean, invstd)
    return mean, invstd


def _compute_bn_stats_and_update(
    x_2d: Tensor,
    bn: nn.modules.batchnorm._BatchNorm,
    *,
    replay_buf: ChunkReplayBuffer | None,
    running_mean_offset: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute exact Chan/Welford `(mean, invstd)` on `(N, C)` and update BN buffers once."""
    if replay_buf is not None and replay_buf.mode == "replay":
        return replay_buf.next_bn_stats()

    n_rows, c_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    block_c = min(128, triton.next_power_of_2(c_dim))
    block_n = _bn_tile_n(block_c)
    g_n = choose_reduction_grid_blocks(
        x_2d.device, n_rows, min_items_per_cta=512, target_waves=4, max_cap=512
    )
    rows_per_cta = (n_rows + g_n - 1) // g_n
    cnt = torch.empty((g_n,), device=x_2d.device, dtype=torch.float32)
    means = torch.empty((g_n, c_dim), device=x_2d.device, dtype=torch.float32)
    m2s = torch.empty((g_n, c_dim), device=x_2d.device, dtype=torch.float32)
    _bn_chan_stats_kernel[(g_n, triton.cdiv(c_dim, block_c))](
        x_2d,
        cnt,
        means,
        m2s,
        n_rows,
        c_dim,
        rows_per_cta,
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return _finalize_chan_stats_and_update(
        cnt, means, m2s, n_rows, bn, replay_buf=replay_buf, running_mean_offset=running_mean_offset
    )


class _AttachZeroBiasGradFn(torch.autograd.Function):
    """Attach an exact zero gradient for a BN-invariant linear bias skipped in forward."""

    @staticmethod
    def forward(ctx, y: Tensor, bias: Tensor) -> Tensor:
        ctx.bias_shape = bias.shape
        ctx.bias_dtype = bias.dtype
        ctx.bias_device = bias.device
        return y.view_as(y)

    @staticmethod
    def backward(ctx, dy: Tensor):
        db = (
            torch.zeros(ctx.bias_shape, dtype=ctx.bias_dtype, device=ctx.bias_device)
            if ctx.needs_input_grad[1]
            else None
        )
        return dy, db


class _TritonBNReLUGroupedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        gamma: Tensor,
        beta: Tensor,
        mean_gc: Tensor,
        invstd_gc: Tensor,
        num_chunks: int,
        neg_slope: float = 0.0,
    ) -> Tensor:
        x_c = x_2d.contiguous()
        g_chunks = int(num_chunks)
        n_total, c_dim = int(x_c.shape[0]), int(x_c.shape[1])
        n_per = n_total // g_chunks
        y = torch.empty_like(x_c)
        block_c = min(128, triton.next_power_of_2(c_dim))
        block_n = _bn_tile_n(block_c)
        ns = float(neg_slope)
        has_ns = ns != 0.0
        _bn_relu_fwd_kernel[(triton.cdiv(n_per, block_n), triton.cdiv(c_dim, block_c), g_chunks)](
            x_c,
            y,
            mean_gc,
            invstd_gc,
            gamma,
            beta,
            n_per,
            c_dim,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            HAS_NEG_SLOPE=has_ns,
            neg_slope=ns,
            num_warps=4,
        )
        ctx.save_for_backward(x_c, mean_gc, invstd_gc, gamma, beta)
        ctx.num_chunks = g_chunks
        ctx.neg_slope = ns
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_c, mean_gc, invstd_gc, gamma, beta = ctx.saved_tensors
        dy_c = dy.contiguous()
        g_chunks = int(ctx.num_chunks)
        n_total, c_dim = int(x_c.shape[0]), int(x_c.shape[1])
        n_per = n_total // g_chunks
        block_c = min(128, triton.next_power_of_2(c_dim))
        block_n = _bn_tile_n(block_c)
        g_n = choose_reduction_grid_blocks(
            x_c.device, n_per, min_items_per_cta=512, target_waves=4, max_cap=512, divisor=g_chunks
        )
        rows_per_cta = (n_per + g_n - 1) // g_n
        ps_dy = torch.empty((g_chunks, g_n, c_dim), device=x_c.device, dtype=torch.float32)
        ps_dyx = torch.empty((g_chunks, g_n, c_dim), device=x_c.device, dtype=torch.float32)
        ns = float(ctx.neg_slope)
        has_ns = ns != 0.0
        _bn_relu_bwd_stats_kernel[(g_n, triton.cdiv(c_dim, block_c), g_chunks)](
            dy_c,
            x_c,
            mean_gc,
            invstd_gc,
            gamma,
            beta,
            ps_dy,
            ps_dyx,
            n_per,
            c_dim,
            rows_per_cta,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            HAS_NEG_SLOPE=has_ns,
            neg_slope=ns,
            num_warps=4,
        )
        sum_dy_gc = ps_dy.sum(dim=1)  # (G, C)
        sum_dyx_gc = ps_dyx.sum(dim=1)  # (G, C)
        dx = torch.empty_like(x_c)
        _bn_relu_bwd_dx_kernel[
            (triton.cdiv(n_per, block_n), triton.cdiv(c_dim, block_c), g_chunks)
        ](
            dy_c,
            x_c,
            dx,
            mean_gc,
            invstd_gc,
            gamma,
            beta,
            sum_dy_gc,
            sum_dyx_gc,
            n_per,
            c_dim,
            1.0 / float(n_per),
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            HAS_NEG_SLOPE=has_ns,
            neg_slope=ns,
            num_warps=4,
        )
        return (
            dx,
            sum_dyx_gc.sum(dim=0).to(gamma.dtype),
            sum_dy_gc.sum(dim=0).to(beta.dtype),
            None,
            None,
            None,
            None,
        )


class _TritonBNReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        gamma: Tensor,
        beta: Tensor,
        mean: Tensor,
        invstd: Tensor,
        neg_slope: float = 0.0,
    ) -> Tensor:
        x_c = x_2d.contiguous()
        n_rows, c_dim = int(x_c.shape[0]), int(x_c.shape[1])
        y = torch.empty_like(x_c)
        block_c = min(128, triton.next_power_of_2(c_dim))
        block_n = _bn_tile_n(block_c)
        ns = float(neg_slope)
        has_ns = ns != 0.0
        _bn_relu_fwd_kernel[(triton.cdiv(n_rows, block_n), triton.cdiv(c_dim, block_c))](
            x_c,
            y,
            mean,
            invstd,
            gamma,
            beta,
            n_rows,
            c_dim,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            HAS_NEG_SLOPE=has_ns,
            neg_slope=ns,
            num_warps=4,
        )
        ctx.save_for_backward(x_c, mean, invstd, gamma, beta)
        ctx.neg_slope = ns
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_c, mean, invstd, gamma, beta = ctx.saved_tensors
        dy_c = dy.contiguous()
        n_rows, c_dim = int(x_c.shape[0]), int(x_c.shape[1])
        block_c = min(128, triton.next_power_of_2(c_dim))
        block_n = _bn_tile_n(block_c)
        g_n = choose_reduction_grid_blocks(
            x_c.device, n_rows, min_items_per_cta=512, target_waves=4, max_cap=512
        )
        rows_per_cta = (n_rows + g_n - 1) // g_n
        ps_dy = torch.empty((g_n, c_dim), device=x_c.device, dtype=torch.float32)
        ps_dyx = torch.empty((g_n, c_dim), device=x_c.device, dtype=torch.float32)
        ns = float(ctx.neg_slope)
        has_ns = ns != 0.0
        _bn_relu_bwd_stats_kernel[(g_n, triton.cdiv(c_dim, block_c))](
            dy_c,
            x_c,
            mean,
            invstd,
            gamma,
            beta,
            ps_dy,
            ps_dyx,
            n_rows,
            c_dim,
            rows_per_cta,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            HAS_NEG_SLOPE=has_ns,
            neg_slope=ns,
            num_warps=4,
        )
        sum_dy = ps_dy.sum(dim=0)
        sum_dyx = ps_dyx.sum(dim=0)
        dx = torch.empty_like(x_c)
        _bn_relu_bwd_dx_kernel[(triton.cdiv(n_rows, block_n), triton.cdiv(c_dim, block_c))](
            dy_c,
            x_c,
            dx,
            mean,
            invstd,
            gamma,
            beta,
            sum_dy,
            sum_dyx,
            n_rows,
            c_dim,
            1.0 / float(n_rows),
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            HAS_NEG_SLOPE=has_ns,
            neg_slope=ns,
            num_warps=4,
        )
        return dx, sum_dyx.to(gamma.dtype), sum_dy.to(beta.dtype), None, None, None


class _TritonBNReLUMaxKFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        bm: int,
        k_dim: int,
        gamma: Tensor,
        beta: Tensor,
        mean: Tensor,
        invstd: Tensor,
        apply_relu: bool,
    ) -> Tensor:
        x_c = x_2d.contiguous()
        c_dim = int(x_c.shape[1])
        out = torch.empty((bm, c_dim), device=x_c.device, dtype=x_c.dtype)
        argmax = torch.empty((bm, c_dim), device=x_c.device, dtype=torch.int16)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_dim))
        _bn_relu_maxk_fwd_kernel[(bm, triton.cdiv(c_dim, block_c))](
            x_c,
            out,
            argmax,
            mean,
            invstd,
            gamma,
            beta,
            bm,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=bool(apply_relu),
            SAVE_ARGMAX=True,
            num_warps=4,
        )
        ctx.save_for_backward(x_c, out, argmax, mean, invstd, gamma)
        ctx.bm = bm
        ctx.k_dim = k_dim
        ctx.apply_relu = bool(apply_relu)
        return out

    @staticmethod
    def backward(ctx, gout: Tensor):
        x_c, out, argmax, mean, invstd, gamma = ctx.saved_tensors
        bm, k_dim = ctx.bm, ctx.k_dim
        n_rows, c_dim = int(x_c.shape[0]), int(x_c.shape[1])
        gout_c = gout.contiguous()
        dy_win = torch.where(out > 0, gout_c.float(), 0.0) if ctx.apply_relu else gout_c.float()
        x_win = x_c.view(bm, k_dim, c_dim).gather(1, argmax.long().unsqueeze(1)).squeeze(1).float()
        xhat_win = (x_win - mean) * invstd
        sum_dy = dy_win.sum(dim=0)
        sum_dyx = (dy_win * xhat_win).sum(dim=0)
        dx = torch.empty_like(x_c)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_dim))
        _bn_relu_maxk_bwd_dx_kernel[(bm, triton.cdiv(c_dim, block_c))](
            gout_c,
            out,
            argmax,
            x_c,
            dx,
            mean,
            invstd,
            gamma,
            sum_dy,
            sum_dyx,
            bm,
            k_dim,
            c_dim,
            1.0 / float(n_rows),
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=ctx.apply_relu,
            num_warps=4,
        )
        return dx, None, None, sum_dyx.to(gamma.dtype), sum_dy.to(gamma.dtype), None, None, None


class _TritonReLUMaxKFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: Tensor, bm: int, k_dim: int, apply_relu: bool) -> Tensor:
        x_c = x_2d.contiguous()
        c_dim = int(x_c.shape[1])
        out = torch.empty((bm, c_dim), device=x_c.device, dtype=x_c.dtype)
        argmax = torch.empty((bm, c_dim), device=x_c.device, dtype=torch.int16)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_dim))
        _relu_maxk_fwd_kernel[(bm, triton.cdiv(c_dim, block_c))](
            x_c,
            out,
            argmax,
            bm,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=bool(apply_relu),
            SAVE_ARGMAX=True,
            num_warps=4,
        )
        ctx.save_for_backward(out, argmax)
        ctx.bm = bm
        ctx.k_dim = k_dim
        ctx.c_dim = c_dim
        ctx.x_dtype = x_c.dtype
        ctx.apply_relu = bool(apply_relu)
        return out

    @staticmethod
    def backward(ctx, gout: Tensor):
        out, argmax = ctx.saved_tensors
        bm, k_dim, c_dim = ctx.bm, ctx.k_dim, ctx.c_dim
        gout_c = gout.contiguous()
        dx = torch.empty((bm * k_dim, c_dim), device=gout_c.device, dtype=ctx.x_dtype)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_dim))
        _relu_maxk_bwd_kernel[(bm, triton.cdiv(c_dim, block_c))](
            gout_c,
            out,
            argmax,
            dx,
            bm,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=ctx.apply_relu,
            num_warps=4,
        )
        return dx, None, None, None


class _TritonGatherSubFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: Tensor, v: Tensor, idx: Tensor) -> Tensor:
        u_c = u.contiguous()
        v_c = v.contiguous()
        idx_c = idx.contiguous()
        bsz, n_src, c_dim = int(u_c.shape[0]), int(u_c.shape[1]), int(u_c.shape[2])
        m_dim, k_dim = int(idx_c.shape[1]), int(idx_c.shape[2])
        out = torch.empty((bsz * m_dim * k_dim, c_dim), device=u_c.device, dtype=u_c.dtype)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_dim))
        _gather_sub_fwd_kernel[(bsz * m_dim, triton.cdiv(c_dim, block_c))](
            u_c,
            v_c,
            idx_c,
            out,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=False,
            num_warps=4,
        )
        ctx.save_for_backward(idx_c)
        ctx.shape_info = (bsz, n_src, m_dim, k_dim, c_dim, u_c.dtype, v_c.dtype)
        return out

    @staticmethod
    def backward(ctx, dx: Tensor):
        (idx_c,) = ctx.saved_tensors
        bsz, n_src, m_dim, k_dim, c_dim, u_dt, v_dt = ctx.shape_info
        dx_c = dx.contiguous()
        du = torch.zeros((bsz, n_src, c_dim), device=dx_c.device, dtype=torch.float32)
        dv = torch.empty((bsz, m_dim, c_dim), device=dx_c.device, dtype=torch.float32)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_dim))
        _gather_sub_bwd_kernel[(bsz * m_dim, triton.cdiv(c_dim, block_c))](
            dx_c,
            idx_c,
            du,
            dv,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return du.to(u_dt), dv.to(v_dt), None


def _linear_bn_relu_bwd_core(
    h_c: Tensor,
    w_c: Tensor,
    z_c: Tensor,
    mean: Tensor,
    invstd: Tensor,
    gamma: Tensor,
    beta: Tensor,
    dy: Tensor,
    *,
    need_dh: bool,
    need_dw: bool,
    need_db: bool,
    w_dtype: torch.dtype,
    b_dtype: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor, Tensor]:
    dy_c = dy.contiguous()
    n_rows, c_out = int(z_c.shape[0]), int(z_c.shape[1])
    block_c = min(128, triton.next_power_of_2(c_out))
    block_n = _bn_tile_n(block_c)
    g_n = choose_reduction_grid_blocks(
        z_c.device, n_rows, min_items_per_cta=512, target_waves=4, max_cap=512
    )
    rows_per_cta = (n_rows + g_n - 1) // g_n
    ps_dy = torch.empty((g_n, c_out), device=z_c.device, dtype=torch.float32)
    ps_dyx = torch.empty((g_n, c_out), device=z_c.device, dtype=torch.float32)
    _bn_relu_bwd_stats_kernel[(g_n, triton.cdiv(c_out, block_c))](
        dy_c,
        z_c,
        mean,
        invstd,
        gamma,
        beta,
        ps_dy,
        ps_dyx,
        n_rows,
        c_out,
        rows_per_cta,
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=4,
    )
    sum_dy = ps_dy.sum(dim=0)
    sum_dyx = ps_dyx.sum(dim=0)
    c_in = int(h_c.shape[1])
    if (
        z_c.dtype in (torch.bfloat16, torch.float16)
        and n_rows >= 32768
        and 1 <= c_in <= 128
        and 16 <= c_out <= 128
        and (c_out % 16 == 0)
        and (need_dh or need_dw)
    ):
        block_co = 64 if c_out > 32 else max(16, triton.next_power_of_2(c_out))
        two_co = c_out > block_co
        block_ci = max(16, min(64, triton.next_power_of_2(c_in)))
        g_bwd = choose_reduction_grid_blocks(
            z_c.device,
            n_rows,
            min_items_per_cta=1024,
            target_waves=4,
            max_cap=512,
            divisor=triton.cdiv(c_in, block_ci),
        )
        rows_bwd = (n_rows + g_bwd - 1) // g_bwd
        dh = torch.empty_like(h_c) if need_dh else h_c
        part_dw = (
            torch.empty((g_bwd, c_out, c_in), device=z_c.device, dtype=torch.float32)
            if need_dw
            else z_c
        )
        caps_bwd = get_cuda_device_caps(z_c.device)
        ns_bwd = (
            2
            if (
                not two_co
                or (caps_bwd is not None and caps_bwd.max_shared_memory_per_block >= 80_000)
            )
            else 1
        )
        _fused_bn_relu_bwd_dh_dw_kernel[(g_bwd, triton.cdiv(c_in, block_ci))](
            dy_c,
            z_c,
            h_c,
            w_c,
            mean,
            invstd,
            gamma,
            beta,
            sum_dy,
            sum_dyx,
            dh,
            part_dw,
            n_rows,
            c_in,
            c_out,
            1.0 / float(n_rows),
            rows_bwd,
            NEED_DH=need_dh,
            NEED_DW=need_dw,
            TWO_CO=two_co,
            BLOCK_M=64,
            BLOCK_CO=block_co,
            BLOCK_CI=block_ci,
            num_warps=8 if two_co else 4,
            num_stages=ns_bwd,
        )
        dh_out = dh if need_dh else None
        dw_out = part_dw.sum(dim=0).to(w_dtype) if need_dw else None
        db = (
            torch.zeros((c_out,), device=z_c.device, dtype=b_dtype)
            if (b_dtype is not None and need_db)
            else None
        )
        return dh_out, dw_out, db, sum_dyx.to(gamma.dtype), sum_dy.to(beta.dtype)

    dz = torch.empty_like(z_c)
    _bn_relu_bwd_dx_kernel[(triton.cdiv(n_rows, block_n), triton.cdiv(c_out, block_c))](
        dy_c,
        z_c,
        dz,
        mean,
        invstd,
        gamma,
        beta,
        sum_dy,
        sum_dyx,
        n_rows,
        c_out,
        1.0 / float(n_rows),
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=4,
    )
    w_mm = w_c if w_c.dtype == dz.dtype else w_c.to(dz.dtype)
    h_mm = h_c if h_c.dtype == dz.dtype else h_c.to(dz.dtype)
    dh = torch.matmul(dz, w_mm).to(h_c.dtype) if need_dh else None
    dw = torch.matmul(dz.t(), h_mm).to(w_dtype) if need_dw else None
    # Exact mathematical identity: `BN(h @ W^T + b)` is invariant to `b` when training BN subtracts batch mean,
    # so `sum_n dz[n, c] == 0` identically (avoiding an expensive full-size FP32 copy + reduction of `dz`).
    db = (
        torch.zeros((c_out,), device=z_c.device, dtype=b_dtype)
        if (b_dtype is not None and need_db)
        else None
    )
    return dh, dw, db, sum_dyx.to(gamma.dtype), sum_dy.to(beta.dtype)


def _linear_bn_relu_maxk_bwd_core(
    h_c: Tensor,
    w_c: Tensor,
    z_c: Tensor,
    out: Tensor,
    argmax: Tensor,
    mean: Tensor,
    invstd: Tensor,
    gamma: Tensor,
    gout: Tensor,
    *,
    bm: int,
    k_dim: int,
    apply_relu: bool,
    need_dh: bool,
    need_dw: bool,
    need_db: bool,
    w_dtype: torch.dtype,
    b_dtype: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor, Tensor]:
    n_rows, c_out = int(z_c.shape[0]), int(z_c.shape[1])
    gout_c = gout.contiguous()
    dy_win = torch.where(out > 0, gout_c.float(), 0.0) if apply_relu else gout_c.float()
    x_win = z_c.view(bm, k_dim, c_out).gather(1, argmax.long().unsqueeze(1)).squeeze(1).float()
    xhat_win = (x_win - mean) * invstd
    sum_dy = dy_win.sum(dim=0)
    sum_dyx = (dy_win * xhat_win).sum(dim=0)
    dz = torch.empty_like(z_c)
    block_k = min(64, triton.next_power_of_2(k_dim))
    block_c = min(64, triton.next_power_of_2(c_out))
    _bn_relu_maxk_bwd_dx_kernel[(bm, triton.cdiv(c_out, block_c))](
        gout_c,
        out,
        argmax,
        z_c,
        dz,
        mean,
        invstd,
        gamma,
        sum_dy,
        sum_dyx,
        bm,
        k_dim,
        c_out,
        1.0 / float(n_rows),
        BLOCK_K=block_k,
        BLOCK_C=block_c,
        APPLY_RELU=apply_relu,
        num_warps=4,
    )
    dh = torch.matmul(dz, w_c) if need_dh else None
    dw = torch.matmul(dz.t(), h_c).to(w_dtype) if need_dw else None
    # Exact mathematical identity: `BN(h @ W^T + b)` is invariant to `b` when training BN subtracts batch mean.
    db = (
        torch.zeros((c_out,), device=z_c.device, dtype=b_dtype)
        if (b_dtype is not None and need_db)
        else None
    )
    return dh, dw, db, sum_dyx.to(gamma.dtype), sum_dy.to(gamma.dtype)


class _TritonLinearBNReLUReplayFn(torch.autograd.Function):
    """Fused `Linear + BN + ReLU` forward for replay mode using cached `(mean, invstd)` + cuBLAS/Triton bwd."""

    @staticmethod
    def forward(
        ctx,
        h_2d: Tensor,
        w_2d: Tensor,
        bias: Tensor | None,
        gamma: Tensor,
        beta: Tensor,
        mean: Tensor,
        invstd: Tensor,
    ) -> Tensor:
        h_c = h_2d.contiguous()
        w_c = w_2d.to(h_c.dtype).contiguous()
        has_bias = bias is not None
        n_rows, c_in = int(h_c.shape[0]), int(h_c.shape[1])
        c_out = int(w_c.shape[0])
        z = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
        y = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
        block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
            h_c.device, 128, c_in, c_out, elem_bytes=h_c.element_size()
        )
        # Skip BN-invariant linear bias in BF16/FP16 matmul (matches bias-free record stats `(mean0, invstd)`).
        _fused_linear_bn_relu_replay_kernel[
            (triton.cdiv(n_rows, 128), triton.cdiv(c_out, block_n))
        ](
            h_c,
            w_c,
            w_c,
            z,
            y,
            mean,
            invstd,
            gamma,
            beta,
            n_rows,
            c_in,
            c_out,
            HAS_BIAS=False,
            BLOCK_M=128,
            BLOCK_N=block_n,
            BLOCK_CI=block_ci,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        ctx.save_for_backward(h_c, w_c, z, mean, invstd, gamma, beta)
        ctx.w_dtype = w_2d.dtype
        ctx.b_dtype = bias.dtype if has_bias else None
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        h_c, w_c, z_c, mean, invstd, gamma, beta = ctx.saved_tensors
        dh, dw, db, dg, dbt = _linear_bn_relu_bwd_core(
            h_c,
            w_c,
            z_c,
            mean,
            invstd,
            gamma,
            beta,
            dy,
            need_dh=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[1],
            need_db=ctx.needs_input_grad[2],
            w_dtype=ctx.w_dtype,
            b_dtype=ctx.b_dtype,
        )
        return dh, dw, db, dg, dbt, None, None


class _TritonLinearBNReLUTrainFn(torch.autograd.Function):
    """Fused `Linear + ChanStats + BN + ReLU` for non-checkpointed training (exact match with record/replay)."""

    @staticmethod
    def forward(
        ctx,
        h_2d: Tensor,
        w_2d: Tensor,
        bias: Tensor | None,
        gamma: Tensor,
        beta: Tensor,
        bn: nn.modules.batchnorm._BatchNorm,
    ) -> Tensor:
        h_c = h_2d.contiguous()
        w_c = w_2d.to(h_c.dtype).contiguous()
        has_bias = bias is not None
        n_rows, c_in = int(h_c.shape[0]), int(h_c.shape[1])
        c_out = int(w_c.shape[0])
        z = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
        block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
            h_c.device, 128, c_in, c_out, elem_bytes=h_c.element_size()
        )
        g_n = choose_reduction_grid_blocks(
            h_c.device, n_rows, min_items_per_cta=512, target_waves=4, max_cap=512
        )
        rows_per_cta = (n_rows + g_n - 1) // g_n
        cnt = torch.empty((g_n,), device=h_c.device, dtype=torch.float32)
        means = torch.empty((g_n, c_out), device=h_c.device, dtype=torch.float32)
        m2s = torch.empty((g_n, c_out), device=h_c.device, dtype=torch.float32)
        # Omit redundant `bias` from BF16/FP16 matmul; fold `bias.float()` into `bn.running_mean` instead.
        _fused_linear_stats_record_kernel[(g_n, triton.cdiv(c_out, block_n))](
            h_c,
            w_c,
            w_c,
            z,
            cnt,
            means,
            m2s,
            n_rows,
            c_in,
            c_out,
            rows_per_cta,
            HAS_BIAS=False,
            BLOCK_M=128,
            BLOCK_N=block_n,
            BLOCK_CI=block_ci,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        mean, invstd = _finalize_chan_stats_and_update(
            cnt, means, m2s, n_rows, bn, replay_buf=None, running_mean_offset=bias
        )
        y = torch.empty_like(z)
        block_c = min(128, triton.next_power_of_2(c_out))
        block_n_bn = _bn_tile_n(block_c)
        _bn_relu_fwd_kernel[(triton.cdiv(n_rows, block_n_bn), triton.cdiv(c_out, block_c))](
            z,
            y,
            mean,
            invstd,
            gamma,
            beta,
            n_rows,
            c_out,
            BLOCK_N=block_n_bn,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(h_c, w_c, z, mean, invstd, gamma, beta)
        ctx.w_dtype = w_2d.dtype
        ctx.b_dtype = bias.dtype if has_bias else None
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        h_c, w_c, z_c, mean, invstd, gamma, beta = ctx.saved_tensors
        dh, dw, db, dg, dbt = _linear_bn_relu_bwd_core(
            h_c,
            w_c,
            z_c,
            mean,
            invstd,
            gamma,
            beta,
            dy,
            need_dh=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[1],
            need_db=ctx.needs_input_grad[2],
            w_dtype=ctx.w_dtype,
            b_dtype=ctx.b_dtype,
        )
        return dh, dw, db, dg, dbt, None


class _TritonLinearSmallInBNReLUTrainFn(torch.autograd.Function):
    """Fused zero-`dz` `Linear + BN + ReLU` training for small `C_in < 16` (e.g. SA1 Layer 0: `C_in = 3 or 7`)."""

    @staticmethod
    def forward(
        ctx,
        h_2d: Tensor,
        w_2d: Tensor,
        bias: Tensor | None,
        gamma: Tensor,
        beta: Tensor,
        bn: nn.modules.batchnorm._BatchNorm,
    ) -> Tensor:
        h_c = h_2d.contiguous()
        w_f = w_2d.float().contiguous()
        has_bias = bias is not None
        # Compute bias-free pre-activation in FP32 so large `bias` never swamps small `h @ W^T` in BF16/FP16.
        with torch.autocast(device_type=h_c.device.type, enabled=False):
            z0 = F.linear(h_c.float(), w_f, None).contiguous()
        n_rows, c_out = int(z0.shape[0]), int(z0.shape[1])
        mean0, invstd = _compute_bn_stats_and_update(
            z0, bn, replay_buf=None, running_mean_offset=bias
        )
        y = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
        block_c = min(128, triton.next_power_of_2(c_out))
        block_n_bn = _bn_tile_n(block_c)
        _bn_relu_fwd_kernel[(triton.cdiv(n_rows, block_n_bn), triton.cdiv(c_out, block_c))](
            z0,
            y,
            mean0,
            invstd,
            gamma,
            beta,
            n_rows,
            c_out,
            BLOCK_N=block_n_bn,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(h_c, w_f, z0, mean0, invstd, gamma, beta)
        ctx.w_dtype = w_2d.dtype
        ctx.b_dtype = bias.dtype if has_bias else None
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        h_c, w_f, z0, mean0, invstd, gamma, beta = ctx.saved_tensors
        dh, dw, db, dg, dbt = _linear_bn_relu_bwd_core(
            h_c,
            w_f,
            z0,
            mean0,
            invstd,
            gamma,
            beta,
            dy,
            need_dh=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[1],
            need_db=ctx.needs_input_grad[2],
            w_dtype=ctx.w_dtype,
            b_dtype=ctx.b_dtype,
        )
        return dh, dw, db, dg, dbt, None


class _TritonLinearBNReLUMaxKReplayFn(torch.autograd.Function):
    """Fused `Linear + BN + ReLU + MaxK` forward for replay mode using cached `(mean, invstd)` + sparse bwd."""

    @staticmethod
    def forward(
        ctx,
        h_2d: Tensor,
        bm: int,
        k_dim: int,
        w_2d: Tensor,
        bias: Tensor | None,
        gamma: Tensor,
        beta: Tensor,
        mean: Tensor,
        invstd: Tensor,
        apply_relu: bool,
    ) -> Tensor:
        h_c = h_2d.contiguous()
        w_c = w_2d.to(h_c.dtype).contiguous()
        has_bias = bias is not None
        b_c = bias.to(h_c.dtype).contiguous() if has_bias else w_c
        n_rows, c_in = int(h_c.shape[0]), int(h_c.shape[1])
        c_out = int(w_c.shape[0])
        z = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
        out = torch.empty((bm, c_out), device=h_c.device, dtype=h_c.dtype)
        argmax = torch.empty((bm, c_out), device=h_c.device, dtype=torch.int16)
        block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
        block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
            h_c.device, block_k, c_in, c_out, elem_bytes=h_c.element_size()
        )
        _fused_linear_bn_relu_maxk_replay_kernel[(bm, triton.cdiv(c_out, block_n))](
            h_c,
            w_c,
            b_c,
            z,
            out,
            argmax,
            mean,
            invstd,
            gamma,
            beta,
            bm,
            k_dim,
            c_in,
            c_out,
            HAS_BIAS=has_bias,
            APPLY_RELU=bool(apply_relu),
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            BLOCK_CI=block_ci,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        ctx.save_for_backward(h_c, w_c, z, out, argmax, mean, invstd, gamma)
        ctx.bm = bm
        ctx.k_dim = k_dim
        ctx.apply_relu = bool(apply_relu)
        ctx.w_dtype = w_2d.dtype
        ctx.b_dtype = bias.dtype if has_bias else None
        return out

    @staticmethod
    def backward(ctx, gout: Tensor):
        h_c, w_c, z_c, out, argmax, mean, invstd, gamma = ctx.saved_tensors
        dh, dw, db, dg, dbt = _linear_bn_relu_maxk_bwd_core(
            h_c,
            w_c,
            z_c,
            out,
            argmax,
            mean,
            invstd,
            gamma,
            gout,
            bm=ctx.bm,
            k_dim=ctx.k_dim,
            apply_relu=ctx.apply_relu,
            need_dh=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[3],
            need_db=ctx.needs_input_grad[4],
            w_dtype=ctx.w_dtype,
            b_dtype=ctx.b_dtype,
        )
        return dh, None, None, dw, db, dg, dbt, None, None, None


class _TritonLinearBNReLUMaxKTrainFn(torch.autograd.Function):
    """Fused `Linear + ChanStats + BN + ReLU + MaxK` for non-checkpointed training (exact match with record/replay)."""

    @staticmethod
    def forward(
        ctx,
        h_2d: Tensor,
        bm: int,
        k_dim: int,
        w_2d: Tensor,
        bias: Tensor | None,
        gamma: Tensor,
        beta: Tensor,
        bn: nn.modules.batchnorm._BatchNorm,
        apply_relu: bool,
    ) -> Tensor:
        h_c = h_2d.contiguous()
        w_c = w_2d.to(h_c.dtype).contiguous()
        has_bias = bias is not None
        b_c = bias.to(h_c.dtype).contiguous() if has_bias else w_c
        n_rows, c_in = int(h_c.shape[0]), int(h_c.shape[1])
        c_out = int(w_c.shape[0])
        z = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
        block_k_dot = max(16, min(64, triton.next_power_of_2(k_dim)))
        block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
            h_c.device, block_k_dot, c_in, c_out, elem_bytes=h_c.element_size()
        )
        g_bm = choose_reduction_grid_blocks(
            h_c.device, bm, min_items_per_cta=4, target_waves=4, max_cap=512
        )
        bm_per_cta = (bm + g_bm - 1) // g_bm
        cnt = torch.empty((g_bm,), device=h_c.device, dtype=torch.float32)
        means = torch.empty((g_bm, c_out), device=h_c.device, dtype=torch.float32)
        m2s = torch.empty((g_bm, c_out), device=h_c.device, dtype=torch.float32)
        _fused_linear_stats_maxmin_record_kernel[(g_bm, triton.cdiv(c_out, block_n))](
            h_c,
            w_c,
            b_c,
            z,
            cnt,  # unused when STORE_Z=True
            cnt,  # unused when STORE_Z=True
            cnt,
            means,
            m2s,
            bm,
            k_dim,
            c_in,
            c_out,
            bm_per_cta,
            HAS_BIAS=has_bias,
            STORE_Z=True,
            BLOCK_K=block_k_dot,
            BLOCK_N=block_n,
            BLOCK_CI=block_ci,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        mean, invstd = _finalize_chan_stats_and_update(
            cnt, means, m2s, bm * k_dim, bn, replay_buf=None
        )
        out = torch.empty((bm, c_out), device=h_c.device, dtype=h_c.dtype)
        argmax = torch.empty((bm, c_out), device=h_c.device, dtype=torch.int16)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_out))
        _bn_relu_maxk_fwd_kernel[(bm, triton.cdiv(c_out, block_c))](
            z,
            out,
            argmax,
            mean,
            invstd,
            gamma,
            beta,
            bm,
            k_dim,
            c_out,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=bool(apply_relu),
            SAVE_ARGMAX=True,
            num_warps=4,
        )
        ctx.save_for_backward(h_c, w_c, z, out, argmax, mean, invstd, gamma)
        ctx.bm = bm
        ctx.k_dim = k_dim
        ctx.apply_relu = bool(apply_relu)
        ctx.w_dtype = w_2d.dtype
        ctx.b_dtype = bias.dtype if has_bias else None
        return out

    @staticmethod
    def backward(ctx, gout: Tensor):
        h_c, w_c, z_c, out, argmax, mean, invstd, gamma = ctx.saved_tensors
        dh, dw, db, dg, dbt = _linear_bn_relu_maxk_bwd_core(
            h_c,
            w_c,
            z_c,
            out,
            argmax,
            mean,
            invstd,
            gamma,
            gout,
            bm=ctx.bm,
            k_dim=ctx.k_dim,
            apply_relu=ctx.apply_relu,
            need_dh=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[3],
            need_db=ctx.needs_input_grad[4],
            w_dtype=ctx.w_dtype,
            b_dtype=ctx.b_dtype,
        )
        return dh, None, None, dw, db, dg, dbt, None, None


class _TritonLinearBNReLUMaxKSparseTrainFn(torch.autograd.Function):
    """Zero-`z` / zero-`dz` fused `Linear + ChanStats + BN + (ReLU) + MaxK` for large-`K` layers (`K >= 256`)."""

    @staticmethod
    def forward(
        ctx,
        h_2d: Tensor,
        bm: int,
        k_dim: int,
        w_2d: Tensor,
        bias: Tensor | None,
        gamma: Tensor,
        beta: Tensor,
        bn: nn.modules.batchnorm._BatchNorm,
        apply_relu: bool,
    ) -> Tensor:
        h_c = h_2d.contiguous()
        w_c = w_2d.to(h_c.dtype).contiguous()
        has_bias = bias is not None
        b_c = bias.to(h_c.dtype).contiguous() if has_bias else w_c
        c_in = int(h_c.shape[1])
        c_out = int(w_c.shape[0])
        block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
        block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
            h_c.device, block_k, c_in, c_out, elem_bytes=h_c.element_size()
        )
        g_bm = choose_reduction_grid_blocks(
            h_c.device, bm, min_items_per_cta=4, target_waves=4, max_cap=512
        )
        bm_per_cta = (bm + g_bm - 1) // g_bm

        z_win = torch.empty((bm, c_out), device=h_c.device, dtype=torch.float32)
        k_win = torch.empty((bm, c_out), device=h_c.device, dtype=torch.int16)
        cnt = torch.empty((g_bm,), device=h_c.device, dtype=torch.float32)
        means = torch.empty((g_bm, c_out), device=h_c.device, dtype=torch.float32)
        m2s = torch.empty((g_bm, c_out), device=h_c.device, dtype=torch.float32)
        _fused_linear_stats_maxk_sparse_fwd_kernel[(g_bm, triton.cdiv(c_out, block_n))](
            h_c,
            w_c,
            b_c,
            gamma,
            z_win,
            k_win,
            cnt,
            means,
            m2s,
            bm,
            k_dim,
            c_in,
            c_out,
            bm_per_cta,
            HAS_BIAS=has_bias,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            BLOCK_CI=block_ci,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        mean, invstd = _finalize_chan_stats_and_update(
            cnt, means, m2s, bm * k_dim, bn, replay_buf=None
        )
        gamma_f = gamma.float()
        beta_f = beta.float()
        scale = gamma_f * invstd
        shift = beta_f - mean * scale
        y_f = torch.addcmul(shift, z_win, scale)
        if apply_relu:
            y_f = F.relu(y_f)
        out = y_f.to(h_c.dtype)

        ctx.save_for_backward(
            h_c,
            w_c,
            bias.float().contiguous()
            if has_bias
            else torch.empty(0, device=h_c.device, dtype=torch.float32),
            z_win,
            out,
            k_win,
            mean,
            invstd,
            gamma,
        )
        ctx.meta = (
            bm,
            k_dim,
            bool(apply_relu),
            has_bias,
            w_2d.dtype,
            bias.dtype if has_bias else None,
        )
        return out

    @staticmethod
    def backward(ctx, gout: Tensor):
        h_c, w_c, b_f, z_win, out, k_win, mean, invstd, gamma = ctx.saved_tensors
        bm, k_dim, apply_relu, has_bias, w_dtype, b_dtype = ctx.meta
        n_rows, c_in = int(h_c.shape[0]), int(h_c.shape[1])
        c_out = int(w_c.shape[0])

        gout_f = gout.contiguous().float()
        dy_win = torch.where(out > 0, gout_f, 0.0) if apply_relu else gout_f
        xhat_win = (z_win - mean) * invstd
        sum_dy = dy_win.sum(dim=0)
        sum_dyx = (dy_win * xhat_win).sum(dim=0)

        g_iv = gamma.float() * invstd
        inv_n = 1.0 / float(n_rows)
        a = g_iv * invstd * (sum_dyx * inv_n)
        c0 = g_iv * (sum_dy * inv_n) + a * ((b_f - mean) if has_bias else (-mean))
        s = (g_iv * dy_win).contiguous()  # (BM, C_out)
        w_f = w_c.float()

        dh: Tensor | None = None
        if ctx.needs_input_grad[0]:
            m_mat = (w_f.t() * a.unsqueeze(0)) @ w_f  # (C_in, C_in)
            v0 = c0 @ w_f  # (C_in,)
            if k_dim <= 1024 and c_in >= 16 and h_c.dtype in (torch.bfloat16, torch.float16):
                dh = torch.empty_like(h_c)
                block_k_dh = 64 if k_dim >= 64 else (32 if k_dim >= 32 else 16)
                block_ci_dh = max(16, min(64, triton.next_power_of_2(c_in)))
                block_c_dh = 64 if c_out >= 64 else 32
                w_for_dot = w_c if w_c.dtype in (torch.bfloat16, torch.float16) else w_f
                neg_m = (-m_mat).to(w_for_dot.dtype).contiguous()
                neg_v0 = (-v0).contiguous()
                _sparse_maxk_dh_direct_kernel[
                    (bm, triton.cdiv(k_dim, block_k_dh), triton.cdiv(c_in, block_ci_dh))
                ](
                    h_c,
                    neg_m,
                    neg_v0,
                    s,
                    k_win,
                    w_for_dot,
                    dh,
                    bm,
                    k_dim,
                    c_in,
                    c_out,
                    BLOCK_K=block_k_dh,
                    BLOCK_C=block_c_dh,
                    BLOCK_CI=block_ci_dh,
                    num_warps=4,
                )
            else:
                dh_f = torch.addmm(-v0, h_c.float(), -m_mat)
                _sparse_maxk_dh_atomic_kernel[(bm, triton.cdiv(c_out, 32), triton.cdiv(c_in, 64))](
                    s,
                    k_win,
                    w_f,
                    dh_f,
                    bm,
                    k_dim,
                    c_in,
                    c_out,
                    BLOCK_C=32,
                    BLOCK_CI=64,
                    num_warps=4,
                )
                dh = dh_f.to(h_c.dtype)

        dw: Tensor | None = None
        if ctx.needs_input_grad[3]:
            hth = torch.matmul(h_c.t(), h_c).float()  # (C_in, C_in)
            if n_rows >= 262_144:
                block_cs = min(128, triton.next_power_of_2(c_in))
                g_cs = choose_reduction_grid_blocks(
                    h_c.device, n_rows, min_items_per_cta=512, target_waves=4, max_cap=512
                )
                rpc_cs = (n_rows + g_cs - 1) // g_cs
                part_hs = torch.empty((g_cs, c_in), device=h_c.device, dtype=torch.float32)
                _col_sum_fp32_kernel[(g_cs, triton.cdiv(c_in, block_cs))](
                    h_c, part_hs, n_rows, c_in, rpc_cs, BLOCK_N=128, BLOCK_C=block_cs, num_warps=4
                )
                h_sum = part_hs.sum(dim=0)
            else:
                h_sum = h_c.sum(dim=0, dtype=torch.float32)
            g_bm = choose_reduction_grid_blocks(
                h_c.device, bm, min_items_per_cta=32, target_waves=2, max_cap=256
            )
            bm_per = (bm + g_bm - 1) // g_bm
            part_dw = torch.empty((g_bm, c_out, c_in), device=h_c.device, dtype=torch.float32)
            _sparse_maxk_dw_kernel[(g_bm, triton.cdiv(c_out, 32), triton.cdiv(c_in, 64))](
                h_c,
                s,
                k_win,
                part_dw,
                bm,
                k_dim,
                c_in,
                c_out,
                bm_per,
                BLOCK_C=32,
                BLOCK_CI=64,
                num_warps=4,
            )
            dw = (
                part_dw.sum(dim=0)
                - (a.unsqueeze(1) * (w_f @ hth))
                - c0.unsqueeze(1) * h_sum.unsqueeze(0)
            ).to(w_dtype)

        db = (
            torch.zeros((c_out,), device=h_c.device, dtype=b_dtype)
            if (b_dtype is not None and ctx.needs_input_grad[4])
            else None
        )
        return dh, None, None, dw, db, sum_dyx.to(gamma.dtype), sum_dy.to(gamma.dtype), None, None


def _sa_mlp3_l1_l2_fwd_and_bwd_shared_launch(
    z0: Tensor,
    m0: Tensor,
    iv0: Tensor,
    g0: Tensor,
    b0: Tensor,
    w1: Tensor,
    bias1: Tensor | None,
    g1: Tensor,
    b1: Tensor,
    bn1: nn.modules.batchnorm._BatchNorm,
    w2: Tensor,
    bias2: Tensor | None,
    g2: Tensor,
    b2: Tensor,
    bn2: nn.modules.batchnorm._BatchNorm,
    bm: int,
    k_dim: int,
):
    """Shared zero-`y` Layer-1 + Layer-2 MaxK forward returning all artifacts needed for fused backward."""
    dev = z0.device
    dt = z0.dtype
    n_rows, c1 = int(z0.shape[0]), int(z0.shape[1])
    c2 = int(w1.shape[0])
    c3 = int(w2.shape[0])
    w1c = w1.to(dt).contiguous()
    has_b1 = bias1 is not None
    b1c = bias1.to(dt).contiguous() if has_b1 else w1c
    w2c = w2.to(dt).contiguous()
    has_b2 = bias2 is not None
    b2c = bias2.to(dt).contiguous() if has_b2 else w2c

    sc0 = (g0.float() * iv0).contiguous()
    sh0 = (b0.float() - m0 * sc0).contiguous()

    # Layer 1: fused BN0+ReLU + Linear1 + ChanStats
    z1 = torch.empty((n_rows, c2), device=dev, dtype=dt)
    bm1_t = 64 if (c1 > 64 and c2 >= 128) else 128
    bn1_t, bci1_t, nw1_t, ns1_t = choose_triton_gemm_tile(
        dev, bm1_t, c1, c2, elem_bytes=z0.element_size()
    )
    if c1 > 64 and c2 >= 128:
        ns1_t = 1
        nw1_t = 4
    g_n = choose_reduction_grid_blocks(
        dev,
        n_rows,
        min_items_per_cta=512,
        target_waves=2,
        max_cap=512,
        divisor=triton.cdiv(c2, bn1_t),
    )
    rpc = (n_rows + g_n - 1) // g_n
    cnt1 = torch.empty((g_n,), device=dev, dtype=torch.float32)
    ms1 = torch.empty((g_n, c2), device=dev, dtype=torch.float32)
    m2s1 = torch.empty((g_n, c2), device=dev, dtype=torch.float32)
    _fused_bn_relu_linear_stats_fwd_kernel[(g_n, triton.cdiv(c2, bn1_t))](
        z0,
        sc0,
        sh0,
        w1c,
        b1c,
        z1,
        cnt1,
        ms1,
        m2s1,
        n_rows,
        c1,
        c2,
        rpc,
        HAS_BIAS=has_b1,
        BLOCK_M=bm1_t,
        BLOCK_N=bn1_t,
        BLOCK_CI=bci1_t,
        num_warps=nw1_t,
        num_stages=ns1_t,
    )
    m1, iv1 = _finalize_chan_stats_and_update(cnt1, ms1, m2s1, n_rows, bn1, replay_buf=None)
    sc1 = (g1.float() * iv1).contiguous()
    sh1 = (b1.float() - m1 * sc1).contiguous()

    # Layer 2: fused BN1+ReLU + Linear2 + ChanStats + MaxK + h_sum (+ h^T h when C2 <= 64)
    block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
    caps = get_cuda_device_caps(dev)
    big_smem = caps is not None and caps.max_shared_memory_per_block >= 80_000
    bn2_t = 128 if (c3 >= 128 and big_smem) else max(16, min(64, triton.next_power_of_2(c3)))
    ns2_t = 2 if big_smem else 1
    do_hth = c2 <= 64
    if do_hth:
        g_bm = choose_reduction_grid_blocks(
            dev,
            bm,
            min_items_per_cta=4,
            target_waves=2,
            max_cap=512,
            divisor=triton.cdiv(c3, bn2_t),
        )
        bm_per = (bm + g_bm - 1) // g_bm
        zwin = torch.empty((bm, c3), device=dev, dtype=torch.float32)
        kwin = torch.empty((bm, c3), device=dev, dtype=torch.int16)
        cnt2 = torch.empty((g_bm,), device=dev, dtype=torch.float32)
        ms2 = torch.empty((g_bm, c3), device=dev, dtype=torch.float32)
        m2s2 = torch.empty((g_bm, c3), device=dev, dtype=torch.float32)
        phs = torch.empty((g_bm, c2), device=dev, dtype=torch.float32)
        phth = torch.empty((g_bm, c2, c2), device=dev, dtype=torch.float32)
        _fused_bn_relu_linear_maxk_from_z_fwd_kernel[(g_bm, triton.cdiv(c3, bn2_t))](
            z1,
            sc1,
            sh1,
            w2c,
            b2c,
            g2,
            zwin,
            kwin,
            cnt2,
            ms2,
            m2s2,
            phs,
            phth,
            bm,
            k_dim,
            c2,
            c3,
            bm_per,
            HAS_BIAS=has_b2,
            DO_HTH=True,
            BLOCK_K=block_k,
            BLOCK_N=bn2_t,
            BLOCK_CI=64,
            num_warps=4,
            num_stages=ns2_t,
        )
        hth = phth.sum(dim=0)
    else:
        g_bm = choose_reduction_grid_blocks(
            dev,
            bm,
            min_items_per_cta=4,
            target_waves=4,
            max_cap=512,
            divisor=triton.cdiv(c3, bn2_t),
        )
        bm_per = (bm + g_bm - 1) // g_bm
        zwin = torch.empty((bm, c3), device=dev, dtype=torch.float32)
        kwin = torch.empty((bm, c3), device=dev, dtype=torch.int16)
        cnt2 = torch.empty((g_bm,), device=dev, dtype=torch.float32)
        ms2 = torch.empty((g_bm, c3), device=dev, dtype=torch.float32)
        m2s2 = torch.empty((g_bm, c3), device=dev, dtype=torch.float32)
        phs = torch.empty((g_bm, c2), device=dev, dtype=torch.float32)
        _fused_bn_relu_linear_maxk_from_z_sa2_fwd_kernel[(g_bm, triton.cdiv(c3, bn2_t))](
            z1,
            sc1,
            sh1,
            w2c,
            b2c,
            g2,
            zwin,
            kwin,
            cnt2,
            ms2,
            m2s2,
            phs,
            bm,
            k_dim,
            c2,
            c3,
            bm_per,
            HAS_BIAS=has_b2,
            BLOCK_K=block_k,
            BLOCK_N=bn2_t,
            BLOCK_CI=64,
            num_warps=8 if bn2_t >= 128 else 4,
            num_stages=ns2_t,
        )
        hth = torch.empty(0, device=dev, dtype=torch.float32)
    m2, iv2 = _finalize_chan_stats_and_update(cnt2, ms2, m2s2, n_rows, bn2, replay_buf=None)
    h_sum = phs.sum(dim=0)
    sc2 = g2.float() * iv2
    sh2 = b2.float() - m2 * sc2
    out = F.relu(torch.addcmul(sh2, zwin, sc2)).to(dt)
    return out, z1, w1c, w2c, m1, iv1, sc1, sh1, m2, iv2, zwin, kwin, h_sum, hth


def _sa_mlp3_l2_l1_bwd_shared(
    go: Tensor,
    z0: Tensor,
    z1: Tensor,
    w1c: Tensor,
    w2c: Tensor,
    b2_f: Tensor,
    has_b2: bool,
    m0: Tensor,
    iv0: Tensor,
    g0: Tensor,
    b0: Tensor,
    m1: Tensor,
    iv1: Tensor,
    g1: Tensor,
    b1: Tensor,
    sc1: Tensor,
    sh1: Tensor,
    m2: Tensor,
    iv2: Tensor,
    g2: Tensor,
    zwin: Tensor,
    out: Tensor,
    kwin: Tensor,
    h_sum: Tensor,
    hth_pre: Tensor,
    bm: int,
    k_dim: int,
    w1_dtype: torch.dtype,
    w2_dtype: torch.dtype,
):
    """Shared zero-`y`/zero-`bn_bwd_stats` Layer-2 + Layer-1 backward producing `(dy0_m, sdy0, sdyx0, grads)`."""
    dev = z0.device
    dt = z0.dtype
    n_rows, c1 = int(z0.shape[0]), int(z0.shape[1])
    c2 = int(z1.shape[1])
    c3 = int(w2c.shape[0])
    inv_n = 1.0 / float(n_rows)

    # Layer 2 BN + ReLU + MaxK stats
    dy2 = torch.where(out > 0, go.contiguous().float(), 0.0)
    xh2 = (zwin - m2) * iv2
    sdy2 = dy2.sum(dim=0)
    sdyx2 = (dy2 * xh2).sum(dim=0)
    g2_iv2 = g2.float() * iv2
    a2 = g2_iv2 * iv2 * (sdyx2 * inv_n)
    c0_2 = g2_iv2 * (sdy2 * inv_n) + a2 * ((b2_f - m2) if has_b2 else (-m2))
    s2 = (g2_iv2 * dy2).contiguous()
    w2f = w2c.float()
    m_mat = (w2f.t() * a2.unsqueeze(0)) @ w2f
    v0_2 = c0_2 @ w2f

    # Layer 2 persistent dh -> dy1_m + fused L1 BN stats `(sdy1, sdyx1)`
    block_k_dh = 64 if k_dim >= 64 else (32 if k_dim >= 32 else 16)
    block_ci_dh = max(16, min(64, triton.next_power_of_2(c2)))
    n_ci_tiles = triton.cdiv(c2, block_ci_dh)
    pin_w2 = bool(c2 <= 64 and c3 <= 256 and block_k_dh <= 32)
    block_c_dh = 128 if (pin_w2 and c3 >= 128) else (64 if c3 >= 64 else 32)
    g_bm = choose_reduction_grid_blocks(
        dev,
        bm,
        min_items_per_cta=8,
        target_waves=4 if pin_w2 else 2,
        max_cap=512,
        divisor=n_ci_tiles,
    )
    bm_per = (bm + g_bm - 1) // g_bm
    dy1_m = torch.empty_like(z1)
    ps_dy1 = torch.empty((g_bm, c2), device=dev, dtype=torch.float32)
    ps_dyx1 = torch.empty((g_bm, c2), device=dev, dtype=torch.float32)
    _sparse_maxk_dh_from_z_bwd_kernel[(g_bm, n_ci_tiles)](
        z1,
        m1,
        iv1,
        g1,
        b1,
        (-m_mat).to(dt).contiguous(),
        (-v0_2).contiguous(),
        s2,
        kwin,
        w2c,
        dy1_m,
        ps_dy1,
        ps_dyx1,
        bm,
        k_dim,
        c2,
        c3,
        bm_per,
        BLOCK_K=block_k_dh,
        BLOCK_C=block_c_dh,
        BLOCK_CI=block_ci_dh,
        PIN_W2=pin_w2,
        num_warps=4,
        num_stages=1 if pin_w2 else 2,
    )
    sdy1 = ps_dy1.sum(dim=0)
    sdyx1 = ps_dyx1.sum(dim=0)

    # Layer 2 dw2: reuse fused hth (when C2 <= 64) or single-read symmetric Gram from z1
    caps = get_cuda_device_caps(dev)
    big_smem = caps is not None and caps.max_shared_memory_per_block >= 80_000
    if hth_pre.numel() > 0:
        hth = hth_pre
    elif 64 < c2 <= 128:
        g_gr = choose_reduction_grid_blocks(
            dev, n_rows, min_items_per_cta=1024, target_waves=2, max_cap=512
        )
        rpc_gr = (n_rows + g_gr - 1) // g_gr
        p_hth = torch.empty((g_gr, c2, c2), device=dev, dtype=torch.float32)
        _bn_relu_gram_128_single_read_kernel[(g_gr,)](
            z1,
            sc1,
            sh1,
            p_hth,
            n_rows,
            c2,
            rpc_gr,
            BLOCK_M=64,
            num_warps=4,
            num_stages=2 if big_smem else 1,
        )
        hth = p_hth.sum(dim=0)
    else:
        n_c2_t = triton.cdiv(c2, 64)
        g_gr = choose_reduction_grid_blocks(
            dev, n_rows, min_items_per_cta=1024, target_waves=2, max_cap=512, divisor=3
        )
        rpc_gr = (n_rows + g_gr - 1) // g_gr
        p_hth = torch.empty((g_gr, c2, c2), device=dev, dtype=torch.float32)
        _bn_relu_gram_sym_kernel[(g_gr, n_c2_t, n_c2_t)](
            z1, sc1, sh1, p_hth, n_rows, c2, rpc_gr, BLOCK_M=128, BLOCK_C=64, num_warps=4
        )
        hth = p_hth.sum(dim=0)

    g_dw2 = choose_reduction_grid_blocks(dev, bm, min_items_per_cta=32, target_waves=2, max_cap=256)
    p_dw2 = torch.empty((g_dw2, c3, c2), device=dev, dtype=torch.float32)
    _sparse_maxk_dw_from_z_kernel[(g_dw2, triton.cdiv(c3, 32), triton.cdiv(c2, 64))](
        z1,
        sc1,
        sh1,
        s2,
        kwin,
        p_dw2,
        bm,
        k_dim,
        c2,
        c3,
        (bm + g_dw2 - 1) // g_dw2,
        BLOCK_C=32,
        BLOCK_CI=64,
        num_warps=4,
    )
    dw2 = (
        p_dw2.sum(dim=0) - (a2.unsqueeze(1) * (w2f @ hth)) - c0_2.unsqueeze(1) * h_sum.unsqueeze(0)
    ).to(w2_dtype)

    # Layer 1 bwd -> dy0_m + dw1 + fused L0 BN stats `(sdy0, sdyx0)`
    block_co1 = 64 if c2 > 32 else max(16, triton.next_power_of_2(c2))
    two_co1 = c2 > block_co1
    block_ci1 = max(16, min(64, triton.next_power_of_2(c1)))
    n_ci1 = triton.cdiv(c1, block_ci1)
    dy0_m = torch.empty_like(z0)
    if two_co1:
        if 64 < c1 <= 128:
            # Single-pass fused in-place `dz1` write + single-read `dh` + L0 BN stats (eliminates separate _bn_bwd_dz pass!)
            g_dh1 = choose_reduction_grid_blocks(
                dev, n_rows, min_items_per_cta=1024, target_waves=2, max_cap=512
            )
            rpc_dh1 = (n_rows + g_dh1 - 1) // g_dh1
            ps_dy0 = torch.empty((g_dh1, c1), device=dev, dtype=torch.float32)
            ps_dyx0 = torch.empty((g_dh1, c1), device=dev, dtype=torch.float32)
            _fused_bn_dz_and_dh_prev_stats_sa2_kernel[(g_dh1,)](
                dy1_m,
                z1,
                z0,
                w1c,
                m1,
                iv1,
                g1,
                sdy1,
                sdyx1,
                m0,
                iv0,
                g0,
                b0,
                dy0_m,
                ps_dy0,
                ps_dyx0,
                n_rows,
                c1,
                c2,
                inv_n,
                rpc_dh1,
                BLOCK_M=64 if big_smem else 32,
                BLOCK_CO=64,
                num_warps=8 if big_smem else 4,
                num_stages=1,
            )
            dz1 = dy1_m  # overwritten in-place, zero extra VRAM
        else:
            # Zero-spill in-place `dz1` + fused `(dh + L0 BN stats)` + fused `dw1`
            block_c_dz = min(128, triton.next_power_of_2(c2))
            _bn_bwd_dz_from_masked_kernel[(triton.cdiv(n_rows, 64), triton.cdiv(c2, block_c_dz))](
                dy1_m,
                z1,
                dy1_m,
                m1,
                iv1,
                g1,
                sdy1,
                sdyx1,
                n_rows,
                c2,
                inv_n,
                BLOCK_N=64,
                BLOCK_C=block_c_dz,
                num_warps=4,
            )
            dz1 = dy1_m
            g_dh1 = choose_reduction_grid_blocks(
                dev, n_rows, min_items_per_cta=1024, target_waves=2, max_cap=512, divisor=n_ci1
            )
            rpc_dh1 = (n_rows + g_dh1 - 1) // g_dh1
            ps_dy0 = torch.empty((g_dh1, c1), device=dev, dtype=torch.float32)
            ps_dyx0 = torch.empty((g_dh1, c1), device=dev, dtype=torch.float32)
            _dz_to_dh_and_prev_stats_kernel[(g_dh1, n_ci1)](
                dz1,
                z0,
                w1c,
                m0,
                iv0,
                g0,
                b0,
                dy0_m,
                ps_dy0,
                ps_dyx0,
                n_rows,
                c1,
                c2,
                rpc_dh1,
                BLOCK_M=64,
                BLOCK_CO=64,
                BLOCK_CI=block_ci1,
                num_warps=4,
                num_stages=2 if big_smem else 1,
            )
        n_co1 = triton.cdiv(c2, 64)
        g_dw1 = choose_reduction_grid_blocks(
            dev, n_rows, min_items_per_cta=1024, target_waves=2, max_cap=512, divisor=n_co1 * n_ci1
        )
        rpc_dw1 = (n_rows + g_dw1 - 1) // g_dw1
        sc0 = (g0.float() * iv0).contiguous()
        sh0 = (b0.float() - m0 * sc0).contiguous()
        p_dw1 = torch.empty((g_dw1, c2, c1), device=dev, dtype=torch.float32)
        _dz_to_dw_from_z0_kernel[(g_dw1, n_co1, n_ci1)](
            dz1,
            z0,
            sc0,
            sh0,
            p_dw1,
            n_rows,
            c1,
            c2,
            rpc_dw1,
            BLOCK_M=128 if big_smem else 64,
            BLOCK_CO=64,
            BLOCK_CI=block_ci1,
            num_warps=4,
            num_stages=2 if big_smem else 1,
        )
        dw1 = p_dw1.sum(dim=0).to(w1_dtype)
        sdy0 = ps_dy0.sum(dim=0)
        sdyx0 = ps_dyx0.sum(dim=0)
    else:
        g_b1 = choose_reduction_grid_blocks(
            dev, n_rows, min_items_per_cta=1024, target_waves=2, max_cap=512, divisor=n_ci1
        )
        rpc_b1 = (n_rows + g_b1 - 1) // g_b1
        p_dw1 = torch.empty((g_b1, c2, c1), device=dev, dtype=torch.float32)
        ps_dy0 = torch.empty((g_b1, c1), device=dev, dtype=torch.float32)
        ps_dyx0 = torch.empty((g_b1, c1), device=dev, dtype=torch.float32)
        _fused_l1_bwd_dh_dw_prev_stats_kernel[(g_b1, n_ci1)](
            dy1_m,
            z1,
            z0,
            w1c,
            m1,
            iv1,
            g1,
            sdy1,
            sdyx1,
            m0,
            iv0,
            g0,
            b0,
            dy0_m,
            p_dw1,
            ps_dy0,
            ps_dyx0,
            n_rows,
            c1,
            c2,
            inv_n,
            rpc_b1,
            TWO_CO=False,
            BLOCK_M=64,
            BLOCK_CO=block_co1,
            BLOCK_CI=block_ci1,
            num_warps=4,
            num_stages=2,
        )
        dw1 = p_dw1.sum(dim=0).to(w1_dtype)
        sdy0 = ps_dy0.sum(dim=0)
        sdyx0 = ps_dyx0.sum(dim=0)
    return dy0_m, sdy0, sdyx0, dw1, sdyx1, sdy1, dw2, sdyx2, sdy2


class _TritonSASmallInMLP3TrainFn(torch.autograd.Function):
    """Zero-`y`/zero-`dz`/fused-stats 3-layer PointNet++ SA MLP for `SmallIn (<=16) -> C1 -> C2 -> C3 + MaxK`."""

    @staticmethod
    def forward(
        ctx,
        h_in: Tensor,
        bm: int,
        k_dim: int,
        w0: Tensor,
        bias0: Tensor | None,
        g0: Tensor,
        b0: Tensor,
        bn0: nn.modules.batchnorm._BatchNorm,
        w1: Tensor,
        bias1: Tensor | None,
        g1: Tensor,
        b1: Tensor,
        bn1: nn.modules.batchnorm._BatchNorm,
        w2: Tensor,
        bias2: Tensor | None,
        g2: Tensor,
        b2: Tensor,
        bn2: nn.modules.batchnorm._BatchNorm,
    ) -> Tensor:
        h_c = h_in.contiguous()
        dev = h_c.device
        dt = h_c.dtype
        n_rows, c_in = int(h_c.shape[0]), int(h_c.shape[1])
        c1 = int(w0.shape[0])
        w0c = w0.to(dt).contiguous()
        has_b0 = bias0 is not None
        b0c = bias0.to(dt).contiguous() if has_b0 else w0c

        z0 = torch.empty((n_rows, c1), device=dev, dtype=dt)
        block_n0 = min(64, max(16, triton.next_power_of_2(c1)))
        g_n0 = choose_reduction_grid_blocks(
            dev,
            n_rows,
            min_items_per_cta=512,
            target_waves=2,
            max_cap=512,
            divisor=triton.cdiv(c1, block_n0),
        )
        rpc0 = (n_rows + g_n0 - 1) // g_n0
        cnt0 = torch.empty((g_n0,), device=dev, dtype=torch.float32)
        ms0 = torch.empty((g_n0, c1), device=dev, dtype=torch.float32)
        m2s0 = torch.empty((g_n0, c1), device=dev, dtype=torch.float32)
        _small_in_linear_stats_fwd_kernel[(g_n0, triton.cdiv(c1, block_n0))](
            h_c,
            w0c,
            b0c,
            z0,
            cnt0,
            ms0,
            m2s0,
            n_rows,
            c_in,
            c1,
            rpc0,
            HAS_BIAS=has_b0,
            BLOCK_M=64,
            BLOCK_N=block_n0,
            num_warps=4,
        )
        m0, iv0 = _finalize_chan_stats_and_update(cnt0, ms0, m2s0, n_rows, bn0, replay_buf=None)

        out, z1, w1c, w2c, m1, iv1, sc1, sh1, m2, iv2, zwin, kwin, h_sum, hth = (
            _sa_mlp3_l1_l2_fwd_and_bwd_shared_launch(
                z0, m0, iv0, g0, b0, w1, bias1, g1, b1, bn1, w2, bias2, g2, b2, bn2, bm, k_dim
            )
        )
        has_b2 = bias2 is not None
        b2_f = (
            bias2.float().contiguous()
            if has_b2
            else torch.empty(0, device=dev, dtype=torch.float32)
        )
        ctx.save_for_backward(
            h_c,
            z0,
            z1,
            w1c,
            w2c,
            b2_f,
            m0,
            iv0,
            g0,
            b0,
            m1,
            iv1,
            g1,
            b1,
            sc1,
            sh1,
            m2,
            iv2,
            g2,
            zwin,
            out,
            kwin,
            h_sum,
            hth,
        )
        ctx.meta = (
            bm,
            k_dim,
            c_in,
            c1,
            has_b0,
            bias1 is not None,
            has_b2,
            w0.dtype,
            bias0.dtype if has_b0 else None,
            w1.dtype,
            bias1.dtype if bias1 is not None else None,
            w2.dtype,
            bias2.dtype if has_b2 else None,
        )
        return out

    @staticmethod
    def backward(ctx, go: Tensor):
        (
            h_c,
            z0,
            z1,
            w1c,
            w2c,
            b2_f,
            m0,
            iv0,
            g0,
            b0,
            m1,
            iv1,
            g1,
            b1,
            sc1,
            sh1,
            m2,
            iv2,
            g2,
            zwin,
            out,
            kwin,
            h_sum,
            hth,
        ) = ctx.saved_tensors
        bm, k_dim, c_in, c1, has_b0, has_b1, has_b2, w0_dt, b0_dt, w1_dt, b1_dt, w2_dt, b2_dt = (
            ctx.meta
        )
        dev = z0.device
        n_rows = int(z0.shape[0])

        dy0_m, sdy0, sdyx0, dw1, sdyx1, sdy1, dw2, sdyx2, sdy2 = _sa_mlp3_l2_l1_bwd_shared(
            go,
            z0,
            z1,
            w1c,
            w2c,
            b2_f,
            has_b2,
            m0,
            iv0,
            g0,
            b0,
            m1,
            iv1,
            g1,
            b1,
            sc1,
            sh1,
            m2,
            iv2,
            g2,
            zwin,
            out,
            kwin,
            h_sum,
            hth,
            bm,
            k_dim,
            w1_dt,
            w2_dt,
        )

        block_co0 = min(64, max(16, triton.next_power_of_2(c1)))
        n_co0 = triton.cdiv(c1, block_co0)
        g_b0 = choose_reduction_grid_blocks(
            dev, n_rows, min_items_per_cta=1024, target_waves=2, max_cap=512, divisor=n_co0
        )
        rpc_b0 = (n_rows + g_b0 - 1) // g_b0
        p_dw0 = torch.empty((g_b0, c1, c_in), device=dev, dtype=torch.float32)
        _small_in_l0_bwd_dw_kernel[(g_b0, n_co0)](
            dy0_m,
            z0,
            h_c,
            m0,
            iv0,
            g0,
            sdy0,
            sdyx0,
            p_dw0,
            n_rows,
            c_in,
            c1,
            1.0 / float(n_rows),
            rpc_b0,
            BLOCK_M=64,
            BLOCK_CO=block_co0,
            num_warps=4,
        )
        dw0 = p_dw0.sum(dim=0).to(w0_dt)
        db0 = (
            torch.zeros((c1,), device=dev, dtype=b0_dt)
            if (has_b0 and ctx.needs_input_grad[4])
            else None
        )
        db1 = (
            torch.zeros((int(z1.shape[1]),), device=dev, dtype=b1_dt)
            if (has_b1 and ctx.needs_input_grad[9])
            else None
        )
        db2 = (
            torch.zeros((int(w2c.shape[0]),), device=dev, dtype=b2_dt)
            if (has_b2 and ctx.needs_input_grad[14])
            else None
        )
        return (
            None,
            None,
            None,
            dw0,
            db0,
            sdyx0.to(g0.dtype),
            sdy0.to(b0.dtype),
            None,
            dw1,
            db1,
            sdyx1.to(g1.dtype),
            sdy1.to(b1.dtype),
            None,
            dw2,
            db2,
            sdyx2.to(g2.dtype),
            sdy2.to(g2.dtype),
            None,
        )


class _TritonSAGatherSubMLP3TrainFn(torch.autograd.Function):
    """Zero-`y`/zero-`dz`/fused-stats 3-layer PointNet++ SA MLP for `GatherSub(u, v, idx) -> C1 -> C2 -> C3 + MaxK`."""

    @staticmethod
    def forward(
        ctx,
        u: Tensor,
        v: Tensor,
        idx: Tensor,
        g0: Tensor,
        b0: Tensor,
        bn0: nn.modules.batchnorm._BatchNorm,
        w1: Tensor,
        bias1: Tensor | None,
        g1: Tensor,
        b1: Tensor,
        bn1: nn.modules.batchnorm._BatchNorm,
        w2: Tensor,
        bias2: Tensor | None,
        g2: Tensor,
        b2: Tensor,
        bn2: nn.modules.batchnorm._BatchNorm,
    ) -> Tensor:
        u_c = u.contiguous()
        v_c = v.contiguous()
        idx_c = idx.contiguous()
        bsz, n_src, c1 = int(u_c.shape[0]), int(u_c.shape[1]), int(u_c.shape[2])
        m_dim, k_dim = int(idx_c.shape[1]), int(idx_c.shape[2])
        bm = bsz * m_dim
        n_rows = bm * k_dim
        dev = u_c.device
        dt = u_c.dtype

        z0 = torch.empty((n_rows, c1), device=dev, dtype=dt)
        block_k0 = min(64, triton.next_power_of_2(k_dim))
        block_c0 = min(64, triton.next_power_of_2(c1))
        n_c0 = triton.cdiv(c1, block_c0)
        g_bm0 = choose_reduction_grid_blocks(
            dev, bm, min_items_per_cta=4, target_waves=2, max_cap=512, divisor=n_c0
        )
        bm_per0 = (bm + g_bm0 - 1) // g_bm0
        cnt0 = torch.empty((g_bm0,), device=dev, dtype=torch.float32)
        ms0 = torch.empty((g_bm0, c1), device=dev, dtype=torch.float32)
        m2s0 = torch.empty((g_bm0, c1), device=dev, dtype=torch.float32)
        _gather_sub_stats_fwd_kernel[(g_bm0, n_c0)](
            u_c,
            v_c,
            idx_c,
            z0,
            cnt0,
            ms0,
            m2s0,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c1,
            bm_per0,
            BLOCK_K=block_k0,
            BLOCK_C=block_c0,
            num_warps=4,
        )
        m0, iv0 = _finalize_chan_stats_and_update(cnt0, ms0, m2s0, n_rows, bn0, replay_buf=None)

        out, z1, w1c, w2c, m1, iv1, sc1, sh1, m2, iv2, zwin, kwin, h_sum, hth = (
            _sa_mlp3_l1_l2_fwd_and_bwd_shared_launch(
                z0, m0, iv0, g0, b0, w1, bias1, g1, b1, bn1, w2, bias2, g2, b2, bn2, bm, k_dim
            )
        )
        has_b2 = bias2 is not None
        b2_f = (
            bias2.float().contiguous()
            if has_b2
            else torch.empty(0, device=dev, dtype=torch.float32)
        )
        ctx.save_for_backward(
            idx_c,
            z0,
            z1,
            w1c,
            w2c,
            b2_f,
            m0,
            iv0,
            g0,
            b0,
            m1,
            iv1,
            g1,
            b1,
            sc1,
            sh1,
            m2,
            iv2,
            g2,
            zwin,
            out,
            kwin,
            h_sum,
            hth,
        )
        ctx.meta = (
            bsz,
            n_src,
            m_dim,
            k_dim,
            c1,
            u.dtype,
            v.dtype,
            bias1 is not None,
            has_b2,
            w1.dtype,
            bias1.dtype if bias1 is not None else None,
            w2.dtype,
            bias2.dtype if has_b2 else None,
        )
        return out

    @staticmethod
    def backward(ctx, go: Tensor):
        (
            idx_c,
            z0,
            z1,
            w1c,
            w2c,
            b2_f,
            m0,
            iv0,
            g0,
            b0,
            m1,
            iv1,
            g1,
            b1,
            sc1,
            sh1,
            m2,
            iv2,
            g2,
            zwin,
            out,
            kwin,
            h_sum,
            hth,
        ) = ctx.saved_tensors
        bsz, n_src, m_dim, k_dim, c1, u_dt, v_dt, has_b1, has_b2, w1_dt, b1_dt, w2_dt, b2_dt = (
            ctx.meta
        )
        bm = bsz * m_dim
        n_rows = bm * k_dim
        dev = z0.device

        dy0_m, sdy0, sdyx0, dw1, sdyx1, sdy1, dw2, sdyx2, sdy2 = _sa_mlp3_l2_l1_bwd_shared(
            go,
            z0,
            z1,
            w1c,
            w2c,
            b2_f,
            has_b2,
            m0,
            iv0,
            g0,
            b0,
            m1,
            iv1,
            g1,
            b1,
            sc1,
            sh1,
            m2,
            iv2,
            g2,
            zwin,
            out,
            kwin,
            h_sum,
            hth,
            bm,
            k_dim,
            w1_dt,
            w2_dt,
        )

        du_fp32 = torch.zeros((bsz, n_src, c1), device=dev, dtype=torch.float32)
        dv_out = torch.empty((bsz, m_dim, c1), device=dev, dtype=v_dt)
        block_k0 = min(64, triton.next_power_of_2(k_dim))
        block_c0 = min(64, triton.next_power_of_2(c1))
        _fused_bn_relu_gather_sub_bwd_kernel[(bm, triton.cdiv(c1, block_c0))](
            dy0_m,
            z0,
            idx_c,
            m0,
            iv0,
            g0,
            sdy0,
            sdyx0,
            du_fp32,
            dv_out,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c1,
            1.0 / float(n_rows),
            BLOCK_K=block_k0,
            BLOCK_C=block_c0,
            num_warps=4,
        )
        du_out = du_fp32.to(u_dt)
        db1 = (
            torch.zeros((int(z1.shape[1]),), device=dev, dtype=b1_dt)
            if (has_b1 and ctx.needs_input_grad[7])
            else None
        )
        db2 = (
            torch.zeros((int(w2c.shape[0]),), device=dev, dtype=b2_dt)
            if (has_b2 and ctx.needs_input_grad[12])
            else None
        )
        return (
            du_out,
            dv_out,
            None,
            sdyx0.to(g0.dtype),
            sdy0.to(b0.dtype),
            None,
            dw1,
            db1,
            sdyx1.to(g1.dtype),
            sdy1.to(b1.dtype),
            None,
            dw2,
            db2,
            sdyx2.to(g2.dtype),
            sdy2.to(g2.dtype),
            None,
        )


def _run_linear_hidden_layer(
    h: Tensor,
    w_2d: Tensor,
    bias: Tensor | None,
    bn: nn.modules.batchnorm._BatchNorm | None,
    *,
    apply_relu: bool,
    eff_training: bool,
    replay_buf: ChunkReplayBuffer | None,
) -> Tensor:
    c_out, c_in = int(w_2d.shape[0]), int(w_2d.shape[1])
    n_rows_in = int(h.shape[0])
    can_dot = bool(
        h.dtype in (torch.bfloat16, torch.float16)
        and n_rows_in >= 32768
        and 16 <= c_in <= 128
        and c_out >= 16
        and (c_in % 16 == 0)
    )
    grad_en = torch.is_grad_enabled()

    if bn is None or not eff_training:
        w_eff, b_eff = _fold_linear_bn_params(w_2d, bias, bn)
        if not grad_en and can_dot:
            n_rows = int(h.shape[0])
            h_c = h.contiguous()
            w_c = w_eff.to(h_c.dtype).contiguous()
            has_b = b_eff is not None
            b_c = b_eff.to(h_c.dtype).contiguous() if has_b else w_c
            y = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
            block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
                h_c.device, 128, c_in, c_out, elem_bytes=h_c.element_size()
            )
            _fused_linear_relu_eval_kernel[(triton.cdiv(n_rows, 128), triton.cdiv(c_out, block_n))](
                h_c,
                w_c,
                b_c,
                y,
                n_rows,
                c_in,
                c_out,
                HAS_BIAS=has_b,
                APPLY_RELU=bool(apply_relu),
                BLOCK_M=128,
                BLOCK_N=block_n,
                BLOCK_CI=block_ci,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return y
        z = F.linear(h, w_eff, b_eff)
        if not apply_relu:
            return z
        return F.relu_(z) if not grad_en else F.relu(z)

    # Training-mode BN (`bn is not None and eff_training`)
    if apply_relu and not grad_en and can_dot:
        # Fused `Linear + Chan stats` in record mode -> zero extra HBM read for stats!
        # Omit redundant `bias` from BF16/FP16 matmul and fold `bias.float()` into `bn.running_mean`.
        n_rows = int(h.shape[0])
        h_c = h.contiguous()
        w_c = w_2d.to(h_c.dtype).contiguous()
        z = torch.empty((n_rows, c_out), device=h_c.device, dtype=h_c.dtype)
        block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
            h_c.device, 128, c_in, c_out, elem_bytes=h_c.element_size()
        )
        g_n = choose_reduction_grid_blocks(
            h_c.device, n_rows, min_items_per_cta=512, target_waves=4, max_cap=512
        )
        rows_per_cta = (n_rows + g_n - 1) // g_n
        cnt = torch.empty((g_n,), device=h_c.device, dtype=torch.float32)
        means = torch.empty((g_n, c_out), device=h_c.device, dtype=torch.float32)
        m2s = torch.empty((g_n, c_out), device=h_c.device, dtype=torch.float32)
        _fused_linear_stats_record_kernel[(g_n, triton.cdiv(c_out, block_n))](
            h_c,
            w_c,
            w_c,
            z,
            cnt,
            means,
            m2s,
            n_rows,
            c_in,
            c_out,
            rows_per_cta,
            HAS_BIAS=False,
            BLOCK_M=128,
            BLOCK_N=block_n,
            BLOCK_CI=block_ci,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        mean, invstd = _finalize_chan_stats_and_update(
            cnt, means, m2s, n_rows, bn, replay_buf=replay_buf, running_mean_offset=bias
        )
        block_c = min(128, triton.next_power_of_2(c_out))
        block_n_bn = _bn_tile_n(block_c)
        _bn_relu_fwd_kernel[(triton.cdiv(n_rows, block_n_bn), triton.cdiv(c_out, block_c))](
            z,
            z,
            mean,
            invstd,
            bn.weight,
            bn.bias,
            n_rows,
            c_out,
            BLOCK_N=block_n_bn,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return z

    if apply_relu and grad_en and can_dot:
        if replay_buf is not None and replay_buf.mode == "replay":
            mean, invstd = replay_buf.next_bn_stats()
            return _TritonLinearBNReLUReplayFn.apply(
                h, w_2d, bias, bn.weight, bn.bias, mean, invstd
            )
        if replay_buf is None:
            return _TritonLinearBNReLUTrainFn.apply(h, w_2d, bias, bn.weight, bn.bias, bn)

    if (
        apply_relu
        and grad_en
        and replay_buf is None
        and h.dtype in (torch.bfloat16, torch.float16)
        and n_rows_in >= 32768
        and 1 <= c_in < 16
        and 16 <= c_out <= 128
        and (c_out % 16 == 0)
    ):
        return _TritonLinearSmallInBNReLUTrainFn.apply(h, w_2d, bias, bn.weight, bn.bias, bn)

    # Bias-free pre-activation (FP32 for small-`c_in` first layers) so `bias` never swamps `h @ W^T` in BF16/FP16.
    if c_in < 16 and h.dtype in (torch.bfloat16, torch.float16):
        with torch.autocast(device_type=h.device.type, enabled=False):
            z0 = F.linear(h.float(), w_2d.float(), None)
    else:
        w_lin = (
            w_2d
            if (w_2d.dtype == h.dtype or torch.is_autocast_enabled(h.device.type))
            else w_2d.to(h.dtype)
        )
        z0 = F.linear(h, w_lin, None)

    if apply_relu:
        y = _apply_bn_relu_triton(
            z0,
            bn,
            replay_buf=replay_buf,
            running_mean_offset=bias,
            out_dtype=h.dtype,
        )
    elif bias is None:
        y = F.batch_norm(
            z0,
            bn.running_mean,
            bn.running_var,
            bn.weight,
            bn.bias,
            training=True,
            momentum=(0.0 if bn.momentum is None else float(bn.momentum)),
            eps=float(bn.eps),
        )
        if y.dtype != h.dtype:
            y = y.to(h.dtype)
    else:
        with torch.no_grad():
            z0_d = z0.detach().double()
            mean0_d = z0_d.mean(dim=0)
            var0_d = z0_d.var(dim=0, unbiased=True)
            if (
                bn.track_running_stats
                and bn.running_mean is not None
                and bn.running_var is not None
            ):
                mom = 0.0 if bn.momentum is None else float(bn.momentum)
                if bn.num_batches_tracked is not None:
                    bn.num_batches_tracked.add_(1)
                    if bn.momentum is None:
                        mom = 1.0 / float(bn.num_batches_tracked.item())
                mean_run = (mean0_d + bias.detach().double()).float()
                bn.running_mean.mul_(1.0 - mom).add_(mean_run.to(bn.running_mean.dtype), alpha=mom)
                bn.running_var.mul_(1.0 - mom).add_(
                    var0_d.float().to(bn.running_var.dtype), alpha=mom
                )
        y = F.batch_norm(
            z0,
            None,
            None,
            bn.weight,
            bn.bias,
            training=True,
            momentum=0.0,
            eps=float(bn.eps),
        )
        if y.dtype != h.dtype:
            y = y.to(h.dtype)

    if bias is not None and bias.requires_grad and grad_en:
        y = _AttachZeroBiasGradFn.apply(y, bias)
    return y


def _run_linear_last_maxk_layer(
    h: Tensor,
    bm: int,
    k_dim: int,
    w_2d: Tensor,
    bias: Tensor | None,
    bn: nn.modules.batchnorm._BatchNorm | None,
    *,
    apply_relu: bool,
    eff_training: bool,
    replay_buf: ChunkReplayBuffer | None,
) -> Tensor:
    c_out, c_in = int(w_2d.shape[0]), int(w_2d.shape[1])
    n_rows_in = int(h.shape[0])
    can_dot = bool(
        h.dtype in (torch.bfloat16, torch.float16)
        and n_rows_in >= 32768
        and 16 <= c_in <= 128
        and c_out >= 16
        and (c_in % 16 == 0)
    )
    grad_en = torch.is_grad_enabled()

    if bn is None or not eff_training:
        w_eff, b_eff = _fold_linear_bn_params(w_2d, bias, bn)
        if not grad_en and can_dot:
            h_c = h.contiguous()
            w_c = w_eff.to(h_c.dtype).contiguous()
            has_b = b_eff is not None
            b_c = b_eff.to(h_c.dtype).contiguous() if has_b else w_c
            out = torch.empty((bm, c_out), device=h_c.device, dtype=h_c.dtype)
            block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
            block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
                h_c.device, block_k, c_in, c_out, elem_bytes=h_c.element_size()
            )
            _fused_linear_relu_maxk_eval_kernel[(bm, triton.cdiv(c_out, block_n))](
                h_c,
                w_c,
                b_c,
                out,
                bm,
                k_dim,
                c_in,
                c_out,
                HAS_BIAS=has_b,
                APPLY_RELU=bool(apply_relu),
                BLOCK_K=block_k,
                BLOCK_N=block_n,
                BLOCK_CI=block_ci,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return out
        z = F.linear(h, w_eff, b_eff)
        return _apply_bn_relu_maxk_triton(
            z, bm, k_dim, None, apply_relu=apply_relu, eff_training=False, replay_buf=replay_buf
        )

    # Training-mode BN (`bn is not None and eff_training`)
    if not grad_en and can_dot:
        # Exact monotonic BN+ReLU+Max identity: zero 4D `z` HBM write or read!
        h_c = h.contiguous()
        w_c = w_2d.to(h_c.dtype).contiguous()
        has_b = bias is not None
        b_c = bias.to(h_c.dtype).contiguous() if has_b else w_c
        zmax = torch.empty((bm, c_out), device=h_c.device, dtype=torch.float32)
        zmin = torch.empty((bm, c_out), device=h_c.device, dtype=torch.float32)
        block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
        block_n, block_ci, num_warps, num_stages = choose_triton_gemm_tile(
            h_c.device, block_k, c_in, c_out, elem_bytes=h_c.element_size()
        )
        g_bm = choose_reduction_grid_blocks(
            h_c.device, bm, min_items_per_cta=4, target_waves=4, max_cap=512
        )
        bm_per_cta = (bm + g_bm - 1) // g_bm
        cnt = torch.empty((g_bm,), device=h_c.device, dtype=torch.float32)
        means = torch.empty((g_bm, c_out), device=h_c.device, dtype=torch.float32)
        m2s = torch.empty((g_bm, c_out), device=h_c.device, dtype=torch.float32)
        _fused_linear_stats_maxmin_record_kernel[(g_bm, triton.cdiv(c_out, block_n))](
            h_c,
            w_c,
            b_c,
            zmax,  # unused when STORE_Z=False
            zmax,
            zmin,
            cnt,
            means,
            m2s,
            bm,
            k_dim,
            c_in,
            c_out,
            bm_per_cta,
            HAS_BIAS=has_b,
            STORE_Z=False,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            BLOCK_CI=block_ci,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        mean, invstd = _finalize_chan_stats_and_update(
            cnt, means, m2s, bm * k_dim, bn, replay_buf=replay_buf
        )
        gamma_f = bn.weight.float()
        beta_f = bn.bias.float()
        scale = gamma_f * invstd
        shift = beta_f - mean * scale
        z_win = torch.where(gamma_f >= 0.0, zmax, zmin)
        y_out = torch.addcmul(shift, z_win, scale)
        if apply_relu:
            y_out = F.relu(y_out)
        return y_out.to(h_c.dtype)

    if grad_en and can_dot:
        if replay_buf is not None and replay_buf.mode == "replay":
            mean, invstd = replay_buf.next_bn_stats()
            return _TritonLinearBNReLUMaxKReplayFn.apply(
                h, bm, k_dim, w_2d, bias, bn.weight, bn.bias, mean, invstd, apply_relu
            )
        if replay_buf is None:
            if (
                k_dim >= 16
                and c_out >= 64
                and (
                    h.dtype in (torch.bfloat16, torch.float16)
                    or torch.backends.cuda.matmul.allow_tf32
                )
            ):
                return _TritonLinearBNReLUMaxKSparseTrainFn.apply(
                    h, bm, k_dim, w_2d, bias, bn.weight, bn.bias, bn, apply_relu
                )
            return _TritonLinearBNReLUMaxKTrainFn.apply(
                h, bm, k_dim, w_2d, bias, bn.weight, bn.bias, bn, apply_relu
            )

    z = F.linear(h, w_2d, bias)
    return _apply_bn_relu_maxk_triton(
        z, bm, k_dim, bn, apply_relu=apply_relu, eff_training=True, replay_buf=replay_buf
    )


def _fold_linear_bn_params(
    w_2d: Tensor,
    bias: Tensor | None,
    bn: nn.modules.batchnorm._BatchNorm | None,
) -> tuple[Tensor, Tensor | None]:
    """Differentiably fold eval-mode BatchNorm (`running_mean/running_var`) into `(w_2d, bias)`."""
    if bn is None:
        return w_2d, bias
    assert bn.running_mean is not None and bn.running_var is not None
    inv_std = torch.rsqrt(bn.running_var.float() + float(bn.eps))
    scale = (bn.weight.float() * inv_std) if bn.weight is not None else inv_std
    w_fold = w_2d.float() * scale.unsqueeze(1)
    if bias is not None:
        b_centered = bias.float() - bn.running_mean.float()
    else:
        b_centered = -bn.running_mean.float()
    b_fold = b_centered * scale + (bn.bias.float() if bn.bias is not None else 0.0)
    return w_fold.to(w_2d.dtype), b_fold.to(w_2d.dtype)


def _apply_bn_relu_triton(
    z_2d: Tensor,
    bn: nn.modules.batchnorm._BatchNorm,
    *,
    replay_buf: ChunkReplayBuffer | None,
    neg_slope: float = 0.0,
    running_mean_offset: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    mean, invstd = _compute_bn_stats_and_update(
        z_2d, bn, replay_buf=replay_buf, running_mean_offset=running_mean_offset
    )
    ns = float(neg_slope)
    has_ns = ns != 0.0
    if not torch.is_grad_enabled():
        n_rows, c_dim = int(z_2d.shape[0]), int(z_2d.shape[1])
        block_c = min(128, triton.next_power_of_2(c_dim))
        if out_dtype is not None and out_dtype != z_2d.dtype:
            y_out = torch.empty((n_rows, c_dim), device=z_2d.device, dtype=out_dtype)
        else:
            # In-place BN+Act in no_grad saves an entire 4D allocation per hidden layer
            y_out = z_2d
        _bn_relu_fwd_kernel[(triton.cdiv(n_rows, 128), triton.cdiv(c_dim, block_c))](
            z_2d,
            y_out,
            mean,
            invstd,
            bn.weight,
            bn.bias,
            n_rows,
            c_dim,
            BLOCK_N=128,
            BLOCK_C=block_c,
            HAS_NEG_SLOPE=has_ns,
            neg_slope=ns,
            num_warps=4,
        )
        return y_out
    y = _TritonBNReLUFn.apply(z_2d, bn.weight, bn.bias, mean, invstd, ns)
    if out_dtype is not None and y.dtype != out_dtype:
        y = y.to(out_dtype)
    return y


def _apply_bn_relu_maxk_triton(
    z_2d: Tensor,
    bm: int,
    k_dim: int,
    bn: nn.modules.batchnorm._BatchNorm | None,
    *,
    apply_relu: bool,
    eff_training: bool,
    replay_buf: ChunkReplayBuffer | None,
) -> Tensor:
    c_dim = int(z_2d.shape[1])
    if bn is not None and eff_training:
        mean, invstd = _compute_bn_stats_and_update(z_2d, bn, replay_buf=replay_buf)
        if not torch.is_grad_enabled():
            out = torch.empty((bm, c_dim), device=z_2d.device, dtype=z_2d.dtype)
            block_k = min(64, triton.next_power_of_2(k_dim))
            block_c = min(64, triton.next_power_of_2(c_dim))
            _bn_relu_maxk_fwd_kernel[(bm, triton.cdiv(c_dim, block_c))](
                z_2d,
                out,
                out,  # unused when SAVE_ARGMAX=False
                mean,
                invstd,
                bn.weight,
                bn.bias,
                bm,
                k_dim,
                c_dim,
                BLOCK_K=block_k,
                BLOCK_C=block_c,
                APPLY_RELU=bool(apply_relu),
                SAVE_ARGMAX=False,
                num_warps=4,
            )
            return out
        return _TritonBNReLUMaxKFn.apply(
            z_2d, bm, k_dim, bn.weight, bn.bias, mean, invstd, apply_relu
        )

    # Eval / non-BN / eff_training=False (BN already folded into Linear weights)
    if not torch.is_grad_enabled():
        out = torch.empty((bm, c_dim), device=z_2d.device, dtype=z_2d.dtype)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c_dim))
        _relu_maxk_fwd_kernel[(bm, triton.cdiv(c_dim, block_c))](
            z_2d,
            out,
            out,  # unused when SAVE_ARGMAX=False
            bm,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=bool(apply_relu),
            SAVE_ARGMAX=False,
            num_warps=4,
        )
        return out
    return _TritonReLUMaxKFn.apply(z_2d, bm, k_dim, apply_relu)


def can_use_triton_pn2(t: Tensor, k_dim: int) -> bool:
    return bool(_HAS_TRITON and can_use_triton(t) and 1 <= int(k_dim) <= 32767)


def triton_gather_group_nhwc(
    xyz: Tensor,
    new_xyz: Tensor,
    features: Tensor | None,
    idx: Tensor,
    *,
    radius: float,
    use_xyz: bool = True,
    normalize_xyz: bool = False,
) -> Tensor:
    """Gather `(xyz[idx] - new_xyz) / r` and optional small non-differentiable `features[idx]` in one Triton kernel."""
    bsz, n_src, _ = xyz.shape
    m_dim, k_dim = int(idx.shape[1]), int(idx.shape[2])
    is_ac = torch.is_autocast_enabled(xyz.device.type)
    out_dt = torch.get_autocast_dtype(xyz.device.type) if is_ac else xyz.dtype
    inv_r = (1.0 / float(radius)) if (normalize_xyz and radius > 0.0) else 1.0

    has_feat = features is not None
    c_feat = int(features.shape[1]) if has_feat else 0
    c_out = (3 if use_xyz else 0) + c_feat

    # Use single-kernel Triton gather when features are absent or small non-differentiable (e.g., SA1 4-D [xyz, lbl])
    if (
        can_use_triton_pn2(xyz, k_dim)
        and c_feat <= 16
        and (not has_feat or not features.requires_grad)
        and not xyz.requires_grad
        and not new_xyz.requires_grad
    ):
        xyz_c = xyz.float().contiguous()
        nxyz_c = new_xyz.float().contiguous()
        idx_c = idx.contiguous()
        feat_t = (
            features.transpose(1, 2).to(out_dt).contiguous()
            if has_feat
            else xyz_c  # dummy non-null pointer
        )
        out = torch.empty((bsz, m_dim, k_dim, c_out), device=xyz.device, dtype=out_dt)
        block_k = min(64, triton.next_power_of_2(k_dim))
        _gather_group_nhwc_kernel[(bsz * m_dim,)](
            xyz_c,
            nxyz_c,
            feat_t,
            idx_c,
            out,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c_feat,
            inv_r,
            HAS_FEAT=has_feat,
            USE_XYZ=bool(use_xyz),
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    # Generic PyTorch NHWC gather (exact FP32 relative coords, cast once to autocast_dtype before cat)
    flat_idx = idx.long().reshape(bsz, m_dim * k_dim)
    if use_xyz:
        gathered_xyz = torch.gather(xyz, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(
            bsz, m_dim, k_dim, 3
        )
        rel_xyz = gathered_xyz - new_xyz.unsqueeze(2)
        if normalize_xyz and radius > 0.0:
            rel_xyz = rel_xyz / float(radius)
        if is_ac and rel_xyz.dtype != out_dt:
            rel_xyz = rel_xyz.to(out_dt)
    else:
        rel_xyz = None

    if features is not None:
        feat_t = features.transpose(1, 2).contiguous()
        gathered_f = torch.gather(feat_t, 1, flat_idx.unsqueeze(-1).expand(-1, -1, c_feat)).view(
            bsz, m_dim, k_dim, c_feat
        )
        if is_ac and gathered_f.dtype != out_dt:
            gathered_f = gathered_f.to(out_dt)
        return (
            torch.cat([rel_xyz, gathered_f], dim=-1)
            if (use_xyz and rel_xyz is not None)
            else gathered_f
        )
    assert rel_xyz is not None
    return rel_xyz


def run_pointnet_mlp_pairs_triton(
    x_nhwc: Tensor,
    pairs: list[tuple[nn.Conv2d, nn.modules.batchnorm._BatchNorm | None]],
    *,
    training: bool,
    apply_last_relu: bool = True,
) -> Tensor:
    """Execute `(Conv2d(1x1) [+ BN2d] + ReLU)* + max(K)` on NHWC `(B, M, K, C)` using fused Triton BN+ReLU+MaxK."""
    bsz, m_dim, k_dim, _ = x_nhwc.shape
    bm = bsz * m_dim
    n_rows = bm * k_dim
    eff_training = bool(training and n_rows >= 4)
    replay_buf = get_active_replay_buffer()

    is_ac = torch.is_autocast_enabled(x_nhwc.device.type)
    comp_dt = torch.get_autocast_dtype(x_nhwc.device.type) if is_ac else x_nhwc.dtype
    h = x_nhwc.reshape(n_rows, -1).contiguous()
    if is_ac and h.dtype != comp_dt:
        h = h.to(comp_dt)

    n_layers = len(pairs)
    if (
        n_layers == 3
        and apply_last_relu
        and eff_training
        and torch.is_grad_enabled()
        and replay_buf is None
        and not h.requires_grad
        and h.dtype in (torch.bfloat16, torch.float16)
        and n_rows >= 32768
        and 16 <= k_dim <= 128
        and 1 <= int(h.shape[1]) <= 16
        and all(bn is not None and bn.weight is not None and bn.bias is not None for _, bn in pairs)
    ):
        (c0, bn0), (c1_mod, bn1), (c2_mod, bn2) = pairs[0], pairs[1], pairs[2]
        w0, w1, w2 = (
            c0.weight.squeeze(-1).squeeze(-1),
            c1_mod.weight.squeeze(-1).squeeze(-1),
            c2_mod.weight.squeeze(-1).squeeze(-1),
        )
        d1, d2, d3 = int(w0.shape[0]), int(w1.shape[0]), int(w2.shape[0])
        if 16 <= d1 <= 128 and 16 <= d2 <= 128 and (d1 % 16 == 0) and (d2 % 16 == 0) and d3 >= 64:
            out = _TritonSASmallInMLP3TrainFn.apply(
                h,
                bm,
                k_dim,
                w0,
                c0.bias,
                bn0.weight,
                bn0.bias,
                bn0,
                w1,
                c1_mod.bias,
                bn1.weight,
                bn1.bias,
                bn1,
                w2,
                c2_mod.bias,
                bn2.weight,
                bn2.bias,
                bn2,
            )
            return out.view(bsz, m_dim, -1).transpose(1, 2).contiguous()

    for idx, (conv, bn) in enumerate(pairs):
        w_2d = conv.weight.squeeze(-1).squeeze(-1)
        bias = conv.bias
        is_last = idx == (n_layers - 1)
        if is_last:
            out = _run_linear_last_maxk_layer(
                h,
                bm,
                k_dim,
                w_2d,
                bias,
                bn,
                apply_relu=apply_last_relu,
                eff_training=eff_training,
                replay_buf=replay_buf,
            )
            return out.view(bsz, m_dim, -1).transpose(1, 2).contiguous()
        h = _run_linear_hidden_layer(
            h,
            w_2d,
            bias,
            bn,
            apply_relu=True,
            eff_training=eff_training,
            replay_buf=replay_buf,
        )
    raise AssertionError("unreachable")


def run_pointnet_sa_grouped_triton(
    xyz: Tensor,
    new_xyz: Tensor,
    features: Tensor | None,
    idx: Tensor,
    pairs: list[tuple[nn.Conv2d, nn.modules.batchnorm._BatchNorm | None]],
    *,
    radius: float,
    use_xyz: bool,
    normalize_xyz: bool,
    training: bool,
) -> Tensor:
    """Execute PointNet++ SA grouping + MLP + max(K) choosing algebraic Layer-0 split whenever faster."""
    bsz, n_src, _ = xyz.shape
    m_dim, k_dim = int(idx.shape[1]), int(idx.shape[2])
    bm = bsz * m_dim
    n_rows = bm * k_dim
    eff_training = bool(training and n_rows >= 4)
    replay_buf = get_active_replay_buffer()

    c_feat = 0 if features is None else int(features.shape[1])
    # Algebraic `W_xyz / W_f` split wins:
    #   - Always in eval/no-BN (`not grad_enabled and not eff_training`: fused GatherSub+ReLU)
    #   - Always when `c_feat >= 32` (SA2/SA3: 16x-32x fewer Layer-0 FLOPs + zero 4D gather buffer!)
    use_split = bool(
        use_xyz
        and len(pairs) >= 1
        and k_dim >= 4
        and (c_feat >= 32 or (not torch.is_grad_enabled() and not eff_training))
    )

    if not use_split:
        grouped_nhwc = triton_gather_group_nhwc(
            xyz,
            new_xyz,
            features,
            idx,
            radius=radius,
            use_xyz=use_xyz,
            normalize_xyz=normalize_xyz,
        )
        return run_pointnet_mlp_pairs_triton(grouped_nhwc, pairs, training=training)

    is_ac = torch.is_autocast_enabled(xyz.device.type)
    comp_dt = torch.get_autocast_dtype(xyz.device.type) if is_ac else xyz.dtype
    inv_r = (1.0 / float(radius)) if (normalize_xyz and radius > 0.0) else 1.0

    # Layer 0 via exact algebraic split: `W_xyz (p_j - p_i)/r + W_f f_j + b = (W_xyz p_j/r + W_f f_j + b) - W_xyz p_i/r`
    conv0, bn0 = pairs[0]
    w0_raw = conv0.weight.squeeze(-1).squeeze(-1)
    b0_raw = conv0.bias
    folded0 = bn0 is not None and not eff_training
    if folded0:
        w0, b0 = _fold_linear_bn_params(w0_raw, b0_raw, bn0)
    else:
        w0, b0 = w0_raw, b0_raw

    w0_xyz = w0[:, :3]
    with torch.autocast(device_type=xyz.device.type, enabled=False):
        w0_xyz_f = w0_xyz.float() * inv_r if inv_r != 1.0 else w0_xyz.float()
        u_xyz = F.linear(xyz.float(), w0_xyz_f)  # (B, N_src, C1)
        v_xyz = F.linear(new_xyz.float(), w0_xyz_f)  # (B, M, C1)
    if features is not None:
        w0_f = w0[:, 3:]
        feat_t = features.transpose(1, 2).contiguous()
        u_feat = F.linear(feat_t, w0_f, b0)
        u = u_xyz.to(u_feat.dtype) + u_feat
        v = v_xyz.to(u_feat.dtype)
    else:
        if b0 is not None:
            u_xyz = u_xyz + b0.float()
        u = u_xyz.to(comp_dt)
        v = v_xyz.to(comp_dt)

    c1 = int(u.shape[2])
    n_layers = len(pairs)
    if n_layers == 1:
        z0 = _TritonGatherSubFn.apply(u, v, idx)
        return (
            _apply_bn_relu_maxk_triton(
                z0,
                bm,
                k_dim,
                None if folded0 else bn0,
                apply_relu=True,
                eff_training=eff_training and not folded0,
                replay_buf=replay_buf,
            )
            .view(bsz, m_dim, -1)
            .transpose(1, 2)
            .contiguous()
        )

    if (
        n_layers == 3
        and eff_training
        and torch.is_grad_enabled()
        and replay_buf is None
        and not folded0
        and u.dtype in (torch.bfloat16, torch.float16)
        and n_rows >= 32768
        and 16 <= k_dim <= 128
        and bn0 is not None
        and bn0.weight is not None
        and bn0.bias is not None
        and pairs[1][1] is not None
        and pairs[1][1].weight is not None
        and pairs[1][1].bias is not None
        and pairs[2][1] is not None
        and pairs[2][1].weight is not None
        and pairs[2][1].bias is not None
    ):
        (c1_mod, bn1), (c2_mod, bn2) = pairs[1], pairs[2]
        w1 = c1_mod.weight.squeeze(-1).squeeze(-1)
        w2 = c2_mod.weight.squeeze(-1).squeeze(-1)
        d2, d3 = int(w1.shape[0]), int(w2.shape[0])
        if 16 <= c1 <= 128 and 16 <= d2 <= 128 and (c1 % 16 == 0) and (d2 % 16 == 0) and d3 >= 64:
            out = _TritonSAGatherSubMLP3TrainFn.apply(
                u,
                v,
                idx,
                bn0.weight,
                bn0.bias,
                bn0,
                w1,
                c1_mod.bias,
                bn1.weight,
                bn1.bias,
                bn1,
                w2,
                c2_mod.bias,
                bn2.weight,
                bn2.bias,
                bn2,
            )
            return out.view(bsz, m_dim, -1).transpose(1, 2).contiguous()

    if not torch.is_grad_enabled() and (folded0 or bn0 is None):
        # Fused GatherSub + ReLU in one single Triton pass for eval/no-BN!
        h = torch.empty((n_rows, c1), device=u.device, dtype=u.dtype)
        block_k = min(64, triton.next_power_of_2(k_dim))
        block_c = min(64, triton.next_power_of_2(c1))
        _gather_sub_fwd_kernel[(bm, triton.cdiv(c1, block_c))](
            u.contiguous(),
            v.contiguous(),
            idx.contiguous(),
            h,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c1,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            APPLY_RELU=True,
            num_warps=4,
        )
    else:
        z0 = _TritonGatherSubFn.apply(u, v, idx)
        if folded0 or bn0 is None:
            h = F.relu(z0)
        else:
            h = _apply_bn_relu_triton(z0, bn0, replay_buf=replay_buf)

    # Remaining layers 1 .. n_layers - 1
    for l_idx in range(1, n_layers):
        conv, bn = pairs[l_idx]
        w_2d = conv.weight.squeeze(-1).squeeze(-1)
        bias = conv.bias
        is_last = l_idx == (n_layers - 1)
        if is_last:
            out = _run_linear_last_maxk_layer(
                h,
                bm,
                k_dim,
                w_2d,
                bias,
                bn,
                apply_relu=True,
                eff_training=eff_training,
                replay_buf=replay_buf,
            )
            return out.view(bsz, m_dim, -1).transpose(1, 2).contiguous()
        h = _run_linear_hidden_layer(
            h,
            w_2d,
            bias,
            bn,
            apply_relu=True,
            eff_training=eff_training,
            replay_buf=replay_buf,
        )
    raise AssertionError("unreachable")


def run_conv1d_bn_mlp_max_triton(
    x_bpc: Tensor,
    layers: Sequence[tuple[nn.Conv1d, nn.modules.batchnorm._BatchNorm | None, bool]],
    *,
    training: bool,
) -> Tensor:
    """Fused NHWC `(B, P, C_in)` 1D PointNet MLP (`(Conv1d(1x1) [+ BN1d] [+ ReLU])* + max(P)` -> `(B, C_out)`)."""
    bsz, p_dim, _ = x_bpc.shape
    n_rows = bsz * p_dim
    eff_training = bool(training and n_rows >= 4)
    replay_buf = get_active_replay_buffer()

    is_ac = torch.is_autocast_enabled(x_bpc.device.type)
    comp_dt = torch.get_autocast_dtype(x_bpc.device.type) if is_ac else x_bpc.dtype
    h = x_bpc.reshape(n_rows, -1).contiguous()
    if is_ac and h.dtype != comp_dt:
        h = h.to(comp_dt)

    n_layers = len(layers)
    for idx, (conv, bn, apply_relu) in enumerate(layers):
        w_2d = conv.weight.squeeze(-1)
        bias = conv.bias
        is_last = idx == (n_layers - 1)
        if is_last:
            return _run_linear_last_maxk_layer(
                h,
                bsz,
                p_dim,
                w_2d,
                bias,
                bn,
                apply_relu=apply_relu,
                eff_training=eff_training,
                replay_buf=replay_buf,
            )
        h = _run_linear_hidden_layer(
            h,
            w_2d,
            bias,
            bn,
            apply_relu=apply_relu,
            eff_training=eff_training,
            replay_buf=replay_buf,
        )
    raise AssertionError("unreachable")


class _TritonGatherAddActMaxKFn(torch.autograd.Function):
    """Zero-4D fused `max_k(act(u[b, idx[b, i, k], c] + v[b, i, c]))` with sparse 1-winner backward."""

    @staticmethod
    def forward(
        ctx,
        u: Tensor,
        v: Tensor,
        idx: Tensor,
        apply_act: bool,
        neg_slope: float,
    ) -> Tensor:
        u_c = u.contiguous()
        v_c = v.contiguous()
        idx_c = idx.contiguous()
        bsz, n_src, c_dim = int(u_c.shape[0]), int(u_c.shape[1]), int(u_c.shape[2])
        m_dim, k_dim = int(idx_c.shape[1]), int(idx_c.shape[2])
        out = torch.empty((bsz, m_dim, c_dim), device=u_c.device, dtype=u_c.dtype)
        argmax = torch.empty((bsz, m_dim, c_dim), device=u_c.device, dtype=torch.int16)
        block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
        block_c = min(64, triton.next_power_of_2(c_dim))
        ns = float(neg_slope)
        _gather_add_act_maxk_kernel[(bsz * m_dim, triton.cdiv(c_dim, block_c))](
            u_c,
            v_c,
            idx_c,
            out,
            argmax,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c_dim,
            ns,
            APPLY_ACT=bool(apply_act),
            HAS_NEG_SLOPE=(ns != 0.0),
            SAVE_ARGMAX=True,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(idx_c, out, argmax)
        ctx.meta = (bsz, n_src, c_dim, u_c.dtype, v_c.dtype, bool(apply_act), ns)
        return out

    @staticmethod
    def backward(ctx, gout: Tensor):
        idx_c, out, argmax = ctx.saved_tensors
        bsz, n_src, c_dim, u_dt, v_dt, apply_act, ns = ctx.meta
        gout_f = gout.float()
        if apply_act:
            dy_win = torch.where(out > 0, gout_f, gout_f * ns if ns != 0.0 else 0.0)
        else:
            dy_win = gout_f
        win_j = torch.gather(idx_c.long(), 2, argmax.long())
        du = torch.zeros((bsz, n_src, c_dim), device=gout.device, dtype=torch.float32)
        du.scatter_add_(1, win_j, dy_win)
        return du.to(u_dt), dy_win.to(v_dt), None, None, None


class _TritonGatherAddBNActMaxKFn(torch.autograd.Function):
    """Zero-4D fused `max_k(act(BN(u[b, idx[b, i, k], c] + v[b, i, c])))` supporting `G` exact BN chunks."""

    @staticmethod
    def forward(
        ctx,
        u: Tensor,
        v: Tensor,
        idx: Tensor,
        gamma: Tensor,
        beta: Tensor,
        bn: nn.modules.batchnorm._BatchNorm,
        apply_act: bool,
        neg_slope: float,
        num_chunks: int,
        replay_buf: ChunkReplayBuffer | None,
    ) -> Tensor:
        u_c = u.contiguous()
        v_c = v.contiguous()
        idx_c = idx.contiguous()
        bsz, n_src, c_dim = int(u_c.shape[0]), int(u_c.shape[1]), int(u_c.shape[2])
        m_dim, k_dim = int(idx_c.shape[1]), int(idx_c.shape[2])
        g_chunks = int(num_chunks)
        assert bsz % g_chunks == 0
        b_per = bsz // g_chunks
        bm_chunk = b_per * m_dim
        block_k = max(16, min(32, triton.next_power_of_2(k_dim)))
        single_k = k_dim <= block_k
        block_c = min(64, triton.next_power_of_2(c_dim))
        g_p = choose_reduction_grid_blocks(
            u_c.device,
            bm_chunk,
            min_items_per_cta=16,
            target_waves=6,
            max_cap=1024,
            divisor=g_chunks,
        )
        bm_per_cta = (bm_chunk + g_p - 1) // g_p

        z_win = torch.empty((bsz, m_dim, c_dim), device=u_c.device, dtype=torch.float32)
        k_win = torch.empty((bsz, m_dim, c_dim), device=u_c.device, dtype=torch.int16)
        cnt = torch.empty((g_chunks, g_p), device=u_c.device, dtype=torch.float32)
        means = torch.empty((g_chunks, g_p, c_dim), device=u_c.device, dtype=torch.float32)
        m2s = torch.empty((g_chunks, g_p, c_dim), device=u_c.device, dtype=torch.float32)

        _gather_add_stats_maxmin_kernel[(g_p, triton.cdiv(c_dim, block_c), g_chunks)](
            u_c,
            v_c,
            idx_c,
            gamma,
            z_win,
            k_win,
            cnt,
            means,
            m2s,
            b_per,
            n_src,
            m_dim,
            k_dim,
            c_dim,
            bm_per_cta,
            SAVE_ARGMAX=True,
            SINGLE_K_TILE=single_k,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            num_warps=4,
        )
        if replay_buf is not None and replay_buf.mode == "replay":
            mean_gc, invstd_gc = replay_buf.next_bn_stats()
        else:
            mean_gc, invstd_gc = _finalize_chan_stats_and_update_grouped(
                cnt, means, m2s, bm_chunk * k_dim, bn, num_chunks=g_chunks, replay_buf=replay_buf
            )

        gamma_f = gamma.float().unsqueeze(0)  # (1, C)
        beta_f = beta.float().unsqueeze(0)  # (1, C)
        pre = (
            (z_win.view(g_chunks, b_per, m_dim, c_dim) - mean_gc[:, None, None, :])
            * invstd_gc[:, None, None, :]
            * gamma_f[:, None, None, :]
            + beta_f[:, None, None, :]
        ).view(bsz, m_dim, c_dim)
        ns = float(neg_slope)
        y_f = (F.leaky_relu(pre, ns) if ns != 0.0 else F.relu(pre)) if apply_act else pre
        out = y_f.to(u_c.dtype)

        ctx.save_for_backward(u_c, v_c, idx_c, z_win, out, k_win, mean_gc, invstd_gc, gamma)
        ctx.meta = (bsz, n_src, m_dim, k_dim, c_dim, g_chunks, bool(apply_act), ns)
        return out

    @staticmethod
    def backward(ctx, gout: Tensor):
        u_c, v_c, idx_c, z_win, out, k_win, mean_gc, invstd_gc, gamma = ctx.saved_tensors
        bsz, n_src, m_dim, k_dim, c_dim, g_chunks, apply_act, ns = ctx.meta
        b_per = bsz // g_chunks
        gout_c = gout.contiguous()
        gout_f = gout_c.float()
        if apply_act:
            dy_win = torch.where(out > 0, gout_f, gout_f * ns if ns != 0.0 else 0.0)
        else:
            dy_win = gout_f

        dy_win_g = dy_win.view(g_chunks, b_per, m_dim, c_dim)
        xhat_win_g = (
            z_win.view(g_chunks, b_per, m_dim, c_dim) - mean_gc[:, None, None, :]
        ) * invstd_gc[:, None, None, :]
        sum_dy_gc = dy_win_g.sum(dim=(1, 2))  # (G, C)
        sum_dyx_gc = (dy_win_g * xhat_win_g).sum(dim=(1, 2))  # (G, C)

        inv_n = 1.0 / float(b_per * m_dim * k_dim)
        g_iv_gc = (gamma.float().unsqueeze(0) * invstd_gc).contiguous()  # (G, C)
        s_dy_bar = sum_dy_gc * inv_n
        s_dyx_bar = sum_dyx_gc * inv_n
        a_gc = (g_iv_gc * invstd_gc * s_dyx_bar).contiguous()  # (G, C)
        b_const_gc = (g_iv_gc * (s_dy_bar - mean_gc * invstd_gc * s_dyx_bar)).contiguous()  # (G, C)

        if bsz * m_dim * n_src <= 16_000_000:
            # Fused zero-scatter_add adj+deg + native-dtype TensorCore bmm + fused Triton du/dv!
            adj_f = torch.zeros((bsz, m_dim, n_src), device=u_c.device, dtype=torch.float32)
            deg_2d = torch.zeros((bsz, n_src), device=u_c.device, dtype=torch.float32)
            bk_adj = max(16, triton.next_power_of_2(k_dim))
            _dgcnn_build_adj_deg_kernel[(bsz * m_dim,)](
                idx_c, adj_f, deg_2d, bsz, m_dim, n_src, k_dim, BLOCK_K=bk_adj, num_warps=2
            )
            adj_dt = adj_f.to(u_c.dtype) if u_c.dtype != torch.float32 else adj_f
            u_sum = torch.bmm(adj_dt, u_c).contiguous()
            v_sum = torch.bmm(adj_dt.transpose(1, 2), v_c).contiguous()

            block_c = min(64, triton.next_power_of_2(c_dim))
            grid_c = triton.cdiv(c_dim, block_c)
            du_f = torch.empty((bsz, n_src, c_dim), device=u_c.device, dtype=torch.float32)
            _dgcnn_bwd_du_init_kernel[(bsz * n_src, grid_c)](
                u_c,
                v_sum,
                deg_2d,
                a_gc,
                b_const_gc,
                du_f,
                b_per,
                n_src,
                c_dim,
                BLOCK_C=block_c,
                num_warps=4,
            )
            dv = torch.empty_like(v_c)
            _dgcnn_bwd_dv_and_scatter_du_kernel[(bsz * m_dim, grid_c)](
                gout_c,
                out,
                v_c,
                u_sum,
                idx_c,
                k_win,
                g_iv_gc,
                a_gc,
                b_const_gc,
                dv,
                du_f,
                b_per,
                n_src,
                m_dim,
                k_dim,
                c_dim,
                ns,
                APPLY_ACT=bool(apply_act),
                HAS_NS=(ns != 0.0),
                BLOCK_C=block_c,
                num_warps=4,
            )
            return (
                du_f.to(u_c.dtype),
                dv,
                None,
                sum_dyx_gc.sum(dim=0).to(gamma.dtype),
                sum_dy_gc.sum(dim=0).to(gamma.dtype),
                None,
                None,
                None,
                None,
                None,
            )

        u_f = u_c.float()
        v_f = v_c.float()
        idx_l = idx_c.long()
        deg_2d = torch.zeros((bsz, n_src), device=u_c.device, dtype=torch.float32)
        flat_idx = idx_l.reshape(bsz, m_dim * k_dim)
        deg_2d.scatter_add_(1, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
        deg = deg_2d.view(g_chunks, b_per, n_src, 1)
        block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
        block_c = min(64, triton.next_power_of_2(c_dim))
        u_sum_flat = torch.empty((bsz, m_dim, c_dim), device=u_c.device, dtype=torch.float32)
        _gather_sum_kernel[(bsz * m_dim, triton.cdiv(c_dim, block_c))](
            u_c,
            idx_c,
            u_sum_flat,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            num_warps=4,
        )
        u_sum = u_sum_flat.view(g_chunks, b_per, m_dim, c_dim)
        v_sum_flat = torch.zeros((bsz, n_src, c_dim), device=u_c.device, dtype=torch.float32)
        _scatter_add_v_kernel[(bsz * m_dim, triton.cdiv(c_dim, block_c))](
            v_c,
            idx_c,
            v_sum_flat,
            bsz,
            n_src,
            m_dim,
            k_dim,
            c_dim,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            num_warps=4,
        )
        v_sum = v_sum_flat.view(g_chunks, b_per, n_src, c_dim)

        g_iv_4 = g_iv_gc[:, None, None, :]
        a_4 = a_gc[:, None, None, :]
        b_4 = b_const_gc[:, None, None, :]
        g_dy = g_iv_4 * dy_win_g
        dv = (
            g_dy
            - (float(k_dim) * b_4)
            - (float(k_dim) * a_4) * v_f.view(g_chunks, b_per, m_dim, c_dim)
            - a_4 * u_sum
        ).view(bsz, m_dim, c_dim)
        du = (-deg * (a_4 * u_f.view(g_chunks, b_per, n_src, c_dim) + b_4) - a_4 * v_sum).view(
            bsz, n_src, c_dim
        )
        win_j = torch.gather(idx_l, 2, k_win.long())
        du.scatter_add_(1, win_j, g_dy.view(bsz, m_dim, c_dim))
        return (
            du.to(u_c.dtype),
            dv.to(v_c.dtype),
            None,
            sum_dyx_gc.sum(dim=0).to(gamma.dtype),
            sum_dy_gc.sum(dim=0).to(gamma.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def run_dgcnn_edge_conv_bnc_triton(
    x_bnc: Tensor,
    idx: Tensor,
    conv2d: nn.Conv2d,
    bn2d: nn.modules.batchnorm._BatchNorm | None,
    *,
    neg_slope: float = 0.2,
    apply_act: bool = True,
    num_bn_chunks: int = 1,
    training: bool,
    fp32_proj: bool = False,
) -> Tensor:
    """Zero-4D fused DGCNN EdgeConv on `(B, N, C)` using algebraic `W_diff / W_self` split + Triton BN/Act/MaxK."""
    bsz, n_pts, ci = x_bnc.shape
    m_dim, k_dim = int(idx.shape[1]), int(idx.shape[2])
    g_chunks = int(num_bn_chunks)
    assert g_chunks >= 1 and bsz % g_chunks == 0
    b_per = bsz // g_chunks
    eff_training = bool(
        training
        and bn2d is not None
        and bn2d.weight is not None
        and bn2d.bias is not None
        and (b_per * m_dim * k_dim) >= 4
    )
    replay_buf = get_active_replay_buffer()

    w_2d = conv2d.weight.squeeze(-1).squeeze(-1)  # (C_out, 2 * C_in)
    c_out_w = int(w_2d.shape[0])
    bias = conv2d.bias
    ns = float(neg_slope)
    is_ac = torch.is_autocast_enabled(x_bnc.device.type)
    out_dtype = torch.get_autocast_dtype(x_bnc.device.type) if is_ac else x_bnc.dtype
    # Compute `u, v` projections in FP32 for first/narrow layers (`c_out <= 64`) to prevent BF16 `u[j] + v[i]` cancellation.
    use_fp32_proj = bool(fp32_proj or c_out_w <= 64)

    if bn2d is None or not eff_training:
        w_eff, b_eff = _fold_linear_bn_params(w_2d, bias, bn2d)
        w_diff = w_eff[:, :ci]
        w_self = w_eff[:, ci:]
        if use_fp32_proj:
            with torch.autocast(device_type=x_bnc.device.type, enabled=False):
                xf = x_bnc.float()
                w_diff_f = w_diff.float()
                w_self_f = w_self.float()
                b_eff_f = b_eff.float() if b_eff is not None else None
                u = F.linear(xf, w_diff_f)
                v = F.linear(xf, w_self_f - w_diff_f, b_eff_f)
        else:
            u = F.linear(x_bnc, w_diff)
            v = F.linear(x_bnc, w_self - w_diff, b_eff)
        if not torch.is_grad_enabled():
            u_c = u.contiguous()
            v_c = v.contiguous()
            idx_c = idx.contiguous()
            c_out = int(u_c.shape[2])
            out = torch.empty((bsz, m_dim, c_out), device=u_c.device, dtype=out_dtype)
            block_k = max(16, min(64, triton.next_power_of_2(k_dim)))
            block_c = min(64, triton.next_power_of_2(c_out))
            _gather_add_act_maxk_kernel[(bsz * m_dim, triton.cdiv(c_out, block_c))](
                u_c,
                v_c,
                idx_c,
                out,
                out,  # unused when SAVE_ARGMAX=False
                bsz,
                n_pts,
                m_dim,
                k_dim,
                c_out,
                ns,
                APPLY_ACT=bool(apply_act),
                HAS_NEG_SLOPE=(ns != 0.0),
                SAVE_ARGMAX=False,
                BLOCK_K=block_k,
                BLOCK_C=block_c,
                num_warps=4,
            )
            return out
        out = _TritonGatherAddActMaxKFn.apply(u, v, idx, bool(apply_act), ns)
        return out.to(out_dtype) if out.dtype != out_dtype else out

    w_diff = w_2d[:, :ci]
    w_self = w_2d[:, ci:]
    if use_fp32_proj:
        with torch.autocast(device_type=x_bnc.device.type, enabled=False):
            xf = x_bnc.float()
            w_diff_f = w_diff.float()
            w_self_f = w_self.float()
            bias_f = bias.float() if bias is not None else None
            u = F.linear(xf, w_diff_f)
            v = F.linear(xf, w_self_f - w_diff_f, bias_f)
    else:
        u = F.linear(x_bnc, w_diff)
        v = F.linear(x_bnc, w_self - w_diff, bias)

    if not torch.is_grad_enabled():
        u_c = u.contiguous()
        v_c = v.contiguous()
        idx_c = idx.contiguous()
        c_out = int(u_c.shape[2])
        bm_chunk = b_per * m_dim
        block_k = max(16, min(32, triton.next_power_of_2(k_dim)))
        single_k = k_dim <= block_k
        block_c = min(64, triton.next_power_of_2(c_out))
        g_p = choose_reduction_grid_blocks(
            u_c.device,
            bm_chunk,
            min_items_per_cta=16,
            target_waves=6,
            max_cap=1024,
            divisor=g_chunks,
        )
        bm_per_cta = (bm_chunk + g_p - 1) // g_p
        z_win = torch.empty((bsz, m_dim, c_out), device=u_c.device, dtype=torch.float32)
        cnt = torch.empty((g_chunks, g_p), device=u_c.device, dtype=torch.float32)
        means = torch.empty((g_chunks, g_p, c_out), device=u_c.device, dtype=torch.float32)
        m2s = torch.empty((g_chunks, g_p, c_out), device=u_c.device, dtype=torch.float32)
        _gather_add_stats_maxmin_kernel[(g_p, triton.cdiv(c_out, block_c), g_chunks)](
            u_c,
            v_c,
            idx_c,
            bn2d.weight,
            z_win,
            z_win,  # unused when SAVE_ARGMAX=False
            cnt,
            means,
            m2s,
            b_per,
            n_pts,
            m_dim,
            k_dim,
            c_out,
            bm_per_cta,
            SAVE_ARGMAX=False,
            SINGLE_K_TILE=single_k,
            BLOCK_K=block_k,
            BLOCK_C=block_c,
            num_warps=4,
        )
        mean_gc, invstd_gc = _finalize_chan_stats_and_update_grouped(
            cnt, means, m2s, bm_chunk * k_dim, bn2d, num_chunks=g_chunks, replay_buf=replay_buf
        )
        gamma_f = bn2d.weight.float().unsqueeze(0)
        beta_f = bn2d.bias.float().unsqueeze(0)
        pre = (
            (z_win.view(g_chunks, b_per, m_dim, c_out) - mean_gc[:, None, None, :])
            * invstd_gc[:, None, None, :]
            * gamma_f[:, None, None, :]
            + beta_f[:, None, None, :]
        ).view(bsz, m_dim, c_out)
        y_f = (F.leaky_relu(pre, ns) if ns != 0.0 else F.relu(pre)) if apply_act else pre
        return y_f.to(out_dtype)

    out = _TritonGatherAddBNActMaxKFn.apply(
        u, v, idx, bn2d.weight, bn2d.bias, bn2d, bool(apply_act), ns, g_chunks, replay_buf
    )
    return out.to(out_dtype) if out.dtype != out_dtype else out


def run_conv1d_bn_lrelu_max_mean_triton(
    x_bnc: Tensor,
    conv1d: nn.Conv1d,
    bn1d: nn.modules.batchnorm._BatchNorm | None,
    *,
    neg_slope: float = 0.2,
    num_bn_chunks: int = 1,
    training: bool,
) -> Tensor:
    """Fused NHWC `(B, N, C_in)` `Conv1d(1x1) + BN1d + LeakyReLU + cat([max, mean])` with `G` exact BN chunks."""
    bsz, n_pts, _ = x_bnc.shape
    g_chunks = int(num_bn_chunks)
    assert g_chunks >= 1 and bsz % g_chunks == 0
    b_per = bsz // g_chunks
    n_rows_per = b_per * n_pts
    n_rows = bsz * n_pts
    eff_training = bool(
        training
        and bn1d is not None
        and bn1d.weight is not None
        and bn1d.bias is not None
        and n_rows_per >= 4
    )
    replay_buf = get_active_replay_buffer()
    w_2d = conv1d.weight.squeeze(-1)
    bias = conv1d.bias
    ns = float(neg_slope)

    if bn1d is None or not eff_training:
        w_eff, b_eff = _fold_linear_bn_params(w_2d, bias, bn1d)
        z = F.linear(x_bnc, w_eff, b_eff)
        if not torch.is_grad_enabled():
            h = F.leaky_relu_(z, ns) if ns != 0.0 else F.relu_(z)
        else:
            h = F.leaky_relu(z, ns) if ns != 0.0 else F.relu(z)
        return torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=1)

    z = F.linear(x_bnc.reshape(n_rows, -1), w_2d, bias)
    if g_chunks == 1:
        h = _apply_bn_relu_triton(z, bn1d, replay_buf=replay_buf, neg_slope=ns).view(bsz, n_pts, -1)
    else:
        mean_gc, invstd_gc = _compute_bn_stats_and_update_grouped(
            z, bn1d, num_chunks=g_chunks, replay_buf=replay_buf
        )
        if not torch.is_grad_enabled():
            c_dim = int(z.shape[1])
            block_c = min(128, triton.next_power_of_2(c_dim))
            _bn_relu_fwd_kernel[
                (triton.cdiv(n_rows_per, 128), triton.cdiv(c_dim, block_c), g_chunks)
            ](
                z,
                z,
                mean_gc,
                invstd_gc,
                bn1d.weight,
                bn1d.bias,
                n_rows_per,
                c_dim,
                BLOCK_N=128,
                BLOCK_C=block_c,
                HAS_NEG_SLOPE=(ns != 0.0),
                neg_slope=ns,
                num_warps=4,
            )
            h = z.view(bsz, n_pts, -1)
        else:
            h = _TritonBNReLUGroupedFn.apply(
                z, bn1d.weight, bn1d.bias, mean_gc, invstd_gc, g_chunks, ns
            ).view(bsz, n_pts, -1)
    return torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=1)


def run_linear_bn_act_grouped(
    x: Tensor,
    linear: nn.Linear,
    bn1d: nn.modules.batchnorm._BatchNorm,
    *,
    neg_slope: float = 0.0,
    num_bn_chunks: int = 1,
    training: bool,
) -> Tensor:
    """Exact `Linear + BN1d + (Leaky)ReLU` executing `num_bn_chunks` independent BN batches in 1 launch."""
    g_chunks = int(num_bn_chunks)
    bsz = int(x.shape[0])
    assert g_chunks >= 1 and bsz % g_chunks == 0
    b_per = bsz // g_chunks
    ns = float(neg_slope)
    if g_chunks == 1:
        z = bn1d(linear(x))
        return F.leaky_relu(z, ns) if ns != 0.0 else F.relu(z)
    if not training or b_per < 2:
        w_eff, b_eff = _fold_linear_bn_params(linear.weight, linear.bias, bn1d)
        z = F.linear(x, w_eff, b_eff)
        return F.leaky_relu(z, ns) if ns != 0.0 else F.relu(z)

    z = linear(x)  # (G * b_per, C)
    c_dim = int(z.shape[1])
    zg = z.float().view(g_chunks, b_per, c_dim)
    mean_gc = zg.mean(dim=1)  # (G, C)
    diff = zg - mean_gc.unsqueeze(1)
    m2 = (diff * diff).sum(dim=1)  # (G, C)
    invstd_gc = torch.rsqrt(m2 / float(b_per) + float(bn1d.eps))
    var_unbiased = m2 / float(max(b_per - 1, 1))
    _update_bn_running_stats_grouped(mean_gc.detach(), var_unbiased.detach(), bn1d)

    y = diff * invstd_gc.unsqueeze(1)
    if bn1d.weight is not None:
        y = y * bn1d.weight.float().view(1, 1, c_dim)
    if bn1d.bias is not None:
        y = y + bn1d.bias.float().view(1, 1, c_dim)
    y = y.view(bsz, c_dim).to(z.dtype)
    return F.leaky_relu(y, ns) if ns != 0.0 else F.relu(y)
    raise AssertionError("unreachable")
