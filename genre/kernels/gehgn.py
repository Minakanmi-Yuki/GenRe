"""Portable Triton CUDA kernels and adaptive chunking helpers for GE-HGN.

All kernels auto-JIT at runtime to any NVIDIA CUDA architecture (SM75-SM120)
and transparently return `None` / fall back to pure-PyTorch implementations on
CPU, ROCm, when Triton is absent, or when `GENRE_DISABLE_TRITON=1` is set.

Precision guarantees:
  - Intra-crop Euclidean kNN and opposite-side coaxial neighbor search always
    execute strictly in FP32 with bit-exact PyTorch `cdist` summation order
    and deterministic smallest-slot tie-breaking (`(d_bits << 32) | slot`).
  - `_LocalGraphLayer` message aggregation and `_JawReadout` segmented online
    softmax compute internal reductions in FP32 while preserving caller tensor
    dtypes and exact autograd gradients (including max-tie gradient division).
"""

from __future__ import annotations

import torch
from torch import Tensor

from genre.kernels.geom import can_use_triton
from genre.kernels.runtime import choose_reduction_grid_blocks, get_cuda_device_caps

try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra.cuda import libdevice as _tl_libdevice
    except ImportError:
        _tl_libdevice = None  # type: ignore[assignment]
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _tl_libdevice = None  # type: ignore[assignment]

__all__ = [
    "can_use_gehgn_triton",
    "resolve_gehgn_chunk_size",
    "resolve_teacher_chunk_size",
    "gehgn_neighbors_cuda",
    "gehgn_geometry_features_cuda",
    "fused_local_graph_aggr",
    "fused_local_graph_stack",
    "fused_jaw_packed_attention",
    "fused_segment_masked_mean",
    "fused_layernorm_gelu",
    "fused_linear_ln_gelu",
    "fused_part_interaction_attn4",
    "fused_detector_balanced_means_batch",
    "gehgn_dense_geometry_infer_cuda",
    "gehgn_point_encoder_infer_cuda",
    "gehgn_local_mp_infer_cuda",
    "gehgn_antipodal_infer_cuda",
    "gehgn_jaw_readout_infer_cuda",
]

_INF_KEY_I64: int = (0x7F800000 << 32) | 0x7FFFFFFF


def can_use_gehgn_triton(tensor: Tensor) -> bool:
    """Return True iff GE-HGN Triton CUDA kernels are available for `tensor`."""
    return can_use_triton(tensor)


def resolve_gehgn_chunk_size(
    device: str | torch.device,
    base_batch_size: int,
    *,
    training: bool,
    explicit_small: bool = False,
) -> int:
    """Portable VRAM-adaptive candidate chunk size for GE-HGN training and inference.

    Respects explicit small user locks (`explicit_small=True`, e.g. `< 256`) and
    automatically scales chunk size from `get_cuda_device_caps(device)` across
    8 GiB - 80+ GiB GPUs without hardcoding device names.
    """
    base = max(1, int(base_batch_size))
    if explicit_small:
        return base
    dev = torch.device(device)
    if dev.type != "cuda":
        return base
    caps = get_cuda_device_caps(dev)
    if caps is None:
        return base
    vram_gib = float(caps.total_memory) / float(1024**3)
    if training:
        if vram_gib >= 14.5:
            target = 2048
        elif vram_gib >= 8.0:
            target = 1024
        else:
            target = 512
    elif vram_gib >= 20.0:
        target = 8192
    elif vram_gib >= 8.0:
        target = 4096
    else:
        target = 2048
    return max(base, target)


def resolve_teacher_chunk_size(
    device: str | torch.device,
    base_batch_size: int,
    *,
    explicit_small: bool = False,
) -> int:
    """Portable VRAM-adaptive candidate chunk size for Amodal CAD Teacher."""
    return resolve_gehgn_chunk_size(
        device,
        base_batch_size,
        training=True,
        explicit_small=explicit_small,
    )


if triton is not None:
    _INF_KEY_TL = tl.constexpr((0x7F800000 << 32) | 0x7FFFFFFF)

    # -----------------------------------------------------------------------
    # 1. Exact FP32 Distance Helpers & SRAM-Fused kNN + Antipodal Kernel
    # -----------------------------------------------------------------------

    @triton.jit
    def _sqdist_3d_cdist_order(dx, dy, dz):
        """Exact IEEE-754 `((dx*dx) + (dz*dz)) + (dy*dy)` matching PyTorch CUDA `cdist` bit-for-bit."""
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
    def _sqdist_2d_cdist_order(dx, dz):
        """Exact IEEE-754 `(dx*dx) + (dz*dz)` without FMA matching PyTorch CUDA 2D `cdist` bit-for-bit."""
        return tl.inline_asm_elementwise(
            asm=(
                "{"
                ".reg .f32 %t0, %t1;"
                "mul.rn.f32 %t0, $1, $1;"
                "mul.rn.f32 %t1, $2, $2;"
                "add.rn.f32 $0, %t0, %t1;"
                "}"
            ),
            constraints="=f,f,f",
            args=[dx, dz],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _gehgn_neighbors_kernel(
        xyz_ptr,
        mask_ptr,
        inner_ptr,
        packed_ptr,
        knn_idx_ptr,
        knn_dist_ptr,
        opp_idx_ptr,
        opp_valid_ptr,
        opp_dist_ptr,
        P,
        antipodal_cutoff,
        KNN_K: tl.constexpr,
        K_OPP: tl.constexpr,
        USE_ANTIPODAL: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """Fused SRAM FP32 intra-crop kNN + opposite-side coaxial neighbor search.

        Grid: `(B, cdiv(P, BLOCK_I))`.
        Each CTA handles `BLOCK_I` query points in candidate `b` against all `P <= 256`
        candidate points without materializing any `(B, P, P)` distance matrix in HBM.
        """
        b = tl.program_id(0)
        pid_i = tl.program_id(1)

        i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        in_i = i < P
        base_m = b * P
        valid_i = in_i & (tl.load(mask_ptr + base_m + i, mask=in_i, other=0) != 0)
        if tl.max(valid_i.to(tl.int32), axis=0) == 0:
            return

        self_packed = tl.load(packed_ptr + base_m + i, mask=valid_i, other=0).to(tl.int64)

        j = tl.arange(0, BLOCK_J)
        in_j = j < P
        valid_j = in_j & (tl.load(mask_ptr + base_m + j, mask=in_j, other=0) != 0)

        base_xyz = b * P * 3
        xi = tl.load(xyz_ptr + base_xyz + i * 3 + 0, mask=valid_i, other=0.0).to(tl.float32)
        yi = tl.load(xyz_ptr + base_xyz + i * 3 + 1, mask=valid_i, other=0.0).to(tl.float32)
        zi = tl.load(xyz_ptr + base_xyz + i * 3 + 2, mask=valid_i, other=0.0).to(tl.float32)

        xj = tl.load(xyz_ptr + base_xyz + j * 3 + 0, mask=valid_j, other=0.0).to(tl.float32)
        yj = tl.load(xyz_ptr + base_xyz + j * 3 + 1, mask=valid_j, other=0.0).to(tl.float32)
        zj = tl.load(xyz_ptr + base_xyz + j * 3 + 2, mask=valid_j, other=0.0).to(tl.float32)

        # --- Pass 1: 3D Euclidean kNN (`KNN_K`, self excluded, deterministic smallest-slot tie-break) ---
        if KNN_K > 0:
            dx = xi[:, None] - xj[None, :]
            dy = yi[:, None] - yj[None, :]
            dz = zi[:, None] - zj[None, :]
            dist = tl.sqrt_rn(_sqdist_3d_cdist_order(dx, dy, dz)) + 0.0
            d_bits = dist.to(tl.int32, bitcast=True).to(tl.int64)
            knn_ok = valid_i[:, None] & valid_j[None, :] & (i[:, None] != j[None, :])
            keys = tl.where(knn_ok, (d_bits << 32) | j[None, :].to(tl.int64), _INF_KEY_TL)

            for r in tl.static_range(KNN_K):
                mn = tl.min(keys, axis=1)
                keys = tl.where(keys == mn[:, None], _INF_KEY_TL, keys)
                hit = mn != _INF_KEY_TL
                d_out = tl.where(
                    hit, (mn >> 32).to(tl.int32).to(tl.float32, bitcast=True), float("inf")
                )
                j_local = (mn & 0x7FFFFFFF).to(tl.int32)
                p_j = tl.load(packed_ptr + base_m + j_local, mask=valid_i & hit, other=0).to(
                    tl.int64
                )
                idx_out = tl.where(hit, p_j, self_packed)
                out_off = self_packed * KNN_K + r
                tl.store(knn_idx_ptr + out_off, idx_out, mask=valid_i)
                tl.store(knn_dist_ptr + out_off, d_out, mask=valid_i)

        # --- Pass 2: Opposite-side coaxial inner contacts (`K_OPP`, `y_i * y_j < 0`, `coax <= cutoff`) ---
        if USE_ANTIPODAL and K_OPP > 0:
            inner_i = valid_i & (tl.load(inner_ptr + base_m + i, mask=valid_i, other=0) != 0)
            if tl.max(inner_i.to(tl.int32), axis=0) == 0:
                inf_vec = tl.full((BLOCK_I,), float("inf"), dtype=tl.float32)
                zero_u8 = tl.zeros((BLOCK_I,), dtype=tl.uint8)
                for r in tl.static_range(K_OPP):
                    out_off = self_packed * K_OPP + r
                    tl.store(opp_idx_ptr + out_off, self_packed, mask=valid_i)
                    tl.store(opp_valid_ptr + out_off, zero_u8, mask=valid_i)
                    tl.store(opp_dist_ptr + out_off, inf_vec, mask=valid_i)
            else:
                inner_j = valid_j & (tl.load(inner_ptr + base_m + j, mask=valid_j, other=0) != 0)
                dx2 = xi[:, None] - xj[None, :]
                dz2 = zi[:, None] - zj[None, :]
                coax = tl.sqrt_rn(_sqdist_2d_cdist_order(dx2, dz2)) + 0.0
                c_bits = coax.to(tl.int32, bitcast=True).to(tl.int64)
                opp_ok = (
                    inner_i[:, None]
                    & inner_j[None, :]
                    & ((yi[:, None] * yj[None, :]) < 0.0)
                    & (coax <= antipodal_cutoff)
                )
                okeys = tl.where(opp_ok, (c_bits << 32) | j[None, :].to(tl.int64), _INF_KEY_TL)

                for r in tl.static_range(K_OPP):
                    mn = tl.min(okeys, axis=1)
                    okeys = tl.where(okeys == mn[:, None], _INF_KEY_TL, okeys)
                    hit = mn != _INF_KEY_TL
                    d_out = tl.where(
                        hit, (mn >> 32).to(tl.int32).to(tl.float32, bitcast=True), float("inf")
                    )
                    j_local = (mn & 0x7FFFFFFF).to(tl.int32)
                    p_j = tl.load(packed_ptr + base_m + j_local, mask=valid_i & hit, other=0).to(
                        tl.int64
                    )
                    idx_out = tl.where(hit, p_j, self_packed)
                    out_off = self_packed * K_OPP + r
                    tl.store(opp_idx_ptr + out_off, idx_out, mask=valid_i)
                    tl.store(opp_valid_ptr + out_off, hit.to(tl.uint8), mask=valid_i)
                    tl.store(opp_dist_ptr + out_off, d_out, mask=valid_i)

    # -----------------------------------------------------------------------
    # 2. Fused `_LocalGraphLayer` Mean + Max Gated Aggregation (Fwd & Bwd)
    # -----------------------------------------------------------------------

    @triton.jit
    def _local_graph_aggr_fwd_kernel(
        source_ptr,
        neighbor_ptr,
        val_ptr,
        edges_ptr,
        edge_bias_ptr,
        indices_ptr,
        valid_or_eid_ptr,
        missing_mean_ptr,
        out_mean_ptr,
        out_max_ptr,
        out_win_mask_ptr,
        W: tl.constexpr,
        K: tl.constexpr,
        BLOCK_W: tl.constexpr,
        IS_COMPACT: tl.constexpr,
        HAS_MISSING: tl.constexpr,
        SAVE_WIN_MASK: tl.constexpr,
        WIN_MASK_U8: tl.constexpr,
    ):
        """Fused gated Mean+Max aggregation over `K` neighbors without materializing `(N, K, W)`.

        Grid: `(N, cdiv(W, BLOCK_W))`.
        Using 1 node per CTA makes edge validity uniform across the entire warp,
        skipping invalid-edge HBM loads completely with zero warp divergence.
        """
        row = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        cm = c < W

        src_i = tl.load(source_ptr + row * W + c, mask=cm, other=0.0).to(tl.float32)
        sum_m = tl.zeros((BLOCK_W,), dtype=tl.float32)
        max_m = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        win_mask = tl.zeros((BLOCK_W,), dtype=tl.int32)
        cnt = 0

        idx_base = row * K
        for k in tl.static_range(K):
            if IS_COMPACT:
                e_idx = tl.load(valid_or_eid_ptr + idx_base + k).to(tl.int64)
                v_k = e_idx >= 0
            else:
                v_k = tl.load(valid_or_eid_ptr + idx_base + k) != 0
                e_idx = idx_base + k

            if v_k:
                j = tl.load(indices_ptr + idx_base + k).to(tl.int64)
                nbr_j = tl.load(neighbor_ptr + j * W + c, mask=cm, other=0.0).to(tl.float32)
                val_j = tl.load(val_ptr + j * W + c, mask=cm, other=0.0).to(tl.float32)
                e_vec = tl.load(edges_ptr + e_idx * W + c, mask=cm, other=0.0).to(tl.float32)
                eb_vec = tl.load(edge_bias_ptr + e_idx * W + c, mask=cm, other=0.0).to(tl.float32)

                gate = tl.sigmoid(src_i + nbr_j + eb_vec)
                msg = gate * (val_j + e_vec)
                sum_m += msg
                cnt += 1

                if SAVE_WIN_MASK:
                    is_gt = msg > max_m
                    is_eq = msg == max_m
                    bit = 1 << k
                    win_mask = tl.where(is_gt, bit, tl.where(is_eq, win_mask | bit, win_mask))
                    max_m = tl.where(is_gt, msg, max_m)
                else:
                    max_m = tl.maximum(max_m, msg)

        if cnt > 0:
            inv_cnt = 1.0 / cnt.to(tl.float32)
            mean_out = sum_m * inv_cnt
            max_out = max_m
        else:
            if HAS_MISSING:
                mean_out = tl.load(missing_mean_ptr + c, mask=cm, other=0.0).to(tl.float32)
            else:
                mean_out = tl.zeros((BLOCK_W,), dtype=tl.float32)
            max_out = tl.zeros((BLOCK_W,), dtype=tl.float32)

        row_off = row * W + c
        tl.store(out_mean_ptr + row_off, mean_out, mask=cm)
        tl.store(out_max_ptr + row_off, max_out, mask=cm)
        if SAVE_WIN_MASK:
            if WIN_MASK_U8:
                tl.store(out_win_mask_ptr + row_off, win_mask.to(tl.uint8), mask=cm)
            else:
                tl.store(out_win_mask_ptr + row_off, win_mask, mask=cm)

    @triton.jit
    def _local_graph_aggr_bwd_kernel(
        source_ptr,
        neighbor_ptr,
        val_ptr,
        edges_ptr,
        edge_bias_ptr,
        indices_ptr,
        valid_or_eid_ptr,
        win_mask_ptr,
        grad_mean_ptr,
        grad_max_ptr,
        d_source_ptr,
        d_neighbor_ptr,
        d_val_ptr,
        d_edges_ptr,
        d_edge_bias_ptr,
        W: tl.constexpr,
        K: tl.constexpr,
        BLOCK_W: tl.constexpr,
        IS_COMPACT: tl.constexpr,
        NEED_D_NEIGHBOR: tl.constexpr,
        NEED_D_VAL: tl.constexpr,
        NEED_D_EDGES: tl.constexpr,
        NEED_D_EDGE_BIAS: tl.constexpr,
    ):
        """Fused backward pass for gated Mean+Max aggregation with exact max-tie splitting.

        Grid: `(N, cdiv(W, BLOCK_W))`.
        Recomputes `gate` and `u` in registers (eliminating `(N, K, W)` saved tensors),
        accumulates `d_source` in registers, writes `d_edges` & `d_edge_bias` directly,
        and scatters `d_neighbor` & `d_val` via hardware FP32 relaxed atomics.
        """
        row = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        cm = c < W
        row_off = row * W + c
        idx_base = row * K

        cnt = 0
        for k in tl.static_range(K):
            if IS_COMPACT:
                v_k = tl.load(valid_or_eid_ptr + idx_base + k) >= 0
            else:
                v_k = tl.load(valid_or_eid_ptr + idx_base + k) != 0
            if v_k:
                cnt += 1

        if cnt == 0:
            zero_vec = tl.zeros((BLOCK_W,), dtype=tl.float32)
            tl.store(d_source_ptr + row_off, zero_vec, mask=cm)
            if not IS_COMPACT:
                for k in tl.static_range(K):
                    e_off = (idx_base + k) * W + c
                    if NEED_D_EDGES:
                        tl.store(d_edges_ptr + e_off, zero_vec, mask=cm)
                    if NEED_D_EDGE_BIAS:
                        tl.store(d_edge_bias_ptr + e_off, zero_vec, mask=cm)
            return

        src_i = tl.load(source_ptr + row_off, mask=cm, other=0.0).to(tl.float32)
        g_mean = tl.load(grad_mean_ptr + row_off, mask=cm, other=0.0).to(tl.float32)
        g_max = tl.load(grad_max_ptr + row_off, mask=cm, other=0.0).to(tl.float32)
        wm = tl.load(win_mask_ptr + row_off, mask=cm, other=0).to(tl.int32)

        n_ties = tl.zeros((BLOCK_W,), dtype=tl.int32)
        for k in tl.static_range(K):
            n_ties += (wm >> k) & 1

        dm_mean = g_mean * (1.0 / cnt.to(tl.float32))
        dm_max_share = tl.where(n_ties > 0, g_max / tl.maximum(n_ties, 1).to(tl.float32), 0.0)
        d_src = tl.zeros((BLOCK_W,), dtype=tl.float32)
        zero_vec = tl.zeros((BLOCK_W,), dtype=tl.float32)

        for k in tl.static_range(K):
            if IS_COMPACT:
                e_idx = tl.load(valid_or_eid_ptr + idx_base + k).to(tl.int64)
                v_k = e_idx >= 0
            else:
                v_k = tl.load(valid_or_eid_ptr + idx_base + k) != 0
                e_idx = idx_base + k

            if v_k:
                j = tl.load(indices_ptr + idx_base + k).to(tl.int64)
                j_off = j * W + c
                e_off = e_idx * W + c

                nbr_j = tl.load(neighbor_ptr + j_off, mask=cm, other=0.0).to(tl.float32)
                val_j = tl.load(val_ptr + j_off, mask=cm, other=0.0).to(tl.float32)
                e_vec = tl.load(edges_ptr + e_off, mask=cm, other=0.0).to(tl.float32)
                eb_vec = tl.load(edge_bias_ptr + e_off, mask=cm, other=0.0).to(tl.float32)

                gate = tl.sigmoid(src_i + nbr_j + eb_vec)
                u_val = val_j + e_vec

                is_win = ((wm >> k) & 1) != 0
                dm = dm_mean + tl.where(is_win, dm_max_share, 0.0)
                du = dm * gate
                dz = dm * u_val * gate * (1.0 - gate)

                d_src += dz
                if NEED_D_EDGES:
                    tl.store(d_edges_ptr + e_off, du, mask=cm)
                if NEED_D_EDGE_BIAS:
                    tl.store(d_edge_bias_ptr + e_off, dz, mask=cm)
                if NEED_D_NEIGHBOR:
                    tl.atomic_add(d_neighbor_ptr + j_off, dz, mask=cm, sem="relaxed")
                if NEED_D_VAL:
                    tl.atomic_add(d_val_ptr + j_off, du, mask=cm, sem="relaxed")
            else:  # noqa: PLR5501
                if not IS_COMPACT:
                    e_off = e_idx * W + c
                    if NEED_D_EDGES:
                        tl.store(d_edges_ptr + e_off, zero_vec, mask=cm)
                    if NEED_D_EDGE_BIAS:
                        tl.store(d_edge_bias_ptr + e_off, zero_vec, mask=cm)

        tl.store(d_source_ptr + row_off, d_src, mask=cm)

    # -----------------------------------------------------------------------
    # 3. Fused `_JawReadout` Segmented Online Softmax Attention & Masked Mean
    # -----------------------------------------------------------------------

    @triton.jit
    def _jaw_attn_fwd_part_step(
        q_p,
        m_p,
        l_p,
        acc_p,
        ar0,
        ar1,
        ar2,
        ar3,
        ar4,
        ar5,
        kn,
        vn,
        bq_p,
        wkq0,
        wkq1,
        wkq2,
        wkq3,
        wkq4,
        wkq5,
        rel_ptr,
        t_idx,
        vt,
        scale,
        PART: tl.constexpr,
    ):
        """Scalar-reduced online FlashAttention step (zero `k`/`v`/`wk`/`wv` materialization in loop)."""
        r_base = (t_idx * 4 + PART) * 6
        r0 = tl.load(rel_ptr + r_base + 0, mask=vt, other=0.0).to(tl.float32)
        r1 = tl.load(rel_ptr + r_base + 1, mask=vt, other=0.0).to(tl.float32)
        r2 = tl.load(rel_ptr + r_base + 2, mask=vt, other=0.0).to(tl.float32)
        r3 = tl.load(rel_ptr + r_base + 3, mask=vt, other=0.0).to(tl.float32)
        r4 = tl.load(rel_ptr + r_base + 4, mask=vt, other=0.0).to(tl.float32)
        r5 = tl.load(rel_ptr + r_base + 5, mask=vt, other=0.0).to(tl.float32)

        logits = (
            tl.sum(kn * q_p[None, :], axis=1)
            + bq_p
            + r0 * wkq0
            + r1 * wkq1
            + r2 * wkq2
            + r3 * wkq3
            + r4 * wkq4
            + r5 * wkq5
        ) * scale
        logits = tl.where(vt, logits, float("-inf"))
        tile_m = tl.max(logits, axis=0)
        new_m = tl.maximum(m_p, tile_m)
        alpha = tl.where(m_p == float("-inf"), 0.0, tl.exp(m_p - new_m))
        w = tl.where(vt, tl.exp(logits - new_m), 0.0)
        new_l = l_p * alpha + tl.sum(w, axis=0)
        new_acc = acc_p * alpha + tl.sum(w[:, None] * vn, axis=0)
        return (
            new_m,
            new_l,
            new_acc,
            ar0 * alpha + tl.sum(w * r0, axis=0),
            ar1 * alpha + tl.sum(w * r1, axis=0),
            ar2 * alpha + tl.sum(w * r2, axis=0),
            ar3 * alpha + tl.sum(w * r3, axis=0),
            ar4 * alpha + tl.sum(w * r4, axis=0),
            ar5 * alpha + tl.sum(w * r5, axis=0),
        )

    @triton.jit
    def _jaw_seg_attn_fwd_kernel(
        query_ptr,
        kv_nodes_ptr,
        rel_ptr,
        w_rel_ptr,
        b_rel_ptr,
        offsets_ptr,
        lengths_ptr,
        out_ptr,
        peak_ptr,
        inv_total_ptr,
        scale,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SAVE_STATS: tl.constexpr,
    ):
        """Scalar-reduced 4-part segmented online softmax attention sharing `kn`/`vn` across parts.

        Grid: `(B, H)`. Precomputes `q·b_k` and `q·W_k` scalars before the loop and applies
        `b_v + sum_m (E[r_m] * W_v_m)` once after the loop.
        """
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        d_offs = tl.arange(0, BLOCK_D)
        dm = d_offs < D
        t_offs = tl.arange(0, BLOCK_T)

        seg_start = tl.load(offsets_ptr + b).to(tl.int64)
        seg_len = tl.load(lengths_ptr + b).to(tl.int32)

        q0 = tl.load(query_ptr + ((b * 4 + 0) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q1 = tl.load(query_ptr + ((b * 4 + 1) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q2 = tl.load(query_ptr + ((b * 4 + 2) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q3 = tl.load(query_ptr + ((b * 4 + 3) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )

        wk_base = ((0 * H + h) * D + d_offs) * 6
        bk = tl.load(b_rel_ptr + (0 * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
        bq0 = tl.sum(bk * q0, axis=0)
        bq1 = tl.sum(bk * q1, axis=0)
        bq2 = tl.sum(bk * q2, axis=0)
        bq3 = tl.sum(bk * q3, axis=0)

        wk = tl.load(w_rel_ptr + wk_base + 0, mask=dm, other=0.0).to(tl.float32)
        wkq0_0 = tl.sum(wk * q0, axis=0)
        wkq1_0 = tl.sum(wk * q1, axis=0)
        wkq2_0 = tl.sum(wk * q2, axis=0)
        wkq3_0 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 1, mask=dm, other=0.0).to(tl.float32)
        wkq0_1 = tl.sum(wk * q0, axis=0)
        wkq1_1 = tl.sum(wk * q1, axis=0)
        wkq2_1 = tl.sum(wk * q2, axis=0)
        wkq3_1 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 2, mask=dm, other=0.0).to(tl.float32)
        wkq0_2 = tl.sum(wk * q0, axis=0)
        wkq1_2 = tl.sum(wk * q1, axis=0)
        wkq2_2 = tl.sum(wk * q2, axis=0)
        wkq3_2 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 3, mask=dm, other=0.0).to(tl.float32)
        wkq0_3 = tl.sum(wk * q0, axis=0)
        wkq1_3 = tl.sum(wk * q1, axis=0)
        wkq2_3 = tl.sum(wk * q2, axis=0)
        wkq3_3 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 4, mask=dm, other=0.0).to(tl.float32)
        wkq0_4 = tl.sum(wk * q0, axis=0)
        wkq1_4 = tl.sum(wk * q1, axis=0)
        wkq2_4 = tl.sum(wk * q2, axis=0)
        wkq3_4 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 5, mask=dm, other=0.0).to(tl.float32)
        wkq0_5 = tl.sum(wk * q0, axis=0)
        wkq1_5 = tl.sum(wk * q1, axis=0)
        wkq2_5 = tl.sum(wk * q2, axis=0)
        wkq3_5 = tl.sum(wk * q3, axis=0)

        m0 = float("-inf")
        m1 = float("-inf")
        m2 = float("-inf")
        m3 = float("-inf")
        l0 = 0.0
        l1 = 0.0
        l2 = 0.0
        l3 = 0.0
        acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        ar0_0 = 0.0
        ar0_1 = 0.0
        ar0_2 = 0.0
        ar0_3 = 0.0
        ar0_4 = 0.0
        ar0_5 = 0.0
        ar1_0 = 0.0
        ar1_1 = 0.0
        ar1_2 = 0.0
        ar1_3 = 0.0
        ar1_4 = 0.0
        ar1_5 = 0.0
        ar2_0 = 0.0
        ar2_1 = 0.0
        ar2_2 = 0.0
        ar2_3 = 0.0
        ar2_4 = 0.0
        ar2_5 = 0.0
        ar3_0 = 0.0
        ar3_1 = 0.0
        ar3_2 = 0.0
        ar3_3 = 0.0
        ar3_4 = 0.0
        ar3_5 = 0.0

        for t_base in range(0, seg_len, BLOCK_T):
            rel_t = t_base + t_offs
            vt = rel_t < seg_len
            t_idx = seg_start + rel_t.to(tl.int64)
            tm = vt[:, None] & dm[None, :]

            kn_off = ((t_idx[:, None] * 2 + 0) * H + h) * D + d_offs[None, :]
            vn_off = ((t_idx[:, None] * 2 + 1) * H + h) * D + d_offs[None, :]
            kn = tl.load(kv_nodes_ptr + kn_off, mask=tm, other=0.0).to(tl.float32)
            vn = tl.load(kv_nodes_ptr + vn_off, mask=tm, other=0.0).to(tl.float32)

            m0, l0, acc0, ar0_0, ar0_1, ar0_2, ar0_3, ar0_4, ar0_5 = _jaw_attn_fwd_part_step(
                q0,
                m0,
                l0,
                acc0,
                ar0_0,
                ar0_1,
                ar0_2,
                ar0_3,
                ar0_4,
                ar0_5,
                kn,
                vn,
                bq0,
                wkq0_0,
                wkq0_1,
                wkq0_2,
                wkq0_3,
                wkq0_4,
                wkq0_5,
                rel_ptr,
                t_idx,
                vt,
                scale,
                0,
            )
            m1, l1, acc1, ar1_0, ar1_1, ar1_2, ar1_3, ar1_4, ar1_5 = _jaw_attn_fwd_part_step(
                q1,
                m1,
                l1,
                acc1,
                ar1_0,
                ar1_1,
                ar1_2,
                ar1_3,
                ar1_4,
                ar1_5,
                kn,
                vn,
                bq1,
                wkq1_0,
                wkq1_1,
                wkq1_2,
                wkq1_3,
                wkq1_4,
                wkq1_5,
                rel_ptr,
                t_idx,
                vt,
                scale,
                1,
            )
            m2, l2, acc2, ar2_0, ar2_1, ar2_2, ar2_3, ar2_4, ar2_5 = _jaw_attn_fwd_part_step(
                q2,
                m2,
                l2,
                acc2,
                ar2_0,
                ar2_1,
                ar2_2,
                ar2_3,
                ar2_4,
                ar2_5,
                kn,
                vn,
                bq2,
                wkq2_0,
                wkq2_1,
                wkq2_2,
                wkq2_3,
                wkq2_4,
                wkq2_5,
                rel_ptr,
                t_idx,
                vt,
                scale,
                2,
            )
            m3, l3, acc3, ar3_0, ar3_1, ar3_2, ar3_3, ar3_4, ar3_5 = _jaw_attn_fwd_part_step(
                q3,
                m3,
                l3,
                acc3,
                ar3_0,
                ar3_1,
                ar3_2,
                ar3_3,
                ar3_4,
                ar3_5,
                kn,
                vn,
                bq3,
                wkq3_0,
                wkq3_1,
                wkq3_2,
                wkq3_3,
                wkq3_4,
                wkq3_5,
                rel_ptr,
                t_idx,
                vt,
                scale,
                3,
            )

        has_pts = seg_len > 0
        inv0 = tl.where(has_pts, 1.0 / tl.maximum(l0, 1e-12), 0.0)
        inv1 = tl.where(has_pts, 1.0 / tl.maximum(l1, 1e-12), 0.0)
        inv2 = tl.where(has_pts, 1.0 / tl.maximum(l2, 1e-12), 0.0)
        inv3 = tl.where(has_pts, 1.0 / tl.maximum(l3, 1e-12), 0.0)

        wv_base = ((1 * H + h) * D + d_offs) * 6
        bv = tl.load(b_rel_ptr + (1 * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
        wv0 = tl.load(w_rel_ptr + wv_base + 0, mask=dm, other=0.0).to(tl.float32)
        wv1 = tl.load(w_rel_ptr + wv_base + 1, mask=dm, other=0.0).to(tl.float32)
        wv2 = tl.load(w_rel_ptr + wv_base + 2, mask=dm, other=0.0).to(tl.float32)
        wv3 = tl.load(w_rel_ptr + wv_base + 3, mask=dm, other=0.0).to(tl.float32)
        wv4 = tl.load(w_rel_ptr + wv_base + 4, mask=dm, other=0.0).to(tl.float32)
        wv5 = tl.load(w_rel_ptr + wv_base + 5, mask=dm, other=0.0).to(tl.float32)

        o0 = (
            acc0
            + l0 * bv
            + ar0_0 * wv0
            + ar0_1 * wv1
            + ar0_2 * wv2
            + ar0_3 * wv3
            + ar0_4 * wv4
            + ar0_5 * wv5
        ) * inv0
        o1 = (
            acc1
            + l1 * bv
            + ar1_0 * wv0
            + ar1_1 * wv1
            + ar1_2 * wv2
            + ar1_3 * wv3
            + ar1_4 * wv4
            + ar1_5 * wv5
        ) * inv1
        o2 = (
            acc2
            + l2 * bv
            + ar2_0 * wv0
            + ar2_1 * wv1
            + ar2_2 * wv2
            + ar2_3 * wv3
            + ar2_4 * wv4
            + ar2_5 * wv5
        ) * inv2
        o3 = (
            acc3
            + l3 * bv
            + ar3_0 * wv0
            + ar3_1 * wv1
            + ar3_2 * wv2
            + ar3_3 * wv3
            + ar3_4 * wv4
            + ar3_5 * wv5
        ) * inv3

        tl.store(out_ptr + ((b * 4 + 0) * H + h) * D + d_offs, o0, mask=dm)
        tl.store(out_ptr + ((b * 4 + 1) * H + h) * D + d_offs, o1, mask=dm)
        tl.store(out_ptr + ((b * 4 + 2) * H + h) * D + d_offs, o2, mask=dm)
        tl.store(out_ptr + ((b * 4 + 3) * H + h) * D + d_offs, o3, mask=dm)

        if SAVE_STATS:
            tl.store(peak_ptr + (b * 4 + 0) * H + h, m0)
            tl.store(peak_ptr + (b * 4 + 1) * H + h, m1)
            tl.store(peak_ptr + (b * 4 + 2) * H + h, m2)
            tl.store(peak_ptr + (b * 4 + 3) * H + h, m3)
            tl.store(inv_total_ptr + (b * 4 + 0) * H + h, inv0)
            tl.store(inv_total_ptr + (b * 4 + 1) * H + h, inv1)
            tl.store(inv_total_ptr + (b * 4 + 2) * H + h, inv2)
            tl.store(inv_total_ptr + (b * 4 + 3) * H + h, inv3)

    @triton.jit
    def _jaw_attn_bwd_part_step(
        q_p,
        do_p,
        dot_p,
        peak_p,
        inv_l_p,
        dq_p,
        d_kn,
        d_vn,
        sk_p,
        sv_p,
        skr0,
        skr1,
        skr2,
        skr3,
        skr4,
        skr5,
        svr0,
        svr1,
        svr2,
        svr3,
        svr4,
        svr5,
        kn,
        vn,
        bq_p,
        bo_p,
        wkq0,
        wkq1,
        wkq2,
        wkq3,
        wkq4,
        wkq5,
        wvo0,
        wvo1,
        wvo2,
        wvo3,
        wvo4,
        wvo5,
        rel_ptr,
        d_rel_ptr,
        t_idx,
        vt,
        scale,
        PART: tl.constexpr,
        NEED_D_REL: tl.constexpr,
    ):
        """Scalar-reduced backward step accumulating only scalar moments `sk, sv, skr0..5, svr0..5` in loop."""
        r_base = (t_idx * 4 + PART) * 6
        r0 = tl.load(rel_ptr + r_base + 0, mask=vt, other=0.0).to(tl.float32)
        r1 = tl.load(rel_ptr + r_base + 1, mask=vt, other=0.0).to(tl.float32)
        r2 = tl.load(rel_ptr + r_base + 2, mask=vt, other=0.0).to(tl.float32)
        r3 = tl.load(rel_ptr + r_base + 3, mask=vt, other=0.0).to(tl.float32)
        r4 = tl.load(rel_ptr + r_base + 4, mask=vt, other=0.0).to(tl.float32)
        r5 = tl.load(rel_ptr + r_base + 5, mask=vt, other=0.0).to(tl.float32)

        logits = (
            tl.sum(kn * q_p[None, :], axis=1)
            + bq_p
            + r0 * wkq0
            + r1 * wkq1
            + r2 * wkq2
            + r3 * wkq3
            + r4 * wkq4
            + r5 * wkq5
        ) * scale
        prob = tl.where(vt, tl.exp(logits - peak_p) * inv_l_p, 0.0)
        d_prob = (
            tl.sum(vn * do_p[None, :], axis=1)
            + bo_p
            + r0 * wvo0
            + r1 * wvo1
            + r2 * wvo2
            + r3 * wvo3
            + r4 * wvo4
            + r5 * wvo5
        )
        d_logit_s = (prob * (d_prob - dot_p)) * scale

        if NEED_D_REL:
            tl.atomic_add(
                d_rel_ptr + r_base + 0, d_logit_s * wkq0 + prob * wvo0, mask=vt, sem="relaxed"
            )
            tl.atomic_add(
                d_rel_ptr + r_base + 1, d_logit_s * wkq1 + prob * wvo1, mask=vt, sem="relaxed"
            )
            tl.atomic_add(
                d_rel_ptr + r_base + 2, d_logit_s * wkq2 + prob * wvo2, mask=vt, sem="relaxed"
            )
            tl.atomic_add(
                d_rel_ptr + r_base + 3, d_logit_s * wkq3 + prob * wvo3, mask=vt, sem="relaxed"
            )
            tl.atomic_add(
                d_rel_ptr + r_base + 4, d_logit_s * wkq4 + prob * wvo4, mask=vt, sem="relaxed"
            )
            tl.atomic_add(
                d_rel_ptr + r_base + 5, d_logit_s * wkq5 + prob * wvo5, mask=vt, sem="relaxed"
            )

        return (
            dq_p + tl.sum(d_logit_s[:, None] * kn, axis=0),
            d_kn + d_logit_s[:, None] * q_p[None, :],
            d_vn + prob[:, None] * do_p[None, :],
            sk_p + tl.sum(d_logit_s, axis=0),
            sv_p + tl.sum(prob, axis=0),
            skr0 + tl.sum(d_logit_s * r0, axis=0),
            skr1 + tl.sum(d_logit_s * r1, axis=0),
            skr2 + tl.sum(d_logit_s * r2, axis=0),
            skr3 + tl.sum(d_logit_s * r3, axis=0),
            skr4 + tl.sum(d_logit_s * r4, axis=0),
            skr5 + tl.sum(d_logit_s * r5, axis=0),
            svr0 + tl.sum(prob * r0, axis=0),
            svr1 + tl.sum(prob * r1, axis=0),
            svr2 + tl.sum(prob * r2, axis=0),
            svr3 + tl.sum(prob * r3, axis=0),
            svr4 + tl.sum(prob * r4, axis=0),
            svr5 + tl.sum(prob * r5, axis=0),
        )

    @triton.jit
    def _jaw_seg_attn_bwd_kernel(
        query_ptr,
        kv_nodes_ptr,
        rel_ptr,
        w_rel_ptr,
        b_rel_ptr,
        out_ptr,
        peak_ptr,
        inv_total_ptr,
        grad_out_ptr,
        offsets_ptr,
        lengths_ptr,
        d_query_ptr,
        d_kv_nodes_ptr,
        d_w_part_ptr,
        d_b_part_ptr,
        d_rel_ptr,
        scale,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NEED_D_QUERY: tl.constexpr,
        NEED_D_KV_NODES: tl.constexpr,
        NEED_D_W: tl.constexpr,
        NEED_D_B: tl.constexpr,
        NEED_D_REL: tl.constexpr,
    ):
        """Scalar-reduced zero-atomic backward pass for 4-part segmented attention."""
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        d_offs = tl.arange(0, BLOCK_D)
        dm = d_offs < D
        t_offs = tl.arange(0, BLOCK_T)

        seg_start = tl.load(offsets_ptr + b).to(tl.int64)
        seg_len = tl.load(lengths_ptr + b).to(tl.int32)

        q0 = tl.load(query_ptr + ((b * 4 + 0) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q1 = tl.load(query_ptr + ((b * 4 + 1) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q2 = tl.load(query_ptr + ((b * 4 + 2) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q3 = tl.load(query_ptr + ((b * 4 + 3) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )

        do0 = tl.load(grad_out_ptr + ((b * 4 + 0) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        do1 = tl.load(grad_out_ptr + ((b * 4 + 1) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        do2 = tl.load(grad_out_ptr + ((b * 4 + 2) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        do3 = tl.load(grad_out_ptr + ((b * 4 + 3) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )

        dot0 = tl.sum(
            tl.load(out_ptr + ((b * 4 + 0) * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
            * do0,
            axis=0,
        )
        dot1 = tl.sum(
            tl.load(out_ptr + ((b * 4 + 1) * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
            * do1,
            axis=0,
        )
        dot2 = tl.sum(
            tl.load(out_ptr + ((b * 4 + 2) * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
            * do2,
            axis=0,
        )
        dot3 = tl.sum(
            tl.load(out_ptr + ((b * 4 + 3) * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
            * do3,
            axis=0,
        )

        wk_base = ((0 * H + h) * D + d_offs) * 6
        wv_base = ((1 * H + h) * D + d_offs) * 6
        bk = tl.load(b_rel_ptr + (0 * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
        bv = tl.load(b_rel_ptr + (1 * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
        bq0 = tl.sum(bk * q0, axis=0)
        bq1 = tl.sum(bk * q1, axis=0)
        bq2 = tl.sum(bk * q2, axis=0)
        bq3 = tl.sum(bk * q3, axis=0)
        bo0 = tl.sum(bv * do0, axis=0)
        bo1 = tl.sum(bv * do1, axis=0)
        bo2 = tl.sum(bv * do2, axis=0)
        bo3 = tl.sum(bv * do3, axis=0)

        wk = tl.load(w_rel_ptr + wk_base + 0, mask=dm, other=0.0).to(tl.float32)
        wkq0_0 = tl.sum(wk * q0, axis=0)
        wkq1_0 = tl.sum(wk * q1, axis=0)
        wkq2_0 = tl.sum(wk * q2, axis=0)
        wkq3_0 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 1, mask=dm, other=0.0).to(tl.float32)
        wkq0_1 = tl.sum(wk * q0, axis=0)
        wkq1_1 = tl.sum(wk * q1, axis=0)
        wkq2_1 = tl.sum(wk * q2, axis=0)
        wkq3_1 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 2, mask=dm, other=0.0).to(tl.float32)
        wkq0_2 = tl.sum(wk * q0, axis=0)
        wkq1_2 = tl.sum(wk * q1, axis=0)
        wkq2_2 = tl.sum(wk * q2, axis=0)
        wkq3_2 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 3, mask=dm, other=0.0).to(tl.float32)
        wkq0_3 = tl.sum(wk * q0, axis=0)
        wkq1_3 = tl.sum(wk * q1, axis=0)
        wkq2_3 = tl.sum(wk * q2, axis=0)
        wkq3_3 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 4, mask=dm, other=0.0).to(tl.float32)
        wkq0_4 = tl.sum(wk * q0, axis=0)
        wkq1_4 = tl.sum(wk * q1, axis=0)
        wkq2_4 = tl.sum(wk * q2, axis=0)
        wkq3_4 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 5, mask=dm, other=0.0).to(tl.float32)
        wkq0_5 = tl.sum(wk * q0, axis=0)
        wkq1_5 = tl.sum(wk * q1, axis=0)
        wkq2_5 = tl.sum(wk * q2, axis=0)
        wkq3_5 = tl.sum(wk * q3, axis=0)

        wv = tl.load(w_rel_ptr + wv_base + 0, mask=dm, other=0.0).to(tl.float32)
        wvo0_0 = tl.sum(wv * do0, axis=0)
        wvo1_0 = tl.sum(wv * do1, axis=0)
        wvo2_0 = tl.sum(wv * do2, axis=0)
        wvo3_0 = tl.sum(wv * do3, axis=0)
        wv = tl.load(w_rel_ptr + wv_base + 1, mask=dm, other=0.0).to(tl.float32)
        wvo0_1 = tl.sum(wv * do0, axis=0)
        wvo1_1 = tl.sum(wv * do1, axis=0)
        wvo2_1 = tl.sum(wv * do2, axis=0)
        wvo3_1 = tl.sum(wv * do3, axis=0)
        wv = tl.load(w_rel_ptr + wv_base + 2, mask=dm, other=0.0).to(tl.float32)
        wvo0_2 = tl.sum(wv * do0, axis=0)
        wvo1_2 = tl.sum(wv * do1, axis=0)
        wvo2_2 = tl.sum(wv * do2, axis=0)
        wvo3_2 = tl.sum(wv * do3, axis=0)
        wv = tl.load(w_rel_ptr + wv_base + 3, mask=dm, other=0.0).to(tl.float32)
        wvo0_3 = tl.sum(wv * do0, axis=0)
        wvo1_3 = tl.sum(wv * do1, axis=0)
        wvo2_3 = tl.sum(wv * do2, axis=0)
        wvo3_3 = tl.sum(wv * do3, axis=0)
        wv = tl.load(w_rel_ptr + wv_base + 4, mask=dm, other=0.0).to(tl.float32)
        wvo0_4 = tl.sum(wv * do0, axis=0)
        wvo1_4 = tl.sum(wv * do1, axis=0)
        wvo2_4 = tl.sum(wv * do2, axis=0)
        wvo3_4 = tl.sum(wv * do3, axis=0)
        wv = tl.load(w_rel_ptr + wv_base + 5, mask=dm, other=0.0).to(tl.float32)
        wvo0_5 = tl.sum(wv * do0, axis=0)
        wvo1_5 = tl.sum(wv * do1, axis=0)
        wvo2_5 = tl.sum(wv * do2, axis=0)
        wvo3_5 = tl.sum(wv * do3, axis=0)

        p0 = tl.load(peak_ptr + (b * 4 + 0) * H + h).to(tl.float32)
        p1 = tl.load(peak_ptr + (b * 4 + 1) * H + h).to(tl.float32)
        p2 = tl.load(peak_ptr + (b * 4 + 2) * H + h).to(tl.float32)
        p3 = tl.load(peak_ptr + (b * 4 + 3) * H + h).to(tl.float32)
        inv0 = tl.load(inv_total_ptr + (b * 4 + 0) * H + h).to(tl.float32)
        inv1 = tl.load(inv_total_ptr + (b * 4 + 1) * H + h).to(tl.float32)
        inv2 = tl.load(inv_total_ptr + (b * 4 + 2) * H + h).to(tl.float32)
        inv3 = tl.load(inv_total_ptr + (b * 4 + 3) * H + h).to(tl.float32)

        dq0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dq1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dq2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dq3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

        sk0 = 0.0
        sk1 = 0.0
        sk2 = 0.0
        sk3 = 0.0
        sv0 = 0.0
        sv1 = 0.0
        sv2 = 0.0
        sv3 = 0.0
        skr0_0 = 0.0
        skr0_1 = 0.0
        skr0_2 = 0.0
        skr0_3 = 0.0
        skr0_4 = 0.0
        skr0_5 = 0.0
        skr1_0 = 0.0
        skr1_1 = 0.0
        skr1_2 = 0.0
        skr1_3 = 0.0
        skr1_4 = 0.0
        skr1_5 = 0.0
        skr2_0 = 0.0
        skr2_1 = 0.0
        skr2_2 = 0.0
        skr2_3 = 0.0
        skr2_4 = 0.0
        skr2_5 = 0.0
        skr3_0 = 0.0
        skr3_1 = 0.0
        skr3_2 = 0.0
        skr3_3 = 0.0
        skr3_4 = 0.0
        skr3_5 = 0.0
        svr0_0 = 0.0
        svr0_1 = 0.0
        svr0_2 = 0.0
        svr0_3 = 0.0
        svr0_4 = 0.0
        svr0_5 = 0.0
        svr1_0 = 0.0
        svr1_1 = 0.0
        svr1_2 = 0.0
        svr1_3 = 0.0
        svr1_4 = 0.0
        svr1_5 = 0.0
        svr2_0 = 0.0
        svr2_1 = 0.0
        svr2_2 = 0.0
        svr2_3 = 0.0
        svr2_4 = 0.0
        svr2_5 = 0.0
        svr3_0 = 0.0
        svr3_1 = 0.0
        svr3_2 = 0.0
        svr3_3 = 0.0
        svr3_4 = 0.0
        svr3_5 = 0.0

        for t_base in range(0, seg_len, BLOCK_T):
            rel_t = t_base + t_offs
            vt = rel_t < seg_len
            t_idx = seg_start + rel_t.to(tl.int64)
            tm = vt[:, None] & dm[None, :]

            kn_off = ((t_idx[:, None] * 2 + 0) * H + h) * D + d_offs[None, :]
            vn_off = ((t_idx[:, None] * 2 + 1) * H + h) * D + d_offs[None, :]
            kn = tl.load(kv_nodes_ptr + kn_off, mask=tm, other=0.0).to(tl.float32)
            vn = tl.load(kv_nodes_ptr + vn_off, mask=tm, other=0.0).to(tl.float32)

            d_kn = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            d_vn = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

            (
                dq0,
                d_kn,
                d_vn,
                sk0,
                sv0,
                skr0_0,
                skr0_1,
                skr0_2,
                skr0_3,
                skr0_4,
                skr0_5,
                svr0_0,
                svr0_1,
                svr0_2,
                svr0_3,
                svr0_4,
                svr0_5,
            ) = _jaw_attn_bwd_part_step(
                q0,
                do0,
                dot0,
                p0,
                inv0,
                dq0,
                d_kn,
                d_vn,
                sk0,
                sv0,
                skr0_0,
                skr0_1,
                skr0_2,
                skr0_3,
                skr0_4,
                skr0_5,
                svr0_0,
                svr0_1,
                svr0_2,
                svr0_3,
                svr0_4,
                svr0_5,
                kn,
                vn,
                bq0,
                bo0,
                wkq0_0,
                wkq0_1,
                wkq0_2,
                wkq0_3,
                wkq0_4,
                wkq0_5,
                wvo0_0,
                wvo0_1,
                wvo0_2,
                wvo0_3,
                wvo0_4,
                wvo0_5,
                rel_ptr,
                d_rel_ptr,
                t_idx,
                vt,
                scale,
                0,
                NEED_D_REL,
            )
            (
                dq1,
                d_kn,
                d_vn,
                sk1,
                sv1,
                skr1_0,
                skr1_1,
                skr1_2,
                skr1_3,
                skr1_4,
                skr1_5,
                svr1_0,
                svr1_1,
                svr1_2,
                svr1_3,
                svr1_4,
                svr1_5,
            ) = _jaw_attn_bwd_part_step(
                q1,
                do1,
                dot1,
                p1,
                inv1,
                dq1,
                d_kn,
                d_vn,
                sk1,
                sv1,
                skr1_0,
                skr1_1,
                skr1_2,
                skr1_3,
                skr1_4,
                skr1_5,
                svr1_0,
                svr1_1,
                svr1_2,
                svr1_3,
                svr1_4,
                svr1_5,
                kn,
                vn,
                bq1,
                bo1,
                wkq1_0,
                wkq1_1,
                wkq1_2,
                wkq1_3,
                wkq1_4,
                wkq1_5,
                wvo1_0,
                wvo1_1,
                wvo1_2,
                wvo1_3,
                wvo1_4,
                wvo1_5,
                rel_ptr,
                d_rel_ptr,
                t_idx,
                vt,
                scale,
                1,
                NEED_D_REL,
            )
            (
                dq2,
                d_kn,
                d_vn,
                sk2,
                sv2,
                skr2_0,
                skr2_1,
                skr2_2,
                skr2_3,
                skr2_4,
                skr2_5,
                svr2_0,
                svr2_1,
                svr2_2,
                svr2_3,
                svr2_4,
                svr2_5,
            ) = _jaw_attn_bwd_part_step(
                q2,
                do2,
                dot2,
                p2,
                inv2,
                dq2,
                d_kn,
                d_vn,
                sk2,
                sv2,
                skr2_0,
                skr2_1,
                skr2_2,
                skr2_3,
                skr2_4,
                skr2_5,
                svr2_0,
                svr2_1,
                svr2_2,
                svr2_3,
                svr2_4,
                svr2_5,
                kn,
                vn,
                bq2,
                bo2,
                wkq2_0,
                wkq2_1,
                wkq2_2,
                wkq2_3,
                wkq2_4,
                wkq2_5,
                wvo2_0,
                wvo2_1,
                wvo2_2,
                wvo2_3,
                wvo2_4,
                wvo2_5,
                rel_ptr,
                d_rel_ptr,
                t_idx,
                vt,
                scale,
                2,
                NEED_D_REL,
            )
            (
                dq3,
                d_kn,
                d_vn,
                sk3,
                sv3,
                skr3_0,
                skr3_1,
                skr3_2,
                skr3_3,
                skr3_4,
                skr3_5,
                svr3_0,
                svr3_1,
                svr3_2,
                svr3_3,
                svr3_4,
                svr3_5,
            ) = _jaw_attn_bwd_part_step(
                q3,
                do3,
                dot3,
                p3,
                inv3,
                dq3,
                d_kn,
                d_vn,
                sk3,
                sv3,
                skr3_0,
                skr3_1,
                skr3_2,
                skr3_3,
                skr3_4,
                skr3_5,
                svr3_0,
                svr3_1,
                svr3_2,
                svr3_3,
                svr3_4,
                svr3_5,
                kn,
                vn,
                bq3,
                bo3,
                wkq3_0,
                wkq3_1,
                wkq3_2,
                wkq3_3,
                wkq3_4,
                wkq3_5,
                wvo3_0,
                wvo3_1,
                wvo3_2,
                wvo3_3,
                wvo3_4,
                wvo3_5,
                rel_ptr,
                d_rel_ptr,
                t_idx,
                vt,
                scale,
                3,
                NEED_D_REL,
            )

            if NEED_D_KV_NODES:
                tl.store(d_kv_nodes_ptr + kn_off, d_kn, mask=tm)
                tl.store(d_kv_nodes_ptr + vn_off, d_vn, mask=tm)

        if NEED_D_QUERY:
            wk0 = tl.load(w_rel_ptr + wk_base + 0, mask=dm, other=0.0).to(tl.float32)
            wk1 = tl.load(w_rel_ptr + wk_base + 1, mask=dm, other=0.0).to(tl.float32)
            wk2 = tl.load(w_rel_ptr + wk_base + 2, mask=dm, other=0.0).to(tl.float32)
            wk3 = tl.load(w_rel_ptr + wk_base + 3, mask=dm, other=0.0).to(tl.float32)
            wk4 = tl.load(w_rel_ptr + wk_base + 4, mask=dm, other=0.0).to(tl.float32)
            wk5 = tl.load(w_rel_ptr + wk_base + 5, mask=dm, other=0.0).to(tl.float32)
            tl.store(
                d_query_ptr + ((b * 4 + 0) * H + h) * D + d_offs,
                dq0
                + sk0 * bk
                + skr0_0 * wk0
                + skr0_1 * wk1
                + skr0_2 * wk2
                + skr0_3 * wk3
                + skr0_4 * wk4
                + skr0_5 * wk5,
                mask=dm,
            )
            tl.store(
                d_query_ptr + ((b * 4 + 1) * H + h) * D + d_offs,
                dq1
                + sk1 * bk
                + skr1_0 * wk0
                + skr1_1 * wk1
                + skr1_2 * wk2
                + skr1_3 * wk3
                + skr1_4 * wk4
                + skr1_5 * wk5,
                mask=dm,
            )
            tl.store(
                d_query_ptr + ((b * 4 + 2) * H + h) * D + d_offs,
                dq2
                + sk2 * bk
                + skr2_0 * wk0
                + skr2_1 * wk1
                + skr2_2 * wk2
                + skr2_3 * wk3
                + skr2_4 * wk4
                + skr2_5 * wk5,
                mask=dm,
            )
            tl.store(
                d_query_ptr + ((b * 4 + 3) * H + h) * D + d_offs,
                dq3
                + sk3 * bk
                + skr3_0 * wk0
                + skr3_1 * wk1
                + skr3_2 * wk2
                + skr3_3 * wk3
                + skr3_4 * wk4
                + skr3_5 * wk5,
                mask=dm,
            )

        if NEED_D_B:
            tl.store(
                d_b_part_ptr + ((b * 2 + 0) * H + h) * D + d_offs,
                sk0 * q0 + sk1 * q1 + sk2 * q2 + sk3 * q3,
                mask=dm,
            )
            tl.store(
                d_b_part_ptr + ((b * 2 + 1) * H + h) * D + d_offs,
                sv0 * do0 + sv1 * do1 + sv2 * do2 + sv3 * do3,
                mask=dm,
            )

        if NEED_D_W:
            dwk_base = (((b * 2 + 0) * H + h) * D + d_offs) * 6
            dwv_base = (((b * 2 + 1) * H + h) * D + d_offs) * 6
            tl.store(
                d_w_part_ptr + dwk_base + 0,
                skr0_0 * q0 + skr1_0 * q1 + skr2_0 * q2 + skr3_0 * q3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwk_base + 1,
                skr0_1 * q0 + skr1_1 * q1 + skr2_1 * q2 + skr3_1 * q3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwk_base + 2,
                skr0_2 * q0 + skr1_2 * q1 + skr2_2 * q2 + skr3_2 * q3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwk_base + 3,
                skr0_3 * q0 + skr1_3 * q1 + skr2_3 * q2 + skr3_3 * q3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwk_base + 4,
                skr0_4 * q0 + skr1_4 * q1 + skr2_4 * q2 + skr3_4 * q3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwk_base + 5,
                skr0_5 * q0 + skr1_5 * q1 + skr2_5 * q2 + skr3_5 * q3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwv_base + 0,
                svr0_0 * do0 + svr1_0 * do1 + svr2_0 * do2 + svr3_0 * do3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwv_base + 1,
                svr0_1 * do0 + svr1_1 * do1 + svr2_1 * do2 + svr3_1 * do3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwv_base + 2,
                svr0_2 * do0 + svr1_2 * do1 + svr2_2 * do2 + svr3_2 * do3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwv_base + 3,
                svr0_3 * do0 + svr1_3 * do1 + svr2_3 * do2 + svr3_3 * do3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwv_base + 4,
                svr0_4 * do0 + svr1_4 * do1 + svr2_4 * do2 + svr3_4 * do3,
                mask=dm,
            )
            tl.store(
                d_w_part_ptr + dwv_base + 5,
                svr0_5 * do0 + svr1_5 * do1 + svr2_5 * do2 + svr3_5 * do3,
                mask=dm,
            )

    @triton.jit
    def _seg_masked_mean_fwd_kernel(
        nodes_ptr,
        weights_ptr,
        offsets_ptr,
        lengths_ptr,
        out_ptr,
        denom_ptr,
        W: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Zero-sync segmented weighted mean `sum(nodes * w) / max(sum(w), 1.0)`."""
        b = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1)
        c = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        cm = c < W
        t_offs = tl.arange(0, BLOCK_T)

        seg_start = tl.load(offsets_ptr + b).to(tl.int64)
        seg_len = tl.load(lengths_ptr + b).to(tl.int32)

        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        w_sum = 0.0
        for t_base in range(0, seg_len, BLOCK_T):
            rel_t = t_base + t_offs
            vt = rel_t < seg_len
            t_idx = seg_start + rel_t.to(tl.int64)
            w_t = tl.load(weights_ptr + t_idx, mask=vt, other=0.0).to(tl.float32)
            x_t = tl.load(
                nodes_ptr + t_idx[:, None] * W + c[None, :],
                mask=vt[:, None] & cm[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x_t * w_t[:, None], axis=0)
            w_sum += tl.sum(w_t, axis=0)

        denom = tl.maximum(w_sum, 1.0)
        tl.store(out_ptr + b * W + c, acc / denom, mask=cm)
        if pid_w == 0:
            tl.store(denom_ptr + b, denom)

    @triton.jit
    def _seg_masked_mean_bwd_kernel(
        grad_out_ptr,
        weights_ptr,
        denom_ptr,
        offsets_ptr,
        lengths_ptr,
        d_nodes_ptr,
        W: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Zero-atomic backward pass for segmented weighted mean."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        cm = c < W
        t_offs = tl.arange(0, BLOCK_T)

        seg_start = tl.load(offsets_ptr + b).to(tl.int64)
        seg_len = tl.load(lengths_ptr + b).to(tl.int32)
        denom = tl.load(denom_ptr + b).to(tl.float32)
        g_scaled = tl.load(grad_out_ptr + b * W + c, mask=cm, other=0.0).to(tl.float32) / denom

        for t_base in range(0, seg_len, BLOCK_T):
            rel_t = t_base + t_offs
            vt = rel_t < seg_len
            t_idx = seg_start + rel_t.to(tl.int64)
            w_t = tl.load(weights_ptr + t_idx, mask=vt, other=0.0).to(tl.float32)
            tl.store(
                d_nodes_ptr + t_idx[:, None] * W + c[None, :],
                w_t[:, None] * g_scaled[None, :],
                mask=vt[:, None] & cm[None, :],
            )

    # -----------------------------------------------------------------------
    # 5. Fused LayerNorm (+ Optional Exact GELU) Keeping Caller Dtype (BF16/FP32)
    # -----------------------------------------------------------------------

    @triton.jit
    def _layernorm_gelu_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        res_ptr,
        out_ptr,
        mean_ptr,
        rstd_ptr,
        n_rows,
        eps,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
        APPLY_GELU: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        SAVE_STATS: tl.constexpr,
    ):
        """FP32-accumulated LayerNorm (+ optional exact erf GELU + optional residual add)."""
        r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        c = tl.arange(0, BLOCK_W)
        rm = r < n_rows
        cm = c < W
        m2 = rm[:, None] & cm[None, :]
        off2 = r[:, None] * W + c[None, :]

        x = tl.load(x_ptr + off2, mask=m2, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c, mask=cm, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + c, mask=cm, other=0.0).to(tl.float32)

        inv_w: tl.constexpr = 1.0 / float(W)
        mean = tl.sum(x, axis=1) * inv_w
        diff = tl.where(m2, x - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) * inv_w
        rstd = tl.rsqrt(var + eps)
        y = diff * rstd[:, None] * w[None, :] + b[None, :]

        if APPLY_GELU:
            inv_sqrt2: tl.constexpr = 0.7071067811865475
            out = y * (0.5 * (1.0 + tl.erf(y * inv_sqrt2)))
        else:
            out = y

        if HAS_RESIDUAL:
            res = tl.load(res_ptr + off2, mask=m2, other=0.0).to(tl.float32)
            out = res + out

        tl.store(out_ptr + off2, out, mask=m2)
        if SAVE_STATS:
            tl.store(mean_ptr + r, mean, mask=rm)
            tl.store(rstd_ptr + r, rstd, mask=rm)

    @triton.jit
    def _layernorm_gelu_bwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        mean_ptr,
        rstd_ptr,
        dout_ptr,
        dx_ptr,
        part_dw_ptr,
        part_db_ptr,
        part_ddx_ptr,
        n_rows,
        num_blocks,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
        APPLY_GELU: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DW: tl.constexpr,
        NEED_DB: tl.constexpr,
        NEED_DDX_SUM: tl.constexpr,
    ):
        """Persistent zero-atomic fused LayerNorm (+ optional exact GELU + optional `sum(dx)`) backward kernel."""
        pid = tl.program_id(0).to(tl.int64)
        rows_per_block = (n_rows + num_blocks - 1) // num_blocks
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)

        c = tl.arange(0, BLOCK_W)
        cm = c < W
        w = tl.load(w_ptr + c, mask=cm, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + c, mask=cm, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        ddx_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

        inv_w: tl.constexpr = 1.0 / float(W)
        inv_sqrt2: tl.constexpr = 0.7071067811865475
        inv_sqrt2pi: tl.constexpr = 0.3989422804014327
        r_offs = tl.arange(0, BLOCK_R).to(tl.int64)

        r_base = row_start
        while r_base < row_end:
            r = r_base + r_offs
            rm = r < row_end
            m2 = rm[:, None] & cm[None, :]
            off2 = r[:, None] * W + c[None, :]

            x = tl.load(x_ptr + off2, mask=m2, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + off2, mask=m2, other=0.0).to(tl.float32)
            mean = tl.load(mean_ptr + r, mask=rm, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r, mask=rm, other=0.0).to(tl.float32)

            x_hat = tl.where(m2, (x - mean[:, None]) * rstd[:, None], 0.0)
            if APPLY_GELU:
                y = x_hat * w[None, :] + b[None, :]
                cdf = 0.5 * (1.0 + tl.erf(y * inv_sqrt2))
                pdf = inv_sqrt2pi * tl.exp(-0.5 * y * y)
                dy = dout * (cdf + y * pdf)
            else:
                dy = dout

            if NEED_DW:
                dw_acc += tl.sum(tl.where(m2, dy * x_hat, 0.0), axis=0)
            if NEED_DB:
                db_acc += tl.sum(tl.where(m2, dy, 0.0), axis=0)
            if NEED_DX:
                wdy = tl.where(m2, dy * w[None, :], 0.0)
                c1 = tl.sum(wdy * x_hat, axis=1) * inv_w
                c2 = tl.sum(wdy, axis=1) * inv_w
                dx = (wdy - (x_hat * c1[:, None] + c2[:, None])) * rstd[:, None]
                tl.store(dx_ptr + off2, dx, mask=m2)
                if NEED_DDX_SUM:
                    ddx_acc += tl.sum(tl.where(m2, dx, 0.0), axis=0)

            r_base += BLOCK_R

        if NEED_DW:
            tl.store(part_dw_ptr + pid * W + c, dw_acc, mask=cm)
        if NEED_DB:
            tl.store(part_db_ptr + pid * W + c, db_acc, mask=cm)
        if NEED_DDX_SUM:
            tl.store(part_ddx_ptr + pid * W + c, ddx_acc, mask=cm)

    # -----------------------------------------------------------------------
    # 6. Fused `Linear(D_in<=32, W) + LayerNorm(W) + GELU` (Zero x_lin / dx_lin HBM)
    # -----------------------------------------------------------------------

    @triton.jit
    def _linear_ln_gelu_fwd_kernel(
        x_ptr,
        w0_ptr,
        b0_ptr,
        ln_w_ptr,
        ln_b_ptr,
        out_ptr,
        mean_ptr,
        rstd_ptr,
        n_rows,
        eps,
        D_IN: tl.constexpr,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_IN: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        SAVE_STATS: tl.constexpr,
    ):
        """Fuses `Linear(D_IN, W) -> LayerNorm(W) -> GELU()` in registers without saving `(N, W)` `x_lin`."""
        r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        d = tl.arange(0, BLOCK_IN)
        c = tl.arange(0, BLOCK_W)
        rm = r < n_rows
        dm = d < D_IN
        cm = c < W
        m_in = rm[:, None] & dm[None, :]
        m_w0 = dm[:, None] & cm[None, :]
        m_out = rm[:, None] & cm[None, :]

        # `w0` has PyTorch `nn.Linear` shape `(W, D_IN)` -> load transposed as `(BLOCK_IN, BLOCK_W)`.
        x_in = tl.load(x_ptr + r[:, None] * D_IN + d[None, :], mask=m_in, other=0.0)
        w0 = tl.load(w0_ptr + c[None, :] * D_IN + d[:, None], mask=m_w0, other=0.0)
        b0 = tl.load(b0_ptr + c, mask=cm, other=0.0).to(tl.float32)
        ln_w = tl.load(ln_w_ptr + c, mask=cm, other=0.0).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + c, mask=cm, other=0.0).to(tl.float32)

        if USE_BF16_DOT:
            acc = tl.dot(x_in.to(tl.bfloat16), w0.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc = tl.dot(x_in.to(tl.float32), w0.to(tl.float32), input_precision="ieee")

        x_lin = tl.where(m_out, acc + b0[None, :], 0.0)
        inv_w: tl.constexpr = 1.0 / float(W)
        mean = tl.sum(x_lin, axis=1) * inv_w
        diff = tl.where(m_out, x_lin - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) * inv_w
        rstd = tl.rsqrt(var + eps)
        y = diff * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
        inv_sqrt2: tl.constexpr = 0.7071067811865475
        out = y * (0.5 * (1.0 + tl.erf(y * inv_sqrt2)))

        tl.store(out_ptr + r[:, None] * W + c[None, :], out, mask=m_out)
        if SAVE_STATS:
            tl.store(mean_ptr + r, mean, mask=rm)
            tl.store(rstd_ptr + r, rstd, mask=rm)

    @triton.jit
    def _linear_ln_gelu_bwd_kernel(
        x_ptr,
        w0_ptr,
        b0_ptr,
        ln_w_ptr,
        ln_b_ptr,
        mean_ptr,
        rstd_ptr,
        dout_ptr,
        dx_in_ptr,
        part_dw0_ptr,
        part_db0_ptr,
        part_dlnw_ptr,
        part_dlnb_ptr,
        n_rows,
        num_blocks,
        D_IN: tl.constexpr,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_IN: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DW0: tl.constexpr,
        NEED_DB0: tl.constexpr,
        NEED_DLNW: tl.constexpr,
        NEED_DLNB: tl.constexpr,
    ):
        """Persistent zero-atomic backward for `Linear(D_IN, W) -> LayerNorm(W) -> GELU()`."""
        pid = tl.program_id(0).to(tl.int64)
        rows_per_block = (n_rows + num_blocks - 1) // num_blocks
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)

        d = tl.arange(0, BLOCK_IN)
        c = tl.arange(0, BLOCK_W)
        dm = d < D_IN
        cm = c < W
        m_w0 = dm[:, None] & cm[None, :]

        w0 = tl.load(w0_ptr + c[None, :] * D_IN + d[:, None], mask=m_w0, other=0.0)
        b0 = tl.load(b0_ptr + c, mask=cm, other=0.0).to(tl.float32)
        ln_w = tl.load(ln_w_ptr + c, mask=cm, other=0.0).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + c, mask=cm, other=0.0).to(tl.float32)

        dw0_acc = tl.zeros((BLOCK_IN, BLOCK_W), dtype=tl.float32)
        db0_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        dlnw_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        dlnb_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

        inv_w: tl.constexpr = 1.0 / float(W)
        inv_sqrt2: tl.constexpr = 0.7071067811865475
        inv_sqrt2pi: tl.constexpr = 0.3989422804014327
        r_offs = tl.arange(0, BLOCK_R).to(tl.int64)

        r_base = row_start
        while r_base < row_end:
            r = r_base + r_offs
            rm = r < row_end
            m_in = rm[:, None] & dm[None, :]
            m_out = rm[:, None] & cm[None, :]

            x_in = tl.load(x_ptr + r[:, None] * D_IN + d[None, :], mask=m_in, other=0.0)
            dout = tl.load(dout_ptr + r[:, None] * W + c[None, :], mask=m_out, other=0.0).to(
                tl.float32
            )
            mean = tl.load(mean_ptr + r, mask=rm, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r, mask=rm, other=0.0).to(tl.float32)

            if USE_BF16_DOT:
                acc = tl.dot(x_in.to(tl.bfloat16), w0.to(tl.bfloat16), out_dtype=tl.float32)
            else:
                acc = tl.dot(x_in.to(tl.float32), w0.to(tl.float32), input_precision="ieee")
            x_lin = acc + b0[None, :]
            x_hat = tl.where(m_out, (x_lin - mean[:, None]) * rstd[:, None], 0.0)
            y = x_hat * ln_w[None, :] + ln_b[None, :]
            cdf = 0.5 * (1.0 + tl.erf(y * inv_sqrt2))
            pdf = inv_sqrt2pi * tl.exp(-0.5 * y * y)
            dy = dout * (cdf + y * pdf)

            if NEED_DLNW:
                dlnw_acc += tl.sum(tl.where(m_out, dy * x_hat, 0.0), axis=0)
            if NEED_DLNB:
                dlnb_acc += tl.sum(tl.where(m_out, dy, 0.0), axis=0)

            wdy = tl.where(m_out, dy * ln_w[None, :], 0.0)
            c1 = tl.sum(wdy * x_hat, axis=1) * inv_w
            c2 = tl.sum(wdy, axis=1) * inv_w
            dx_lin = tl.where(
                m_out, (wdy - (x_hat * c1[:, None] + c2[:, None])) * rstd[:, None], 0.0
            )

            if NEED_DB0:
                db0_acc += tl.sum(dx_lin, axis=0)
            if NEED_DW0:
                if USE_BF16_DOT:
                    dw0_acc += tl.dot(
                        tl.trans(x_in.to(tl.bfloat16)), dx_lin.to(tl.bfloat16), out_dtype=tl.float32
                    )
                else:
                    dw0_acc += tl.dot(tl.trans(x_in.to(tl.float32)), dx_lin, input_precision="ieee")
            if NEED_DX:
                if USE_BF16_DOT:
                    dx_in = tl.dot(
                        dx_lin.to(tl.bfloat16), tl.trans(w0.to(tl.bfloat16)), out_dtype=tl.float32
                    )
                else:
                    dx_in = tl.dot(dx_lin, tl.trans(w0.to(tl.float32)), input_precision="ieee")
                tl.store(dx_in_ptr + r[:, None] * D_IN + d[None, :], dx_in, mask=m_in)

            r_base += BLOCK_R

        if NEED_DW0:
            tl.store(part_dw0_ptr + (pid * D_IN + d[:, None]) * W + c[None, :], dw0_acc, mask=m_w0)
        if NEED_DB0:
            tl.store(part_db0_ptr + pid * W + c, db0_acc, mask=cm)
        if NEED_DLNW:
            tl.store(part_dlnw_ptr + pid * W + c, dlnw_acc, mask=cm)
        if NEED_DLNB:
            tl.store(part_dlnb_ptr + pid * W + c, dlnb_acc, mask=cm)

    # -----------------------------------------------------------------------
    # 7. Split-Plane Edge GEMMs & Contiguous-Plane Merged-SNV Graph Aggregation
    # -----------------------------------------------------------------------

    @triton.jit
    def _split_plane_edge_fwd_kernel(
        h_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        n_edges,
        W: tl.constexpr,
        S: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Reads `h_edge (E, W)` ONCE and writes `S` contiguous `(E, W)` planes `out[s, e, w]`."""
        pid = tl.program_id(0).to(tl.int64)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        c = tl.arange(0, BLOCK_W)
        em = e < n_edges
        cm = c < W
        m = em[:, None] & cm[None, :]
        h_raw = tl.load(h_ptr + e[:, None] * W + c[None, :], mask=m, other=0.0)
        h = h_raw.to(tl.bfloat16) if USE_BF16_DOT else h_raw.to(tl.float32)

        mw = cm[:, None] & cm[None, :]
        plane_stride = n_edges.to(tl.int64) * W
        for s in tl.static_range(S):
            ws_base = s * W * W
            w_raw = tl.load(w_ptr + ws_base + c[None, :] * W + c[:, None], mask=mw, other=0.0)
            b_s = tl.load(b_ptr + s * W + c, mask=cm, other=0.0).to(tl.float32)
            if USE_BF16_DOT:
                y = tl.dot(h, w_raw.to(tl.bfloat16), out_dtype=tl.float32) + b_s[None, :]
            else:
                y = tl.dot(h, w_raw.to(tl.float32), input_precision="ieee") + b_s[None, :]
            tl.store(out_ptr + s * plane_stride + e[:, None] * W + c[None, :], y, mask=m)

    @triton.jit
    def _split_plane_dh_kernel(
        d_all_ptr,
        w_ptr,
        dh_ptr,
        n_edges,
        W: tl.constexpr,
        S: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Reads `S` contiguous `(E, W)` planes `d_all[s]` ONCE and accumulates `dh = sum_s d_all[s] @ W[s]`."""
        pid = tl.program_id(0).to(tl.int64)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        c = tl.arange(0, BLOCK_W)
        em = e < n_edges
        cm = c < W
        m = em[:, None] & cm[None, :]
        mw = cm[:, None] & cm[None, :]
        plane_stride = n_edges.to(tl.int64) * W
        acc = tl.zeros((BLOCK_E, BLOCK_W), dtype=tl.float32)
        for s in tl.static_range(S):
            d_raw = tl.load(
                d_all_ptr + s * plane_stride + e[:, None] * W + c[None, :], mask=m, other=0.0
            )
            w_raw = tl.load(w_ptr + s * W * W + c[:, None] * W + c[None, :], mask=mw, other=0.0)
            if USE_BF16_DOT:
                acc = tl.dot(
                    d_raw.to(tl.bfloat16), w_raw.to(tl.bfloat16), acc=acc, out_dtype=tl.float32
                )
            else:
                acc = tl.dot(
                    d_raw.to(tl.float32), w_raw.to(tl.float32), acc=acc, input_precision="ieee"
                )
        tl.store(dh_ptr + e[:, None] * W + c[None, :], acc, mask=m)

    @triton.jit
    def _split_plane_dw_kernel(
        d_all_ptr,
        h_ptr,
        part_dw_ptr,
        n_edges,
        num_blocks,
        W: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Persistent split-K `dw[s] = d_all[s].T @ h` over contiguous planes `pid_s`."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        rows_per_block = (n_edges + num_blocks - 1) // num_blocks
        e_start = pid_b * rows_per_block
        e_end = tl.minimum(e_start + rows_per_block, n_edges)
        c = tl.arange(0, BLOCK_W)
        cm = c < W
        plane_off = pid_s * n_edges.to(tl.int64) * W
        acc = tl.zeros((BLOCK_W, BLOCK_W), dtype=tl.float32)
        e_offs = tl.arange(0, BLOCK_E).to(tl.int64)
        e_base = e_start
        while e_base < e_end:
            e = e_base + e_offs
            em = e < e_end
            m = em[:, None] & cm[None, :]
            d_raw = tl.load(d_all_ptr + plane_off + e[:, None] * W + c[None, :], mask=m, other=0.0)
            h_raw = tl.load(h_ptr + e[:, None] * W + c[None, :], mask=m, other=0.0)
            if USE_BF16_DOT:
                acc = tl.dot(
                    tl.trans(d_raw.to(tl.bfloat16)),
                    h_raw.to(tl.bfloat16),
                    acc=acc,
                    out_dtype=tl.float32,
                )
            else:
                acc = tl.dot(
                    tl.trans(d_raw.to(tl.float32)),
                    h_raw.to(tl.float32),
                    acc=acc,
                    input_precision="ieee",
                )
            e_base += BLOCK_E
        out_off = (pid_s * num_blocks + pid_b) * W * W
        tl.store(
            part_dw_ptr + out_off + c[:, None] * W + c[None, :],
            acc,
            mask=(cm[:, None] & cm[None, :]),
        )

    @triton.jit
    def _local_graph_aggr_cat_fwd_kernel(
        nodes_ptr,
        snv_ptr,
        e_ptr,
        eb_ptr,
        indices_ptr,
        valid_or_eid_ptr,
        missing_mean_ptr,
        out_cat_ptr,
        out_win_mask_ptr,
        out_cnt_ptr,
        W: tl.constexpr,
        K: tl.constexpr,
        BLOCK_W: tl.constexpr,
        IS_COMPACT: tl.constexpr,
        HAS_MISSING: tl.constexpr,
        SAVE_WIN_MASK: tl.constexpr,
        WIN_MASK_U8: tl.constexpr,
        SAVE_CNT: tl.constexpr,
    ):
        """Fused gated Mean+Max reading packed `snv (N,3W)` and contiguous `e`/`eb (E,W)`, writing `[nodes,mean,max]`."""
        row = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1)
        c = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        cm = c < W

        row_w_off = row * W + c
        nodes_i = tl.load(nodes_ptr + row_w_off, mask=cm, other=0.0)
        src_i = tl.load(snv_ptr + row * (3 * W) + c, mask=cm, other=0.0).to(tl.float32)

        sum_m = tl.zeros((BLOCK_W,), dtype=tl.float32)
        max_m = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        win_mask = tl.zeros((BLOCK_W,), dtype=tl.int32)
        cnt = 0

        idx_base = row * K
        for k in tl.static_range(K):
            if IS_COMPACT:
                e_idx = tl.load(valid_or_eid_ptr + idx_base + k).to(tl.int64)
                v_k = e_idx >= 0
            else:
                v_k = tl.load(valid_or_eid_ptr + idx_base + k) != 0
                e_idx = idx_base + k

            if v_k:
                j = tl.load(indices_ptr + idx_base + k).to(tl.int64)
                j3 = j * (3 * W) + c
                nbr_j = tl.load(snv_ptr + j3 + W, mask=cm, other=0.0).to(tl.float32)
                val_j = tl.load(snv_ptr + j3 + 2 * W, mask=cm, other=0.0).to(tl.float32)
                e_off = e_idx * W + c
                e_vec = tl.load(e_ptr + e_off, mask=cm, other=0.0).to(tl.float32)
                eb_vec = tl.load(eb_ptr + e_off, mask=cm, other=0.0).to(tl.float32)

                gate = tl.sigmoid(src_i + nbr_j + eb_vec)
                msg = gate * (val_j + e_vec)
                sum_m += msg
                cnt += 1

                if SAVE_WIN_MASK:
                    is_gt = msg > max_m
                    is_eq = msg == max_m
                    bit = 1 << k
                    win_mask = tl.where(is_gt, bit, tl.where(is_eq, win_mask | bit, win_mask))
                    max_m = tl.where(is_gt, msg, max_m)
                else:
                    max_m = tl.maximum(max_m, msg)

        if cnt > 0:
            mean_out = sum_m * (1.0 / cnt.to(tl.float32))
            max_out = max_m
        else:
            if HAS_MISSING:
                mean_out = tl.load(missing_mean_ptr + c, mask=cm, other=0.0).to(tl.float32)
            else:
                mean_out = tl.zeros((BLOCK_W,), dtype=tl.float32)
            max_out = tl.zeros((BLOCK_W,), dtype=tl.float32)

        cat_base = row * (3 * W) + c
        tl.store(out_cat_ptr + cat_base, nodes_i, mask=cm)
        tl.store(out_cat_ptr + cat_base + W, mean_out, mask=cm)
        tl.store(out_cat_ptr + cat_base + 2 * W, max_out, mask=cm)
        if SAVE_WIN_MASK:
            if WIN_MASK_U8:
                tl.store(out_win_mask_ptr + row_w_off, win_mask.to(tl.uint8), mask=cm)
            else:
                tl.store(out_win_mask_ptr + row_w_off, win_mask, mask=cm)
        if SAVE_CNT:  # noqa: SIM102
            if pid_w == 0:
                tl.store(out_cnt_ptr + row, cnt.to(tl.uint8))

    @triton.jit
    def _local_graph_aggr_cat_bwd_kernel(
        snv_ptr,
        e_ptr,
        eb_ptr,
        indices_ptr,
        valid_or_eid_ptr,
        win_mask_ptr,
        cnt_ptr,
        d_mm_ptr,
        d_snv_out_ptr,
        d_nbr_f32_ptr,
        d_val_f32_ptr,
        d_e_ptr,
        d_eb_ptr,
        row_offset,
        W: tl.constexpr,
        K: tl.constexpr,
        BLOCK_W: tl.constexpr,
        IS_COMPACT: tl.constexpr,
        ACCUM_D_EDGES: tl.constexpr,
    ):
        """Backward for contiguous-plane graph aggregation: writes `d_src` into `d_snv[:, :W]`, L2-chunked atomics."""
        row = row_offset + tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        cm = c < W
        row_w_off = row * W + c
        idx_base = row * K

        cnt = tl.load(cnt_ptr + row).to(tl.int32)
        if cnt == 0:
            zero_vec = tl.zeros((BLOCK_W,), dtype=tl.float32)
            tl.store(d_snv_out_ptr + row * (3 * W) + c, zero_vec, mask=cm)
            if not IS_COMPACT:
                for k in tl.static_range(K):
                    e_off = (idx_base + k) * W + c
                    if not ACCUM_D_EDGES:
                        tl.store(d_e_ptr + e_off, zero_vec, mask=cm)
                    tl.store(d_eb_ptr + e_off, zero_vec, mask=cm, eviction_policy="evict_first")
            return

        src_i = tl.load(snv_ptr + row * (3 * W) + c, mask=cm, other=0.0).to(tl.float32)
        g_mean = tl.load(d_mm_ptr + row * (2 * W) + c, mask=cm, other=0.0).to(tl.float32)
        g_max = tl.load(d_mm_ptr + row * (2 * W) + W + c, mask=cm, other=0.0).to(tl.float32)
        wm = tl.load(win_mask_ptr + row_w_off, mask=cm, other=0).to(tl.int32)

        n_ties = tl.zeros((BLOCK_W,), dtype=tl.int32)
        for k in tl.static_range(K):
            n_ties += (wm >> k) & 1

        dm_mean = g_mean * (1.0 / cnt.to(tl.float32))
        dm_max_share = tl.where(n_ties > 0, g_max / tl.maximum(n_ties, 1).to(tl.float32), 0.0)
        d_src = tl.zeros((BLOCK_W,), dtype=tl.float32)
        zero_vec = tl.zeros((BLOCK_W,), dtype=tl.float32)

        for k in tl.static_range(K):
            if IS_COMPACT:
                e_idx = tl.load(valid_or_eid_ptr + idx_base + k).to(tl.int64)
                v_k = e_idx >= 0
            else:
                v_k = tl.load(valid_or_eid_ptr + idx_base + k) != 0
                e_idx = idx_base + k

            if v_k:
                j = tl.load(indices_ptr + idx_base + k).to(tl.int64)
                j_loc_w_off = (j - row_offset) * W + c
                j3 = j * (3 * W) + c
                e_off = e_idx * W + c

                nbr_j = tl.load(snv_ptr + j3 + W, mask=cm, other=0.0).to(tl.float32)
                val_j = tl.load(snv_ptr + j3 + 2 * W, mask=cm, other=0.0).to(tl.float32)
                e_vec = tl.load(e_ptr + e_off, mask=cm, other=0.0).to(tl.float32)
                eb_vec = tl.load(
                    eb_ptr + e_off, mask=cm, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)

                gate = tl.sigmoid(src_i + nbr_j + eb_vec)
                u_val = val_j + e_vec

                is_win = ((wm >> k) & 1) != 0
                dm = dm_mean + tl.where(is_win, dm_max_share, 0.0)
                du = dm * gate
                dz = dm * u_val * gate * (1.0 - gate)

                d_src += dz
                tl.store(d_eb_ptr + e_off, dz, mask=cm, eviction_policy="evict_first")
                if ACCUM_D_EDGES:
                    prev_de = tl.load(d_e_ptr + e_off, mask=cm, other=0.0).to(tl.float32)
                    tl.store(d_e_ptr + e_off, prev_de + du, mask=cm)
                else:
                    tl.store(d_e_ptr + e_off, du, mask=cm)

                tl.atomic_add(d_nbr_f32_ptr + j_loc_w_off, dz, mask=cm, sem="relaxed")
                tl.atomic_add(d_val_f32_ptr + j_loc_w_off, du, mask=cm, sem="relaxed")
            else:  # noqa: PLR5501
                if not IS_COMPACT:
                    e_off = e_idx * W + c
                    if not ACCUM_D_EDGES:
                        tl.store(d_e_ptr + e_off, zero_vec, mask=cm)
                    tl.store(d_eb_ptr + e_off, zero_vec, mask=cm, eviction_policy="evict_first")

        tl.store(d_snv_out_ptr + row * (3 * W) + c, d_src, mask=cm)

    @triton.jit
    def _local_graph_aggr_vec2d_fwd_kernel(
        nodes_ptr,
        snv_ptr,
        e_ptr,
        eb_ptr,
        indices_ptr,
        valid_or_eid_ptr,
        missing_mean_ptr,
        out_cat_ptr,
        out_win_mask_ptr,
        out_cnt_ptr,
        W: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_W: tl.constexpr,
        IS_COMPACT: tl.constexpr,
        HAS_MISSING: tl.constexpr,
        SAVE_WIN_MASK: tl.constexpr,
        WIN_MASK_U8: tl.constexpr,
        SAVE_CNT: tl.constexpr,
    ):
        """Branchless 2D-vectorized `(K_PAD, BLOCK_W)` gated Mean+Max over contiguous `e`/`eb` & packed `snv`."""
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, K_PAD)
        km = k < K
        c = tl.arange(0, BLOCK_W)
        cm = c < W
        idx_base = row * K
        pos_k = idx_base + k.to(tl.int64)

        if IS_COMPACT:
            e_raw = tl.load(valid_or_eid_ptr + pos_k, mask=km, other=-1).to(tl.int64)
            v_k = km & (e_raw >= 0)
            e_idx = tl.where(v_k, e_raw, 0)
        else:
            v_k = km & (tl.load(valid_or_eid_ptr + pos_k, mask=km, other=0) != 0)
            e_idx = pos_k

        j_k = tl.load(indices_ptr + pos_k, mask=v_k, other=0).to(tl.int64)
        m_kw = v_k[:, None] & cm[None, :]

        nodes_i = tl.load(nodes_ptr + row * W + c, mask=cm, other=0.0)
        src_i = tl.load(snv_ptr + row * (3 * W) + c, mask=cm, other=0.0).to(tl.float32)

        j3 = j_k[:, None] * (3 * W) + c[None, :]
        nbr_k = tl.load(snv_ptr + j3 + W, mask=m_kw, other=0.0).to(tl.float32)
        val_k = tl.load(snv_ptr + j3 + 2 * W, mask=m_kw, other=0.0).to(tl.float32)
        e_off = e_idx[:, None] * W + c[None, :]
        e_k = tl.load(e_ptr + e_off, mask=m_kw, other=0.0).to(tl.float32)
        eb_k = tl.load(eb_ptr + e_off, mask=m_kw, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        gate = tl.sigmoid(src_i[None, :] + nbr_k + eb_k)
        msg = gate * (val_k + e_k)

        cnt = tl.sum(v_k.to(tl.int32), axis=0)
        has_any = cnt > 0
        mean_raw = tl.sum(tl.where(m_kw, msg, 0.0), axis=0) * (
            1.0 / tl.maximum(cnt, 1).to(tl.float32)
        )
        if HAS_MISSING:
            miss_vec = tl.load(missing_mean_ptr + c, mask=cm, other=0.0).to(tl.float32)
            mean_out = tl.where(has_any, mean_raw, miss_vec)
        else:
            mean_out = tl.where(has_any, mean_raw, 0.0)
        max_raw = tl.max(tl.where(m_kw, msg, float("-inf")), axis=0)
        max_out = tl.where(has_any, max_raw, 0.0)

        cat_base = row * (3 * W) + c
        tl.store(out_cat_ptr + cat_base, nodes_i, mask=cm)
        tl.store(out_cat_ptr + cat_base + W, mean_out, mask=cm)
        tl.store(out_cat_ptr + cat_base + 2 * W, max_out, mask=cm)
        if SAVE_WIN_MASK:
            wm = tl.sum(tl.where(m_kw & (msg == max_raw[None, :]), (1 << k)[:, None], 0), axis=0)
            if WIN_MASK_U8:
                tl.store(out_win_mask_ptr + row * W + c, wm.to(tl.uint8), mask=cm)
            else:
                tl.store(out_win_mask_ptr + row * W + c, wm, mask=cm)
        if SAVE_CNT:
            tl.store(out_cnt_ptr + row, cnt.to(tl.uint8))

    @triton.jit
    def _local_graph_aggr_vec2d_bwd_kernel(
        snv_ptr,
        e_ptr,
        eb_ptr,
        indices_ptr,
        valid_or_eid_ptr,
        win_mask_ptr,
        cnt_ptr,
        d_mm_ptr,
        d_snv_out_ptr,
        d_nbr_f32_ptr,
        d_val_f32_ptr,
        d_e_ptr,
        d_eb_ptr,
        row_offset,
        W: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_W: tl.constexpr,
        IS_COMPACT: tl.constexpr,
        ACCUM_D_EDGES: tl.constexpr,
    ):
        """Branchless 2D-vectorized `(K_PAD, BLOCK_W)` backward with L2-chunked `d_nbr`/`d_val` & selective evict."""
        row = row_offset + tl.program_id(0).to(tl.int64)
        k = tl.arange(0, K_PAD)
        km = k < K
        c = tl.arange(0, BLOCK_W)
        cm = c < W
        idx_base = row * K
        pos_k = idx_base + k.to(tl.int64)
        m_km_c = km[:, None] & cm[None, :]

        cnt = tl.load(cnt_ptr + row).to(tl.int32)
        if cnt == 0:
            tl.store(
                d_snv_out_ptr + row * (3 * W) + c, tl.zeros((BLOCK_W,), dtype=tl.float32), mask=cm
            )
            if not IS_COMPACT:
                e_off0 = pos_k[:, None] * W + c[None, :]
                z2 = tl.zeros((K_PAD, BLOCK_W), dtype=tl.float32)
                if not ACCUM_D_EDGES:
                    tl.store(d_e_ptr + e_off0, z2, mask=m_km_c)
                tl.store(d_eb_ptr + e_off0, z2, mask=m_km_c, eviction_policy="evict_first")
            return

        if IS_COMPACT:
            e_raw = tl.load(valid_or_eid_ptr + pos_k, mask=km, other=-1).to(tl.int64)
            v_k = km & (e_raw >= 0)
            e_idx = tl.where(v_k, e_raw, 0)
        else:
            v_k = km & (tl.load(valid_or_eid_ptr + pos_k, mask=km, other=0) != 0)
            e_idx = pos_k

        j_k = tl.load(indices_ptr + pos_k, mask=v_k, other=0).to(tl.int64)
        m_kw = v_k[:, None] & cm[None, :]
        e_off = e_idx[:, None] * W + c[None, :]

        src_i = tl.load(snv_ptr + row * (3 * W) + c, mask=cm, other=0.0).to(tl.float32)
        g_mean = tl.load(d_mm_ptr + row * (2 * W) + c, mask=cm, other=0.0).to(tl.float32)
        g_max = tl.load(d_mm_ptr + row * (2 * W) + W + c, mask=cm, other=0.0).to(tl.float32)
        wm = tl.load(win_mask_ptr + row * W + c, mask=cm, other=0).to(tl.int32)

        is_win = km[:, None] & (((wm[None, :] >> k[:, None]) & 1) != 0)
        n_ties = tl.sum(is_win.to(tl.int32), axis=0)
        dm_mean = g_mean * (1.0 / cnt.to(tl.float32))
        dm_max_share = tl.where(n_ties > 0, g_max / tl.maximum(n_ties, 1).to(tl.float32), 0.0)
        dm = dm_mean[None, :] + tl.where(is_win, dm_max_share[None, :], 0.0)

        j3 = j_k[:, None] * (3 * W) + c[None, :]
        nbr_k = tl.load(snv_ptr + j3 + W, mask=m_kw, other=0.0).to(tl.float32)
        val_k = tl.load(snv_ptr + j3 + 2 * W, mask=m_kw, other=0.0).to(tl.float32)
        e_k = tl.load(e_ptr + e_off, mask=m_kw, other=0.0).to(tl.float32)
        eb_k = tl.load(eb_ptr + e_off, mask=m_kw, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        gate = tl.sigmoid(src_i[None, :] + nbr_k + eb_k)
        du = tl.where(m_kw, dm * gate, 0.0)
        dz = tl.where(m_kw, dm * (val_k + e_k) * gate * (1.0 - gate), 0.0)

        tl.store(d_snv_out_ptr + row * (3 * W) + c, tl.sum(dz, axis=0), mask=cm)
        if IS_COMPACT:
            tl.store(d_eb_ptr + e_off, dz, mask=m_kw, eviction_policy="evict_first")
            if ACCUM_D_EDGES:
                prev_de = tl.load(d_e_ptr + e_off, mask=m_kw, other=0.0).to(tl.float32)
                tl.store(d_e_ptr + e_off, prev_de + du, mask=m_kw)
            else:
                tl.store(d_e_ptr + e_off, du, mask=m_kw)
        else:
            tl.store(d_eb_ptr + e_off, dz, mask=m_km_c, eviction_policy="evict_first")
            if ACCUM_D_EDGES:
                prev_de = tl.load(d_e_ptr + e_off, mask=m_kw, other=0.0).to(tl.float32)
                tl.store(d_e_ptr + e_off, prev_de + du, mask=m_kw)
            else:
                tl.store(d_e_ptr + e_off, du, mask=m_km_c)

        j_loc = j_k - row_offset
        tl.atomic_add(d_nbr_f32_ptr + j_loc[:, None] * W + c[None, :], dz, mask=m_kw, sem="relaxed")
        tl.atomic_add(d_val_f32_ptr + j_loc[:, None] * W + c[None, :], du, mask=m_kw, sem="relaxed")

    @triton.jit
    def _cast_zero_sum_nbr_val_kernel(
        d_snv_out_ptr,
        d_nbr_f32_ptr,
        d_val_f32_ptr,
        part_db_eb_ptr,
        part_db_val_ptr,
        n_nodes,
        num_blocks,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
        DO_ZERO: tl.constexpr,
        SUM_DB_EB: tl.constexpr,
        SUM_DB_VAL: tl.constexpr,
        ACCUM_PARTS: tl.constexpr,
    ):
        """Fuses `d_nbr_f32 -> d_snv[:, W:2W]`, `d_val_f32 -> d_snv[:, 2W:3W]`, zeroing, and chunk-accum bias sums."""
        pid = tl.program_id(0).to(tl.int64)
        rows_per_block = (n_nodes + num_blocks - 1) // num_blocks
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_nodes)

        c = tl.arange(0, BLOCK_W)
        cm = c < W
        r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
        db_eb = tl.zeros((BLOCK_W,), dtype=tl.float32)
        db_val = tl.zeros((BLOCK_W,), dtype=tl.float32)
        z = tl.zeros((BLOCK_R, BLOCK_W), dtype=tl.float32)

        r_base = row_start
        while r_base < row_end:
            r = r_base + r_offs
            rm = r < row_end
            m2 = rm[:, None] & cm[None, :]
            rw = r[:, None] * W + c[None, :]
            s_base = r[:, None] * (3 * W) + c[None, :]

            dn = tl.load(d_nbr_f32_ptr + rw, mask=m2, other=0.0)
            dv = tl.load(d_val_f32_ptr + rw, mask=m2, other=0.0)
            tl.store(d_snv_out_ptr + s_base + W, dn, mask=m2)
            tl.store(d_snv_out_ptr + s_base + 2 * W, dv, mask=m2)
            if SUM_DB_EB:
                db_eb += tl.sum(tl.where(m2, dn, 0.0), axis=0)
            if SUM_DB_VAL:
                db_val += tl.sum(tl.where(m2, dv, 0.0), axis=0)
            if DO_ZERO:
                tl.store(d_nbr_f32_ptr + rw, z, mask=m2)
                tl.store(d_val_f32_ptr + rw, z, mask=m2)
            r_base += BLOCK_R

        if SUM_DB_EB:
            if ACCUM_PARTS:
                prev_eb = tl.load(part_db_eb_ptr + pid * W + c, mask=cm, other=0.0)
                tl.store(part_db_eb_ptr + pid * W + c, prev_eb + db_eb, mask=cm)
            else:
                tl.store(part_db_eb_ptr + pid * W + c, db_eb, mask=cm)
        if SUM_DB_VAL:
            if ACCUM_PARTS:
                prev_val = tl.load(part_db_val_ptr + pid * W + c, mask=cm, other=0.0)
                tl.store(part_db_val_ptr + pid * W + c, prev_val + db_val, mask=cm)
            else:
                tl.store(part_db_val_ptr + pid * W + c, db_val, mask=cm)

    # -----------------------------------------------------------------------
    # 8. Fused Strictly-FP32 Geometry Feature Kernels (Normals, SDF, Point, Relative, Edges)
    # -----------------------------------------------------------------------

    @triton.jit
    def _box_sdf_scalar(x, y, z, lox, loy, loz, hix, hiy, hiz):
        qx = tl.maximum(lox - x, x - hix)
        qy = tl.maximum(loy - y, y - hiy)
        qz = tl.maximum(loz - z, z - hiz)
        px = tl.maximum(qx, 0.0)
        py = tl.maximum(qy, 0.0)
        pz = tl.maximum(qz, 0.0)
        outside = tl.sqrt_rn(px * px + py * py + pz * pz)
        inside = tl.minimum(tl.maximum(qx, tl.maximum(qy, qz)), 0.0)
        return outside + inside

    @triton.jit
    def _gehgn_node_geom_kernel(
        xyz_ptr,
        inner_ptr,
        outer_ptr,
        cand_ptr,
        width_ptr,
        depth_ptr,
        origin_ptr,
        view_ptr,
        rot_ptr,
        knn_idx_ptr,
        knn_dist_ptr,
        out_normal_ptr,
        out_near_ptr,
        out_point_ptr,
        out_rel_ptr,
        n_nodes,
        KNN_K: tl.constexpr,
        K_PCA: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Strictly FP32 fused analytical 3x3 PCA normals + 4-box SDFs + 18-D point + (4,6) relative."""
        n = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        vn = n < n_nodes

        x = tl.load(xyz_ptr + n * 3 + 0, mask=vn, other=0.0).to(tl.float32)
        y = tl.load(xyz_ptr + n * 3 + 1, mask=vn, other=0.0).to(tl.float32)
        z = tl.load(xyz_ptr + n * 3 + 2, mask=vn, other=0.0).to(tl.float32)
        inner_f = tl.load(inner_ptr + n, mask=vn, other=0.0).to(tl.float32)
        outer_f = tl.load(outer_ptr + n, mask=vn, other=0.0).to(tl.float32)

        b = tl.load(cand_ptr + n, mask=vn, other=0).to(tl.int64)
        w = tl.load(width_ptr + b, mask=vn, other=0.05).to(tl.float32)
        d = tl.load(depth_ptr + b, mask=vn, other=0.02).to(tl.float32)

        ox = tl.load(origin_ptr + b * 3 + 0, mask=vn, other=0.0).to(tl.float32)
        oy = tl.load(origin_ptr + b * 3 + 1, mask=vn, other=0.0).to(tl.float32)
        oz = tl.load(origin_ptr + b * 3 + 2, mask=vn, other=0.0).to(tl.float32)
        vy = tl.load(view_ptr + b * 3 + 1, mask=vn, other=0.0).to(tl.float32)
        vz = tl.load(view_ptr + b * 3 + 2, mask=vn, other=0.0).to(tl.float32)

        # --- Analytical 3x3 PCA normal from first K_PCA neighbors ---
        mx = tl.zeros((BLOCK_N,), dtype=tl.float32)
        my = tl.zeros((BLOCK_N,), dtype=tl.float32)
        mz = tl.zeros((BLOCK_N,), dtype=tl.float32)
        vcnt = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k in tl.static_range(K_PCA):
            dist_k = tl.load(knn_dist_ptr + n * KNN_K + k, mask=vn, other=float("inf")).to(
                tl.float32
            )
            ok_k = vn & (dist_k < float("inf"))
            jk = tl.load(knn_idx_ptr + n * KNN_K + k, mask=ok_k, other=0).to(tl.int64)
            sx = tl.load(xyz_ptr + jk * 3 + 0, mask=ok_k, other=0.0).to(tl.float32)
            sy = tl.load(xyz_ptr + jk * 3 + 1, mask=ok_k, other=0.0).to(tl.float32)
            sz = tl.load(xyz_ptr + jk * 3 + 2, mask=ok_k, other=0.0).to(tl.float32)
            mx += tl.where(ok_k, sx, 0.0)
            my += tl.where(ok_k, sy, 0.0)
            mz += tl.where(ok_k, sz, 0.0)
            vcnt += tl.where(ok_k, 1.0, 0.0)

        has_any = vcnt > 0.0
        vcnt_safe = tl.maximum(vcnt, 1.0)
        mx = tl.div_rn(mx, vcnt_safe)
        my = tl.div_rn(my, vcnt_safe)
        mz = tl.div_rn(mz, vcnt_safe)

        c00 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c01 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c02 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c11 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c12 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c22 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k in tl.static_range(K_PCA):
            dist_k = tl.load(knn_dist_ptr + n * KNN_K + k, mask=vn, other=float("inf")).to(
                tl.float32
            )
            ok_k = vn & (dist_k < float("inf"))
            jk = tl.load(knn_idx_ptr + n * KNN_K + k, mask=ok_k, other=0).to(tl.int64)
            dx = tl.where(
                ok_k, tl.load(xyz_ptr + jk * 3 + 0, mask=ok_k, other=0.0).to(tl.float32) - mx, 0.0
            )
            dy = tl.where(
                ok_k, tl.load(xyz_ptr + jk * 3 + 1, mask=ok_k, other=0.0).to(tl.float32) - my, 0.0
            )
            dz = tl.where(
                ok_k, tl.load(xyz_ptr + jk * 3 + 2, mask=ok_k, other=0.0).to(tl.float32) - mz, 0.0
            )
            c00 += dx * dx
            c01 += dx * dy
            c02 += dx * dz
            c11 += dy * dy
            c12 += dy * dz
            c22 += dz * dz

        q_tr = tl.div_rn(c00 + c11 + c22, 3.0)
        t00 = c00 - q_tr
        t11 = c11 - q_tr
        t22 = c22 - q_tr
        p_norm = tl.sqrt_rn(
            tl.div_rn(
                t00 * t00 + t11 * t11 + t22 * t22 + 2.0 * (c01 * c01 + c02 * c02 + c12 * c12), 6.0
            )
        )
        p_safe = tl.maximum(p_norm, 1e-20)
        a0 = tl.div_rn(t00, p_safe)
        a1 = tl.div_rn(c01, p_safe)
        a2 = tl.div_rn(c02, p_safe)
        b0 = a1
        b1 = tl.div_rn(t11, p_safe)
        b2 = tl.div_rn(c12, p_safe)
        d0 = a2
        d1 = b2
        d2 = tl.div_rn(t22, p_safe)

        bc0 = b1 * d2 - b2 * d1
        bc1 = b2 * d0 - b0 * d2
        bc2 = b0 * d1 - b1 * d0
        det_half = (a0 * bc0 + a1 * bc1 + a2 * bc2) * 0.5
        clamped_dh = tl.minimum(tl.maximum(det_half, -1.0 + 1e-7), 1.0 - 1e-7)
        phi = tl.div_rn(_tl_libdevice.acos(clamped_dh), 3.0)
        smallest = q_tr + 2.0 * p_norm * _tl_libdevice.cos(phi + 2.0943951023931953)

        # Row crosses of (cov - smallest * I)
        s00 = c00 - smallest
        s11 = c11 - smallest
        s22 = c22 - smallest
        # cross(row0, row1)
        cr0_x = c01 * c12 - c02 * s11
        cr0_y = c02 * c01 - s00 * c12
        cr0_z = s00 * s11 - c01 * c01
        # cross(row1, row2)
        cr1_x = s11 * s22 - c12 * c12
        cr1_y = c12 * c02 - c01 * s22
        cr1_z = c01 * c12 - s11 * c02
        # cross(row2, row0)
        cr2_x = c12 * c02 - s22 * c01
        cr2_y = s22 * s00 - c02 * c02
        cr2_z = c02 * c01 - c12 * s00

        l0 = tl.sqrt_rn(cr0_x * cr0_x + cr0_y * cr0_y + cr0_z * cr0_z)
        l1 = tl.sqrt_rn(cr1_x * cr1_x + cr1_y * cr1_y + cr1_z * cr1_z)
        l2 = tl.sqrt_rn(cr2_x * cr2_x + cr2_y * cr2_y + cr2_z * cr2_z)

        # Left-to-right argmax matching PyTorch
        pick1 = (l1 > l0) & (l1 >= l2)
        pick2 = (l2 > l0) & (l2 > l1)
        nx = tl.where(pick2, cr2_x, tl.where(pick1, cr1_x, cr0_x))
        ny = tl.where(pick2, cr2_y, tl.where(pick1, cr1_y, cr0_y))
        nz = tl.where(pick2, cr2_z, tl.where(pick1, cr1_z, cr0_z))
        nlen = tl.where(pick2, l2, tl.where(pick1, l1, l0))

        # Rank-one check: max(|row_crosses(cov)|) <= 1e-6 * max(cov^2)
        rc0_x = tl.abs(c01 * c12 - c02 * c11)
        rc0_y = tl.abs(c02 * c01 - c00 * c12)
        rc0_z = tl.abs(c00 * c11 - c01 * c01)
        rc1_x = tl.abs(c11 * c22 - c12 * c12)
        rc1_y = tl.abs(c12 * c02 - c01 * c22)
        rc1_z = tl.abs(c01 * c12 - c11 * c02)
        rc_max = tl.maximum(
            tl.maximum(tl.maximum(rc0_x, rc0_y), tl.maximum(rc0_z, rc1_x)),
            tl.maximum(rc1_y, rc1_z),
        )
        # Note cross(row2, row0) has exact same magnitudes as symmetric cofactors (already covered by rc0_y, rc1_y, plus c22*c00-c02^2)
        rc2_y = tl.abs(c22 * c00 - c02 * c02)
        rc_max = tl.maximum(rc_max, rc2_y)
        cov_sq_max = tl.maximum(
            tl.maximum(tl.maximum(c00 * c00, c11 * c11), tl.maximum(c22 * c22, c01 * c01)),
            tl.maximum(c02 * c02, c12 * c12),
        )
        bad_n = (nlen < 1e-10) | (rc_max <= 1e-6 * cov_sq_max)
        nlen_safe = tl.maximum(nlen, 1e-20)
        nx = tl.where(bad_n, 1.0, tl.div_rn(nx, nlen_safe))
        ny = tl.where(bad_n, 0.0, tl.div_rn(ny, nlen_safe))
        nz = tl.where(bad_n, 0.0, tl.div_rn(nz, nlen_safe))

        # Camera-ray orientation + C2-equivariant tie-breaking
        rx = ox - x
        ry = oy - y
        rz = oz - z
        facing = nx * rx + ny * ry + nz * rz
        rbase = b * 9
        r00 = tl.load(rot_ptr + rbase + 0, mask=vn, other=1.0).to(tl.float32)
        r01 = tl.load(rot_ptr + rbase + 1, mask=vn, other=0.0).to(tl.float32)
        r02 = tl.load(rot_ptr + rbase + 2, mask=vn, other=0.0).to(tl.float32)
        r10 = tl.load(rot_ptr + rbase + 3, mask=vn, other=0.0).to(tl.float32)
        r11 = tl.load(rot_ptr + rbase + 4, mask=vn, other=1.0).to(tl.float32)
        r12 = tl.load(rot_ptr + rbase + 5, mask=vn, other=0.0).to(tl.float32)
        r20 = tl.load(rot_ptr + rbase + 6, mask=vn, other=0.0).to(tl.float32)
        r21 = tl.load(rot_ptr + rbase + 7, mask=vn, other=0.0).to(tl.float32)
        r22 = tl.load(rot_ptr + rbase + 8, mask=vn, other=1.0).to(tl.float32)
        cn0 = r00 * nx + r01 * ny + r02 * nz
        cn1 = r10 * nx + r11 * ny + r12 * nz
        cn2 = r20 * nx + r21 * ny + r22 * nz
        ac0 = tl.abs(cn0)
        ac1 = tl.abs(cn1)
        ac2 = tl.abs(cn2)
        dom1 = (ac1 > ac0) & (ac1 >= ac2)
        dom2 = (ac2 > ac0) & (ac2 > ac1)
        dom_val = tl.where(dom2, cn2, tl.where(dom1, cn1, cn0))
        sign = tl.where(facing == 0.0, dom_val, facing)
        flip = sign < 0.0
        nx = tl.where(has_any, tl.where(flip, -nx, nx), 1.0)
        ny = tl.where(has_any, tl.where(flip, -ny, ny), 0.0)
        nz = tl.where(has_any, tl.where(flip, -nz, nz), 0.0)

        tl.store(out_normal_ptr + n * 3 + 0, nx, mask=vn)
        tl.store(out_normal_ptr + n * 3 + 1, ny, mask=vn)
        tl.store(out_normal_ptr + n * 3 + 2, nz, mask=vn)

        # --- Exact 4-box SDFs ---
        inside = w * 0.5
        outside = inside + 0.01
        left_d = _box_sdf_scalar(x, y, z, -0.02, -outside, -0.01, d, -inside, 0.01)
        right_d = _box_sdf_scalar(x, y, z, -0.02, inside, -0.01, d, outside, 0.01)
        palm_d = _box_sdf_scalar(x, y, z, -0.03, -outside, -0.01, -0.02, outside, 0.01)
        center_d = _box_sdf_scalar(x, y, z, -0.02, -inside, -0.01, d, inside, 0.01)
        near = tl.minimum(left_d, right_d)
        far = tl.maximum(left_d, right_d)
        tl.store(out_near_ptr + n, near, mask=vn)

        # --- 18-D C2-invariant point features ---
        ay = tl.abs(y)
        az = tl.abs(z)
        inv_rlen = 1.0 / (tl.sqrt_rn(rx * rx + ry * ry + rz * rz) + 1e-6)
        n_dot_uray = (nx * rx + ny * ry + nz * rz) * inv_rlen

        pbase = n * 18
        tl.store(out_point_ptr + pbase + 0, 20.0 * x, mask=vn)
        tl.store(out_point_ptr + pbase + 1, 20.0 * ay, mask=vn)
        tl.store(out_point_ptr + pbase + 2, 20.0 * az, mask=vn)
        tl.store(
            out_point_ptr + pbase + 3,
            tl.minimum(tl.maximum(tl.div_rn(x + 0.02, tl.maximum(d + 0.02, 1e-6)), -2.0), 3.0),
            mask=vn,
        )
        tl.store(
            out_point_ptr + pbase + 4,
            tl.minimum(tl.div_rn(ay, tl.maximum(inside, 0.005)), 3.0),
            mask=vn,
        )
        tl.store(out_point_ptr + pbase + 5, tl.minimum(100.0 * az, 3.0), mask=vn)
        tl.store(out_point_ptr + pbase + 6, 20.0 * near, mask=vn)
        tl.store(out_point_ptr + pbase + 7, 20.0 * far, mask=vn)
        tl.store(out_point_ptr + pbase + 8, 20.0 * palm_d, mask=vn)
        tl.store(out_point_ptr + pbase + 9, 20.0 * center_d, mask=vn)
        tl.store(
            out_point_ptr + pbase + 10, tl.where(tl.minimum(near, palm_d) < 0.0, 1.0, 0.0), mask=vn
        )
        tl.store(out_point_ptr + pbase + 11, inner_f, mask=vn)
        tl.store(out_point_ptr + pbase + 12, outer_f, mask=vn)
        tl.store(out_point_ptr + pbase + 13, 20.0 * y * vy, mask=vn)
        tl.store(out_point_ptr + pbase + 14, 20.0 * z * vz, mask=vn)
        tl.store(out_point_ptr + pbase + 15, nx, mask=vn)
        tl.store(out_point_ptr + pbase + 16, 20.0 * y * ny, mask=vn)
        tl.store(out_point_ptr + pbase + 17, n_dot_uray, mask=vn)

        # --- (4, 6) point-to-jaw-part relative features ---
        x20 = 20.0 * x
        az20 = 20.0 * az
        r_out = n * 24
        # Part 0 (left)
        tl.store(out_rel_ptr + r_out + 0, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 1, 20.0 * (-y - inside), mask=vn)
        tl.store(out_rel_ptr + r_out + 2, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 3, 20.0 * left_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 4, -ny, mask=vn)
        tl.store(out_rel_ptr + r_out + 5, inner_f, mask=vn)
        # Part 1 (right)
        tl.store(out_rel_ptr + r_out + 6, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 7, 20.0 * (y - inside), mask=vn)
        tl.store(out_rel_ptr + r_out + 8, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 9, 20.0 * right_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 10, ny, mask=vn)
        tl.store(out_rel_ptr + r_out + 11, inner_f, mask=vn)
        # Part 2 (palm)
        tl.store(out_rel_ptr + r_out + 12, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 13, 20.0 * ay, mask=vn)
        tl.store(out_rel_ptr + r_out + 14, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 15, 20.0 * palm_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 16, nx, mask=vn)
        tl.store(out_rel_ptr + r_out + 17, inner_f, mask=vn)
        # Part 3 (center)
        tl.store(out_rel_ptr + r_out + 18, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 19, 20.0 * ay, mask=vn)
        tl.store(out_rel_ptr + r_out + 20, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 21, 20.0 * center_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 22, nx, mask=vn)
        tl.store(out_rel_ptr + r_out + 23, inner_f, mask=vn)

    @triton.jit
    def _gehgn_edge_geom_kernel(
        xyz_ptr,
        normal_ptr,
        inner_ptr,
        idx_ptr,
        out_edge_ptr,
        total_edges,
        KNN_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Strictly FP32 fused 10-D local kNN edge feature kernel (zero intermediate edge tensors)."""
        e = tl.program_id(0).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        ve = e < total_edges
        i = e // KNN_K
        j = tl.load(idx_ptr + e, mask=ve, other=0).to(tl.int64)

        xi = tl.load(xyz_ptr + i * 3 + 0, mask=ve, other=0.0).to(tl.float32)
        yi = tl.load(xyz_ptr + i * 3 + 1, mask=ve, other=0.0).to(tl.float32)
        zi = tl.load(xyz_ptr + i * 3 + 2, mask=ve, other=0.0).to(tl.float32)
        xj = tl.load(xyz_ptr + j * 3 + 0, mask=ve, other=0.0).to(tl.float32)
        yj = tl.load(xyz_ptr + j * 3 + 1, mask=ve, other=0.0).to(tl.float32)
        zj = tl.load(xyz_ptr + j * 3 + 2, mask=ve, other=0.0).to(tl.float32)

        dx = xj - xi
        dy = yj - yi
        dz = zj - zi
        length = tl.sqrt_rn(dx * dx + dy * dy + dz * dz)
        inv_l = 1.0 / (length + 1e-6)
        ux = dx * inv_l
        uy = dy * inv_l
        uz = dz * inv_l

        nix = tl.load(normal_ptr + i * 3 + 0, mask=ve, other=0.0).to(tl.float32)
        niy = tl.load(normal_ptr + i * 3 + 1, mask=ve, other=0.0).to(tl.float32)
        niz = tl.load(normal_ptr + i * 3 + 2, mask=ve, other=0.0).to(tl.float32)
        njx = tl.load(normal_ptr + j * 3 + 0, mask=ve, other=0.0).to(tl.float32)
        njy = tl.load(normal_ptr + j * 3 + 1, mask=ve, other=0.0).to(tl.float32)
        njz = tl.load(normal_ptr + j * 3 + 2, mask=ve, other=0.0).to(tl.float32)

        in_i = tl.load(inner_ptr + i, mask=ve, other=0.0).to(tl.float32)
        in_j = tl.load(inner_ptr + j, mask=ve, other=0.0).to(tl.float32)

        obase = e * 10
        tl.store(out_edge_ptr + obase + 0, 20.0 * dx, mask=ve)
        tl.store(out_edge_ptr + obase + 1, 400.0 * yi * dy, mask=ve)
        tl.store(out_edge_ptr + obase + 2, 400.0 * zi * dz, mask=ve)
        tl.store(out_edge_ptr + obase + 3, 400.0 * yi * yj, mask=ve)
        tl.store(out_edge_ptr + obase + 4, 20.0 * length, mask=ve)
        tl.store(out_edge_ptr + obase + 5, nix * njx + niy * njy + niz * njz, mask=ve)
        tl.store(out_edge_ptr + obase + 6, nix * ux + niy * uy + niz * uz, mask=ve)
        tl.store(out_edge_ptr + obase + 7, njx * ux + njy * uy + njz * uz, mask=ve)
        tl.store(out_edge_ptr + obase + 8, in_i, mask=ve)
        tl.store(out_edge_ptr + obase + 9, tl.where(in_i != in_j, 1.0, 0.0), mask=ve)

    @triton.jit
    def _gehgn_antipodal_geom_kernel(
        xyz_ptr,
        normal_ptr,
        cand_ptr,
        width_ptr,
        near_ptr,
        opp_idx_ptr,
        opp_valid_ptr,
        opp_dist_ptr,
        out_anti_ptr,
        total_edges,
        K_OPP: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Strictly FP32 fused 9-D Nguyen force-closure antipodal edge feature kernel."""
        e = tl.program_id(0).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        ve = e < total_edges
        ok = ve & (tl.load(opp_valid_ptr + e, mask=ve, other=0) != 0)
        i = e // K_OPP
        j = tl.load(opp_idx_ptr + e, mask=ok, other=0).to(tl.int64)
        b = tl.load(cand_ptr + i, mask=ok, other=0).to(tl.int64)

        xi = tl.load(xyz_ptr + i * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        yi = tl.load(xyz_ptr + i * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        zi = tl.load(xyz_ptr + i * 3 + 2, mask=ok, other=0.0).to(tl.float32)
        xj = tl.load(xyz_ptr + j * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        yj = tl.load(xyz_ptr + j * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        zj = tl.load(xyz_ptr + j * 3 + 2, mask=ok, other=0.0).to(tl.float32)

        dx = xj - xi
        dy = yj - yi
        dz = zj - zi
        inv_l = 1.0 / (tl.sqrt_rn(dx * dx + dy * dy + dz * dz) + 1e-6)
        ux = dx * inv_l
        uy = dy * inv_l
        uz = dz * inv_l

        nix = tl.load(normal_ptr + i * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        niy = tl.load(normal_ptr + i * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        niz = tl.load(normal_ptr + i * 3 + 2, mask=ok, other=0.0).to(tl.float32)
        njx = tl.load(normal_ptr + j * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        njy = tl.load(normal_ptr + j * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        njz = tl.load(normal_ptr + j * 3 + 2, mask=ok, other=0.0).to(tl.float32)

        w = tl.maximum(tl.load(width_ptr + b, mask=ok, other=0.05).to(tl.float32), 0.005)
        dist = tl.load(opp_dist_ptr + e, mask=ok, other=0.0).to(tl.float32)
        near_i = tl.load(near_ptr + i, mask=ok, other=0.0).to(tl.float32)
        near_j = tl.load(near_ptr + j, mask=ok, other=0.0).to(tl.float32)

        obase = e * 9
        tl.store(out_anti_ptr + obase + 0, tl.where(ok, tl.abs(dy) / w, 0.0), mask=ve)
        tl.store(out_anti_ptr + obase + 1, tl.where(ok, 20.0 * dist, 0.0), mask=ve)
        tl.store(out_anti_ptr + obase + 2, tl.where(ok, 20.0 * dx, 0.0), mask=ve)
        tl.store(out_anti_ptr + obase + 3, tl.where(ok, 400.0 * zi * dz, 0.0), mask=ve)
        tl.store(
            out_anti_ptr + obase + 4, tl.where(ok, -(nix * ux + niy * uy + niz * uz), 0.0), mask=ve
        )
        tl.store(
            out_anti_ptr + obase + 5, tl.where(ok, njx * ux + njy * uy + njz * uz, 0.0), mask=ve
        )
        tl.store(
            out_anti_ptr + obase + 6,
            tl.where(ok, -(nix * njx + niy * njy + niz * njz), 0.0),
            mask=ve,
        )
        tl.store(out_anti_ptr + obase + 7, tl.where(ok, 20.0 * near_i, 0.0), mask=ve)
        tl.store(out_anti_ptr + obase + 8, tl.where(ok, 20.0 * near_j, 0.0), mask=ve)

    # -----------------------------------------------------------------------
    # 9. Zero-Sync, Zero-Atomic-Contention Batched Detector-Balanced Mean
    # -----------------------------------------------------------------------

    @triton.jit
    def _det_frame_hist_kernel(
        frame_ptr,
        det_ptr,
        mask_ptr,
        part_cnt_ptr,
        n_elems,
        num_blocks,
        N_FRAMES: tl.constexpr,
        B_MAX: tl.constexpr,
        N_BUCKETS: tl.constexpr,
        B_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_FRAME: tl.constexpr,
        HAS_DET: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        """Persistent zero-atomic histogram over `(frame_id * B_MAX + det_id)` buckets."""
        pid = tl.program_id(0).to(tl.int64)
        items_per_block = (n_elems + num_blocks - 1) // num_blocks
        start = pid * items_per_block
        end = tl.minimum(start + items_per_block, n_elems)

        b_offs = tl.arange(0, B_PAD)
        acc = tl.zeros((B_PAD,), dtype=tl.float32)
        n_offs = tl.arange(0, BLOCK_N).to(tl.int64)

        base = start
        while base < end:
            idx = base + n_offs
            m = idx < end
            if HAS_MASK:
                m = m & (tl.load(mask_ptr + idx, mask=m, other=0) != 0)
            if HAS_FRAME:
                f = tl.load(frame_ptr + idx, mask=m, other=0).to(tl.int32)
                f = tl.maximum(0, tl.minimum(f, N_FRAMES - 1))
            else:
                f = tl.zeros((BLOCK_N,), dtype=tl.int32)
            if HAS_DET:
                d = tl.load(det_ptr + idx, mask=m, other=0).to(tl.int32)
                d = tl.maximum(0, tl.minimum(d, B_MAX - 1))
            else:
                d = tl.zeros((BLOCK_N,), dtype=tl.int32)
            bkt = f * B_MAX + d
            hit = m[:, None] & (bkt[:, None] == b_offs[None, :])
            acc += tl.sum(hit.to(tl.float32), axis=0)
            base += BLOCK_N

        bm = b_offs < N_BUCKETS
        tl.store(part_cnt_ptr + pid * N_BUCKETS + b_offs, acc, mask=bm)

    @triton.jit
    def _det_frame_wsum_fwd_kernel(
        err_ptr,
        frame_ptr,
        det_ptr,
        mask_ptr,
        w_table_ptr,
        part_sum_ptr,
        n_elems,
        num_blocks,
        N_FRAMES: tl.constexpr,
        F_PAD: tl.constexpr,
        B_MAX: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_FRAME: tl.constexpr,
        HAS_DET: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        """Persistent zero-atomic weighted sum `out[f] = sum_{i: frame[i]==f} err[i] * w_table[f, det[i]]`."""
        pid = tl.program_id(0).to(tl.int64)
        items_per_block = (n_elems + num_blocks - 1) // num_blocks
        start = pid * items_per_block
        end = tl.minimum(start + items_per_block, n_elems)

        n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
        if HAS_FRAME:
            f_offs = tl.arange(0, F_PAD)
            acc = tl.zeros((F_PAD,), dtype=tl.float32)
        else:
            acc_scalar = tl.zeros((BLOCK_N,), dtype=tl.float32)

        base = start
        while base < end:
            idx = base + n_offs
            m = idx < end
            if HAS_MASK:
                m = m & (tl.load(mask_ptr + idx, mask=m, other=0) != 0)
            err = tl.load(err_ptr + idx, mask=m, other=0.0).to(tl.float32)
            if HAS_FRAME:
                f = tl.load(frame_ptr + idx, mask=m, other=0).to(tl.int32)
                f = tl.maximum(0, tl.minimum(f, N_FRAMES - 1))
            else:
                f = tl.zeros((BLOCK_N,), dtype=tl.int32)
            if HAS_DET:
                d = tl.load(det_ptr + idx, mask=m, other=0).to(tl.int32)
                d = tl.maximum(0, tl.minimum(d, B_MAX - 1))
            else:
                d = tl.zeros((BLOCK_N,), dtype=tl.int32)
            w = tl.load(w_table_ptr + f * B_MAX + d, mask=m, other=0.0).to(tl.float32)
            we = tl.where(m, err * w, 0.0)
            if HAS_FRAME:
                acc += tl.sum(tl.where(f[:, None] == f_offs[None, :], we[:, None], 0.0), axis=0)
            else:
                acc_scalar += we
            base += BLOCK_N

        if HAS_FRAME:
            fm = f_offs < N_FRAMES
            tl.store(part_sum_ptr + pid * N_FRAMES + f_offs, acc, mask=fm)
        else:
            tl.store(part_sum_ptr + pid, tl.sum(acc_scalar, axis=0))

    @triton.jit
    def _det_frame_wsum_bwd_kernel(
        grad_out_ptr,
        frame_ptr,
        det_ptr,
        mask_ptr,
        w_table_ptr,
        grad_err_ptr,
        n_elems,
        N_FRAMES: tl.constexpr,
        B_MAX: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_FRAME: tl.constexpr,
        HAS_DET: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        """1-pass coalesced backward `d_err[i] = grad_out[frame[i]] * w_table[frame[i], det[i]]`."""
        idx = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        m = idx < n_elems
        ok = m
        if HAS_MASK:
            ok = ok & (tl.load(mask_ptr + idx, mask=m, other=0) != 0)
        if HAS_FRAME:
            f = tl.load(frame_ptr + idx, mask=ok, other=0).to(tl.int32)
            f = tl.maximum(0, tl.minimum(f, N_FRAMES - 1))
            g = tl.load(grad_out_ptr + f, mask=ok, other=0.0).to(tl.float32)
        else:
            f = tl.zeros((BLOCK_N,), dtype=tl.int32)
            g = tl.load(grad_out_ptr).to(tl.float32)
        if HAS_DET:
            d = tl.load(det_ptr + idx, mask=ok, other=0).to(tl.int32)
            d = tl.maximum(0, tl.minimum(d, B_MAX - 1))
        else:
            d = tl.zeros((BLOCK_N,), dtype=tl.int32)
        w = tl.load(w_table_ptr + f * B_MAX + d, mask=ok, other=0.0).to(tl.float32)
        tl.store(grad_err_ptr + idx, tl.where(ok, g * w, 0.0), mask=m)

    # -----------------------------------------------------------------------
    # 10. Fused 4-Token Multi-Head Self-Attention (Replaces FlashAttention on `S=4`)
    # -----------------------------------------------------------------------

    @triton.jit
    def _attn4_bshd_fwd_kernel(
        qkv_ptr,
        out_ptr,
        probs_ptr,
        B,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SAVE_PROBS: tl.constexpr,
    ):
        """Fused 4-token self-attention forward directly on `qkv (B, 4, 3*H*D)` -> `out (B, 4, H*D)`."""
        pid = tl.program_id(0).to(tl.int64)
        b = pid // H
        h = pid % H
        if b >= B:
            return
        W: tl.constexpr = H * D
        d = tl.arange(0, BLOCK_D)
        dm = d < D
        s = tl.arange(0, 4)
        m = dm[None, :]

        base = (b * 4 + s[:, None]) * (3 * W) + h * D + d[None, :]
        q = tl.load(qkv_ptr + base, mask=m, other=0.0).to(tl.float32)
        k = tl.load(qkv_ptr + base + W, mask=m, other=0.0).to(tl.float32)
        v = tl.load(qkv_ptr + base + 2 * W, mask=m, other=0.0).to(tl.float32)

        scores = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * (1.0 / tl.sqrt(float(D)))
        row_max = tl.max(scores, axis=1)
        ex = tl.exp(scores - row_max[:, None])
        probs = ex / tl.sum(ex, axis=1)[:, None]

        out = tl.sum(probs[:, :, None] * v[None, :, :], axis=1)
        out_base = (b * 4 + s[:, None]) * W + h * D + d[None, :]
        tl.store(out_ptr + out_base, out, mask=m)
        if SAVE_PROBS:
            p_off = pid * 16 + s[:, None] * 4 + s[None, :]
            tl.store(probs_ptr + p_off, probs)

    @triton.jit
    def _attn4_bshd_bwd_kernel(
        qkv_ptr,
        probs_ptr,
        dout_ptr,
        dqkv_ptr,
        B,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused 4-token self-attention backward directly on `qkv (B, 4, 3*H*D)` -> `dqkv (B, 4, 3*H*D)`."""
        pid = tl.program_id(0).to(tl.int64)
        b = pid // H
        h = pid % H
        if b >= B:
            return
        W: tl.constexpr = H * D
        d = tl.arange(0, BLOCK_D)
        dm = d < D
        s = tl.arange(0, 4)
        m = dm[None, :]

        base = (b * 4 + s[:, None]) * (3 * W) + h * D + d[None, :]
        q = tl.load(qkv_ptr + base, mask=m, other=0.0).to(tl.float32)
        k = tl.load(qkv_ptr + base + W, mask=m, other=0.0).to(tl.float32)
        v = tl.load(qkv_ptr + base + 2 * W, mask=m, other=0.0).to(tl.float32)
        out_base = (b * 4 + s[:, None]) * W + h * D + d[None, :]
        do = tl.load(dout_ptr + out_base, mask=m, other=0.0).to(tl.float32)
        probs = tl.load(probs_ptr + pid * 16 + s[:, None] * 4 + s[None, :]).to(tl.float32)

        dv = tl.sum(probs[:, :, None] * do[:, None, :], axis=0)
        dp = tl.sum(do[:, None, :] * v[None, :, :], axis=2)
        dot_p = tl.sum(dp * probs, axis=1)
        ds = probs * (dp - dot_p[:, None]) * (1.0 / tl.sqrt(float(D)))
        dq = tl.sum(ds[:, :, None] * k[None, :, :], axis=1)
        dk = tl.sum(ds[:, :, None] * q[:, None, :], axis=0)

        tl.store(dqkv_ptr + base, dq, mask=m)
        tl.store(dqkv_ptr + base + W, dk, mask=m)
        tl.store(dqkv_ptr + base + 2 * W, dv, mask=m)

    # -----------------------------------------------------------------------
    # 12. Zero-Sync Pure-Inference Dense `(B, P)` Fused Triton Kernels
    # -----------------------------------------------------------------------

    @triton.jit
    def _add_sq_cdist_order(d2_xz, dy):
        """Exact IEEE-754 `d2_xz + (dy * dy)` without FMA matching `_sqdist_3d_cdist_order` bit-for-bit."""
        return tl.inline_asm_elementwise(
            asm=("{.reg .f32 %t0;mul.rn.f32 %t0, $2, $2;add.rn.f32 $0, $1, %t0;}"),
            constraints="=f,f,f",
            args=[d2_xz, dy],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _gehgn_pose_jaw_dense_kernel(
        poses_ptr,  # (B, 15) fp32
        cloud_ptr,  # (B, P, 5) fp32
        mask_ptr,  # (B, P) u8
        origin_ptr,  # (B, 3) fp32
        view_ptr,  # (B, 3) fp32
        jaw_ptr,  # (B, 4, 9) fp32
        any_valid_ptr,  # (B,) u8
        t_norm_override_ptr,  # (B,) fp32 (unused when HAS_T_NORM_OVERRIDE=False)
        P,
        HAS_T_NORM_OVERRIDE: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Fused FP32 pose frame (`origin, view`) + C2-equivariant 4-part jaw input builder."""
        b = tl.program_id(0).to(tl.int64)
        pbase = b * 15
        w = tl.load(poses_ptr + pbase + 0).to(tl.float32)
        d = tl.load(poses_ptr + pbase + 2).to(tl.float32)
        r00 = tl.load(poses_ptr + pbase + 3).to(tl.float32)
        r01 = tl.load(poses_ptr + pbase + 4).to(tl.float32)
        r02 = tl.load(poses_ptr + pbase + 5).to(tl.float32)
        r10 = tl.load(poses_ptr + pbase + 6).to(tl.float32)
        r11 = tl.load(poses_ptr + pbase + 7).to(tl.float32)
        r12 = tl.load(poses_ptr + pbase + 8).to(tl.float32)
        r20 = tl.load(poses_ptr + pbase + 9).to(tl.float32)
        r21 = tl.load(poses_ptr + pbase + 10).to(tl.float32)
        r22 = tl.load(poses_ptr + pbase + 11).to(tl.float32)
        tx = tl.load(poses_ptr + pbase + 12).to(tl.float32)
        ty = tl.load(poses_ptr + pbase + 13).to(tl.float32)
        tz = tl.load(poses_ptr + pbase + 14).to(tl.float32)

        ox = -(tx * r00 + ty * r10 + tz * r20)
        oy = -(tx * r01 + ty * r11 + tz * r21)
        oz = -(tx * r02 + ty * r12 + tz * r22)
        o_norm = tl.sqrt_rn(ox * ox + oy * oy + oz * oz)
        inv_on = 1.0 / (o_norm + 1e-6)
        vx = ox * inv_on
        vy = oy * inv_on
        vz = oz * inv_on
        if HAS_T_NORM_OVERRIDE:
            t_norm = tl.load(t_norm_override_ptr + b).to(tl.float32)
        else:
            t_norm = tl.sqrt_rn(tx * tx + ty * ty + tz * tz)

        tl.store(origin_ptr + b * 3 + 0, ox)
        tl.store(origin_ptr + b * 3 + 1, oy)
        tl.store(origin_ptr + b * 3 + 2, oz)
        tl.store(view_ptr + b * 3 + 0, vx)
        tl.store(view_ptr + b * 3 + 1, vy)
        tl.store(view_ptr + b * 3 + 2, vz)

        p = tl.arange(0, BLOCK_P)
        in_p = p < P
        base_m = b * P
        raw_m = in_p & (tl.load(mask_ptr + base_m + p, mask=in_p, other=0) != 0)
        any_v = tl.max(raw_m.to(tl.int32), axis=0) > 0
        tl.store(any_valid_ptr + b, any_v.to(tl.uint8))

        c_off = (base_m + p.to(tl.int64)) * 5
        in_f = tl.load(cloud_ptr + c_off + 3, mask=raw_m, other=0.0).to(tl.float32)
        is_in = raw_m & (in_f != 0.0)
        y_p = tl.load(cloud_ptr + c_off + 1, mask=is_in, other=0.0).to(tl.float32)

        cnt_mid = tl.sum((is_in & (y_p == 0.0)).to(tl.int32), axis=0).to(tl.float32) * 0.5
        cnt_lt = tl.sum((is_in & (y_p < 0.0)).to(tl.int32), axis=0).to(tl.float32)
        cnt_gt = tl.sum((is_in & (y_p > 0.0)).to(tl.int32), axis=0).to(tl.float32)
        cnt_tot = tl.sum(is_in.to(tl.int32), axis=0).to(tl.float32)

        left = _tl_libdevice.log1p(cnt_lt + cnt_mid) * 0.2
        right = _tl_libdevice.log1p(cnt_gt + cnt_mid) * 0.2
        count = _tl_libdevice.log1p(cnt_tot) * 0.2

        w10 = 10.0 * w
        d10 = 10.0 * d
        avz = tl.abs(vz)
        avy = tl.abs(vy)
        lr_sum = left + right
        lr_diff = tl.abs(left - right)

        jbase = b * 36
        # Part 0 (left)
        tl.store(jaw_ptr + jbase + 0, w10)
        tl.store(jaw_ptr + jbase + 1, d10)
        tl.store(jaw_ptr + jbase + 2, vx)
        tl.store(jaw_ptr + jbase + 3, -vy)
        tl.store(jaw_ptr + jbase + 4, avz)
        tl.store(jaw_ptr + jbase + 5, t_norm)
        tl.store(jaw_ptr + jbase + 6, count)
        tl.store(jaw_ptr + jbase + 7, left)
        tl.store(jaw_ptr + jbase + 8, right)
        # Part 1 (right)
        tl.store(jaw_ptr + jbase + 9, w10)
        tl.store(jaw_ptr + jbase + 10, d10)
        tl.store(jaw_ptr + jbase + 11, vx)
        tl.store(jaw_ptr + jbase + 12, vy)
        tl.store(jaw_ptr + jbase + 13, avz)
        tl.store(jaw_ptr + jbase + 14, t_norm)
        tl.store(jaw_ptr + jbase + 15, count)
        tl.store(jaw_ptr + jbase + 16, right)
        tl.store(jaw_ptr + jbase + 17, left)
        # Part 2 (palm)
        tl.store(jaw_ptr + jbase + 18, w10)
        tl.store(jaw_ptr + jbase + 19, d10)
        tl.store(jaw_ptr + jbase + 20, vx)
        tl.store(jaw_ptr + jbase + 21, avy)
        tl.store(jaw_ptr + jbase + 22, avz)
        tl.store(jaw_ptr + jbase + 23, t_norm)
        tl.store(jaw_ptr + jbase + 24, count)
        tl.store(jaw_ptr + jbase + 25, lr_sum)
        tl.store(jaw_ptr + jbase + 26, lr_diff)
        # Part 3 (center)
        tl.store(jaw_ptr + jbase + 27, w10)
        tl.store(jaw_ptr + jbase + 28, d10)
        tl.store(jaw_ptr + jbase + 29, vx)
        tl.store(jaw_ptr + jbase + 30, avy)
        tl.store(jaw_ptr + jbase + 31, avz)
        tl.store(jaw_ptr + jbase + 32, t_norm)
        tl.store(jaw_ptr + jbase + 33, count)
        tl.store(jaw_ptr + jbase + 34, lr_sum)
        tl.store(jaw_ptr + jbase + 35, lr_diff)

    @triton.jit
    def _gehgn_neighbors_dense_kernel(
        cloud_ptr,  # (B, P, 5) fp32
        mask_ptr,  # (B, P) u8
        poses_ptr,  # (B, 15) fp32
        any_valid_ptr,  # (B,) u8
        canon_xyz_ptr,  # (B*P, 3) fp32
        flags_ptr,  # (B*P,) u8  (bit 0: eff_valid, bit 1: inner, bit 2: outer)
        knn_idx_ptr,  # (B*P, KNN_K) int32
        knn_dist_ptr,  # (B*P, KNN_K) fp32
        knn_valid_ptr,  # (B*P, KNN_K) u8
        opp_idx_ptr,  # (B*P, K_OPP) int32
        opp_valid_ptr,  # (B*P, K_OPP) u8
        opp_dist_ptr,  # (B*P, K_OPP) fp32
        P,
        gripper_depth,
        knn_cutoff,
        antipodal_cutoff,
        KNN_K: tl.constexpr,
        K_OPP: tl.constexpr,
        USE_ANTIPODAL: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """Zero-sync dense `(B, P)` canonicalization + FP32 kNN + opposite-side coaxial search (int32 idx)."""
        b = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1)

        i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        in_i = i < P
        base_m = b * P
        row_i = base_m + i.to(tl.int64)

        any_v_b = tl.load(any_valid_ptr + b) != 0
        raw_vi = in_i & (tl.load(mask_ptr + row_i, mask=in_i, other=0) != 0)
        eff_vi = raw_vi | (in_i & (i == 0) & (~any_v_b))

        if tl.max(eff_vi.to(tl.int32), axis=0) == 0:
            zero_u8 = tl.zeros((BLOCK_I,), dtype=tl.uint8)
            tl.store(flags_ptr + row_i, zero_u8, mask=in_i)
            for r in tl.static_range(KNN_K):
                tl.store(knn_valid_ptr + row_i * KNN_K + r, zero_u8, mask=in_i)
            if USE_ANTIPODAL and K_OPP > 0:
                for r in tl.static_range(K_OPP):
                    tl.store(opp_valid_ptr + row_i * K_OPP + r, zero_u8, mask=in_i)
            return

        depth_b = tl.load(poses_ptr + b * 15 + 2).to(tl.float32)
        x_shift = depth_b - gripper_depth

        c_off_i = row_i * 5
        in_fi = tl.load(cloud_ptr + c_off_i + 3, mask=raw_vi, other=0.0).to(tl.float32)
        out_fi = tl.load(cloud_ptr + c_off_i + 4, mask=raw_vi, other=0.0).to(tl.float32)
        is_in_i = raw_vi & (in_fi > 0.5)
        is_out_i = raw_vi & (out_fi > 0.5)
        has_io_i = raw_vi & ((in_fi != 0.0) | (out_fi != 0.0))

        xi = tl.where(
            has_io_i,
            tl.load(cloud_ptr + c_off_i + 0, mask=has_io_i, other=0.0).to(tl.float32) + x_shift,
            0.0,
        )
        yi = tl.where(
            has_io_i, tl.load(cloud_ptr + c_off_i + 1, mask=has_io_i, other=0.0).to(tl.float32), 0.0
        )
        zi = tl.where(
            has_io_i, tl.load(cloud_ptr + c_off_i + 2, mask=has_io_i, other=0.0).to(tl.float32), 0.0
        )

        tl.store(canon_xyz_ptr + row_i * 3 + 0, xi, mask=in_i)
        tl.store(canon_xyz_ptr + row_i * 3 + 1, yi, mask=in_i)
        tl.store(canon_xyz_ptr + row_i * 3 + 2, zi, mask=in_i)
        fl_i = (
            eff_vi.to(tl.uint8)
            | (is_in_i.to(tl.uint8) << 1)
            | (is_out_i.to(tl.uint8) << 2)
            | (raw_vi.to(tl.uint8) << 3)
        )
        tl.store(flags_ptr + row_i, fl_i, mask=in_i)

        j = tl.arange(0, BLOCK_J)
        in_j = j < P
        row_j = base_m + j.to(tl.int64)
        raw_vj = in_j & (tl.load(mask_ptr + row_j, mask=in_j, other=0) != 0)
        eff_vj = raw_vj | (in_j & (j == 0) & (~any_v_b))
        c_off_j = row_j * 5
        in_fj = tl.load(cloud_ptr + c_off_j + 3, mask=raw_vj, other=0.0).to(tl.float32)
        out_fj = tl.load(cloud_ptr + c_off_j + 4, mask=raw_vj, other=0.0).to(tl.float32)
        has_io_j = raw_vj & ((in_fj != 0.0) | (out_fj != 0.0))

        xj = tl.where(
            has_io_j,
            tl.load(cloud_ptr + c_off_j + 0, mask=has_io_j, other=0.0).to(tl.float32) + x_shift,
            0.0,
        )
        yj = tl.where(
            has_io_j, tl.load(cloud_ptr + c_off_j + 1, mask=has_io_j, other=0.0).to(tl.float32), 0.0
        )
        zj = tl.where(
            has_io_j, tl.load(cloud_ptr + c_off_j + 2, mask=has_io_j, other=0.0).to(tl.float32), 0.0
        )

        dx = xi[:, None] - xj[None, :]
        dy = yi[:, None] - yj[None, :]
        dz = zi[:, None] - zj[None, :]
        d2_xz = _sqdist_2d_cdist_order(dx, dz)

        base_i32 = (b * P).to(tl.int32)
        self_i32 = base_i32 + i

        # --- Pass 1: 3D Euclidean kNN (exact `_sqdist_3d_cdist_order` via `d2_xz + dy*dy`) ---
        if KNN_K > 0:
            dist = tl.sqrt_rn(_add_sq_cdist_order(d2_xz, dy)) + 0.0
            d_bits = dist.to(tl.int32, bitcast=True).to(tl.int64)
            knn_ok = eff_vi[:, None] & eff_vj[None, :] & (i[:, None] != j[None, :])
            keys = tl.where(knn_ok, (d_bits << 32) | j[None, :].to(tl.int64), _INF_KEY_TL)

            for r in tl.static_range(KNN_K):
                mn = tl.min(keys, axis=1)
                keys = tl.where(keys == mn[:, None], _INF_KEY_TL, keys)
                hit = eff_vi & (mn != _INF_KEY_TL)
                d_out = tl.where(
                    hit, (mn >> 32).to(tl.int32).to(tl.float32, bitcast=True), float("inf")
                )
                j_local = (mn & 0x7FFFFFFF).to(tl.int32)
                idx_out = tl.where(hit, base_i32 + j_local, self_i32)
                kv_out = (hit & (d_out <= knn_cutoff)).to(tl.uint8)
                out_off = row_i * KNN_K + r
                tl.store(knn_idx_ptr + out_off, idx_out, mask=in_i)
                tl.store(knn_dist_ptr + out_off, d_out, mask=in_i)
                tl.store(knn_valid_ptr + out_off, kv_out, mask=in_i)

        # --- Pass 2: Opposite-side coaxial inner contacts (reusing `d2_xz` in registers!) ---
        if USE_ANTIPODAL and K_OPP > 0:
            inner_i = eff_vi & is_in_i
            if tl.max(inner_i.to(tl.int32), axis=0) == 0:
                zero_u8 = tl.zeros((BLOCK_I,), dtype=tl.uint8)
                inf_vec = tl.full((BLOCK_I,), float("inf"), dtype=tl.float32)
                for r in tl.static_range(K_OPP):
                    out_off = row_i * K_OPP + r
                    tl.store(opp_idx_ptr + out_off, self_i32, mask=in_i)
                    tl.store(opp_valid_ptr + out_off, zero_u8, mask=in_i)
                    tl.store(opp_dist_ptr + out_off, inf_vec, mask=in_i)
            else:
                inner_j = eff_vj & (raw_vj & (in_fj > 0.5))
                coax = tl.sqrt_rn(d2_xz) + 0.0
                c_bits = coax.to(tl.int32, bitcast=True).to(tl.int64)
                opp_ok = (
                    inner_i[:, None]
                    & inner_j[None, :]
                    & ((yi[:, None] * yj[None, :]) < 0.0)
                    & (coax <= antipodal_cutoff)
                )
                okeys = tl.where(opp_ok, (c_bits << 32) | j[None, :].to(tl.int64), _INF_KEY_TL)

                for r in tl.static_range(K_OPP):
                    mn = tl.min(okeys, axis=1)
                    okeys = tl.where(okeys == mn[:, None], _INF_KEY_TL, okeys)
                    hit = inner_i & (mn != _INF_KEY_TL)
                    d_out = tl.where(
                        hit, (mn >> 32).to(tl.int32).to(tl.float32, bitcast=True), float("inf")
                    )
                    j_local = (mn & 0x7FFFFFFF).to(tl.int32)
                    idx_out = tl.where(hit, base_i32 + j_local, self_i32)
                    out_off = row_i * K_OPP + r
                    tl.store(opp_idx_ptr + out_off, idx_out, mask=in_i)
                    tl.store(opp_valid_ptr + out_off, hit.to(tl.uint8), mask=in_i)
                    tl.store(opp_dist_ptr + out_off, d_out, mask=in_i)

    @triton.jit
    def _gehgn_node_geom_dense_kernel(
        cloud_ptr,  # (M, 5) fp32
        xyz_ptr,  # (M, 3) fp32
        flags_ptr,  # (M,) u8
        poses_ptr,  # (B, 15) fp32
        origin_ptr,  # (B, 3) fp32
        view_ptr,  # (B, 3) fp32
        knn_idx_ptr,  # (M, KNN_K) int32
        knn_dist_ptr,  # (M, KNN_K) fp32
        out_normal_ptr,  # (M, 3) fp32
        out_near_ptr,  # (M,) fp32
        out_point_ptr,  # (M, 18) fp32
        out_rel_ptr,  # (M, 4, 6) fp32
        n_nodes,
        P,
        KNN_K: tl.constexpr,
        K_PCA: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Dense strictly-FP32 PCA normals + 4-box SDF + 18-D point + (4,6) relative (skips inactive CTAs)."""
        n = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_n = n < n_nodes
        fl = tl.load(flags_ptr + n, mask=in_n, other=0)
        vn = in_n & ((fl & 1) != 0)
        if tl.max(vn.to(tl.int32), axis=0) == 0:
            return

        x = tl.load(xyz_ptr + n * 3 + 0, mask=vn, other=0.0).to(tl.float32)
        y = tl.load(xyz_ptr + n * 3 + 1, mask=vn, other=0.0).to(tl.float32)
        z = tl.load(xyz_ptr + n * 3 + 2, mask=vn, other=0.0).to(tl.float32)
        raw_vn = in_n & ((fl & 8) != 0)
        inner_f = tl.load(cloud_ptr + n * 5 + 3, mask=raw_vn, other=0.0).to(tl.float32)
        outer_f = tl.load(cloud_ptr + n * 5 + 4, mask=raw_vn, other=0.0).to(tl.float32)

        b = n // P
        pbase = b * 15
        w = tl.load(poses_ptr + pbase + 0, mask=vn, other=0.05).to(tl.float32)
        d = tl.load(poses_ptr + pbase + 2, mask=vn, other=0.02).to(tl.float32)
        ox = tl.load(origin_ptr + b * 3 + 0, mask=vn, other=0.0).to(tl.float32)
        oy = tl.load(origin_ptr + b * 3 + 1, mask=vn, other=0.0).to(tl.float32)
        oz = tl.load(origin_ptr + b * 3 + 2, mask=vn, other=0.0).to(tl.float32)
        vy = tl.load(view_ptr + b * 3 + 1, mask=vn, other=0.0).to(tl.float32)
        vz = tl.load(view_ptr + b * 3 + 2, mask=vn, other=0.0).to(tl.float32)

        mx = tl.zeros((BLOCK_N,), dtype=tl.float32)
        my = tl.zeros((BLOCK_N,), dtype=tl.float32)
        mz = tl.zeros((BLOCK_N,), dtype=tl.float32)
        vcnt = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k in tl.static_range(K_PCA):
            dist_k = tl.load(knn_dist_ptr + n * KNN_K + k, mask=vn, other=float("inf")).to(
                tl.float32
            )
            ok_k = vn & (dist_k < float("inf"))
            jk = tl.load(knn_idx_ptr + n * KNN_K + k, mask=ok_k, other=0).to(tl.int64)
            sx = tl.load(xyz_ptr + jk * 3 + 0, mask=ok_k, other=0.0).to(tl.float32)
            sy = tl.load(xyz_ptr + jk * 3 + 1, mask=ok_k, other=0.0).to(tl.float32)
            sz = tl.load(xyz_ptr + jk * 3 + 2, mask=ok_k, other=0.0).to(tl.float32)
            mx += tl.where(ok_k, sx, 0.0)
            my += tl.where(ok_k, sy, 0.0)
            mz += tl.where(ok_k, sz, 0.0)
            vcnt += tl.where(ok_k, 1.0, 0.0)

        has_any = vcnt > 0.0
        vcnt_safe = tl.maximum(vcnt, 1.0)
        mx = tl.div_rn(mx, vcnt_safe)
        my = tl.div_rn(my, vcnt_safe)
        mz = tl.div_rn(mz, vcnt_safe)

        c00 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c01 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c02 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c11 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c12 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        c22 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k in tl.static_range(K_PCA):
            dist_k = tl.load(knn_dist_ptr + n * KNN_K + k, mask=vn, other=float("inf")).to(
                tl.float32
            )
            ok_k = vn & (dist_k < float("inf"))
            jk = tl.load(knn_idx_ptr + n * KNN_K + k, mask=ok_k, other=0).to(tl.int64)
            dx = tl.where(
                ok_k, tl.load(xyz_ptr + jk * 3 + 0, mask=ok_k, other=0.0).to(tl.float32) - mx, 0.0
            )
            dy = tl.where(
                ok_k, tl.load(xyz_ptr + jk * 3 + 1, mask=ok_k, other=0.0).to(tl.float32) - my, 0.0
            )
            dz = tl.where(
                ok_k, tl.load(xyz_ptr + jk * 3 + 2, mask=ok_k, other=0.0).to(tl.float32) - mz, 0.0
            )
            c00 += dx * dx
            c01 += dx * dy
            c02 += dx * dz
            c11 += dy * dy
            c12 += dy * dz
            c22 += dz * dz

        q_tr = tl.div_rn(c00 + c11 + c22, 3.0)
        t00 = c00 - q_tr
        t11 = c11 - q_tr
        t22 = c22 - q_tr
        p_norm = tl.sqrt_rn(
            tl.div_rn(
                t00 * t00 + t11 * t11 + t22 * t22 + 2.0 * (c01 * c01 + c02 * c02 + c12 * c12), 6.0
            )
        )
        p_safe = tl.maximum(p_norm, 1e-20)
        a0 = tl.div_rn(t00, p_safe)
        a1 = tl.div_rn(c01, p_safe)
        a2 = tl.div_rn(c02, p_safe)
        b0 = a1
        b1 = tl.div_rn(t11, p_safe)
        b2 = tl.div_rn(c12, p_safe)
        d0 = a2
        d1 = b2
        d2 = tl.div_rn(t22, p_safe)

        bc0 = b1 * d2 - b2 * d1
        bc1 = b2 * d0 - b0 * d2
        bc2 = b0 * d1 - b1 * d0
        det_half = (a0 * bc0 + a1 * bc1 + a2 * bc2) * 0.5
        clamped_dh = tl.minimum(tl.maximum(det_half, -1.0 + 1e-7), 1.0 - 1e-7)
        phi = tl.div_rn(_tl_libdevice.acos(clamped_dh), 3.0)
        smallest = q_tr + 2.0 * p_norm * _tl_libdevice.cos(phi + 2.0943951023931953)

        s00 = c00 - smallest
        s11 = c11 - smallest
        s22 = c22 - smallest
        cr0_x = c01 * c12 - c02 * s11
        cr0_y = c02 * c01 - s00 * c12
        cr0_z = s00 * s11 - c01 * c01
        cr1_x = s11 * s22 - c12 * c12
        cr1_y = c12 * c02 - c01 * s22
        cr1_z = c01 * c12 - s11 * c02
        cr2_x = c12 * c02 - s22 * c01
        cr2_y = s22 * s00 - c02 * c02
        cr2_z = c02 * c01 - c12 * s00

        l0 = tl.sqrt_rn(cr0_x * cr0_x + cr0_y * cr0_y + cr0_z * cr0_z)
        l1 = tl.sqrt_rn(cr1_x * cr1_x + cr1_y * cr1_y + cr1_z * cr1_z)
        l2 = tl.sqrt_rn(cr2_x * cr2_x + cr2_y * cr2_y + cr2_z * cr2_z)

        pick1 = (l1 > l0) & (l1 >= l2)
        pick2 = (l2 > l0) & (l2 > l1)
        nx = tl.where(pick2, cr2_x, tl.where(pick1, cr1_x, cr0_x))
        ny = tl.where(pick2, cr2_y, tl.where(pick1, cr1_y, cr0_y))
        nz = tl.where(pick2, cr2_z, tl.where(pick1, cr1_z, cr0_z))
        nlen = tl.where(pick2, l2, tl.where(pick1, l1, l0))

        rc0_x = tl.abs(c01 * c12 - c02 * c11)
        rc0_y = tl.abs(c02 * c01 - c00 * c12)
        rc0_z = tl.abs(c00 * c11 - c01 * c01)
        rc1_x = tl.abs(c11 * c22 - c12 * c12)
        rc1_y = tl.abs(c12 * c02 - c01 * c22)
        rc1_z = tl.abs(c01 * c12 - c11 * c02)
        rc_max = tl.maximum(
            tl.maximum(tl.maximum(rc0_x, rc0_y), tl.maximum(rc0_z, rc1_x)),
            tl.maximum(rc1_y, rc1_z),
        )
        rc2_y = tl.abs(c22 * c00 - c02 * c02)
        rc_max = tl.maximum(rc_max, rc2_y)
        cov_sq_max = tl.maximum(
            tl.maximum(tl.maximum(c00 * c00, c11 * c11), tl.maximum(c22 * c22, c01 * c01)),
            tl.maximum(c02 * c02, c12 * c12),
        )
        bad_n = (nlen < 1e-10) | (rc_max <= 1e-6 * cov_sq_max)
        nlen_safe = tl.maximum(nlen, 1e-20)
        nx = tl.where(bad_n, 1.0, tl.div_rn(nx, nlen_safe))
        ny = tl.where(bad_n, 0.0, tl.div_rn(ny, nlen_safe))
        nz = tl.where(bad_n, 0.0, tl.div_rn(nz, nlen_safe))

        rx = ox - x
        ry = oy - y
        rz = oz - z
        facing = nx * rx + ny * ry + nz * rz
        r00 = tl.load(poses_ptr + pbase + 3, mask=vn, other=1.0).to(tl.float32)
        r01 = tl.load(poses_ptr + pbase + 4, mask=vn, other=0.0).to(tl.float32)
        r02 = tl.load(poses_ptr + pbase + 5, mask=vn, other=0.0).to(tl.float32)
        r10 = tl.load(poses_ptr + pbase + 6, mask=vn, other=0.0).to(tl.float32)
        r11 = tl.load(poses_ptr + pbase + 7, mask=vn, other=1.0).to(tl.float32)
        r12 = tl.load(poses_ptr + pbase + 8, mask=vn, other=0.0).to(tl.float32)
        r20 = tl.load(poses_ptr + pbase + 9, mask=vn, other=0.0).to(tl.float32)
        r21 = tl.load(poses_ptr + pbase + 10, mask=vn, other=0.0).to(tl.float32)
        r22 = tl.load(poses_ptr + pbase + 11, mask=vn, other=1.0).to(tl.float32)
        cn0 = r00 * nx + r01 * ny + r02 * nz
        cn1 = r10 * nx + r11 * ny + r12 * nz
        cn2 = r20 * nx + r21 * ny + r22 * nz
        ac0 = tl.abs(cn0)
        ac1 = tl.abs(cn1)
        ac2 = tl.abs(cn2)
        dom1 = (ac1 > ac0) & (ac1 >= ac2)
        dom2 = (ac2 > ac0) & (ac2 > ac1)
        dom_val = tl.where(dom2, cn2, tl.where(dom1, cn1, cn0))
        sign = tl.where(facing == 0.0, dom_val, facing)
        flip = sign < 0.0
        nx = tl.where(has_any, tl.where(flip, -nx, nx), 1.0)
        ny = tl.where(has_any, tl.where(flip, -ny, ny), 0.0)
        nz = tl.where(has_any, tl.where(flip, -nz, nz), 0.0)

        tl.store(out_normal_ptr + n * 3 + 0, nx, mask=vn)
        tl.store(out_normal_ptr + n * 3 + 1, ny, mask=vn)
        tl.store(out_normal_ptr + n * 3 + 2, nz, mask=vn)

        inside = w * 0.5
        outside = inside + 0.01
        left_d = _box_sdf_scalar(x, y, z, -0.02, -outside, -0.01, d, -inside, 0.01)
        right_d = _box_sdf_scalar(x, y, z, -0.02, inside, -0.01, d, outside, 0.01)
        palm_d = _box_sdf_scalar(x, y, z, -0.03, -outside, -0.01, -0.02, outside, 0.01)
        center_d = _box_sdf_scalar(x, y, z, -0.02, -inside, -0.01, d, inside, 0.01)
        near = tl.minimum(left_d, right_d)
        far = tl.maximum(left_d, right_d)
        tl.store(out_near_ptr + n, near, mask=vn)

        ay = tl.abs(y)
        az = tl.abs(z)
        inv_rlen = 1.0 / (tl.sqrt_rn(rx * rx + ry * ry + rz * rz) + 1e-6)
        n_dot_uray = (nx * rx + ny * ry + nz * rz) * inv_rlen

        p_out = n * 18
        tl.store(out_point_ptr + p_out + 0, 20.0 * x, mask=vn)
        tl.store(out_point_ptr + p_out + 1, 20.0 * ay, mask=vn)
        tl.store(out_point_ptr + p_out + 2, 20.0 * az, mask=vn)
        tl.store(
            out_point_ptr + p_out + 3,
            tl.minimum(tl.maximum(tl.div_rn(x + 0.02, tl.maximum(d + 0.02, 1e-6)), -2.0), 3.0),
            mask=vn,
        )
        tl.store(
            out_point_ptr + p_out + 4,
            tl.minimum(tl.div_rn(ay, tl.maximum(inside, 0.005)), 3.0),
            mask=vn,
        )
        tl.store(out_point_ptr + p_out + 5, tl.minimum(100.0 * az, 3.0), mask=vn)
        tl.store(out_point_ptr + p_out + 6, 20.0 * near, mask=vn)
        tl.store(out_point_ptr + p_out + 7, 20.0 * far, mask=vn)
        tl.store(out_point_ptr + p_out + 8, 20.0 * palm_d, mask=vn)
        tl.store(out_point_ptr + p_out + 9, 20.0 * center_d, mask=vn)
        tl.store(
            out_point_ptr + p_out + 10, tl.where(tl.minimum(near, palm_d) < 0.0, 1.0, 0.0), mask=vn
        )
        tl.store(out_point_ptr + p_out + 11, inner_f, mask=vn)
        tl.store(out_point_ptr + p_out + 12, outer_f, mask=vn)
        tl.store(out_point_ptr + p_out + 13, 20.0 * y * vy, mask=vn)
        tl.store(out_point_ptr + p_out + 14, 20.0 * z * vz, mask=vn)
        tl.store(out_point_ptr + p_out + 15, nx, mask=vn)
        tl.store(out_point_ptr + p_out + 16, 20.0 * y * ny, mask=vn)
        tl.store(out_point_ptr + p_out + 17, n_dot_uray, mask=vn)

        x20 = 20.0 * x
        az20 = 20.0 * az
        r_out = n * 24
        tl.store(out_rel_ptr + r_out + 0, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 1, 20.0 * (-y - inside), mask=vn)
        tl.store(out_rel_ptr + r_out + 2, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 3, 20.0 * left_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 4, -ny, mask=vn)
        tl.store(out_rel_ptr + r_out + 5, inner_f, mask=vn)

        tl.store(out_rel_ptr + r_out + 6, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 7, 20.0 * (y - inside), mask=vn)
        tl.store(out_rel_ptr + r_out + 8, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 9, 20.0 * right_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 10, ny, mask=vn)
        tl.store(out_rel_ptr + r_out + 11, inner_f, mask=vn)

        tl.store(out_rel_ptr + r_out + 12, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 13, 20.0 * ay, mask=vn)
        tl.store(out_rel_ptr + r_out + 14, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 15, 20.0 * palm_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 16, nx, mask=vn)
        tl.store(out_rel_ptr + r_out + 17, inner_f, mask=vn)

        tl.store(out_rel_ptr + r_out + 18, x20, mask=vn)
        tl.store(out_rel_ptr + r_out + 19, 20.0 * ay, mask=vn)
        tl.store(out_rel_ptr + r_out + 20, az20, mask=vn)
        tl.store(out_rel_ptr + r_out + 21, 20.0 * center_d, mask=vn)
        tl.store(out_rel_ptr + r_out + 22, nx, mask=vn)
        tl.store(out_rel_ptr + r_out + 23, inner_f, mask=vn)

    @triton.jit
    def _gehgn_edge_geom_dense_kernel(
        cloud_ptr,
        xyz_ptr,
        normal_ptr,
        flags_ptr,
        idx_ptr,  # int32
        valid_ptr,  # u8
        out_edge_ptr,
        total_edges,
        KNN_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Dense strictly-FP32 10-D local edge feature kernel skipping invalid edges & padded buckets."""
        e = tl.program_id(0).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        ve = e < total_edges
        ok = ve & (tl.load(valid_ptr + e, mask=ve, other=0) != 0)
        if tl.max(ok.to(tl.int32), axis=0) == 0:
            return
        i = e // KNN_K
        j = tl.load(idx_ptr + e, mask=ok, other=0).to(tl.int64)

        xi = tl.load(xyz_ptr + i * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        yi = tl.load(xyz_ptr + i * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        zi = tl.load(xyz_ptr + i * 3 + 2, mask=ok, other=0.0).to(tl.float32)
        xj = tl.load(xyz_ptr + j * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        yj = tl.load(xyz_ptr + j * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        zj = tl.load(xyz_ptr + j * 3 + 2, mask=ok, other=0.0).to(tl.float32)

        dx = xj - xi
        dy = yj - yi
        dz = zj - zi
        length = tl.sqrt_rn(dx * dx + dy * dy + dz * dz)
        inv_l = 1.0 / (length + 1e-6)
        ux = dx * inv_l
        uy = dy * inv_l
        uz = dz * inv_l

        nix = tl.load(normal_ptr + i * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        niy = tl.load(normal_ptr + i * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        niz = tl.load(normal_ptr + i * 3 + 2, mask=ok, other=0.0).to(tl.float32)
        njx = tl.load(normal_ptr + j * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        njy = tl.load(normal_ptr + j * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        njz = tl.load(normal_ptr + j * 3 + 2, mask=ok, other=0.0).to(tl.float32)

        raw_i = ok & ((tl.load(flags_ptr + i, mask=ok, other=0) & 8) != 0)
        raw_j = ok & ((tl.load(flags_ptr + j, mask=ok, other=0) & 8) != 0)
        in_i = tl.load(cloud_ptr + i * 5 + 3, mask=raw_i, other=0.0).to(tl.float32)
        in_j = tl.load(cloud_ptr + j * 5 + 3, mask=raw_j, other=0.0).to(tl.float32)

        obase = e * 10
        tl.store(out_edge_ptr + obase + 0, 20.0 * dx, mask=ok)
        tl.store(out_edge_ptr + obase + 1, 400.0 * yi * dy, mask=ok)
        tl.store(out_edge_ptr + obase + 2, 400.0 * zi * dz, mask=ok)
        tl.store(out_edge_ptr + obase + 3, 400.0 * yi * yj, mask=ok)
        tl.store(out_edge_ptr + obase + 4, 20.0 * length, mask=ok)
        tl.store(out_edge_ptr + obase + 5, nix * njx + niy * njy + niz * njz, mask=ok)
        tl.store(out_edge_ptr + obase + 6, nix * ux + niy * uy + niz * uz, mask=ok)
        tl.store(out_edge_ptr + obase + 7, njx * ux + njy * uy + njz * uz, mask=ok)
        tl.store(out_edge_ptr + obase + 8, in_i, mask=ok)
        tl.store(out_edge_ptr + obase + 9, tl.where(in_i != in_j, 1.0, 0.0), mask=ok)

    @triton.jit
    def _gehgn_antipodal_geom_dense_kernel(
        xyz_ptr,
        normal_ptr,
        poses_ptr,
        near_ptr,
        opp_idx_ptr,  # int32
        opp_valid_ptr,  # u8
        opp_dist_ptr,
        out_anti_ptr,
        total_edges,
        P,
        K_OPP: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Dense strictly-FP32 9-D antipodal edge feature kernel skipping invalid edges & outer CTAs."""
        e = tl.program_id(0).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        ve = e < total_edges
        ok = ve & (tl.load(opp_valid_ptr + e, mask=ve, other=0) != 0)
        if tl.max(ok.to(tl.int32), axis=0) == 0:
            return
        i = e // K_OPP
        j = tl.load(opp_idx_ptr + e, mask=ok, other=0).to(tl.int64)
        b = i // P

        xi = tl.load(xyz_ptr + i * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        yi = tl.load(xyz_ptr + i * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        zi = tl.load(xyz_ptr + i * 3 + 2, mask=ok, other=0.0).to(tl.float32)
        xj = tl.load(xyz_ptr + j * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        yj = tl.load(xyz_ptr + j * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        zj = tl.load(xyz_ptr + j * 3 + 2, mask=ok, other=0.0).to(tl.float32)

        dx = xj - xi
        dy = yj - yi
        dz = zj - zi
        inv_l = 1.0 / (tl.sqrt_rn(dx * dx + dy * dy + dz * dz) + 1e-6)
        ux = dx * inv_l
        uy = dy * inv_l
        uz = dz * inv_l

        nix = tl.load(normal_ptr + i * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        niy = tl.load(normal_ptr + i * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        niz = tl.load(normal_ptr + i * 3 + 2, mask=ok, other=0.0).to(tl.float32)
        njx = tl.load(normal_ptr + j * 3 + 0, mask=ok, other=0.0).to(tl.float32)
        njy = tl.load(normal_ptr + j * 3 + 1, mask=ok, other=0.0).to(tl.float32)
        njz = tl.load(normal_ptr + j * 3 + 2, mask=ok, other=0.0).to(tl.float32)

        w = tl.maximum(tl.load(poses_ptr + b * 15 + 0, mask=ok, other=0.05).to(tl.float32), 0.005)
        dist = tl.load(opp_dist_ptr + e, mask=ok, other=0.0).to(tl.float32)
        near_i = tl.load(near_ptr + i, mask=ok, other=0.0).to(tl.float32)
        near_j = tl.load(near_ptr + j, mask=ok, other=0.0).to(tl.float32)

        obase = e * 9
        tl.store(out_anti_ptr + obase + 0, tl.abs(dy) / w, mask=ok)
        tl.store(out_anti_ptr + obase + 1, 20.0 * dist, mask=ok)
        tl.store(out_anti_ptr + obase + 2, 20.0 * dx, mask=ok)
        tl.store(out_anti_ptr + obase + 3, 400.0 * zi * dz, mask=ok)
        tl.store(out_anti_ptr + obase + 4, -(nix * ux + niy * uy + niz * uz), mask=ok)
        tl.store(out_anti_ptr + obase + 5, njx * ux + njy * uy + njz * uz, mask=ok)
        tl.store(out_anti_ptr + obase + 6, -(nix * njx + niy * njy + niz * njz), mask=ok)
        tl.store(out_anti_ptr + obase + 7, 20.0 * near_i, mask=ok)
        tl.store(out_anti_ptr + obase + 8, 20.0 * near_j, mask=ok)

    @triton.jit
    def _linear_ln_gelu_infer_kernel(
        x_ptr,  # (N, D_IN) fp32 or work_dtype
        mask_ptr,  # (N,) u8
        w0_t_ptr,  # (BLOCK_IN, BLOCK_W) pre-padded work_dtype
        b0_ptr,  # (BLOCK_W,) fp32
        ln_w_ptr,  # (BLOCK_W,) fp32
        ln_b_ptr,  # (BLOCK_W,) fp32
        out_ptr,  # (N, W) work_dtype
        n_rows,
        eps,
        D_IN: tl.constexpr,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_IN: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_BIT: tl.constexpr,
    ):
        """Pure-inference `Linear(D_IN<=32, W) -> LayerNorm(W) -> GELU` with masked CTA skip."""
        r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = r < n_rows
        if HAS_MASK:
            active = rm & ((tl.load(mask_ptr + r, mask=rm, other=0) & MASK_BIT) != 0)
            if tl.max(active.to(tl.int32), axis=0) == 0:
                return
        else:
            active = rm

        d = tl.arange(0, BLOCK_IN)
        c = tl.arange(0, BLOCK_W)
        dm = d < D_IN
        cm = c < W
        m_in = active[:, None] & dm[None, :]
        m_out = active[:, None] & cm[None, :]

        x_in = tl.load(x_ptr + r[:, None] * D_IN + d[None, :], mask=m_in, other=0.0)
        w0 = tl.load(w0_t_ptr + d[:, None] * BLOCK_W + c[None, :])
        b0 = tl.load(b0_ptr + c).to(tl.float32)
        ln_w = tl.load(ln_w_ptr + c).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + c).to(tl.float32)

        if USE_BF16_DOT:
            acc = tl.dot(x_in.to(tl.bfloat16), w0.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc = tl.dot(x_in.to(tl.float32), w0.to(tl.float32), input_precision="ieee")

        x_lin = tl.where(m_out, acc + b0[None, :], 0.0)
        inv_w: tl.constexpr = 1.0 / float(W)
        mean = tl.sum(x_lin, axis=1) * inv_w
        diff = tl.where(m_out, x_lin - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) * inv_w
        rstd = tl.rsqrt(var + eps)
        y = diff * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
        inv_sqrt2: tl.constexpr = 0.7071067811865475
        out = y * (0.5 * (1.0 + tl.erf(y * inv_sqrt2)))
        tl.store(out_ptr + r[:, None] * W + c[None, :], out, mask=m_out)

    @triton.jit
    def _linear_ln_infer_kernel(
        x_ptr,  # (N, W) work_dtype
        mask_ptr,  # (N,) u8
        w_t_ptr,  # (BLOCK_W, BLOCK_W) pre-padded work_dtype
        b_ptr,  # (BLOCK_W,) fp32
        ln_w_ptr,  # (BLOCK_W,) fp32
        ln_b_ptr,  # (BLOCK_W,) fp32
        out_ptr,  # (N, W) work_dtype
        n_rows,
        eps,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_BIT: tl.constexpr,
    ):
        """Pure-inference fused `Linear(W, W) -> LayerNorm(W)` (point_encoder tail)."""
        r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = r < n_rows
        if HAS_MASK:
            active = rm & ((tl.load(mask_ptr + r, mask=rm, other=0) & MASK_BIT) != 0)
            if tl.max(active.to(tl.int32), axis=0) == 0:
                return
        else:
            active = rm

        c = tl.arange(0, BLOCK_W)
        cm = c < W
        m2 = active[:, None] & cm[None, :]
        x = tl.load(x_ptr + r[:, None] * W + c[None, :], mask=m2, other=0.0)
        w = tl.load(w_t_ptr + c[:, None] * BLOCK_W + c[None, :])
        b = tl.load(b_ptr + c).to(tl.float32)
        ln_w = tl.load(ln_w_ptr + c).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + c).to(tl.float32)

        if USE_BF16_DOT:
            acc = tl.dot(x.to(tl.bfloat16), w.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc = tl.dot(x.to(tl.float32), w.to(tl.float32), input_precision="ieee")

        x_lin = tl.where(m2, acc + b[None, :], 0.0)
        inv_w: tl.constexpr = 1.0 / float(W)
        mean = tl.sum(x_lin, axis=1) * inv_w
        diff = tl.where(m2, x_lin - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) * inv_w
        rstd = tl.rsqrt(var + eps)
        out = diff * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
        tl.store(out_ptr + r[:, None] * W + c[None, :], out, mask=m2)

    @triton.jit
    def _split_plane_edge_infer_kernel(
        h_ptr,  # (E, W) work_dtype
        valid_ptr,  # (E,) u8
        w_t_ptr,  # (S, BLOCK_W, BLOCK_W) pre-padded work_dtype
        b_ptr,  # (S, BLOCK_W) fp32
        out_ptr,  # (S, E, W) work_dtype
        n_edges,
        W: tl.constexpr,
        S: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        """Pure-inference split-plane edge GEMM with pre-padded weights, invalid-CTA skip, and L2 hints."""
        pid = tl.program_id(0).to(tl.int64)
        e = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        em = e < n_edges
        if HAS_MASK:
            active = em & (tl.load(valid_ptr + e, mask=em, other=0) != 0)
            if tl.max(active.to(tl.int32), axis=0) == 0:
                return
        else:
            active = em

        c = tl.arange(0, BLOCK_W)
        cm = c < W
        m = active[:, None] & cm[None, :]
        h_raw = tl.load(h_ptr + e[:, None] * W + c[None, :], mask=m, other=0.0)
        h = h_raw.to(tl.bfloat16) if USE_BF16_DOT else h_raw.to(tl.float32)

        plane_stride = n_edges.to(tl.int64) * W
        for s in tl.static_range(S):
            ws = tl.load(w_t_ptr + s * (BLOCK_W * BLOCK_W) + c[:, None] * BLOCK_W + c[None, :])
            bs = tl.load(b_ptr + s * BLOCK_W + c).to(tl.float32)
            if USE_BF16_DOT:
                y = tl.dot(h, ws.to(tl.bfloat16), out_dtype=tl.float32) + bs[None, :]
            else:
                y = tl.dot(h, ws.to(tl.float32), input_precision="ieee") + bs[None, :]
            if s >= 2:
                tl.store(
                    out_ptr + s * plane_stride + e[:, None] * W + c[None, :],
                    y,
                    mask=m,
                    eviction_policy="evict_first",
                )
            else:
                tl.store(out_ptr + s * plane_stride + e[:, None] * W + c[None, :], y, mask=m)

    @triton.jit
    def _fused_snv_infer_kernel(
        nodes_ptr,  # (M, W) work_dtype
        mask_ptr,  # (M,) u8
        w_snv_t_ptr,  # (3, BLOCK_W, BLOCK_W) pre-padded work_dtype
        b_val_ptr,  # (BLOCK_W,) fp32
        out_snv_ptr,  # (M, 3*W) work_dtype
        M,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_BIT: tl.constexpr,
    ):
        """Pure-inference fused `[source, neighbor, value]` projection with masked CTA skip."""
        r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = r < M
        if HAS_MASK:
            active = rm & ((tl.load(mask_ptr + r, mask=rm, other=0) & MASK_BIT) != 0)
            if tl.max(active.to(tl.int32), axis=0) == 0:
                return
        else:
            active = rm

        c = tl.arange(0, BLOCK_W)
        cm = c < W
        m2 = active[:, None] & cm[None, :]
        x_raw = tl.load(nodes_ptr + r[:, None] * W + c[None, :], mask=m2, other=0.0)
        x = x_raw.to(tl.bfloat16) if USE_BF16_DOT else x_raw.to(tl.float32)

        s_base = r[:, None] * (3 * W) + c[None, :]
        w0 = tl.load(w_snv_t_ptr + 0 * (BLOCK_W * BLOCK_W) + c[:, None] * BLOCK_W + c[None, :])
        if USE_BF16_DOT:
            y0 = tl.dot(x, w0.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            y0 = tl.dot(x, w0.to(tl.float32), input_precision="ieee")
        tl.store(out_snv_ptr + s_base, y0, mask=m2)

        w1 = tl.load(w_snv_t_ptr + 1 * (BLOCK_W * BLOCK_W) + c[:, None] * BLOCK_W + c[None, :])
        if USE_BF16_DOT:
            y1 = tl.dot(x, w1.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            y1 = tl.dot(x, w1.to(tl.float32), input_precision="ieee")
        tl.store(out_snv_ptr + s_base + W, y1, mask=m2)

        w2 = tl.load(w_snv_t_ptr + 2 * (BLOCK_W * BLOCK_W) + c[:, None] * BLOCK_W + c[None, :])
        bv = tl.load(b_val_ptr + c).to(tl.float32)
        if USE_BF16_DOT:
            y2 = tl.dot(x, w2.to(tl.bfloat16), out_dtype=tl.float32) + bv[None, :]
        else:
            y2 = tl.dot(x, w2.to(tl.float32), input_precision="ieee") + bv[None, :]
        tl.store(out_snv_ptr + s_base + 2 * W, y2, mask=m2)

    @triton.jit
    def _aggr_2w_l2_infer_kernel(
        snv_ptr,  # (M, 3*W) work_dtype
        e_ptr,  # (M*K, W) work_dtype
        eb_ptr,  # (M*K, W) work_dtype
        idx_ptr,  # (M, K) int32
        valid_ptr,  # (M, K) u8
        node_mask_ptr,  # (M,) u8
        missing_mean_ptr,  # (W,) work_dtype or fp32
        out_mm_ptr,  # (M, 2*W) work_dtype
        W: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_W: tl.constexpr,
        HAS_NODE_MASK: tl.constexpr,
        MASK_BIT: tl.constexpr,
        HAS_MISSING: tl.constexpr,
        KEEP_E0: tl.constexpr,
    ):
        """Pure-inference 2D-vectorized gated Mean+Max writing only `(M, 2*W)` with L2 cache hints."""
        row = tl.program_id(0).to(tl.int64)
        if HAS_NODE_MASK:  # noqa: SIM102
            if (tl.load(node_mask_ptr + row) & MASK_BIT) == 0:
                return

        k = tl.arange(0, K_PAD)
        km = k < K
        c = tl.arange(0, BLOCK_W)
        cm = c < W
        idx_base = row * K
        pos_k = idx_base + k.to(tl.int64)

        v_k = km & (tl.load(valid_ptr + pos_k, mask=km, other=0) != 0)
        cnt = tl.sum(v_k.to(tl.int32), axis=0)
        mm_base = row * (2 * W) + c
        if cnt == 0:
            if HAS_MISSING:
                mean_out = tl.load(missing_mean_ptr + c, mask=cm, other=0.0).to(tl.float32)
            else:
                mean_out = tl.zeros((BLOCK_W,), dtype=tl.float32)
            tl.store(out_mm_ptr + mm_base, mean_out, mask=cm)
            tl.store(out_mm_ptr + mm_base + W, tl.zeros((BLOCK_W,), dtype=tl.float32), mask=cm)
            return

        j_k = tl.load(idx_ptr + pos_k, mask=v_k, other=0).to(tl.int64)
        m_kw = v_k[:, None] & cm[None, :]

        src_i = tl.load(snv_ptr + row * (3 * W) + c, mask=cm, other=0.0).to(tl.float32)
        j3 = j_k[:, None] * (3 * W) + c[None, :]
        nbr_k = tl.load(snv_ptr + j3 + W, mask=m_kw, other=0.0).to(tl.float32)
        val_k = tl.load(snv_ptr + j3 + 2 * W, mask=m_kw, other=0.0).to(tl.float32)
        e_off = pos_k[:, None] * W + c[None, :]
        if KEEP_E0:
            e_k = tl.load(e_ptr + e_off, mask=m_kw, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
        else:
            e_k = tl.load(e_ptr + e_off, mask=m_kw, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        eb_k = tl.load(eb_ptr + e_off, mask=m_kw, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        gate = tl.sigmoid(src_i[None, :] + nbr_k + eb_k)
        msg = gate * (val_k + e_k)

        mean_out = tl.sum(tl.where(m_kw, msg, 0.0), axis=0) * (1.0 / cnt.to(tl.float32))
        max_out = tl.max(tl.where(m_kw, msg, float("-inf")), axis=0)

        tl.store(out_mm_ptr + mm_base, mean_out, mask=cm)
        tl.store(out_mm_ptr + mm_base + W, max_out, mask=cm)

    @triton.jit
    def _aggr_2w_1d_infer_kernel(
        snv_ptr,
        e_ptr,
        eb_ptr,
        idx_ptr,
        valid_ptr,
        node_mask_ptr,
        missing_mean_ptr,
        out_mm_ptr,
        W: tl.constexpr,
        K: tl.constexpr,
        BLOCK_W: tl.constexpr,
        HAS_NODE_MASK: tl.constexpr,
        MASK_BIT: tl.constexpr,
        HAS_MISSING: tl.constexpr,
        KEEP_E0: tl.constexpr,
    ):
        """1D-loop pure-inference fallback for `16 < K <= 32` writing `(M, 2*W)`."""
        row = tl.program_id(0).to(tl.int64)
        if HAS_NODE_MASK:  # noqa: SIM102
            if (tl.load(node_mask_ptr + row) & MASK_BIT) == 0:
                return
        c = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        cm = c < W
        src_i = tl.load(snv_ptr + row * (3 * W) + c, mask=cm, other=0.0).to(tl.float32)
        sum_m = tl.zeros((BLOCK_W,), dtype=tl.float32)
        max_m = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        cnt = 0
        idx_base = row * K
        for k in tl.static_range(K):
            if tl.load(valid_ptr + idx_base + k) != 0:
                j = tl.load(idx_ptr + idx_base + k).to(tl.int64)
                j3 = j * (3 * W) + c
                nbr_j = tl.load(snv_ptr + j3 + W, mask=cm, other=0.0).to(tl.float32)
                val_j = tl.load(snv_ptr + j3 + 2 * W, mask=cm, other=0.0).to(tl.float32)
                e_off = (idx_base + k) * W + c
                if KEEP_E0:
                    e_vec = tl.load(
                        e_ptr + e_off, mask=cm, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                else:
                    e_vec = tl.load(
                        e_ptr + e_off, mask=cm, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                eb_vec = tl.load(
                    eb_ptr + e_off, mask=cm, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                gate = tl.sigmoid(src_i + nbr_j + eb_vec)
                msg = gate * (val_j + e_vec)
                sum_m += msg
                max_m = tl.maximum(max_m, msg)
                cnt += 1
        if cnt > 0:
            mean_out = sum_m * (1.0 / cnt.to(tl.float32))
            max_out = max_m
        else:
            if HAS_MISSING:
                mean_out = tl.load(missing_mean_ptr + c, mask=cm, other=0.0).to(tl.float32)
            else:
                mean_out = tl.zeros((BLOCK_W,), dtype=tl.float32)
            max_out = tl.zeros((BLOCK_W,), dtype=tl.float32)
        mm_base = row * (2 * W) + c
        tl.store(out_mm_ptr + mm_base, mean_out, mask=cm)
        tl.store(out_mm_ptr + mm_base + W, max_out, mask=cm)

    @triton.jit
    def _fused_upd_2w_ln_gelu_res_infer_kernel(
        nodes_ptr,  # (M, W) work_dtype
        mm_ptr,  # (M, 2*W) work_dtype
        mask_ptr,  # (M,) u8
        w_upd_t_ptr,  # (3, BLOCK_W, BLOCK_W) pre-padded work_dtype
        b_upd_ptr,  # (BLOCK_W,) fp32
        ln_w_ptr,  # (BLOCK_W,) fp32
        ln_b_ptr,  # (BLOCK_W,) fp32
        out_ptr,  # (M, W) work_dtype (may alias nodes_ptr when HAS_MASK & IN_PLACE)
        eps,
        M,
        W: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_BIT: tl.constexpr,
    ):
        """Pure-inference fused `nodes + GELU(LN(Linear([nodes, mean, max])))` with masked CTA skip."""
        r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        rm = r < M
        if HAS_MASK:
            active = rm & ((tl.load(mask_ptr + r, mask=rm, other=0) & MASK_BIT) != 0)
            if tl.max(active.to(tl.int32), axis=0) == 0:
                return
        else:
            active = rm

        c = tl.arange(0, BLOCK_W)
        cm = c < W
        m2 = active[:, None] & cm[None, :]

        x0_raw = tl.load(nodes_ptr + r[:, None] * W + c[None, :], mask=m2, other=0.0)
        w0 = tl.load(w_upd_t_ptr + 0 * (BLOCK_W * BLOCK_W) + c[:, None] * BLOCK_W + c[None, :])
        if USE_BF16_DOT:
            acc = tl.dot(x0_raw.to(tl.bfloat16), w0.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc = tl.dot(x0_raw.to(tl.float32), w0.to(tl.float32), input_precision="ieee")

        mm_base = r[:, None] * (2 * W) + c[None, :]
        x1_raw = tl.load(mm_ptr + mm_base, mask=m2, other=0.0)
        w1 = tl.load(w_upd_t_ptr + 1 * (BLOCK_W * BLOCK_W) + c[:, None] * BLOCK_W + c[None, :])
        if USE_BF16_DOT:
            acc = tl.dot(x1_raw.to(tl.bfloat16), w1.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        else:
            acc = tl.dot(x1_raw.to(tl.float32), w1.to(tl.float32), acc=acc, input_precision="ieee")

        x2_raw = tl.load(mm_ptr + mm_base + W, mask=m2, other=0.0)
        w2 = tl.load(w_upd_t_ptr + 2 * (BLOCK_W * BLOCK_W) + c[:, None] * BLOCK_W + c[None, :])
        if USE_BF16_DOT:
            acc = tl.dot(x2_raw.to(tl.bfloat16), w2.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        else:
            acc = tl.dot(x2_raw.to(tl.float32), w2.to(tl.float32), acc=acc, input_precision="ieee")

        bu = tl.load(b_upd_ptr + c).to(tl.float32)

        u = tl.where(m2, acc + bu[None, :], 0.0)
        inv_w: tl.constexpr = 1.0 / float(W)
        mean = tl.sum(u, axis=1) * inv_w
        diff = tl.where(m2, u - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) * inv_w
        rstd = tl.rsqrt(var + eps)
        ln_w = tl.load(ln_w_ptr + c).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + c).to(tl.float32)
        y = diff * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
        inv_sqrt2: tl.constexpr = 0.7071067811865475
        res = y * (0.5 * (1.0 + tl.erf(y * inv_sqrt2)))
        out = x0_raw.to(tl.float32) + res
        tl.store(out_ptr + r[:, None] * W + c[None, :], out, mask=m2)

    @triton.jit
    def _jaw_dense_attn_fwd_kernel(
        query_ptr,  # (B, 4, H, D)
        kv_nodes_ptr,  # (B*P, 2, H, D)
        rel_ptr,  # (B*P, 4, 6) fp32
        flags_ptr,  # (B*P,) u8
        w_rel_ptr,  # (2, H, D, 6)
        b_rel_ptr,  # (2, H, D)
        out_ptr,  # (B, 4, H, D)
        scale,
        P,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-sync dense `(B, P)` 4-part online softmax attention reading FP32 `relative` directly."""
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        d_offs = tl.arange(0, BLOCK_D)
        dm = d_offs < D
        t_offs = tl.arange(0, BLOCK_T)
        seg_start = b * P

        q0 = tl.load(query_ptr + ((b * 4 + 0) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q1 = tl.load(query_ptr + ((b * 4 + 1) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q2 = tl.load(query_ptr + ((b * 4 + 2) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )
        q3 = tl.load(query_ptr + ((b * 4 + 3) * H + h) * D + d_offs, mask=dm, other=0.0).to(
            tl.float32
        )

        wk_base = ((0 * H + h) * D + d_offs) * 6
        bk = tl.load(b_rel_ptr + (0 * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
        bq0 = tl.sum(bk * q0, axis=0)
        bq1 = tl.sum(bk * q1, axis=0)
        bq2 = tl.sum(bk * q2, axis=0)
        bq3 = tl.sum(bk * q3, axis=0)

        wk = tl.load(w_rel_ptr + wk_base + 0, mask=dm, other=0.0).to(tl.float32)
        wkq0_0 = tl.sum(wk * q0, axis=0)
        wkq1_0 = tl.sum(wk * q1, axis=0)
        wkq2_0 = tl.sum(wk * q2, axis=0)
        wkq3_0 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 1, mask=dm, other=0.0).to(tl.float32)
        wkq0_1 = tl.sum(wk * q0, axis=0)
        wkq1_1 = tl.sum(wk * q1, axis=0)
        wkq2_1 = tl.sum(wk * q2, axis=0)
        wkq3_1 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 2, mask=dm, other=0.0).to(tl.float32)
        wkq0_2 = tl.sum(wk * q0, axis=0)
        wkq1_2 = tl.sum(wk * q1, axis=0)
        wkq2_2 = tl.sum(wk * q2, axis=0)
        wkq3_2 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 3, mask=dm, other=0.0).to(tl.float32)
        wkq0_3 = tl.sum(wk * q0, axis=0)
        wkq1_3 = tl.sum(wk * q1, axis=0)
        wkq2_3 = tl.sum(wk * q2, axis=0)
        wkq3_3 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 4, mask=dm, other=0.0).to(tl.float32)
        wkq0_4 = tl.sum(wk * q0, axis=0)
        wkq1_4 = tl.sum(wk * q1, axis=0)
        wkq2_4 = tl.sum(wk * q2, axis=0)
        wkq3_4 = tl.sum(wk * q3, axis=0)
        wk = tl.load(w_rel_ptr + wk_base + 5, mask=dm, other=0.0).to(tl.float32)
        wkq0_5 = tl.sum(wk * q0, axis=0)
        wkq1_5 = tl.sum(wk * q1, axis=0)
        wkq2_5 = tl.sum(wk * q2, axis=0)
        wkq3_5 = tl.sum(wk * q3, axis=0)

        m0 = float("-inf")
        m1 = float("-inf")
        m2 = float("-inf")
        m3 = float("-inf")
        l0 = 0.0
        l1 = 0.0
        l2 = 0.0
        l3 = 0.0
        acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        ar0_0 = 0.0
        ar0_1 = 0.0
        ar0_2 = 0.0
        ar0_3 = 0.0
        ar0_4 = 0.0
        ar0_5 = 0.0
        ar1_0 = 0.0
        ar1_1 = 0.0
        ar1_2 = 0.0
        ar1_3 = 0.0
        ar1_4 = 0.0
        ar1_5 = 0.0
        ar2_0 = 0.0
        ar2_1 = 0.0
        ar2_2 = 0.0
        ar2_3 = 0.0
        ar2_4 = 0.0
        ar2_5 = 0.0
        ar3_0 = 0.0
        ar3_1 = 0.0
        ar3_2 = 0.0
        ar3_3 = 0.0
        ar3_4 = 0.0
        ar3_5 = 0.0
        any_pts = 0

        for t_base in range(0, P, BLOCK_T):
            rel_t = t_base + t_offs
            in_t = rel_t < P
            t_idx = seg_start + rel_t.to(tl.int64)
            vt = in_t & ((tl.load(flags_ptr + t_idx, mask=in_t, other=0) & 1) != 0)
            if tl.max(vt.to(tl.int32), axis=0) > 0:
                any_pts = 1
                tm = vt[:, None] & dm[None, :]
                kn_off = ((t_idx[:, None] * 2 + 0) * H + h) * D + d_offs[None, :]
                vn_off = ((t_idx[:, None] * 2 + 1) * H + h) * D + d_offs[None, :]
                kn = tl.load(kv_nodes_ptr + kn_off, mask=tm, other=0.0).to(tl.float32)
                vn = tl.load(kv_nodes_ptr + vn_off, mask=tm, other=0.0).to(tl.float32)

                m0, l0, acc0, ar0_0, ar0_1, ar0_2, ar0_3, ar0_4, ar0_5 = _jaw_attn_fwd_part_step(
                    q0,
                    m0,
                    l0,
                    acc0,
                    ar0_0,
                    ar0_1,
                    ar0_2,
                    ar0_3,
                    ar0_4,
                    ar0_5,
                    kn,
                    vn,
                    bq0,
                    wkq0_0,
                    wkq0_1,
                    wkq0_2,
                    wkq0_3,
                    wkq0_4,
                    wkq0_5,
                    rel_ptr,
                    t_idx,
                    vt,
                    scale,
                    0,
                )
                m1, l1, acc1, ar1_0, ar1_1, ar1_2, ar1_3, ar1_4, ar1_5 = _jaw_attn_fwd_part_step(
                    q1,
                    m1,
                    l1,
                    acc1,
                    ar1_0,
                    ar1_1,
                    ar1_2,
                    ar1_3,
                    ar1_4,
                    ar1_5,
                    kn,
                    vn,
                    bq1,
                    wkq1_0,
                    wkq1_1,
                    wkq1_2,
                    wkq1_3,
                    wkq1_4,
                    wkq1_5,
                    rel_ptr,
                    t_idx,
                    vt,
                    scale,
                    1,
                )
                m2, l2, acc2, ar2_0, ar2_1, ar2_2, ar2_3, ar2_4, ar2_5 = _jaw_attn_fwd_part_step(
                    q2,
                    m2,
                    l2,
                    acc2,
                    ar2_0,
                    ar2_1,
                    ar2_2,
                    ar2_3,
                    ar2_4,
                    ar2_5,
                    kn,
                    vn,
                    bq2,
                    wkq2_0,
                    wkq2_1,
                    wkq2_2,
                    wkq2_3,
                    wkq2_4,
                    wkq2_5,
                    rel_ptr,
                    t_idx,
                    vt,
                    scale,
                    2,
                )
                m3, l3, acc3, ar3_0, ar3_1, ar3_2, ar3_3, ar3_4, ar3_5 = _jaw_attn_fwd_part_step(
                    q3,
                    m3,
                    l3,
                    acc3,
                    ar3_0,
                    ar3_1,
                    ar3_2,
                    ar3_3,
                    ar3_4,
                    ar3_5,
                    kn,
                    vn,
                    bq3,
                    wkq3_0,
                    wkq3_1,
                    wkq3_2,
                    wkq3_3,
                    wkq3_4,
                    wkq3_5,
                    rel_ptr,
                    t_idx,
                    vt,
                    scale,
                    3,
                )

        has_pts = any_pts > 0
        inv0 = tl.where(has_pts, 1.0 / tl.maximum(l0, 1e-12), 0.0)
        inv1 = tl.where(has_pts, 1.0 / tl.maximum(l1, 1e-12), 0.0)
        inv2 = tl.where(has_pts, 1.0 / tl.maximum(l2, 1e-12), 0.0)
        inv3 = tl.where(has_pts, 1.0 / tl.maximum(l3, 1e-12), 0.0)

        wv_base = ((1 * H + h) * D + d_offs) * 6
        bv = tl.load(b_rel_ptr + (1 * H + h) * D + d_offs, mask=dm, other=0.0).to(tl.float32)
        wv0 = tl.load(w_rel_ptr + wv_base + 0, mask=dm, other=0.0).to(tl.float32)
        wv1 = tl.load(w_rel_ptr + wv_base + 1, mask=dm, other=0.0).to(tl.float32)
        wv2 = tl.load(w_rel_ptr + wv_base + 2, mask=dm, other=0.0).to(tl.float32)
        wv3 = tl.load(w_rel_ptr + wv_base + 3, mask=dm, other=0.0).to(tl.float32)
        wv4 = tl.load(w_rel_ptr + wv_base + 4, mask=dm, other=0.0).to(tl.float32)
        wv5 = tl.load(w_rel_ptr + wv_base + 5, mask=dm, other=0.0).to(tl.float32)

        o0 = (
            acc0
            + l0 * bv
            + ar0_0 * wv0
            + ar0_1 * wv1
            + ar0_2 * wv2
            + ar0_3 * wv3
            + ar0_4 * wv4
            + ar0_5 * wv5
        ) * inv0
        o1 = (
            acc1
            + l1 * bv
            + ar1_0 * wv0
            + ar1_1 * wv1
            + ar1_2 * wv2
            + ar1_3 * wv3
            + ar1_4 * wv4
            + ar1_5 * wv5
        ) * inv1
        o2 = (
            acc2
            + l2 * bv
            + ar2_0 * wv0
            + ar2_1 * wv1
            + ar2_2 * wv2
            + ar2_3 * wv3
            + ar2_4 * wv4
            + ar2_5 * wv5
        ) * inv2
        o3 = (
            acc3
            + l3 * bv
            + ar3_0 * wv0
            + ar3_1 * wv1
            + ar3_2 * wv2
            + ar3_3 * wv3
            + ar3_4 * wv4
            + ar3_5 * wv5
        ) * inv3

        tl.store(out_ptr + ((b * 4 + 0) * H + h) * D + d_offs, o0, mask=dm)
        tl.store(out_ptr + ((b * 4 + 1) * H + h) * D + d_offs, o1, mask=dm)
        tl.store(out_ptr + ((b * 4 + 2) * H + h) * D + d_offs, o2, mask=dm)
        tl.store(out_ptr + ((b * 4 + 3) * H + h) * D + d_offs, o3, mask=dm)


@torch.no_grad()
def gehgn_neighbors_cuda(
    xyz_dense: Tensor,
    mask_b: Tensor,
    dense_inner: Tensor | None,
    packed_map: Tensor,
    n_nodes: int,
    *,
    knn_k: int = 8,
    use_antipodal: bool = False,
    k_opp: int = 4,
    antipodal_cutoff: float = 0.025,
) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor] | None] | None:
    """SRAM-fused Triton CUDA intra-crop kNN + antipodal neighbor search.

    Returns `None` when Triton/CUDA is unavailable or dimensions exceed kernel bounds
    so callers seamlessly fall back to the pure-PyTorch reference implementation.
    """
    if not can_use_gehgn_triton(xyz_dense):
        return None
    bsz, p_slots, dim = xyz_dense.shape
    k_val = int(knn_k)
    ko_val = int(k_opp)
    if dim != 3 or p_slots > 256 or k_val > 32 or (use_antipodal and ko_val > 16):
        return None

    dev = xyz_dense.device
    if bsz == 0 or n_nodes == 0:
        knn_idx = torch.empty((0, k_val), dtype=torch.long, device=dev)
        knn_dist = torch.empty((0, k_val), dtype=torch.float32, device=dev)
        if use_antipodal:
            opp = (
                torch.empty((0, ko_val), dtype=torch.long, device=dev),
                torch.empty((0, ko_val), dtype=torch.bool, device=dev),
                torch.empty((0, ko_val), dtype=torch.float32, device=dev),
            )
            return knn_idx, knn_dist, opp
        return knn_idx, knn_dist, None

    xyz_c = xyz_dense.float().contiguous()
    mask_u8 = mask_b.to(torch.uint8).contiguous()
    packed_i32 = packed_map.to(torch.int32).contiguous()
    if use_antipodal:
        assert dense_inner is not None
        inner_u8 = dense_inner.to(torch.uint8).contiguous()
        opp_idx = torch.empty((n_nodes, ko_val), dtype=torch.long, device=dev)
        opp_valid_u8 = torch.empty((n_nodes, ko_val), dtype=torch.uint8, device=dev)
        opp_dist = torch.empty((n_nodes, ko_val), dtype=torch.float32, device=dev)
    else:
        inner_u8 = mask_u8
        opp_idx = torch.empty((1,), dtype=torch.long, device=dev)
        opp_valid_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
        opp_dist = torch.empty((1,), dtype=torch.float32, device=dev)

    knn_idx = torch.empty((n_nodes, k_val), dtype=torch.long, device=dev)
    knn_dist = torch.empty((n_nodes, k_val), dtype=torch.float32, device=dev)

    block_i = 8
    block_j = triton.next_power_of_2(max(16, int(p_slots)))
    grid = (bsz, triton.cdiv(p_slots, block_i))
    _gehgn_neighbors_kernel[grid](
        xyz_c,
        mask_u8,
        inner_u8,
        packed_i32,
        knn_idx,
        knn_dist,
        opp_idx,
        opp_valid_u8,
        opp_dist,
        int(p_slots),
        float(antipodal_cutoff),
        KNN_K=k_val,
        K_OPP=(ko_val if use_antipodal else 0),
        USE_ANTIPODAL=bool(use_antipodal),
        BLOCK_I=block_i,
        BLOCK_J=block_j,
        num_warps=4,
    )
    if use_antipodal:
        return knn_idx, knn_dist, (opp_idx, opp_valid_u8.bool(), opp_dist)
    return knn_idx, knn_dist, None


class _FusedLocalGraphAggrFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source: Tensor,
        neighbor: Tensor,
        val: Tensor,
        edges: Tensor,
        edge_bias: Tensor,
        indices: Tensor,
        valid_or_eid: Tensor,
        missing_mean: Tensor | None,
        is_compact: bool,
    ) -> tuple[Tensor, Tensor]:
        out_dtype = source.dtype
        n_nodes, width = source.shape
        k_deg = int(indices.shape[1])

        src_c = source.contiguous()
        nbr_c = neighbor.to(out_dtype).contiguous()
        val_c = val.to(out_dtype).contiguous()
        e_c = edges.to(out_dtype).contiguous()
        eb_c = edge_bias.to(out_dtype).contiguous()
        idx_c = indices.contiguous()
        ve_c = valid_or_eid.to(torch.int32 if is_compact else torch.uint8).contiguous()
        has_missing = missing_mean is not None
        miss_c = missing_mean.to(out_dtype).contiguous() if has_missing else source.new_empty((1,))

        out_mean = torch.empty((n_nodes, width), dtype=out_dtype, device=source.device)
        out_max = torch.empty((n_nodes, width), dtype=out_dtype, device=source.device)

        need_bwd = any(
            t is not None and t.requires_grad
            for t in (source, neighbor, val, edges, edge_bias, missing_mean)
        )
        win_mask_u8 = k_deg <= 8
        if need_bwd:
            win_mask = torch.empty(
                (n_nodes, width),
                dtype=(torch.uint8 if win_mask_u8 else torch.int32),
                device=source.device,
            )
        else:
            win_mask = torch.empty((1,), dtype=torch.uint8, device=source.device)

        block_w = min(128, triton.next_power_of_2(max(16, int(width))))
        if n_nodes > 0:
            grid = (n_nodes, triton.cdiv(width, block_w))
            _local_graph_aggr_fwd_kernel[grid](
                src_c,
                nbr_c,
                val_c,
                e_c,
                eb_c,
                idx_c,
                ve_c,
                miss_c,
                out_mean,
                out_max,
                win_mask,
                W=width,
                K=k_deg,
                BLOCK_W=block_w,
                IS_COMPACT=is_compact,
                HAS_MISSING=has_missing,
                SAVE_WIN_MASK=need_bwd,
                WIN_MASK_U8=win_mask_u8,
                num_warps=(2 if block_w <= 64 else 4),
            )

        ctx.is_compact = is_compact
        ctx.has_missing = has_missing
        ctx.k_deg = k_deg
        ctx.width = width
        ctx.block_w = block_w
        ctx.dtypes = (
            source.dtype,
            neighbor.dtype,
            val.dtype,
            edges.dtype,
            edge_bias.dtype,
            missing_mean.dtype if has_missing else None,
        )
        if need_bwd:
            ctx.save_for_backward(src_c, nbr_c, val_c, e_c, eb_c, idx_c, ve_c, win_mask)
        return out_mean, out_max

    @staticmethod
    def backward(ctx, grad_mean: Tensor, grad_max: Tensor):
        src_c, nbr_c, val_c, e_c, eb_c, idx_c, ve_c, win_mask = ctx.saved_tensors
        n_nodes = int(src_c.shape[0])
        width = int(ctx.width)
        k_deg = int(ctx.k_deg)
        block_w = int(ctx.block_w)
        is_compact = bool(ctx.is_compact)
        has_missing = bool(ctx.has_missing)
        dt_src, dt_nbr, dt_val, dt_e, dt_eb, dt_miss = ctx.dtypes

        need_src, need_nbr, need_val, need_e, need_eb, _, _, need_miss, _ = ctx.needs_input_grad
        gm_c = grad_mean.contiguous()
        gx_c = grad_max.contiguous()

        d_src = torch.empty((n_nodes, width), dtype=dt_src, device=src_c.device)
        d_nbr_f32 = (
            torch.zeros((n_nodes, width), dtype=torch.float32, device=src_c.device)
            if need_nbr
            else torch.empty((1,), dtype=torch.float32, device=src_c.device)
        )
        d_val_f32 = (
            torch.zeros((n_nodes, width), dtype=torch.float32, device=src_c.device)
            if need_val
            else torch.empty((1,), dtype=torch.float32, device=src_c.device)
        )
        d_edges = (
            torch.empty(e_c.shape, dtype=dt_e, device=src_c.device)
            if need_e
            else torch.empty((1,), dtype=dt_e, device=src_c.device)
        )
        d_eb = (
            torch.empty(eb_c.shape, dtype=dt_eb, device=src_c.device)
            if need_eb
            else torch.empty((1,), dtype=dt_eb, device=src_c.device)
        )

        if n_nodes > 0:
            grid = (n_nodes, triton.cdiv(width, block_w))
            _local_graph_aggr_bwd_kernel[grid](
                src_c,
                nbr_c,
                val_c,
                e_c,
                eb_c,
                idx_c,
                ve_c,
                win_mask,
                gm_c,
                gx_c,
                d_src,
                d_nbr_f32,
                d_val_f32,
                d_edges,
                d_eb,
                W=width,
                K=k_deg,
                BLOCK_W=block_w,
                IS_COMPACT=is_compact,
                NEED_D_NEIGHBOR=bool(need_nbr),
                NEED_D_VAL=bool(need_val),
                NEED_D_EDGES=bool(need_e),
                NEED_D_EDGE_BIAS=bool(need_eb),
                num_warps=(2 if block_w <= 64 else 4),
            )

        d_miss = None
        if has_missing and need_miss:
            has_any = (ve_c >= 0).any(dim=1) if is_compact else (ve_c != 0).any(dim=1)
            d_miss = gm_c.float().masked_fill(has_any[:, None], 0.0).sum(dim=0).to(dt_miss)

        return (
            d_src if need_src else None,
            d_nbr_f32.to(dt_nbr) if need_nbr else None,
            d_val_f32.to(dt_val) if need_val else None,
            d_edges if need_e else None,
            d_eb if need_eb else None,
            None,
            None,
            d_miss,
            None,
        )


def _local_graph_aggr_torch_fallback(
    source: Tensor,
    neighbor: Tensor,
    val: Tensor,
    edges: Tensor,
    edge_bias: Tensor,
    indices: Tensor,
    valid: Tensor,
    missing_mean: Tensor | None,
    edge_id: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch fallback supporting both dense `(N, K, W)` and compact `(E, W)` edges."""
    if edge_id is not None:
        valid_b = edge_id >= 0
        if edges.shape[0] == 0:
            zero_e = (
                edges.sum() * 0.0
                + edge_bias.sum() * 0.0
                + source.sum() * 0.0
                + neighbor.sum() * 0.0
                + val.sum() * 0.0
            )
            mean = source.new_zeros(source.shape) + zero_e
            maximum = source.new_zeros(source.shape)
            if missing_mean is not None:
                mean = mean + missing_mean.to(mean.dtype)
            return mean, maximum
        safe_eid = edge_id.clamp_min(0).long()
        e_dense = edges[safe_eid]
        eb_dense = edge_bias[safe_eid]
    else:
        valid_b = valid.bool()
        e_dense = edges
        eb_dense = edge_bias

    gate = (source[:, None] + neighbor[indices] + eb_dense).sigmoid()
    messages = gate * (val[indices] + e_dense)
    count = valid_b.sum(1, keepdim=True)
    mean = messages.masked_fill(~valid_b[..., None], 0.0).sum(1) / count.clamp_min(1)
    maximum = (
        messages.masked_fill(~valid_b[..., None], float("-inf"))
        .amax(1)
        .masked_fill(count == 0, 0.0)
    )
    if missing_mean is not None:
        mean = torch.where(valid_b.any(1, keepdim=True), mean, missing_mean.to(mean.dtype))
    return mean, maximum


def fused_local_graph_aggr(
    source: Tensor,
    neighbor: Tensor,
    val: Tensor,
    edges: Tensor,
    edge_bias: Tensor,
    indices: Tensor,
    valid: Tensor,
    *,
    missing_mean: Tensor | None = None,
    edge_id: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Fused gated Mean+Max neighbor aggregation with Triton CUDA kernel + PyTorch fallback."""
    k_deg = int(indices.shape[1])
    if k_deg == 0:
        zero_e = (
            edges.sum() * 0.0
            + edge_bias.sum() * 0.0
            + neighbor.sum() * 0.0
            + val.sum() * 0.0
            + source.sum() * 0.0
        )
        mean = source.new_zeros(source.shape) + zero_e
        maximum = source.new_zeros(source.shape)
        if missing_mean is not None:
            mean = mean + missing_mean.to(mean.dtype)
        return mean, maximum

    if can_use_gehgn_triton(source) and k_deg <= 32:
        is_compact = edge_id is not None
        ve = edge_id if is_compact else valid
        assert ve is not None
        return _FusedLocalGraphAggrFn.apply(
            source,
            neighbor,
            val,
            edges,
            edge_bias,
            indices,
            ve,
            missing_mean,
            is_compact,
        )

    return _local_graph_aggr_torch_fallback(
        source,
        neighbor,
        val,
        edges,
        edge_bias,
        indices,
        valid,
        missing_mean,
        edge_id,
    )


class _FusedJawPackedAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        kv_nodes: Tensor,
        rel: Tensor,
        w_rel: Tensor,
        b_rel: Tensor,
        offsets: Tensor,
        lengths: Tensor,
    ) -> Tensor:
        bsz, n_parts, n_heads, head_dim = query.shape
        assert n_parts == 4 and rel.shape[-1] == 6
        q_c = query.contiguous()
        kvn_c = kv_nodes.contiguous()
        rel_c = rel.contiguous()
        w_c = w_rel.contiguous()
        b_c = b_rel.contiguous()
        off_c = offsets.to(torch.int64).contiguous()
        len_c = lengths.to(torch.int32).contiguous()

        out = torch.empty((bsz, 4, n_heads, head_dim), dtype=torch.float32, device=query.device)
        need_bwd = any(t.requires_grad for t in (query, kv_nodes, rel, w_rel, b_rel))
        if need_bwd:
            peak = torch.empty((bsz, 4, n_heads), dtype=torch.float32, device=query.device)
            inv_total = torch.empty((bsz, 4, n_heads), dtype=torch.float32, device=query.device)
        else:
            peak = torch.empty((1,), dtype=torch.float32, device=query.device)
            inv_total = torch.empty((1,), dtype=torch.float32, device=query.device)

        scale = float(head_dim) ** -0.5
        block_d = triton.next_power_of_2(max(16, int(head_dim)))
        block_t = 32 if block_d <= 32 else 16
        if bsz > 0:
            grid = (bsz, n_heads)
            _jaw_seg_attn_fwd_kernel[grid](
                q_c,
                kvn_c,
                rel_c,
                w_c,
                b_c,
                off_c,
                len_c,
                out,
                peak,
                inv_total,
                scale,
                H=n_heads,
                D=head_dim,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                SAVE_STATS=need_bwd,
                num_warps=(2 if block_d <= 32 else 4),
            )

        ctx.scale = scale
        ctx.n_heads = n_heads
        ctx.head_dim = head_dim
        ctx.block_d = block_d
        ctx.block_t = block_t
        ctx.dtypes = (query.dtype, kv_nodes.dtype, rel.dtype, w_rel.dtype, b_rel.dtype)
        if need_bwd:
            ctx.save_for_backward(q_c, kvn_c, rel_c, w_c, b_c, out, peak, inv_total, off_c, len_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        q_c, kvn_c, rel_c, w_c, b_c, out, peak, inv_total, off_c, len_c = ctx.saved_tensors
        bsz = int(q_c.shape[0])
        n_heads = int(ctx.n_heads)
        head_dim = int(ctx.head_dim)
        block_d = int(ctx.block_d)
        block_t = int(ctx.block_t)
        scale = float(ctx.scale)
        dt_q, dt_kvn, dt_rel, dt_w, dt_b = ctx.dtypes
        need_q, need_kvn, need_rel, need_w, need_b, _, _ = ctx.needs_input_grad

        go_c = grad_out.float().contiguous()
        d_q = (
            torch.empty(q_c.shape, dtype=dt_q, device=q_c.device)
            if need_q
            else torch.empty((1,), dtype=dt_q, device=q_c.device)
        )
        d_kvn = (
            torch.empty(kvn_c.shape, dtype=dt_kvn, device=q_c.device)
            if need_kvn
            else torch.empty((1,), dtype=dt_kvn, device=q_c.device)
        )
        d_w_part = (
            torch.empty((bsz, 2, n_heads, head_dim, 6), dtype=torch.float32, device=q_c.device)
            if need_w
            else torch.empty((1,), dtype=torch.float32, device=q_c.device)
        )
        d_b_part = (
            torch.empty((bsz, 2, n_heads, head_dim), dtype=torch.float32, device=q_c.device)
            if need_b
            else torch.empty((1,), dtype=torch.float32, device=q_c.device)
        )
        d_rel_f32 = (
            torch.zeros(rel_c.shape, dtype=torch.float32, device=q_c.device)
            if need_rel
            else torch.empty((1,), dtype=torch.float32, device=q_c.device)
        )

        if bsz > 0:
            grid = (bsz, n_heads)
            _jaw_seg_attn_bwd_kernel[grid](
                q_c,
                kvn_c,
                rel_c,
                w_c,
                b_c,
                out,
                peak,
                inv_total,
                go_c,
                off_c,
                len_c,
                d_q,
                d_kvn,
                d_w_part,
                d_b_part,
                d_rel_f32,
                scale,
                H=n_heads,
                D=head_dim,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                NEED_D_QUERY=bool(need_q),
                NEED_D_KV_NODES=bool(need_kvn),
                NEED_D_W=bool(need_w),
                NEED_D_B=bool(need_b),
                NEED_D_REL=bool(need_rel),
                num_warps=(2 if block_d <= 32 else 4),
            )

        d_w = d_w_part.sum(dim=0).to(dt_w) if need_w else None
        d_b = d_b_part.sum(dim=0).to(dt_b) if need_b else None
        return (
            d_q if need_q else None,
            d_kvn if need_kvn else None,
            d_rel_f32.to(dt_rel) if need_rel else None,
            d_w,
            d_b,
            None,
            None,
        )


def fused_jaw_packed_attention(
    query: Tensor,
    kv_nodes: Tensor,
    rel: Tensor,
    w_rel: Tensor,
    b_rel: Tensor | None,
    lengths: Tensor,
    candidate: Tensor,
) -> Tensor:
    """Fused 4-part segmented online softmax attention with on-the-fly relative linear projection.

    Inputs:
      - `query`: `(B, 4, H, D)`
      - `kv_nodes`: `(N, 2, H, D)` from `key_value(nodes)`
      - `rel`: `(N, 4, 6)` relative point-to-part geometry
      - `w_rel`: `(2, H, D, 6)` from `key_value.weight @ relative_encoder.weight`
      - `b_rel`: `(2, H, D)` from `F.linear(relative_encoder.bias, key_value.weight)` (or None)
    Returns `(B, 4, H, D)` float32 pooled attention features.
    """
    bsz, n_parts, n_heads, head_dim = query.shape
    if can_use_gehgn_triton(query) and n_parts == 4 and rel.shape[-1] == 6 and head_dim <= 128:
        offsets = lengths.to(torch.int64).cumsum(0) - lengths.to(torch.int64)
        b_use = (
            b_rel
            if b_rel is not None
            else torch.zeros((2, n_heads, head_dim), dtype=w_rel.dtype, device=w_rel.device)
        )
        return _FusedJawPackedAttentionFn.apply(
            query, kv_nodes, rel, w_rel, b_use, offsets, lengths
        )

    # Pure-PyTorch fallback (still reuses linear-decomposed `kv_nodes` & `W_rel`/`b_rel`)
    w_2d = w_rel.reshape(2 * n_heads * head_dim, -1)
    b_1d = b_rel.reshape(2 * n_heads * head_dim) if b_rel is not None else None
    kv_rel = torch.nn.functional.linear(rel.to(w_2d.dtype), w_2d, b_1d).unflatten(
        -1, (2, n_heads, head_dim)
    )
    kv = kv_nodes[:, None] + kv_rel
    key, value = kv.unbind(-3)
    logits = (query[candidate] * key).sum(-1).float() * (head_dim**-0.5)
    peak = torch.segment_reduce(logits.detach(), "max", lengths=lengths, unsafe=True)
    weights = (logits - peak[candidate]).exp()
    total = torch.segment_reduce(weights, "sum", lengths=lengths, unsafe=True)
    weighted = (weights / total[candidate].clamp_min(1e-12))[..., None] * value.float()
    return torch.segment_reduce(weighted, "sum", lengths=lengths, unsafe=True)


class _FusedSegMaskedMeanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nodes: Tensor, weights: Tensor, offsets: Tensor, lengths: Tensor) -> Tensor:
        bsz = int(lengths.shape[0])
        width = int(nodes.shape[1])
        nodes_c = nodes.contiguous()
        w_c = weights.float().contiguous()
        off_c = offsets.to(torch.int64).contiguous()
        len_c = lengths.to(torch.int32).contiguous()

        out = torch.empty((bsz, width), dtype=nodes.dtype, device=nodes.device)
        denom = torch.empty((bsz,), dtype=torch.float32, device=nodes.device)
        block_w = min(128, triton.next_power_of_2(max(16, width)))
        block_t = 32
        if bsz > 0:
            grid = (bsz, triton.cdiv(width, block_w))
            _seg_masked_mean_fwd_kernel[grid](
                nodes_c,
                w_c,
                off_c,
                len_c,
                out,
                denom,
                W=width,
                BLOCK_T=block_t,
                BLOCK_W=block_w,
                num_warps=(2 if block_w <= 64 else 4),
            )
        ctx.width = width
        ctx.block_w = block_w
        ctx.block_t = block_t
        ctx.n_nodes = int(nodes.shape[0])
        ctx.node_dtype = nodes.dtype
        ctx.save_for_backward(w_c, denom, off_c, len_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        w_c, denom, off_c, len_c = ctx.saved_tensors
        bsz = int(len_c.shape[0])
        width = int(ctx.width)
        block_w = int(ctx.block_w)
        block_t = int(ctx.block_t)
        d_nodes = torch.empty((ctx.n_nodes, width), dtype=ctx.node_dtype, device=grad_out.device)
        if bsz > 0 and ctx.n_nodes > 0:
            grid = (bsz, triton.cdiv(width, block_w))
            _seg_masked_mean_bwd_kernel[grid](
                grad_out.contiguous(),
                w_c,
                denom,
                off_c,
                len_c,
                d_nodes,
                W=width,
                BLOCK_T=block_t,
                BLOCK_W=block_w,
                num_warps=(2 if block_w <= 64 else 4),
            )
        return d_nodes, None, None, None


def fused_segment_masked_mean(nodes: Tensor, weights_1d: Tensor, lengths: Tensor) -> Tensor:
    """Zero-sync segmented weighted mean `sum(nodes * w) / clamp_min(sum(w), 1.0)`."""
    if can_use_gehgn_triton(nodes):
        offsets = lengths.to(torch.int64).cumsum(0) - lengths.to(torch.int64)
        return _FusedSegMaskedMeanFn.apply(nodes, weights_1d, offsets, lengths)
    w_col = weights_1d.float().unsqueeze(-1)
    contacts = torch.segment_reduce(nodes.float() * w_col, "sum", lengths=lengths, unsafe=True)
    count = torch.segment_reduce(w_col, "sum", lengths=lengths, unsafe=True)
    return (contacts / count.clamp_min(1.0)).to(nodes.dtype)


class _FusedLayerNormGeluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        weight: Tensor,
        bias: Tensor,
        eps: float,
        apply_gelu: bool,
    ) -> Tensor:
        orig_shape = x.shape
        width = int(orig_shape[-1])
        x_2d = x.contiguous().reshape(-1, width)
        n_rows = int(x_2d.shape[0])
        w_c = weight.contiguous()
        b_c = bias.contiguous()

        out_2d = torch.empty_like(x_2d)
        need_bwd = any(t.requires_grad for t in (x, weight, bias))
        if need_bwd:
            mean = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
            rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        else:
            mean = torch.empty((1,), dtype=torch.float32, device=x.device)
            rstd = torch.empty((1,), dtype=torch.float32, device=x.device)

        block_w = triton.next_power_of_2(max(16, width))
        block_r = 8 if block_w <= 128 else (4 if block_w <= 256 else 1)
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, block_r),)
            _layernorm_gelu_fwd_kernel[grid](
                x_2d,
                w_c,
                b_c,
                x_2d,
                out_2d,
                mean,
                rstd,
                n_rows,
                float(eps),
                W=width,
                BLOCK_R=block_r,
                BLOCK_W=block_w,
                APPLY_GELU=bool(apply_gelu),
                HAS_RESIDUAL=False,
                SAVE_STATS=need_bwd,
                num_warps=4,
            )

        ctx.orig_shape = orig_shape
        ctx.width = width
        ctx.block_w = block_w
        ctx.block_r = block_r
        ctx.apply_gelu = bool(apply_gelu)
        ctx.dtypes = (x.dtype, weight.dtype, bias.dtype)
        if need_bwd:
            ctx.save_for_backward(x_2d, w_c, b_c, mean, rstd)
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, w_c, b_c, mean, rstd = ctx.saved_tensors
        width = int(ctx.width)
        n_rows = int(x_2d.shape[0])
        block_w = int(ctx.block_w)
        block_r = int(ctx.block_r)
        apply_gelu = bool(ctx.apply_gelu)
        dt_x, dt_w, dt_b = ctx.dtypes
        need_dx, need_dw, need_db, _, _ = ctx.needs_input_grad

        if n_rows == 0:
            dx = torch.empty(ctx.orig_shape, dtype=dt_x, device=x_2d.device) if need_dx else None
            dw = torch.zeros((width,), dtype=dt_w, device=x_2d.device) if need_dw else None
            db = torch.zeros((width,), dtype=dt_b, device=x_2d.device) if need_db else None
            return dx, dw, db, None, None

        go_2d = grad_out.contiguous().reshape(n_rows, width)
        dx_2d = (
            torch.empty((n_rows, width), dtype=dt_x, device=x_2d.device)
            if need_dx
            else torch.empty((1,), dtype=dt_x, device=x_2d.device)
        )
        num_blocks = choose_reduction_grid_blocks(
            x_2d.device,
            n_rows,
            min_items_per_cta=max(32, block_r * 4),
            target_waves=4,
            max_cap=1024,
        )
        part_dw = (
            torch.empty((num_blocks, width), dtype=torch.float32, device=x_2d.device)
            if need_dw
            else torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        )
        part_db = (
            torch.empty((num_blocks, width), dtype=torch.float32, device=x_2d.device)
            if need_db
            else torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        )

        _layernorm_gelu_bwd_kernel[(num_blocks,)](
            x_2d,
            w_c,
            b_c,
            mean,
            rstd,
            go_2d,
            dx_2d,
            part_dw,
            part_db,
            part_dw,
            n_rows,
            num_blocks,
            W=width,
            BLOCK_R=block_r,
            BLOCK_W=block_w,
            APPLY_GELU=apply_gelu,
            NEED_DX=bool(need_dx),
            NEED_DW=bool(need_dw),
            NEED_DB=bool(need_db),
            NEED_DDX_SUM=False,
            num_warps=4,
        )
        dx = dx_2d.view(ctx.orig_shape) if need_dx else None
        dw = part_dw.sum(dim=0).to(dt_w) if need_dw else None
        db = part_db.sum(dim=0).to(dt_b) if need_db else None
        return dx, dw, db, None, None


def fused_layernorm_gelu(
    x: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float = 1e-5,
    *,
    apply_gelu: bool = True,
) -> Tensor:
    """FP32-accurate LayerNorm (+ optional exact GELU) preserving input dtype (`bf16`/`fp32`)."""
    width = int(x.shape[-1])
    if can_use_gehgn_triton(x) and weight is not None and bias is not None and 1 <= width <= 1024:
        return _FusedLayerNormGeluFn.apply(x, weight, bias, float(eps), bool(apply_gelu))
    w_in = weight.to(x.dtype) if (weight is not None and weight.dtype != x.dtype) else weight
    b_in = bias.to(x.dtype) if (bias is not None and bias.dtype != x.dtype) else bias
    y = torch.nn.functional.layer_norm(x, (width,), w_in, b_in, float(eps))
    return torch.nn.functional.gelu(y) if apply_gelu else y


class _FusedLinearLnGeluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        lin_w: Tensor,
        lin_b: Tensor,
        ln_w: Tensor,
        ln_b: Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> Tensor:
        orig_shape = x.shape
        d_in = int(orig_shape[-1])
        width = int(lin_w.shape[0])
        x_2d = x.to(out_dtype).contiguous().reshape(-1, d_in)
        n_rows = int(x_2d.shape[0])
        w0_c = lin_w.to(out_dtype).contiguous()
        b0_c = lin_b.contiguous()
        lnw_c = ln_w.contiguous()
        lnb_c = ln_b.contiguous()

        out_2d = torch.empty((n_rows, width), dtype=out_dtype, device=x.device)
        need_bwd = any(t.requires_grad for t in (x, lin_w, lin_b, ln_w, ln_b))
        if need_bwd:
            mean = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
            rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        else:
            mean = torch.empty((1,), dtype=torch.float32, device=x.device)
            rstd = torch.empty((1,), dtype=torch.float32, device=x.device)

        block_in = triton.next_power_of_2(max(16, d_in))
        block_w = triton.next_power_of_2(max(16, width))
        block_r_fwd = 16
        block_r_bwd = 32 if block_w <= 128 else 16
        use_bf16_dot = out_dtype == torch.bfloat16
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, block_r_fwd),)
            _linear_ln_gelu_fwd_kernel[grid](
                x_2d,
                w0_c,
                b0_c,
                lnw_c,
                lnb_c,
                out_2d,
                mean,
                rstd,
                n_rows,
                float(eps),
                D_IN=d_in,
                W=width,
                BLOCK_R=block_r_fwd,
                BLOCK_IN=block_in,
                BLOCK_W=block_w,
                USE_BF16_DOT=use_bf16_dot,
                SAVE_STATS=need_bwd,
                num_warps=4,
            )

        ctx.orig_shape = orig_shape
        ctx.d_in = d_in
        ctx.width = width
        ctx.block_in = block_in
        ctx.block_w = block_w
        ctx.block_r = block_r_bwd
        ctx.use_bf16_dot = use_bf16_dot
        ctx.dtypes = (x.dtype, lin_w.dtype, lin_b.dtype, ln_w.dtype, ln_b.dtype)
        if need_bwd:
            ctx.save_for_backward(x_2d, w0_c, b0_c, lnw_c, lnb_c, mean, rstd)
        return out_2d.view(*orig_shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, w0_c, b0_c, lnw_c, lnb_c, mean, rstd = ctx.saved_tensors
        d_in = int(ctx.d_in)
        width = int(ctx.width)
        n_rows = int(x_2d.shape[0])
        dt_x, dt_w0, dt_b0, dt_lnw, dt_lnb = ctx.dtypes
        need_dx, need_dw0, need_db0, need_dlnw, need_dlnb, _, _ = ctx.needs_input_grad

        if n_rows == 0:
            return (
                torch.empty(ctx.orig_shape, dtype=dt_x, device=x_2d.device) if need_dx else None,
                torch.zeros((width, d_in), dtype=dt_w0, device=x_2d.device) if need_dw0 else None,
                torch.zeros((width,), dtype=dt_b0, device=x_2d.device) if need_db0 else None,
                torch.zeros((width,), dtype=dt_lnw, device=x_2d.device) if need_dlnw else None,
                torch.zeros((width,), dtype=dt_lnb, device=x_2d.device) if need_dlnb else None,
                None,
                None,
            )

        go_2d = grad_out.contiguous().reshape(n_rows, width)
        dx_in_2d = (
            torch.empty((n_rows, d_in), dtype=dt_x, device=x_2d.device)
            if need_dx
            else torch.empty((1,), dtype=dt_x, device=x_2d.device)
        )
        num_blocks = choose_reduction_grid_blocks(
            x_2d.device, n_rows, min_items_per_cta=64, target_waves=4, max_cap=1024
        )
        part_dw0 = (
            torch.empty((num_blocks, d_in, width), dtype=torch.float32, device=x_2d.device)
            if need_dw0
            else torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        )
        part_db0 = (
            torch.empty((num_blocks, width), dtype=torch.float32, device=x_2d.device)
            if need_db0
            else torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        )
        part_dlnw = (
            torch.empty((num_blocks, width), dtype=torch.float32, device=x_2d.device)
            if need_dlnw
            else torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        )
        part_dlnb = (
            torch.empty((num_blocks, width), dtype=torch.float32, device=x_2d.device)
            if need_dlnb
            else torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        )

        _linear_ln_gelu_bwd_kernel[(num_blocks,)](
            x_2d,
            w0_c,
            b0_c,
            lnw_c,
            lnb_c,
            mean,
            rstd,
            go_2d,
            dx_in_2d,
            part_dw0,
            part_db0,
            part_dlnw,
            part_dlnb,
            n_rows,
            num_blocks,
            D_IN=d_in,
            W=width,
            BLOCK_R=ctx.block_r,
            BLOCK_IN=ctx.block_in,
            BLOCK_W=ctx.block_w,
            USE_BF16_DOT=ctx.use_bf16_dot,
            NEED_DX=bool(need_dx),
            NEED_DW0=bool(need_dw0),
            NEED_DB0=bool(need_db0),
            NEED_DLNW=bool(need_dlnw),
            NEED_DLNB=bool(need_dlnb),
            num_warps=4,
        )
        return (
            dx_in_2d.view(ctx.orig_shape) if need_dx else None,
            part_dw0.sum(dim=0).transpose(0, 1).contiguous().to(dt_w0) if need_dw0 else None,
            part_db0.sum(dim=0).to(dt_b0) if need_db0 else None,
            part_dlnw.sum(dim=0).to(dt_lnw) if need_dlnw else None,
            part_dlnb.sum(dim=0).to(dt_lnb) if need_dlnb else None,
            None,
            None,
        )


def fused_linear_ln_gelu(
    x: Tensor,
    lin_w: Tensor,
    lin_b: Tensor | None,
    ln_w: Tensor | None,
    ln_b: Tensor | None,
    eps: float = 1e-5,
) -> Tensor:
    """Fused `Linear(D_in <= 32, W) -> LayerNorm(W) -> GELU()` avoiding `(N, W)` `x_lin` HBM bloat."""
    d_in = int(x.shape[-1])
    width = int(lin_w.shape[0])
    if (
        can_use_gehgn_triton(x)
        and lin_b is not None
        and ln_w is not None
        and ln_b is not None
        and 1 <= d_in <= 32
        and 1 <= width <= 256
    ):
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            ac_dtype = torch.get_autocast_dtype("cuda")
            out_dtype = ac_dtype if ac_dtype in (torch.bfloat16, torch.float32) else x.dtype
        else:
            out_dtype = x.dtype
        if out_dtype in (torch.bfloat16, torch.float32):
            return _FusedLinearLnGeluFn.apply(x, lin_w, lin_b, ln_w, ln_b, float(eps), out_dtype)

    h = torch.nn.functional.linear(x, lin_w, lin_b)
    return fused_layernorm_gelu(h, ln_w, ln_b, eps, apply_gelu=True)


class _FusedLocalGraphStackFn(torch.autograd.Function):
    """Multi-layer stacked-edge local graph pipeline eliminating `add_`, `cat`, `chunk`, bias `sum`, and copy overhead."""

    @staticmethod
    def forward(
        ctx,
        nodes: Tensor,
        edge_hidden: Tensor,
        w_stack: Tensor,
        b_stack: Tensor,
        indices: Tensor,
        valid_or_eid: Tensor,
        missing_mean: Tensor | None,
        is_compact: bool,
        num_layers: int,
        eps: float,
        chunk_bounds: tuple[tuple[int, int], ...] | None,
        *layer_params: Tensor,
    ) -> Tensor:
        # `layer_params` packs 7 tensors per layer: `(w_ng, w_val, b_val, w_upd, b_upd, ln_w, ln_b)`.
        n_layers = int(num_layers)
        n_nodes, width = nodes.shape
        k_deg = int(indices.shape[1])
        s_stride = n_layers + 1

        if nodes.is_cuda and torch.is_autocast_enabled("cuda"):
            ac_dtype = torch.get_autocast_dtype("cuda")
            work_dtype = ac_dtype if ac_dtype in (torch.bfloat16, torch.float32) else nodes.dtype
        else:
            work_dtype = nodes.dtype

        cur_nodes = nodes.to(work_dtype).contiguous()
        h_edge_shape = edge_hidden.shape
        h_edge_2d = edge_hidden.to(work_dtype).contiguous().reshape(-1, width)
        n_edges = int(h_edge_2d.shape[0])
        w_stack_c = w_stack.to(work_dtype).contiguous()
        b_stack_c = b_stack.to(work_dtype).contiguous()
        w_stack_3d = w_stack_c.view(s_stride, width, width)
        b_stack_2d = b_stack_c.view(s_stride, width)

        use_split_plane_gemm = (width <= 128) and (s_stride <= 8)
        use_bf16_dot = work_dtype == torch.bfloat16
        all_e_planes = torch.empty(
            (s_stride, n_edges, width), dtype=work_dtype, device=nodes.device
        )
        if n_edges > 0:
            if use_split_plane_gemm:
                block_w_sp = triton.next_power_of_2(max(16, width))
                _split_plane_edge_fwd_kernel[(triton.cdiv(n_edges, 64),)](
                    h_edge_2d,
                    w_stack_3d,
                    b_stack_2d,
                    all_e_planes,
                    n_edges,
                    W=width,
                    S=s_stride,
                    BLOCK_E=64,
                    BLOCK_W=block_w_sp,
                    USE_BF16_DOT=use_bf16_dot,
                    num_warps=4,
                )
            else:
                for s_idx in range(s_stride):
                    all_e_planes[s_idx] = torch.nn.functional.linear(
                        h_edge_2d, w_stack_3d[s_idx], b_stack_2d[s_idx]
                    )

        idx_c = indices.contiguous()
        ve_c = valid_or_eid.to(torch.int32 if is_compact else torch.uint8).contiguous()
        has_missing = missing_mean is not None
        miss_c = (
            missing_mean.to(work_dtype).contiguous() if has_missing else cur_nodes.new_empty((1,))
        )

        need_bwd = (
            nodes.requires_grad
            or edge_hidden.requires_grad
            or w_stack.requires_grad
            or b_stack.requires_grad
            or (missing_mean is not None and missing_mean.requires_grad)
            or any(p.requires_grad for p in layer_params)
        )
        win_mask_u8 = k_deg <= 8
        use_vec2d = (k_deg <= 16) and (width <= 128)
        k_pad = triton.next_power_of_2(max(2, k_deg)) if use_vec2d else k_deg
        block_w_aggr = min(128, triton.next_power_of_2(max(16, width)))
        aggr_warps = 2 if block_w_aggr <= 128 else 4
        block_w_ln = triton.next_power_of_2(max(16, width))
        block_r_ln = 8 if block_w_ln <= 128 else (4 if block_w_ln <= 256 else 1)

        cnt_u8 = (
            torch.empty((n_nodes,), dtype=torch.uint8, device=nodes.device)
            if need_bwd
            else torch.empty((1,), dtype=torch.uint8, device=nodes.device)
        )
        zero_b_ng = cur_nodes.new_zeros((2 * width,))
        e_plane0 = all_e_planes[0]
        saved_per_layer: list[Tensor] = []

        for l_idx in range(n_layers):
            w_ng, w_val, b_val, w_upd, b_upd, ln_w, ln_b = layer_params[l_idx * 7 : (l_idx + 1) * 7]
            w_snv = torch.cat((w_ng.to(work_dtype), w_val.to(work_dtype)), dim=0)
            b_snv = torch.cat((zero_b_ng, b_val.to(work_dtype)), dim=0)
            snv_l = torch.nn.functional.linear(cur_nodes, w_snv, b_snv)

            cat_l = torch.empty((n_nodes, 3 * width), dtype=work_dtype, device=nodes.device)
            if need_bwd:
                win_mask_l = torch.empty(
                    (n_nodes, width),
                    dtype=(torch.uint8 if win_mask_u8 else torch.int32),
                    device=nodes.device,
                )
            else:
                win_mask_l = torch.empty((1,), dtype=torch.uint8, device=nodes.device)

            eb_plane_l = all_e_planes[l_idx + 1]
            if n_nodes > 0:
                if use_vec2d:
                    _local_graph_aggr_vec2d_fwd_kernel[(n_nodes,)](
                        cur_nodes,
                        snv_l,
                        e_plane0,
                        eb_plane_l,
                        idx_c,
                        ve_c,
                        miss_c,
                        cat_l,
                        win_mask_l,
                        cnt_u8,
                        W=width,
                        K=k_deg,
                        K_PAD=k_pad,
                        BLOCK_W=block_w_aggr,
                        IS_COMPACT=is_compact,
                        HAS_MISSING=has_missing,
                        SAVE_WIN_MASK=need_bwd,
                        WIN_MASK_U8=win_mask_u8,
                        SAVE_CNT=(need_bwd and l_idx == 0),
                        num_warps=aggr_warps,
                    )
                else:
                    grid_aggr = (n_nodes, triton.cdiv(width, block_w_aggr))
                    _local_graph_aggr_cat_fwd_kernel[grid_aggr](
                        cur_nodes,
                        snv_l,
                        e_plane0,
                        eb_plane_l,
                        idx_c,
                        ve_c,
                        miss_c,
                        cat_l,
                        win_mask_l,
                        cnt_u8,
                        W=width,
                        K=k_deg,
                        BLOCK_W=block_w_aggr,
                        IS_COMPACT=is_compact,
                        HAS_MISSING=has_missing,
                        SAVE_WIN_MASK=need_bwd,
                        WIN_MASK_U8=win_mask_u8,
                        SAVE_CNT=(need_bwd and l_idx == 0),
                        num_warps=aggr_warps,
                    )

            u_l = torch.nn.functional.linear(cat_l, w_upd.to(work_dtype), b_upd.to(work_dtype))
            next_nodes = torch.empty((n_nodes, width), dtype=work_dtype, device=nodes.device)
            if need_bwd:
                mean_l = torch.empty((n_nodes,), dtype=torch.float32, device=nodes.device)
                rstd_l = torch.empty((n_nodes,), dtype=torch.float32, device=nodes.device)
            else:
                mean_l = torch.empty((1,), dtype=torch.float32, device=nodes.device)
                rstd_l = torch.empty((1,), dtype=torch.float32, device=nodes.device)

            if n_nodes > 0:
                _layernorm_gelu_fwd_kernel[(triton.cdiv(n_nodes, block_r_ln),)](
                    u_l,
                    ln_w.contiguous(),
                    ln_b.contiguous(),
                    cur_nodes,
                    next_nodes,
                    mean_l,
                    rstd_l,
                    n_nodes,
                    float(eps),
                    W=width,
                    BLOCK_R=block_r_ln,
                    BLOCK_W=block_w_ln,
                    APPLY_GELU=True,
                    HAS_RESIDUAL=True,
                    SAVE_STATS=need_bwd,
                    num_warps=4,
                )

            if need_bwd:
                saved_per_layer.extend((snv_l, cat_l, u_l, win_mask_l, mean_l, rstd_l))
            cur_nodes = next_nodes

        ctx.n_layers = n_layers
        ctx.width = width
        ctx.k_deg = k_deg
        ctx.s_stride = s_stride
        ctx.is_compact = is_compact
        ctx.has_missing = has_missing
        ctx.work_dtype = work_dtype
        ctx.nodes_dtype = nodes.dtype
        ctx.h_edge_shape = h_edge_shape
        ctx.h_edge_dtype = edge_hidden.dtype
        ctx.w_stack_dtype = w_stack.dtype
        ctx.b_stack_dtype = b_stack.dtype
        ctx.miss_dtype = missing_mean.dtype if has_missing else None
        ctx.param_dtypes = tuple(p.dtype for p in layer_params)
        ctx.block_w_aggr = block_w_aggr
        ctx.aggr_warps = aggr_warps
        ctx.use_vec2d = use_vec2d
        ctx.use_split_plane_gemm = use_split_plane_gemm
        ctx.use_bf16_dot = use_bf16_dot
        ctx.k_pad = k_pad
        ctx.block_w_ln = block_w_ln
        ctx.block_r_ln = block_r_ln
        ctx.chunk_bounds = chunk_bounds
        if need_bwd:
            ctx.save_for_backward(
                h_edge_2d,
                w_stack_3d,
                all_e_planes,
                idx_c,
                ve_c,
                cnt_u8,
                *layer_params,
                *saved_per_layer,
            )
        return cur_nodes

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        saved = ctx.saved_tensors
        h_edge_2d, w_stack_3d, all_e_planes, idx_c, ve_c, cnt_u8 = (
            saved[0],
            saved[1],
            saved[2],
            saved[3],
            saved[4],
            saved[5],
        )
        n_layers = int(ctx.n_layers)
        p_end = 6 + 7 * n_layers
        layer_params = saved[6:p_end]
        layer_acts = saved[p_end:]

        width = int(ctx.width)
        k_deg = int(ctx.k_deg)
        s_stride = int(ctx.s_stride)
        is_compact = bool(ctx.is_compact)
        has_missing = bool(ctx.has_missing)
        work_dtype = ctx.work_dtype
        n_nodes = int(grad_out.shape[0])
        n_edges = int(h_edge_2d.shape[0])
        dev = grad_out.device

        need_nodes = ctx.needs_input_grad[0]
        need_h_edge = ctx.needs_input_grad[1]
        need_w_stack = ctx.needs_input_grad[2]
        need_b_stack = ctx.needs_input_grad[3]
        need_miss = has_missing and ctx.needs_input_grad[6]

        if n_nodes == 0:
            zero_param_grads = [
                torch.zeros_like(p) if ctx.needs_input_grad[11 + i] else None
                for i, p in enumerate(layer_params)
            ]
            return (
                torch.empty((0, width), dtype=ctx.nodes_dtype, device=dev) if need_nodes else None,
                torch.empty(ctx.h_edge_shape, dtype=ctx.h_edge_dtype, device=dev)
                if need_h_edge
                else None,
                torch.zeros((s_stride * width, width), dtype=ctx.w_stack_dtype, device=dev)
                if need_w_stack
                else None,
                torch.zeros((s_stride * width,), dtype=ctx.b_stack_dtype, device=dev)
                if need_b_stack
                else None,
                None,
                None,
                torch.zeros((width,), dtype=ctx.miss_dtype, device=dev) if need_miss else None,
                None,
                None,
                None,
                None,
                *zero_param_grads,
            )

        chunk_bounds: tuple[tuple[int, int], ...] = (
            ctx.chunk_bounds
            if (ctx.chunk_bounds is not None and len(ctx.chunk_bounds) > 0)
            else ((0, n_nodes),)
        )
        n_chunks = len(chunk_bounds)
        max_chunk_rows = max(r1 - r0 for r0, r1 in chunk_bounds)

        d_all_e_planes = torch.empty((s_stride, n_edges, width), dtype=work_dtype, device=dev)
        d_nodes = grad_out.to(work_dtype).contiguous()
        d_snv_out = torch.empty((n_nodes, 3 * width), dtype=work_dtype, device=dev)
        d_nbr_f32 = torch.zeros((max_chunk_rows, width), dtype=torch.float32, device=dev)
        d_val_f32 = torch.zeros((max_chunk_rows, width), dtype=torch.float32, device=dev)
        d_u_buf = torch.empty((n_nodes, width), dtype=work_dtype, device=dev)

        num_blocks_ln = choose_reduction_grid_blocks(
            dev,
            n_nodes,
            min_items_per_cta=max(32, ctx.block_r_ln * 4),
            target_waves=4,
            max_cap=1024,
        )
        num_blocks_cz = choose_reduction_grid_blocks(
            dev,
            max_chunk_rows,
            min_items_per_cta=max(32, ctx.block_r_ln * 4),
            target_waves=2,
            max_cap=512,
        )
        part_dw_ln = torch.empty((num_blocks_ln, width), dtype=torch.float32, device=dev)
        part_db_ln = torch.empty((num_blocks_ln, width), dtype=torch.float32, device=dev)
        part_db_upd = torch.empty((num_blocks_ln, width), dtype=torch.float32, device=dev)
        part_db_eb = torch.empty((num_blocks_cz, width), dtype=torch.float32, device=dev)
        part_db_val = torch.empty((num_blocks_cz, width), dtype=torch.float32, device=dev)

        param_grads: list[Tensor | None] = [None] * (7 * n_layers)
        d_miss_acc: Tensor | None = None
        zero_cnt_mask = (cnt_u8 == 0) if need_miss else None
        # Exact algebraic identity: `sum(d_all_e[l+1]) == sum(d_nbr_l)` and `sum(d_all_e[0]) == sum_l sum(d_val_l)`.
        d_b_e_acc: Tensor | None = None
        d_b_eb_list: list[Tensor | None] = [None] * n_layers
        e_plane0 = all_e_planes[0]
        de_plane0 = d_all_e_planes[0]

        for l_idx in range(n_layers - 1, -1, -1):
            w_ng, w_val, b_val, w_upd, b_upd, ln_w, ln_b = layer_params[l_idx * 7 : (l_idx + 1) * 7]
            snv_l, cat_l, u_l, win_mask_l, mean_l, rstd_l = layer_acts[l_idx * 6 : (l_idx + 1) * 6]
            p_off = l_idx * 7
            need_b_upd = bool(ctx.needs_input_grad[11 + p_off + 4])
            need_dw_ln = bool(ctx.needs_input_grad[11 + p_off + 5])
            need_db_ln = bool(ctx.needs_input_grad[11 + p_off + 6])

            # 1. Backward through fused `LayerNorm + GELU` + fused `d_b_upd = sum(d_u)`
            _layernorm_gelu_bwd_kernel[(num_blocks_ln,)](
                u_l,
                ln_w.contiguous(),
                ln_b.contiguous(),
                mean_l,
                rstd_l,
                d_nodes,
                d_u_buf,
                part_dw_ln,
                part_db_ln,
                part_db_upd,
                n_nodes,
                num_blocks_ln,
                W=width,
                BLOCK_R=ctx.block_r_ln,
                BLOCK_W=ctx.block_w_ln,
                APPLY_GELU=True,
                NEED_DX=True,
                NEED_DW=need_dw_ln,
                NEED_DB=need_db_ln,
                NEED_DDX_SUM=need_b_upd,
                num_warps=4,
            )
            if need_dw_ln:
                param_grads[p_off + 5] = part_dw_ln.sum(dim=0).to(ctx.param_dtypes[p_off + 5])
            if need_db_ln:
                param_grads[p_off + 6] = part_db_ln.sum(dim=0).to(ctx.param_dtypes[p_off + 6])
            if need_b_upd:
                param_grads[p_off + 4] = part_db_upd.sum(dim=0).to(ctx.param_dtypes[p_off + 4])

            # 2. Backward through `update = Linear(3*W, W)` fusing `d_nodes + d_cat[:, :W]` into `addmm`
            if ctx.needs_input_grad[11 + p_off + 3]:
                param_grads[p_off + 3] = torch.mm(d_u_buf.t(), cat_l).to(
                    ctx.param_dtypes[p_off + 3]
                )

            w_upd_c = w_upd.to(work_dtype)
            d_nodes_next = torch.addmm(d_nodes, d_u_buf, w_upd_c[:, :width])
            d_mm = torch.mm(
                d_u_buf, w_upd_c[:, width:]
            )  # (N, 2*W) contiguous `[grad_mean, grad_max]`

            if need_miss:
                assert zero_cnt_mask is not None
                g_m_zero = (
                    d_mm[:, :width].float().masked_fill(~zero_cnt_mask[:, None], 0.0).sum(dim=0)
                )
                d_miss_acc = g_m_zero if d_miss_acc is None else (d_miss_acc + g_m_zero)

            # 3 & 4. L2-cache candidate-chunked graph aggregation backward + fused cast/zero/bias-sum
            eb_plane_l = all_e_planes[l_idx + 1]
            deb_plane_l = d_all_e_planes[l_idx + 1]
            need_b_val = bool(ctx.needs_input_grad[11 + p_off + 2])
            sum_db_val = need_b_val or need_b_stack
            accum_de = l_idx < n_layers - 1

            for ci, (r0, r1) in enumerate(chunk_bounds):
                cr = r1 - r0
                if ctx.use_vec2d:
                    _local_graph_aggr_vec2d_bwd_kernel[(cr,)](
                        snv_l,
                        e_plane0,
                        eb_plane_l,
                        idx_c,
                        ve_c,
                        win_mask_l,
                        cnt_u8,
                        d_mm,
                        d_snv_out,
                        d_nbr_f32,
                        d_val_f32,
                        de_plane0,
                        deb_plane_l,
                        r0,
                        W=width,
                        K=k_deg,
                        K_PAD=ctx.k_pad,
                        BLOCK_W=ctx.block_w_aggr,
                        IS_COMPACT=is_compact,
                        ACCUM_D_EDGES=accum_de,
                        num_warps=ctx.aggr_warps,
                    )
                else:
                    grid_aggr = (cr, triton.cdiv(width, ctx.block_w_aggr))
                    _local_graph_aggr_cat_bwd_kernel[grid_aggr](
                        snv_l,
                        e_plane0,
                        eb_plane_l,
                        idx_c,
                        ve_c,
                        win_mask_l,
                        cnt_u8,
                        d_mm,
                        d_snv_out,
                        d_nbr_f32,
                        d_val_f32,
                        de_plane0,
                        deb_plane_l,
                        r0,
                        W=width,
                        K=k_deg,
                        BLOCK_W=ctx.block_w_aggr,
                        IS_COMPACT=is_compact,
                        ACCUM_D_EDGES=accum_de,
                        num_warps=ctx.aggr_warps,
                    )

                _cast_zero_sum_nbr_val_kernel[(num_blocks_cz,)](
                    d_snv_out[r0:r1],
                    d_nbr_f32,
                    d_val_f32,
                    part_db_eb,
                    part_db_val,
                    cr,
                    num_blocks_cz,
                    W=width,
                    BLOCK_R=ctx.block_r_ln,
                    BLOCK_W=ctx.block_w_ln,
                    DO_ZERO=((ci < n_chunks - 1) or (l_idx > 0)),
                    SUM_DB_EB=need_b_stack,
                    SUM_DB_VAL=sum_db_val,
                    ACCUM_PARTS=(ci > 0),
                    num_warps=4,
                )

            if sum_db_val:
                db_val_f32 = part_db_val.sum(dim=0)
                if need_b_val:
                    param_grads[p_off + 2] = db_val_f32.to(ctx.param_dtypes[p_off + 2])
                if need_b_stack:
                    d_b_e_acc = db_val_f32 if d_b_e_acc is None else (d_b_e_acc + db_val_f32)
            if need_b_stack:
                d_b_eb_list[l_idx] = part_db_eb.sum(dim=0)

            nodes_l = cat_l[:, :width]

            # 5. Merged backward through `snv = [node_gate, value]` (2 GEMMs instead of 4!)
            need_w_ng = bool(ctx.needs_input_grad[11 + p_off + 0])
            need_w_val = bool(ctx.needs_input_grad[11 + p_off + 1])
            if need_w_ng or need_w_val:
                d_w_snv = torch.mm(d_snv_out.t(), nodes_l)
                if need_w_ng:
                    param_grads[p_off + 0] = d_w_snv[: 2 * width].to(ctx.param_dtypes[p_off + 0])
                if need_w_val:
                    param_grads[p_off + 1] = d_w_snv[2 * width :].to(ctx.param_dtypes[p_off + 1])

            w_snv = torch.cat((w_ng.to(work_dtype), w_val.to(work_dtype)), dim=0)
            d_nodes = torch.addmm(d_nodes_next, d_snv_out, w_snv)

        # 6. Backward through split-plane `all_e_planes[s] = F.linear(edge_hidden, w_stack_3d[s], b_stack_2d[s])`
        if need_h_edge:
            if n_edges > 0:
                if ctx.use_split_plane_gemm:
                    d_h_edge_2d = torch.empty((n_edges, width), dtype=work_dtype, device=dev)
                    block_w_sp = triton.next_power_of_2(max(16, width))
                    _split_plane_dh_kernel[(triton.cdiv(n_edges, 64),)](
                        d_all_e_planes,
                        w_stack_3d,
                        d_h_edge_2d,
                        n_edges,
                        W=width,
                        S=s_stride,
                        BLOCK_E=64,
                        BLOCK_W=block_w_sp,
                        USE_BF16_DOT=ctx.use_bf16_dot,
                        num_warps=4,
                    )
                else:
                    d_h_edge_2d = torch.mm(d_all_e_planes[0], w_stack_3d[0])
                    for s_idx in range(1, s_stride):
                        d_h_edge_2d = torch.addmm(
                            d_h_edge_2d, d_all_e_planes[s_idx], w_stack_3d[s_idx]
                        )
                d_h_edge = d_h_edge_2d.view(ctx.h_edge_shape).to(ctx.h_edge_dtype)
            else:
                d_h_edge = torch.empty(ctx.h_edge_shape, dtype=ctx.h_edge_dtype, device=dev)
        else:
            d_h_edge = None

        if need_w_stack:
            if n_edges > 0:
                if ctx.use_split_plane_gemm:
                    caps = get_cuda_device_caps(dev)
                    sm_count = int(caps.multi_processor_count) if caps is not None else 64
                    target_ctas = max(1, sm_count * 2)
                    nb_dw = max(
                        1, min(triton.cdiv(n_edges, 2048), triton.cdiv(target_ctas, s_stride))
                    )
                    part_dw = torch.empty(
                        (s_stride, nb_dw, width, width), dtype=torch.float32, device=dev
                    )
                    block_w_sp = triton.next_power_of_2(max(16, width))
                    _split_plane_dw_kernel[(nb_dw, s_stride)](
                        d_all_e_planes,
                        h_edge_2d,
                        part_dw,
                        n_edges,
                        nb_dw,
                        W=width,
                        BLOCK_E=64,
                        BLOCK_W=block_w_sp,
                        USE_BF16_DOT=ctx.use_bf16_dot,
                        num_warps=4,
                    )
                    d_w_stack = (
                        part_dw.sum(dim=1).reshape(s_stride * width, width).to(ctx.w_stack_dtype)
                    )
                else:
                    d_w_stack = torch.cat(
                        [
                            torch.mm(d_all_e_planes[s_idx].t(), h_edge_2d)
                            for s_idx in range(s_stride)
                        ],
                        dim=0,
                    ).to(ctx.w_stack_dtype)
            else:
                d_w_stack = torch.zeros(
                    (s_stride * width, width), dtype=ctx.w_stack_dtype, device=dev
                )
        else:
            d_w_stack = None

        if need_b_stack:
            assert d_b_e_acc is not None
            d_b_stack = torch.cat(
                [d_b_e_acc, *[t for t in d_b_eb_list if t is not None]], dim=0
            ).to(ctx.b_stack_dtype)
        else:
            d_b_stack = None

        return (
            d_nodes.to(ctx.nodes_dtype) if need_nodes else None,
            d_h_edge,
            d_w_stack,
            d_b_stack,
            None,
            None,
            d_miss_acc.to(ctx.miss_dtype) if (need_miss and d_miss_acc is not None) else None,
            None,
            None,
            None,
            None,
            *param_grads,
        )


def fused_local_graph_stack(
    nodes: Tensor,
    edge_hidden: Tensor,
    edge_out_lin: torch.nn.Linear,
    layers: list[torch.nn.Module] | torch.nn.ModuleList,
    indices: Tensor,
    valid: Tensor,
    *,
    missing_mean: Tensor | None = None,
    edge_id: Tensor | None = None,
    chunk_bounds: tuple[tuple[int, int], ...] | None = None,
) -> Tensor:
    """Stacked-edge multi-layer local graph pass merging `[edge_out, edge_gate_0..L-1]` into one GEMM."""
    n_layers = len(layers)
    if n_layers == 0:
        return nodes
    width = int(nodes.shape[1])
    k_deg = int(indices.shape[1])

    # Exact algebraic merge of `edge_out_lin` + all `layers[l].edge_gate` into `((L+1)*W, W)`
    # Keep the tiny `(W, W)` weight composition in native parameter dtype (avoiding bf16/fp32 cat mix under AMP).
    w_e = edge_out_lin.weight
    b_e = edge_out_lin.bias
    with torch.amp.autocast(device_type=w_e.device.type, enabled=False):
        w_parts = [w_e]
        b_parts: list[Tensor] = []
        if b_e is not None:
            b_parts.append(b_e)
        else:
            b_parts.append(w_e.new_zeros((width,)))
        for layer in layers:
            eg = layer.edge_gate
            w_parts.append(eg.weight @ w_e)
            if b_e is not None:
                b_parts.append(torch.nn.functional.linear(b_e, eg.weight, eg.bias))
            elif eg.bias is not None:
                b_parts.append(eg.bias)
            else:
                b_parts.append(w_e.new_zeros((width,)))
        w_stack = torch.cat(w_parts, dim=0)
        b_stack = torch.cat(b_parts, dim=0)

    is_compact = edge_id is not None
    if (
        can_use_gehgn_triton(nodes)
        and 1 <= k_deg <= 32
        and 1 <= width <= 1024
        and all(
            layer.node_gate.bias is None
            and layer.value.bias is not None
            and layer.update.bias is not None
            and layer.norm.weight is not None
            and layer.norm.bias is not None
            for layer in layers
        )
    ):
        flat_params: list[Tensor] = []
        eps = float(layers[0].norm.eps)
        for layer in layers:
            flat_params.extend(
                (
                    layer.node_gate.weight,
                    layer.value.weight,
                    layer.value.bias,
                    layer.update.weight,
                    layer.update.bias,
                    layer.norm.weight,
                    layer.norm.bias,
                )
            )
        ve = edge_id if is_compact else valid
        assert ve is not None
        return _FusedLocalGraphStackFn.apply(
            nodes,
            edge_hidden,
            w_stack,
            b_stack,
            indices,
            ve,
            missing_mean,
            is_compact,
            n_layers,
            eps,
            chunk_bounds,
            *flat_params,
        )

    # Portable CPU / non-Triton fallback (still reuses merged `all_e` projection!)
    all_e = torch.nn.functional.linear(edge_hidden, w_stack, b_stack).unflatten(
        -1, (n_layers + 1, width)
    )
    edges = all_e[..., 0, :]
    cur = nodes
    for l_idx, layer in enumerate(layers):
        eb = all_e[..., l_idx + 1, :]
        src, nbr = layer.node_gate(cur).chunk(2, dim=-1)
        val = layer.value(cur)
        mean, maximum = fused_local_graph_aggr(
            src,
            nbr,
            val,
            edges,
            eb,
            indices,
            valid,
            missing_mean=missing_mean,
            edge_id=edge_id,
        )
        res = torch.nn.functional.gelu(
            layer.norm(layer.update(torch.cat((cur, mean, maximum), dim=-1)))
        )
        cur = cur + res
    return cur


@torch.no_grad()
def gehgn_geometry_features_cuda(
    xyz: Tensor,
    inner: Tensor,
    outer: Tensor,
    candidate: Tensor,
    width: Tensor,
    depth: Tensor,
    origin: Tensor,
    view: Tensor,
    rotation: Tensor,
    knn_idx: Tensor,
    knn_dist: Tensor,
    opposite: tuple[Tensor, Tensor, Tensor] | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[Tensor, Tensor, Tensor] | None] | None:
    """Strictly FP32 fused Triton CUDA node/edge/antipodal geometric feature builder.

    Returns `(point, edge, relative, normal, anti_tuple)` or `None` when unavailable.
    """
    if not can_use_gehgn_triton(xyz) or _tl_libdevice is None:
        return None
    n_nodes = int(xyz.shape[0])
    knn_k = int(knn_idx.shape[1])
    k_pca = min(5, knn_k)
    dev = xyz.device
    if n_nodes == 0:
        anti_empty = (
            (
                opposite[0],
                opposite[1],
                torch.zeros((0, opposite[0].shape[1], 9), dtype=torch.float32, device=dev),
            )
            if opposite is not None
            else None
        )
        return (
            torch.zeros((0, 18), dtype=torch.float32, device=dev),
            torch.zeros((0, knn_k, 10), dtype=torch.float32, device=dev),
            torch.zeros((0, 4, 6), dtype=torch.float32, device=dev),
            torch.zeros((0, 3), dtype=torch.float32, device=dev),
            anti_empty,
        )

    xyz_c = xyz.float().contiguous()
    in_c = inner.float().contiguous()
    out_c = outer.float().contiguous()
    cand_c = candidate.contiguous()
    w_c = width.float().contiguous()
    d_c = depth.float().contiguous()
    orig_c = origin.float().contiguous()
    view_c = view.float().contiguous()
    rot_c = rotation.float().contiguous()
    kidx_c = knn_idx.contiguous()
    kdist_c = knn_dist.float().contiguous()

    normal = torch.empty((n_nodes, 3), dtype=torch.float32, device=dev)
    near = torch.empty((n_nodes,), dtype=torch.float32, device=dev)
    point = torch.empty((n_nodes, 18), dtype=torch.float32, device=dev)
    relative = torch.empty((n_nodes, 4, 6), dtype=torch.float32, device=dev)

    block_n = 128
    _gehgn_node_geom_kernel[(triton.cdiv(n_nodes, block_n),)](
        xyz_c,
        in_c,
        out_c,
        cand_c,
        w_c,
        d_c,
        orig_c,
        view_c,
        rot_c,
        kidx_c,
        kdist_c,
        normal,
        near,
        point,
        relative,
        n_nodes,
        KNN_K=knn_k,
        K_PCA=k_pca,
        BLOCK_N=block_n,
        num_warps=4,
    )

    edge = torch.empty((n_nodes, knn_k, 10), dtype=torch.float32, device=dev)
    total_e = n_nodes * knn_k
    if total_e > 0:
        block_e = 256
        _gehgn_edge_geom_kernel[(triton.cdiv(total_e, block_e),)](
            xyz_c,
            normal,
            in_c,
            kidx_c,
            edge,
            total_e,
            KNN_K=knn_k,
            BLOCK_E=block_e,
            num_warps=4,
        )

    anti_out: tuple[Tensor, Tensor, Tensor] | None = None
    if opposite is not None:
        opp_idx, opp_valid, opp_dist = opposite
        k_opp = int(opp_idx.shape[1])
        anti_edge = torch.zeros((n_nodes, k_opp, 9), dtype=torch.float32, device=dev)
        total_ae = n_nodes * k_opp
        if total_ae > 0:
            block_ae = 256
            _gehgn_antipodal_geom_kernel[(triton.cdiv(total_ae, block_ae),)](
                xyz_c,
                normal,
                cand_c,
                w_c,
                near,
                opp_idx.contiguous(),
                opp_valid.to(torch.uint8).contiguous(),
                opp_dist.float().contiguous(),
                anti_edge,
                total_ae,
                K_OPP=k_opp,
                BLOCK_E=block_ae,
                num_warps=4,
            )
        anti_out = (opp_idx, opp_valid, anti_edge)

    return point, edge, relative, normal, anti_out


class _FusedDetBalancedMeanBatchFn(torch.autograd.Function):
    """Zero-sync, zero-atomic-contention per-frame detector-balanced mean reduction."""

    @staticmethod
    def forward(
        ctx,
        errors: Tensor,
        frame_id: Tensor | None,
        detector_id: Tensor | None,
        valid_mask: Tensor | None,
        n_frames: int,
        b_max: int,
    ) -> Tensor:
        flat_e = errors.float().reshape(-1).contiguous()
        n_elems = int(flat_e.numel())
        nf = int(n_frames)
        dev = flat_e.device

        has_frame = frame_id is not None and nf > 1
        has_det = detector_id is not None
        has_mask = valid_mask is not None
        eff_b = int(b_max) if has_det else 1
        n_buckets = nf * eff_b

        f_c = (
            frame_id.reshape(-1).contiguous()
            if has_frame
            else flat_e.new_empty((1,), dtype=torch.int64)
        )
        d_c = (
            detector_id.reshape(-1).contiguous()
            if has_det
            else flat_e.new_empty((1,), dtype=torch.int64)
        )
        m_c = (
            valid_mask.reshape(-1).to(torch.uint8).contiguous()
            if has_mask
            else flat_e.new_empty((1,), dtype=torch.uint8)
        )

        block_n = 256
        num_blocks = choose_reduction_grid_blocks(
            dev, n_elems, min_items_per_cta=1024, target_waves=2, max_cap=256
        )
        b_pad = triton.next_power_of_2(max(2, n_buckets))
        part_cnt = torch.empty((num_blocks, n_buckets), dtype=torch.float32, device=dev)
        _det_frame_hist_kernel[(num_blocks,)](
            f_c,
            d_c,
            m_c,
            part_cnt,
            n_elems,
            num_blocks,
            N_FRAMES=nf,
            B_MAX=eff_b,
            N_BUCKETS=n_buckets,
            B_PAD=b_pad,
            BLOCK_N=block_n,
            HAS_FRAME=has_frame,
            HAS_DET=has_det,
            HAS_MASK=has_mask,
            num_warps=4,
        )
        cnt = part_cnt.sum(dim=0).view(nf, eff_b)
        present = cnt > 0.0
        n_active = present.to(torch.float32).sum(dim=1, keepdim=True)
        w_table = (
            torch.where(
                present, 1.0 / (n_active.clamp_min(1.0) * cnt.clamp_min(1.0)), cnt.new_zeros(())
            )
            .reshape(-1)
            .contiguous()
        )

        f_pad = triton.next_power_of_2(max(2, nf)) if has_frame else 2
        part_sum = (
            torch.empty((num_blocks, nf), dtype=torch.float32, device=dev)
            if has_frame
            else torch.empty((num_blocks,), dtype=torch.float32, device=dev)
        )
        _det_frame_wsum_fwd_kernel[(num_blocks,)](
            flat_e,
            f_c,
            d_c,
            m_c,
            w_table,
            part_sum,
            n_elems,
            num_blocks,
            N_FRAMES=nf,
            F_PAD=f_pad,
            B_MAX=eff_b,
            BLOCK_N=block_n,
            HAS_FRAME=has_frame,
            HAS_DET=has_det,
            HAS_MASK=has_mask,
            num_warps=4,
        )
        out = part_sum.sum(dim=0) if has_frame else part_sum.sum().unsqueeze(0)

        ctx.orig_shape = errors.shape
        ctx.orig_dtype = errors.dtype
        ctx.n_elems = n_elems
        ctx.nf = nf
        ctx.eff_b = eff_b
        ctx.has_frame = has_frame
        ctx.has_det = has_det
        ctx.has_mask = has_mask
        ctx.save_for_backward(f_c, d_c, m_c, w_table)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        f_c, d_c, m_c, w_table = ctx.saved_tensors
        g_c = grad_out.float().contiguous()
        grad_e = torch.empty((ctx.n_elems,), dtype=torch.float32, device=g_c.device)
        block_n = 256
        _det_frame_wsum_bwd_kernel[(triton.cdiv(ctx.n_elems, block_n),)](
            g_c,
            f_c,
            d_c,
            m_c,
            w_table,
            grad_e,
            ctx.n_elems,
            N_FRAMES=ctx.nf,
            B_MAX=ctx.eff_b,
            BLOCK_N=block_n,
            HAS_FRAME=ctx.has_frame,
            HAS_DET=ctx.has_det,
            HAS_MASK=ctx.has_mask,
            num_warps=4,
        )
        return grad_e.to(ctx.orig_dtype).view(ctx.orig_shape), None, None, None, None, None


def fused_detector_balanced_means_batch(
    errors: Tensor,
    frame_id: Tensor | None,
    detector_id: Tensor | None,
    n_frames: int,
    *,
    valid_mask: Tensor | None = None,
    max_det_buckets: int = 16,
) -> Tensor:
    """Compute per-frame equal-weight mean across active source detectors with zero CUDA syncs.

    Returns a float32 tensor of shape `(n_frames,)`. Falls back cleanly to pure PyTorch on CPU,
    when Triton is unavailable, or when `n_frames * b_max > 256`.
    """
    nf = int(n_frames)
    flat_e = errors.float().reshape(-1)
    if nf <= 0:
        return flat_e.sum() * 0.0 + flat_e.new_empty((0,))
    if flat_e.numel() == 0:
        return (flat_e.sum() * 0.0).expand(nf).clone()

    b_max = max(1, int(max_det_buckets))
    eff_b = b_max if detector_id is not None else 1
    if can_use_gehgn_triton(flat_e) and flat_e.numel() > 16384 and nf <= 32 and nf * eff_b <= 256:
        return _FusedDetBalancedMeanBatchFn.apply(
            errors, frame_id, detector_id, valid_mask, nf, b_max
        )

    # Portable CPU / non-Triton / large-bucket pure-PyTorch fallback
    dev = flat_e.device
    if valid_mask is not None:
        vm = valid_mask.bool().reshape(-1)
        valid_f = vm.to(dtype=flat_e.dtype)
        masked_e = torch.where(vm, flat_e, flat_e.new_zeros(()))
    else:
        valid_f = torch.ones_like(flat_e)
        masked_e = flat_e

    if frame_id is not None and nf > 1:
        f_safe = frame_id.long().reshape(-1).clamp(0, nf - 1)
    else:
        f_safe = torch.zeros((flat_e.numel(),), dtype=torch.long, device=dev)

    if detector_id is not None:
        d_safe = detector_id.long().reshape(-1).clamp(0, eff_b - 1)
    else:
        d_safe = torch.zeros((flat_e.numel(),), dtype=torch.long, device=dev)

    bkt = f_safe * eff_b + d_safe
    n_buckets = nf * eff_b
    with torch.no_grad():
        cnt = flat_e.new_zeros((n_buckets,)).scatter_add_(0, bkt, valid_f).view(nf, eff_b)
        present = cnt > 0.0
        n_active = present.to(flat_e.dtype).sum(dim=1, keepdim=True)
        w_table = torch.where(
            present, 1.0 / (n_active.clamp_min(1.0) * cnt.clamp_min(1.0)), cnt.new_zeros(())
        ).reshape(-1)
    weighted = masked_e * w_table[bkt]
    if nf == 1:
        return weighted.sum().unsqueeze(0)
    return flat_e.new_zeros((nf,)).scatter_add(0, f_safe, weighted)


class _FusedAttn4Fn(torch.autograd.Function):
    """Fused 4-token multi-head self-attention directly on `(B, 4, 3*W)` QKV projections."""

    @staticmethod
    def forward(ctx, qkv: Tensor, nhead: int) -> Tensor:
        bsz, seq_len, three_w = qkv.shape
        width = three_w // 3
        head_dim = width // int(nhead)
        qkv_c = qkv.contiguous()
        out = torch.empty((bsz, seq_len, width), dtype=qkv.dtype, device=qkv.device)
        need_bwd = qkv.requires_grad
        probs = (
            torch.empty((bsz * int(nhead), 4, 4), dtype=torch.float32, device=qkv.device)
            if need_bwd
            else torch.empty((1,), dtype=torch.float32, device=qkv.device)
        )
        block_d = triton.next_power_of_2(max(16, head_dim))
        if bsz > 0:
            _attn4_bshd_fwd_kernel[(bsz * int(nhead),)](
                qkv_c,
                out,
                probs,
                bsz,
                H=int(nhead),
                D=head_dim,
                BLOCK_D=block_d,
                SAVE_PROBS=need_bwd,
                num_warps=2,
            )
        ctx.nhead = int(nhead)
        ctx.head_dim = head_dim
        ctx.block_d = block_d
        if need_bwd:
            ctx.save_for_backward(qkv_c, probs)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        qkv_c, probs = ctx.saved_tensors
        bsz = int(qkv_c.shape[0])
        dqkv = torch.empty_like(qkv_c)
        if bsz > 0:
            _attn4_bshd_bwd_kernel[(bsz * ctx.nhead,)](
                qkv_c,
                probs,
                grad_out.contiguous(),
                dqkv,
                bsz,
                H=ctx.nhead,
                D=ctx.head_dim,
                BLOCK_D=ctx.block_d,
                num_warps=2,
            )
        return dqkv, None


def fused_part_interaction_attn4(
    jaws_b4w: Tensor,
    part_interaction: torch.nn.TransformerEncoderLayer,
) -> Tensor:
    """Zero-parameter-change fused 4-token `TransformerEncoderLayer` replacing FlashAttention on `S=4`."""
    mha = part_interaction.self_attn
    if (
        can_use_gehgn_triton(jaws_b4w)
        and jaws_b4w.ndim == 3
        and jaws_b4w.shape[1] == 4
        and getattr(part_interaction, "norm_first", False)
        and mha.in_proj_weight is not None
        and float(mha.dropout) == 0.0
        and float(part_interaction.dropout.p) == 0.0
        and float(part_interaction.dropout1.p) == 0.0
        and float(part_interaction.dropout2.p) == 0.0
        and (jaws_b4w.shape[2] // int(mha.num_heads)) <= 128
    ):
        h1 = part_interaction.norm1(jaws_b4w)
        qkv = torch.nn.functional.linear(h1, mha.in_proj_weight, mha.in_proj_bias)
        attn_out = _FusedAttn4Fn.apply(qkv, int(mha.num_heads))
        x = jaws_b4w + torch.nn.functional.linear(attn_out, mha.out_proj.weight, mha.out_proj.bias)
        h2 = part_interaction.norm2(x)
        return x + part_interaction.linear2(
            part_interaction.activation(part_interaction.linear1(h2))
        )

    return part_interaction(jaws_b4w.transpose(0, 1)).transpose(0, 1)


# ---------------------------------------------------------------------------
# Zero-Sync Pure-Inference Dense Wrappers (No Autograd, No Host Syncs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def gehgn_dense_geometry_infer_cuda(
    cloud: Tensor,
    mask: Tensor,
    poses: Tensor,
    *,
    knn_k: int,
    use_antipodal: bool,
    k_opp: int,
    build_local_edges: bool,
    gripper_depth: float,
    knn_cutoff: float,
    antipodal_cutoff: float,
    translation_norm_override: Tensor | None = None,
) -> dict[str, Tensor | None]:
    """Zero-sync FP32 dense `(B, P)` geometry pipeline returning all tensors needed for inference."""
    bsz, p_slots, _ = cloud.shape
    m_nodes = bsz * p_slots
    dev = cloud.device
    cloud_c = cloud.float().contiguous()
    mask_u8 = mask.to(torch.uint8).contiguous()
    poses_c = poses.float().contiguous()

    origin = torch.empty((bsz, 3), dtype=torch.float32, device=dev)
    view = torch.empty((bsz, 3), dtype=torch.float32, device=dev)
    jaw = torch.empty((bsz, 4, 9), dtype=torch.float32, device=dev)
    any_valid = torch.empty((bsz,), dtype=torch.uint8, device=dev)

    has_t_norm_override = translation_norm_override is not None
    if has_t_norm_override:
        t_norm_override_c = translation_norm_override.float().reshape(bsz).contiguous()
    else:
        t_norm_override_c = poses_c

    block_p = triton.next_power_of_2(max(16, int(p_slots)))
    _gehgn_pose_jaw_dense_kernel[(bsz,)](
        poses_c,
        cloud_c,
        mask_u8,
        origin,
        view,
        jaw,
        any_valid,
        t_norm_override_c,
        int(p_slots),
        HAS_T_NORM_OVERRIDE=has_t_norm_override,
        BLOCK_P=block_p,
        num_warps=2 if block_p <= 256 else 4,
    )

    k_val = int(knn_k)
    ko_val = int(k_opp)
    canon_xyz = torch.empty((m_nodes, 3), dtype=torch.float32, device=dev)
    flags = torch.zeros((m_nodes,), dtype=torch.uint8, device=dev)
    knn_idx = torch.zeros((m_nodes, k_val), dtype=torch.int32, device=dev)
    knn_dist = torch.empty((m_nodes, k_val), dtype=torch.float32, device=dev)
    knn_valid = torch.zeros((m_nodes, k_val), dtype=torch.uint8, device=dev)
    if use_antipodal:
        opp_idx = torch.zeros((m_nodes, ko_val), dtype=torch.int32, device=dev)
        opp_valid = torch.zeros((m_nodes, ko_val), dtype=torch.uint8, device=dev)
        opp_dist = torch.empty((m_nodes, ko_val), dtype=torch.float32, device=dev)
    else:
        opp_idx = torch.empty((1,), dtype=torch.int32, device=dev)
        opp_valid = torch.empty((1,), dtype=torch.uint8, device=dev)
        opp_dist = torch.empty((1,), dtype=torch.float32, device=dev)

    block_i = 4
    block_j = block_p
    _gehgn_neighbors_dense_kernel[(bsz, triton.cdiv(p_slots, block_i))](
        cloud_c,
        mask_u8,
        poses_c,
        any_valid,
        canon_xyz,
        flags,
        knn_idx,
        knn_dist,
        knn_valid,
        opp_idx,
        opp_valid,
        opp_dist,
        int(p_slots),
        float(gripper_depth),
        float(knn_cutoff),
        float(antipodal_cutoff),
        KNN_K=k_val,
        K_OPP=(ko_val if use_antipodal else 0),
        USE_ANTIPODAL=bool(use_antipodal),
        BLOCK_I=block_i,
        BLOCK_J=block_j,
        num_warps=1 if block_j <= 256 else 2,
    )

    normal = torch.empty((m_nodes, 3), dtype=torch.float32, device=dev)
    near = torch.empty((m_nodes,), dtype=torch.float32, device=dev)
    point = torch.zeros((m_nodes, 18), dtype=torch.float32, device=dev)
    relative = torch.zeros((m_nodes, 4, 6), dtype=torch.float32, device=dev)

    block_n = 128
    _gehgn_node_geom_dense_kernel[(triton.cdiv(m_nodes, block_n),)](
        cloud_c,
        canon_xyz,
        flags,
        poses_c,
        origin,
        view,
        knn_idx,
        knn_dist,
        normal,
        near,
        point,
        relative,
        m_nodes,
        int(p_slots),
        KNN_K=k_val,
        K_PCA=min(5, k_val),
        BLOCK_N=block_n,
        num_warps=4,
    )

    edge: Tensor | None = None
    if build_local_edges and k_val > 0:
        edge = torch.zeros((m_nodes, k_val, 10), dtype=torch.float32, device=dev)
        total_e = m_nodes * k_val
        block_e = 256
        _gehgn_edge_geom_dense_kernel[(triton.cdiv(total_e, block_e),)](
            cloud_c,
            canon_xyz,
            normal,
            flags,
            knn_idx,
            knn_valid,
            edge,
            total_e,
            KNN_K=k_val,
            BLOCK_E=block_e,
            num_warps=4,
        )

    anti_edge: Tensor | None = None
    if use_antipodal and ko_val > 0:
        anti_edge = torch.zeros((m_nodes, ko_val, 9), dtype=torch.float32, device=dev)
        total_ae = m_nodes * ko_val
        block_ae = 256
        _gehgn_antipodal_geom_dense_kernel[(triton.cdiv(total_ae, block_ae),)](
            canon_xyz,
            normal,
            poses_c,
            near,
            opp_idx,
            opp_valid,
            opp_dist,
            anti_edge,
            total_ae,
            int(p_slots),
            K_OPP=ko_val,
            BLOCK_E=block_ae,
            num_warps=4,
        )

    return {
        "flags": flags,
        "point": point,
        "edge": edge,
        "knn_idx": knn_idx,
        "knn_valid": knn_valid,
        "jaw": jaw,
        "relative": relative,
        "opp_idx": opp_idx if use_antipodal else None,
        "opp_valid": opp_valid if use_antipodal else None,
        "anti_edge": anti_edge,
    }


@torch.no_grad()
def gehgn_point_encoder_infer_cuda(
    point: Tensor,
    flags: Tensor,
    w0_t: Tensor,
    b0: Tensor,
    ln1_w: Tensor,
    ln1_b: Tensor,
    ln1_eps: float,
    w3_t: Tensor,
    b3: Tensor,
    ln4_w: Tensor,
    ln4_b: Tensor,
    ln4_eps: float,
    *,
    width: int,
    work_dtype: torch.dtype,
) -> Tensor:
    """Zero-autograd fused 2-kernel point encoder (`Linear18+LN+GELU` -> `LinearW+LN`)."""
    n_rows = int(point.shape[0])
    dev = point.device
    block_in = int(w0_t.shape[0])
    block_w = int(w0_t.shape[1])
    use_bf16 = work_dtype == torch.bfloat16

    h_pt = torch.empty((n_rows, width), dtype=work_dtype, device=dev)
    _linear_ln_gelu_infer_kernel[(triton.cdiv(n_rows, 32),)](
        point,
        flags,
        w0_t,
        b0,
        ln1_w,
        ln1_b,
        h_pt,
        n_rows,
        float(ln1_eps),
        D_IN=18,
        W=width,
        BLOCK_R=32,
        BLOCK_IN=block_in,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        MASK_BIT=1,
        num_warps=4,
        num_stages=2,
    )

    nodes = torch.empty((n_rows, width), dtype=work_dtype, device=dev)
    _linear_ln_infer_kernel[(triton.cdiv(n_rows, 64),)](
        h_pt,
        flags,
        w3_t,
        b3,
        ln4_w,
        ln4_b,
        nodes,
        n_rows,
        float(ln4_eps),
        W=width,
        BLOCK_R=64,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        MASK_BIT=1,
        num_warps=8 if use_bf16 else 4,
        num_stages=2,
    )
    return nodes


@torch.no_grad()
def gehgn_local_mp_infer_cuda(
    nodes: Tensor,
    edge: Tensor,
    knn_idx: Tensor,
    knn_valid: Tensor,
    flags: Tensor,
    *,
    ee0_w_t: Tensor,
    ee0_b: Tensor,
    ee1_w: Tensor,
    ee1_b: Tensor,
    ee1_eps: float,
    w_edge_stack_t: Tensor,
    b_edge_stack: Tensor,
    layer_packs: tuple[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float], ...],
    width: int,
    work_dtype: torch.dtype,
) -> Tensor:
    """Zero-sync pure-inference local edge encoder + L-layer message passing stack."""
    n_layers = len(layer_packs)
    if n_layers == 0:
        return nodes
    n_nodes = int(nodes.shape[0])
    k_deg = int(knn_idx.shape[1])
    n_edges = n_nodes * k_deg
    s_stride = n_layers + 1
    dev = nodes.device
    block_in = int(ee0_w_t.shape[0])
    block_w = int(ee0_w_t.shape[1])
    use_bf16 = work_dtype == torch.bfloat16

    edge_2d = edge.view(n_edges, 10)
    valid_1d = knn_valid.view(n_edges)

    h_edge = torch.empty((n_edges, width), dtype=work_dtype, device=dev)
    _linear_ln_gelu_infer_kernel[(triton.cdiv(n_edges, 32),)](
        edge_2d,
        valid_1d,
        ee0_w_t,
        ee0_b,
        ee1_w,
        ee1_b,
        h_edge,
        n_edges,
        float(ee1_eps),
        D_IN=10,
        W=width,
        BLOCK_R=32,
        BLOCK_IN=block_in,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        MASK_BIT=1,
        num_warps=4,
        num_stages=2,
    )

    all_e_planes = torch.empty((s_stride, n_edges, width), dtype=work_dtype, device=dev)
    _split_plane_edge_infer_kernel[(triton.cdiv(n_edges, 64),)](
        h_edge,
        valid_1d,
        w_edge_stack_t,
        b_edge_stack,
        all_e_planes,
        n_edges,
        W=width,
        S=s_stride,
        BLOCK_E=64,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        num_warps=4,
        num_stages=1,
    )

    snv_buf = torch.empty((n_nodes, 3 * width), dtype=work_dtype, device=dev)
    mm_buf = torch.empty((n_nodes, 2 * width), dtype=work_dtype, device=dev)
    next_buf = torch.empty((n_nodes, width), dtype=work_dtype, device=dev)
    dummy_miss = nodes.new_empty((1,))

    use_vec2d = k_deg <= 16
    k_pad = triton.next_power_of_2(max(2, k_deg)) if use_vec2d else k_deg
    e_plane0 = all_e_planes[0]
    cur = nodes
    nxt = next_buf

    for l_idx, (w_snv_t, b_val, w_upd_t, b_upd, ln_w, ln_b, ln_eps) in enumerate(layer_packs):
        _fused_snv_infer_kernel[(triton.cdiv(n_nodes, 64),)](
            cur,
            flags,
            w_snv_t,
            b_val,
            snv_buf,
            n_nodes,
            W=width,
            BLOCK_R=64,
            BLOCK_W=block_w,
            USE_BF16_DOT=use_bf16,
            HAS_MASK=True,
            MASK_BIT=1,
            num_warps=4,
            num_stages=1,
        )
        eb_plane = all_e_planes[l_idx + 1]
        keep_e0 = l_idx < (n_layers - 1)
        if use_vec2d:
            _aggr_2w_l2_infer_kernel[(n_nodes,)](
                snv_buf,
                e_plane0,
                eb_plane,
                knn_idx,
                knn_valid,
                flags,
                dummy_miss,
                mm_buf,
                W=width,
                K=k_deg,
                K_PAD=k_pad,
                BLOCK_W=block_w,
                HAS_NODE_MASK=True,
                MASK_BIT=1,
                HAS_MISSING=False,
                KEEP_E0=keep_e0,
                num_warps=1 if k_pad <= 8 else 2,
            )
        else:
            _aggr_2w_1d_infer_kernel[(n_nodes, 1)](
                snv_buf,
                e_plane0,
                eb_plane,
                knn_idx,
                knn_valid,
                flags,
                dummy_miss,
                mm_buf,
                W=width,
                K=k_deg,
                BLOCK_W=block_w,
                HAS_NODE_MASK=True,
                MASK_BIT=1,
                HAS_MISSING=False,
                KEEP_E0=keep_e0,
                num_warps=1,
            )
        _fused_upd_2w_ln_gelu_res_infer_kernel[(triton.cdiv(n_nodes, 64),)](
            cur,
            mm_buf,
            flags,
            w_upd_t,
            b_upd,
            ln_w,
            ln_b,
            nxt,
            float(ln_eps),
            n_nodes,
            W=width,
            BLOCK_R=64,
            BLOCK_W=block_w,
            USE_BF16_DOT=use_bf16,
            HAS_MASK=True,
            MASK_BIT=1,
            num_warps=4,
            num_stages=1,
        )
        cur, nxt = nxt, cur

    return cur


@torch.no_grad()
def gehgn_antipodal_infer_cuda(
    nodes: Tensor,
    anti_edge: Tensor,
    opp_idx: Tensor,
    opp_valid: Tensor,
    flags: Tensor,
    *,
    ee0_w_t: Tensor,
    ee0_b: Tensor,
    ee1_w: Tensor,
    ee1_b: Tensor,
    ee1_eps: float,
    w_edge_stack_t: Tensor,
    b_edge_stack: Tensor,
    w_snv_t: Tensor,
    b_val: Tensor,
    w_upd_t: Tensor,
    b_upd: Tensor,
    ln_w: Tensor,
    ln_b: Tensor,
    ln_eps: float,
    no_opp_token: Tensor,
    width: int,
    work_dtype: torch.dtype,
) -> Tensor:
    """Zero-sync pure-inference AntipodalCrossGraph updating inner nodes in-place (zero `nonzero()`!)."""
    n_nodes = int(nodes.shape[0])
    k_opp = int(opp_idx.shape[1])
    n_edges = n_nodes * k_opp
    dev = nodes.device
    block_in = int(ee0_w_t.shape[0])
    block_w = int(ee0_w_t.shape[1])
    use_bf16 = work_dtype == torch.bfloat16

    anti_2d = anti_edge.view(n_edges, 9)
    valid_1d = opp_valid.view(n_edges)

    h_edge = torch.empty((n_edges, width), dtype=work_dtype, device=dev)
    _linear_ln_gelu_infer_kernel[(triton.cdiv(n_edges, 32),)](
        anti_2d,
        valid_1d,
        ee0_w_t,
        ee0_b,
        ee1_w,
        ee1_b,
        h_edge,
        n_edges,
        float(ee1_eps),
        D_IN=9,
        W=width,
        BLOCK_R=32,
        BLOCK_IN=block_in,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        MASK_BIT=1,
        num_warps=4,
        num_stages=2,
    )

    all_e_planes = torch.empty((2, n_edges, width), dtype=work_dtype, device=dev)
    _split_plane_edge_infer_kernel[(triton.cdiv(n_edges, 64),)](
        h_edge,
        valid_1d,
        w_edge_stack_t,
        b_edge_stack,
        all_e_planes,
        n_edges,
        W=width,
        S=2,
        BLOCK_E=64,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        num_warps=4,
        num_stages=1,
    )

    # Only `inner` nodes (`flags & 2`) participate as sources, neighbors, or updated outputs.
    snv_buf = torch.empty((n_nodes, 3 * width), dtype=work_dtype, device=dev)
    mm_buf = torch.empty((n_nodes, 2 * width), dtype=work_dtype, device=dev)
    _fused_snv_infer_kernel[(triton.cdiv(n_nodes, 64),)](
        nodes,
        flags,
        w_snv_t,
        b_val,
        snv_buf,
        n_nodes,
        W=width,
        BLOCK_R=64,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        MASK_BIT=2,
        num_warps=4,
        num_stages=1,
    )

    k_pad = triton.next_power_of_2(max(2, k_opp))
    _aggr_2w_l2_infer_kernel[(n_nodes,)](
        snv_buf,
        all_e_planes[0],
        all_e_planes[1],
        opp_idx,
        opp_valid,
        flags,
        no_opp_token,
        mm_buf,
        W=width,
        K=k_opp,
        K_PAD=k_pad,
        BLOCK_W=block_w,
        HAS_NODE_MASK=True,
        MASK_BIT=2,
        HAS_MISSING=True,
        KEEP_E0=False,
        num_warps=1 if k_pad <= 8 else 2,
    )

    # Row-independent update: write in-place to `nodes` strictly where `flags & 2` (outer rows untouched!).
    _fused_upd_2w_ln_gelu_res_infer_kernel[(triton.cdiv(n_nodes, 64),)](
        nodes,
        mm_buf,
        flags,
        w_upd_t,
        b_upd,
        ln_w,
        ln_b,
        nodes,
        float(ln_eps),
        n_nodes,
        W=width,
        BLOCK_R=64,
        BLOCK_W=block_w,
        USE_BF16_DOT=use_bf16,
        HAS_MASK=True,
        MASK_BIT=2,
        num_warps=4,
        num_stages=1,
    )
    return nodes


@torch.no_grad()
def gehgn_jaw_readout_infer_cuda(
    nodes: Tensor,
    jaw: Tensor,
    relative: Tensor,
    flags: Tensor,
    *,
    p_slots: int,
    n_heads: int,
    head_dim: int,
    w_jaw_enc: Tensor,
    b_jaw_enc: Tensor | None,
    jaw_type_bias: Tensor,
    w_query: Tensor,
    w_kv: Tensor,
    w_rel: Tensor,
    b_rel: Tensor,
    w_attn_out: Tensor,
    pi_norm1_w: Tensor,
    pi_norm1_b: Tensor,
    pi_norm1_eps: float,
    pi_in_proj_w: Tensor,
    pi_in_proj_b: Tensor | None,
    pi_out_proj_w: Tensor,
    pi_out_proj_b: Tensor | None,
    pi_norm2_w: Tensor,
    pi_norm2_b: Tensor,
    pi_norm2_eps: float,
    pi_lin1_w: Tensor,
    pi_lin1_b: Tensor | None,
    pi_lin2_w: Tensor,
    pi_lin2_b: Tensor | None,
    ro_lin_w: Tensor,
    ro_lin_b: Tensor | None,
    ro_ln_w: Tensor,
    ro_ln_b: Tensor,
    ro_ln_eps: float,
    work_dtype: torch.dtype,
) -> Tensor:
    """Zero-sync pure-inference `_JawReadout` using pre-folded `w_rel`/`b_rel` & zero-autograd Triton kernels."""
    bsz = int(jaw.shape[0])
    width = n_heads * head_dim
    dev = nodes.device

    jaws = torch.nn.functional.linear(jaw.to(work_dtype), w_jaw_enc, b_jaw_enc) + jaw_type_bias
    query = torch.nn.functional.linear(jaws, w_query).view(bsz, 4, n_heads, head_dim)
    kv_nodes = torch.nn.functional.linear(nodes, w_kv).view(bsz * p_slots, 2, n_heads, head_dim)

    pooled = torch.empty((bsz, 4, n_heads, head_dim), dtype=work_dtype, device=dev)
    block_d = triton.next_power_of_2(max(16, int(head_dim)))
    block_t = 32 if block_d <= 32 else 16
    _jaw_dense_attn_fwd_kernel[(bsz, n_heads)](
        query,
        kv_nodes,
        relative,
        flags,
        w_rel,
        b_rel,
        pooled,
        float(head_dim) ** -0.5,
        int(p_slots),
        H=n_heads,
        D=head_dim,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=(1 if block_d <= 32 else 2),
    )

    jaws = jaws + torch.nn.functional.linear(pooled.view(bsz, 4, width), w_attn_out)

    # Direct fused 4-token TransformerEncoderLayer (no autograd.Function)
    n_tok = bsz * 4
    block_w_ln = triton.next_power_of_2(max(16, width))
    block_r_ln = 8 if block_w_ln <= 128 else 4
    dummy_stat = torch.empty((1,), dtype=torch.float32, device=dev)

    h1 = torch.empty_like(jaws)
    _layernorm_gelu_fwd_kernel[(triton.cdiv(n_tok, block_r_ln),)](
        jaws.view(n_tok, width),
        pi_norm1_w,
        pi_norm1_b,
        jaws.view(n_tok, width),
        h1.view(n_tok, width),
        dummy_stat,
        dummy_stat,
        n_tok,
        float(pi_norm1_eps),
        W=width,
        BLOCK_R=block_r_ln,
        BLOCK_W=block_w_ln,
        APPLY_GELU=False,
        HAS_RESIDUAL=False,
        SAVE_STATS=False,
        num_warps=4,
    )
    qkv = torch.nn.functional.linear(h1, pi_in_proj_w, pi_in_proj_b)
    attn_out = torch.empty((bsz, 4, width), dtype=work_dtype, device=dev)
    _attn4_bshd_fwd_kernel[(bsz * n_heads,)](
        qkv,
        attn_out,
        dummy_stat,
        bsz,
        H=n_heads,
        D=head_dim,
        BLOCK_D=block_d,
        SAVE_PROBS=False,
        num_warps=1 if block_d <= 32 else 2,
    )
    x = jaws + torch.nn.functional.linear(attn_out, pi_out_proj_w, pi_out_proj_b)

    h2 = torch.empty_like(x)
    _layernorm_gelu_fwd_kernel[(triton.cdiv(n_tok, block_r_ln),)](
        x.view(n_tok, width),
        pi_norm2_w,
        pi_norm2_b,
        x.view(n_tok, width),
        h2.view(n_tok, width),
        dummy_stat,
        dummy_stat,
        n_tok,
        float(pi_norm2_eps),
        W=width,
        BLOCK_R=block_r_ln,
        BLOCK_W=block_w_ln,
        APPLY_GELU=False,
        HAS_RESIDUAL=False,
        SAVE_STATS=False,
        num_warps=4,
    )
    ff = torch.nn.functional.linear(
        torch.nn.functional.gelu(torch.nn.functional.linear(h2, pi_lin1_w, pi_lin1_b)),
        pi_lin2_w,
        pi_lin2_b,
    )
    jaws_out = x + ff
    left, right, palm, center = jaws_out.unbind(1)
    jaw_cat = torch.cat((left + right, (left - right).abs(), left * right, palm, center), dim=-1)

    ro_pre = torch.nn.functional.linear(jaw_cat, ro_lin_w, ro_lin_b)
    hh = int(ro_pre.shape[-1])
    block_hh = triton.next_power_of_2(max(16, hh))
    block_r_hh = 8 if block_hh <= 128 else 4
    features = torch.empty_like(ro_pre)
    _layernorm_gelu_fwd_kernel[(triton.cdiv(bsz, block_r_hh),)](
        ro_pre,
        ro_ln_w,
        ro_ln_b,
        ro_pre,
        features,
        dummy_stat,
        dummy_stat,
        bsz,
        float(ro_ln_eps),
        W=hh,
        BLOCK_R=block_r_hh,
        BLOCK_W=block_hh,
        APPLY_GELU=True,
        HAS_RESIDUAL=False,
        SAVE_STATS=False,
        num_warps=4,
    )
    return features
