"""Isolated GPU (Triton) and CPU (Numba) acceleration kernels with PyTorch fallbacks.

Top-level imports stay lightweight (zero CUDA initialization on import).
"""

from __future__ import annotations

from .runtime import (
    CudaDeviceCaps,
    adaptive_chunk_size,
    available_memory_gb,
    choose_reduction_grid_blocks,
    choose_training_batch_and_ckpt,
    choose_triton_gemm_tile,
    dataloader_worker_init_fn,
    effective_cpu_count,
    get_cuda_device_caps,
    is_triton_disabled_by_env,
    parse_workers_arg,
    resolve_mp_context,
    resolve_num_workers,
    seed_everything,
)

__all__ = [
    "CudaDeviceCaps",
    "adaptive_chunk_size",
    "available_memory_gb",
    "choose_reduction_grid_blocks",
    "choose_training_batch_and_ckpt",
    "choose_triton_gemm_tile",
    "dataloader_worker_init_fn",
    "effective_cpu_count",
    "get_cuda_device_caps",
    "is_triton_disabled_by_env",
    "parse_workers_arg",
    "resolve_mp_context",
    "resolve_num_workers",
    "seed_everything",
]
