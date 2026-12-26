"""Portable hardware-aware runtime helpers (cpuset CPU count, cgroup/RAM probing, MP context, GPU chunking)."""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TRITON_DISABLE_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def is_triton_disabled_by_env() -> bool:
    """Return True iff `GENRE_DISABLE_TRITON` requests the pure-PyTorch fallback path."""
    raw = os.environ.get("GENRE_DISABLE_TRITON", "")
    return bool(raw and raw.strip().lower() in _TRITON_DISABLE_TRUTHY)


@dataclass(frozen=True)
class CudaDeviceCaps:
    """Runtime-probed CUDA device capabilities for portable SM75-SM120 heuristics."""

    total_memory: int
    multi_processor_count: int
    max_shared_memory_per_block: int
    major: int
    minor: int


_CUDA_CAPS_CACHE: dict[int, CudaDeviceCaps] = {}


def get_cuda_device_caps(device: Any) -> CudaDeviceCaps | None:
    """Query cached CUDA properties (`total_memory`, `SM count`, `opt-in shared memory`).

    Respects optional `GENRE_SIMULATED_VRAM_GB` (positive float) to allow testing
    low-VRAM fallback paths deterministically on high-VRAM GPUs.
    """
    import torch

    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = int(torch.cuda.current_device() if dev.index is None else dev.index)
    caps = _CUDA_CAPS_CACHE.get(idx)
    if caps is None:
        props = torch.cuda.get_device_properties(idx)
        smem = int(
            getattr(props, "shared_memory_per_block_optin", 0)
            or getattr(props, "max_shared_memory_per_block_optin", 0)
            or getattr(props, "shared_memory_per_block", 0)
            or 49_152
        )
        caps = CudaDeviceCaps(
            total_memory=int(props.total_memory),
            multi_processor_count=max(1, int(props.multi_processor_count)),
            max_shared_memory_per_block=smem,
            major=int(props.major),
            minor=int(props.minor),
        )
        _CUDA_CAPS_CACHE[idx] = caps

    sim_gb = os.environ.get("GENRE_SIMULATED_VRAM_GB", "").strip()
    if sim_gb:
        try:
            sim_bytes = max(1, int(float(sim_gb) * float(1024**3)))
            return CudaDeviceCaps(
                total_memory=min(caps.total_memory, sim_bytes),
                multi_processor_count=caps.multi_processor_count,
                max_shared_memory_per_block=caps.max_shared_memory_per_block,
                major=caps.major,
                minor=caps.minor,
            )
        except ValueError:
            pass
    return caps


def _next_pow2(v: int) -> int:
    n = max(1, int(v))
    return 1 << (n - 1).bit_length()


def choose_triton_gemm_tile(
    device: Any,
    block_m: int,
    c_in: int,
    c_out: int,
    *,
    elem_bytes: int = 2,
    max_block_n: int = 128,
    max_block_ci: int = 64,
) -> tuple[int, int, int, int]:
    """Deterministically choose shared-memory-safe `(BLOCK_N, BLOCK_CI, num_warps, num_stages)` for SM75-SM120."""
    caps = get_cuda_device_caps(device)
    max_smem = 49_152 if caps is None else caps.max_shared_memory_per_block
    # Reserve headroom for Triton compiler scratch / epilogue staging so SM75 (64KB) never hits OutOfResources.
    smem_budget = int(0.80 * max_smem)

    block_n = max(16, min(int(max_block_n), _next_pow2(c_out)))
    block_ci = max(16, min(int(max_block_ci), _next_pow2(c_in)))
    bm = max(16, int(block_m))

    def _stage_bytes(bn: int, bci: int) -> int:
        return (bm * bci + bci * bn) * int(elem_bytes)

    # Prefer num_stages=3 when >= 2 pipeline buffers fit comfortably; else 2; shrink BLOCK_CI/BLOCK_N if needed.
    while block_ci > 16 and _stage_bytes(block_n, block_ci) * 2 > smem_budget:
        block_ci //= 2
    while block_n > 32 and _stage_bytes(block_n, block_ci) * 2 > smem_budget:
        block_n //= 2

    st_bytes = _stage_bytes(block_n, block_ci)
    if st_bytes * 3 <= smem_budget and (caps is None or caps.major >= 8):
        num_stages = 3
    elif st_bytes * 2 <= smem_budget:
        num_stages = 2
    else:
        num_stages = 1

    num_warps = 4
    return block_n, block_ci, num_warps, num_stages


def choose_reduction_grid_blocks(
    device: Any,
    work_items: int,
    *,
    min_items_per_cta: int = 4,
    target_waves: int = 4,
    max_cap: int = 512,
    divisor: int = 1,
) -> int:
    """Scale persistent reduction CTA count as exact SM-wave multiples (portable across 40..188+ SMs)."""
    caps = get_cuda_device_caps(device)
    sm_cnt = 64 if caps is None else caps.multi_processor_count
    div = max(1, int(divisor))
    cap = max(1, int(max_cap))
    # Pick the largest exact wave multiple `w <= target_waves` such that `(w * sm_cnt) / div <= cap`
    # so high-SM GPUs (e.g. 170/188 SMs) never suffer a tiny tail wave from a power-of-2 cap like 512.
    max_waves = max(1, (cap * div) // max(1, sm_cnt))
    waves = min(max(1, int(target_waves)), max_waves)
    desired = max(min(64, cap), min(cap, (waves * sm_cnt + div - 1) // div))
    by_work = max(
        1, (int(work_items) + max(1, int(min_items_per_cta)) - 1) // max(1, int(min_items_per_cta))
    )
    return max(1, min(desired, by_work))


def choose_training_batch_and_ckpt(
    device: Any,
    n_cands: int,
    *,
    base_batch_size: int,
    est_bytes_per_cand: int,
    max_batch_size: int = 1024,
    min_direct_vram_gb: float = 16.0,
    allow_ckpt: bool = True,
) -> tuple[int, bool]:
    """Dynamically pick `(eff_bs, use_ckpt)` from GPU total memory without hardcoding GPU models.

    Guarantees:
      - On CPU: returns `(base_batch_size, False)`.
      - On `< min_direct_vram_gb` GPUs (e.g. T4 16GB/15GB or 12GB): enables `bn_exact_chunk_checkpoint`
        when `allow_ckpt=True` and `n_cands > base_batch_size`, using small chunks.
      - On `>= min_direct_vram_gb` GPUs: computes `safe_budget = min(0.48 * total_mem, 10 GiB)`.
        Scales `eff_bs` up to `max_batch_size` (typically full frame `1024`) while keeping estimated
        peak activations under `safe_budget`; if full frame exceeds `safe_budget`, chunks and enables
        checkpointing automatically.
    """
    n = max(1, int(n_cands))
    base_bs = max(1, int(base_batch_size))
    max_bs = max(base_bs, int(max_batch_size))
    caps = get_cuda_device_caps(device)
    if caps is None:
        return base_bs, False

    total_mem = caps.total_memory
    bpc = max(1, int(est_bytes_per_cand))
    safe_budget = min(int(0.48 * float(total_mem)), 10 * (1024**3))

    if total_mem < int(float(min_direct_vram_gb) * float(1024**3)):
        # Small-VRAM GPU: stay conservative with base chunks + checkpointing if multi-chunk.
        fit_small = max(base_bs, min(max_bs, int(safe_budget // bpc)))
        if allow_ckpt and n * bpc > safe_budget:
            eff = min(base_bs, fit_small) if base_bs * bpc > safe_budget else base_bs
            return max(1, eff), (n > eff)
        if allow_ckpt and n > base_bs and total_mem < int(14.5 * float(1024**3)):
            return base_bs, True
        return min(max_bs, fit_small), False

    # High-VRAM GPU (>= 16 GB): prefer direct single-pass full frame when peak fits safely.
    if n * bpc <= safe_budget:
        eff_bs = max(base_bs, min(max_bs, max(n, int(safe_budget // bpc))))
        return eff_bs, False

    # Oversized frame or heavy per-candidate footprint: chunk to fit safe_budget, checkpoint if multi-chunk.
    fit_bs = max(base_bs, min(max_bs, int(safe_budget // bpc)))
    # Round down to a clean power-of-two/multiple of 64 if > base_bs for consistent BN batch size
    if fit_bs >= 512:
        fit_bs = 512
    elif fit_bs >= 256:
        fit_bs = 256
    elif fit_bs >= 128:
        fit_bs = 128
    else:
        fit_bs = base_bs
    use_ckpt = bool(allow_ckpt and n > fit_bs)
    return fit_bs, use_ckpt


def effective_cpu_count() -> int:
    """Return usable logical CPUs respecting Linux container/Slurm `cpuset` affinity."""
    try:
        if hasattr(os, "sched_getaffinity"):
            n = len(os.sched_getaffinity(0))
            if n > 0:
                return int(n)
    except OSError:
        pass
    return max(1, int(os.cpu_count() or 4))


def _read_cgroup_available_gb() -> float | None:
    """Detect remaining container memory headroom under Linux cgroup v2 or v1, if constrained."""
    # cgroup v2
    cg2_max = Path("/sys/fs/cgroup/memory.max")
    cg2_cur = Path("/sys/fs/cgroup/memory.current")
    if cg2_max.is_file() and cg2_cur.is_file():
        try:
            raw_max = cg2_max.read_text(encoding="ascii").strip()
            if raw_max != "max":
                lim = int(raw_max)
                cur = int(cg2_cur.read_text(encoding="ascii").strip())
                if 0 < lim < (1 << 60):
                    return max(0.0, float(lim - cur) / float(1024**3))
        except (OSError, ValueError):
            pass

    # cgroup v1
    cg1_lim = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    cg1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if cg1_lim.is_file() and cg1_cur.is_file():
        try:
            lim = int(cg1_lim.read_text(encoding="ascii").strip())
            cur = int(cg1_cur.read_text(encoding="ascii").strip())
            if 0 < lim < (1 << 60):
                return max(0.0, float(lim - cur) / float(1024**3))
        except (OSError, ValueError):
            pass
    return None


def available_memory_gb() -> float:
    """Probe currently available RAM in GiB across Linux (`/proc/meminfo` + cgroups), macOS, and Windows."""
    host_avail_gb: float | None = None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        host_avail_gb = float(int(parts[1])) / float(1024**2)
                        break
        except (OSError, ValueError):
            pass

    if host_avail_gb is None and hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            if page_size > 0:
                for key, scale in (("SC_AVPHYS_PAGES", 1.0), ("SC_PHYS_PAGES", 0.5)):
                    try:
                        pages = int(os.sysconf(key))
                        if pages > 0:
                            host_avail_gb = (float(pages * page_size) * scale) / float(1024**3)
                            break
                    except (ValueError, OSError):
                        continue
        except (ValueError, OSError):
            pass

    if host_avail_gb is None:
        host_avail_gb = 4.0

    cg_avail = _read_cgroup_available_gb()
    if cg_avail is not None:
        return max(0.0, min(host_avail_gb, cg_avail))
    return max(0.0, host_avail_gb)


def _is_fork_safe() -> bool:
    """Return True only when the current process is single-threaded and CUDA is not initialized."""
    if threading.active_count() > 1:
        return False
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="ascii", errors="ignore").splitlines():
                if line.startswith("Threads:"):
                    parts = line.split()
                    if len(parts) >= 2 and int(parts[1]) > 1:
                        return False
                    break
        except (OSError, ValueError):
            pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        is_init = getattr(cuda_mod, "is_initialized", None)
        if callable(is_init):
            try:
                if bool(is_init()):
                    return False
            except Exception:
                pass
    return True


def seed_everything(seed: int) -> None:
    """Seed Python `random`, NumPy, and PyTorch (CPU + CUDA) RNGs for deterministic runs."""
    import numpy as np
    import torch

    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def resolve_mp_context(*, prefer_fork: bool = True) -> mp.context.BaseContext:
    """Select a safe cross-platform multiprocessing context (`fork` only when fork-safe, else `forkserver`/`spawn`)."""
    methods = mp.get_all_start_methods()
    if prefer_fork and sys.platform.startswith("linux") and "fork" in methods and _is_fork_safe():
        return mp.get_context("fork")
    if "forkserver" in methods:
        return mp.get_context("forkserver")
    return mp.get_context("spawn")


def parse_workers_arg(value: int | str | None) -> int | str:
    """Parse a CLI or YAML worker count accepting `'auto'` or an integer string/value."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        s = value.strip().lower()
        if s == "auto":
            return "auto"
        return int(s)
    return int(value)


def resolve_num_workers(
    requested: int | str | None,
    *,
    default_cap: int = 8,
    allow_zero: bool = True,
    cpu_fraction: float = 1.0,
) -> int:
    """Resolve worker count from `'auto'` or an explicit integer, safely bounded by `effective_cpu_count()`."""
    avail = effective_cpu_count()
    lo = 0 if allow_zero else 1
    if requested is None or (isinstance(requested, str) and requested.strip().lower() == "auto"):
        target = max(1, int(round(avail * float(cpu_fraction))))
        return max(lo, min(int(default_cap), avail, target))
    val = int(requested)
    return max(lo, min(val, avail))


def adaptive_chunk_size(
    m_pts: int,
    *,
    requested: int | None = None,
    max_pair_elements: int = 6_000_000,
    max_chunk: int = 256,
) -> int:
    """Compute a VRAM-safe candidate chunk size keeping temporary `(C, M, ...)` allocations under ~192 MB."""
    m = max(1, int(m_pts))
    mem_cap = max(1, int(max_pair_elements // m))
    if requested is None:
        return max(1, min(int(max_chunk), mem_cap))
    return max(1, min(int(requested), mem_cap))


def dataloader_worker_init_fn(worker_id: int) -> None:
    """Top-level picklable DataLoader worker initializer preventing thread oversubscription."""
    import torch

    _ = worker_id
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    torch.set_num_threads(1)
    try:
        import cv2

        cv2.setNumThreads(0)
        if hasattr(cv2, "ocl"):
            cv2.ocl.setUseOpenCL(False)
    except ImportError:
        pass
