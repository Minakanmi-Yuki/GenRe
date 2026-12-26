"""Synchronized multi-detector physical-frame dataset and shard bank for training."""

from __future__ import annotations

import shutil
import sys
import zipfile
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.pose import extract_pure_poses
from genre.core.registry import get_dataset
from genre.core.types import load_label_shard, load_scene_shard
from genre.datasets.obs import FrameObservation, load_frame_observation
from genre.datasets.shard_store import ShardStore
from genre.kernels.runtime import available_memory_gb, effective_cpu_count


@dataclass(frozen=True)
class PhysicalFrameKey:
    """Identifier of one calibrated physical observation."""

    scene_id: int
    frame_id: int


@dataclass
class FrameTrainingSample:
    """Synchronized multi-detector candidates and force-closure labels for one frame."""

    scene_id: int
    frame_id: int
    camera: str
    obs: FrameObservation
    poses_15d: np.ndarray  # float32[M, 15]
    mu_min: np.ndarray  # float32[M]
    collision: np.ndarray  # bool[M]
    empty: np.ndarray  # bool[M]
    object_id: np.ndarray  # int8[M]
    detector_id: np.ndarray  # int64[M]
    mu_exact: np.ndarray | None = None  # float32[M] | None
    dataset: str = "graspnet1b"


@dataclass
class SamplerConfig:
    """Configuration options for `SynchronizedScorerDataset`."""

    dataset: str = "graspnet1b"
    split: str = "train"
    candidates_per_frame: int | None = None
    max_candidates_per_detector: int | None = None
    sampling: str = "cyclic"  # "cyclic" | "stratified" | "uniform"
    tau_mu: float = 1.2
    c2_augment: bool = True
    preload_shards: str | bool = "auto"  # "auto" | "on" | "off" | bool
    max_preload_gb: float = 16.0
    precompute_obs: bool = True
    precompute_voxel_spec: tuple[float, float, str] | None = None
    release_raw_arrays: bool = True
    cache_scenes: int = 16
    seed: int = 42


@dataclass(frozen=True)
class _PreloadedDetScene:
    poses_15d: torch.Tensor
    offsets: torch.Tensor
    mu_min: torch.Tensor
    collision: torch.Tensor
    empty: torch.Tensor
    object_id: torch.Tensor
    mu_exact: torch.Tensor | None


@dataclass(frozen=True)
class _BankBuffers:
    poses: torch.Tensor
    offsets: torch.Tensor
    mu_min: torch.Tensor
    collision: torch.Tensor
    empty: torch.Tensor
    object_id: torch.Tensor
    mu_exact: torch.Tensor | None

    @property
    def total_bytes(self) -> int:
        tensors = (
            self.poses,
            self.offsets,
            self.mu_min,
            self.collision,
            self.empty,
            self.object_id,
            self.mu_exact,
        )
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def _validate_cartesian_shards(
    store: ShardStore,
    detectors: Sequence[str],
    camera: str,
    split: str,
    scenes: Sequence[int],
) -> list[tuple[str, int]]:
    """Verify every `(detector, scene_id)` pair has both candidate and label shards."""
    jobs: list[tuple[str, int]] = []
    missing: list[str] = []
    for det in detectors:
        for sid in scenes:
            sid_i = int(sid)
            has_c = store.has_candidates(det, camera, split, sid_i)
            has_l = store.has_labels(det, camera, sid_i, split=split)
            if has_c and has_l:
                jobs.append((det, sid_i))
                continue
            kinds = [k for ok, k in ((has_c, "candidates"), (has_l, "labels")) if not ok]
            missing.append(f"({det}, scene_{sid_i:04d}: missing {'+'.join(kinds)})")
    if missing:
        preview = ", ".join(missing[:10])
        suffix = f" ... (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"Missing {len(missing)} shard pair(s) for camera={camera!r}, "
            f"split={split!r}: {preview}{suffix}"
        )
    return jobs


def _probe_shard_entry(
    store: ShardStore,
    item: tuple[str, int],
    camera: str,
    split: str,
    expected_frames: int | None,
) -> tuple[tuple[str, int], int, int, bool]:
    det, sid = item
    c_path = store.candidate_path(det, camera, split, sid)
    l_path = store.label_path(det, camera, sid, split=split)
    with np.load(c_path, allow_pickle=False) as c_npz:
        offsets = c_npz["offsets"]
        if offsets.ndim != 1 or offsets.shape[0] < 2:
            raise ValueError(f"Invalid offsets shape {offsets.shape} in {c_path}")
        n_frames = int(offsets.shape[0]) - 1
        if expected_frames is not None and n_frames != expected_frames:
            raise ValueError(f"Expected {expected_frames} frames in {c_path}, got {n_frames}")
        m = int(offsets[-1])
    with np.load(l_path, allow_pickle=False) as l_npz:
        has_mu_exact = "mu_exact" in l_npz.files
    return item, n_frames, m, has_mu_exact


def _allocate_bank_buffers(
    plan: list[tuple[int, tuple[str, int], int, int, int | None, int | None]],
    n_frames: int,
    total_m: int,
    total_ex: int,
) -> _BankBuffers:
    n_entries = len(plan)
    return _BankBuffers(
        poses=torch.empty((total_m, 15), dtype=torch.float32).share_memory_(),
        offsets=torch.empty((n_entries, n_frames + 1), dtype=torch.int32).share_memory_(),
        mu_min=torch.empty((total_m,), dtype=torch.float32).share_memory_(),
        collision=torch.empty((total_m,), dtype=torch.bool).share_memory_(),
        empty=torch.empty((total_m,), dtype=torch.bool).share_memory_(),
        object_id=torch.empty((total_m,), dtype=torch.int8).share_memory_(),
        mu_exact=(
            torch.empty((total_ex,), dtype=torch.float32).share_memory_() if total_ex > 0 else None
        ),
    )


def _fill_bank_entry(
    bufs: _BankBuffers,
    store: ShardStore,
    camera: str,
    split: str,
    spec: tuple[int, tuple[str, int], int, int, int | None, int | None],
) -> None:
    row_idx, (det, sid), st, ed, ex_st, ex_ed = spec
    shard = load_scene_shard(store.candidate_path(det, camera, split, sid))
    labels = load_label_shard(store.label_path(det, camera, sid, split=split))
    m = ed - st
    if shard.num_grasps != m or labels.num_grasps != m:
        raise ValueError(
            f"Shard count mismatch for ({det}, scene_{sid:04d}): "
            f"probed={m}, candidates={shard.num_grasps}, labels={labels.num_grasps}"
        )
    if (ex_st is not None) != (labels.mu_exact is not None):
        raise ValueError(f"Inconsistent mu_exact presence for ({det}, scene_{sid:04d})")

    bufs.offsets[row_idx].copy_(torch.from_numpy(np.ascontiguousarray(shard.offsets, np.int32)))
    if m == 0:
        return
    bufs.poses[st:ed].copy_(
        torch.from_numpy(np.ascontiguousarray(extract_pure_poses(shard.grasps), np.float32))
    )
    bufs.mu_min[st:ed].copy_(torch.from_numpy(np.ascontiguousarray(labels.mu_min, np.float32)))
    bufs.collision[st:ed].copy_(torch.from_numpy(np.ascontiguousarray(labels.collision, bool)))
    bufs.empty[st:ed].copy_(torch.from_numpy(np.ascontiguousarray(labels.empty, bool)))
    bufs.object_id[st:ed].copy_(torch.from_numpy(np.ascontiguousarray(labels.object_id, np.int8)))
    if ex_st is not None and ex_ed is not None and bufs.mu_exact is not None:
        assert labels.mu_exact is not None
        bufs.mu_exact[ex_st:ex_ed].copy_(
            torch.from_numpy(np.ascontiguousarray(labels.mu_exact, np.float32))
        )


def _build_bank_plan(
    meta: list[tuple[tuple[str, int], int, int, bool]],
) -> tuple[list[tuple[int, tuple[str, int], int, int, int | None, int | None]], int, int, int]:
    n_frames = meta[0][1]
    total_m = 0
    total_ex = 0
    plan: list[tuple[int, tuple[str, int], int, int, int | None, int | None]] = []
    for row_idx, (key, cur_frames, m, has_ex) in enumerate(meta):
        if cur_frames != n_frames:
            raise ValueError(f"Mixed frame counts across shards: {cur_frames} != {n_frames}")
        st, ed = total_m, total_m + m
        total_m = ed
        if has_ex:
            ex_st, ex_ed = total_ex, total_ex + m
            total_ex = ex_ed
        else:
            ex_st, ex_ed = None, None
        plan.append((row_idx, key, st, ed, ex_st, ex_ed))
    return plan, n_frames, total_m, total_ex


class PreloadedShardBank:
    """Two-pass zero-2x-peak shared-memory bank of 15-D poses and L1 labels."""

    def __init__(
        self,
        store: ShardStore,
        detectors: Sequence[str],
        camera: str,
        split: str,
        scenes: Sequence[int],
        *,
        expected_frames: int | None = None,
        max_workers: int = 8,
    ) -> None:
        self._entries: dict[tuple[str, int], _PreloadedDetScene] = {}
        jobs = _validate_cartesian_shards(store, detectors, camera, split, scenes)
        if not jobs:
            self.total_bytes = 0
            return

        n_threads = max(1, min(int(max_workers), effective_cpu_count(), len(jobs)))
        if n_threads == 1:
            meta = [_probe_shard_entry(store, j, camera, split, expected_frames) for j in jobs]
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                meta = list(
                    ex.map(
                        lambda j: _probe_shard_entry(store, j, camera, split, expected_frames), jobs
                    )
                )

        plan, n_frames, total_m, total_ex = _build_bank_plan(meta)
        bufs = _allocate_bank_buffers(plan, n_frames, total_m, total_ex)

        if n_threads == 1:
            for spec in plan:
                _fill_bank_entry(bufs, store, camera, split, spec)
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                list(ex.map(lambda sp: _fill_bank_entry(bufs, store, camera, split, sp), plan))

        for row_idx, key, st, ed, ex_st, ex_ed in plan:
            if ex_st is not None and ex_ed is not None:
                mu_ex_view: torch.Tensor | None = (
                    bufs.mu_exact[ex_st:ex_ed]
                    if (bufs.mu_exact is not None and ex_ed > ex_st)
                    else torch.empty((0,), dtype=torch.float32).share_memory_()
                )
            else:
                mu_ex_view = None
            self._entries[key] = _PreloadedDetScene(
                poses_15d=bufs.poses[st:ed],
                offsets=bufs.offsets[row_idx],
                mu_min=bufs.mu_min[st:ed],
                collision=bufs.collision[st:ed],
                empty=bufs.empty[st:ed],
                object_id=bufs.object_id[st:ed],
                mu_exact=mu_ex_view,
            )
        self.total_bytes = bufs.total_bytes

    def has(self, detector: str, scene_id: int) -> bool:
        """Return True iff `(detector, scene_id)` is resident in the bank."""
        return (detector, int(scene_id)) in self._entries

    def get_frame(
        self, detector: str, scene_id: int, frame_id: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Return zero-copy numpy views for one frame's poses and labels."""
        e = self._entries[(detector, int(scene_id))]
        st = int(e.offsets[frame_id].item())
        ed = int(e.offsets[frame_id + 1].item())
        return (
            e.poses_15d[st:ed].numpy(),
            e.mu_min[st:ed].numpy(),
            e.collision[st:ed].numpy(),
            e.empty[st:ed].numpy(),
            e.object_id[st:ed].numpy(),
            None if e.mu_exact is None else e.mu_exact[st:ed].numpy(),
        )


def _exact_uncompressed_bytes(
    store: ShardStore,
    detectors: Sequence[str],
    camera: str,
    split: str,
    scenes: Sequence[int],
) -> int:
    total = 0
    for det in detectors:
        for sid in scenes:
            for path in (
                store.candidate_path(det, camera, split, int(sid)),
                store.label_path(det, camera, int(sid), split=split),
            ):
                with zipfile.ZipFile(path, mode="r") as zf:
                    total += sum(info.file_size for info in zf.infolist())
    return total


def _build_interleaved_cycle_order(
    active_dets: list[tuple[int, int]],
    m: int,
    rng: np.random.Generator,
    prev_tail: np.ndarray | None,
) -> np.ndarray:
    global_parts: list[np.ndarray] = []
    key_parts: list[np.ndarray] = []
    for off_d, n_d in active_dets:
        global_parts.append(off_d + rng.permutation(n_d))
        key_parts.append((np.arange(n_d, dtype=np.float64) + rng.random(n_d)) / float(n_d))
    order = np.concatenate(global_parts, axis=0)[
        np.argsort(np.concatenate(key_parts, axis=0), kind="mergesort")
    ]
    if prev_tail is not None and len(prev_tail) > 0:
        tail_mask = np.zeros(m, dtype=bool)
        tail_mask[prev_tail] = True
        in_tail = tail_mask[order]
        order = np.concatenate([order[~in_tail], order[in_tail]], axis=0)
    return order


def _cyclic_interleaved_frame_slice(
    det_lengths: Sequence[int],
    budget: int,
    epoch: int,
    base_seed: int,
) -> np.ndarray:
    """Return `budget` unique indices from a detector-interleaved cyclic ring stream."""
    b, e = int(budget), int(epoch)
    if b < 1 or e < 0:
        raise ValueError(f"Expected budget >= 1 and epoch >= 0, got budget={b}, epoch={e}")
    lengths = [int(n) for n in det_lengths]
    if any(n < 0 for n in lengths):
        raise ValueError(f"det_lengths must be non-negative, got {lengths}")
    m = sum(lengths)
    if m <= b:
        return np.arange(m, dtype=np.int64)

    win_start = e * b
    c_start = win_start // m
    c_end = (win_start + b - 1) // m
    active_dets: list[tuple[int, int]] = []
    off = 0
    for n_d in lengths:
        if n_d > 0:
            active_dets.append((off, n_d))
            off += n_d

    prev_tail: np.ndarray | None = None
    needed: dict[int, np.ndarray] = {}
    for c in range(c_end + 1):
        rng_c = np.random.default_rng(int(base_seed) + c * 999_983)
        order = _build_interleaved_cycle_order(active_dets, m, rng_c, prev_tail)
        if c >= c_start:
            needed[c] = order
        rem = ((c + 1) * m) % b
        prev_tail = order[m - rem :] if rem > 0 else None

    local_start = win_start - c_start * m
    if c_start == c_end:
        return np.ascontiguousarray(needed[c_start][local_start : local_start + b], np.int64)
    head = needed[c_start][local_start:]
    tail = needed[c_end][: b - len(head)]
    return np.ascontiguousarray(np.concatenate([head, tail], axis=0), np.int64)


def _unified_capped_cyclic_slice(
    det_lengths: Sequence[int],
    max_per_det: int,
    budget: int,
    epoch: int,
    base_seed: int,
) -> np.ndarray:
    """Draw up to `budget` unique indices from one pooled cyclic ring honoring `max_per_det`."""
    lengths = [int(n) for n in det_lengths]
    cap = int(max_per_det)
    b = int(budget)
    m = sum(lengths)
    target = min(b, sum(min(n, cap) for n in lengths))
    if target <= 0:
        return np.zeros((0,), dtype=np.int64)

    active_dets: list[tuple[int, int]] = []
    det_of_idx = np.empty((m,), dtype=np.int64)
    off = 0
    for d_idx, n_d in enumerate(lengths):
        if n_d > 0:
            active_dets.append((off, n_d))
            det_of_idx[off : off + n_d] = d_idx
            off += n_d
    if len(active_dets) == 1:
        return _cyclic_interleaved_frame_slice([m], target, epoch, base_seed)

    win_start = int(epoch) * b
    c_start = win_start // m
    prev_tail: np.ndarray | None = None
    order_start: np.ndarray | None = None
    for c in range(c_start + 1):
        rng_c = np.random.default_rng(int(base_seed) + c * 999_983)
        order = _build_interleaved_cycle_order(active_dets, m, rng_c, prev_tail)
        if c == c_start:
            order_start = order
        rem = ((c + 1) * m) % b
        prev_tail = order[m - rem :] if rem > 0 else None
    assert order_start is not None

    counts = np.zeros((len(lengths),), dtype=np.int64)
    taken = np.zeros((m,), dtype=bool)
    picked: list[int] = []
    cursor = win_start - c_start * m
    cur_cycle = c_start
    cur_order = order_start
    while len(picked) < target:
        if cursor >= m:
            cur_cycle += 1
            rng_c = np.random.default_rng(int(base_seed) + cur_cycle * 999_983)
            cur_order = _build_interleaved_cycle_order(active_dets, m, rng_c, prev_tail)
            rem = ((cur_cycle + 1) * m) % b
            prev_tail = cur_order[m - rem :] if rem > 0 else None
            cursor = 0
        idx = int(cur_order[cursor])
        cursor += 1
        d_idx = int(det_of_idx[idx])
        if not taken[idx] and counts[d_idx] < cap:
            taken[idx] = True
            counts[d_idx] += 1
            picked.append(idx)
    return np.asarray(picked, dtype=np.int64)


def _subsample_candidates(
    n: int,
    budget: int,
    *,
    mu_ref: np.ndarray,
    collision: np.ndarray,
    empty: np.ndarray,
    sampling: str,
    tau_mu: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select `budget < n` candidate indices via uniform or 40/30/30 stratified quotas."""
    mode = sampling.strip().lower()
    if mode == "uniform":
        return np.sort(rng.choice(n, size=budget, replace=False))
    if mode != "stratified":
        raise ValueError(f"Unknown sampling mode {sampling!r}; expected 'stratified' or 'uniform'.")

    bad = collision | empty
    pos = (~bad) & (mu_ref >= 0.0) & (mu_ref <= float(tau_mu) + 1e-6)
    slip = (~bad) & (~pos)
    q_pos = round(0.40 * budget)
    q_slip = round(0.30 * budget)
    q_bad = max(0, budget - q_pos - q_slip)

    chosen_parts: list[np.ndarray] = []
    taken = np.zeros(n, dtype=bool)
    for pool, quota in (
        (np.flatnonzero(pos), q_pos),
        (np.flatnonzero(slip), q_slip),
        (np.flatnonzero(bad), q_bad),
    ):
        if quota <= 0 or len(pool) == 0:
            continue
        sel = pool if len(pool) <= quota else rng.choice(pool, size=quota, replace=False)
        chosen_parts.append(sel)
        taken[sel] = True

    chosen = np.concatenate(chosen_parts, axis=0) if chosen_parts else np.zeros((0,), np.int64)
    rem_needed = budget - len(chosen)
    if rem_needed > 0:
        leftover = np.flatnonzero(~taken)
        extra = (
            leftover
            if len(leftover) <= rem_needed
            else rng.choice(leftover, size=rem_needed, replace=False)
        )
        chosen = np.concatenate([chosen, extra], axis=0)
    return np.sort(chosen[:budget])


class SceneWindowBatchSampler(Sampler[list[int]]):
    """Scene-locality-preserving stochastic batch sampler maximizing LRU cache hits."""

    def __init__(
        self,
        keys: Sequence[PhysicalFrameKey],
        *,
        batch_size: int = 4,
        window_scenes: int = 12,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.window_scenes = max(1, int(window_scenes))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

        scene_to_indices: dict[int, list[int]] = {}
        for idx, k in enumerate(keys):
            scene_to_indices.setdefault(int(k.scene_id), []).append(idx)
        self._scene_ids = sorted(scene_to_indices.keys())
        self._scene_to_indices = scene_to_indices
        self._num_samples = len(keys)

    def set_epoch(self, epoch: int) -> None:
        """Set deterministic permutation seed for the upcoming epoch."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return self._num_samples // self.batch_size
        return (self._num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self._epoch * 7919)
        self._epoch += 1
        scene_order = list(rng.permutation(self._scene_ids))
        cursor = 0
        active: dict[int, list[int]] = {}

        def _refill() -> None:
            nonlocal cursor
            while len(active) < self.window_scenes and cursor < len(scene_order):
                sid = int(scene_order[cursor])
                cursor += 1
                perm = list(rng.permutation(self._scene_to_indices[sid]))
                if perm:
                    active[sid] = perm

        _refill()
        flat_order: list[int] = []
        while active:
            sids = list(active.keys())
            weights = np.array([len(active[s]) for s in sids], dtype=np.float64)
            chosen_sid = int(rng.choice(sids, p=weights / weights.sum()))
            flat_order.append(int(active[chosen_sid].pop()))
            if not active[chosen_sid]:
                del active[chosen_sid]
                _refill()

        for st in range(0, len(flat_order), self.batch_size):
            batch = flat_order[st : st + self.batch_size]
            if len(batch) == self.batch_size or (batch and not self.drop_last):
                yield batch


def _effective_preload_limit_gb(max_preload_gb: float) -> float:
    limit_gb = min(float(max_preload_gb), 0.50 * available_memory_gb())
    if sys.platform.startswith("linux") and Path("/dev/shm").exists():
        shm_free_gb = shutil.disk_usage("/dev/shm").free / float(1024**3)
        limit_gb = min(limit_gb, 0.75 * shm_free_gb)
    return limit_gb


def _resolve_preload_mode(preload_shards: str | bool) -> str:
    if isinstance(preload_shards, bool):
        return "on" if preload_shards else "off"
    mode = str(preload_shards).strip().lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError(
            f"Expected preload_shards in ('auto', 'on', 'off', bool), got {preload_shards!r}"
        )
    return mode


def _select_indices(
    det_lengths: Sequence[int],
    budget: int,
    labels: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    cfg: SamplerConfig,
    cur_epoch: int,
    seed: int,
    rng: np.random.Generator,
) -> np.ndarray:
    mode = cfg.sampling.strip().lower()
    if mode == "cyclic":
        return _cyclic_interleaved_frame_slice(det_lengths, budget, cur_epoch, seed)
    mu_ref, collision, empty = labels
    return _subsample_candidates(
        sum(det_lengths),
        budget,
        mu_ref=mu_ref,
        collision=collision,
        empty=empty,
        sampling=mode,
        tau_mu=cfg.tau_mu,
        rng=rng,
    )


def _apply_c2_augment(poses_15d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    flip = rng.random(len(poses_15d)) < 0.5
    if np.any(flip):
        poses_15d = poses_15d.copy()
        poses_15d[np.ix_(flip, (4, 5, 7, 8, 10, 11))] *= -1.0
    return poses_15d


def _validate_sampler_config(cfg: SamplerConfig) -> None:
    if cfg.candidates_per_frame is not None and int(cfg.candidates_per_frame) < 1:
        raise ValueError(f"candidates_per_frame must be >= 1, got {cfg.candidates_per_frame}")
    if cfg.max_candidates_per_detector is not None and int(cfg.max_candidates_per_detector) < 1:
        raise ValueError(
            f"max_candidates_per_detector must be >= 1, got {cfg.max_candidates_per_detector}"
        )
    if cfg.sampling.strip().lower() not in ("cyclic", "stratified", "uniform"):
        raise ValueError(
            f"Unknown sampling mode {cfg.sampling!r}; expected 'cyclic'|'stratified'|'uniform'."
        )


def _slice_pooled(
    pooled: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
    ],
    sel: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
]:
    poses, mu_min, col, emp, obj, det, mu_ex = pooled
    return (
        poses[sel],
        mu_min[sel],
        col[sel],
        emp[sel],
        obj[sel],
        det[sel],
        None if mu_ex is None else mu_ex[sel],
    )


def _select_pooled_cyclic(
    det_lengths: list[int],
    max_per_det: int,
    budget: int,
    cur_epoch: int,
    frame_seed: int,
) -> np.ndarray:
    if sum(min(n_i, max_per_det) for n_i in det_lengths) > budget:
        return _unified_capped_cyclic_slice(det_lengths, max_per_det, budget, cur_epoch, frame_seed)
    sel_parts: list[np.ndarray] = []
    offset = 0
    for det_idx, n_i in enumerate(det_lengths):
        local = (
            _cyclic_interleaved_frame_slice(
                [n_i], max_per_det, cur_epoch, frame_seed + det_idx * 10_007
            )
            if n_i > max_per_det
            else np.arange(n_i, dtype=np.int64)
        )
        sel_parts.append(offset + local)
        offset += n_i
    return np.concatenate(sel_parts, axis=0)


def _slice_tuple(
    arrs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
    sel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    p, mu, col, emp, obj, mu_ex = arrs
    return p[sel], mu[sel], col[sel], emp[sel], obj[sel], (None if mu_ex is None else mu_ex[sel])


class SynchronizedScorerDataset(Dataset[FrameTrainingSample]):
    """Physical-frame synchronized multi-detector training dataset."""

    def __init__(
        self,
        detectors: Sequence[str],
        camera: str,
        *,
        scenes: Sequence[int] | None = None,
        frames: Sequence[int] | None = None,
        config: SamplerConfig | None = None,
        paths: AssetPaths | None = None,
        detector_id_map: dict[str, int] | None = None,
    ) -> None:
        self.cfg = config or SamplerConfig()
        _validate_sampler_config(self.cfg)
        self.detectors = [d.strip().lower() for d in detectors if str(d).strip()]
        if not self.detectors:
            raise ValueError("SynchronizedScorerDataset requires at least one detector.")
        self._detector_gids = [
            int(detector_id_map[d]) if detector_id_map is not None else idx
            for idx, d in enumerate(self.detectors)
        ]
        self.dataset_name = self.cfg.dataset.strip().lower()
        self.camera = normalize_camera(camera)
        self.split = self.cfg.split
        self.paths = paths or load_paths()
        backend = get_dataset(self.dataset_name, paths=self.paths)
        self._backend = backend
        self.frames_per_scene = backend.spec.frames_per_scene
        self.store = ShardStore(
            self.paths,
            dataset=self.dataset_name,
            cache_scenes=max(int(self.cfg.cache_scenes), len(self.detectors) * 2),
        )
        self.sampling = self.cfg.sampling.strip().lower()
        self._epoch_tensor = torch.zeros(1, dtype=torch.int64).share_memory_()
        self._poses_cache: dict[Any, Any] = {}
        self._meta_cache: dict[Any, Any] = {}

        target_scenes = [
            int(s) for s in (backend.scene_ids(self.split) if scenes is None else scenes)
        ]
        _validate_cartesian_shards(
            self.store, self.detectors, self.camera, self.split, target_scenes
        )
        self.scenes = target_scenes
        frame_ids = (
            list(range(self.frames_per_scene)) if frames is None else [int(f) for f in frames]
        )
        self.keys = [
            PhysicalFrameKey(scene_id=sid, frame_id=fid) for sid in self.scenes for fid in frame_ids
        ]
        self.effective_preload_limit_gb = _effective_preload_limit_gb(self.cfg.max_preload_gb)
        self.bank = self._maybe_preload()

    def _maybe_preload(self) -> PreloadedShardBank | None:
        mode = _resolve_preload_mode(self.cfg.preload_shards)
        if not self.scenes or mode == "off":
            return None
        uncompressed_bytes = _exact_uncompressed_bytes(
            self.store, self.detectors, self.camera, self.split, self.scenes
        )
        est_ram_gb = uncompressed_bytes / float(1024**3)
        if mode == "on" or est_ram_gb <= self.effective_preload_limit_gb:
            return PreloadedShardBank(
                self.store,
                self.detectors,
                self.camera,
                self.split,
                self.scenes,
                expected_frames=self.frames_per_scene,
            )
        return None

    @property
    def is_preloaded(self) -> bool:
        return self.bank is not None

    @property
    def bank_total_bytes(self) -> int:
        return 0 if self.bank is None else int(self.bank.total_bytes)

    def set_epoch(self, epoch: int) -> None:
        """Advance shared-memory epoch counter across DataLoader workers."""
        self._epoch_tensor[0] = int(epoch)

    def __len__(self) -> int:
        return len(self.keys)

    def _load_obs(self, key: PhysicalFrameKey) -> FrameObservation:
        vox_spec = self.cfg.precompute_voxel_spec
        vox_only = vox_spec is not None and vox_spec[0] > 0.0
        need_seg = (not vox_only) or (vox_spec is not None and vox_spec[1] > 0.0)
        if self.dataset_name in ("graspnet1b", "graspclutter6d"):
            obs = load_frame_observation(
                key.scene_id,
                key.frame_id,
                self.camera,
                dataset=self.dataset_name,
                paths=self.paths,
                scene_poses_cache=self._poses_cache,
                scene_meta_cache=self._meta_cache,
                load_seg=need_seg,
            )
        else:
            obs = self._backend.load_frame_observation(
                key.scene_id,
                key.frame_id,
                self.camera,
                scene_poses_cache=self._poses_cache,
            )
        if vox_only and vox_spec is not None:
            obs.precompute_voxels(
                voxel_size=float(vox_spec[0]),
                workspace_margin=float(vox_spec[1]),
                mode=str(vox_spec[2]),
                release_raw_arrays=self.cfg.release_raw_arrays,
            )
        elif self.cfg.precompute_obs:
            obs.precompute(release_raw_arrays=self.cfg.release_raw_arrays)
        return obs

    def _load_det_frame(
        self, det: str, key: PhysicalFrameKey
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        if self.bank is not None:
            return self.bank.get_frame(det, key.scene_id, key.frame_id)
        grasps, labels = self.store.load_frame(
            det, self.camera, self.split, key.scene_id, key.frame_id, with_labels=True
        )
        return (
            extract_pure_poses(grasps),
            labels.mu_min,
            labels.collision,
            labels.empty,
            labels.object_id,
            labels.mu_exact,
        )

    def _pool_frame_detectors(
        self, key: PhysicalFrameKey, cur_epoch: int, frame_seed: int, rng: np.random.Generator
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
    ]:
        parts: list[list[Any]] = [[] for _ in range(7)]
        max_per_det = self.cfg.max_candidates_per_detector
        budget = self.cfg.candidates_per_frame
        unified_cyclic = (
            self.sampling == "cyclic" and max_per_det is not None and budget is not None
        )
        for det_idx, det in enumerate(self.detectors):
            arrs = self._load_det_frame(det, key)
            n = len(arrs[0])
            if n == 0:
                continue
            if not unified_cyclic and max_per_det is not None and n > max_per_det:
                mu_ref = arrs[5] if arrs[5] is not None else arrs[1]
                sel = _select_indices(
                    [n],
                    max_per_det,
                    (mu_ref, arrs[2], arrs[3]),
                    cfg=self.cfg,
                    cur_epoch=cur_epoch,
                    seed=frame_seed + det_idx * 10_007,
                    rng=rng,
                )
                arrs = _slice_tuple(arrs, sel)
            for col_i, arr in enumerate(arrs):
                parts[col_i].append(arr)
            parts[6].append(np.full((len(arrs[0]),), self._detector_gids[det_idx], dtype=np.int64))

        if not parts[0]:
            return (
                np.zeros((0, 15), np.float32),
                np.zeros((0,), np.float32),
                np.zeros((0,), bool),
                np.zeros((0,), bool),
                np.zeros((0,), np.int8),
                np.zeros((0,), np.int64),
                np.zeros((0,), np.float32),
            )

        has_ex = [x is not None for x in parts[5]]
        if any(has_ex) and not all(has_ex):
            raise ValueError(
                f"Inconsistent `mu_exact` availability on scene={key.scene_id}, "
                f"frame={key.frame_id}."
            )
        det_lengths = [len(p) for p in parts[0]]
        pooled = (
            np.ascontiguousarray(np.concatenate(parts[0], axis=0), np.float32),
            np.ascontiguousarray(np.concatenate(parts[1], axis=0), np.float32),
            np.ascontiguousarray(np.concatenate(parts[2], axis=0), bool),
            np.ascontiguousarray(np.concatenate(parts[3], axis=0), bool),
            np.ascontiguousarray(np.concatenate(parts[4], axis=0), np.int8),
            np.ascontiguousarray(np.concatenate(parts[6], axis=0), np.int64),
            np.ascontiguousarray(np.concatenate(parts[5], axis=0), np.float32)
            if all(has_ex)
            else None,
        )
        if unified_cyclic and max_per_det is not None and budget is not None:
            sel_f = _select_pooled_cyclic(det_lengths, max_per_det, budget, cur_epoch, frame_seed)
            return _slice_pooled(pooled, sel_f)
        if budget is not None and len(pooled[0]) > budget:
            mu_ref_p = pooled[6] if pooled[6] is not None else pooled[1]
            sel_f = _select_indices(
                det_lengths,
                budget,
                (mu_ref_p, pooled[2], pooled[3]),
                cfg=self.cfg,
                cur_epoch=cur_epoch,
                seed=frame_seed,
                rng=rng,
            )
            return _slice_pooled(pooled, sel_f)
        return pooled

    def __getitem__(self, index: int) -> FrameTrainingSample:
        key = self.keys[index]
        obs = self._load_obs(key)
        cur_epoch = int(self._epoch_tensor[0].item())
        frame_seed = int(self.cfg.seed) + key.scene_id * 1009 + key.frame_id * 37
        rng = np.random.default_rng(frame_seed + cur_epoch * 1_000_003)

        poses_15d, mu_min, collision, empty, object_id, detector_id, mu_exact = (
            self._pool_frame_detectors(key, cur_epoch, frame_seed, rng)
        )
        if len(poses_15d) > 1:
            perm = rng.permutation(len(poses_15d))
            poses_15d = np.ascontiguousarray(poses_15d[perm], np.float32)
            mu_min = np.ascontiguousarray(mu_min[perm], np.float32)
            collision = np.ascontiguousarray(collision[perm], bool)
            empty = np.ascontiguousarray(empty[perm], bool)
            object_id = np.ascontiguousarray(object_id[perm], np.int8)
            detector_id = np.ascontiguousarray(detector_id[perm], np.int64)
            mu_exact = (
                None if mu_exact is None else np.ascontiguousarray(mu_exact[perm], np.float32)
            )
        if self.cfg.c2_augment and len(poses_15d) > 0:
            poses_15d = _apply_c2_augment(poses_15d, rng)

        return FrameTrainingSample(
            scene_id=key.scene_id,
            frame_id=key.frame_id,
            camera=self.camera,
            obs=obs,
            poses_15d=poses_15d,
            mu_min=mu_min,
            collision=collision,
            empty=empty,
            object_id=object_id,
            detector_id=detector_id,
            mu_exact=mu_exact,
            dataset=self.dataset_name,
        )


class MultiSourceScorerDataset(Dataset[FrameTrainingSample]):
    """Concatenated multi-dataset / multi-camera training dataset with unified epoch control."""

    def __init__(
        self,
        datasets: Sequence[SynchronizedScorerDataset],
        weights: Sequence[float] | None = None,
    ) -> None:
        if not datasets:
            raise ValueError("MultiSourceScorerDataset requires at least one sub-dataset.")
        self.datasets = list(datasets)
        if weights is None:
            self.weights = [1.0] * len(self.datasets)
        else:
            if len(weights) != len(self.datasets):
                raise ValueError("MultiSourceScorerDataset weights must match datasets length.")
            self.weights = [float(w) for w in weights]
            if any(w <= 0.0 or not np.isfinite(w) for w in self.weights):
                raise ValueError(f"Invalid multi-source weights: {self.weights}")

        self.source_ranges: list[tuple[int, int]] = []
        self._ends: list[int] = []
        offset = 0
        for ds in self.datasets:
            n = len(ds)
            self.source_ranges.append((offset, offset + n))
            offset += n
            self._ends.append(offset)
        self._total_len = offset

        union_dets: list[str] = []
        seen_dets: set[str] = set()
        for ds in self.datasets:
            for d in ds.detectors:
                if d not in seen_dets:
                    seen_dets.add(d)
                    union_dets.append(d)
        self.detectors = union_dets
        self.scenes = [
            (ds.dataset_name, ds.camera, sid) for ds in self.datasets for sid in ds.scenes
        ]
        self.bank = None

    @property
    def is_preloaded(self) -> bool:
        return all(ds.is_preloaded for ds in self.datasets)

    @property
    def bank_total_bytes(self) -> int:
        return sum(ds.bank_total_bytes for ds in self.datasets)

    def set_epoch(self, epoch: int) -> None:
        for ds in self.datasets:
            ds.set_epoch(epoch)

    def __len__(self) -> int:
        return self._total_len

    def __getitem__(self, index: int) -> FrameTrainingSample:
        idx = int(index)
        if idx < 0:
            idx += self._total_len
        if not (0 <= idx < self._total_len):
            raise IndexError(f"MultiSourceScorerDataset index {index} out of range.")
        src_idx = bisect_right(self._ends, idx)
        start, _ = self.source_ranges[src_idx]
        return self.datasets[src_idx][idx - start]


def _allocate_source_quotas(total: int, weights: Sequence[float]) -> list[int]:
    if total <= 0:
        return [0] * len(weights)
    scale = max(float(w) for w in weights)
    scaled = [float(w) / scale for w in weights]
    w_sum = float(sum(scaled))
    raw = [total * (sw / w_sum) for sw in scaled]
    quotas = [int(np.floor(x)) for x in raw]
    rem = total - sum(quotas)
    if rem > 0:
        order = sorted(range(len(weights)), key=lambda i: (-(raw[i] - quotas[i]), i))
        for i in order[:rem]:
            quotas[i] += 1
    return quotas


def _source_cyclic_indices(
    start: int,
    length: int,
    quota: int,
    epoch: int,
    source_seed: int,
) -> list[int]:
    if length <= 0 or quota <= 0:
        return []
    win_start = epoch * quota
    c_start = win_start // length
    c_end = (win_start + quota - 1) // length
    out: list[int] = []
    for c in range(c_start, c_end + 1):
        rng_c = np.random.default_rng(source_seed + c * 999_983)
        perm = rng_c.permutation(length)
        lo = max(0, win_start - c * length)
        hi = min(length, win_start + quota - c * length)
        out.extend((start + int(x)) for x in perm[lo:hi])
    return out


class WeightedMultiSourceBatchSampler(Sampler[list[int]]):
    """Exact-quota weighted multi-source sampler using deterministic cyclic shuffled rings."""

    def __init__(
        self,
        source_ranges: Sequence[tuple[int, int]],
        source_weights: Sequence[float],
        *,
        batch_size: int = 2,
        epoch_frames: int | None = None,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if len(source_ranges) != len(source_weights) or not source_ranges:
            raise ValueError("source_ranges and source_weights must be non-empty and equal length.")
        self.source_ranges = [(int(s), int(e)) for s, e in source_ranges]
        self.source_weights = [float(w) for w in source_weights]
        if any(w <= 0.0 or not np.isfinite(w) for w in self.source_weights):
            raise ValueError(f"Invalid source_weights: {self.source_weights}")
        self.batch_size = max(1, int(batch_size))
        total_available = sum(max(0, e - s) for s, e in self.source_ranges)
        self.epoch_frames = total_available if epoch_frames is None else max(0, int(epoch_frames))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        ep = int(epoch)
        if ep < 0:
            raise ValueError(f"WeightedMultiSourceBatchSampler expected epoch >= 0, got {epoch}")
        self._epoch = ep

    def __len__(self) -> int:
        if self.drop_last:
            return self.epoch_frames // self.batch_size
        return (self.epoch_frames + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        cur_epoch = self._epoch
        self._epoch += 1
        active_indices = [i for i, (s, e) in enumerate(self.source_ranges) if e > s]
        if not active_indices or self.epoch_frames == 0:
            return
        active_weights = [self.source_weights[i] for i in active_indices]
        quotas = _allocate_source_quotas(self.epoch_frames, active_weights)
        pool: list[int] = []
        for src_idx, q in zip(active_indices, quotas, strict=True):
            st, ed = self.source_ranges[src_idx]
            pool.extend(
                _source_cyclic_indices(st, ed - st, q, cur_epoch, self.seed + src_idx * 100_003)
            )
        rng = np.random.default_rng(self.seed + cur_epoch * 31_337)
        order = rng.permutation(len(pool))
        flat = [pool[int(i)] for i in order]
        for st in range(0, len(flat), self.batch_size):
            batch = flat[st : st + self.batch_size]
            if len(batch) == self.batch_size or (batch and not self.drop_last):
                yield batch


def collate_frame_samples(samples: list[FrameTrainingSample]) -> list[FrameTrainingSample]:
    """Keep frame-grouped samples intact so scorers amortize per-frame scene encoding."""
    return samples
