"""Core shard containers, declarative specs, and structural integrity contracts."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .paths import EXTERNAL_DIR, REPO_ROOT, AssetPaths, normalize_camera

GRASP_DIM = 17

# Bitmask flags for `LabelShard.collision_type` (uint8).
COLLISION_SELF = np.uint8(1 << 0)
COLLISION_OTHER = np.uint8(1 << 1)
COLLISION_TABLE = np.uint8(1 << 2)
COLLISION_NO_CONTACTS = np.uint8(1 << 3)
COLLISION_GEOM_MASK = np.uint8(COLLISION_SELF | COLLISION_OTHER | COLLISION_TABLE)


@dataclass
class SceneShard:
    """Packed candidate grasps across all frames of one scene (`offsets` defines frame count)."""

    grasps: np.ndarray  # float32[M, 17]
    offsets: np.ndarray  # int32[F + 1]

    def __post_init__(self) -> None:
        self.grasps = np.ascontiguousarray(self.grasps, dtype=np.float32)
        self.offsets = np.ascontiguousarray(self.offsets, dtype=np.int32)
        if self.grasps.ndim != 2 or self.grasps.shape[1] != GRASP_DIM:
            raise ValueError(f"Expected grasps shape (M, {GRASP_DIM}), got {self.grasps.shape}")
        if self.offsets.ndim != 1 or self.offsets.shape[0] < 2:
            raise ValueError(f"Expected 1-D offsets with length >= 2, got {self.offsets.shape}")
        if int(self.offsets[0]) != 0 or int(self.offsets[-1]) != len(self.grasps):
            raise ValueError(
                f"Inconsistent offsets endpoints: [0]={self.offsets[0]}, "
                f"[-1]={self.offsets[-1]}, M={len(self.grasps)}"
            )
        if np.any(np.diff(self.offsets) < 0):
            raise ValueError("offsets must be monotonically non-decreasing.")

    @property
    def num_frames(self) -> int:
        return int(self.offsets.shape[0]) - 1

    @property
    def num_grasps(self) -> int:
        return int(self.grasps.shape[0])

    def frame_slice(self, frame_id: int) -> slice:
        return slice(int(self.offsets[frame_id]), int(self.offsets[frame_id + 1]))

    def frame(self, frame_id: int) -> np.ndarray:
        """Return view of frame `frame_id` with shape `(N_f, 17)`."""
        return self.grasps[self.frame_slice(frame_id)]

    @classmethod
    def from_frames(
        cls,
        frames: Sequence[np.ndarray],
        *,
        expected_frames: int | None = None,
    ) -> SceneShard:
        """Pack a sequence of per-frame `(N_f, 17)` arrays into a contiguous `SceneShard`."""
        if expected_frames is not None and len(frames) != expected_frames:
            raise ValueError(f"Expected {expected_frames} frames, got {len(frames)}")
        if len(frames) == 0:
            raise ValueError("frames must be non-empty.")

        offsets = np.zeros(len(frames) + 1, dtype=np.int32)
        normalized: list[np.ndarray] = []
        cursor = 0
        for idx, arr in enumerate(frames):
            a = np.asarray(arr, dtype=np.float32)
            if a.size == 0:
                a = np.zeros((0, GRASP_DIM), dtype=np.float32)
            elif a.ndim != 2 or a.shape[1] != GRASP_DIM:
                raise ValueError(f"Frame {idx} has shape {a.shape}, expected (N, {GRASP_DIM})")
            normalized.append(a)
            cursor += len(a)
            offsets[idx + 1] = cursor

        grasps = (
            np.concatenate(normalized, axis=0)
            if cursor > 0
            else np.zeros((0, GRASP_DIM), dtype=np.float32)
        )
        return cls(grasps=grasps, offsets=offsets)


@dataclass
class LabelShard:
    """Analytic L1 force-closure labels aligned 1:1 with a `SceneShard`'s grasps."""

    mu_min: np.ndarray  # float32[M]
    collision: np.ndarray  # bool[M]
    empty: np.ndarray  # bool[M]
    object_id: np.ndarray  # int8[M]
    mu_exact: np.ndarray | None = None  # float32[M]
    collision_type: np.ndarray | None = None  # uint8[M]
    collision_pts: np.ndarray | None = None  # uint16[M]
    closed_width: np.ndarray | None = None  # float16[M]

    def __post_init__(self) -> None:
        self.mu_min = np.ascontiguousarray(self.mu_min, dtype=np.float32)
        self.collision = np.ascontiguousarray(self.collision, dtype=bool)
        self.empty = np.ascontiguousarray(self.empty, dtype=bool)
        self.object_id = np.ascontiguousarray(self.object_id, dtype=np.int8)
        n = len(self.mu_min)
        if not (len(self.collision) == len(self.empty) == len(self.object_id) == n):
            raise ValueError("Core label arrays must have identical length.")

        optional_specs = (
            ("mu_exact", np.float32),
            ("collision_type", np.uint8),
            ("collision_pts", np.uint16),
            ("closed_width", np.float16),
        )
        for attr, dtype in optional_specs:
            val = getattr(self, attr)
            if val is not None:
                arr = np.ascontiguousarray(val, dtype=dtype)
                if len(arr) != n:
                    raise ValueError(f"{attr} length mismatch: {len(arr)} != {n}")
                setattr(self, attr, arr)

    @property
    def num_grasps(self) -> int:
        return int(self.mu_min.shape[0])

    @property
    def has_l1_fields(self) -> bool:
        return all(
            getattr(self, name) is not None
            for name in ("mu_exact", "collision_type", "collision_pts", "closed_width")
        )

    def mu_quantized(self, step: float = 0.1, max_mu: float = 1.0) -> np.ndarray:
        """Quantize `mu_exact` onto a uniform friction ladder."""
        if self.mu_exact is None:
            raise ValueError("LabelShard is missing `mu_exact`.")
        n_levels = round(max_mu / step)
        if n_levels <= 0 or not np.isclose(n_levels * step, max_mu, rtol=0.0, atol=1e-6):
            raise ValueError(f"max_mu={max_mu} must be a positive multiple of step={step}")
        grid = np.round(np.arange(1, n_levels + 1, dtype=np.float64) * step, 6).astype(np.float32)
        mu = self.mu_exact
        out = np.full(mu.shape, -1.0, dtype=np.float32)
        valid = (mu >= 0.0) & (mu <= grid[-1])
        if np.any(valid):
            idx = np.searchsorted(grid, mu[valid], side="left")
            out[valid] = grid[idx]
        return out

    def grasp_quality_10(self) -> np.ndarray:
        """Return 10-level quality `1.1 - mu_10` in `{0.1..1.0}`, or `-1.0` on failure."""
        mu10 = self.mu_quantized(step=0.1, max_mu=1.0)
        out = np.full(mu10.shape, -1.0, dtype=np.float32)
        ok = mu10 > 0.0
        out[ok] = np.round(1.1 - mu10[ok], 4)
        return out

    def slice(self, s: slice) -> LabelShard:
        return LabelShard(
            mu_min=self.mu_min[s],
            collision=self.collision[s],
            empty=self.empty[s],
            object_id=self.object_id[s],
            mu_exact=None if self.mu_exact is None else self.mu_exact[s],
            collision_type=None if self.collision_type is None else self.collision_type[s],
            collision_pts=None if self.collision_pts is None else self.collision_pts[s],
            closed_width=None if self.closed_width is None else self.closed_width[s],
        )


@dataclass(frozen=True)
class DatasetSpec:
    """Declarative metadata for a benchmark dataset backend."""

    name: str
    display_name: str
    cameras: tuple[str, ...]
    splits: tuple[str, ...]
    frames_per_scene: int
    supports_training: bool = False
    supports_oracle: bool = True


@dataclass(frozen=True)
class DetectorSpec:
    """Single-source-of-truth specification loaded from `configs/detectors/<name>.yaml`."""

    name: str
    display_name: str
    tier: int = 1
    cameras: tuple[str, ...] = ("realsense",)
    datasets: tuple[str, ...] = ("graspnet1b", "graspclutter6d")
    default_alpha: float = 0.9
    conda_env: str = "genre"
    adapter: str = ""
    runner: str = ""
    repo_url: str = ""
    repo_dir: str = ""
    setup: dict[str, Any] = field(default_factory=dict)
    checkpoints: dict[str, Any] = field(default_factory=dict)
    infer_defaults: dict[str, Any] = field(default_factory=dict)
    status_note: str = ""

    def __post_init__(self) -> None:
        cams = tuple(normalize_camera(c) for c in self.cameras)
        object.__setattr__(self, "cameras", cams)
        if not self.adapter:
            object.__setattr__(self, "adapter", self.name)

    def resolve_repo_dir(self) -> Path | None:
        if not self.repo_dir:
            return None
        p = Path(self.repo_dir)
        return p if p.is_absolute() else (EXTERNAL_DIR / p)

    def resolve_checkpoint(self, camera: str, paths: AssetPaths) -> Path | None:
        cam = normalize_camera(camera)
        entry = self.checkpoints.get(cam) or self.checkpoints.get("shared")
        if entry is None:
            return None
        rel = entry.get("path") if isinstance(entry, dict) else str(entry)
        if not rel:
            return None
        p = Path(rel)
        if p.is_absolute():
            return p
        if rel.startswith("external/"):
            return REPO_ROOT / rel
        return paths.checkpoints_dir / rel


@dataclass(frozen=True)
class TrainSourceSpec:
    """One `(dataset, camera)` training source for single- or multi-source training."""

    dataset: str
    camera: str
    detectors: tuple[str, ...] = ()
    scenes: tuple[str, ...] | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        ds = str(self.dataset).strip().lower()
        if not ds:
            raise ValueError("TrainSourceSpec.dataset must be non-empty.")
        cam = normalize_camera(str(self.camera))
        dets = tuple(str(d).strip().lower() for d in self.detectors if str(d).strip())
        if isinstance(self.weight, bool):
            raise ValueError(f"TrainSourceSpec.weight must be finite and > 0, got {self.weight!r}")
        w = float(self.weight)
        if not (math.isfinite(w) and w > 0.0):
            raise ValueError(f"TrainSourceSpec.weight must be finite and > 0, got {self.weight!r}")
        sc = tuple(str(s) for s in self.scenes) if self.scenes is not None else None
        object.__setattr__(self, "dataset", ds)
        object.__setattr__(self, "camera", cam)
        object.__setattr__(self, "detectors", dets)
        object.__setattr__(self, "scenes", sc)
        object.__setattr__(self, "weight", w)


@dataclass(frozen=True)
class ProtocolSpec:
    """High-level experiment specification combining train/eval datasets, detectors, and recipes."""

    name: str
    description: str
    camera: str
    train_dataset: str = "graspnet1b"
    eval_dataset: str = "graspnet1b"
    eval_camera: str | None = None
    train_detectors: tuple[str, ...] = ()
    eval_detectors: tuple[str, ...] = ()
    unseen_eval_detectors: tuple[str, ...] = ()
    train_scenes: tuple[str, ...] | None = None
    train_sources: tuple[TrainSourceSpec, ...] = ()
    eval_scenes: tuple[str, ...] | None = None
    eval_alphas: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    detector_alphas: dict[str, float] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    criterion: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved_eval_camera(self) -> str:
        return normalize_camera(self.eval_camera or self.camera)

    @property
    def all_eval_detectors(self) -> tuple[str, ...]:
        base = self.eval_detectors or self.train_detectors
        seen = set(base)
        extra = tuple(d for d in self.unseen_eval_detectors if d not in seen)
        return (*base, *extra)

    @property
    def resolved_train_sources(self) -> tuple[TrainSourceSpec, ...]:
        """Return explicit `train_sources`, or synthesize a single-source tuple when trainable."""
        if self.train_sources:
            return self.train_sources
        if not self.train_detectors:
            return ()
        return (
            TrainSourceSpec(
                dataset=self.train_dataset,
                camera=self.camera,
                detectors=self.train_detectors,
                scenes=self.train_scenes,
                weight=1.0,
            ),
        )


@dataclass(frozen=True)
class DataCheckIssue:
    """One actionable finding produced by dataset/shard integrity preflight."""

    severity: str  # "error" | "warning"
    scope: str
    message: str
    suggested_command: str | None = None


@dataclass(frozen=True)
class DataCheckReport:
    """Structured result of zero-hash structural preflight checks."""

    dataset: str
    camera: str
    issues: tuple[DataCheckIssue, ...] = ()
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(item.severity == "error" for item in self.issues)

    def format_text(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [f"[{status}] Data preflight for dataset={self.dataset}, camera={self.camera}"]
        for item in self.issues:
            lines.append(f"  - ({item.severity.upper()}) [{item.scope}] {item.message}")
            if item.suggested_command:
                lines.append(f"      Fix: {item.suggested_command}")
        return "\n".join(lines)


def check_grasps_array(grasps: np.ndarray) -> dict[str, float | int | bool]:
    """Summarize numerical sanity, SO(3) orthogonality, and physical ranges of `(N, 17)` grasps."""
    arr = np.asarray(grasps, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != GRASP_DIM:
        raise ValueError(f"Expected (N, {GRASP_DIM}) array, got {arr.shape}")
    n = int(arr.shape[0])
    if n == 0:
        return {
            "count": 0,
            "all_finite": True,
            "max_ortho_err": 0.0,
            "min_det": 1.0,
            "max_det": 1.0,
            "width_min": 0.0,
            "width_max": 0.0,
            "depth_min": 0.0,
            "depth_max": 0.0,
        }
    finite = bool(np.isfinite(arr[:, :16]).all())
    rots = arr[:, 4:13].reshape(-1, 3, 3).astype(np.float64)
    rtr = np.matmul(np.transpose(rots, (0, 2, 1)), rots)
    max_ortho_err = float(np.max(np.abs(rtr - np.eye(3, dtype=np.float64))))
    dets = np.linalg.det(rots)
    return {
        "count": n,
        "all_finite": finite,
        "max_ortho_err": max_ortho_err,
        "min_det": float(np.min(dets)),
        "max_det": float(np.max(dets)),
        "score_min": float(np.nanmin(arr[:, 0])),
        "score_max": float(np.nanmax(arr[:, 0])),
        "width_min": float(np.nanmin(arr[:, 1])),
        "width_max": float(np.nanmax(arr[:, 1])),
        "height_min": float(np.nanmin(arr[:, 2])),
        "height_max": float(np.nanmax(arr[:, 2])),
        "depth_min": float(np.nanmin(arr[:, 3])),
        "depth_max": float(np.nanmax(arr[:, 3])),
        "tz_min": float(np.nanmin(arr[:, 15])),
        "tz_max": float(np.nanmax(arr[:, 15])),
    }


def atomic_savez(path: str | Path, *, compressed: bool = True, **arrays: np.ndarray) -> Path:
    """Atomically write a `.npz` file via a sibling temporary file + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    saver = np.savez_compressed if compressed else np.savez
    try:
        with tmp.open("wb") as fh:
            saver(fh, **arrays)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def save_scene_shard(path: str | Path, shard: SceneShard, *, compressed: bool = True) -> Path:
    return atomic_savez(path, compressed=compressed, grasps=shard.grasps, offsets=shard.offsets)


def load_scene_shard(path: str | Path) -> SceneShard:
    with np.load(Path(path), allow_pickle=False) as data:
        return SceneShard(grasps=data["grasps"], offsets=data["offsets"])


def save_label_shard(path: str | Path, labels: LabelShard, *, compressed: bool = True) -> Path:
    arrays: dict[str, np.ndarray] = {
        "mu_min": labels.mu_min,
        "collision": labels.collision,
        "empty": labels.empty,
        "object_id": labels.object_id,
    }
    for attr in ("mu_exact", "collision_type", "collision_pts", "closed_width"):
        val = getattr(labels, attr)
        if val is not None:
            arrays[attr] = val
    return atomic_savez(path, compressed=compressed, **arrays)


def load_label_shard(path: str | Path) -> LabelShard:
    with np.load(Path(path), allow_pickle=False) as data:
        files = set(data.files)
        return LabelShard(
            mu_min=data["mu_min"],
            collision=data["collision"],
            empty=data["empty"],
            object_id=data["object_id"],
            mu_exact=data["mu_exact"] if "mu_exact" in files else None,
            collision_type=data["collision_type"] if "collision_type" in files else None,
            collision_pts=data["collision_pts"] if "collision_pts" in files else None,
            closed_width=data["closed_width"] if "closed_width" in files else None,
        )
