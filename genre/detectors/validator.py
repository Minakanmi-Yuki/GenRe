"""Validation gate for canonical candidate `SceneShard` archives (Path A & Path B)."""

from __future__ import annotations

import os
import re
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.registry import get_dataset
from genre.core.types import GRASP_DIM, DataCheckIssue, check_grasps_array

_SO3_ORTHO_TOL = 1e-3
_SO3_MIN_DET = 0.99
_MAX_DIM_M = 0.5
_MAX_TRANSLATION_NORM_M = 10.0
_TRAILING_INT_RE = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class ValidationReport:
    """Structured outcome of candidate shard schema, geometry, and optional smoke AP checks."""

    detector: str
    camera: str
    dataset: str
    split: str
    scenes_checked: int
    total_grasps: int
    empty_scenes: tuple[int, ...] = ()
    issues: tuple[DataCheckIssue, ...] = ()
    smoke_ap: dict[str, Any] | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(item.severity == "error" for item in self.issues)

    def format_text(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"[{status}] Validation for detector={self.detector} "
            f"dataset={self.dataset} camera={self.camera} split={self.split} "
            f"(scenes={self.scenes_checked}, grasps={self.total_grasps})"
        ]
        for issue in self.issues:
            lines.append(f"  - ({issue.severity.upper()}) [{issue.scope}] {issue.message}")
            if issue.suggested_command:
                lines.append(f"      Fix: {issue.suggested_command}")
        if self.smoke_ap is not None:
            lines.append(f"  - Smoke AP (alpha=0.0): {self.smoke_ap}")
        return "\n".join(lines)


def _locate_shard_file(
    paths: AssetPaths,
    *,
    detector: str,
    camera: str,
    dataset: str,
    split: str,
    scene_id: int,
) -> Path:
    primary = paths.candidate_shard(detector, camera, split, scene_id, dataset=dataset)
    if primary.is_file():
        return primary
    if dataset == "graspclutter6d":
        alt = primary.with_name(f"scene_{scene_id:06d}.npz")
        if alt.is_file():
            return alt
    return primary


def _resolve_target_scenes(
    backend: Any,
    paths: AssetPaths,
    *,
    detector: str,
    camera: str,
    dataset: str,
    split: str,
    scenes: Sequence[int] | None,
) -> list[int]:
    if scenes is not None:
        return sorted(set(int(s) for s in scenes))
    if split in backend.spec.splits:
        return list(backend.scene_ids(split))
    root = paths.dataset_candidates_dir(dataset) / detector / camera / split
    if not root.is_dir():
        return []
    found: list[int] = []
    for p in sorted(root.glob("scene_*.npz")):
        match = _TRAILING_INT_RE.search(p.stem)
        if match is not None:
            found.append(int(match.group(1)))
    return sorted(set(found))


def _check_numeric_and_scale(
    grasps: np.ndarray,
    *,
    scope: str,
    issues: list[DataCheckIssue],
) -> None:
    stats = check_grasps_array(grasps)
    if not stats["all_finite"] or not np.isfinite(grasps).all():
        issues.append(DataCheckIssue("error", scope, "Grasp array contains NaN or Inf values."))
        return
    if float(stats["max_ortho_err"]) >= _SO3_ORTHO_TOL:
        issues.append(
            DataCheckIssue(
                "error",
                scope,
                f"Ortho err {stats['max_ortho_err']:.3e} >= {_SO3_ORTHO_TOL:.0e}.",
            )
        )
    if float(stats["min_det"]) <= _SO3_MIN_DET:
        issues.append(
            DataCheckIssue(
                "error",
                scope,
                f"Invalid SO(3) determinant min_det={stats['min_det']:.4f} <= {_SO3_MIN_DET}.",
            )
        )
    if (
        float(stats["width_min"]) < 0.0
        or float(stats["depth_min"]) < 0.0
        or float(stats["height_min"]) < 0.0
    ):
        issues.append(
            DataCheckIssue(
                "error",
                scope,
                "Negative grasp dimension detected "
                f"(width_min={stats['width_min']:.4f}, height_min={stats['height_min']:.4f}, "
                f"depth_min={stats['depth_min']:.4f}).",
            )
        )
    max_t_norm = float(np.linalg.norm(grasps[:, 13:16].astype(np.float64), axis=1).max())
    if (
        float(stats["width_max"]) > _MAX_DIM_M
        or float(stats["height_max"]) > _MAX_DIM_M
        or float(stats["depth_max"]) > _MAX_DIM_M
        or max_t_norm > _MAX_TRANSLATION_NORM_M
    ):
        issues.append(
            DataCheckIssue(
                "error",
                scope,
                f"Implausible physical scale (width_max={stats['width_max']:.3f}m, "
                f"height_max={stats['height_max']:.3f}m, depth_max={stats['depth_max']:.3f}m, "
                f"max_||t||={max_t_norm:.3f}m); check for millimeters-vs-meters mismatch.",
            )
        )


def _load_shard_arrays(
    path: Path,
    *,
    scope: str,
    issues: list[DataCheckIssue],
) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file() or path.stat().st_size == 0:
        issues.append(DataCheckIssue("error", scope, f"Missing or empty shard: {path}"))
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if not {"grasps", "offsets"}.issubset(keys):
                issues.append(
                    DataCheckIssue("error", scope, f"Shard missing required keys: {sorted(keys)}")
                )
                return None
            return np.asarray(data["grasps"]), np.asarray(data["offsets"])
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        issues.append(DataCheckIssue("error", scope, f"Unreadable shard archive: {exc}"))
        return None


def _check_shard_schema(
    grasps: np.ndarray,
    offsets: np.ndarray,
    *,
    scope: str,
    expected_frames: int,
    issues: list[DataCheckIssue],
) -> bool:
    if grasps.ndim != 2 or grasps.shape[1] != GRASP_DIM:
        issues.append(
            DataCheckIssue(
                "error", scope, f"Expected grasps shape (M, {GRASP_DIM}), got {grasps.shape}."
            )
        )
        return False
    if offsets.ndim != 1 or not np.issubdtype(offsets.dtype, np.integer):
        issues.append(
            DataCheckIssue(
                "error",
                scope,
                f"Expected 1-D integer offsets, got shape={offsets.shape} dtype={offsets.dtype}.",
            )
        )
        return False
    if len(offsets) - 1 != expected_frames:
        issues.append(
            DataCheckIssue(
                "error",
                scope,
                f"Expected {expected_frames} frames in offsets, got {len(offsets) - 1}.",
            )
        )
        return False
    offsets_i64 = offsets.astype(np.int64)
    if (
        int(offsets_i64[0]) != 0
        or int(offsets_i64[-1]) != len(grasps)
        or bool(np.any(np.diff(offsets_i64) < 0))
    ):
        issues.append(
            DataCheckIssue("error", scope, "offsets must be monotonic with [0]=0 and [-1]=M.")
        )
        return False
    if grasps.dtype != np.float32 or offsets.dtype != np.int32:
        if grasps.dtype != np.float32:
            issues.append(
                DataCheckIssue(
                    "error", scope, f"Expected grasps dtype float32, got {grasps.dtype}."
                )
            )
        if offsets.dtype != np.int32:
            issues.append(
                DataCheckIssue(
                    "error", scope, f"Expected offsets dtype int32, got {offsets.dtype}."
                )
            )
        return False
    return True


def _run_smoke_ap(
    asset_paths: AssetPaths,
    *,
    detector: str,
    camera: str,
    dataset: str,
    split: str,
    smoke_scenes: list[int],
) -> dict[str, Any]:
    def _default_split(sid: int) -> str:
        return ("train" if sid < 100 else "test") if dataset == "graspnet1b" else "test"

    needs_mirror = any(split != _default_split(sid) for sid in smoke_scenes)
    if not needs_mirror:
        backend = get_dataset(dataset, paths=asset_paths)
        return backend.evaluate_scores(
            detector=detector,
            camera=camera,
            scores_dir=None,
            alphas=[0.0],
            scenes=smoke_scenes,
        )

    with tempfile.TemporaryDirectory(prefix="genre_val_smoke_") as tmpdir:
        tmp_root = Path(tmpdir)
        if dataset == "graspnet1b":
            cand_root = tmp_root / "candidates"
            eval_paths = replace(asset_paths, candidates_dir=cand_root)
        else:
            cand_root = tmp_root / dataset / "candidates"
            sdf_dst = tmp_root / dataset / "sdf_cache"
            sdf_src = asset_paths.dataset_sdf_cache_dir(dataset)
            sdf_dst.parent.mkdir(parents=True, exist_ok=True)
            if sdf_src.exists():
                os.symlink(sdf_src, sdf_dst)
            eval_paths = replace(asset_paths, assets_root=tmp_root)
        for sid in smoke_scenes:
            src = _locate_shard_file(
                asset_paths,
                detector=detector,
                camera=camera,
                dataset=dataset,
                split=split,
                scene_id=sid,
            )
            dst = cand_root / detector / camera / _default_split(sid) / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src.resolve(), dst)
        backend = get_dataset(dataset, paths=eval_paths)
        return backend.evaluate_scores(
            detector=detector,
            camera=camera,
            scores_dir=None,
            alphas=[0.0],
            scenes=smoke_scenes,
        )


def _validate_one_shard(
    path: Path,
    *,
    scene_id: int,
    expected_frames: int,
    issues: list[DataCheckIssue],
) -> tuple[bool, int]:
    scope = f"scene_{scene_id:04d}"
    loaded = _load_shard_arrays(path, scope=scope, issues=issues)
    if loaded is None:
        return False, 0
    grasps, offsets = loaded
    if not _check_shard_schema(
        grasps, offsets, scope=scope, expected_frames=expected_frames, issues=issues
    ):
        return False, 0
    n_grasps = int(len(grasps))
    if n_grasps == 0:
        issues.append(DataCheckIssue("error", scope, "Shard contains zero grasps."))
        return True, 0
    _check_numeric_and_scale(grasps.astype(np.float32, copy=False), scope=scope, issues=issues)
    return True, n_grasps


def validate_detector_shards(
    detector: str,
    camera: str,
    *,
    dataset: str = "graspnet1b",
    split: str = "test",
    scenes: Sequence[int] | None = None,
    run_smoke_ap: bool = False,
    paths: AssetPaths | None = None,
) -> ValidationReport:
    """Validate candidate shard integrity, SO(3) validity, scale, and optional 3-scene raw AP."""
    cam = normalize_camera(camera)
    ds = dataset.strip().lower()
    det = detector.strip().lower()
    asset_paths = paths or load_paths()
    backend = get_dataset(ds, paths=asset_paths)
    expected_frames = int(backend.spec.frames_per_scene)
    target_scenes = _resolve_target_scenes(
        backend,
        asset_paths,
        detector=det,
        camera=cam,
        dataset=ds,
        split=split,
        scenes=scenes,
    )

    issues: list[DataCheckIssue] = []
    if not target_scenes:
        issues.append(
            DataCheckIssue("error", "dataset", f"No scenes found for {det}/{cam}/{split}.")
        )

    empty_scenes: list[int] = []
    valid_scenes: list[int] = []
    total_grasps = 0
    for sid in target_scenes:
        shard_path = _locate_shard_file(
            asset_paths, detector=det, camera=cam, dataset=ds, split=split, scene_id=sid
        )
        readable, count = _validate_one_shard(
            shard_path, scene_id=sid, expected_frames=expected_frames, issues=issues
        )
        if readable:
            valid_scenes.append(sid)
            total_grasps += count
            if count == 0:
                empty_scenes.append(sid)

    smoke_ap: dict[str, Any] | None = None
    if run_smoke_ap and valid_scenes and not any(i.severity == "error" for i in issues):
        smoke_scenes = valid_scenes[:3]
        try:
            smoke_ap = _run_smoke_ap(
                asset_paths,
                detector=det,
                camera=cam,
                dataset=ds,
                split=split,
                smoke_scenes=smoke_scenes,
            )
        except Exception as exc:
            issues.append(DataCheckIssue("error", "smoke_ap", f"Smoke AP evaluation failed: {exc}"))

    return ValidationReport(
        detector=det,
        camera=cam,
        dataset=ds,
        split=split,
        scenes_checked=len(target_scenes),
        total_grasps=total_grasps,
        empty_scenes=tuple(empty_scenes),
        issues=tuple(issues),
        smoke_ap=smoke_ap,
        summary={
            "expected_frames": expected_frames,
            "readable_scenes": len(valid_scenes),
            "empty_scene_count": len(empty_scenes),
            "error_count": sum(1 for i in issues if i.severity == "error"),
        },
    )
