"""GraspNet-1Billion dataset backend (256 frames/scene, train 0-99, test 100-189)."""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from genre.core.paths import (
    GRASPNET1B_CAMERAS,
    GRASPNET1B_SPLIT_SCENES,
    format_alpha_key,
    normalize_camera,
)
from genre.core.registry import register_dataset
from genre.core.types import DataCheckIssue, DataCheckReport, DatasetSpec

from .base import BaseDatasetBackend
from .obs import FrameObservation, load_frame_observation

_NUM_GRASPNET_OBJECTS = 88
_NUM_GRASPNET_FRAMES = 256
_CANDIDATE_NPZ_KEYS = frozenset({"grasps.npy", "offsets.npy"})
_LABEL_NPZ_KEYS = frozenset({"mu_min.npy", "collision.npy", "empty.npy", "object_id.npy"})


def _format_missing_sample(ids: list[int], limit: int = 5) -> str:
    head = ", ".join(f"{sid:04d}" for sid in ids[:limit])
    return f"{head}, ..." if len(ids) > limit else head


def _is_valid_npz(path: Path, required_keys: frozenset[str]) -> bool:
    """Zero-hash structural check verifying a `.npz` archive is readable with required keys."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, mode="r") as zf:
            names = set(zf.namelist())
    except (zipfile.BadZipFile, OSError, ValueError):
        return False
    return required_keys.issubset(names)


def _validate_graspnet_camera(camera: str) -> str:
    cam = normalize_camera(camera)
    if cam not in GRASPNET1B_CAMERAS:
        raise ValueError(
            f"GraspNet-1B only supports cameras {list(GRASPNET1B_CAMERAS)}, got {camera!r}."
        )
    return cam


@register_dataset("graspnet1b")
class GraspNet1BBackend(BaseDatasetBackend):
    """Registered backend for GraspNet-1Billion."""

    spec = DatasetSpec(
        name="graspnet1b",
        display_name="GraspNet-1Billion",
        cameras=("realsense", "kinect"),
        splits=("train", "test", "test_seen", "test_similar", "test_novel"),
        frames_per_scene=_NUM_GRASPNET_FRAMES,
        supports_training=True,
        supports_oracle=True,
    )

    def scene_ids(self, split: str = "test") -> list[int]:
        key = split.strip().lower()
        if key not in GRASPNET1B_SPLIT_SCENES:
            raise ValueError(
                f"Unknown GraspNet-1B split {split!r}; expected one of {list(self.spec.splits)}."
            )
        return list(GRASPNET1B_SPLIT_SCENES[key])

    def load_frame_observation(
        self,
        scene_id: int,
        frame_id: int,
        camera: str,
        *,
        scene_poses_cache: dict[Any, Any] | None = None,
    ) -> FrameObservation:
        return load_frame_observation(
            scene_id,
            frame_id,
            camera,
            dataset="graspnet1b",
            paths=self.paths,
            scene_poses_cache=scene_poses_cache,
        )

    def _check_raw_scenes(
        self,
        cam: str,
        target_scenes: list[int],
        issues: list[DataCheckIssue],
    ) -> int:
        scenes_root = self.paths.graspnet_root / "scenes"
        if not scenes_root.is_dir():
            issues.append(
                DataCheckIssue(
                    severity="error",
                    scope="raw",
                    message=f"Missing GraspNet-1B scenes directory: {scenes_root}",
                    suggested_command="genre fetch --dataset graspnet1b --components raw",
                )
            )
            return 0
        missing: list[int] = []
        present = 0
        for sid in target_scenes:
            sdir = scenes_root / f"scene_{sid:04d}" / cam
            depth_dir = sdir / "depth"
            has_core = (
                depth_dir.is_dir()
                and (sdir / "label").is_dir()
                and (sdir / "camera_poses.npy").is_file()
                and (sdir / "cam0_wrt_table.npy").is_file()
                and all(
                    (depth_dir / f"{fid:04d}.png").is_file() for fid in range(_NUM_GRASPNET_FRAMES)
                )
            )
            if has_core:
                present += 1
            else:
                missing.append(sid)
        if missing:
            issues.append(
                DataCheckIssue(
                    severity="error",
                    scope="raw",
                    message=(
                        f"Missing or incomplete {len(missing)}/{len(target_scenes)} GraspNet-1B "
                        f"{cam} raw scenes (e.g. {_format_missing_sample(missing)})."
                    ),
                    suggested_command=(
                        f"genre fetch --dataset graspnet1b --camera {cam} --components raw"
                    ),
                )
            )
        return present

    def _check_detector_shards(
        self,
        det: str,
        cam: str,
        shard_split: str,
        target_scenes: list[int],
        *,
        require_labels: bool,
        issues: list[DataCheckIssue],
    ) -> dict[str, int]:
        miss_cand = [
            sid
            for sid in target_scenes
            if not _is_valid_npz(
                self.paths.candidate_shard(det, cam, shard_split, sid, dataset="graspnet1b"),
                _CANDIDATE_NPZ_KEYS,
            )
        ]
        if miss_cand:
            issues.append(
                DataCheckIssue(
                    severity="error",
                    scope=f"candidates:{det}",
                    message=(
                        f"Missing or corrupt {len(miss_cand)}/{len(target_scenes)} candidate "
                        f"shards for {det}/{cam}/{shard_split} "
                        f"(e.g. {_format_missing_sample(miss_cand)})."
                    ),
                    suggested_command=(
                        f"genre fetch --dataset graspnet1b --camera {cam} "
                        f"--detectors {det} --split {shard_split}"
                    ),
                )
            )
        miss_lbl: list[int] = []
        if require_labels:
            miss_lbl = [
                sid
                for sid in target_scenes
                if not _is_valid_npz(
                    self.paths.label_shard(det, cam, sid, split=shard_split, dataset="graspnet1b"),
                    _LABEL_NPZ_KEYS,
                )
            ]
            if miss_lbl:
                issues.append(
                    DataCheckIssue(
                        severity="error",
                        scope=f"labels:{det}",
                        message=(
                            f"Missing or corrupt {len(miss_lbl)}/{len(target_scenes)} label shards "
                            f"for {det}/{cam}/{shard_split} "
                            f"(e.g. {_format_missing_sample(miss_lbl)})."
                        ),
                        suggested_command=(
                            f"genre fetch --dataset graspnet1b --camera {cam} "
                            f"--detectors {det} --split {shard_split} --with-labels"
                        ),
                    )
                )
        return {
            "candidates_present": len(target_scenes) - len(miss_cand),
            "candidates_missing": len(miss_cand),
            "labels_missing": len(miss_lbl) if require_labels else 0,
        }

    def check_assets(
        self,
        *,
        camera: str,
        detectors: Sequence[str],
        split: str = "test",
        require_labels: bool = False,
        require_sdf: bool = False,
        scenes: Sequence[int] | None = None,
    ) -> DataCheckReport:
        """Zero-hash structural preflight for GraspNet-1B raw scenes, shards, and SDF cache."""
        cam = _validate_graspnet_camera(camera)
        target_scenes = (
            self.scene_ids(split) if scenes is None else sorted(set(int(s) for s in scenes))
        )
        shard_split = "train" if split.strip().lower() == "train" else "test"
        issues: list[DataCheckIssue] = []

        raw_present = self._check_raw_scenes(cam, target_scenes, issues)
        det_summary = {
            det: self._check_detector_shards(
                det,
                cam,
                shard_split,
                target_scenes,
                require_labels=require_labels,
                issues=issues,
            )
            for det in detectors
        }
        sdf_present = False
        if require_sdf:
            sdf_dir = self.paths.dataset_sdf_cache_dir("graspnet1b")
            sdf_present = sdf_dir.is_dir() and all(
                (p := sdf_dir / f"{obj_id:03d}.pkl").is_file() and p.stat().st_size > 0
                for obj_id in range(_NUM_GRASPNET_OBJECTS)
            )
            if not sdf_present:
                issues.append(
                    DataCheckIssue(
                        severity="error",
                        scope="sdf_cache",
                        message=(
                            f"Missing or incomplete GraspNet-1B SDF cache (requires "
                            f"000.pkl..087.pkl) at {sdf_dir}"
                        ),
                        suggested_command="genre fetch --dataset graspnet1b --components sdf",
                    )
                )
        return DataCheckReport(
            dataset="graspnet1b",
            camera=cam,
            issues=tuple(issues),
            summary={
                "split": split,
                "scene_count": len(target_scenes),
                "raw_scenes_present": raw_present,
                "detectors": det_summary,
                "sdf_cache_present": sdf_present,
            },
        )

    def evaluate_scores(
        self,
        *,
        detector: str,
        camera: str,
        scores_dir: Path | None,
        alphas: Sequence[float],
        scenes: Sequence[int] | None = None,
        workers: int = 8,
    ) -> dict[str, Any]:
        """Evaluate GraspNet-1B AP across `alphas` via `genre.kernels.ap_eval.graspnet`."""
        from genre.kernels.ap_eval import graspnet as gn_eval

        cam = _validate_graspnet_camera(camera)
        target_scenes = self.scene_ids("test") if scenes is None else list(scenes)
        alpha_list = [0.0] if scores_dir is None else [float(a) for a in alphas]
        curves: dict[str, dict[str, Any]] = {}
        for alpha in alpha_list:
            res = gn_eval.evaluate_detector(
                detector,
                cam,
                scenes=target_scenes,
                workers=workers,
                scores_dir=scores_dir,
                alpha=alpha,
                paths=self.paths,
            )
            key = "initial" if scores_dir is None else format_alpha_key(alpha)
            curves[key] = {
                "seen": res.ap_seen,
                "similar": res.ap_similar,
                "novel": res.ap_novel,
                "all": res.ap_all,
                "ap_04": res.ap_04,
                "ap_08": res.ap_08,
                "per_scene": {f"{k:04d}": v for k, v in sorted(res.per_scene_ap.items())},
            }
        return {
            "dataset": "graspnet1b",
            "detector": detector,
            "camera": cam,
            "num_scenes": len(target_scenes),
            "curves": curves,
        }
