"""LRU-cached atomic scene-shard reader/writer supporting multiple datasets."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.types import (
    LabelShard,
    SceneShard,
    load_label_shard,
    load_scene_shard,
    save_label_shard,
    save_scene_shard,
)

_DEFAULT_FRAMES_BY_DATASET: dict[str, int] = {
    "graspnet1b": 256,
    "graspclutter6d": 13,
}


def load_legacy_scene_npy_dir(
    scene_dir: str | Path,
    camera: str | None = None,
    *,
    num_frames: int = 256,
) -> SceneShard:
    """Read an unpacked `scene_XXXX/[<camera>/]0000.npy..` directory into a `SceneShard`."""
    base = Path(scene_dir)
    if camera is not None:
        cam_dir = base / normalize_camera(camera)
        if cam_dir.is_dir():
            base = cam_dir
    frames: list[np.ndarray] = []
    for fid in range(int(num_frames)):
        npy = base / f"{fid:04d}.npy"
        if not npy.is_file():
            raise FileNotFoundError(f"Missing frame file: {npy}")
        frames.append(np.asarray(np.load(npy, allow_pickle=False), dtype=np.float32))
    return SceneShard.from_frames(frames, expected_frames=int(num_frames))


def export_shard_to_npy_dir(shard: SceneShard, out_dir: str | Path) -> Path:
    """Unpack a `SceneShard` into `0000.npy..` files for external tools."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for fid in range(shard.num_frames):
        np.save(target / f"{fid:04d}.npy", shard.frame(fid))
    return target


class ShardStore:
    """LRU-cached reader/writer over per-scene candidate and L1 label shards."""

    def __init__(
        self,
        paths: AssetPaths | None = None,
        *,
        dataset: str = "graspnet1b",
        cache_scenes: int = 8,
    ) -> None:
        self.paths = paths or load_paths()
        self.dataset = dataset.strip().lower()
        self._cache_scenes = max(1, int(cache_scenes))
        self._candidate_cache: OrderedDict[Path, SceneShard] = OrderedDict()
        self._label_cache: OrderedDict[Path, LabelShard] = OrderedDict()

    def _resolve_dataset(self, dataset: str | None) -> str:
        return self.dataset if dataset is None else dataset.strip().lower()

    def candidate_path(
        self,
        detector: str,
        camera: str,
        split: str,
        scene_id: int,
        *,
        dataset: str | None = None,
    ) -> Path:
        return self.paths.candidate_shard(
            detector, camera, split, scene_id, dataset=self._resolve_dataset(dataset)
        )

    def label_path(
        self,
        detector: str,
        camera: str,
        scene_id: int,
        split: str = "train",
        *,
        dataset: str | None = None,
    ) -> Path:
        return self.paths.label_shard(
            detector, camera, scene_id, split=split, dataset=self._resolve_dataset(dataset)
        )

    def has_candidates(
        self,
        detector: str,
        camera: str,
        split: str,
        scene_id: int,
        *,
        dataset: str | None = None,
    ) -> bool:
        path = self.candidate_path(detector, camera, split, scene_id, dataset=dataset)
        return path.is_file() and path.stat().st_size > 0

    def has_labels(
        self,
        detector: str,
        camera: str,
        scene_id: int,
        split: str = "train",
        *,
        dataset: str | None = None,
    ) -> bool:
        path = self.label_path(detector, camera, scene_id, split=split, dataset=dataset)
        return path.is_file() and path.stat().st_size > 0

    def load_scene(
        self,
        detector: str,
        camera: str,
        split: str,
        scene_id: int,
        *,
        dataset: str | None = None,
    ) -> SceneShard:
        ds = self._resolve_dataset(dataset)
        path = self.candidate_path(detector, camera, split, scene_id, dataset=ds)
        if path in self._candidate_cache:
            self._candidate_cache.move_to_end(path)
            return self._candidate_cache[path]
        if path.is_file():
            shard = load_scene_shard(path)
        else:
            legacy_dir = path.with_suffix("")
            if not legacy_dir.is_dir():
                raise FileNotFoundError(f"Missing candidate shard: {path}")
            num_frames = _DEFAULT_FRAMES_BY_DATASET.get(ds, 256)
            shard = load_legacy_scene_npy_dir(legacy_dir, camera=camera, num_frames=num_frames)
        self._candidate_cache[path] = shard
        if len(self._candidate_cache) > self._cache_scenes:
            self._candidate_cache.popitem(last=False)
        return shard

    def load_labels(
        self,
        detector: str,
        camera: str,
        scene_id: int,
        split: str = "train",
        *,
        dataset: str | None = None,
    ) -> LabelShard:
        path = self.label_path(detector, camera, scene_id, split=split, dataset=dataset)
        if path in self._label_cache:
            self._label_cache.move_to_end(path)
            return self._label_cache[path]
        labels = load_label_shard(path)
        self._label_cache[path] = labels
        if len(self._label_cache) > self._cache_scenes:
            self._label_cache.popitem(last=False)
        return labels

    def load_scene_pair(
        self,
        detector: str,
        camera: str,
        split: str,
        scene_id: int,
        *,
        dataset: str | None = None,
    ) -> tuple[SceneShard, LabelShard]:
        """Load candidate and label shards together, validating 1:1 grasp count alignment."""
        shard = self.load_scene(detector, camera, split, scene_id, dataset=dataset)
        labels = self.load_labels(detector, camera, scene_id, split=split, dataset=dataset)
        if labels.num_grasps != shard.num_grasps:
            raise ValueError(
                f"Label grasp count ({labels.num_grasps}) does not match candidate shard "
                f"({shard.num_grasps}) for {detector}/{camera}/{split}/scene_{scene_id:04d}."
            )
        return shard, labels

    def load_frame(
        self,
        detector: str,
        camera: str,
        split: str,
        scene_id: int,
        frame_id: int,
        *,
        with_labels: bool = False,
        dataset: str | None = None,
    ) -> np.ndarray | tuple[np.ndarray, LabelShard]:
        if not with_labels:
            return self.load_scene(detector, camera, split, scene_id, dataset=dataset).frame(
                frame_id
            )
        shard, labels = self.load_scene_pair(detector, camera, split, scene_id, dataset=dataset)
        return shard.frame(frame_id), labels.slice(shard.frame_slice(frame_id))

    def save_scene(
        self,
        detector: str,
        camera: str,
        split: str,
        scene_id: int,
        shard: SceneShard,
        *,
        compressed: bool = True,
        dataset: str | None = None,
    ) -> Path:
        path = self.candidate_path(detector, camera, split, scene_id, dataset=dataset)
        self._candidate_cache.pop(path, None)
        return save_scene_shard(path, shard, compressed=compressed)

    def save_labels(
        self,
        detector: str,
        camera: str,
        scene_id: int,
        labels: LabelShard,
        *,
        split: str = "train",
        compressed: bool = True,
        dataset: str | None = None,
    ) -> Path:
        path = self.label_path(detector, camera, scene_id, split=split, dataset=dataset)
        self._label_cache.pop(path, None)
        return save_label_shard(path, labels, compressed=compressed)

    def count_shards(
        self,
        detector: str,
        camera: str,
        split: str,
        *,
        labels: bool = False,
        dataset: str | None = None,
    ) -> tuple[int, int]:
        """Fast `(shard_count, total_bytes)` scan without computing hashes."""
        ds = self._resolve_dataset(dataset)
        cam = normalize_camera(camera)
        base = (
            self.paths.dataset_labels_dir(ds) if labels else self.paths.dataset_candidates_dir(ds)
        )
        root = base / detector / cam / split
        if not root.is_dir():
            return 0, 0
        files = [p for p in root.glob("scene_*.npz") if p.is_file()]
        return len(files), sum(p.stat().st_size for p in files)
