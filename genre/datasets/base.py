"""Abstract dataset backend contract for multi-dataset training and zero-shot evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from genre.core.paths import AssetPaths, load_paths
from genre.core.types import DataCheckReport, DatasetSpec


class BaseDatasetBackend(ABC):
    """Unified interface implemented by every registered dataset backend."""

    spec: DatasetSpec

    def __init__(self, paths: AssetPaths | None = None) -> None:
        self.paths = paths or load_paths()

    @abstractmethod
    def scene_ids(self, split: str = "test") -> list[int]:
        """Return canonical scene IDs for `split`."""

    @abstractmethod
    def load_frame_observation(
        self,
        scene_id: int,
        frame_id: int,
        camera: str,
        *,
        scene_poses_cache: dict[Any, Any] | None = None,
    ) -> Any:
        """Load one calibrated `FrameObservation` for `(scene_id, frame_id, camera)`."""

    @abstractmethod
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
        """Run zero-hash structural preflight checks and return actionable fix commands."""

    @abstractmethod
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
        """Evaluate official AP across `alphas` (or raw detector scores when `scores_dir=None`)."""
