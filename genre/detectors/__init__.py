"""Dual-path detector onboarding toolkit and managed upstream adapters."""

from __future__ import annotations

from .base import (
    BaseDetectorAdapter,
    BaseSceneRunner,
    build_detector_adapter,
    conda_env_exists,
    resolve_conda_python,
)
from .importer import import_external_predictions
from .pipeline import run_detector_pipeline
from .scaffold import scaffold_detector
from .validator import ValidationReport, validate_detector_shards

__all__ = [
    "BaseDetectorAdapter",
    "BaseSceneRunner",
    "ValidationReport",
    "build_detector_adapter",
    "conda_env_exists",
    "import_external_predictions",
    "resolve_conda_python",
    "run_detector_pipeline",
    "scaffold_detector",
    "validate_detector_shards",
]
