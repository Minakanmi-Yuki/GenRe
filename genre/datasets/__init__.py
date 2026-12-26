"""Dataset backends, observation loaders, shard store, and zero-hash preflight helpers."""

from __future__ import annotations

from .base import BaseDatasetBackend
from .graspclutter6d import GC6D_ENV_SPLITS, GC6D_SCENE_ENV_MAP, GraspClutter6DBackend
from .graspnet1b import GraspNet1BBackend
from .obs import (
    FrameObservation,
    SegmentedObject,
    backproject_depth,
    estimate_normals_pca_torch,
    foreground_points_torch,
    gc6d_camera_to_img_offset,
    load_frame_observation,
    load_scene_poses,
    scene_points_torch,
    voxel_downsample_torch,
)
from .preflight import assert_assets_ready, check_protocol_assets, format_preflight_reports
from .shard_store import ShardStore, export_shard_to_npy_dir, load_legacy_scene_npy_dir

__all__ = [
    "BaseDatasetBackend",
    "FrameObservation",
    "GC6D_ENV_SPLITS",
    "GC6D_SCENE_ENV_MAP",
    "GraspClutter6DBackend",
    "GraspNet1BBackend",
    "SegmentedObject",
    "ShardStore",
    "assert_assets_ready",
    "backproject_depth",
    "check_protocol_assets",
    "estimate_normals_pca_torch",
    "export_shard_to_npy_dir",
    "foreground_points_torch",
    "format_preflight_reports",
    "gc6d_camera_to_img_offset",
    "load_frame_observation",
    "load_legacy_scene_npy_dir",
    "load_scene_poses",
    "scene_points_torch",
    "voxel_downsample_torch",
]
