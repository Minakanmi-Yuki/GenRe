"""Accelerated GraspNet-1B and GraspClutter6D analytic labeling and AP evaluation kernels."""

from __future__ import annotations

from ._fusion import (
    fuse_frame_scores,
    load_and_validate_scores,
    precision_curve_from_scores,
    precision_curve_from_sorted_scores,
    rerank_scene_shard,
    signatures_equal,
    winsorized_zscore_1d,
)
from .fast_kernel import (
    FRICTION_COEFS,
    accelerated_graspnet_eval,
    closest_points,
    eval_grasp_fast,
    grasp_score,
    warm_up,
)
from .gc6d import (
    ALPHAS_11,
    GC6D_BG_THRESH,
    GC6D_DEFAULT_VOXEL_SIZE,
    GC6D_MAX_WIDTH,
    GC6D_NUM_VIEWS,
    GC6D_OUTLIER,
    build_gc6d_sdf_cache,
    camera_to_img_offset,
    evaluate_gc6d_scene,
    evaluate_gc6d_suite,
    label_gc6d_detectors,
    label_gc6d_scene,
    summarize_gc6d_results,
)
from .graspnet import EvalResult, evaluate_detector, evaluate_frame_grasps, evaluate_scene_shard
from .labeler import label_detectors, label_frame_grasps
from .sdf_cache import ensure_sdf_cache, load_scene_assets, scene_object_ids

__all__ = [
    "ALPHAS_11",
    "EvalResult",
    "FRICTION_COEFS",
    "GC6D_BG_THRESH",
    "GC6D_DEFAULT_VOXEL_SIZE",
    "GC6D_MAX_WIDTH",
    "GC6D_NUM_VIEWS",
    "GC6D_OUTLIER",
    "accelerated_graspnet_eval",
    "build_gc6d_sdf_cache",
    "camera_to_img_offset",
    "closest_points",
    "ensure_sdf_cache",
    "eval_grasp_fast",
    "evaluate_detector",
    "evaluate_frame_grasps",
    "evaluate_gc6d_scene",
    "evaluate_gc6d_suite",
    "evaluate_scene_shard",
    "fuse_frame_scores",
    "grasp_score",
    "label_detectors",
    "label_frame_grasps",
    "label_gc6d_detectors",
    "label_gc6d_scene",
    "load_and_validate_scores",
    "load_scene_assets",
    "precision_curve_from_scores",
    "precision_curve_from_sorted_scores",
    "rerank_scene_shard",
    "scene_object_ids",
    "signatures_equal",
    "summarize_gc6d_results",
    "warm_up",
    "winsorized_zscore_1d",
]
