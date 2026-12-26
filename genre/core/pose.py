"""Pure 15-D grasp pose isolation and bidirectional heterogeneous gripper transforms.

GraspNet-1B canonical gripper frame (columns of `R` in SO(3)):
  +X (col 0): approach vector (palm -> fingertips)
  +Y (col 1): binormal / finger closing axis
  +Z (col 2): minor axis (`X x Y`, finger thickness)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import GRASP_DIM

PURE_POSE_DIM = 15
DEFAULT_GRASP_HEIGHT = 0.02
DEFAULT_GRASP_DEPTH = 0.02

# Franka Panda (+Z=approach, +X=closing, +Y=minor) -> GraspNet (+X=approach, +Y=closing, +Z=minor)
R_FRANKA_TO_GRASPNET = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)

# Alternate gripper (+Z=approach, +Y=closing, +X=minor) -> GraspNet
R_Z_APPROACH_Y_CLOSING_TO_GRASPNET = np.array(
    [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)


@dataclass(frozen=True)
class GripperFrameSpec:
    """Coordinate-frame and width mapping from an external SE(3) gripper to GraspNet-1B."""

    basis_to_graspnet: np.ndarray
    tip_offset_m: float = 0.0
    depth: float = DEFAULT_GRASP_DEPTH
    height: float = DEFAULT_GRASP_HEIGHT
    width_scale: float = 1.0
    width_pad_m: float = 0.0
    max_width: float = 0.1


FRANKA_PANDA_SPEC = GripperFrameSpec(
    basis_to_graspnet=R_FRANKA_TO_GRASPNET,
    tip_offset_m=0.10527,
    max_width=0.08,
)
ROBOTIQ_2F85_SPEC = GripperFrameSpec(
    basis_to_graspnet=R_FRANKA_TO_GRASPNET,
    tip_offset_m=0.145,
    max_width=0.085,
)


def extract_pure_poses(grasps: np.ndarray) -> np.ndarray:
    """Strip confidence (`col 0`) and `object_id` (`col 16`), returning `float32[N, 15]`."""
    arr = np.asarray(grasps, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, PURE_POSE_DIM), dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D grasp array, got shape {arr.shape}")
    if arr.shape[1] == GRASP_DIM:
        return np.ascontiguousarray(arr[:, 1:16], dtype=np.float32)
    if arr.shape[1] == PURE_POSE_DIM:
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise ValueError(f"Expected grasp width {GRASP_DIM} or {PURE_POSE_DIM}, got {arr.shape}")


def orthonormalize_rotations(rotations: np.ndarray) -> np.ndarray:
    """Project `(N, 3, 3)` matrices onto SO(3) via SVD (`det = +1`)."""
    rots = np.asarray(rotations, dtype=np.float64)
    if rots.size == 0:
        return np.zeros((0, 3, 3), dtype=np.float32)
    rots = rots.reshape(-1, 3, 3)
    u, _, vt = np.linalg.svd(rots)
    r = np.matmul(u, vt)
    neg = np.linalg.det(r) < 0.0
    if np.any(neg):
        u_fix = u[neg].copy()
        u_fix[:, :, -1] *= -1.0
        r[neg] = np.matmul(u_fix, vt[neg])
    return r.astype(np.float32)


def pinch_centers_from_poses(poses_15d: np.ndarray) -> np.ndarray:
    """Compute fingertip pinch centers `t + depth * R[:, :, 0]` in camera frame `(N, 3)`."""
    poses = extract_pure_poses(poses_15d)
    if len(poses) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    depths = poses[:, 2:3]  # (N, 1)
    rots = poses[:, 3:12].reshape(-1, 3, 3)  # (N, 3, 3)
    trans = poses[:, 12:15]  # (N, 3)
    return np.ascontiguousarray(trans + depths * rots[:, :, 0], dtype=np.float32)


def build_grasp_array(
    scores: np.ndarray,
    widths: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    *,
    heights: np.ndarray | float = DEFAULT_GRASP_HEIGHT,
    depths: np.ndarray | float = DEFAULT_GRASP_DEPTH,
    object_ids: np.ndarray | float = -1.0,
    orthonormalize: bool = True,
) -> np.ndarray:
    """Assemble a canonical `float32[N, 17]` GraspNet grasp array."""
    scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = len(scores_arr)
    if n == 0:
        return np.zeros((0, GRASP_DIM), dtype=np.float32)

    rots = np.asarray(rotations, dtype=np.float32).reshape(n, 3, 3)
    if orthonormalize:
        rots = orthonormalize_rotations(rots)

    out = np.empty((n, GRASP_DIM), dtype=np.float32)
    out[:, 0] = scores_arr
    out[:, 1] = np.broadcast_to(np.asarray(widths, dtype=np.float32), (n,))
    out[:, 2] = np.broadcast_to(np.asarray(heights, dtype=np.float32), (n,))
    out[:, 3] = np.broadcast_to(np.asarray(depths, dtype=np.float32), (n,))
    out[:, 4:13] = rots.reshape(n, 9)
    out[:, 13:16] = np.asarray(translations, dtype=np.float32).reshape(n, 3)
    out[:, 16] = np.broadcast_to(np.asarray(object_ids, dtype=np.float32), (n,))
    return out


def se3_to_graspnet(
    transforms_4x4: np.ndarray,
    scores: np.ndarray,
    widths: np.ndarray,
    *,
    spec: GripperFrameSpec = FRANKA_PANDA_SPEC,
    object_ids: np.ndarray | float = -1.0,
) -> np.ndarray:
    """Convert `(N, 4, 4)` SE(3) grasp poses to canonical GraspNet `float32[N, 17]`."""
    mats = np.asarray(transforms_4x4, dtype=np.float64)
    if mats.size == 0:
        return np.zeros((0, GRASP_DIM), dtype=np.float32)
    mats = mats.reshape(-1, 4, 4)

    basis = np.asarray(spec.basis_to_graspnet, dtype=np.float64).reshape(3, 3)
    rots_gn = orthonormalize_rotations(np.matmul(mats[:, :3, :3], basis[None, :, :])).astype(
        np.float64
    )
    trans_gn = mats[:, :3, 3] + (float(spec.tip_offset_m) - float(spec.depth)) * rots_gn[:, :, 0]
    w = np.clip(
        np.asarray(widths, dtype=np.float32).reshape(-1) * float(spec.width_scale)
        + float(spec.width_pad_m),
        0.0,
        float(spec.max_width),
    )
    return build_grasp_array(
        scores=scores,
        widths=w,
        rotations=rots_gn,
        translations=trans_gn,
        heights=spec.height,
        depths=spec.depth,
        object_ids=object_ids,
        orthonormalize=False,
    )


def _closing_basis(closing_axis: str) -> np.ndarray:
    return (
        R_FRANKA_TO_GRASPNET if closing_axis.lower() == "x" else R_Z_APPROACH_Y_CLOSING_TO_GRASPNET
    )


def franka_to_graspnet(
    transforms_4x4: np.ndarray,
    scores: np.ndarray,
    widths: np.ndarray,
    *,
    tip_offset_m: float = 0.10527,
    depth: float = DEFAULT_GRASP_DEPTH,
    max_width: float = 0.08,
    closing_axis: str = "x",
    object_ids: np.ndarray | float = -1.0,
) -> np.ndarray:
    """Convert Franka Panda `(N, 4, 4)` poses (+Z approach) to GraspNet `(N, 17)`."""
    spec = GripperFrameSpec(
        basis_to_graspnet=_closing_basis(closing_axis),
        tip_offset_m=tip_offset_m,
        depth=depth,
        max_width=max_width,
    )
    return se3_to_graspnet(transforms_4x4, scores, widths, spec=spec, object_ids=object_ids)


def robotiq_to_graspnet(
    transforms_4x4: np.ndarray,
    scores: np.ndarray,
    widths: np.ndarray,
    *,
    tip_offset_m: float = 0.145,
    depth: float = DEFAULT_GRASP_DEPTH,
    max_width: float = 0.085,
    closing_axis: str = "x",
    object_ids: np.ndarray | float = -1.0,
) -> np.ndarray:
    """Convert Robotiq 2F-85 `(N, 4, 4)` poses (+Z approach) to GraspNet `(N, 17)`."""
    spec = GripperFrameSpec(
        basis_to_graspnet=_closing_basis(closing_axis),
        tip_offset_m=tip_offset_m,
        depth=depth,
        max_width=max_width,
    )
    return se3_to_graspnet(transforms_4x4, scores, widths, spec=spec, object_ids=object_ids)


def graspnet_poses_to_se3(
    poses_15d: np.ndarray,
    *,
    basis_to_graspnet: np.ndarray = R_FRANKA_TO_GRASPNET,
    tip_offset_m: float = 0.10527,
) -> np.ndarray:
    """Exact inverse of `se3_to_graspnet`, mapping pure `(N, 15)` poses to `(N, 4, 4)`."""
    poses = extract_pure_poses(poses_15d)
    n = len(poses)
    if n == 0:
        return np.zeros((0, 4, 4), dtype=np.float32)

    basis = np.asarray(basis_to_graspnet, dtype=np.float64).reshape(3, 3)
    rots_gn = orthonormalize_rotations(poses[:, 3:12].reshape(n, 3, 3)).astype(np.float64)
    trans_src = (
        poses[:, 12:15].astype(np.float64)
        - (float(tip_offset_m) - poses[:, 2:3].astype(np.float64)) * rots_gn[:, :, 0]
    )
    mats = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    mats[:, :3, :3] = np.matmul(rots_gn, basis.T[None, :, :])
    mats[:, :3, 3] = trans_src
    return mats.astype(np.float32)


def graspnet_poses_to_franka(
    poses_15d: np.ndarray,
    *,
    tip_offset_m: float = 0.10527,
    closing_axis: str = "x",
) -> np.ndarray:
    """Map pure GraspNet `(N, 15)` poses to Franka Panda `(N, 4, 4)` poses."""
    return graspnet_poses_to_se3(
        poses_15d, basis_to_graspnet=_closing_basis(closing_axis), tip_offset_m=tip_offset_m
    )


def graspnet_poses_to_robotiq(
    poses_15d: np.ndarray,
    *,
    tip_offset_m: float = 0.145,
    closing_axis: str = "x",
) -> np.ndarray:
    """Map pure GraspNet `(N, 15)` poses to Robotiq 2F-85 `(N, 4, 4)` poses."""
    return graspnet_poses_to_se3(
        poses_15d, basis_to_graspnet=_closing_basis(closing_axis), tip_offset_m=tip_offset_m
    )
