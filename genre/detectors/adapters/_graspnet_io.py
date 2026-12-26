"""Shared GraspNet-1Billion frame I/O and GPU collision helpers for detector runners."""

from __future__ import annotations

import collections.abc
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as scio
from PIL import Image


def install_torch_six_shim() -> None:
    """Provide `torch._six.container_abcs` for PyTorch 1.x upstream repos on PyTorch 2.x."""
    if "torch._six" not in sys.modules:
        mod = types.ModuleType("torch._six")
        mod.container_abcs = collections.abc
        sys.modules["torch._six"] = mod


def load_frame_rgbd(
    graspnet_root: Path,
    camera: str,
    scene_id: int,
    frame_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Load `(rgb_uint8, depth_raw, label_mask, intrinsic_3x3, factor_depth)`."""
    scene_dir = graspnet_root / "scenes" / f"scene_{scene_id:04d}" / camera
    rgb = np.asarray(Image.open(scene_dir / "rgb" / f"{frame_id:04d}.png"), dtype=np.uint8)
    depth = np.asarray(Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"))
    mask = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
    meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
    intrinsic = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
    factor_depth = float(meta["factor_depth"].squeeze())
    return rgb, depth, mask, intrinsic, factor_depth


def load_workspace_mask(
    graspnet_root: Path,
    camera: str,
    scene_id: int,
    frame_id: int,
) -> np.ndarray:
    """Load the official workspace mask PNG (or an all-true fallback if absent)."""
    scene_dir = graspnet_root / "scenes" / f"scene_{scene_id:04d}" / camera
    ws_path = scene_dir / "workspace_mask" / f"{frame_id:04d}.png"
    if ws_path.is_file():
        return np.asarray(Image.open(ws_path)) > 0
    return np.ones((720, 1280), dtype=bool)


def depth_to_point_cloud(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    factor_depth: float,
    *,
    organized: bool = True,
) -> np.ndarray:
    """Back-project depth map to camera-frame XYZ (meters)."""
    h, w = depth.shape
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    z = depth.astype(np.float32) / float(factor_depth)
    xmap, ymap = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (xmap - cx) * z / fx
    y = (ymap - cy) * z / fy
    cloud = np.stack([x, y, z], axis=-1)
    return cloud if organized else cloud.reshape(-1, 3)


def sample_point_cloud(
    points: np.ndarray,
    num_point: int,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample `num_point` points (with replacement when short)."""
    n = len(points)
    gen = np.random.default_rng(0) if rng is None else rng
    if n >= num_point:
        idxs = gen.choice(n, num_point, replace=False)
    elif n > 0:
        idxs1 = np.arange(n, dtype=np.int64)
        idxs2 = gen.choice(n, num_point - n, replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
    else:
        return np.zeros((num_point, 3), dtype=np.float32), np.zeros((num_point,), dtype=np.int64)
    return points[idxs].astype(np.float32, copy=False), idxs


def voxel_downsample_gpu(scene_points: np.ndarray, voxel_size: float, device: Any) -> Any:
    """Exact GPU centroid voxel downsampling matching Open3D's grid indexing."""
    import torch

    pts = torch.from_numpy(np.ascontiguousarray(scene_points, dtype=np.float32)).to(device=device)
    if pts.numel() == 0:
        return pts.reshape(0, 3)
    pmin = pts.min(dim=0, keepdim=True).values
    coords = torch.floor((pts - pmin) / float(voxel_size)).to(torch.int64)
    dims = coords.max(dim=0).values + 1
    keys = (coords[:, 0] * dims[1] + coords[:, 1]) * dims[2] + coords[:, 2]
    uniq, inv = torch.unique(keys, return_inverse=True)
    n_vox = uniq.shape[0]
    sums = torch.zeros((n_vox, 3), device=device, dtype=torch.float32)
    counts = torch.zeros((n_vox, 1), device=device, dtype=torch.float32)
    sums.index_add_(0, inv, pts)
    counts.index_add_(0, inv, torch.ones((pts.shape[0], 1), device=device, dtype=torch.float32))
    return sums / counts


def _collision_iou_chunk(
    grasps: Any,
    pts: Any,
    *,
    inv_vox3: float,
    app: float,
    finger_width: float,
    finger_length: float,
) -> Any:
    import torch

    t = grasps[:, 13:16]
    r = grasps[:, 4:13].view(-1, 3, 3)
    heights = grasps[:, 2:3]
    depths = grasps[:, 3:4]
    widths = grasps[:, 1:2]

    targets = torch.matmul(pts.unsqueeze(0) - t.unsqueeze(1), r)
    tx, ty, tz = targets[:, :, 0], targets[:, :, 1], targets[:, :, 2]

    in_h = (tz > -heights * 0.5) & (tz < heights * 0.5)
    in_finger_x = (tx > depths - finger_length) & (tx < depths)
    in_left_y = ty > -(widths * 0.5 + finger_width)
    in_right_y = ty < (widths * 0.5 + finger_width)
    left = in_h & in_finger_x & in_left_y & (ty < -widths * 0.5)
    right = in_h & in_finger_x & in_right_y & (ty > widths * 0.5)
    bottom = (
        in_h
        & in_left_y
        & in_right_y
        & (tx <= depths - finger_length)
        & (tx > depths - finger_length - finger_width)
    )
    shifting = (
        in_h
        & in_left_y
        & in_right_y
        & (tx <= depths - finger_length - finger_width)
        & (tx > depths - finger_length - finger_width - app)
    )
    global_mask = left | right | bottom | shifting

    lr_vol = (heights * finger_length * finger_width * inv_vox3).view(-1)
    bot_vol = (heights * (widths + 2.0 * finger_width) * finger_width * inv_vox3).view(-1)
    sh_vol = (heights * (widths + 2.0 * finger_width) * app * inv_vox3).view(-1)
    vol = lr_vol * 2.0 + bot_vol + sh_vol
    return global_mask.sum(dim=1).float() / (vol + 1e-6)


def model_free_collision_detect_gpu(
    grasps: np.ndarray,
    scene_points: np.ndarray,
    *,
    device: Any,
    voxel_size: float = 0.01,
    approach_dist: float = 0.05,
    collision_thresh: float = 0.01,
    finger_dims: tuple[float, float] = (0.01, 0.06),
    chunk_size: int = 256,
) -> np.ndarray:
    """GPU equivalent of GraspNet's `ModelFreeCollisionDetector.detect`."""
    import torch

    finger_width, finger_length = finger_dims
    n_grasps = len(grasps)
    if n_grasps == 0 or collision_thresh <= 0:
        return np.zeros((n_grasps,), dtype=bool)
    pts = voxel_downsample_gpu(scene_points, voxel_size, device)
    if pts.shape[0] == 0:
        return np.zeros((n_grasps,), dtype=bool)

    app = max(float(approach_dist), float(finger_width))
    inv_vox3 = 1.0 / (float(voxel_size) ** 3)
    g_all = torch.from_numpy(np.asarray(grasps, dtype=np.float32)).to(device=device)
    out_mask = np.zeros((n_grasps,), dtype=bool)
    for start in range(0, n_grasps, chunk_size):
        g = g_all[start : start + chunk_size]
        iou = _collision_iou_chunk(
            g,
            pts,
            inv_vox3=inv_vox3,
            app=app,
            finger_width=finger_width,
            finger_length=finger_length,
        )
        out_mask[start : start + len(g)] = (iou > collision_thresh).detach().cpu().numpy()
    return out_mask
