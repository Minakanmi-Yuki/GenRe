"""GPG / Dex-Net 2.0 single-view antipodal & collision-free analytic scorer.

References:
    - ten Pas & Platt, "Using Geometry to Detect Grasp Poses in 3D Point Clouds" (GPG), ISRR 2017.
    - Mahler et al., "Dex-Net 2.0: Deep Learning to Plan Robust Grasps with Synthetic
      Point Clouds and Analytic Grasp Metrics", RSS 2017.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from genre.core.paths import AssetPaths, load_paths
from genre.core.pose import pinch_centers_from_poses
from genre.datasets.obs import FrameObservation, estimate_normals_pca_torch, voxel_downsample_torch
from genre.models.base import BaseScorer, register_scorer


def _resolve_obs(context: dict[str, Any], paths: AssetPaths) -> FrameObservation:
    obs = context.get("obs")
    if obs is not None:
        return obs
    from genre.core.registry import get_dataset

    backend = get_dataset(str(context.get("dataset", "graspnet1b")), paths=paths)
    return backend.load_frame_observation(
        int(context["scene_id"]),
        int(context["frame_id"]),
        str(context["camera"]),
        scene_poses_cache=context.get("scene_poses_cache"),
    )


def _nearest_object_com_dist(
    poses_15d: np.ndarray, obs: FrameObservation, device: torch.device
) -> Tensor:
    seg_objs = obs.segmented_objects(min_points=16)
    if not seg_objs:
        return torch.zeros((len(poses_15d),), dtype=torch.float32, device=device)
    pinch_np = pinch_centers_from_poses(poses_15d)
    obj_cents = np.stack([o.centroid_cam for o in seg_objs], axis=0)
    d2 = np.sum((pinch_np[:, None, :] - obj_cents[None, :, :]) ** 2, axis=-1)
    return torch.from_numpy(np.sqrt(np.min(d2, axis=1)).astype(np.float32)).to(device)


@dataclass(frozen=True)
class _GPGConfig:
    voxel_size: float = 0.004
    voxel_size_cd: float = 0.01
    contact_band_m: float = 0.012
    com_weight: float = 1.5
    inlier_weight: float = 0.15
    collision_penalty: float = 4.0
    collision_thresh: float = 0.01


_GPG_PARAM_KEYS: frozenset[str] = frozenset(_GPGConfig.__dataclass_fields__)


@register_scorer("gpg_antipodal")
class GPGAntipodalScorer(BaseScorer):
    """Zero-training scorer combining antipodal friction cones, CoM arm, and collision IoU."""

    def __init__(
        self,
        *,
        mode: str = "analytic",
        device: str | torch.device | None = None,
        paths: AssetPaths | None = None,
        **params: Any,
    ) -> None:
        self.mode = str(mode).strip().lower()
        if self.mode != "analytic":
            raise ValueError(f"GPGAntipodalScorer only supports mode='analytic', got {mode!r}")
        unknown = sorted(set(params) - _GPG_PARAM_KEYS)
        if unknown:
            raise TypeError(f"GPGAntipodalScorer got unexpected keyword argument(s): {unknown}")
        cfg = _GPGConfig(**{k: float(v) for k, v in params.items()})
        self.voxel_size = cfg.voxel_size
        self.voxel_size_cd = cfg.voxel_size_cd
        self.contact_band_m = cfg.contact_band_m
        self.com_weight = cfg.com_weight
        self.inlier_weight = cfg.inlier_weight
        self.collision_penalty = cfg.collision_penalty
        self.collision_thresh = cfg.collision_thresh
        self.paths = paths or load_paths()
        self.device = (
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )

    @torch.no_grad()
    def _collision_iou(self, poses_t: Tensor, ws_pts: Tensor, chunk_size: int = 512) -> Tensor:
        n = poses_t.shape[0]
        if n == 0 or ws_pts.numel() == 0:
            return torch.zeros((n,), dtype=torch.float32, device=poses_t.device)
        pts_cd = voxel_downsample_torch(ws_pts, self.voxel_size_cd)
        if pts_cd.shape[0] == 0:
            return torch.zeros((n,), dtype=torch.float32, device=poses_t.device)

        finger_width, depth_base, app = 0.01, 0.02, 0.05
        inv_vox3 = 1.0 / (self.voxel_size_cd**3)
        ious = torch.empty((n,), dtype=torch.float32, device=poses_t.device)
        for st in range(0, n, chunk_size):
            g = poses_t[st : st + chunk_size]
            widths, heights, depths = g[:, 0:1], g[:, 1:2], g[:, 2:3]
            r, t = g[:, 3:12].view(-1, 3, 3), g[:, 12:15]
            targets = torch.matmul(pts_cd.unsqueeze(0) - t.unsqueeze(1), r)
            tx, ty, tz = targets[:, :, 0], targets[:, :, 1], targets[:, :, 2]

            m1 = (tz > -heights * 0.5) & (tz < heights * 0.5)
            m2 = (tx > -depth_base) & (tx < depths)
            m3 = ty > -(widths * 0.5 + finger_width)
            m4 = ty < -widths * 0.5
            m5 = ty < (widths * 0.5 + finger_width)
            m6 = ty > widths * 0.5
            m7 = (tx <= -depth_base) & (tx > -(depth_base + finger_width))
            m8 = (tx <= -(depth_base + finger_width)) & (tx > -(depth_base + finger_width + app))
            occ = (
                (m1 & m2 & m3 & m4)
                | (m1 & m2 & m5 & m6)
                | (m1 & m3 & m5 & m7)
                | (m1 & m3 & m5 & m8)
            )
            finger_len = (depths + depth_base).clamp_min(0.01)
            vol = (
                2.0 * heights * finger_len * finger_width
                + heights * (widths + 2.0 * finger_width) * (finger_width + app)
            ).squeeze(-1) * inv_vox3
            ious[st : st + len(g)] = occ.sum(dim=1).float() / (vol + 1e-6)
        return ious

    def _score_chunk(
        self,
        g: Tensor,
        fg_pts: Tensor,
        fg_normals: Tensor,
        *,
        com_dist: Tensor,
        col_iou: Tensor,
    ) -> Tensor:
        widths, heights = g[:, 0:1].clamp_min(0.01), g[:, 1:2].clamp_min(0.01)
        depths = g[:, 2:3]
        rots, trans = g[:, 3:12].view(-1, 3, 3), g[:, 12:15]
        loc = torch.matmul(fg_pts.unsqueeze(0) - trans.unsqueeze(1), rots)
        lx, ly, lz = loc[:, :, 0], loc[:, :, 1], loc[:, :, 2]

        in_box = (
            (lx >= -0.02)
            & (lx <= depths)
            & (ly.abs() <= 0.5 * widths)
            & (lz.abs() <= 0.5 * heights)
        )
        n_in = in_box.sum(dim=1).float()
        ly_min = torch.where(in_box, ly, torch.full_like(ly, 1e3)).min(dim=1).values
        ly_max = torch.where(in_box, ly, torch.full_like(ly, -1e3)).max(dim=1).values
        left_zone = in_box & (ly <= ly_min.unsqueeze(1) + self.contact_band_m)
        right_zone = in_box & (ly >= ly_max.unsqueeze(1) - self.contact_band_m)

        n_dot_y = torch.matmul(fg_normals.unsqueeze(0), rots[:, :, 1:2]).squeeze(-1)
        l_cos = torch.where(left_zone, -n_dot_y, torch.full_like(n_dot_y, -1.0)).max(dim=1).values
        r_cos = torch.where(right_zone, n_dot_y, torch.full_like(n_dot_y, -1.0)).max(dim=1).values
        antipodal = torch.where(
            (left_zone.sum(dim=1) > 0) & (right_zone.sum(dim=1) > 0),
            torch.minimum(l_cos, r_cos),
            torch.full_like(l_cos, -1.0),
        )
        center_err = (0.5 * (ly_min + ly_max)).abs() / (0.5 * widths.squeeze(-1))
        center_err = torch.where(n_in > 0, center_err.clamp_max(1.5), torch.full_like(n_in, 1.5))
        coll_pen = torch.where(
            col_iou > self.collision_thresh,
            self.collision_penalty * (1.0 + col_iou.clamp_max(1.0)),
            0.5 * col_iou / max(self.collision_thresh, 1e-4),
        )
        empty_pen = torch.where(n_in < 5.0, torch.full_like(n_in, 2.0), torch.zeros_like(n_in))
        return (
            antipodal
            + self.inlier_weight * torch.log1p(n_in)
            - 0.35 * center_err
            - self.com_weight * com_dist
            - coll_pen
            - empty_pen
        )

    @torch.no_grad()
    def _score_pure_frame(self, poses_15d: np.ndarray, context: dict[str, Any]) -> np.ndarray:
        obs = _resolve_obs(context, self.paths)
        n = len(poses_15d)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)

        fg_np = obs.foreground_points()
        ws_np = obs.scene_points(workspace_margin=0.04)
        if len(fg_np) < 3:
            return np.zeros((n,), dtype=np.float32)

        dev = self.device
        fg_pts = voxel_downsample_torch(torch.from_numpy(fg_np).to(dev), self.voxel_size)
        ws_pts = torch.from_numpy(ws_np).to(dev)
        if fg_pts.shape[0] < 3:
            return np.zeros((n,), dtype=np.float32)
        if fg_pts.shape[0] > 3072:
            rng = np.random.default_rng(obs.scene_id * 1000 + obs.frame_id)
            pick = torch.from_numpy(rng.choice(fg_pts.shape[0], size=3072, replace=False)).to(dev)
            fg_pts = fg_pts[pick]

        fg_normals = estimate_normals_pca_torch(fg_pts, k=20)
        com_dist = _nearest_object_com_dist(poses_15d, obs, dev)
        poses_t = torch.from_numpy(poses_15d).to(dev)
        col_iou = self._collision_iou(poses_t, ws_pts)

        scores = torch.empty((n,), dtype=torch.float32, device=dev)
        for st in range(0, n, 512):
            ed = min(n, st + 512)
            scores[st:ed] = self._score_chunk(
                poses_t[st:ed],
                fg_pts,
                fg_normals,
                com_dist=com_dist[st:ed],
                col_iou=col_iou[st:ed],
            )
        return scores.cpu().numpy()
