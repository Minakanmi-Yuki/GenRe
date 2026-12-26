"""Multi-dataset scene observation loader and frame state container.

Delegates all Numba/NumPy/PyTorch geometry, depth-bounds, voxelization, and PCA
normal kernels to `genre.kernels.obs_ops` (single source of truth).

Supports:
- `graspnet1b`: 256 frames/scene with `depth/`, `label/`, `camK.npy` (or `meta/`),
  `camera_poses.npy`, and `cam0_wrt_table.npy`.
- `graspclutter6d`: 13 frames/scene in native BOP layout (`scene_camera.json`,
  `depth/{img_id:06d}.png`, `rgb/{img_id:06d}.{png,jpg}`), handling all 4
  calibrated sensors (`d415`/`realsense` `factor_depth=1000.0`, `kinect`/`zivid`
  `factor_depth=10000.0`), 3/4-channel mask normalization, and zero-mask
  full-scene clouds for evaluators.
"""

from __future__ import annotations

import json
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as scio
import torch
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

from genre.core.paths import GRASPNET1B_CAMERAS, AssetPaths, load_paths, normalize_camera
from genre.kernels import obs_ops
from genre.kernels.obs_ops import (
    _DEPTH_MAX_M,
    _DEPTH_MIN_M,
    _extract_valid_cloud_numpy,
    _filter_tabletop_axis_shortcircuit,
    _get_gpu_ray_vectors,
    _integer_depth_bounds,
    _normalized_ray_grid,
    _normalized_ray_vectors,
    _precompute_depth_seg_numba,
    _valid_depth_mask,
    _voxelize_points_numpy,
    backproject_depth,
    estimate_normals_pca_torch,
    voxel_downsample_torch,
)

_GC6D_FRAMES_PER_SCENE = 13

__all__ = [
    "FrameObservation",
    "SegmentedObject",
    "_DEPTH_MAX_M",
    "_DEPTH_MIN_M",
    "_get_gpu_ray_vectors",
    "_integer_depth_bounds",
    "_normalized_ray_grid",
    "_normalized_ray_vectors",
    "_valid_depth_mask",
    "backproject_depth",
    "estimate_normals_pca_torch",
    "foreground_points_torch",
    "gc6d_camera_to_img_offset",
    "load_frame_observation",
    "load_scene_poses",
    "scene_points_torch",
    "voxel_downsample_torch",
]


def gc6d_camera_to_img_offset(camera: str) -> int:
    """Delegate GraspClutter6D camera index offset mapping to `genre.kernels.ap_eval.gc6d`."""
    from genre.kernels.ap_eval.gc6d import camera_to_img_offset

    return camera_to_img_offset(camera)


def _normalize_seg_mask(mask: np.ndarray | None) -> np.ndarray | None:
    """Collapse 1-channel or 3/4-channel mask images into contiguous 2-D `(H, W)` arrays."""
    if mask is None:
        return None
    if mask.ndim == 2:
        return np.ascontiguousarray(mask)
    if mask.ndim == 3:
        if mask.shape[2] == 1:
            return np.ascontiguousarray(mask[:, :, 0])
        rgb = mask[:, :, :3]
        if np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(
            rgb[:, :, 0], rgb[:, :, 2]
        ):
            return np.ascontiguousarray(rgb[:, :, 0])
        return np.ascontiguousarray(rgb.max(axis=2))
    raise ValueError(f"Expected 2-D or 3-D seg_mask, got shape {mask.shape}")


def _read_png_unchanged(path: Path) -> np.ndarray:
    if cv2 is not None:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is not None:
            return arr
    return np.asarray(Image.open(path))


@dataclass
class SegmentedObject:
    """Single foreground object cloud in camera coordinates."""

    seg_id: int
    points_cam: np.ndarray  # float32[M_i, 3]
    centroid_cam: np.ndarray  # float32[3]


def _objects_from_buckets(obj_flat: np.ndarray, offsets: np.ndarray) -> list[SegmentedObject]:
    objs: list[SegmentedObject] = []
    for uid in range(1, 256):
        st, ed = int(offsets[uid]), int(offsets[uid + 1])
        if ed > st:
            pts = np.ascontiguousarray(obj_flat[st:ed], dtype=np.float32)
            objs.append(
                SegmentedObject(
                    seg_id=uid,
                    points_cam=pts,
                    centroid_cam=pts.mean(axis=0).astype(np.float32),
                )
            )
    return objs


def _split_segmented_objects_stable(
    fg_pts: np.ndarray,
    fg_ids: np.ndarray,
    min_points: int,
) -> list[SegmentedObject]:
    if len(fg_pts) == 0:
        return []
    order = np.argsort(fg_ids, kind="stable")
    s_ids = fg_ids[order]
    s_pts = fg_pts[order]
    changes = np.flatnonzero(s_ids[1:] != s_ids[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(s_ids)]))
    objs: list[SegmentedObject] = []
    for st, ed in zip(starts.tolist(), ends.tolist(), strict=True):
        uid = int(s_ids[st])
        if uid <= 0 or (ed - st) < int(min_points):
            continue
        pts = np.ascontiguousarray(s_pts[st:ed], dtype=np.float32)
        objs.append(
            SegmentedObject(
                seg_id=uid,
                points_cam=pts,
                centroid_cam=pts.mean(axis=0).astype(np.float32),
            )
        )
    return objs


def _collect_ipc_pack_items(
    state: dict[str, Any],
) -> tuple[list[tuple[str, str, np.ndarray]], dict[str, Any] | None]:
    pack_items: list[tuple[str, str, np.ndarray]] = []
    for attr in ("_depth", "_seg_mask"):
        arr = state.get(attr)
        if isinstance(arr, np.ndarray) and arr.nbytes >= 32768 and not arr.dtype.hasobject:
            pack_items.append(("attr", attr, np.ascontiguousarray(arr)))
    cache = state.get("_cache")
    if not (isinstance(cache, dict) and cache):
        return pack_items, None
    for k, v in cache.items():
        if isinstance(v, np.ndarray) and v.nbytes >= 32768 and not v.dtype.hasobject:
            pack_items.append(("cache", str(k), np.ascontiguousarray(v)))
    return pack_items, dict(cache)


@dataclass
class FrameObservation:
    """Single-frame calibrated RGB-D observation for GraspNet-1B and GraspClutter6D."""

    scene_id: int
    frame_id: int
    camera: str
    depth: InitVar[np.ndarray | None] = None
    seg_mask: InitVar[np.ndarray | None] = None
    intrinsic: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    factor_depth: float = 1000.0
    cam_pose: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    align_mat: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    rgb_path: Path | None = None
    dataset: str = "graspnet1b"
    _depth_path: Path | None = None
    _seg_mask_path: Path | None = None
    _cache: dict[str, Any] = field(default_factory=dict)
    _depth: np.ndarray | None = field(default=None, init=False, repr=False)
    _seg_mask: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(
        self,
        depth: np.ndarray | None,
        seg_mask: np.ndarray | None,
    ) -> None:
        self.scene_id = int(self.scene_id)
        self.frame_id = int(self.frame_id)
        self.factor_depth = float(self.factor_depth)
        self._depth = depth
        self._seg_mask = _normalize_seg_mask(seg_mask)

    def __repr__(self) -> str:
        return (
            f"FrameObservation(dataset={self.dataset!r}, scene_id={self.scene_id}, "
            f"frame_id={self.frame_id}, camera={self.camera!r}, "
            f"depth_loaded={self._depth is not None}, seg_loaded={self._seg_mask is not None})"
        )

    def __getstate__(self) -> dict[str, Any]:
        """Pack large NumPy arrays into one uint8 Torch buffer for zero-copy `/dev/shm` IPC."""
        state = dict(self.__dict__)
        pack_items, cache_copy = _collect_ipc_pack_items(state)
        if not pack_items:
            return state
        meta: list[tuple[str, str, int, int, str, tuple[int, ...]]] = []
        off = 0
        for kind, key, arr in pack_items:
            off = (off + 15) & ~15
            nb = int(arr.nbytes)
            meta.append((kind, key, off, nb, arr.dtype.str, tuple(int(s) for s in arr.shape)))
            off += nb
        buf = torch.empty((off,), dtype=torch.uint8)
        np_buf = buf.numpy()
        for (kind, key, arr), (_, _, st, nb, _, _) in zip(pack_items, meta, strict=True):
            if nb > 0:
                np_buf[st : st + nb] = arr.view(np.uint8).ravel()
            if kind == "attr":
                state[key] = None
            elif cache_copy is not None:
                cache_copy.pop(key, None)
        if cache_copy is not None:
            state["_cache"] = cache_copy
        state["_ipc_shm_buf"] = buf
        state["_ipc_shm_meta"] = meta
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        buf = state.pop("_ipc_shm_buf", None)
        meta = state.pop("_ipc_shm_meta", None)
        self.__dict__.update(state)
        if buf is not None and meta:
            np_buf = buf.numpy()
            for kind, key, st, nb, dtype_str, shape in meta:
                arr = np_buf[st : st + nb].view(np.dtype(dtype_str)).reshape(shape)
                if kind == "attr":
                    setattr(self, key, arr)
                else:
                    self._cache[key] = arr

    def _get_depth(self) -> np.ndarray:
        if self._depth is None:
            if self._depth_path is None:
                raise RuntimeError("FrameObservation.depth is unavailable (no `_depth_path`).")
            self._depth = _read_png_unchanged(self._depth_path)
        return self._depth

    def _set_depth(self, value: np.ndarray | None) -> None:
        self._depth = value

    def _get_seg_mask(self) -> np.ndarray:
        if self._seg_mask is None:
            if self._seg_mask_path is None:
                raise RuntimeError(
                    "FrameObservation.seg_mask is unavailable (no `_seg_mask_path`)."
                )
            self._seg_mask = _normalize_seg_mask(_read_png_unchanged(self._seg_mask_path))
        assert self._seg_mask is not None
        return self._seg_mask

    def _set_seg_mask(self, value: np.ndarray | None) -> None:
        self._seg_mask = _normalize_seg_mask(value)

    @property
    def table_from_cam(self) -> np.ndarray:
        """4x4 homogeneous transform mapping camera frame -> tabletop/world frame."""
        if "table_from_cam" not in self._cache:
            self._cache["table_from_cam"] = np.dot(self.align_mat, self.cam_pose).astype(np.float32)
        return self._cache["table_from_cam"]

    @property
    def camera_to_table(self) -> np.ndarray:
        """Alias for `table_from_cam`."""
        return self.table_from_cam

    @property
    def organized_cloud(self) -> np.ndarray:
        if "organized_cloud" not in self._cache:
            self._cache["organized_cloud"] = backproject_depth(
                self.depth, self.intrinsic, self.factor_depth, organized=True
            )
        return self._cache["organized_cloud"]

    @property
    def valid_mask(self) -> np.ndarray:
        if "valid_mask" not in self._cache:
            self._cache["valid_mask"] = _valid_depth_mask(self.depth, self.factor_depth)
        return self._cache["valid_mask"]

    def _valid_cloud_and_seg(self) -> tuple[np.ndarray, np.ndarray]:
        if "_valid_cloud" not in self._cache:
            self._cache["_valid_cloud"] = _extract_valid_cloud_numpy(
                self.depth, self.seg_mask, self.intrinsic, self.factor_depth
            )
        return self._cache["_valid_cloud"]

    def _run_fused_precompute(
        self, *, workspace_margin: float, include_objects: bool, min_obj_points: int
    ) -> bool:
        if obs_ops.njit is None:
            return False
        depth = self.depth
        seg_mask = self.seg_mask
        if not (
            np.issubdtype(depth.dtype, np.integer)
            and seg_mask.dtype == np.uint8
            and seg_mask.ndim == 2
        ):
            return False
        h, w = depth.shape
        fx, fy = float(self.intrinsic[0, 0]), float(self.intrinsic[1, 1])
        cx, cy = float(self.intrinsic[0, 2]), float(self.intrinsic[1, 2])
        u_1d, v_1d = _normalized_ray_vectors(h, w, fx, fy, cx, cy)
        lo_raw, hi_raw = _integer_depth_bounds(self.factor_depth)
        t_tc = self.table_from_cam
        scene_pts, fg_pts, obj_flat, offsets = _precompute_depth_seg_numba(
            np.ascontiguousarray(depth),
            np.ascontiguousarray(seg_mask),
            u_1d,
            v_1d,
            (lo_raw, hi_raw, np.float32(self.factor_depth)),
            (
                np.ascontiguousarray(t_tc[:3, :3], dtype=np.float32),
                np.ascontiguousarray(t_tc[:3, 3], dtype=np.float32),
                np.float32(workspace_margin),
            ),
            bool(include_objects),
        )
        self._cache[f"scene_pts_{workspace_margin:.4f}"] = scene_pts
        self._cache["fg_pts"] = fg_pts
        if include_objects:
            all_objs = _objects_from_buckets(obj_flat, offsets)
            self._cache["seg_objs_all"] = all_objs
            min_p = int(min_obj_points)
            self._cache[f"seg_objs_{min_p}"] = (
                all_objs if min_p <= 1 else [o for o in all_objs if len(o.points_cam) >= min_p]
            )
        return True

    def _try_subset_cached_scene(self, margin: float, key: str) -> np.ndarray | None:
        if margin <= 0.0 or "fg_pts" not in self._cache:
            return None
        for c_key, c_pts in list(self._cache.items()):
            if not c_key.startswith("scene_pts_"):
                continue
            try:
                c_margin = float(c_key[len("scene_pts_") :])
            except ValueError:
                continue
            if c_margin >= margin and c_margin > 0.0:
                res = _filter_tabletop_axis_shortcircuit(
                    c_pts, self._cache["fg_pts"], self.table_from_cam, margin
                )
                self._cache[key] = res
                return res
        return None

    def scene_points(self, *, workspace_margin: float = 0.04) -> np.ndarray:
        """Return camera-frame XYZ points (uncropped when `margin<=0` or zero-mask)."""
        m = float(workspace_margin)
        key = f"scene_pts_{m:.4f}"
        if key in self._cache:
            return self._cache[key]
        subset = self._try_subset_cached_scene(m, key)
        if subset is not None:
            return subset
        if (
            self._depth is not None
            and self._seg_mask is not None
            and "_valid_cloud" not in self._cache
            and self._run_fused_precompute(
                workspace_margin=m, include_objects=False, min_obj_points=32
            )
        ):
            return self._cache[key]

        all_pts, seg_valid = self._valid_cloud_and_seg()
        if len(all_pts) == 0 or m <= 0.0:
            res = np.ascontiguousarray(all_pts, dtype=np.float32).reshape(-1, 3)
        else:
            fg_pts = self._cache.get("fg_pts")
            if fg_pts is None:
                fg_mask = seg_valid > 0
                fg_pts = (
                    np.ascontiguousarray(all_pts[fg_mask], dtype=np.float32)
                    if np.any(fg_mask)
                    else np.zeros((0, 3), dtype=np.float32)
                )
                self._cache["fg_pts"] = fg_pts
            res = _filter_tabletop_axis_shortcircuit(all_pts, fg_pts, self.table_from_cam, m)
        self._cache[key] = res
        return res

    def foreground_points(self) -> np.ndarray:
        """Return valid camera-frame foreground XYZ points (`seg_mask > 0`)."""
        if "fg_pts" not in self._cache:
            all_pts, seg_valid = self._valid_cloud_and_seg()
            fg_mask = seg_valid > 0
            self._cache["fg_pts"] = (
                np.ascontiguousarray(all_pts[fg_mask], dtype=np.float32)
                if np.any(fg_mask)
                else np.zeros((0, 3), dtype=np.float32)
            )
        return self._cache["fg_pts"]

    def segmented_objects(self, *, min_points: int = 32) -> list[SegmentedObject]:
        """Extract per-object camera-frame point clouds for `seg_mask > 0`."""
        min_p = int(min_points)
        key = f"seg_objs_{min_p}"
        if key in self._cache:
            return self._cache[key]
        if "seg_objs_all" not in self._cache:
            all_pts, seg_valid = self._valid_cloud_and_seg()
            fg_mask = seg_valid > 0
            self._cache["seg_objs_all"] = (
                _split_segmented_objects_stable(all_pts[fg_mask], seg_valid[fg_mask], 1)
                if np.any(fg_mask)
                else []
            )
        all_objs: list[SegmentedObject] = self._cache["seg_objs_all"]
        objs = all_objs if min_p <= 1 else [o for o in all_objs if len(o.points_cam) >= min_p]
        self._cache[key] = objs
        return objs

    def object_points(self, seg_id: int) -> np.ndarray:
        """Return camera-frame XYZ points belonging to instance `seg_id`."""
        target = int(seg_id)
        for obj in self.segmented_objects(min_points=1):
            if obj.seg_id == target:
                return obj.points_cam
        return np.zeros((0, 3), dtype=np.float32)

    def cached_voxel_points(
        self,
        *,
        voxel_size: float,
        workspace_margin: float = 0.0,
        mode: str = "round",
    ) -> np.ndarray | None:
        """Return precomputed voxelized scene cloud if cached, else `None`."""
        m_str = mode.strip().lower()
        prefix = "vox" if m_str == "round" else f"vox_{m_str}"
        return self._cache.get(f"{prefix}_{float(workspace_margin):.4f}_{float(voxel_size):.6f}")

    def voxelized_scene_points(
        self,
        *,
        voxel_size: float = 0.005,
        workspace_margin: float = 0.0,
        mode: str = "round",
    ) -> np.ndarray:
        """Return (computing and caching if needed) voxelized camera-frame scene points."""
        cached = self.cached_voxel_points(
            voxel_size=voxel_size, workspace_margin=workspace_margin, mode=mode
        )
        if cached is not None:
            return cached
        self.precompute_voxels(
            voxel_size=voxel_size,
            workspace_margin=workspace_margin,
            mode=mode,
            release_raw_arrays=False,
        )
        out = self.cached_voxel_points(
            voxel_size=voxel_size, workspace_margin=workspace_margin, mode=mode
        )
        assert out is not None
        return out

    def _drop_raw_if_requested(self, release_raw_arrays: bool) -> None:
        self._cache.pop("organized_cloud", None)
        self._cache.pop("valid_mask", None)
        self._cache.pop("_valid_cloud", None)
        if not release_raw_arrays:
            return
        if self._depth_path is not None:
            self._depth = None
        if self._seg_mask_path is not None:
            self._seg_mask = None

    def precompute_voxels(
        self,
        *,
        voxel_size: float = 0.005,
        workspace_margin: float = 0.0,
        mode: str = "round",
        release_raw_arrays: bool = True,
    ) -> FrameObservation:
        """Cache compact voxel-centroid scene cloud and optionally release raw arrays."""
        vs, m = float(voxel_size), float(workspace_margin)
        m_str = mode.strip().lower()
        if m_str not in ("round", "floor"):
            raise ValueError(f"Unknown voxel mode {mode!r}; expected 'round' or 'floor'.")
        prefix = "vox" if m_str == "round" else f"vox_{m_str}"
        key = f"{prefix}_{m:.4f}_{vs:.6f}"
        if key not in self._cache:
            pts = self.scene_points(workspace_margin=m)
            self._cache[key] = _voxelize_points_numpy(pts, vs, mode=m_str)
        if m > 0.0:
            self._cache.pop(f"scene_pts_{m:.4f}", None)
            if release_raw_arrays:
                self._cache.pop("fg_pts", None)
        self._drop_raw_if_requested(release_raw_arrays)
        return self

    def precompute(
        self,
        *,
        workspace_margin: float = 0.04,
        include_objects: bool = True,
        min_obj_points: int = 32,
        release_raw_arrays: bool = True,
    ) -> FrameObservation:
        """Eagerly populate scene/foreground/object caches and optionally release raw arrays."""
        used_fused = "_valid_cloud" not in self._cache and self._run_fused_precompute(
            workspace_margin=float(workspace_margin),
            include_objects=bool(include_objects),
            min_obj_points=int(min_obj_points),
        )
        if not used_fused:
            self.scene_points(workspace_margin=workspace_margin)
            self.foreground_points()
            if include_objects:
                self.segmented_objects(min_points=min_obj_points)
        self._drop_raw_if_requested(release_raw_arrays)
        return self


FrameObservation.depth = property(  # type: ignore[assignment]
    FrameObservation._get_depth, FrameObservation._set_depth
)
FrameObservation.seg_mask = property(  # type: ignore[assignment]
    FrameObservation._get_seg_mask, FrameObservation._set_seg_mask
)


@torch.no_grad()
def _backproject_depth_indices_cuda(
    depth_np: np.ndarray,
    intrinsic: np.ndarray,
    factor_depth: float,
    dev: torch.device,
    *,
    seg_np: np.ndarray | None = None,
    fg_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    h, w = depth_np.shape[:2]
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    u_1d_t, v_1d_t = _get_gpu_ray_vectors(h, w, fx, fy, cx, cy, dev)
    depth_t = torch.from_numpy(depth_np).to(dev, non_blocking=True)
    seg_t = torch.from_numpy(seg_np).to(dev, non_blocking=True) if seg_np is not None else None
    factor_t = torch.tensor(float(factor_depth), device=dev, dtype=torch.float32)

    if np.issubdtype(depth_np.dtype, np.integer):
        lo_raw, hi_raw = _integer_depth_bounds(float(factor_depth))
        depth_i = (
            depth_t.to(torch.int64) if depth_t.dtype == torch.int64 else depth_t.to(torch.int32)
        )
        valid = (depth_i >= lo_raw) & (depth_i <= hi_raw)
        if fg_only and seg_t is not None:
            valid = valid & (seg_t > 0)
        flat_idx = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(1)
        if flat_idx.numel() == 0:
            return torch.zeros((0, 3), dtype=torch.float32, device=dev), None
        z = torch.div(depth_i.reshape(-1)[flat_idx].to(torch.float32), factor_t)
    else:
        z_grid = torch.div(depth_t.to(torch.float32), factor_t)
        valid = (depth_t > 0) & (z_grid > _DEPTH_MIN_M) & (z_grid < _DEPTH_MAX_M)
        if fg_only and seg_t is not None:
            valid = valid & (seg_t > 0)
        flat_idx = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(1)
        if flat_idx.numel() == 0:
            return torch.zeros((0, 3), dtype=torch.float32, device=dev), None
        z = z_grid.reshape(-1)[flat_idx]

    py = torch.div(flat_idx, w, rounding_mode="trunc")
    px = flat_idx - py * w
    pts = torch.stack([u_1d_t[px] * z, v_1d_t[py] * z, z], dim=-1)
    seg_valid = seg_t.reshape(-1)[flat_idx] if (seg_t is not None and not fg_only) else None
    return pts, seg_valid


@torch.no_grad()
def scene_points_torch(
    obs: FrameObservation,
    device: str | torch.device,
    *,
    workspace_margin: float = 0.04,
) -> torch.Tensor:
    """Return camera-frame XYZ points on `device`, unprojecting on GPU when raw depth is loaded."""
    dev = torch.device(device)
    m = float(workspace_margin)
    key = f"scene_pts_{m:.4f}"
    if (
        dev.type != "cuda"
        or key in obs._cache
        or obs._depth is None
        or (m > 0.0 and obs._seg_mask is None)
    ):
        pts_np = obs.scene_points(workspace_margin=m)
        return torch.from_numpy(np.ascontiguousarray(pts_np, dtype=np.float32)).to(
            dev, non_blocking=(dev.type == "cuda")
        )
    with torch.autocast(device_type=dev.type, enabled=False):
        seg_np = np.ascontiguousarray(obs._seg_mask) if m > 0.0 else None
        pts, seg_valid = _backproject_depth_indices_cuda(
            np.ascontiguousarray(obs._depth),
            obs.intrinsic,
            float(obs.factor_depth),
            dev,
            seg_np=seg_np,
            fg_only=False,
        )
        if pts.shape[0] == 0 or m <= 0.0 or seg_valid is None:
            return pts
        fg_idx = torch.nonzero(seg_valid > 0, as_tuple=False).squeeze(1)
        if fg_idx.numel() == 0:
            return pts
        t_tc = torch.from_numpy(np.asarray(obs.table_from_cam, dtype=np.float32)).to(dev)
        pts_tab = pts @ t_tc[:3, :3].t() + t_tc[:3, 3]
        fg_tab = pts_tab[fg_idx]
        lo = fg_tab.amin(dim=0) - m
        hi = fg_tab.amax(dim=0) + m
        lo[2] = lo[2].clamp_min(-0.02)
        keep = ((pts_tab >= lo) & (pts_tab <= hi)).all(dim=1)
        return pts[keep]


@torch.no_grad()
def foreground_points_torch(obs: FrameObservation, device: str | torch.device) -> torch.Tensor:
    """Return foreground (`seg_mask > 0`) camera-frame XYZ points on `device`."""
    dev = torch.device(device)
    if dev.type != "cuda" or "fg_pts" in obs._cache or obs._depth is None or obs._seg_mask is None:
        pts_np = obs.foreground_points()
        return torch.from_numpy(np.ascontiguousarray(pts_np, dtype=np.float32)).to(
            dev, non_blocking=(dev.type == "cuda")
        )
    with torch.autocast(device_type=dev.type, enabled=False):
        pts, _ = _backproject_depth_indices_cuda(
            np.ascontiguousarray(obs._depth),
            obs.intrinsic,
            float(obs.factor_depth),
            dev,
            seg_np=np.ascontiguousarray(obs._seg_mask),
            fg_only=True,
        )
        return pts


def _load_gc6d_scene_camera(scene_dir: Path) -> dict[str, Any]:
    return json.loads((scene_dir / "scene_camera.json").read_text(encoding="utf-8"))


def _gc6d_c2w_matrix(entry: dict[str, Any]) -> np.ndarray:
    """Parse GC6D camera-to-world (`c2w`) 4x4 matrix from BOP `scene_camera.json`.

    Official GraspClutter6D `scene_camera.json` stores `c2w` under keys `cam_R_w2c`/`cam_t_w2c`.
    """
    t_c2w = np.eye(4, dtype=np.float64)
    if "cam_R_w2c" in entry and "cam_t_w2c" in entry:
        t_c2w[:3, :3] = np.asarray(entry["cam_R_w2c"], dtype=np.float64).reshape(3, 3)
        t_c2w[:3, 3] = np.asarray(entry["cam_t_w2c"], dtype=np.float64).reshape(3) / 1000.0
    return t_c2w


def _estimate_gc6d_support_z(
    scene_dir: Path,
    cam_data: dict[str, Any],
    *,
    preferred_offset: int = 2,
) -> float:
    """Estimate GC6D gravity-up (`+Z`) support plane height in world meters."""
    candidate_offsets = (2,) if preferred_offset == 2 else (2, int(preferred_offset))
    for off in candidate_offsets:
        img0 = str(off)
        depth0_path = scene_dir / "depth" / f"{off:06d}.png"
        label0_path = scene_dir / "label" / f"{off:06d}.png"
        if img0 in cam_data and depth0_path.is_file() and label0_path.is_file():
            entry0 = cam_data[img0]
            depth0 = _read_png_unchanged(depth0_path)
            lbl0 = _normalize_seg_mask(_read_png_unchanged(label0_path))
            k0 = np.asarray(entry0["cam_K"], dtype=np.float64).reshape(3, 3)
            dscale0 = float(entry0.get("depth_scale", 1.0))
            z_m = depth0.astype(np.float64) * (dscale0 / 1000.0)
            ys, xs = np.nonzero((lbl0 > 0) & (z_m > 0.05) & (z_m < 2.5))
            if len(ys) > 50:
                step = max(1, len(ys) // 20000)
                ys_s, xs_s = ys[::step], xs[::step]
                zz = z_m[ys_s, xs_s]
                xx = (xs_s - k0[0, 2]) * zz / k0[0, 0]
                yy = (ys_s - k0[1, 2]) * zz / k0[1, 1]
                pts_c = np.stack([xx, yy, zz], axis=-1)
                t_w_c0 = _gc6d_c2w_matrix(entry0)
                pts_w = pts_c @ t_w_c0[:3, :3].T + t_w_c0[:3, 3]
                return float(np.percentile(pts_w[:, 2], 2.0))

    gt_path = scene_dir / "scene_gt.json"
    if gt_path.is_file():
        scene_gt = json.loads(gt_path.read_text(encoding="utf-8"))
        for off in candidate_offsets:
            obj_z_w: list[float] = []
            for fid in range(_GC6D_FRAMES_PER_SCENE):
                img_id = str(fid * 4 + off)
                if img_id not in cam_data:
                    continue
                t_w_c = _gc6d_c2w_matrix(cam_data[img_id])
                for obj in scene_gt.get(img_id, []):
                    t_obj_c = np.asarray(obj["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
                    p_w = t_w_c[:3, :3] @ t_obj_c + t_w_c[:3, 3]
                    obj_z_w.append(float(p_w[2]))
            if obj_z_w:
                return float(min(obj_z_w)) - 0.03
    return 0.0


def load_scene_poses(
    scene_id: int,
    camera: str,
    *,
    dataset: str = "graspnet1b",
    paths: AssetPaths | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load `(cam_poses[F, 4, 4], align_mat[4, 4])` for `graspnet1b` or `graspclutter6d`."""
    asset_paths = paths or load_paths()
    cam = normalize_camera(camera)
    ds = dataset.strip().lower()
    if ds == "graspnet1b":
        if cam not in GRASPNET1B_CAMERAS:
            raise ValueError(
                f"GraspNet-1B only supports cameras {list(GRASPNET1B_CAMERAS)}, got {camera!r}."
            )
        scene_dir = asset_paths.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / cam
        return (
            np.asarray(np.load(scene_dir / "camera_poses.npy"), dtype=np.float64),
            np.asarray(np.load(scene_dir / "cam0_wrt_table.npy"), dtype=np.float64),
        )
    if ds == "graspclutter6d":
        scene_dir = asset_paths.graspclutter6d_root / "scenes" / f"{scene_id:06d}"
        cam_data = _load_gc6d_scene_camera(scene_dir)
        img_offset = gc6d_camera_to_img_offset(cam)
        c2w_list = [
            _gc6d_c2w_matrix(cam_data.get(str(fid * 4 + img_offset), {}))
            for fid in range(_GC6D_FRAMES_PER_SCENE)
        ]
        t_c2w_0 = c2w_list[0]
        t_sup_w = np.eye(4, dtype=np.float64)
        t_sup_w[2, 3] = -_estimate_gc6d_support_z(scene_dir, cam_data, preferred_offset=img_offset)
        align_mat = t_sup_w @ t_c2w_0
        t_w2c_0 = np.linalg.inv(t_c2w_0)
        cam_poses = np.stack([t_w2c_0 @ m for m in c2w_list], axis=0)
        return cam_poses.astype(np.float64), align_mat.astype(np.float64)
    raise ValueError(f"Unsupported dataset {dataset!r}.")


def _resolve_gc6d_rgb_path(scene_dir: Path, img_id: int) -> Path:
    png = scene_dir / "rgb" / f"{img_id:06d}.png"
    return png if png.is_file() else (scene_dir / "rgb" / f"{img_id:06d}.jpg")


def _load_gc6d_frame_observation(
    scene_id: int,
    frame_id: int,
    cam: str,
    asset_paths: AssetPaths,
    *,
    scene_poses_cache: dict[Any, Any] | None = None,
    scene_meta_cache: dict[Any, Any] | None = None,
    load_seg: bool = False,
) -> FrameObservation:
    scene_dir = asset_paths.graspclutter6d_root / "scenes" / f"{scene_id:06d}"
    img_id = int(frame_id) * 4 + gc6d_camera_to_img_offset(cam)
    depth_path = scene_dir / "depth" / f"{img_id:06d}.png"
    depth = _read_png_unchanged(depth_path)

    seg_path: Path | None = None
    if load_seg:
        for sub in ("label", "mask_visib", "mask"):
            candidate = scene_dir / sub / f"{img_id:06d}.png"
            if candidate.is_file():
                seg_path = candidate
                break
    seg_mask = (
        _normalize_seg_mask(_read_png_unchanged(seg_path))
        if seg_path is not None
        else np.zeros(depth.shape[:2], dtype=np.uint8)
    )

    meta_key = ("gc6d", int(scene_id), cam, int(frame_id))
    default_factor = 10000.0 if cam in ("kinect", "zivid") else 1000.0
    if scene_meta_cache is not None and meta_key in scene_meta_cache:
        intrinsic, factor_depth = scene_meta_cache[meta_key]
    else:
        entry = _load_gc6d_scene_camera(scene_dir)[str(img_id)]
        intrinsic = np.asarray(entry["cam_K"], dtype=np.float64).reshape(3, 3)
        depth_scale = entry.get("depth_scale")
        factor_depth = (1000.0 / float(depth_scale)) if depth_scale else default_factor
        if scene_meta_cache is not None:
            scene_meta_cache[meta_key] = (intrinsic, factor_depth)

    pose_key = ("gc6d", int(scene_id), cam)
    if scene_poses_cache is not None and pose_key in scene_poses_cache:
        cam_poses, align_mat = scene_poses_cache[pose_key]
    else:
        cam_poses, align_mat = load_scene_poses(
            scene_id, cam, dataset="graspclutter6d", paths=asset_paths
        )
        if scene_poses_cache is not None:
            scene_poses_cache[pose_key] = (cam_poses, align_mat)

    return FrameObservation(
        scene_id=int(scene_id),
        frame_id=int(frame_id),
        camera=cam,
        depth=depth,
        seg_mask=seg_mask,
        intrinsic=intrinsic,
        factor_depth=factor_depth,
        cam_pose=np.asarray(cam_poses[frame_id], dtype=np.float64),
        align_mat=np.asarray(align_mat, dtype=np.float64),
        rgb_path=_resolve_gc6d_rgb_path(scene_dir, img_id),
        dataset="graspclutter6d",
        _depth_path=depth_path,
        _seg_mask_path=seg_path,
    )


def load_frame_observation(
    scene_id: int,
    frame_id: int,
    camera: str,
    *,
    dataset: str = "graspnet1b",
    paths: AssetPaths | None = None,
    scene_poses_cache: dict[Any, Any] | None = None,
    scene_meta_cache: dict[Any, Any] | None = None,
    load_seg: bool = True,
) -> FrameObservation:
    """Load one calibrated `FrameObservation` for `graspnet1b` or `graspclutter6d`."""
    asset_paths = paths or load_paths()
    cam = normalize_camera(camera)
    ds = dataset.strip().lower()
    if ds == "graspclutter6d":
        return _load_gc6d_frame_observation(
            scene_id,
            frame_id,
            cam,
            asset_paths,
            scene_poses_cache=scene_poses_cache,
            scene_meta_cache=scene_meta_cache,
            load_seg=load_seg,
        )
    if ds != "graspnet1b":
        raise ValueError(f"Unsupported dataset {dataset!r}.")
    if cam not in GRASPNET1B_CAMERAS:
        raise ValueError(
            f"GraspNet-1B only supports cameras {list(GRASPNET1B_CAMERAS)}, got {camera!r}."
        )

    scene_dir = asset_paths.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / cam
    depth_path = scene_dir / "depth" / f"{frame_id:04d}.png"
    seg_path = scene_dir / "label" / f"{frame_id:04d}.png"
    depth = _read_png_unchanged(depth_path)
    seg_mask = _normalize_seg_mask(_read_png_unchanged(seg_path)) if load_seg else None

    pose_key = (int(scene_id), cam)
    if scene_meta_cache is not None and pose_key in scene_meta_cache:
        intrinsic, factor_depth = scene_meta_cache[pose_key]
    else:
        camk_path = scene_dir / "camK.npy"
        if camk_path.is_file():
            intrinsic = np.asarray(np.load(camk_path), dtype=np.float64)
            factor_depth = 1000.0
        else:
            meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
            intrinsic = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
            factor_depth = float(meta["factor_depth"].squeeze())
        if scene_meta_cache is not None:
            scene_meta_cache[pose_key] = (intrinsic, factor_depth)

    if scene_poses_cache is not None and pose_key in scene_poses_cache:
        cam_poses, align_mat = scene_poses_cache[pose_key]
    else:
        cam_poses, align_mat = load_scene_poses(
            scene_id, cam, dataset="graspnet1b", paths=asset_paths
        )
        if scene_poses_cache is not None:
            scene_poses_cache[pose_key] = (cam_poses, align_mat)

    return FrameObservation(
        scene_id=int(scene_id),
        frame_id=int(frame_id),
        camera=cam,
        depth=depth,
        seg_mask=seg_mask,
        intrinsic=intrinsic,
        factor_depth=factor_depth,
        cam_pose=np.asarray(cam_poses[frame_id], dtype=np.float64),
        align_mat=np.asarray(align_mat, dtype=np.float64),
        rgb_path=scene_dir / "rgb" / f"{frame_id:04d}.png",
        dataset="graspnet1b",
        _depth_path=depth_path,
        _seg_mask_path=seg_path,
    )
