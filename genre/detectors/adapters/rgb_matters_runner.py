"""GenRe managed runner for RGB Matters (`rgb_matters`, ICRA 2021)."""

from __future__ import annotations

import importlib
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.io as scio
import torch
from numba import njit
from PIL import Image

from genre.detectors.adapters._graspnet_io import voxel_downsample_gpu
from genre.detectors.base import BaseSceneRunner


@njit(nogil=True)
def _rot_trace_f64(grasps: np.ndarray, i: int, j: int) -> float:
    return (
        grasps[i, 4] * grasps[j, 4]
        + grasps[i, 5] * grasps[j, 5]
        + grasps[i, 6] * grasps[j, 6]
        + grasps[i, 7] * grasps[j, 7]
        + grasps[i, 8] * grasps[j, 8]
        + grasps[i, 9] * grasps[j, 9]
        + grasps[i, 10] * grasps[j, 10]
        + grasps[i, 11] * grasps[j, 11]
        + grasps[i, 12] * grasps[j, 12]
    )


@njit(nogil=True)
def _nms_grasp_sorted(
    grasps_sorted: np.ndarray,
    t_thresh: float,
    r_thresh: float,
    max_keep: int,
) -> np.ndarray:
    """GIL-free greedy grasp NMS matching `grasp_nms.nms_grasp`."""
    n = grasps_sorted.shape[0]
    t2_th = t_thresh * t_thresh
    tr_th = 1.0 + 2.0 * math.cos(r_thresh)
    limit = n if max_keep <= 0 or max_keep > n else max_keep
    keep_idx = np.empty(limit, dtype=np.int64)
    n_keep = 0
    for i in range(n):
        tx, ty, tz = grasps_sorted[i, 13], grasps_sorted[i, 14], grasps_sorted[i, 15]
        suppressed = False
        for k in range(n_keep):
            j = keep_idx[k]
            dx = tx - grasps_sorted[j, 13]
            dy = ty - grasps_sorted[j, 14]
            dz = tz - grasps_sorted[j, 15]
            if dx * dx + dy * dy + dz * dz < t2_th and _rot_trace_f64(grasps_sorted, i, j) > tr_th:
                suppressed = True
                break
        if not suppressed:
            keep_idx[n_keep] = i
            n_keep += 1
            if n_keep >= limit:
                break
    return keep_idx[:n_keep]


def _nms_topk(arr: np.ndarray, t_thresh: float, r_thresh_rad: float, max_keep: int) -> np.ndarray:
    if len(arr) == 0:
        return arr
    order = np.argsort(-arr[:, 0], kind="mergesort")
    sarr = np.ascontiguousarray(arr[order], dtype=np.float64)
    return sarr[_nms_grasp_sorted(sarr, float(t_thresh), float(r_thresh_rad), int(max_keep))]


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

_WORKER_O3D: Any = None
_WORKER_GRIDS: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _init_normal_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    global _WORKER_O3D
    import open3d as o3d

    _WORKER_O3D = o3d


def _estimate_normal_small(
    depth_inp: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    stride: int,
    knn_k: int,
) -> np.ndarray:
    o3d = _WORKER_O3D
    if o3d is None:
        import open3d as o3d
    if stride not in _WORKER_GRIDS:
        _WORKER_GRIDS[stride] = np.meshgrid(
            np.arange(0, 1280, stride, dtype=np.float64),
            np.arange(0, 720, stride, dtype=np.float64),
        )
    xm, ym = _WORKER_GRIDS[stride]
    ds = depth_inp[::stride, ::stride]
    h, w = ds.shape
    pz = ds.astype(np.float64) / 1000.0
    px = (xm - cx) / fx * pz
    py = (ym - cy) / fy * pz
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.stack([px, py, pz], axis=-1).reshape(-1, 3))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn_k))
    n = np.asarray(pcd.normals).reshape(h, w, 3)
    n_u8 = ((n + 1.0) * 0.5 * 255.0).astype(np.uint8)
    return np.asarray(Image.fromarray(n_u8).resize((384, 288), Image.BILINEAR), dtype=np.uint8)


def _load_frame_worker(args: tuple[str, int, float, float, float, float, int, int, bool, int, int]):
    scene_dir_s, frame_id, fx, fy, cx, cy, stride, knn_k, use_normal, num_grid_x, num_grid_y = args
    scene_dir = Path(scene_dir_s)
    rgb = np.asarray(
        Image.open(scene_dir / "rgb" / f"{frame_id:04d}.png").resize((384, 288), Image.BILINEAR),
        dtype=np.uint8,
    )
    depth_u16 = cv2.imread(str(scene_dir / "depth" / f"{frame_id:04d}.png"), cv2.IMREAD_UNCHANGED)
    d_clean = depth_u16.copy()
    d_clean[d_clean < 200] = 0
    depth_inp = cv2.inpaint(d_clean, (d_clean < 10).astype(np.uint8), 5, cv2.INPAINT_NS)
    normal_small = (
        _estimate_normal_small(depth_inp, fx=fx, fy=fy, cx=cx, cy=cy, stride=stride, knn_k=knn_k)
        if use_normal
        else np.empty((0,), dtype=np.uint8)
    )
    seg = cv2.imread(str(scene_dir / "label" / f"{frame_id:04d}.png"), cv2.IMREAD_UNCHANGED)
    meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
    ws_grid = cv2.resize((seg > 0).astype(np.uint8), (num_grid_x, num_grid_y))
    ws_grid = cv2.dilate(ws_grid, np.ones((2, 2), dtype=np.uint8)).astype(bool)
    return (
        frame_id,
        rgb,
        normal_small,
        depth_inp.astype(np.float32),
        depth_u16.astype(np.float32),
        seg,
        ws_grid,
        np.asarray(meta["intrinsic_matrix"], dtype=np.float32),
        float(meta["factor_depth"].squeeze()),
    )


def _crop_workspace_cloud(
    depth_for_conv: np.ndarray,
    seg: np.ndarray,
    intr: np.ndarray,
    factor_depth: float,
    *,
    xmap: np.ndarray,
    ymap: np.ndarray,
    cam_pose: np.ndarray,
    align_mat: np.ndarray,
) -> np.ndarray | None:
    valid_mask = depth_for_conv > 0
    if not np.any(valid_mask):
        return None
    z_m = depth_for_conv[valid_mask] / np.float32(factor_depth)
    pts = np.stack(
        [
            (xmap[valid_mask] - intr[0, 2]) * z_m / intr[0, 0],
            (ymap[valid_mask] - intr[1, 2]) * z_m / intr[1, 1],
            z_m,
        ],
        axis=-1,
    )
    fg = seg[valid_mask] > 0
    if not np.any(fg):
        return None
    trans = np.dot(align_mat, cam_pose).astype(np.float32)
    pts_t = pts @ trans[:3, :3].T + trans[:3, 3]
    fg_t = pts_t[fg]
    lo = fg_t.min(axis=0) - np.float32(0.02)
    hi = fg_t.max(axis=0) + np.float32(0.02)
    ws_mask = (
        (pts_t[:, 0] > lo[0])
        & (pts_t[:, 0] < hi[0])
        & (pts_t[:, 1] > lo[1])
        & (pts_t[:, 1] < hi[1])
        & (pts_t[:, 2] > lo[2])
        & (pts_t[:, 2] < hi[2])
    )
    scene_points = pts[ws_mask]
    return scene_points if len(scene_points) > 0 else None


class RGBMattersRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("RGB Matters requires --repo-dir.")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        for mod in (
            "open3d",
            "rgbd_graspnet.net.rgb_normal_net",
            "rgbd_graspnet.data.utils.collision",
        ):
            importlib.import_module(mod)

    def load_model(self) -> None:
        self._setup_sys_path()
        from graspnetAPI import GraspGroup
        from rgbd_graspnet.data.utils.collision import ModelFreeCollisionDetectorGPU
        from rgbd_graspnet.data.utils.generate_anchor_matrix import (
            generate_angles,
            generate_views,
            viewpoint_params_to_matrix,
        )
        from rgbd_graspnet.data.utils.transformation import (
            NUM_GRID_X,
            NUM_GRID_Y,
            X_LENGTH,
            Y_LENGTH,
            get_camera_intrinsic,
        )
        from rgbd_graspnet.net.rgb_normal_net import RGBNormalNet

        self._GraspGroup = GraspGroup
        self._MFCDGPU = ModelFreeCollisionDetectorGPU
        self.num_grid_x, self.num_grid_y = NUM_GRID_X, NUM_GRID_Y
        self.x_step, self.y_step = X_LENGTH / NUM_GRID_X, Y_LENGTH / NUM_GRID_Y
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = RGBNormalNet(
            num_layers=int(self.config.get("num_layers", 50)),
            use_normal=bool(self.config.get("use_normal", True)),
            normal_only=bool(self.config.get("normal_only", False)),
        ).to(self.device)
        ckpt = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
        state = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
        self.net.load_state_dict(state, strict=True)
        self.net.eval()

        views, angles = generate_views(), generate_angles()
        rot_table = np.zeros((len(views) * len(angles), 3, 3), dtype=np.float64)
        for vi, view in enumerate(views):
            for ai, angle in enumerate(angles):
                rot_table[vi * len(angles) + ai] = viewpoint_params_to_matrix(-view, angle)
        self.rot_table = rot_table

        intr = get_camera_intrinsic(self.camera)
        self.fx, self.fy, self.cx, self.cy = (
            float(intr[0, 0]),
            float(intr[1, 1]),
            float(intr[0, 2]),
            float(intr[1, 2]),
        )
        self.grid_px = np.round(np.arange(NUM_GRID_X) * self.x_step).astype(np.float64)
        self.grid_py = np.round(np.arange(NUM_GRID_Y) * self.y_step).astype(np.float64)
        self.x0 = (np.arange(NUM_GRID_X) * self.x_step).astype(np.int32)
        self.x1 = ((np.arange(NUM_GRID_X) + 1) * self.x_step).astype(np.int32)
        self.y0 = (np.arange(NUM_GRID_Y) * self.y_step).astype(np.int32)
        self.y1 = ((np.arange(NUM_GRID_Y) + 1) * self.y_step).astype(np.int32)
        self.mean, self.std = IMAGENET_MEAN.to(self.device), IMAGENET_STD.to(self.device)
        self._xmap, self._ymap = np.meshgrid(
            np.arange(1280, dtype=np.float32), np.arange(720, dtype=np.float32)
        )
        _nms_grasp_sorted(np.zeros((1, 17), dtype=np.float64), 0.03, 0.5, 1)
        n_workers = max(1, int(self.config.get("normal_workers", 16)))
        self._normal_pool = mp.get_context("spawn").Pool(
            processes=n_workers, initializer=_init_normal_worker
        )

    def _prepare_expanded_cpu(
        self,
        item: Any,
        sel: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        *,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
        use_inpaint: bool,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None]:
        fid, _, _, depth_inp, depth_raw, seg, _, intr, factor_depth = item
        va_idx, gy_idx, gx_idx, scores = sel
        if len(va_idx) == 0:
            return fid, None, None

        depth_for_conv = depth_inp if use_inpaint else depth_raw
        unique_cells, inv = np.unique(gy_idx * self.num_grid_x + gx_idx, return_inverse=True)
        cell_z = np.empty(len(unique_cells), dtype=np.float64)
        for ci, code in enumerate(unique_cells):
            gy_c, gx_c = divmod(int(code), self.num_grid_x)
            cell_z[ci] = float(
                np.mean(
                    depth_for_conv[self.y0[gy_c] : self.y1[gy_c], self.x0[gx_c] : self.x1[gx_c]]
                )
            )
        grid_z = cell_z[inv]

        raw_arr = np.empty((len(va_idx), 17), dtype=np.float64)
        raw_arr[:, 0] = scores
        raw_arr[:, 1:4] = (0.02, 0.02, 0.04)
        raw_arr[:, 4:13] = self.rot_table[va_idx].reshape(len(va_idx), 9)
        raw_arr[:, 13] = (grid_z / self.fx * (self.grid_px[gx_idx] - self.cx)) / 1000.0
        raw_arr[:, 14] = (grid_z / self.fy * (self.grid_py[gy_idx] - self.cy)) / 1000.0
        raw_arr[:, 15] = grid_z / 1000.0
        raw_arr[:, 16] = -1.0

        origin = _nms_topk(
            raw_arr,
            float(self.config.get("nms_t", 0.03)),
            float(self.config.get("nms_r", 30.0)) / 180.0 * np.pi,
            int(self.config.get("top_sample", 600)),
        )
        if len(origin) == 0:
            return fid, None, None

        width_list = [float(w) for w in self.config.get("width_list", [0.1])]
        dd_list = [float(d) for d in self.config.get("delta_depth_list", [-0.01, 0.0, 0.01])]
        score_dd_w = float(self.config.get("score_dd_weight", -1.0))
        app_vec = (
            origin[:, 4:13].reshape(-1, 3, 3)[:, :, 0]
            if str(self.config.get("depth_axis", "camera_z")) == "approach"
            else None
        )
        chunks = []
        for width, delta_depth in product(width_list, dd_list):
            chunk = origin.copy()
            chunk[:, 0] = chunk[:, 0] + width / 10.0 + score_dd_w * delta_depth
            chunk[:, 1:4] = (width, 0.02, 0.04)
            if app_vec is not None:
                chunk[:, 13:16] += delta_depth * app_vec
            else:
                chunk[:, 15] += delta_depth
            chunk[:, 16] = -1.0
            chunks.append(chunk)
        scene_points = _crop_workspace_cloud(
            depth_for_conv,
            seg,
            intr,
            factor_depth,
            xmap=self._xmap,
            ymap=self._ymap,
            cam_pose=cam_pose,
            align_mat=align_mat,
        )
        if scene_points is None:
            return fid, None, None
        return fid, np.concatenate(chunks, axis=0), scene_points

    def _select_heatmap_peaks(
        self,
        loaded: list[Any],
        *,
        batch_size: int,
        use_normal: bool,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        top_in_grid = int(self.config.get("top_in_grid", 10))
        top_in_map = int(self.config.get("top_in_map", 10000))
        selected: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for start in range(0, len(loaded), batch_size):
            batch = loaded[start : start + batch_size]
            rgb_t = (
                torch.from_numpy(np.stack([it[1] for it in batch], axis=0))
                .permute(0, 3, 1, 2)
                .to(self.device, dtype=torch.float32)
                / 255.0
            )
            rgb_t = (rgb_t - self.mean) / self.std
            norm_t = (
                torch.from_numpy(np.stack([it[2] for it in batch], axis=0))
                .permute(0, 3, 1, 2)
                .to(self.device, dtype=torch.float32)
                / 255.0
                if use_normal
                else torch.empty((len(batch), 0), device=self.device)
            )
            ws_t = torch.from_numpy(np.stack([it[6] for it in batch], axis=0)).to(
                self.device, dtype=torch.float32
            )
            with torch.no_grad():
                pms = self.net(rgb_t, norm_t) * ws_t.unsqueeze(1)
                top_vals, top_va = torch.topk(pms, k=top_in_grid, dim=1)
                bsz, _, gy_n, gx_n = top_vals.shape
                flat_vals = top_vals.reshape(bsz, -1)
                map_vals, map_pos = torch.topk(
                    flat_vals, k=min(top_in_map, flat_vals.shape[1]), dim=1
                )
                sel_va = torch.gather(top_va.reshape(bsz, -1), 1, map_pos)
            map_vals_np, map_pos_np, sel_va_np = (
                map_vals.cpu().numpy(),
                map_pos.cpu().numpy(),
                sel_va.cpu().numpy(),
            )
            area = gy_n * gx_n
            for idx_b, item in enumerate(batch):
                sc = map_vals_np[idx_b]
                nz = sc > 0.0
                pos = map_pos_np[idx_b][nz] % area
                selected[item[0]] = (
                    sel_va_np[idx_b][nz].astype(np.int32),
                    (pos // gx_n).astype(np.int32),
                    (pos % gx_n).astype(np.int32),
                    sc[nz].astype(np.float64),
                )
        return selected

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")
        cam_k = np.load(scene_dir / "camK.npy")
        use_normal = bool(self.config.get("use_normal", True))
        use_inpaint = bool(self.config.get("inpainting", True))
        jobs = [
            (
                str(scene_dir),
                fid,
                float(cam_k[0, 0]),
                float(cam_k[1, 1]),
                float(cam_k[0, 2]),
                float(cam_k[1, 2]),
                int(self.config.get("normal_stride", 2)),
                int(self.config.get("normal_knn", 38)),
                use_normal,
                self.num_grid_x,
                self.num_grid_y,
            )
            for fid in range(self.num_frames)
        ]
        loaded = self._normal_pool.map(_load_frame_worker, jobs, chunksize=4)
        selected = self._select_heatmap_peaks(
            loaded, batch_size=int(self.config.get("batch_size", 32)), use_normal=use_normal
        )
        with ThreadPoolExecutor(max_workers=12) as pool:
            prepared = list(
                pool.map(
                    lambda it: self._prepare_expanded_cpu(
                        it,
                        selected[it[0]],
                        cam_pose=cam_poses[it[0]],
                        align_mat=align_mat,
                        use_inpaint=use_inpaint,
                    ),
                    loaded,
                )
            )
        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        cd_chunk = int(self.config.get("cd_chunk_size", 2048))
        nms_t = float(self.config.get("nms_t", 0.03))
        nms_r = float(self.config.get("nms_r", 30.0)) / 180.0 * np.pi
        top_k = int(self.config.get("topK", 200))
        for fid, expanded, scene_points in prepared:
            if expanded is None or scene_points is None:
                continue
            vox_pts = voxel_downsample_gpu(scene_points, 0.005, self.device)
            if vox_pts.shape[0] == 0:
                continue
            mfcd = self._MFCDGPU(vox_pts, voxel_size=0.005, pre_voxeled=True)
            keep_chunks: list[np.ndarray] = []
            for st in range(0, len(expanded), cd_chunk):
                chunk_t = torch.from_numpy(expanded[st : st + cd_chunk].astype(np.float32)).to(
                    self.device
                )
                col_mask, emp_mask = mfcd.detect(
                    chunk_t,
                    approach_dist=float(self.config.get("approach_dist", 0.05)),
                    collision_thresh=float(self.config.get("collision_thresh", 0.001)),
                    return_empty_grasp=True,
                    empty_thresh=float(self.config.get("empty_thresh", 0.01)),
                )
                keep_chunks.append(~(col_mask | emp_mask))
            keep = np.concatenate(keep_chunks, axis=0)
            if np.any(keep):
                results[fid] = np.asarray(
                    _nms_topk(expanded[keep], nms_t, nms_r, top_k), dtype=np.float32
                )
        return results


if __name__ == "__main__":
    RGBMattersRunner.cli_main()
