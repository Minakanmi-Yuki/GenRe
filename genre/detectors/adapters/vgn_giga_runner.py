"""GenRe managed runner for VGN (`vgn`, CoRL 2020) and GIGA (`giga`, RSS 2021)."""

from __future__ import annotations

import importlib
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as scio
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation as SciRot

from genre.core.pose import (
    R_Z_APPROACH_Y_CLOSING_TO_GRASPNET,
    GripperFrameSpec,
    se3_to_graspnet,
)
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    model_free_collision_detect_gpu,
)
from genre.detectors.adapters._shims import install_torch_scatter_shim
from genre.detectors.base import BaseSceneRunner


def _install_giga_minimal_stubs() -> None:
    install_torch_scatter_shim()
    for alias, builtin in (("int", int), ("float", float), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, builtin)
    stubs = {
        "vgn.ConvONets.utils.libmcubes": ("marching_cubes", None),
        "vgn.ConvONets.utils.libmise": ("MISE", object),
        "vgn.ConvONets.utils.libsimplify": ("simplify_mesh", None),
    }
    for mod_name, (attr, val) in stubs.items():
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            setattr(mod, attr, val)
            sys.modules[mod_name] = mod


def _align_table_frame(
    fg_pts: np.ndarray,
    table_trans: np.ndarray,
    align_phi: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    fg_table = fg_pts @ table_trans[:3, :3].T + table_trans[:3, 3]
    if align_phi is None:
        return table_trans, fg_table
    cent_xy = fg_table[:, :2].mean(axis=0).astype(np.float32)
    vec = table_trans[:3, 3][:2] - cent_xy
    yaw = (
        float(np.radians(float(align_phi)) - np.arctan2(vec[1], vec[0]))
        if float(np.hypot(vec[0], vec[1])) > 1e-4
        else 0.0
    )
    cyaw, syaw = float(np.cos(yaw)), float(np.sin(yaw))
    rz = np.eye(4, dtype=np.float32)
    rz[0, 0], rz[0, 1], rz[1, 0], rz[1, 1] = cyaw, -syaw, syaw, cyaw
    t_neg = np.eye(4, dtype=np.float32)
    t_neg[0, 3], t_neg[1, 3] = -float(cent_xy[0]), -float(cent_xy[1])
    frame_trans = (rz @ t_neg @ table_trans).astype(np.float32)
    return frame_trans, fg_pts @ frame_trans[:3, :3].T + frame_trans[:3, 3]


def _tile_cube_centers(lo: np.ndarray, hi: np.ndarray) -> list[tuple[float, float]]:
    cx, cy = 0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1])
    x_span, y_span = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if x_span <= 0.26 and y_span <= 0.26:
        return [(cx, cy)]
    if x_span >= y_span:
        off = min(0.11, 0.25 * x_span)
        return [(cx - off, cy), (cx + off, cy)]
    off = min(0.11, 0.25 * y_span)
    return [(cx, cy - off), (cx, cy + off)]


class VGNGIGARunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("VGN/GIGA requires --repo-dir.")
        src_dir = str(self.repo_dir / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        _install_giga_minimal_stubs()

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        importlib.import_module("vgn.networks")

    def load_model(self) -> None:
        self._setup_sys_path()
        from vgn.networks import get_network

        if self.checkpoint is None:
            raise ValueError("VGN/GIGA requires --checkpoint.")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_type = str(self.config.get("model_type", "vgn")).lower()
        self.tsdf_size = float(self.config.get("tsdf_size", 0.30))
        self.resolution = int(self.config.get("resolution", 40))
        self.voxel_size = self.tsdf_size / float(self.resolution)
        self.sdf_trunc = 4.0 * self.voxel_size
        self.table_height = float(self.config.get("table_height", 0.05))

        self.net = get_network(self.model_type).to(self.device)
        sd = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        self.net.load_state_dict(sd, strict=True)
        self.net.eval()

        lin = (
            torch.arange(self.resolution, device=self.device, dtype=torch.float32) + 0.5
        ) * self.voxel_size
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        self.voxel_centers = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

        q_lin = torch.linspace(
            -0.5,
            0.5 - 1.0 / self.resolution,
            steps=self.resolution,
            device=self.device,
            dtype=torch.float32,
        )
        qx, qy, qz = torch.meshgrid(q_lin, q_lin, q_lin, indexing="ij")
        self.query_pos = torch.stack([qx, qy, qz], dim=-1).reshape(1, -1, 3)
        self.query_pos_m = (
            ((self.query_pos[0] + 0.5) * self.tsdf_size)
            .cpu()
            .numpy()
            .reshape(self.resolution, self.resolution, self.resolution, 3)
        )

    def _load_frame(
        self,
        scene_dir: Path,
        frame_id: int,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
    ) -> tuple[Any, ...]:
        depth = np.asarray(
            Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"), dtype=np.float32
        )
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intr = np.asarray(meta["intrinsic_matrix"], dtype=np.float32)
        factor = float(meta["factor_depth"].squeeze())
        depth_m = depth / np.float32(factor)
        valid = depth_m > 0.05
        fg = valid & (seg > 0)
        if not np.any(fg):
            return frame_id, None, None, None, None, None

        cloud = depth_to_point_cloud(depth, intr.astype(np.float64), factor, organized=True)
        table_trans = np.dot(align_mat, cam_pose).astype(np.float32)
        frame_trans, fg_frame = _align_table_frame(
            cloud[fg], table_trans, self.config.get("align_camera_phi_deg", None)
        )
        lo, hi = fg_frame.min(axis=0), fg_frame.max(axis=0)
        pts_v = cloud[valid]
        pts_t = pts_v @ frame_trans[:3, :3].T + frame_trans[:3, 3]
        ws = (
            (pts_t[:, 0] > lo[0] - 0.02)
            & (pts_t[:, 0] < hi[0] + 0.02)
            & (pts_t[:, 1] > lo[1] - 0.02)
            & (pts_t[:, 1] < hi[1] + 0.02)
            & (pts_t[:, 2] > lo[2] - 0.02)
            & (pts_t[:, 2] < hi[2] + 0.02)
        )
        return (
            frame_id,
            depth_m,
            intr,
            frame_trans,
            _tile_cube_centers(lo, hi),
            pts_v[ws].astype(np.float32, copy=False),
        )

    def _integrate_tsdf_batch_gpu(
        self,
        depths_m: torch.Tensor,
        intrs: torch.Tensor,
        t_cam_tsdf: torch.Tensor,
    ) -> torch.Tensor:
        bsz, h, w = depths_m.shape
        v_cam = torch.matmul(
            self.voxel_centers.unsqueeze(0), t_cam_tsdf[:, :3, :3].transpose(1, 2)
        ) + t_cam_tsdf[:, :3, 3].unsqueeze(1)
        vx, vy, vz = v_cam[:, :, 0], v_cam[:, :, 1], v_cam[:, :, 2]
        inv_z = 1.0 / vz.clamp(min=1e-4)
        u = torch.round(vx * intrs[:, 0, 0:1] * inv_z + intrs[:, 0, 2:3]).long()
        v = torch.round(vy * intrs[:, 1, 1:2] * inv_z + intrs[:, 1, 2:3]).long()
        in_bounds = (vz > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d_obs = torch.gather(
            depths_m.reshape(bsz, h * w), 1, v.clamp(0, h - 1) * w + u.clamp(0, w - 1)
        )
        sdf = d_obs - vz
        valid = (
            in_bounds
            & (d_obs > 0.05)
            & (d_obs < 2.0)
            & (sdf > -0.98 * self.sdf_trunc)
            & (sdf < 0.98 * self.sdf_trunc)
        )
        grid = torch.where(
            valid, (torch.clamp(sdf / self.sdf_trunc, -1.0, 1.0) + 1.0) * 0.5, torch.zeros_like(sdf)
        )
        return grid.view(bsz, 1, self.resolution, self.resolution, self.resolution)

    def _decode_volume(
        self,
        tsdf_vol: np.ndarray,
        qual_vol: np.ndarray,
        rot_vol: np.ndarray,
        width_vol: np.ndarray,
        t_cam_tsdf: np.ndarray,
    ) -> np.ndarray:
        qual_vol = ndimage.gaussian_filter(qual_vol, sigma=1.0, mode="nearest")
        outside = tsdf_vol > float(self.config.get("out_th", 0.5))
        inside = (tsdf_vol > 1e-3) & ~outside
        qual_vol[~ndimage.binary_dilation(outside, iterations=2, mask=~inside)] = 0.0

        width_m = width_vol * (self.voxel_size if self.model_type == "vgn" else self.tsdf_size)
        qual_vol[(width_m < 0.01) | (width_m > 0.095)] = 0.0
        x_lim = max(1, int(0.015 / self.voxel_size))
        z_lim = max(1, int((self.table_height + 0.005) / self.voxel_size))
        qual_vol[:x_lim] = 0.0
        qual_vol[-x_lim:] = 0.0
        qual_vol[:, :x_lim] = 0.0
        qual_vol[:, -x_lim:] = 0.0
        qual_vol[:, :, :z_lim] = 0.0
        qual_vol[qual_vol < float(self.config.get("qual_th", 0.15))] = 0.0
        if not np.any(qual_vol > 0.0):
            return np.zeros((0, 17), dtype=np.float32)

        max_filter_size = int(self.config.get("max_filter_size", 2))
        if max_filter_size > 1:
            qual_vol = np.where(
                qual_vol == ndimage.maximum_filter(qual_vol, size=max_filter_size), qual_vol, 0.0
            )
        idxs = np.argwhere(qual_vol > 0.0)
        if len(idxs) == 0:
            return np.zeros((0, 17), dtype=np.float32)

        ii, jj, kk = idxs[:, 0], idxs[:, 1], idxs[:, 2]
        scores = qual_vol[ii, jj, kk].astype(np.float32)
        widths = width_m[ii, jj, kk].astype(np.float32)
        if self.model_type == "vgn":
            quats = rot_vol[:, ii, jj, kk].T.astype(np.float64)
            pos_tsdf = idxs.astype(np.float64) * self.voxel_size
        else:
            quats = rot_vol[ii, jj, kk, :].astype(np.float64)
            pos_tsdf = self.query_pos_m[ii, jj, kk, :].astype(np.float64)

        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        valid_q = norms[:, 0] > 1e-6
        if not np.any(valid_q):
            return np.zeros((0, 17), dtype=np.float32)
        mats_tsdf = np.broadcast_to(np.eye(4, dtype=np.float64), (int(valid_q.sum()), 4, 4)).copy()
        mats_tsdf[:, :3, :3] = SciRot.from_quat(quats[valid_q] / norms[valid_q]).as_matrix()
        mats_tsdf[:, :3, 3] = pos_tsdf[valid_q]
        mats_cam = np.matmul(t_cam_tsdf.astype(np.float64)[None, :, :], mats_tsdf)
        spec = GripperFrameSpec(
            basis_to_graspnet=R_Z_APPROACH_Y_CLOSING_TO_GRASPNET,
            tip_offset_m=float(self.config.get("tip_offset_m", 0.045)),
            depth=float(self.config.get("grasp_depth", 0.02)),
            width_pad_m=float(self.config.get("width_pad_m", 0.012)),
            max_width=0.1,
        )
        return se3_to_graspnet(mats_cam, scores[valid_q], widths[valid_q], spec=spec)

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")
        batch_size = int(self.config.get("batch_size", 16))
        with ThreadPoolExecutor(max_workers=8) as pool:
            loaded = list(
                pool.map(
                    lambda fid: self._load_frame(scene_dir, fid, cam_poses[fid], align_mat),
                    range(self.num_frames),
                )
            )

        cube_jobs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        ws_by_frame: dict[int, np.ndarray] = {}
        for fid, depth_m, intr, frame_trans, centers, ws_pts in loaded:
            if depth_m is None:
                continue
            ws_by_frame[fid] = ws_pts
            for cx, cy in centers:
                t_tsdf_cam = frame_trans.copy()
                t_tsdf_cam[0, 3] += float(self.tsdf_size * 0.5 - cx)
                t_tsdf_cam[1, 3] += float(self.tsdf_size * 0.5 - cy)
                t_tsdf_cam[2, 3] += float(self.table_height)
                cube_jobs.append((fid, depth_m, intr, np.linalg.inv(t_tsdf_cam).astype(np.float32)))

        per_frame_chunks: dict[int, list[np.ndarray]] = {fid: [] for fid in range(self.num_frames)}
        for start in range(0, len(cube_jobs), batch_size):
            batch = cube_jobs[start : start + batch_size]
            depths_t = torch.from_numpy(np.stack([b[1] for b in batch], axis=0)).to(self.device)
            intrs_t = torch.from_numpy(np.stack([b[2] for b in batch], axis=0)).to(self.device)
            t_cam_t = torch.from_numpy(np.stack([b[3] for b in batch], axis=0)).to(self.device)
            with torch.no_grad():
                tsdf_b = self._integrate_tsdf_batch_gpu(depths_t, intrs_t, t_cam_t)
                if self.model_type == "vgn":
                    qual_b, rot_b, width_b = self.net(tsdf_b)
                    qual_np, rot_np, width_np = (
                        qual_b.squeeze(1).cpu().numpy(),
                        rot_b.cpu().numpy(),
                        width_b.squeeze(1).cpu().numpy(),
                    )
                else:
                    qual_b, rot_b, width_b = self.net(
                        tsdf_b.squeeze(1), self.query_pos.expand(len(batch), -1, -1)
                    )
                    r = self.resolution
                    qual_np = qual_b.view(len(batch), r, r, r).cpu().numpy()
                    rot_np = rot_b.view(len(batch), r, r, r, 4).cpu().numpy()
                    width_np = width_b.view(len(batch), r, r, r).cpu().numpy()
                tsdf_np = tsdf_b.squeeze(1).cpu().numpy()
            for k, b in enumerate(batch):
                g_arr = self._decode_volume(tsdf_np[k], qual_np[k], rot_np[k], width_np[k], b[3])
                if len(g_arr) > 0:
                    per_frame_chunks[b[0]].append(g_arr)

        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        col_thresh = float(self.config.get("collision_thresh", 0.01))
        max_grasps = int(self.config.get("max_grasps", 256))
        for fid in range(self.num_frames):
            chunks = per_frame_chunks[fid]
            if not chunks:
                continue
            arr = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
            arr = arr[np.argsort(-arr[:, 0], kind="mergesort")]
            if col_thresh > 0 and fid in ws_by_frame and len(ws_by_frame[fid]) > 0:
                cmask = model_free_collision_detect_gpu(
                    arr,
                    ws_by_frame[fid],
                    device=self.device,
                    voxel_size=float(self.config.get("voxel_size_cd", 0.01)),
                    approach_dist=0.05,
                    collision_thresh=col_thresh,
                )
                arr = arr[~cmask]
            results[fid] = np.ascontiguousarray(arr[:max_grasps], dtype=np.float32)
        return results


if __name__ == "__main__":
    VGNGIGARunner.cli_main()
