"""GenRe managed runner for EdgeGraspNet (`edge_grasp`) and VN-EdgeGraspNet (`vn_edge_grasp`)."""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import scipy.io as scio
import torch
import torch.nn.functional as F
from PIL import Image

from genre.core.pose import (
    R_Z_APPROACH_Y_CLOSING_TO_GRASPNET,
    GripperFrameSpec,
    se3_to_graspnet,
)
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    model_free_collision_detect_gpu,
)
from genre.detectors.adapters._shims import install_pyg_shim
from genre.detectors.base import BaseSceneRunner


def _fps_gpu(pts: torch.Tensor, k: int, seed_idx: int = 0) -> torch.Tensor:
    n = pts.size(0)
    k = min(int(k), n)
    if k <= 0:
        return torch.empty((0,), dtype=torch.long, device=pts.device)
    idxs = torch.empty((k,), dtype=torch.long, device=pts.device)
    cur = int(seed_idx) % n
    idxs[0] = cur
    dist_sq = ((pts - pts[cur : cur + 1]) ** 2).sum(dim=1)
    for i in range(1, k):
        cur = int(torch.argmax(dist_sq).item())
        idxs[i] = cur
        dist_sq = torch.minimum(dist_sq, ((pts - pts[cur : cur + 1]) ** 2).sum(dim=1))
    return torch.unique(idxs, sorted=True)


def _orthogonal_grasps(
    depth_proj: torch.Tensor,
    approaches: torch.Tensor,
    des_normals: torch.Tensor,
    sample_pos: torch.Tensor,
) -> torch.Tensor:
    gripper_dis = (0.072 - 0.007 - depth_proj).unsqueeze(-1)
    z_axis = -approaches
    x_axis = F.normalize(torch.cross(des_normals, z_axis, dim=1), p=2, dim=1)
    y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=1), p=2, dim=1)
    pos = gripper_dis * (-z_axis) + sample_pos
    mats = (
        torch.eye(4, dtype=torch.float32, device=approaches.device)
        .unsqueeze(0)
        .repeat(len(z_axis), 1, 1)
    )
    mats[:, :3, 0] = x_axis
    mats[:, :3, 1] = y_axis
    mats[:, :3, 2] = z_axis
    mats[:, :3, 3] = pos
    return mats


def _table_collision_mask(trans: torch.Tensor, threshold: float = 0.054) -> torch.Tensor:
    pts_local = torch.tensor(
        [
            [0.0, 0.0, -0.02],
            [0.012, -0.09, 0.015],
            [-0.012, -0.09, 0.015],
            [0.012, 0.09, 0.015],
            [-0.012, 0.09, 0.015],
            [0.005, 0.09, 0.078],
            [0.005, -0.09, 0.078],
        ],
        dtype=torch.float32,
        device=trans.device,
    )
    pts_w = torch.einsum("nij,pj->npi", trans[:, :3, :3], pts_local) + trans[:, :3, 3:4].transpose(
        1, 2
    )
    return torch.all(pts_w[:, :, 2] > float(threshold), dim=1)


def _select_candidate_edges(
    pos: torch.Tensor,
    normals: torch.Tensor,
    sample: torch.Tensor,
    *,
    ball_radius: float,
    max_neighbors: int,
    table_thresh: float,
    max_edges: int,
) -> dict[str, torch.Tensor] | None:
    from torch_geometric.nn import radius

    rad_idx = radius(pos, pos[sample], r=ball_radius, max_num_neighbors=max_neighbors)
    rad_batch, rad_p = rad_idx[0], rad_idx[1]
    if rad_p.numel() < 10:
        return None
    sample_idx = sample[rad_batch]
    sample_pos = pos[sample_idx]
    des_normals = normals[rad_p]
    rel_pos = pos[rad_p] - sample_pos
    rel_norm = torch.linalg.norm(rel_pos, dim=-1)
    rel_unit = rel_pos / rel_norm.clamp(min=1e-7).unsqueeze(-1)

    x_axis = torch.cross(des_normals, rel_unit, dim=1)
    x_norm = torch.linalg.norm(x_axis, dim=-1)
    x_axis = x_axis / x_norm.clamp(min=1e-7).unsqueeze(-1)
    approaches = -F.normalize(torch.cross(x_axis, des_normals, dim=1), p=2, dim=1)
    depth_proj = -torch.sum(rel_pos * approaches, dim=-1)

    geom_mask = (
        (x_norm > 1e-4)
        & (approaches[:, 2] > -0.1)
        & (rel_norm > 0.003)
        & (rel_norm < 0.038)
        & (depth_proj > 0.0)
        & (depth_proj < 0.04)
    )
    if int(geom_mask.sum().item()) == 0:
        return None

    cand_poses = _orthogonal_grasps(
        depth_proj[geom_mask], approaches[geom_mask], des_normals[geom_mask], sample_pos[geom_mask]
    )
    all_edge_idx = torch.arange(rad_p.size(0), device=pos.device, dtype=torch.long)
    sel = all_edge_idx[geom_mask][_table_collision_mask(cand_poses, threshold=table_thresh)]
    if sel.numel() == 0:
        return None
    if sel.numel() > max_edges:
        pick = torch.linspace(0, sel.numel() - 1, steps=max_edges, device=pos.device).long()
        sel = sel[pick]
    sel, _ = torch.sort(sel)
    return {
        "radius_p_index": rad_p,
        "ball_batch": rad_batch,
        "ball_edges": torch.stack([sample_idx, rad_p], dim=1),
        "approaches": approaches[sel],
        "reindexes": sel,
        "relative_pos": rel_pos[sel],
        "depth_proj": depth_proj[sel],
    }


class EdgeGraspRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        install_pyg_shim()
        if self.repo_dir is None:
            raise ValueError("EdgeGraspNet requires --repo-dir.")
        for p in (str(self.repo_dir), str(self.repo_dir / "models")):
            if p not in sys.path:
                sys.path.insert(0, p)

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        mod_name = (
            "vn_edge_grasp_network"
            if bool(self.config.get("use_vn", False))
            else "edge_grasp_network"
        )
        importlib.import_module(mod_name)

    def load_model(self) -> None:
        self._setup_sys_path()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_vn = bool(self.config.get("use_vn", False))
        self.sample_num = int(self.config.get("sample_number", 48))
        self.ckpt_step = int(self.config.get("ckpt_step", 105 if self.use_vn else 180))
        if self.checkpoint is None:
            raise ValueError("EdgeGraspNet requires --checkpoint.")
        ckpt_dir = self.checkpoint if self.checkpoint.is_dir() else self.checkpoint.parent

        if self.use_vn:
            from vn_edge_grasp_network import EdgeGrasp as VNEdgeGrasp

            self.model: Any = VNEdgeGrasp(
                device=self.device, sample_num=self.sample_num, ubn=False, normal=True, aggr="max"
            )
            self.model.load(
                str(ckpt_dir / f"local_emd_model-ckpt-{self.ckpt_step}.pt"),
                str(ckpt_dir / f"global_emd_model-ckpt-{self.ckpt_step}.pt"),
                str(ckpt_dir / f"classifier_model-ckpt-{self.ckpt_step}.pt"),
                str(ckpt_dir / f"std-ckpt-{self.ckpt_step}.pt"),
            )
        else:
            from edge_grasp_network import EdgeGrasp

            self.model = EdgeGrasp(device=self.device, sample_num=self.sample_num)
            self.model.load(
                str(ckpt_dir / f"local_emd_model-ckpt-{self.ckpt_step}.pt"),
                str(ckpt_dir / f"global_emd_model-ckpt-{self.ckpt_step}.pt"),
                str(ckpt_dir / f"classifier_model-ckpt-{self.ckpt_step}.pt"),
            )

    def _preprocess_frame(
        self,
        scene_dir: Path,
        frame_id: int,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        voxel_size = float(self.config.get("voxel_size", 0.0045))
        table_height = float(self.config.get("table_height", 0.05))
        normal_radius = float(self.config.get("normal_radius", 0.04))
        normal_max_nn = int(self.config.get("normal_max_nn", 30))

        depth = np.asarray(
            Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"), dtype=np.float32
        )
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intr = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
        factor = float(meta["factor_depth"].squeeze())

        cloud = depth_to_point_cloud(depth, intr, factor, organized=True)
        valid = (depth > 0) & (cloud[:, :, 2] > 0.05) & (cloud[:, :, 2] < 2.0)
        fg = valid & (seg > 0)
        if int(fg.sum()) < 64:
            return frame_id, None, None, None, None

        t_table_cam = np.dot(align_mat, cam_pose).astype(np.float64)
        t_table_cam[2, 3] += table_height
        t_cam_table = np.linalg.inv(t_table_cam).astype(np.float32)
        fg_tab = cloud[fg] @ t_table_cam[:3, :3].T + t_table_cam[:3, 3]
        lo, hi = fg_tab.min(axis=0), fg_tab.max(axis=0)
        all_cam = cloud[valid]
        all_tab = all_cam @ t_table_cam[:3, :3].T + t_table_cam[:3, 3]
        ws_mask = (
            (all_tab[:, 0] > lo[0] - 0.03)
            & (all_tab[:, 0] < hi[0] + 0.03)
            & (all_tab[:, 1] > lo[1] - 0.03)
            & (all_tab[:, 1] < hi[1] + 0.03)
            & (all_tab[:, 2] > table_height - 0.01)
            & (all_tab[:, 2] < hi[2] + 0.03)
        )
        ws_cam = all_cam[ws_mask].astype(np.float32, copy=False)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(fg_tab)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        if len(pcd.points) < 32:
            return frame_id, None, None, None, None
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=normal_radius, max_nn=normal_max_nn
            )
        )
        pcd.orient_normals_towards_camera_location(
            camera_location=t_cam_table[:3, 3].astype(np.float64)
        )
        return (
            frame_id,
            np.asarray(pcd.points, dtype=np.float32),
            np.asarray(pcd.normals, dtype=np.float32),
            t_cam_table,
            ws_cam,
        )

    def _infer_frame(
        self,
        frame_id: int,
        pts_np: np.ndarray,
        nrm_np: np.ndarray,
        t_cam_table: np.ndarray,
        ws_cam: np.ndarray,
    ) -> np.ndarray:
        from torch_geometric.data import Data

        pos = torch.from_numpy(pts_np).to(self.device)
        normals = torch.from_numpy(nrm_np).to(self.device)
        if pos.size(0) < 16:
            return np.zeros((0, 17), dtype=np.float32)

        sample = _fps_gpu(pos, self.sample_num, seed_idx=frame_id * 17)
        edges = _select_candidate_edges(
            pos,
            normals,
            sample,
            ball_radius=float(self.config.get("ball_radius", 0.05)),
            max_neighbors=int(self.config.get("max_neighbors", 256)),
            table_thresh=float(self.config.get("table_thresh", 0.054)),
            max_edges=int(self.config.get("max_edges", 1500)),
        )
        if edges is None:
            return np.zeros((0, 17), dtype=np.float32)

        data = Data(pos=pos, normals=normals, sample=sample, **edges)
        with torch.no_grad():
            logits, depth_p, appr_p, spos_p, dnrm_p = self.model.act(data)
            scores = torch.sigmoid(logits)
            mats_tab = _orthogonal_grasps(depth_p, appr_p, dnrm_p, spos_p)

        width_pad_m = float(self.config.get("width_pad_m", 0.024))
        half_w = torch.abs(torch.sum(edges["relative_pos"] * dnrm_p, dim=-1))
        widths = torch.clamp(2.0 * half_w + width_pad_m, min=0.015, max=0.095)
        mats_cam = np.matmul(
            t_cam_table.astype(np.float64)[None, :, :], mats_tab.cpu().numpy().astype(np.float64)
        )
        spec = GripperFrameSpec(
            basis_to_graspnet=R_Z_APPROACH_Y_CLOSING_TO_GRASPNET,
            tip_offset_m=float(self.config.get("tip_offset_m", 0.065)),
            depth=float(self.config.get("grasp_depth", 0.02)),
            max_width=0.1,
        )
        arr = se3_to_graspnet(
            mats_cam,
            scores.cpu().numpy().astype(np.float32),
            widths.cpu().numpy().astype(np.float32),
            spec=spec,
        )
        arr = arr[np.argsort(-arr[:, 0], kind="mergesort")]
        col_thresh = float(self.config.get("collision_thresh", 0.01))
        if col_thresh > 0 and ws_cam is not None and len(ws_cam) > 0:
            cmask = model_free_collision_detect_gpu(
                arr,
                ws_cam,
                device=self.device,
                voxel_size=float(self.config.get("voxel_size_cd", 0.01)),
                approach_dist=0.05,
                collision_thresh=col_thresh,
            )
            arr = arr[~cmask]
        max_grasps = int(self.config.get("max_grasps", 256))
        return np.ascontiguousarray(arr[:max_grasps], dtype=np.float32)

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")
        with ThreadPoolExecutor(max_workers=8) as pool:
            prepped = list(
                pool.map(
                    lambda fid: self._preprocess_frame(scene_dir, fid, cam_poses[fid], align_mat),
                    range(self.num_frames),
                )
            )
        results: list[np.ndarray] = []
        for fid, pts_np, nrm_np, t_cam_table, ws_cam in prepped:
            if pts_np is None or nrm_np is None or t_cam_table is None or ws_cam is None:
                results.append(np.zeros((0, 17), dtype=np.float32))
            else:
                results.append(self._infer_frame(fid, pts_np, nrm_np, t_cam_table, ws_cam))
        return results


if __name__ == "__main__":
    EdgeGraspRunner.cli_main()
