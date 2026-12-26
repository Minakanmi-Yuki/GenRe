"""GenRe managed runner for 6-DoF GraspNet (`6dof_graspnet`, ICCV 2019)."""

from __future__ import annotations

import importlib
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from genre.core.paths import EXTERNAL_DIR
from genre.core.pose import R_FRANKA_TO_GRASPNET, GripperFrameSpec, se3_to_graspnet
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    model_free_collision_detect_gpu,
)
from genre.detectors.base import BaseSceneRunner


class _GroupAll(nn.Module):
    def __init__(self, use_xyz: bool = True) -> None:
        super().__init__()
        self.use_xyz = use_xyz

    def forward(
        self,
        xyz: torch.Tensor,
        new_xyz: torch.Tensor | None,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del new_xyz
        grouped_xyz = xyz.transpose(1, 2).unsqueeze(2)
        if features is None:
            return grouped_xyz
        grouped_feat = features.unsqueeze(2)
        return torch.cat([grouped_xyz, grouped_feat], dim=1) if self.use_xyz else grouped_feat


def _make_pointnet_sa_module(pointnet2_utils: object) -> type[nn.Module]:
    class PointnetSAModule(nn.Module):
        def __init__(
            self,
            *,
            mlp: list[int],
            npoint: int | None = None,
            radius: float | None = None,
            nsample: int | None = None,
            bn: bool = True,
            use_xyz: bool = True,
        ) -> None:
            super().__init__()
            self.npoint = npoint
            if npoint is not None:
                if radius is None or nsample is None:
                    raise ValueError("radius and nsample are required when npoint is set.")
                grouper: nn.Module = pointnet2_utils.QueryAndGroup(radius, nsample, use_xyz=use_xyz)
            else:
                grouper = _GroupAll(use_xyz=use_xyz)
            self.groupers = nn.ModuleList([grouper])
            mlp_spec = list(mlp)
            if use_xyz:
                mlp_spec[0] += 3
            layers: list[nn.Module] = []
            for idx in range(len(mlp_spec) - 1):
                layers.append(
                    nn.Conv2d(mlp_spec[idx], mlp_spec[idx + 1], kernel_size=1, bias=not bn)
                )
                if bn:
                    layers.append(nn.BatchNorm2d(mlp_spec[idx + 1]))
                layers.append(nn.ReLU(inplace=True))
            self.mlps = nn.ModuleList([nn.Sequential(*layers)])

        def forward(
            self,
            xyz: torch.Tensor,
            features: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            xyz_c = xyz.contiguous()
            if self.npoint is not None:
                fps_idx = pointnet2_utils.furthest_point_sample(xyz_c, self.npoint)
                new_xyz = (
                    pointnet2_utils.gather_operation(xyz_c.transpose(1, 2).contiguous(), fps_idx)
                    .transpose(1, 2)
                    .contiguous()
                )
            else:
                new_xyz = None
            feat_c = features.contiguous() if features is not None else None
            out = self.mlps[0](self.groupers[0](xyz_c, new_xyz, feat_c))
            return new_xyz, F.max_pool2d(out, kernel_size=(1, out.size(3))).squeeze(-1)

    return PointnetSAModule


def _install_pointnet2_ops_shim() -> None:
    if "pointnet2_ops.pointnet2_modules" in sys.modules:
        return
    pn2_dir = str(EXTERNAL_DIR / "FGC-GraspNet" / "pointnet2")
    if pn2_dir not in sys.path:
        sys.path.insert(0, pn2_dir)
    import pointnet2_utils

    pkg = types.ModuleType("pointnet2_ops")
    mod = types.ModuleType("pointnet2_ops.pointnet2_modules")
    mod.PointnetSAModule = _make_pointnet_sa_module(pointnet2_utils)
    pkg.pointnet2_modules = mod
    sys.modules["pointnet2_ops"] = pkg
    sys.modules["pointnet2_ops.pointnet2_modules"] = mod


def _quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, p=2, dim=-1)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack(
        [
            torch.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1
            ),
            torch.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1
            ),
            torch.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1
            ),
        ],
        dim=-2,
    )


def _euler_xyz_to_rotmat(eulers: torch.Tensor) -> torch.Tensor:
    ax, ay, az = eulers[:, 0], eulers[:, 1], eulers[:, 2]
    cx, sx, cy, sy, cz, sz = (
        torch.cos(ax),
        torch.sin(ax),
        torch.cos(ay),
        torch.sin(ay),
        torch.cos(az),
        torch.sin(az),
    )
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], dim=-1).view(-1, 3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], dim=-1).view(-1, 3, 3)
    rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], dim=-1).view(-1, 3, 3)
    return torch.matmul(rz, torch.matmul(ry, rx))


def _quat_wxyz_to_euler_zyx(q: torch.Tensor) -> torch.Tensor:
    q0, q1, q2, q3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack(
        [
            torch.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2)),
            torch.asin(torch.clamp(2 * (q0 * q2 - q3 * q1), -1.0 + 1e-6, 1.0 - 1e-6)),
            torch.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3)),
        ],
        dim=-1,
    )


def _estimate_widths(
    h_obj: np.ndarray,
    sub_pc: np.ndarray,
    *,
    tip_offset_m: float,
    default_width: float,
) -> np.ndarray:
    pinch = h_obj[:, :3, 3] + tip_offset_m * h_obj[:, :3, 2]
    local = np.einsum("kpj,kjm->kpm", sub_pc[None, :, :] - pinch[:, None, :], h_obj[:, :3, :3])
    in_mouth = (
        (np.abs(local[:, :, 2]) < 0.025)
        & (np.abs(local[:, :, 1]) < 0.015)
        & (np.abs(local[:, :, 0]) < 0.045)
    )
    widths = np.full((len(h_obj),), default_width, dtype=np.float32)
    for gi in range(len(h_obj)):
        xs = local[gi, in_mouth[gi], 0]
        if len(xs) >= 3:
            widths[gi] = float(np.clip(2.0 * np.percentile(np.abs(xs), 95) + 0.016, 0.02, 0.088))
    return widths


class SixDoFGraspNetRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        _install_pointnet2_ops_shim()
        if self.repo_dir is None:
            raise ValueError("6-DoF GraspNet requires --repo-dir.")
        sp = str(self.repo_dir)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        importlib.import_module("models.networks")

    def load_model(self) -> None:
        self._setup_sys_path()
        from models.networks import GraspEvaluator, GraspSamplerGAN, GraspSamplerVAE

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.checkpoint is None or self.repo_dir is None:
            raise ValueError("6-DoF GraspNet requires both --checkpoint and --repo-dir.")
        ckpt_root = self.checkpoint.parent.parent if self.checkpoint.is_file() else self.checkpoint
        self.sampler_arch = str(self.config.get("sampler_arch", "vae")).lower()
        model_scale = int(self.config.get("model_scale", 1))
        pn_radius = float(self.config.get("pointnet_radius", 0.02))
        pn_nclusters = int(self.config.get("pointnet_nclusters", 128))
        latent_size = int(self.config.get("latent_size", 2))

        if self.sampler_arch == "gan":
            self.sampler = GraspSamplerGAN(
                model_scale, pn_radius, pn_nclusters, latent_size, self.device
            ).to(self.device)
            sampler_path = ckpt_root / "gan_pretrained" / "latest_net.pth"
        else:
            self.sampler = GraspSamplerVAE(
                model_scale, pn_radius, pn_nclusters, latent_size, self.device
            ).to(self.device)
            sampler_path = ckpt_root / "vae_pretrained" / "latest_net.pth"

        self.sampler.load_state_dict(
            torch.load(str(sampler_path), map_location="cpu", weights_only=False)[
                "model_state_dict"
            ],
            strict=True,
        )
        self.sampler.eval().requires_grad_(False)
        self.evaluator = GraspEvaluator(model_scale, pn_radius, pn_nclusters, self.device).to(
            self.device
        )
        eval_path = ckpt_root / "evaluator_pretrained" / "latest_net.pth"
        self.evaluator.load_state_dict(
            torch.load(str(eval_path), map_location="cpu", weights_only=False)["model_state_dict"],
            strict=True,
        )
        self.evaluator.eval().requires_grad_(False)

        cp_raw = np.load(str(self.repo_dir / "gripper_control_points" / "panda.npy"))[:, :3]
        cp6 = np.asarray(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], cp_raw[0], cp_raw[1], cp_raw[-2], cp_raw[-1]],
            dtype=np.float32,
        )
        self.control_pts = torch.from_numpy(cp6).to(self.device)
        grid_res = int(self.config.get("latent_grid_res", 5))
        lo, hi = (0.05, 0.95) if self.sampler_arch == "gan" else (-2.0, 2.0)
        lin = torch.linspace(lo, hi, grid_res, device=self.device)
        g0, g1 = torch.meshgrid(lin, lin, indexing="ij")
        self.dense_latents = torch.stack([g0.reshape(-1), g1.reshape(-1)], dim=-1)

    def _eval_and_refine(
        self,
        pcs_rep: torch.Tensor,
        qt: torch.Tensor,
        refine_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if refine_steps <= 0:
            with torch.no_grad():
                rots_t = _quat_wxyz_to_rotmat(qt[:, :4])
                trans = qt[:, 4:7]
                cp = torch.matmul(
                    self.control_pts.unsqueeze(0).expand(rots_t.shape[0], -1, -1),
                    rots_t.transpose(1, 2),
                ) + trans.unsqueeze(1)
                logits_f, _ = self.evaluator(pcs_rep, cp)
            return logits_f, rots_t, trans

        eulers = _quat_wxyz_to_euler_zyx(qt[:, :4]).detach().requires_grad_(True)
        trans = qt[:, 4:7].detach().requires_grad_(True)
        for _ in range(refine_steps):
            rot = _euler_xyz_to_rotmat(eulers)
            cp = torch.matmul(
                self.control_pts.unsqueeze(0).expand(rot.shape[0], -1, -1), rot.transpose(1, 2)
            ) + trans.unsqueeze(1)
            logits, _ = self.evaluator(pcs_rep, cp)
            grad_e, grad_t = torch.autograd.grad(torch.sigmoid(logits).sum(), (eulers, trans))
            alpha = torch.clamp(
                0.01 / torch.linalg.norm(grad_t, dim=-1).clamp(min=1e-6), max=1.0
            ).unsqueeze(-1)
            eulers = (eulers + grad_e * alpha).detach().requires_grad_(True)
            trans = (trans + grad_t * alpha).detach().requires_grad_(True)
        with torch.no_grad():
            rots_t = _euler_xyz_to_rotmat(eulers)
            cp_final = torch.matmul(
                self.control_pts.unsqueeze(0).expand(rots_t.shape[0], -1, -1),
                rots_t.transpose(1, 2),
            ) + trans.unsqueeze(1)
            logits_f, _ = self.evaluator(pcs_rep, cp_final)
        return logits_f, rots_t, trans

    def _load_frame(
        self,
        scene_dir: Path,
        frame_id: int,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
    ) -> tuple[int, list[tuple[np.ndarray, np.ndarray]], np.ndarray | None]:
        n_obj_pts = int(self.config.get("num_obj_points", 1024))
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
        if not np.any(fg):
            return frame_id, [], None

        table_trans = np.dot(align_mat, cam_pose).astype(np.float32)
        all_cam = cloud[valid]
        fg_tab = cloud[fg] @ table_trans[:3, :3].T + table_trans[:3, 3]
        lo, hi = fg_tab.min(axis=0), fg_tab.max(axis=0)
        all_tab = all_cam @ table_trans[:3, :3].T + table_trans[:3, 3]
        ws_mask = (
            (all_tab[:, 0] > lo[0] - 0.03)
            & (all_tab[:, 0] < hi[0] + 0.03)
            & (all_tab[:, 1] > lo[1] - 0.03)
            & (all_tab[:, 1] < hi[1] + 0.03)
            & (all_tab[:, 2] > -0.01)
            & (all_tab[:, 2] < hi[2] + 0.03)
        )
        rng = np.random.default_rng(2000 + frame_id)
        obj_items: list[tuple[np.ndarray, np.ndarray]] = []
        for oi in np.unique(seg[fg]):
            pts_o = cloud[valid & (seg == oi)]
            if len(pts_o) < 32:
                continue
            idx = rng.choice(len(pts_o), size=n_obj_pts, replace=len(pts_o) < n_obj_pts)
            sub = pts_o[idx].astype(np.float32)
            obj_items.append((sub, sub.mean(axis=0)))
        return frame_id, obj_items, all_cam[ws_mask].astype(np.float32, copy=False)

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")
        refine_steps = int(self.config.get("refine_steps", 5))
        tip_offset_m = float(self.config.get("tip_offset_m", 0.10527))
        default_width = float(self.config.get("default_width", 0.075))
        spec = GripperFrameSpec(
            basis_to_graspnet=R_FRANKA_TO_GRASPNET,
            tip_offset_m=tip_offset_m,
            depth=float(self.config.get("grasp_depth", 0.02)),
            max_width=0.1,
        )

        with ThreadPoolExecutor(max_workers=8) as pool:
            loaded = list(
                pool.map(
                    lambda fid: self._load_frame(scene_dir, fid, cam_poses[fid], align_mat),
                    range(self.num_frames),
                )
            )
        flat_jobs: list[tuple[int, np.ndarray, np.ndarray]] = []
        ws_by_frame: dict[int, np.ndarray] = {}
        for fid, obj_items, ws_cam in loaded:
            if ws_cam is not None:
                ws_by_frame[fid] = ws_cam
            for sub, mean_o in obj_items:
                flat_jobs.append((fid, sub, mean_o))

        k_lat = int(self.dense_latents.shape[0])
        obj_chunk = max(1, int(self.config.get("eval_batch_size", 256)) // k_lat)
        per_frame_chunks: dict[int, list[np.ndarray]] = {fid: [] for fid in range(self.num_frames)}
        for start in range(0, len(flat_jobs), obj_chunk):
            batch = flat_jobs[start : start + obj_chunk]
            n_obj = len(batch)
            pcs_t = torch.from_numpy(
                np.stack([b[1] - b[2][None, :] for b in batch], axis=0).astype(np.float32)
            ).to(self.device)
            pcs_rep = pcs_t.unsqueeze(1).repeat(1, k_lat, 1, 1).reshape(n_obj * k_lat, -1, 3)
            z_rep = self.dense_latents.unsqueeze(0).repeat(n_obj, 1, 1).reshape(n_obj * k_lat, -1)
            with torch.no_grad():
                qt, _ = self.sampler.decode(pcs_rep, z_rep.clone())
            logits_f, rots_t, trans_t = self._eval_and_refine(pcs_rep, qt, refine_steps)
            scores_all = torch.sigmoid(logits_f).squeeze(-1).cpu().numpy().reshape(n_obj, k_lat)
            rots_all = rots_t.cpu().numpy().reshape(n_obj, k_lat, 3, 3).astype(np.float64)
            trans_all = trans_t.cpu().numpy().reshape(n_obj, k_lat, 3).astype(np.float64)
            for bi, (fid, sub_pc, mean_o) in enumerate(batch):
                h_obj = np.broadcast_to(np.eye(4, dtype=np.float64), (k_lat, 4, 4)).copy()
                h_obj[:, :3, :3] = rots_all[bi]
                h_obj[:, :3, 3] = trans_all[bi] + mean_o[None, :]
                widths = _estimate_widths(
                    h_obj, sub_pc, tip_offset_m=tip_offset_m, default_width=default_width
                )
                arr = se3_to_graspnet(h_obj, scores_all[bi].astype(np.float32), widths, spec=spec)
                keep = np.isfinite(arr).all(axis=1) & (arr[:, 10] > -0.2)
                if np.any(keep):
                    per_frame_chunks[fid].append(arr[keep])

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
    SixDoFGraspNetRunner.cli_main()
