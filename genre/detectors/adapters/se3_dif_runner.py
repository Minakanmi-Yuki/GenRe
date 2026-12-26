"""GenRe managed runner for SE(3)-DiffusionFields (`se3_dif`, ICRA 2023)."""

from __future__ import annotations

import importlib
import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
from PIL import Image

from genre.core.pose import R_FRANKA_TO_GRASPNET, GripperFrameSpec, se3_to_graspnet
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    model_free_collision_detect_gpu,
)
from genre.detectors.base import BaseSceneRunner


def _skew(w: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(w[..., 0])
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    return torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )


def _so3_exp_map(w: torch.Tensor) -> torch.Tensor:
    theta_sq = (w * w).sum(dim=-1, keepdim=True).unsqueeze(-1)
    theta = torch.sqrt(theta_sq.clamp(min=1e-12))
    small = theta < 1e-3
    a = torch.where(
        small, 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0, torch.sin(theta) / theta
    )
    b = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(theta)) / theta_sq.clamp(min=1e-12),
    )
    k = _skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(k)
    return eye + a * k + b * torch.matmul(k, k)


def _so3_log_map(rot: torch.Tensor) -> torch.Tensor:
    trace = rot[..., 0, 0] + rot[..., 1, 1] + rot[..., 2, 2]
    theta = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    v = 0.5 * torch.stack(
        [
            rot[..., 2, 1] - rot[..., 1, 2],
            rot[..., 0, 2] - rot[..., 2, 0],
            rot[..., 1, 0] - rot[..., 0, 1],
        ],
        dim=-1,
    )
    scale = torch.where(
        theta < 1e-3, 1.0 + (theta * theta) / 6.0, theta / torch.sin(theta).clamp(min=1e-6)
    )
    return v * scale.unsqueeze(-1)


def _random_so3(n: int, device: torch.device, gen: torch.Generator | None = None) -> torch.Tensor:
    q = torch.randn((n, 4), device=device, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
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


def _install_theseus_stub() -> None:
    if "theseus" in sys.modules:
        return
    th_mod = types.ModuleType("theseus")
    th_geo = types.ModuleType("theseus.geometry")
    th_geo.SO3 = object
    th_mod.SO3 = object
    th_mod.geometry = th_geo
    sys.modules["theseus"] = th_mod
    sys.modules["theseus.geometry"] = th_geo


def _marginal_prob_std(t: float, sigma: float = 0.5) -> float:
    return float(np.sqrt((sigma ** (2.0 * t) - 1.0) / (2.0 * np.log(sigma))))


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


class SE3DifRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        _install_theseus_stub()
        if self.repo_dir is None:
            raise ValueError("SE(3)-DiffusionFields requires --repo-dir.")
        sp = str(self.repo_dir)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        importlib.import_module("se3dif.models.loader")

    def load_model(self) -> None:
        self._setup_sys_path()
        from se3dif.models.loader import load_pointcloud_grasp_diffusion

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.checkpoint is None:
            raise ValueError("SE(3)-DiffusionFields requires --checkpoint.")
        params_path = self.checkpoint.parent / "params.json"
        if not params_path.is_file():
            raise FileNotFoundError(
                f"Missing params.json next to SE3-Dif checkpoint: {params_path}"
            )
        specs = json.loads(params_path.read_text(encoding="utf-8"))
        self.model = load_pointcloud_grasp_diffusion(
            {
                "device": self.device,
                "NetworkArch": specs["NetworkArch"],
                "NetworkSpecs": specs["NetworkSpecs"],
            }
        )
        sd = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device, dtype=torch.float32)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _langevin_step(
        self,
        rot_cur: torch.Tensor,
        t_cur: torch.Tensor,
        *,
        step_idx: int,
        num_steps: int,
        sigma_t: float,
        gen: torch.Generator,
        noise_off: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = 1e-3
        phase = ((num_steps - step_idx) / float(num_steps)) + eps
        c_lr = 0.003 if noise_off else 1e-3 * ((_marginal_prob_std(phase) / sigma_t) ** 2)
        phi0 = torch.cat([t_cur, _so3_log_map(rot_cur)], dim=-1).detach().requires_grad_(True)
        total = int(rot_cur.shape[0])
        h_in = (
            torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(total, 1, 1)
        )
        h_in[:, :3, :3] = _so3_exp_map(phi0[:, 3:])
        h_in[:, :3, 3] = phi0[:, :3]
        t_phase = torch.full((total,), phase, device=self.device, dtype=torch.float32)
        d_phi = torch.autograd.grad(self.model(h_in, t_phase).sum(), phi0)[0]
        if noise_off:
            delta = -0.5 * c_lr * d_phi
        else:
            noise = torch.randn((total, 6), device=self.device, generator=gen) * 0.5
            delta = -0.5 * c_lr * d_phi + float(np.sqrt(c_lr)) * noise
        return torch.matmul(_so3_exp_map(delta[:, 3:]), rot_cur).detach(), (
            t_cur + delta[:, :3]
        ).detach()

    def _sample_langevin_batch(
        self,
        obj_pcs_scaled: torch.Tensor,
        *,
        grasps_per_obj: int,
        num_steps: int,
        t_fit: int,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total = int(obj_pcs_scaled.shape[0]) * grasps_per_obj
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        with torch.no_grad():
            z_obj = self.model.vision_encoder(obj_pcs_scaled)
            self.model.z = z_obj.unsqueeze(1).repeat(1, grasps_per_obj, 1).reshape(total, -1)

        rot = _random_so3(total, self.device, gen=gen)
        t_pos = torch.randn((total, 3), device=self.device, generator=gen)
        sigma_t = _marginal_prob_std(1e-3)
        for s in range(num_steps):
            rot, t_pos = self._langevin_step(
                rot,
                t_pos,
                step_idx=s,
                num_steps=num_steps,
                sigma_t=sigma_t,
                gen=gen,
                noise_off=False,
            )
        for _ in range(t_fit):
            rot, t_pos = self._langevin_step(
                rot,
                t_pos,
                step_idx=num_steps,
                num_steps=num_steps,
                sigma_t=sigma_t,
                gen=gen,
                noise_off=True,
            )
        with torch.no_grad():
            h_final = (
                torch.eye(4, device=self.device, dtype=torch.float32)
                .unsqueeze(0)
                .repeat(total, 1, 1)
            )
            h_final[:, :3, :3] = rot
            h_final[:, :3, 3] = t_pos
            energy = self.model(h_final, torch.full((total,), 1e-3, device=self.device)).squeeze(-1)
        return h_final, energy

    def _load_frame(
        self,
        scene_dir: Path,
        frame_id: int,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
    ) -> tuple[int, list[tuple[np.ndarray, np.ndarray]], np.ndarray | None]:
        n_obj_pts = int(self.config.get("num_obj_points", 512))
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
        rng = np.random.default_rng(1000 + frame_id)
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
        scale = float(self.config.get("scale_factor", 8.0))
        grasps_per_obj = int(self.config.get("grasps_per_obj", 24))
        obj_batch_size = int(self.config.get("obj_batch_size", 64))
        tip_offset_m = float(self.config.get("tip_offset_m", 0.09))
        spec = GripperFrameSpec(
            basis_to_graspnet=R_FRANKA_TO_GRASPNET,
            tip_offset_m=tip_offset_m,
            depth=float(self.config.get("grasp_depth", 0.02)),
            max_width=0.1,
        )
        default_width = float(self.config.get("default_width", 0.075))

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

        per_frame_chunks: dict[int, list[np.ndarray]] = {fid: [] for fid in range(self.num_frames)}
        for start in range(0, len(flat_jobs), obj_batch_size):
            batch = flat_jobs[start : start + obj_batch_size]
            pcs_t = torch.from_numpy(
                np.stack([(b[1] - b[2][None, :]) * scale for b in batch], axis=0).astype(np.float32)
            ).to(self.device)
            h_all, e_all = self._sample_langevin_batch(
                pcs_t,
                grasps_per_obj=grasps_per_obj,
                num_steps=int(self.config.get("T", 60)),
                t_fit=int(self.config.get("T_fit", 25)),
                seed=scene_id * 10000 + start,
            )
            h_np = h_all.cpu().numpy().reshape(len(batch), grasps_per_obj, 4, 4).astype(np.float64)
            e_np = e_all.cpu().numpy().reshape(len(batch), grasps_per_obj).astype(np.float32)
            for bi, (fid, sub_pc, mean_o) in enumerate(batch):
                h_obj = h_np[bi]
                h_obj[:, :3, 3] = h_obj[:, :3, 3] / scale + mean_o[None, :]
                widths = _estimate_widths(
                    h_obj, sub_pc, tip_offset_m=tip_offset_m, default_width=default_width
                )
                arr = se3_to_graspnet(h_obj, (-e_np[bi]).astype(np.float32), widths, spec=spec)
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
    SE3DifRunner.cli_main()
