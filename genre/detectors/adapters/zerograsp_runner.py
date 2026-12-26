"""GenRe managed runner for ZeroGrasp (`zerograsp`, CVPR 2025)."""

from __future__ import annotations

import importlib
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.io as scio
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from genre.detectors.adapters._shims import (
    install_torch_scatter_shim,
    install_xformers_shim,
)
from genre.detectors.adapters.gpg_runner import _nms_indices
from genre.detectors.base import BaseSceneRunner

GRASP_MAX_WIDTH = 0.1
GRASP_MAX_DEPTH = 0.04


def _voxel_downsample_tensor(pts: torch.Tensor, voxel_size: float) -> torch.Tensor:
    if pts.numel() == 0 or voxel_size <= 0:
        return pts
    q = torch.floor(pts / float(voxel_size)).to(torch.int64)
    q = q - q.min(dim=0, keepdim=True).values
    keys = (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    keep = torch.ones_like(sorted_keys, dtype=torch.bool)
    if sorted_keys.numel() > 1:
        keep[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return pts[order[keep]]


def _install_zerograsp_shims(repo_dir: Path) -> None:
    install_xformers_shim()
    install_torch_scatter_shim()
    if "lightning.pytorch" not in sys.modules:
        pl_mod = types.ModuleType("lightning")
        pl_pt = types.ModuleType("lightning.pytorch")
        pl_pt.LightningModule = torch.nn.Module
        pl_mod.pytorch = pl_pt
        sys.modules["lightning"] = pl_mod
        sys.modules["lightning.pytorch"] = pl_pt

    for p in (
        repo_dir / "_deps",
        repo_dir / "submodules" / "ocnn-pytorch",
        repo_dir / "submodules" / "dwconv",
        repo_dir / "submodules" / "octree_feature_extractor",
        repo_dir,
    ):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)


class ZeroGraspRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("ZeroGrasp requires --repo-dir.")
        _install_zerograsp_shims(self.repo_dir)

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        for mod in ("dwconv", "ocnn", "ofe", "zerograsp.nets"):
            importlib.import_module(mod)

    def load_model(self) -> None:
        self._setup_sys_path()
        import segmentation_models_pytorch as smp
        from zerograsp.nets import ZeroGrasp
        from zerograsp.utils.config import parse_config

        if self.repo_dir is None or self.checkpoint is None:
            raise ValueError("ZeroGrasp requires both --repo-dir and --checkpoint.")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        orig_unet = smp.Unet

        def _unet_no_dl(*a: Any, **kw: Any) -> Any:
            kw["encoder_weights"] = None
            return orig_unet(*a, **kw)

        smp.Unet = _unet_no_dl
        saved_argv = list(sys.argv)
        try:
            sys.argv = ["zerograsp_runner"]
            cfg = parse_config(str(self.repo_dir / "configs" / "default.yaml"))
        finally:
            sys.argv = saved_argv

        cfg.img_height = int(self.config.get("img_height", 720))
        cfg.img_width = int(self.config.get("img_width", 1280))
        cfg.update_octree = True
        self.zg_cfg = cfg
        self.grid_size = float(cfg.grid_size)
        self.min_lod = int(cfg.min_lod)
        self.max_lod = int(cfg.max_lod)
        self.grid_res = 1 << self.min_lod

        self.model = ZeroGrasp(cfg).to(self.device)
        smp.Unet = orig_unet
        ckpt = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
        raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        sd = {k[6:] if k.startswith("model.") else k: v for k, v in raw_sd.items()}
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()

        rgb_h = int(self.config.get("rgb_height", 480))
        rgb_w = int(self.config.get("rgb_width", 640))
        self.rgb_transform = transforms.Compose(
            [
                transforms.Resize((rgb_h, rgb_w)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._ray_cache: dict[tuple[float, float, float, float, int, int], np.ndarray] = {}

    def _get_rays(self, intr: np.ndarray, h: int, w: int) -> np.ndarray:
        from zerograsp.utils.math import get_camera_rays

        key = (
            round(float(intr[0, 0]), 3),
            round(float(intr[1, 1]), 3),
            round(float(intr[0, 2]), 3),
            round(float(intr[1, 2]), 3),
            h,
            w,
        )
        if key not in self._ray_cache:
            self._ray_cache[key] = get_camera_rays(intr.astype(np.float32), (h, w)).astype(
                np.float32
            )
        return self._ray_cache[key]

    def _load_frame(
        self,
        scene_dir: Path,
        frame_id: int,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
    ) -> tuple[int, torch.Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rgb_t = self.rgb_transform(
            Image.open(scene_dir / "rgb" / f"{frame_id:04d}.png").convert("RGB")
        )
        depth_raw = np.asarray(
            Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"), dtype=np.float32
        )
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intr = np.asarray(meta["intrinsic_matrix"], dtype=np.float32).reshape(3, 3)
        depth_mm = depth_raw * np.float32(1000.0 / float(meta["factor_depth"].squeeze()))
        return frame_id, rgb_t, depth_mm, seg, intr, np.dot(align_mat, cam_pose).astype(np.float32)

    def _build_octree_batch(
        self,
        frame_id: int,
        rgb_t: torch.Tensor,
        depth_mm: np.ndarray,
        seg: np.ndarray,
        intr: np.ndarray,
    ) -> tuple[tuple[Any, ...], torch.Tensor] | None:
        from ocnn.octree import Points
        from zerograsp.utils.math import normalize_pts

        h, w = depth_mm.shape
        rays_pts_3d = torch.from_numpy(
            (self._get_rays(intr, h, w) * depth_mm[:, :, None]).astype(np.float32)
        )
        raw_obj_ids = [int(oi) for oi in np.unique(seg) if oi > 0]
        if not raw_obj_ids:
            return None

        pts_stride = int(self.config.get("pts_stride", 2))
        kernel = np.ones((5, 5), np.uint8)
        masks_list, dilated_list, pts_list, kept_ids = [], [], [], []
        for oi in raw_obj_ids:
            imask = (seg == oi) & (depth_mm > 10.0) & (depth_mm < 2000.0)
            if int(imask.sum()) < 20:
                continue
            pts_o = rays_pts_3d[imask].reshape(-1, 3)[::pts_stride]
            if pts_o.shape[0] < 10:
                continue
            masks_list.append(imask)
            dilated_list.append(cv2.dilate(imask.astype(np.uint8), kernel, iterations=1) > 0)
            pts_list.append(pts_o)
            kept_ids.append(oi)
        if not pts_list:
            return None

        z_min = (
            torch.min(torch.cat(pts_list, dim=0)[:, 2]) // self.grid_size
        ) * self.grid_size - 5.0 * self.grid_size
        norm_all = normalize_pts(torch.cat(pts_list, dim=0), z_min, self.grid_size, self.grid_res)
        final_masks, final_dilated, final_pts, final_lbl = [], [], [], []
        offset = 0
        for idx_o, pts_o in enumerate(pts_list):
            sub_norm = norm_all[offset : offset + pts_o.shape[0]]
            offset += pts_o.shape[0]
            in_cube = (sub_norm.abs() < 1.0).all(dim=1)
            cnt = int(in_cube.sum().item())
            if cnt < 10:
                continue
            final_masks.append(masks_list[idx_o])
            final_dilated.append(dilated_list[idx_o])
            final_pts.append(sub_norm[in_cube])
            final_lbl.append(torch.full((cnt, 1), kept_ids[idx_o], dtype=torch.long))
        if not final_pts:
            return None

        pts_3d_in = Points(points=torch.cat(final_pts, dim=0), labels=torch.cat(final_lbl, dim=0))
        pts_3d_in.clip()
        masks_arr, dilated_arr = np.stack(final_masks), np.stack(final_dilated)
        flat_d = dilated_arr[:, ::2, ::2].reshape(dilated_arr.shape[0], -1).astype(np.float32)
        overlap = (flat_d @ flat_d.T) > 0
        np.fill_diagonal(overlap, False)
        neighbor_masks = np.tensordot(overlap, masks_arr, axes=([1], [0])) > 0
        masks_pair = np.stack([masks_arr, neighbor_masks], axis=-1)[None]
        batch = (
            rgb_t[None].to(self.device),
            torch.from_numpy(masks_pair)[None].to(self.device),
            torch.from_numpy(depth_mm)[None].to(self.device),
            [pts_3d_in.to(self.device)],
            [rays_pts_3d],
            torch.from_numpy(intr)[None].to(self.device),
            z_min[None].to(self.device),
            [f"{frame_id:04d}"],
        )
        return batch, rays_pts_3d

    def _decode_and_filter(
        self,
        output: dict[str, Any],
        *,
        z_min: torch.Tensor,
        depth_mm: np.ndarray,
        rays_pts_3d: torch.Tensor,
        table_trans: np.ndarray,
    ) -> np.ndarray:
        from graspnetAPI import GraspGroup
        from zerograsp.nets.utils import get_xyz_from_octree
        from zerograsp.utils.collision_detector import ModelFreeCollisionDetector
        from zerograsp.utils.math import rotation_6d_to_matrix, unnormalize_pts

        octrees_out = output["octrees_out"]
        pcd, _ = get_xyz_from_octree(octrees_out, self.max_lod, nempty=True, return_batch=True)
        pcd = unnormalize_pts(pcd, z_min.to(self.device), self.grid_size, self.grid_res)
        normals = F.normalize(octrees_out.normals[self.max_lod], dim=-1)
        signal = octrees_out.features[self.max_lod]
        pcd = pcd - normals * signal[:, :1]

        sig_g = signal[:, 1:]
        validity, qual_raw = sig_g[:, 0:1].clamp(0.0, 1.0), sig_g[:, 1:2].clamp(0.0, 1.0)
        score_mode = str(self.config.get("score_mode", "validity_times_quality"))
        quality = (
            validity
            if score_mode == "validity"
            else (qual_raw if score_mode == "quality" else validity * qual_raw)
        )
        rot = rotation_6d_to_matrix(torch.cat([-sig_g[:, 5:8], sig_g[:, 2:5]], dim=-1))
        all_grasps = torch.cat(
            [
                quality,
                torch.clamp(sig_g[:, 9:10] * GRASP_MAX_WIDTH, 0.0, GRASP_MAX_WIDTH),
                torch.full_like(quality, 0.02),
                torch.clamp(sig_g[:, 8:9] * GRASP_MAX_DEPTH, 0.0, GRASP_MAX_DEPTH),
                rot.reshape(-1, 9),
                pcd / 1000.0,
                torch.full_like(quality, -1.0),
            ],
            dim=-1,
        )
        all_grasps = all_grasps[torch.isfinite(all_grasps).all(dim=-1) & (quality[:, 0] > 0.01)]
        if all_grasps.shape[0] == 0:
            return np.zeros((0, 17), dtype=np.float32)

        k_keep = min(int(all_grasps.shape[0]), int(self.config.get("pre_col_topk", 1999)))
        if k_keep % 500 == 0 and k_keep > 1:
            k_keep -= 1
        order = (
            torch.topk(all_grasps[:, 0], k=k_keep, largest=True).indices
            if all_grasps.shape[0] > k_keep
            else torch.argsort(all_grasps[:, 0], descending=True)
        )
        gg = GraspGroup(all_grasps[order].cpu().numpy().astype(np.float32))

        if bool(self.config.get("use_collision_detection", True)) and len(gg) > 0:
            depth_pts = (
                rays_pts_3d[(depth_mm > 10.0) & (depth_mm < 2000.0)].reshape(-1, 3)[::16] / 1000.0
            )
            cd_voxel = float(self.config.get("cd_voxel_size", 0.005))
            pcd_m = (
                _voxel_downsample_tensor(pcd / 1000.0, cd_voxel) if cd_voxel > 0 else (pcd / 1000.0)
            )
            dpt_m = (
                _voxel_downsample_tensor(depth_pts.to(self.device), cd_voxel)
                if cd_voxel > 0
                else depth_pts.to(self.device)
            )
            mfcd = ModelFreeCollisionDetector(
                pcd_m, normals[: len(pcd_m)], dpt_m, use_collision_constraints=True
            )
            mfcd.empty_thresh = int(self.config.get("cd_empty_thresh", 3))
            tbl_t = (
                torch.from_numpy(table_trans).to(self.device)
                if bool(self.config.get("use_table_collision", True))
                else None
            )
            col_mask, delta_w, ref_d = mfcd.detect(gg, table_trans=tbl_t)
            gg.grasp_group_array[:, 1] = np.clip(
                gg.grasp_group_array[:, 1] + delta_w, 0.0, GRASP_MAX_WIDTH
            )
            gg.grasp_group_array[:, 3] = np.clip(ref_d, 0.0, GRASP_MAX_DEPTH)
            if (~col_mask).sum() == 0:
                return np.zeros((0, 17), dtype=np.float32)
            gg = gg[~col_mask]

        out = np.asarray(gg.grasp_group_array, dtype=np.float32)
        if len(out) == 0:
            return out
        out = out[np.argsort(-out[:, 0], kind="mergesort")]
        nms_trans = float(self.config.get("nms_translation", 0.02))
        max_grasps = int(self.config.get("max_grasps", 512))
        if nms_trans > 0 and len(out) > 1:
            keep = _nms_indices(
                np.ascontiguousarray(out, dtype=np.float32),
                nms_trans,
                float(np.deg2rad(float(self.config.get("nms_rotation_deg", 20.0)))),
                max_grasps,
            )
            return np.ascontiguousarray(out[keep], dtype=np.float32)
        return np.ascontiguousarray(out[:max_grasps], dtype=np.float32)

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")
        with ThreadPoolExecutor(max_workers=8) as pool:
            loaded = list(
                pool.map(
                    lambda fid: self._load_frame(scene_dir, fid, cam_poses[fid], align_mat),
                    range(self.num_frames),
                )
            )
        results: list[np.ndarray] = []
        for fid, rgb_t, depth_mm, seg, intr, table_trans in loaded:
            try:
                built = self._build_octree_batch(fid, rgb_t, depth_mm, seg, intr)
                if built is None:
                    results.append(np.zeros((0, 17), dtype=np.float32))
                    continue
                batch, rays_pts_3d = built
                with torch.no_grad():
                    results.append(
                        self._decode_and_filter(
                            self.model(batch),
                            z_min=batch[6][0],
                            depth_mm=depth_mm,
                            rays_pts_3d=rays_pts_3d,
                            table_trans=table_trans,
                        )
                    )
            except Exception as exc:
                print(
                    f"[zerograsp] scene_{scene_id:04d}/frame_{fid:04d} skipped: {exc}", flush=True
                )
                results.append(np.zeros((0, 17), dtype=np.float32))
        return results


if __name__ == "__main__":
    ZeroGraspRunner.cli_main()
