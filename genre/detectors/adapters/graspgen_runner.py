"""GenRe managed runner for NVIDIA GraspGenX (`graspgen`, zero-shot SE(3) diffusion)."""

from __future__ import annotations

import importlib
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as scio
import torch
from PIL import Image

from genre.core.pose import franka_to_graspnet
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    model_free_collision_detect_gpu,
)
from genre.detectors.base import BaseSceneRunner


class GraspGenRunner(BaseSceneRunner):
    def _configure_env(self) -> None:
        if self.repo_dir is None:
            raise ValueError("GraspGenX requires --repo-dir.")
        if self.checkpoint:
            ckpt_dir = Path(self.checkpoint)
            ckpt_root = ckpt_dir.parent if ckpt_dir.name == "release" else ckpt_dir
            os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(ckpt_root)
        else:
            os.environ.setdefault("GRASPGENX_CHECKPOINT_DIR", str(self.repo_dir / "assets"))
        gd_dir = self.repo_dir / "ext" / "gripper_descriptions"
        os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(
            gd_dir if gd_dir.is_dir() else self.repo_dir / "assets"
        )
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

    def self_check(self) -> None:
        super().self_check()
        self._configure_env()
        for mod in (
            "graspgenx.grasp_server",
            "graspgenx.samplers",
            "graspgenx.utils.checkpoint_io",
        ):
            importlib.import_module(mod)
        if self.checkpoint and Path(self.checkpoint).is_dir():
            ckpt_release = Path(self.checkpoint)
            for rel in ("gen/epoch_736.pth", "dis/epoch_1056.pth"):
                if not (ckpt_release / rel).is_file():
                    raise FileNotFoundError(
                        f"Missing GraspGenX checkpoint file: {ckpt_release / rel}"
                    )

    def load_model(self) -> None:
        self._configure_env()
        from graspgenx.grasp_server import GraspGenXSampler, load_grasp_gen_model
        from graspgenx.utils.checkpoint_io import load_model_cfg

        if self.checkpoint is None or self.repo_dir is None:
            raise ValueError("GraspGenX requires both --checkpoint and --repo-dir.")
        logging.getLogger("graspgenx").setLevel(logging.WARNING)
        self._SamplerCls = GraspGenXSampler
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        ckpt_release = Path(self.checkpoint)
        gen_dir, dis_dir = ckpt_release / "gen", ckpt_release / "dis"
        cfg = load_model_cfg(
            str(gen_dir),
            str(dis_dir),
            str(next(gen_dir.glob("*.pth"))),
            str(next(dis_dir.glob("*.pth"))),
        )
        self.sampler = GraspGenXSampler(
            cfg,
            gripper_name=str(self.config.get("gripper_name", "franka_panda")),
            assets_dir=str(self.repo_dir / "assets"),
            use_fast_inference=False,
            diffusion_grasps=int(self.config.get("num_grasps_per_obj", 100)),
            obb_grasps=0,
            model=load_grasp_gen_model(cfg),
        )

    def _load_frame_objects(
        self,
        scene_dir: Path,
        frame_id: int,
        min_obj_points: int,
    ) -> tuple[int, list[np.ndarray], np.ndarray | None]:
        depth = np.asarray(Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"))
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intrinsic = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
        factor_depth = float(meta["factor_depth"].squeeze())

        cloud = depth_to_point_cloud(depth, intrinsic, factor_depth, organized=True)
        valid = depth > 0
        if not np.any(valid):
            return frame_id, [], None
        obj_pcs = [
            cloud[valid & (seg == uid)].astype(np.float32, copy=False)
            for uid in np.unique(seg[valid])
            if uid > 0
        ]
        obj_pcs = [pts for pts in obj_pcs if len(pts) >= min_obj_points]
        scene_pc = cloud[valid & (cloud[..., 2] < 1.5)].astype(np.float32, copy=False)
        return frame_id, obj_pcs, scene_pc

    def _run_object_batches(
        self,
        flat_pcs: list[np.ndarray],
        flat_fids: list[int],
        *,
        scene_id: int,
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
        num_grasps = int(self.config.get("num_grasps_per_obj", 100))
        obj_batch_size = int(self.config.get("object_batch_size", 64))
        remove_outliers = bool(self.config.get("remove_outliers", False))
        per_frame_t: list[list[np.ndarray]] = [[] for _ in range(self.num_frames)]
        per_frame_c: list[list[np.ndarray]] = [[] for _ in range(self.num_frames)]

        torch.manual_seed(scene_id)
        np.random.seed(scene_id)
        for start in range(0, len(flat_pcs), obj_batch_size):
            batch_pcs = flat_pcs[start : start + obj_batch_size]
            batch_fids = flat_fids[start : start + obj_batch_size]
            with torch.no_grad():
                batch_res: Any = self._SamplerCls.run_inference_batch(
                    batch_pcs,
                    self.sampler,
                    grasp_threshold=-1.0,
                    num_grasps=num_grasps,
                    topk_num_grasps=num_grasps,
                    remove_outliers=remove_outliers,
                )
            for fid, (grasps, conf) in zip(batch_fids, batch_res, strict=True):
                if len(grasps) > 0:
                    g_np = (
                        grasps.detach().cpu().numpy()
                        if isinstance(grasps, torch.Tensor)
                        else np.asarray(grasps)
                    )
                    c_np = (
                        conf.detach().cpu().numpy()
                        if isinstance(conf, torch.Tensor)
                        else np.asarray(conf)
                    )
                    per_frame_t[fid].append(g_np.astype(np.float32, copy=False))
                    per_frame_c[fid].append(c_np.astype(np.float32, copy=False))
        return per_frame_t, per_frame_c

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        min_obj_points = int(self.config.get("min_obj_points", 100))
        tip_offset = float(self.config.get("tip_offset_m", 0.125))
        depth_gn = float(self.config.get("depth", 0.04))
        width_val = float(self.config.get("width", 0.095))
        max_width = float(self.config.get("max_width", 0.1))
        collision_thresh = float(self.config.get("collision_thresh", 0.01))
        voxel_size_cd = float(self.config.get("voxel_size_cd", 0.01))

        with ThreadPoolExecutor(max_workers=12) as pool:
            loaded = list(
                pool.map(
                    lambda fid: self._load_frame_objects(scene_dir, fid, min_obj_points),
                    range(self.num_frames),
                )
            )

        flat_fids: list[int] = []
        flat_pcs: list[np.ndarray] = []
        scene_pcs: dict[int, np.ndarray] = {}
        for fid, obj_pcs, scene_pc in loaded:
            if scene_pc is not None:
                scene_pcs[fid] = scene_pc
            for pc in obj_pcs:
                flat_fids.append(fid)
                flat_pcs.append(pc)

        per_frame_t, per_frame_c = self._run_object_batches(flat_pcs, flat_fids, scene_id=scene_id)
        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        for fid in range(self.num_frames):
            if not per_frame_t[fid]:
                continue
            mats = np.concatenate(per_frame_t[fid], axis=0)
            confs = np.concatenate(per_frame_c[fid], axis=0)
            keep = np.isfinite(confs) & np.isfinite(mats.reshape(-1, 16)).all(axis=1)
            if not np.any(keep):
                continue
            arr = franka_to_graspnet(
                mats[keep],
                confs[keep],
                np.full(int(keep.sum()), width_val, dtype=np.float32),
                tip_offset_m=tip_offset,
                depth=depth_gn,
                max_width=max_width,
                closing_axis="x",
            )
            if (
                len(arr) > 0
                and collision_thresh > 0
                and fid in scene_pcs
                and len(scene_pcs[fid]) > 0
            ):
                cmask = model_free_collision_detect_gpu(
                    arr,
                    scene_pcs[fid],
                    device=self.device,
                    voxel_size=voxel_size_cd,
                    approach_dist=0.05,
                    collision_thresh=collision_thresh,
                )
                arr = arr[~cmask]
            results[fid] = np.asarray(arr, dtype=np.float32)
        return results


if __name__ == "__main__":
    GraspGenRunner.cli_main()
