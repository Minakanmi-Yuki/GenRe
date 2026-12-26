"""GenRe managed runner for FGC-GraspNet (`fgc`, ICRA 2022)."""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
from PIL import Image

from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    install_torch_six_shim,
    model_free_collision_detect_gpu,
    sample_point_cloud,
)
from genre.detectors.base import BaseSceneRunner


def _index_select(index: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
    rows = torch.arange(inp.shape[0], device=inp.device)
    return inp[rows, index]


class FGCGraspNetRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("FGC-GraspNet requires --repo-dir.")
        for p in (
            self.repo_dir / "knn",
            self.repo_dir / "pointnet2",
            self.repo_dir / "utils",
            self.repo_dir / "models",
            self.repo_dir / "dataset",
            self.repo_dir,
        ):
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)
        install_torch_six_shim()

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        importlib.import_module("pointnet2._ext")
        importlib.import_module("models.FGC_graspnet")

    def load_model(self) -> None:
        self._setup_sys_path()
        from graspnetAPI import GraspGroup
        from models.FGC_graspnet import FGC_graspnet
        from utils.collision_detector import ModelFreeCollisionDetector
        from utils.data_utils import get_workspace_mask
        from utils.loss_utils import GRASP_MAX_WIDTH, batch_viewpoint_params_to_matrix

        self._GraspGroup = GraspGroup
        self._MFCD = ModelFreeCollisionDetector
        self._get_workspace_mask = get_workspace_mask
        self._GRASP_MAX_WIDTH = GRASP_MAX_WIDTH
        self._vp_to_mat = batch_viewpoint_params_to_matrix

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = FGC_graspnet(
            input_feature_dim=0,
            num_view=int(self.config.get("num_view", 300)),
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax=0.02,
            is_training=False,
            is_demo=True,
        ).to(self.device)
        ckpt = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["model_state_dict"])
        self.net.eval()

    def _pred_decode(self, end_points: dict[str, torch.Tensor]) -> list[np.ndarray]:
        batch_size = len(end_points["point_clouds"])
        outputs: list[np.ndarray] = []
        for i in range(batch_size):
            objectness_score = end_points["objectness_score"][i].float()
            grasp_score = end_points["grasp_score_pred"][i].float().transpose(0, 1).view(-1, 12, 4)
            grasp_center = end_points["fp2_xyz"][i].float()
            approaching = -end_points["grasp_top_view_xyz"][i].float()
            grasp_width = torch.clamp(
                1.2 * end_points["grasp_width_pred"][i], min=0.0, max=self._GRASP_MAX_WIDTH
            )

            angle_cls = torch.argmax(end_points["grasp_angle_cls_pred"][i], dim=0)
            grasp_angle = angle_cls.float() / 12.0 * np.pi
            grasp_score = _index_select(angle_cls, grasp_score)

            depth_cls = torch.argmax(end_points["grasp_depth_cls_pred"][i], dim=0)
            grasp_depth = (depth_cls.float() + 1.0) * 0.01
            grasp_score = _index_select(depth_cls, grasp_score)
            grasp_width = _index_select(depth_cls, grasp_width.transpose(0, 1))

            obj_mask = torch.argmax(objectness_score, dim=0) == 1
            if not torch.any(obj_mask):
                outputs.append(np.zeros((0, 17), dtype=np.float32))
                continue

            gs = grasp_score[obj_mask].unsqueeze(-1)
            gw = grasp_width[obj_mask].unsqueeze(-1)
            gd = grasp_depth[obj_mask].unsqueeze(-1)
            ns = int(gs.shape[0])
            rot = self._vp_to_mat(approaching[obj_mask].view(ns, 3), grasp_angle[obj_mask].view(ns))
            arr = torch.cat(
                [
                    gs,
                    gw,
                    0.02 * torch.ones_like(gs),
                    gd,
                    rot.view(ns, 9),
                    grasp_center[obj_mask],
                    -1.0 * torch.ones_like(gs),
                ],
                dim=-1,
            )
            outputs.append(arr.detach().cpu().numpy().astype(np.float32, copy=False))
        return outputs

    def _load_frame_cloud(self, scene_dir: Path, scene_id: int, frame_id: int, num_point: int):
        depth = np.asarray(Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"))
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intrinsic = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
        factor_depth = float(meta["factor_depth"].squeeze())

        cloud = depth_to_point_cloud(depth, intrinsic, factor_depth, organized=True)
        ws_mask = self._get_workspace_mask(cloud, seg, trans=None, organized=True, outlier=0.02)
        cloud_masked = cloud[(depth > 0) & ws_mask]
        if len(cloud_masked) == 0:
            return frame_id, None, None
        rng = np.random.default_rng(scene_id * 1000 + frame_id)
        sampled, _ = sample_point_cloud(cloud_masked, num_point, rng=rng)
        return frame_id, sampled, cloud_masked

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        num_point = int(self.config.get("num_point", 20000))
        batch_size = int(self.config.get("batch_size", 16))
        collision_thresh = float(self.config.get("collision_thresh", 0.01))
        voxel_size = float(self.config.get("voxel_size", 0.01))

        with ThreadPoolExecutor(max_workers=8) as io_pool:
            loaded = list(
                io_pool.map(
                    lambda fid: self._load_frame_cloud(scene_dir, scene_id, fid, num_point),
                    range(self.num_frames),
                )
            )

        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        valid_items = [it for it in loaded if it[1] is not None]
        for start in range(0, len(valid_items), batch_size):
            batch = valid_items[start : start + batch_size]
            pts = torch.from_numpy(np.stack([it[1] for it in batch], axis=0)).to(self.device)
            with torch.no_grad():
                decoded = self._pred_decode(self.net({"point_clouds": pts}))
            for k, (fid, _, cloud_masked) in enumerate(batch):
                preds = decoded[k]
                if len(preds) > 0 and collision_thresh > 0:
                    cmask = model_free_collision_detect_gpu(
                        preds,
                        cloud_masked,
                        device=self.device,
                        voxel_size=voxel_size,
                        approach_dist=0.05,
                        collision_thresh=collision_thresh,
                    )
                    preds = preds[~cmask]
                results[fid] = np.asarray(preds, dtype=np.float32)
        return results


if __name__ == "__main__":
    FGCGraspNetRunner.cli_main()
