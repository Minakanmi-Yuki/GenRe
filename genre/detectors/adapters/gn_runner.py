"""GenRe managed runner for GraspNet-Baseline (`gn`, CVPR 2020)."""

from __future__ import annotations

import importlib
import sys

import numpy as np
import torch

from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    install_torch_six_shim,
    load_frame_rgbd,
    sample_point_cloud,
)
from genre.detectors.base import BaseSceneRunner


class GraspNetBaselineRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("GraspNet-Baseline requires --repo-dir.")
        for sub in ("models", "dataset", "utils", "pointnet2", "knn"):
            p = str(self.repo_dir / sub)
            if p not in sys.path:
                sys.path.insert(0, p)
        install_torch_six_shim()

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        importlib.import_module("graspnet")
        importlib.import_module("collision_detector")

    def load_model(self) -> None:
        self._setup_sys_path()
        from collision_detector import ModelFreeCollisionDetector
        from graspnet import GraspNet, pred_decode
        from graspnetAPI import GraspGroup

        self._pred_decode = pred_decode
        self._ModelFreeCollisionDetector = ModelFreeCollisionDetector
        self._GraspGroup = GraspGroup
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.net = GraspNet(
            input_feature_dim=0,
            num_view=int(self.config.get("num_view", 300)),
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        ).to(self.device)
        ckpt = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["model_state_dict"])
        self.net.eval()

    def predict_frame(self, scene_id: int, frame_id: int) -> np.ndarray:
        from data_utils import get_workspace_mask

        num_point = int(self.config.get("num_point", 20000))
        collision_thresh = float(self.config.get("collision_thresh", 0.01))
        voxel_size = float(self.config.get("voxel_size", 0.01))

        _, depth, seg, intrinsic, factor_depth = load_frame_rgbd(
            self.graspnet_root, self.camera, scene_id, frame_id
        )
        cloud = depth_to_point_cloud(depth, intrinsic, factor_depth, organized=True)
        ws_mask = get_workspace_mask(cloud, seg, trans=None, organized=True, outlier=0.02)
        cloud_masked = cloud[ws_mask & (depth > 0)]
        if len(cloud_masked) == 0:
            return np.zeros((0, 17), dtype=np.float32)

        rng = np.random.default_rng(scene_id * 1000 + frame_id)
        sampled, _ = sample_point_cloud(cloud_masked, num_point, rng=rng)
        pts = torch.from_numpy(sampled[None, ...]).to(self.device)
        with torch.no_grad():
            preds = self._pred_decode(self.net({"point_clouds": pts}))[0].detach().cpu().numpy()

        gg = self._GraspGroup(preds)
        if collision_thresh > 0 and len(gg) > 0:
            mfcd = self._ModelFreeCollisionDetector(cloud_masked, voxel_size=voxel_size)
            cmask = mfcd.detect(gg, approach_dist=0.05, collision_thresh=collision_thresh)
            gg = gg[~cmask]
        return np.asarray(gg.grasp_group_array, dtype=np.float32)


if __name__ == "__main__":
    GraspNetBaselineRunner.cli_main()
