"""GenRe managed runner for EconomicGrasp (`eg`, ECCV 2024)."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import torch

from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    load_frame_rgbd,
    sample_point_cloud,
)
from genre.detectors.base import BaseSceneRunner


class EconomicGraspRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("EconomicGrasp requires --repo-dir.")
        for p in (
            self.repo_dir,
            self.repo_dir / "libs",
            self.repo_dir / "libs" / "MinkowskiEngine",
            self.repo_dir / "libs" / "pointnet2",
            self.repo_dir / "libs" / "knn",
        ):
            if p.is_dir() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        if importlib.util.find_spec("MinkowskiEngine") is None:
            raise ImportError("MinkowskiEngine is not installed in this environment.")

    def load_model(self) -> None:
        self._setup_sys_path()
        import MinkowskiEngine as ME

        old_argv = sys.argv[:]
        sys.argv = [
            old_argv[0],
            "--dataset_root",
            str(self.graspnet_root),
            "--camera",
            self.camera,
            "--checkpoint_path",
            str(self.checkpoint),
            "--voxel_size",
            str(self.config.get("voxel_size", 0.005)),
        ]
        try:
            from models.economicgrasp import economicgrasp, pred_decode
            from utils.collision_detector import ModelFreeCollisionDetector
            from utils.data_utils import get_workspace_mask
        finally:
            sys.argv = old_argv

        from graspnetAPI import GraspGroup

        self._ME = ME
        self._pred_decode = pred_decode
        self._ModelFreeCollisionDetector = ModelFreeCollisionDetector
        self._get_workspace_mask = get_workspace_mask
        self._GraspGroup = GraspGroup
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = economicgrasp(seed_feat_dim=512, is_training=False).to(self.device)
        ckpt = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["model_state_dict"])
        self.net.eval()

    def predict_frame(self, scene_id: int, frame_id: int) -> np.ndarray:
        num_point = int(self.config.get("num_point", 20000))
        voxel_size = float(self.config.get("voxel_size", 0.005))
        collision_thresh = float(self.config.get("collision_thresh", 0.0))

        _, depth, seg, intrinsic, factor_depth = load_frame_rgbd(
            self.graspnet_root, self.camera, scene_id, frame_id
        )
        cloud = depth_to_point_cloud(depth, intrinsic, factor_depth, organized=True)
        mask = self._get_workspace_mask(cloud, seg, trans=None, organized=True, outlier=0.02) & (
            depth > 0
        )
        cloud_masked = cloud[mask]
        if len(cloud_masked) == 0:
            return np.zeros((0, 17), dtype=np.float32)

        rng = np.random.default_rng(scene_id * 1000 + frame_id)
        sampled, _ = sample_point_cloud(cloud_masked, num_point, rng=rng)
        coords = np.ascontiguousarray(sampled / voxel_size, dtype=np.int32)
        _, idxs = self._ME.utils.sparse_quantize(coords, return_index=True)
        coors_batch = self._ME.utils.batched_coordinates([coords[idxs]])
        feats_batch = torch.ones((len(idxs), 3), dtype=torch.float32)

        batch = {
            "point_clouds": torch.from_numpy(sampled[None, ...]).to(self.device),
            "coors": coors_batch.to(self.device),
            "feats": feats_batch.to(self.device),
        }
        with torch.no_grad():
            end_points = self.net(batch)
            preds = self._pred_decode(end_points)[0].detach().cpu().numpy()

        gg = self._GraspGroup(preds)
        if collision_thresh > 0 and len(gg) > 0:
            mfcd = self._ModelFreeCollisionDetector(cloud_masked, voxel_size=0.01)
            cmask = mfcd.detect(gg, approach_dist=0.05, collision_thresh=collision_thresh)
            gg = gg[~cmask]
        return np.asarray(gg.grasp_group_array, dtype=np.float32)


if __name__ == "__main__":
    EconomicGraspRunner.cli_main()
