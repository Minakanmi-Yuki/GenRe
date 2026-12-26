"""GenRe managed runner for RNGNet (`rngnet`, CoRL 2024)."""

from __future__ import annotations

import importlib
import sys

import numpy as np

from genre.detectors.adapters._graspnet_io import load_frame_rgbd
from genre.detectors.base import BaseSceneRunner


class RNGNetRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("RNGNet requires --repo-dir.")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        importlib.import_module("RNGNet")

    def load_model(self) -> None:
        self._setup_sys_path()
        import RNGNet as rngnet_mod

        orig_intr = rngnet_mod.get_camera_intrinsic
        cam = self.camera
        rngnet_mod.get_camera_intrinsic = lambda camera_name=None: orig_intr(
            cam if camera_name is None else camera_name
        )
        self.model = rngnet_mod.RngNet(checkpoint_path=str(self.checkpoint), camera=cam)

    def predict_frame(self, scene_id: int, frame_id: int) -> np.ndarray:
        rgb, depth, _, _, _ = load_frame_rgbd(self.graspnet_root, self.camera, scene_id, frame_id)
        gg = self.model.detect_6d_grasp_multi(
            rgb,
            depth,
            center_num=int(self.config.get("center_num", 48)),
            local_k=int(self.config.get("local_k", 10)),
            collision_thresh=float(self.config.get("collision_thresh", 0.0)),
        )
        if len(gg) == 0:
            return np.zeros((0, 17), dtype=np.float32)
        return np.asarray(gg.grasp_group_array, dtype=np.float32)


if __name__ == "__main__":
    RNGNetRunner.cli_main()
