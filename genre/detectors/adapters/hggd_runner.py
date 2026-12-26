"""GenRe managed runner for HGGD (`hggd`, RA-L 2023)."""

from __future__ import annotations

import sys

import numpy as np
import torch

from genre.detectors.adapters._graspnet_io import install_torch_six_shim, load_frame_rgbd
from genre.detectors.base import BaseSceneRunner


class HGGDRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("HGGD requires --repo-dir.")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        install_torch_six_shim()

    def self_check(self) -> None:
        super().self_check()
        self._setup_sys_path()
        if self.repo_dir is None:
            raise ValueError("HGGD requires --repo-dir.")
        for rel in ("models/anchornet.py", "models/localgraspnet.py"):
            if not (self.repo_dir / rel).is_file():
                raise FileNotFoundError(f"Missing HGGD source file: {self.repo_dir / rel}")

    def load_model(self) -> None:
        self._setup_sys_path()
        from models.anchornet import AnchorGraspNet
        from models.localgraspnet import PointMultiGraspNet

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.anchornet = AnchorGraspNet(in_dim=4, ratio=8, anchor_k=6).to(self.device)
        self.localnet = PointMultiGraspNet(
            info_size=3,
            k_cls=int(self.config.get("local_k", 10)),
        ).to(self.device)
        ckpt = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
        self.anchornet.load_state_dict(ckpt["anchor"])
        self.localnet.load_state_dict(ckpt["local"])
        self.anchornet.eval()
        self.localnet.eval()

    def predict_frame(self, scene_id: int, frame_id: int) -> np.ndarray:
        from dataset.utils import get_camera_intrinsic
        from models.losses import pred_decode

        rgb, depth, _, _, factor_depth = load_frame_rgbd(
            self.graspnet_root, self.camera, scene_id, frame_id
        )
        _ = (rgb, depth, factor_depth, get_camera_intrinsic, pred_decode)
        raise NotImplementedError(
            "Pre-computed HGGD shards can be imported via `genre detector import` "
            "or downloaded via `genre fetch --detectors hggd`."
        )


if __name__ == "__main__":
    HGGDRunner.cli_main()
