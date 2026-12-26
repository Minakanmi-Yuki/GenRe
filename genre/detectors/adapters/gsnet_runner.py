"""GenRe managed runner for GSNet (`gsnet`, ICCV 2021, graspness_unofficial)."""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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


class GSNetRunner(BaseSceneRunner):
    def _setup_sys_path(self) -> None:
        if self.repo_dir is None:
            raise ValueError("GSNet requires --repo-dir.")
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
        importlib.import_module("MinkowskiEngine")
        importlib.import_module("pointnet2._ext")
        importlib.import_module("models.graspnet")

    def load_model(self) -> None:
        self._setup_sys_path()
        import MinkowskiEngine as ME
        from data_utils import get_workspace_mask
        from models.graspnet import GraspNet, pred_decode

        self._ME = ME
        self._pred_decode = pred_decode
        self._get_workspace_mask = get_workspace_mask
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = GraspNet(
            seed_feat_dim=int(self.config.get("seed_feat_dim", 512)),
            is_training=False,
        ).to(self.device)
        ckpt = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["model_state_dict"])
        self.net.eval()

    def _load_frame_cloud(
        self,
        scene_dir: Path,
        scene_id: int,
        frame_id: int,
        *,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
        num_point: int,
        voxel_size: float,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        depth = np.asarray(Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"))
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intrinsic = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
        factor_depth = float(meta["factor_depth"].squeeze())

        cloud = depth_to_point_cloud(depth, intrinsic, factor_depth, organized=True)
        trans = np.dot(align_mat, cam_pose)
        ws_mask = self._get_workspace_mask(cloud, seg, trans=trans, organized=True, outlier=0.02)
        cloud_masked = cloud[(depth > 0) & ws_mask]
        if len(cloud_masked) == 0:
            return frame_id, None, None, None

        rng = np.random.default_rng(scene_id * 1000 + frame_id)
        sampled, _ = sample_point_cloud(cloud_masked, num_point, rng=rng)
        coors = np.ascontiguousarray(
            sampled.astype(np.float32) / np.float32(voxel_size), dtype=np.int32
        )
        return frame_id, sampled, coors, cloud_masked

    def _collate_sparse_batch(self, batch: list[Any], num_point: int) -> dict[str, torch.Tensor]:
        ones_feat = np.ones((num_point, 3), dtype=np.float32)
        coors_q_list: list[torch.Tensor] = []
        feats_q_list: list[torch.Tensor] = []
        q2o_list: list[torch.Tensor] = []
        vox_offset = 0
        for k, it in enumerate(batch):
            cb1, fb1 = self._ME.utils.sparse_collate([it[2]], [ones_feat])
            cb1 = np.ascontiguousarray(cb1, dtype=np.int32)
            cq, fq, _, q2o = self._ME.utils.sparse_quantize(
                cb1, fb1, return_index=True, return_inverse=True
            )
            if k != 0:
                cq = cq.clone()
                cq[:, 0] = k
            coors_q_list.append(cq)
            feats_q_list.append(fq)
            q2o_list.append(q2o + vox_offset)
            vox_offset += int(cq.shape[0])
        return {
            "point_clouds": torch.from_numpy(np.stack([it[1] for it in batch], axis=0)).to(
                self.device
            ),
            "coors": torch.cat(coors_q_list, dim=0).to(self.device),
            "feats": torch.cat(feats_q_list, dim=0).to(self.device),
            "quantize2original": torch.cat(q2o_list, dim=0).to(self.device),
        }

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")

        num_point = int(self.config.get("num_point", 15000))
        voxel_size = float(self.config.get("voxel_size", 0.005))
        batch_size = int(self.config.get("batch_size", 16))
        collision_thresh = float(self.config.get("collision_thresh", 0.01))
        voxel_size_cd = float(self.config.get("voxel_size_cd", 0.01))

        with ThreadPoolExecutor(max_workers=8) as pool:
            loaded = list(
                pool.map(
                    lambda fid: self._load_frame_cloud(
                        scene_dir,
                        scene_id,
                        fid,
                        cam_pose=cam_poses[fid],
                        align_mat=align_mat,
                        num_point=num_point,
                        voxel_size=voxel_size,
                    ),
                    range(self.num_frames),
                )
            )

        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        valid = [it for it in loaded if it[1] is not None]
        for start in range(0, len(valid), batch_size):
            batch = valid[start : start + batch_size]
            end_points = self._collate_sparse_batch(batch, num_point)
            with torch.no_grad():
                decoded = self._pred_decode(self.net(end_points))
            for k, (fid, _, _, cloud_masked) in enumerate(batch):
                preds = decoded[k].detach().cpu().numpy().astype(np.float32, copy=False)
                if len(preds) > 0 and collision_thresh > 0:
                    cmask = model_free_collision_detect_gpu(
                        preds,
                        cloud_masked,
                        device=self.device,
                        voxel_size=voxel_size_cd,
                        approach_dist=0.05,
                        collision_thresh=collision_thresh,
                    )
                    preds = preds[~cmask]
                results[fid] = np.asarray(preds, dtype=np.float32)
        return results


if __name__ == "__main__":
    GSNetRunner.cli_main()
