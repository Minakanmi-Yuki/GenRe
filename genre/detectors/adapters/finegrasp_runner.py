"""GenRe managed runner for FineGrasp (`finegrasp`, Horizon Robotics 2025)."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import scipy.io as scio
import torch
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file
from torch import nn

from genre.core.paths import EXTERNAL_DIR
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    install_torch_six_shim,
    model_free_collision_detect_gpu,
    sample_point_cloud,
)
from genre.detectors.base import BaseSceneRunner


def _load_module_from_file(mod_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bootstrap_finegrasp_modules(repo_dir: Path) -> tuple[Any, Any, Any]:
    """Import official FineGrasp submodules without optional training dependencies."""
    gsnet_repo = EXTERNAL_DIR / "graspness_unofficial"
    for p in (gsnet_repo / "knn", gsnet_repo / "pointnet2", gsnet_repo):
        s = str(p)
        if p.is_dir() and s not in sys.path:
            sys.path.insert(0, s)
    install_torch_six_shim()

    fg_root = repo_dir / "robo_orchard_lab" / "models" / "finegrasp"
    for pkg in (
        "robo_orchard_lab",
        "robo_orchard_lab.models",
        "robo_orchard_lab.models.finegrasp",
        "robo_orchard_lab.models.finegrasp.backbone",
        "robo_orchard_lab.models.finegrasp.head",
        "robo_orchard_lab.ops",
        "robo_orchard_lab.ops.knn",
        "robo_orchard_lab.ops.knn.knn_modules",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []
            sys.modules[pkg] = m

    try:
        from knn_modules import knn as knn_fn
    except ImportError:

        def knn_fn(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("knn is not required during FineGrasp inference.")

    sys.modules["robo_orchard_lab.ops.knn.knn_modules"].knn = knn_fn
    utils_mod = _load_module_from_file(
        "robo_orchard_lab.models.finegrasp.utils", fg_root / "utils.py"
    )
    mink_mod = _load_module_from_file(
        "robo_orchard_lab.models.finegrasp.backbone.minkunet", fg_root / "backbone" / "minkunet.py"
    )
    head_mod = _load_module_from_file(
        "robo_orchard_lab.models.finegrasp.head.head", fg_root / "head" / "head.py"
    )
    return mink_mod.MinkUNet, head_mod, utils_mod


def _workspace_mask(
    cloud: np.ndarray,
    seg: np.ndarray,
    trans: np.ndarray,
    outlier: float = 0.02,
) -> np.ndarray:
    h, w, _ = cloud.shape
    pts = cloud.reshape(-1, 3)
    pts_t = (trans[:3, :3] @ pts.T).T + trans[:3, 3]
    fg = pts_t[seg.reshape(-1) > 0]
    if len(fg) == 0:
        return np.ones((h, w), dtype=bool)
    lo = fg.min(axis=0) - outlier
    hi = fg.max(axis=0) + outlier
    m = (
        (pts_t[:, 0] > lo[0])
        & (pts_t[:, 0] < hi[0])
        & (pts_t[:, 1] > lo[1])
        & (pts_t[:, 1] < hi[1])
        & (pts_t[:, 2] > lo[2])
        & (pts_t[:, 2] < hi[2])
    )
    return m.reshape(h, w)


class _GroupTransformerFusion(nn.Module):
    def __init__(self, feature_dim: int, num_groups: int) -> None:
        super().__init__()
        del num_groups
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=8, dim_feedforward=feature_dim * 4
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.attn = nn.Linear(feature_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, g, d, n = x.shape
        out = self.transformer(x.permute(1, 3, 0, 2).reshape(g, n * b, d))
        attn_weights = torch.softmax(self.attn(out), dim=0)
        return (out * attn_weights).sum(dim=0).reshape(n, b, d).permute(1, 2, 0)


class _FineGraspInferenceModel(nn.Module):
    """Exact mirror of `robo_orchard_lab.models.finegrasp.FineGrasp` for strict eval."""

    def __init__(self, mink_cls: Any, head_mod: Any, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.seed_feature_dim = int(cfg.get("seed_feat_dim", 512))
        self.num_depth = int(cfg.get("num_depth", 4))
        self.num_angle = int(cfg.get("num_angle", 12))
        self.num_seed_points = int(cfg.get("num_seed_points", 1024))
        self.num_view = int(cfg.get("num_view", 300))
        self.voxel_size = float(cfg.get("voxel_size", 0.005))
        self.cylinder_radius = float(cfg.get("cylinder_radius", 0.07))
        self.cylinder_groups = list(cfg.get("cylinder_groups", [0.25, 0.5, 0.75, 1.0]))
        self.use_normal = bool(cfg.get("use_normal", True))
        self.graspness_threshold = float(cfg.get("graspness_threshold", 0.1))

        in_channels = 6 if self.use_normal else 3
        self.backbone = mink_cls(in_channels=in_channels, out_channels=self.seed_feature_dim, D=3)
        self.graspable = head_mod.GraspableNet(seed_feature_dim=self.seed_feature_dim)
        self.view = head_mod.ApproachNet(self.num_view, seed_feature_dim=self.seed_feature_dim)
        self.cy_groups = nn.ModuleList(
            [
                head_mod.CylinderGroup(
                    nsample=16,
                    cylinder_radius=self.cylinder_radius * factor,
                    seed_feature_dim=self.seed_feature_dim,
                )
                for factor in self.cylinder_groups
            ]
        )
        self.fuse_multi_scale = _GroupTransformerFusion(256, len(self.cylinder_groups))
        self.grasp_head = head_mod.LocalInteraction(
            num_angle=self.num_angle, num_depth=self.num_depth
        )

    def _gather_graspable(
        self,
        seed_xyz: torch.Tensor,
        seed_feat_flipped: torch.Tensor,
        graspable_mask: torch.Tensor,
        graspness_score: torch.Tensor,
        seed_normal: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        from pointnet2.pointnet2_utils import furthest_point_sample, gather_operation

        xyz_list: list[torch.Tensor] = []
        feat_list: list[torch.Tensor] = []
        nrm_list: list[torch.Tensor] = []
        point_num = int(seed_xyz.shape[1])
        for i in range(int(seed_xyz.shape[0])):
            cur_mask = graspable_mask[i]
            if cur_mask.sum() < 1:
                topk = torch.topk(
                    graspness_score[i], k=min(self.num_seed_points, point_num)
                ).indices
                cur_mask = torch.zeros_like(cur_mask)
                cur_mask[topk] = True
            cur_xyz = seed_xyz[i][cur_mask].unsqueeze(0)
            fps_idxs = furthest_point_sample(cur_xyz, self.num_seed_points)
            xyz_list.append(
                gather_operation(cur_xyz.transpose(1, 2).contiguous(), fps_idxs)
                .transpose(1, 2)
                .squeeze(0)
                .contiguous()
            )
            cur_feat = (
                seed_feat_flipped[i][cur_mask].unsqueeze(0).transpose(1, 2).contiguous().float()
            )
            feat_list.append(gather_operation(cur_feat, fps_idxs).squeeze(0).contiguous())
            if seed_normal is not None:
                cur_nrm = seed_normal[i][cur_mask].unsqueeze(0).transpose(1, 2).contiguous().float()
                nrm_list.append(gather_operation(cur_nrm, fps_idxs).squeeze(0).contiguous())
        normals_out = torch.stack(nrm_list, dim=0) if seed_normal is not None else None
        return torch.stack(xyz_list, dim=0), torch.stack(feat_list, dim=0), normals_out

    def forward(self, end_points: dict[str, Any]) -> dict[str, Any]:
        import MinkowskiEngine as ME

        seed_xyz = end_points["point_clouds"]
        seed_normal = end_points["cloud_normal"] if self.use_normal else None
        if seed_normal is not None:
            seed_point_input = torch.cat([seed_xyz, seed_normal], dim=-1)
            seed_init_feature = seed_point_input.cpu()
        else:
            seed_point_input = seed_xyz
            seed_init_feature = torch.ones_like(seed_point_input.cpu())

        b, point_num, _ = seed_point_input.shape
        coors_batch, feats_batch = ME.utils.sparse_collate(
            list(end_points["coordinates_for_voxel"]), list(seed_init_feature)
        )
        coors_batch, feats_batch, _, q2o = ME.utils.sparse_quantize(
            coors_batch, feats_batch, return_index=True, return_inverse=True
        )
        end_points["quantize2original"] = q2o.cuda()
        mink_input = ME.SparseTensor(feats_batch.cuda(), coordinates=coors_batch.cuda())
        seed_features = (
            self.backbone(mink_input)
            .F[end_points["quantize2original"]]
            .view(b, point_num, -1)
            .transpose(1, 2)
        )
        end_points = self.graspable(seed_features, end_points)
        objectness_mask = torch.argmax(end_points["objectness_score"], dim=1) == 1
        graspness_score = end_points["graspness_score"].squeeze(1)
        graspable_mask = objectness_mask & (graspness_score > self.graspness_threshold)

        xyz_g, feat_g, nrm_g = self._gather_graspable(
            seed_xyz, seed_features.transpose(1, 2), graspable_mask, graspness_score, seed_normal
        )
        end_points["xyz_graspable"] = xyz_g
        if nrm_g is not None:
            end_points["normal_graspable"] = nrm_g

        end_points, res_feat = self.view(feat_g, end_points, is_training=False)
        feat_g = feat_g + res_feat
        top_rot = end_points["grasp_top_view_rot"]
        group_features = [
            cy(xyz_g.contiguous(), feat_g.contiguous(), top_rot) for cy in self.cy_groups
        ]
        return self.grasp_head(
            self.fuse_multi_scale(torch.stack(group_features, dim=1)), end_points
        )


class FineGraspRunner(BaseSceneRunner):
    def self_check(self) -> None:
        super().self_check()
        if self.repo_dir is None:
            raise ValueError("FineGrasp requires --repo-dir.")
        importlib.import_module("MinkowskiEngine")
        _bootstrap_finegrasp_modules(self.repo_dir)
        importlib.import_module("pointnet2._ext")

    def load_model(self) -> None:
        if self.repo_dir is None:
            raise ValueError("FineGrasp requires --repo-dir.")
        mink_cls, head_mod, utils_mod = _bootstrap_finegrasp_modules(self.repo_dir)
        self._pred_decode = utils_mod.pred_decode
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = _FineGraspInferenceModel(mink_cls, head_mod, self.config).to(self.device)
        state = safetensors_load_file(str(self.checkpoint), device="cpu")
        self.net.load_state_dict(state, strict=True)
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
        normal_mode: str,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        depth = np.asarray(Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"))
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intrinsic = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
        factor_depth = float(meta["factor_depth"].squeeze())

        cloud = depth_to_point_cloud(depth, intrinsic, factor_depth, organized=True)
        ws_mask = _workspace_mask(cloud, seg, np.dot(align_mat, cam_pose), outlier=0.02)
        cloud_masked = cloud[(depth > 0) & ws_mask]
        if len(cloud_masked) == 0:
            return frame_id, None, None, None, None

        rng = np.random.default_rng(scene_id * 1000 + frame_id)
        sampled, _ = sample_point_cloud(cloud_masked, num_point, rng=rng)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(sampled)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        if normal_mode in ("unit01_cam", "signed_cam"):
            pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))
        normals = np.asarray(pcd.normals, dtype=np.float32)
        if normal_mode in ("unit01", "unit01_cam"):
            normals = (normals + 1.0) * 0.5
        return (
            frame_id,
            sampled,
            normals,
            np.floor(sampled / voxel_size).astype(np.int32),
            cloud_masked,
        )

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")
        num_point = int(self.config.get("num_point", 20000))
        voxel_size = float(self.config.get("voxel_size", 0.005))
        batch_size = int(self.config.get("batch_size", 8))
        collision_thresh = float(self.config.get("collision_thresh", 0.01))
        voxel_size_cd = float(self.config.get("voxel_size_cd", 0.01))
        grasp_max_width = float(self.config.get("grasp_max_width", 0.1))
        num_seed_points = int(self.config.get("num_seed_points", 1024))
        normal_mode = str(self.config.get("normal_mode", "signed"))

        with ThreadPoolExecutor(max_workers=16) as pool:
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
                        normal_mode=normal_mode,
                    ),
                    range(self.num_frames),
                )
            )

        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        valid = [it for it in loaded if it[1] is not None]
        for start in range(0, len(valid), batch_size):
            batch = valid[start : start + batch_size]
            end_points = {
                "point_clouds": torch.from_numpy(np.stack([it[1] for it in batch], axis=0)).to(
                    self.device
                ),
                "cloud_normal": torch.from_numpy(np.stack([it[2] for it in batch], axis=0)).to(
                    self.device
                ),
                "coordinates_for_voxel": [it[3] for it in batch],
            }
            with torch.no_grad():
                decoded = self._pred_decode(self.net(end_points), grasp_max_width, num_seed_points)
            for k, (fid, _, _, _, cloud_masked) in enumerate(batch):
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
    FineGraspRunner.cli_main()
