"""GenRe managed runner for official NVIDIA Contact-GraspNet (TF sigma_0025 -> PyTorch)."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as scio
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
from torch import nn

from genre.core.pose import build_grasp_array
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    model_free_collision_detect_gpu,
)
from genre.detectors.base import BaseSceneRunner


def _index_pts(pts: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    b = pts.shape[0]
    vs = [b] + [1] * (idx.ndim - 1)
    rs = [1] + list(idx.shape[1:])
    bi = torch.arange(b, dtype=torch.long, device=pts.device).view(vs).repeat(rs)
    return pts[bi, idx.long(), :]


class _SAMsgTF(nn.Module):
    def __init__(
        self,
        pn2_mod: Any,
        *,
        npoint: int,
        radius_list: list[float],
        nsample_list: list[int],
        in_ch: int,
        mlp_list: list[list[int]],
    ) -> None:
        super().__init__()
        self._pn2 = pn2_mod
        self.npoint = int(npoint)
        self.radius_list = [float(r) for r in radius_list]
        self.nsample_list = [int(k) for k in nsample_list]
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for mlp in mlp_list:
            cs, bs = nn.ModuleList(), nn.ModuleList()
            last = in_ch + 3
            for oc in mlp:
                cs.append(nn.Conv2d(last, int(oc), 1))
                bs.append(nn.BatchNorm2d(int(oc), eps=1e-3))
                last = int(oc)
            self.convs.append(cs)
            self.bns.append(bs)

    def forward(
        self,
        xyz: torch.Tensor,
        points: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xyz_c = xyz.contiguous()
        fps_idx = self._pn2.furthest_point_sample(xyz_c, self.npoint)
        new_xyz = _index_pts(xyz_c, fps_idx).contiguous()
        outs: list[torch.Tensor] = []
        for i, (r, k) in enumerate(zip(self.radius_list, self.nsample_list, strict=True)):
            idx = self._pn2.ball_query(r, k, xyz_c, new_xyz)
            gxyz = _index_pts(xyz_c, idx) - new_xyz.unsqueeze(2)
            gpts = (
                torch.cat([_index_pts(points, idx), gxyz], dim=-1) if points is not None else gxyz
            )
            x = gpts.permute(0, 3, 1, 2).contiguous()
            for c, b in zip(self.convs[i], self.bns[i], strict=True):
                x = F.relu(b(c(x)))
            outs.append(x.max(dim=-1)[0])
        return new_xyz, torch.cat(outs, dim=1).permute(0, 2, 1).contiguous()


class _SAAllTF(nn.Module):
    def __init__(self, in_ch: int, mlp: list[int]) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        last = in_ch + 3
        for oc in mlp:
            self.convs.append(nn.Conv2d(last, int(oc), 1))
            self.bns.append(nn.BatchNorm2d(int(oc), eps=1e-3))
            last = int(oc)

    def forward(self, xyz: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        new_xyz = torch.zeros(xyz.shape[0], 1, 3, device=xyz.device, dtype=xyz.dtype)
        x = torch.cat([xyz, points], dim=-1).unsqueeze(1).permute(0, 3, 1, 2).contiguous()
        for c, b_layer in zip(self.convs, self.bns, strict=True):
            x = F.relu(b_layer(c(x)))
        return new_xyz, x.max(dim=-1)[0].permute(0, 2, 1).contiguous()


class _FPTF(nn.Module):
    def __init__(self, in_ch: int, mlp: list[int]) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        last = in_ch
        for oc in mlp:
            self.convs.append(nn.Conv1d(last, int(oc), 1))
            self.bns.append(nn.BatchNorm1d(int(oc), eps=1e-3))
            last = int(oc)

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        points1: torch.Tensor,
        points2: torch.Tensor,
    ) -> torch.Tensor:
        if xyz2.shape[1] == 1:
            interp = points2.expand(xyz1.shape[0], xyz1.shape[1], -1)
        else:
            d, idx = torch.topk(torch.cdist(xyz1, xyz2).pow_(2), k=3, dim=-1, largest=False)
            w = 1.0 / torch.clamp(d, min=1e-10)
            w = w / w.sum(dim=-1, keepdim=True)
            interp = (_index_pts(points2, idx) * w.unsqueeze(-1)).sum(dim=2)
        x = torch.cat([interp, points1], dim=-1).permute(0, 2, 1).contiguous()
        for c, b_layer in zip(self.convs, self.bns, strict=True):
            x = F.relu(b_layer(c(x)))
        return x.permute(0, 2, 1).contiguous()


def _conv_head(fdim: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(fdim, 128, 1),
        nn.BatchNorm1d(128, eps=1e-3),
        nn.ReLU(),
        nn.Conv1d(128, out_ch, 1),
    )


class ContactGraspNetOfficial(nn.Module):
    """Exact PyTorch port of NVIDIA's asymmetric Contact-GraspNet TF graph."""

    def __init__(self, cfg: dict[str, Any], pn2_mod: Any) -> None:
        super().__init__()
        mc, dc = cfg["MODEL"], cfg["DATA"]
        sa, fp = mc["pointnet_sa_modules_msg"], mc["pointnet_fp_modules"]
        c1, c2, c3 = (sum(int(m[-1]) for m in sa[i]["mlp_list"]) for i in range(3))
        c4 = int(mc["pointnet_sa_module"]["mlp"][-1])

        self.sa1 = _SAMsgTF(
            pn2_mod,
            npoint=sa[0]["npoint"],
            radius_list=sa[0]["radius_list"],
            nsample_list=sa[0]["nsample_list"],
            in_ch=0,
            mlp_list=sa[0]["mlp_list"],
        )
        self.sa2 = _SAMsgTF(
            pn2_mod,
            npoint=sa[1]["npoint"],
            radius_list=sa[1]["radius_list"],
            nsample_list=sa[1]["nsample_list"],
            in_ch=c1,
            mlp_list=sa[1]["mlp_list"],
        )
        self.sa3 = _SAMsgTF(
            pn2_mod,
            npoint=sa[2]["npoint"],
            radius_list=sa[2]["radius_list"],
            nsample_list=sa[2]["nsample_list"],
            in_ch=c2,
            mlp_list=sa[2]["mlp_list"],
        )
        self.sa4 = _SAAllTF(c3, mc["pointnet_sa_module"]["mlp"])
        self.fp1 = _FPTF(c3 + c4, fp[0]["mlp"])
        self.fp2 = _FPTF(c2 + int(fp[0]["mlp"][-1]), fp[1]["mlp"])
        self.fp3 = _FPTF(c1 + int(fp[1]["mlp"][-1]), fp[2]["mlp"])

        fdim = int(fp[2]["mlp"][-1])
        n_bins = len(dc["labels"]["offset_bins"]) - 1
        self.dir_head = _conv_head(fdim, 3)
        self.app_head = _conv_head(fdim, 3)
        self.off_head = _conv_head(fdim, n_bins)
        self.seg_head = _conv_head(fdim, 1)
        bins = np.asarray(dc["labels"]["offset_bins"], dtype=np.float32)
        self.register_buffer("bin_vals", torch.from_numpy(bins[1:]))

    def forward(self, pc: torch.Tensor) -> tuple[torch.Tensor, ...]:
        l1_xyz, l1_pts = self.sa1(pc, None)
        l2_xyz, l2_pts = self.sa2(l1_xyz, l1_pts)
        l3_xyz, l3_pts = self.sa3(l2_xyz, l2_pts)
        l4_xyz, l4_pts = self.sa4(l3_xyz, l3_pts)
        l3_pts = self.fp1(l3_xyz, l4_xyz, l3_pts, l4_pts)
        l2_pts = self.fp2(l2_xyz, l3_xyz, l2_pts, l3_pts)
        l1_pts = self.fp3(l1_xyz, l2_xyz, l1_pts, l2_pts)

        feat = l1_pts.permute(0, 2, 1).contiguous()
        gdir = F.normalize(self.dir_head(feat), p=2, dim=1)
        gapp = self.app_head(feat)
        gapp = F.normalize(gapp - (gdir * gapp).sum(dim=1, keepdim=True) * gdir, p=2, dim=1)
        widths = self.bin_vals[self.off_head(feat).argmax(dim=1)]
        scores = torch.sigmoid(self.seg_head(feat)).squeeze(1)
        return l1_xyz, gdir.permute(0, 2, 1), gapp.permute(0, 2, 1), widths, scores


def _workspace_mask_table(
    cloud: np.ndarray,
    seg: np.ndarray,
    trans: np.ndarray,
    outlier: float = 0.05,
) -> np.ndarray:
    h, w, _ = cloud.shape
    pts = cloud.reshape(-1, 3)
    fg = seg.reshape(-1) > 0
    if not np.any(fg):
        return np.ones((h, w), dtype=bool)
    pts_t = pts @ trans[:3, :3].T + trans[:3, 3]
    fg_t = pts_t[fg]
    lo = fg_t.min(axis=0) - outlier
    hi = fg_t.max(axis=0) + outlier
    mask = (
        (pts_t[:, 0] > lo[0])
        & (pts_t[:, 0] < hi[0])
        & (pts_t[:, 1] > lo[1])
        & (pts_t[:, 1] < hi[1])
        & (pts_t[:, 2] > lo[2])
        & (pts_t[:, 2] < hi[2])
    )
    return mask.reshape(h, w)


class ContactGraspNetRunner(BaseSceneRunner):
    def _import_pn2(self) -> Any:
        if self.repo_dir is None:
            raise ValueError("Contact-GraspNet requires --repo-dir.")
        pn2_dir = str(self.repo_dir / "pointnet2")
        if pn2_dir not in sys.path:
            sys.path.insert(0, pn2_dir)
        import pointnet2_utils as pn2

        return pn2

    def self_check(self) -> None:
        super().self_check()
        self._import_pn2()
        if self.checkpoint and Path(self.checkpoint).is_file():
            ckpt = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
            if not (isinstance(ckpt, dict) and "state_dict" in ckpt and "config" in ckpt):
                raise RuntimeError(
                    f"Unexpected Contact-GraspNet checkpoint structure in {self.checkpoint}"
                )

    def load_model(self) -> None:
        pn2 = self._import_pn2()
        ckpt = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
        self.global_cfg = ckpt["config"]
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = ContactGraspNetOfficial(self.global_cfg, pn2).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"], strict=False)
        self.model.eval()

    def _load_frame_pc(
        self,
        scene_dir: Path,
        scene_id: int,
        frame_id: int,
        *,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
        raw_num_points: int,
        ws_outlier: float,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        depth = np.asarray(Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"))
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intrinsic = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
        factor_depth = float(meta["factor_depth"].squeeze())

        cloud = depth_to_point_cloud(depth, intrinsic, factor_depth, organized=True)
        trans = np.dot(align_mat, cam_pose).astype(np.float32)
        ws = _workspace_mask_table(cloud, seg, trans, outlier=ws_outlier)
        mask = (depth > 0) & ws
        pts_scene = cloud[mask].astype(np.float32, copy=False)
        if len(pts_scene) == 0:
            return frame_id, None, None, None, None

        fg_pts = pts_scene[seg[mask] > 0]
        rng = np.random.default_rng(scene_id * 1000 + frame_id)
        if len(pts_scene) >= raw_num_points:
            idx = rng.choice(len(pts_scene), raw_num_points, replace=False)
        else:
            extra = rng.choice(len(pts_scene), raw_num_points - len(pts_scene), replace=True)
            idx = np.concatenate([np.arange(len(pts_scene)), extra])
        pc_int = pts_scene[idx].copy()
        pc_int[:, :2] *= -1.0
        pc_mean = pc_int.mean(axis=0, keepdims=True)
        return frame_id, pc_int - pc_mean, pc_mean.reshape(3), pts_scene, fg_pts

    def _decode_frame(
        self,
        raw: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        *,
        pc_mean: np.ndarray,
        pts_scene: np.ndarray,
        fg_pts: np.ndarray | None,
    ) -> np.ndarray:
        fg_dist = float(self.config.get("filter_foreground_dist", 0.005))
        width_pad = float(self.config.get("width_pad_m", 0.02))
        depth_gn = float(self.config.get("depth", 0.02))
        max_width = float(self.config.get("max_width", 0.1))
        collision_thresh = float(self.config.get("collision_thresh", 0.01))
        voxel_size_cd = float(self.config.get("voxel_size_cd", 0.01))

        pts_cv = raw[0] + pc_mean[None, :]
        pts_cv[:, :2] *= -1.0
        bdir_cv = raw[1].copy()
        bdir_cv[:, :2] *= -1.0
        adir_cv = raw[2].copy()
        adir_cv[:, :2] *= -1.0
        wid, sc = raw[3], raw[4]

        if fg_dist > 0.0 and fg_pts is not None and len(fg_pts) > 0:
            d_fg, _ = cKDTree(fg_pts).query(pts_cv)
            keep = d_fg < fg_dist
            if not np.any(keep):
                return np.zeros((0, 17), dtype=np.float32)
            pts_cv, bdir_cv, adir_cv, wid, sc = (
                pts_cv[keep],
                bdir_cv[keep],
                adir_cv[keep],
                wid[keep],
                sc[keep],
            )

        mid = pts_cv + 0.5 * wid[:, None] * bdir_cv
        t_gn = mid - depth_gn * adir_cv
        z_gn = np.cross(adir_cv, bdir_cv)
        z_norm = np.linalg.norm(z_gn, axis=-1, keepdims=True)
        good = (z_norm[:, 0] > 1e-6) & np.isfinite(sc)
        if not np.any(good):
            return np.zeros((0, 17), dtype=np.float32)
        r_gn = np.stack([adir_cv[good], bdir_cv[good], z_gn[good] / z_norm[good]], axis=-1)
        arr = build_grasp_array(
            scores=sc[good],
            widths=np.clip(wid[good] + width_pad, 0.0, max_width),
            rotations=r_gn,
            translations=t_gn[good],
            heights=0.02,
            depths=depth_gn,
            orthonormalize=True,
        )
        if len(arr) > 0 and collision_thresh > 0:
            cmask = model_free_collision_detect_gpu(
                arr,
                pts_scene,
                device=self.device,
                voxel_size=voxel_size_cd,
                approach_dist=0.05,
                collision_thresh=collision_thresh,
            )
            arr = arr[~cmask]
        return np.asarray(arr, dtype=np.float32)

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        scene_dir = self.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / self.camera
        cam_poses = np.load(scene_dir / "camera_poses.npy")
        align_mat = np.load(scene_dir / "cam0_wrt_table.npy")
        batch_size = int(self.config.get("batch_size", 8))
        raw_num = int(self.config.get("raw_num_points", 20000))
        ws_outlier = float(self.config.get("workspace_outlier", 0.05))

        with ThreadPoolExecutor(max_workers=12) as pool:
            loaded = list(
                pool.map(
                    lambda fid: self._load_frame_pc(
                        scene_dir,
                        scene_id,
                        fid,
                        cam_pose=cam_poses[fid],
                        align_mat=align_mat,
                        raw_num_points=raw_num,
                        ws_outlier=ws_outlier,
                    ),
                    range(self.num_frames),
                )
            )

        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        valid = [it for it in loaded if it[1] is not None]
        for start in range(0, len(valid), batch_size):
            batch = valid[start : start + batch_size]
            pc_batch = torch.from_numpy(np.stack([it[1] for it in batch], axis=0)).to(
                self.device, dtype=torch.float32
            )
            with torch.no_grad():
                outputs = tuple(t.cpu().numpy() for t in self.model(pc_batch))
            for k, (fid, _, pc_mean, pts_scene, fg_pts) in enumerate(batch):
                if pc_mean is None or pts_scene is None:
                    continue
                raw_k = (
                    outputs[0][k],
                    outputs[1][k],
                    outputs[2][k],
                    outputs[3][k],
                    outputs[4][k],
                )
                results[fid] = self._decode_frame(
                    raw_k, pc_mean=pc_mean, pts_scene=pts_scene, fg_pts=fg_pts
                )
        return results


if __name__ == "__main__":
    ContactGraspNetRunner.cli_main()
