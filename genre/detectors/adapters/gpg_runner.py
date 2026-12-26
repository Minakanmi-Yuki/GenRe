"""GenRe managed runner for GPG (`gpg`, ISRR 2017) pure-geometric antipodal sampler."""

from __future__ import annotations

import importlib.util
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
from numba import njit
from PIL import Image

from genre.core.pose import build_grasp_array
from genre.detectors.adapters._graspnet_io import (
    depth_to_point_cloud,
    model_free_collision_detect_gpu,
    voxel_downsample_gpu,
)
from genre.detectors.base import BaseSceneRunner


@njit(nogil=True)
def _rot_trace_row(grasps: np.ndarray, i: int, j: int) -> float:
    return (
        grasps[i, 4] * grasps[j, 4]
        + grasps[i, 5] * grasps[j, 5]
        + grasps[i, 6] * grasps[j, 6]
        + grasps[i, 7] * grasps[j, 7]
        + grasps[i, 8] * grasps[j, 8]
        + grasps[i, 9] * grasps[j, 9]
        + grasps[i, 10] * grasps[j, 10]
        + grasps[i, 11] * grasps[j, 11]
        + grasps[i, 12] * grasps[j, 12]
    )


@njit(nogil=True)
def _nms_indices(
    grasps: np.ndarray,
    t_thresh: float,
    r_thresh_rad: float,
    max_keep: int,
) -> np.ndarray:
    n = grasps.shape[0]
    t2_th = t_thresh * t_thresh
    tr_th = 1.0 + 2.0 * math.cos(r_thresh_rad)
    limit = n if max_keep <= 0 or max_keep > n else max_keep
    keep = np.empty(limit, dtype=np.int64)
    k_cnt = 0
    for i in range(n):
        tx, ty, tz = grasps[i, 13], grasps[i, 14], grasps[i, 15]
        sup = False
        for m in range(k_cnt):
            j = keep[m]
            dx, dy, dz = tx - grasps[j, 13], ty - grasps[j, 14], tz - grasps[j, 15]
            if dx * dx + dy * dy + dz * dz < t2_th and _rot_trace_row(grasps, i, j) > tr_th:
                sup = True
                break
        if not sup:
            keep[k_cnt] = i
            k_cnt += 1
            if k_cnt >= limit:
                break
    return keep[:k_cnt]


def _estimate_darboux_hypotheses(
    fg_pts: torch.Tensor,
    rng: np.random.Generator,
    table_r: torch.Tensor,
    *,
    num_seeds: int,
    num_angles: int,
    normal_radius: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = fg_pts.device
    n_fg = int(fg_pts.shape[0])
    if n_fg > num_seeds:
        seeds = fg_pts[
            torch.from_numpy(rng.choice(n_fg, num_seeds, replace=False)).to(dev, torch.long)
        ]
    else:
        seeds = fg_pts
    if n_fg > 3072:
        fg_eval = fg_pts[
            torch.from_numpy(rng.choice(n_fg, 3072, replace=False)).to(dev, torch.long)
        ]
    else:
        fg_eval = fg_pts

    knn_k = min(20, int(fg_eval.shape[0]))
    _, nn_idx = torch.topk(torch.cdist(fg_eval, fg_eval), k=knn_k, dim=1, largest=False)
    nb_c = fg_eval[nn_idx] - fg_eval[nn_idx].mean(dim=1, keepdim=True)
    _, evecs = torch.linalg.eigh(torch.matmul(nb_c.transpose(1, 2), nb_c) / float(knn_k))
    fg_normals = torch.where(
        (evecs[:, :, 0] * (-fg_eval)).sum(dim=1, keepdim=True) < 0, -evecs[:, :, 0], evecs[:, :, 0]
    )

    knn_s = min(32, int(fg_eval.shape[0]))
    d_s, s_idx = torch.topk(torch.cdist(seeds, fg_eval), k=knn_s, dim=1, largest=False)
    s_w = (d_s <= normal_radius).float().unsqueeze(-1)
    s_w_sum = s_w.sum(dim=1, keepdim=True).clamp(min=1.0)
    s_c = (fg_eval[s_idx] - (fg_eval[s_idx] * s_w).sum(dim=1, keepdim=True) / s_w_sum) * s_w
    _, s_evecs = torch.linalg.eigh(torch.matmul(s_c.transpose(1, 2), s_c) / s_w_sum)
    s_norm = torch.where(
        (s_evecs[:, :, 0] * (-seeds)).sum(dim=1, keepdim=True) < 0,
        -s_evecs[:, :, 0],
        s_evecs[:, :, 0],
    )
    approach_base = -s_norm
    valid_seed = (approach_base @ table_r[2, :].unsqueeze(-1)).squeeze(-1) < -0.15
    if not valid_seed.any():
        valid_seed = torch.ones((seeds.shape[0],), device=dev, dtype=torch.bool)

    seeds = seeds[valid_seed]
    approach_base = approach_base[valid_seed]
    t0 = s_evecs[valid_seed, :, 2]
    t0 = t0 - (t0 * approach_base).sum(dim=1, keepdim=True) * approach_base
    t0 = t0 / torch.linalg.vector_norm(t0, dim=1, keepdim=True).clamp(min=1e-6)
    b0 = torch.linalg.cross(approach_base, t0, dim=1)
    b0 = b0 / torch.linalg.vector_norm(b0, dim=1, keepdim=True).clamp(min=1e-6)

    angles = torch.linspace(0.0, math.pi * (1.0 - 1.0 / num_angles), num_angles, device=dev)
    cos_a = torch.cos(angles).view(1, num_angles, 1)
    sin_a = torch.sin(angles).view(1, num_angles, 1)
    ax = approach_base.unsqueeze(1).expand(seeds.shape[0], num_angles, 3)
    ay = cos_a * t0.unsqueeze(1) + sin_a * b0.unsqueeze(1)
    az = torch.linalg.cross(ax, ay, dim=-1)
    h_centers = seeds.unsqueeze(1).expand(seeds.shape[0], num_angles, 3).reshape(-1, 3)
    h_rot = torch.stack([ax.reshape(-1, 3), ay.reshape(-1, 3), az.reshape(-1, 3)], dim=-1)
    return fg_eval, fg_normals, torch.cat([h_centers, h_rot.reshape(-1, 9)], dim=-1)


def _filter_antipodal_chunk(
    fg_eval: torch.Tensor,
    fg_normals: torch.Tensor,
    c_c: torch.Tensor,
    c_r: torch.Tensor,
    *,
    table_r: torch.Tensor,
    table_t: torch.Tensor,
    params: dict[str, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    loc = torch.matmul(fg_eval.unsqueeze(0) - c_c.unsqueeze(1), c_r)
    lx, ly, lz = loc[:, :, 0], loc[:, :, 1], loc[:, :, 2]
    in_box = (lx > -0.015) & (lx < 0.035) & (lz.abs() < 0.012) & (ly.abs() < params["max_w"] * 0.5)
    has_pts = in_box.sum(dim=1) >= 6
    if not has_pts.any():
        return None

    ly_min = torch.where(in_box, ly, torch.full_like(ly, 1e3)).min(dim=1).values
    ly_max = torch.where(in_box, ly, torch.full_like(ly, -1e3)).max(dim=1).values
    span_w = ly_max - ly_min
    width = span_w + params["w_pad"]
    w_ok = has_pts & (width >= params["min_w"]) & (width <= params["max_w"]) & (span_w >= 0.005)
    if not w_ok.any():
        return None

    n_dot_y = torch.matmul(fg_normals.unsqueeze(0), c_r[:, :, 1:2]).squeeze(-1)
    left_zone = in_box & (ly <= ly_min.unsqueeze(1) + 0.012)
    right_zone = in_box & (ly >= ly_max.unsqueeze(1) - 0.012)
    l_max = torch.where(left_zone, -n_dot_y, torch.full_like(n_dot_y, -2.0)).max(dim=1).values
    r_max = torch.where(right_zone, n_dot_y, torch.full_like(n_dot_y, -2.0)).max(dim=1).values
    anti_score = torch.minimum(l_max, r_max)
    ok = (
        w_ok
        & (left_zone.sum(dim=1) >= 1)
        & (right_zone.sum(dim=1) >= 1)
        & (anti_score >= params["cos_thresh"])
    )
    if not ok.any():
        return None

    lx_front = torch.where(in_box, lx, torch.full_like(lx, 1e3)).min(dim=1).values
    lx_back = torch.where(in_box, lx, torch.full_like(lx, -1e3)).max(dim=1).values
    depth = ((lx_back - lx_front).clamp(min=0.005, max=0.03) + 0.01).clamp(min=0.015, max=0.04)
    sel = torch.nonzero(ok, as_tuple=False).squeeze(-1)
    r_sel = c_r[sel]
    t_sel = (
        c_c[sel]
        + (lx_front[sel] - 0.005).unsqueeze(-1) * r_sel[:, :, 0]
        + (0.5 * (ly_min + ly_max))[sel].unsqueeze(-1) * r_sel[:, :, 1]
    )
    tips = t_sel + depth[sel].unsqueeze(-1) * r_sel[:, :, 0]
    above = ((tips @ table_r[2, :].unsqueeze(-1)).squeeze(-1) + table_t[2]) > 0.003
    if not above.any():
        return None
    return r_sel[above], t_sel[above], width[sel][above], depth[sel][above], anti_score[sel][above]


class GPGRunner(BaseSceneRunner):
    def self_check(self) -> None:
        for pkg in ("numba", "torch"):
            if importlib.util.find_spec(pkg) is None:
                raise ImportError(f"GPG runner requires {pkg!r}.")

    def load_model(self) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        _nms_indices(np.zeros((1, 17), dtype=np.float32), 0.02, 0.35, 1)

    def _load_frame(
        self,
        scene_dir: Path,
        frame_id: int,
        cam_pose: np.ndarray,
        align_mat: np.ndarray,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        depth = np.asarray(Image.open(scene_dir / "depth" / f"{frame_id:04d}.png"))
        seg = np.asarray(Image.open(scene_dir / "label" / f"{frame_id:04d}.png"))
        meta = scio.loadmat(str(scene_dir / "meta" / f"{frame_id:04d}.mat"))
        intr = np.asarray(meta["intrinsic_matrix"], dtype=np.float64)
        factor = float(meta["factor_depth"].squeeze())

        cloud = depth_to_point_cloud(depth, intr, factor, organized=True)
        valid = depth > 0
        if not np.any(valid):
            return frame_id, None, None, None
        pts = cloud[valid]
        fg = seg[valid] > 0
        if not np.any(fg):
            return frame_id, None, None, None

        trans = np.dot(align_mat, cam_pose).astype(np.float32)
        pts_t = pts @ trans[:3, :3].T + trans[:3, 3]
        fg_t = pts_t[fg]
        lo = fg_t.min(axis=0) - np.float32(0.03)
        hi = fg_t.max(axis=0) + np.float32(0.03)
        ws = (
            (pts_t[:, 0] > lo[0])
            & (pts_t[:, 0] < hi[0])
            & (pts_t[:, 1] > lo[1])
            & (pts_t[:, 1] < hi[1])
            & (pts_t[:, 2] > lo[2])
            & (pts_t[:, 2] < hi[2])
        )
        fg_pts = pts[ws & fg].astype(np.float32, copy=False)
        if len(fg_pts) < 32:
            return frame_id, None, None, None
        return frame_id, pts[ws].astype(np.float32, copy=False), fg_pts, trans

    def _sample_frame_gpu(
        self,
        scene_id: int,
        frame_id: int,
        ws_pts_np: np.ndarray,
        fg_pts_np: np.ndarray,
        table_trans_np: np.ndarray,
    ) -> np.ndarray:
        dev = self.device
        voxel_size = float(self.config.get("voxel_size", 0.004))
        ws_pts = voxel_downsample_gpu(ws_pts_np, voxel_size, dev)
        fg_pts = voxel_downsample_gpu(fg_pts_np, voxel_size, dev)
        if int(fg_pts.shape[0]) < 16 or int(ws_pts.shape[0]) < 32:
            return np.zeros((0, 17), dtype=np.float32)

        rng = np.random.default_rng(scene_id * 1000 + frame_id)
        table_r = torch.from_numpy(table_trans_np[:3, :3]).to(dev, dtype=torch.float32)
        table_t = torch.from_numpy(table_trans_np[:3, 3]).to(dev, dtype=torch.float32)
        fg_eval, fg_normals, packed = _estimate_darboux_hypotheses(
            fg_pts,
            rng,
            table_r,
            num_seeds=int(self.config.get("num_seeds", 512)),
            num_angles=int(self.config.get("num_angles", 6)),
            normal_radius=float(self.config.get("normal_radius", 0.02)),
        )
        params = {
            "cos_thresh": float(self.config.get("antipodal_cos_thresh", 0.45)),
            "min_w": float(self.config.get("min_width", 0.015)),
            "max_w": float(self.config.get("max_width", 0.095)),
            "w_pad": float(self.config.get("width_pad", 0.014)),
        }
        chunks: list[tuple[torch.Tensor, ...]] = []
        for st in range(0, int(packed.shape[0]), 256):
            res = _filter_antipodal_chunk(
                fg_eval,
                fg_normals,
                packed[st : st + 256, :3],
                packed[st : st + 256, 3:].view(-1, 3, 3),
                table_r=table_r,
                table_t=table_t,
                params=params,
            )
            if res is not None:
                chunks.append(res)
        if not chunks:
            return np.zeros((0, 17), dtype=np.float32)

        rots = torch.cat([c[0] for c in chunks], dim=0).cpu().numpy()
        trans = torch.cat([c[1] for c in chunks], dim=0).cpu().numpy()
        widths = torch.cat([c[2] for c in chunks], dim=0).cpu().numpy()
        depths = torch.cat([c[3] for c in chunks], dim=0).cpu().numpy()
        anti = torch.cat([c[4] for c in chunks], dim=0).cpu().numpy()
        score_mode = str(self.config.get("score_mode", "constant"))
        scores = (
            np.clip(anti, 0.0, 1.0).astype(np.float32)
            if score_mode == "antipodal"
            else np.full((len(widths),), 0.5, dtype=np.float32)
        )
        grasps = build_grasp_array(
            scores=scores,
            widths=widths,
            rotations=rots,
            translations=trans,
            heights=0.02,
            depths=depths,
            orthonormalize=True,
        )

        col_thresh = float(self.config.get("collision_thresh", 0.01))
        if col_thresh > 0 and len(grasps) > 0:
            cmask = model_free_collision_detect_gpu(
                grasps,
                ws_pts_np,
                device=dev,
                voxel_size=float(self.config.get("voxel_size_cd", 0.008)),
                approach_dist=0.05,
                collision_thresh=col_thresh,
            )
            grasps = grasps[~cmask]
        if len(grasps) == 0:
            return np.zeros((0, 17), dtype=np.float32)

        order = (
            np.argsort(-grasps[:, 0], kind="mergesort")
            if score_mode == "antipodal"
            else rng.permutation(len(grasps))
        )
        grasps = np.ascontiguousarray(grasps[order], dtype=np.float32)
        keep_idx = _nms_indices(
            grasps,
            float(self.config.get("nms_t", 0.02)),
            math.radians(float(self.config.get("nms_r", 20.0))),
            int(self.config.get("max_grasps", 350)),
        )
        return np.ascontiguousarray(grasps[keep_idx], dtype=np.float32)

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
        results: list[np.ndarray] = [np.zeros((0, 17), dtype=np.float32)] * self.num_frames
        with torch.no_grad():
            for fid, ws_pts, fg_pts, trans in loaded:
                if ws_pts is not None and fg_pts is not None and trans is not None:
                    results[fid] = self._sample_frame_gpu(scene_id, fid, ws_pts, fg_pts, trans)
        return results


if __name__ == "__main__":
    GPGRunner.cli_main()
