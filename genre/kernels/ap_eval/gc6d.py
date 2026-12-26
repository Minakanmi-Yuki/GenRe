"""Exact fast GraspClutter6D multi-estimator & multi-alpha AP evaluator.

Matches official `graspclutter6dAPI.GraspClutter6DEval.eval_scene()` (`< 4e-6` AP parity):
  - max_width = 0.14
  - background_filter = True (closest distance to voxel-sampled scene models < 0.05 m)
  - table = None
  - per-frame Winsorized Z-Score fusion before background_filter
  - NMS (0.03 m, 30 deg) + per-object top-10 + global top-50 + 6 friction coeffs
  - Shared per-candidate collision + Dex-Net force-closure Numba cache across ALL
    (estimator, alpha) curves AND Physical Oracle, plus process-resident SDF cache.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import pickle
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from graspnetAPI.utils.config import get_config
from graspnetAPI.utils.eval_utils import transform_points
from scipy.spatial import cKDTree

from genre.core.paths import AssetPaths, format_alpha_key, load_paths, normalize_camera
from genre.core.types import COLLISION_NO_CONTACTS, LabelShard, load_scene_shard, save_label_shard

from ._fusion import (
    EMPTY_BOOL,
    load_and_validate_scores,
    precision_curve_from_scores,
    precision_curve_from_sorted_scores,
    signatures_equal,
    winsorized_zscore_1d,
)
from .fast_kernel import (
    FRICTION_COEFS,
    SdfNumbaBundle,
    accelerated_graspnet_eval,
    batch_force_closure_l1,
    build_force_closure_configs,
    closest_points,
    collision_detection_batch,
    eval_uncached_model_grasps_fast,
    extract_sdf_bundle,
    njit,
    nms_grasp_indices_fast,
    warm_up,
)
from .graspnet import TOP_K, _init_worker

NUM_GC6D_OBJECTS = 200
GC6D_DEFAULT_VOXEL_SIZE = 0.008
GC6D_NUM_VIEWS = 13
GC6D_MAX_WIDTH = 0.14
GC6D_BG_THRESH = 0.05
GC6D_OUTLIER = 0.05
ALPHAS_11: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Process-resident cache of loaded GC6D SDF assets keyed by `(resolved_cache_dir, obj_id)`.
_OBJ_ASSET_CACHE: dict[tuple[str, int], tuple[np.ndarray, object, SdfNumbaBundle]] = {}
_FC_CONFIGS = None


def _require_nms_grasp():
    try:
        from grasp_nms import nms_grasp
    except ImportError as exc:
        raise ImportError(
            "grasp_nms is required for exact C++ tie-breaking in GraspClutter6D evaluation."
        ) from exc
    return nms_grasp


GC6D_CAMERA_IMG_OFFSETS: dict[str, int] = {
    "d415": 1,
    "realsense": 2,
    "kinect": 3,
    "zivid": 4,
}


def camera_to_img_offset(camera: str) -> int:
    """Map GraspClutter6D camera name to its per-view image index offset (`1..4`)."""
    cam = normalize_camera(camera)
    return GC6D_CAMERA_IMG_OFFSETS[cam]


class _Gc6dUnpickler(pickle.Unpickler):
    """Unpickler handling NumPy 2.x->1.x module aliases and missing `graspclutter6dAPI`."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "numpy._core" or module.startswith("numpy._core."):
            mapped = "numpy.core" + module[len("numpy._core") :]
            try:
                return super().find_class(mapped, name)
            except (ModuleNotFoundError, AttributeError):
                import importlib

                return getattr(importlib.import_module(mapped), name)
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            if module.startswith("graspclutter6dAPI."):
                return super().find_class("graspnetAPI." + module.split(".", 1)[1], name)
            raise


def _load_gc6d_pickle(fh: Any) -> Any:
    return _Gc6dUnpickler(fh).load()


def _build_single_gc6d_object(args: tuple[Path, Path, int, float]) -> tuple[int, int, int]:
    gc6d_root, cache_dir, obj_id, voxel_size = args
    out_path = cache_dir / f"obj_{obj_id:06d}.pkl"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return obj_id, 0, out_path.stat().st_size

    import open3d as o3d

    ply_path = gc6d_root / "models_m" / f"obj_{obj_id:06d}.ply"
    dex_path = gc6d_root / "dex_models" / f"obj_{obj_id:06d}.pkl"

    with dex_path.open("rb") as fh:
        dex = _load_gc6d_pickle(fh)

    # Keep only SDF grid, transforms, and surface_for_signed_val used by Dex-Net force closure.
    dex.mesh_ = None
    dex.convex_pieces_ = None
    dex.sdf.gradients_ = None
    dex.sdf.surface_points_ = None
    dex.sdf.surface_points_w_ = None
    dex.sdf.surface_vals_ = None

    cloud = o3d.io.read_point_cloud(str(ply_path))
    cloud = cloud.voxel_down_sample(float(voxel_size))
    sampled = np.asarray(cloud.points, dtype=np.float64)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            pickle.dump((sampled, dex), fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return obj_id, len(sampled), out_path.stat().st_size


def build_gc6d_sdf_cache(
    gc6d_root: str | Path,
    cache_dir: str | Path,
    *,
    object_ids: Iterable[int] | None = None,
    voxel_size: float = GC6D_DEFAULT_VOXEL_SIZE,
    workers: int = 8,
) -> Path:
    """Build lightweight per-object SDF + voxel-sampled point cache for GraspClutter6D objects."""
    root = Path(gc6d_root)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    ids = sorted(set(range(1, NUM_GC6D_OBJECTS + 1) if object_ids is None else object_ids))
    missing = [
        obj_id
        for obj_id in ids
        if not (
            (cache / f"obj_{obj_id:06d}.pkl").is_file()
            and (cache / f"obj_{obj_id:06d}.pkl").stat().st_size > 0
        )
    ]
    if not missing:
        return cache

    t0 = time.monotonic()
    tasks = [(root, cache, int(obj_id), float(voxel_size)) for obj_id in missing]
    total_bytes = 0
    if workers > 1 and len(tasks) > 1:
        with mp.get_context("spawn").Pool(processes=min(int(workers), len(tasks))) as pool:
            for idx, (oid, npts, sz) in enumerate(
                pool.imap_unordered(_build_single_gc6d_object, tasks), start=1
            ):
                total_bytes += sz
                if idx % 40 == 0 or idx == len(tasks):
                    print(
                        f"[gc6d_sdf_cache] {idx}/{len(tasks)} done "
                        f"(latest obj_{oid:06d}, {npts} pts, {time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )
    else:
        for idx, task in enumerate(tasks, start=1):
            oid, npts, sz = _build_single_gc6d_object(task)
            total_bytes += sz
            if idx % 40 == 0 or idx == len(tasks):
                print(
                    f"[gc6d_sdf_cache] {idx}/{len(tasks)} done "
                    f"(latest obj_{oid:06d}, {npts} pts, {time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    print(
        f"[gc6d_sdf_cache] cached {len(tasks)} objects "
        f"({total_bytes / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return cache


def _load_obj_cached(sdf_cache_dir: Path, obj_id: int) -> tuple[np.ndarray, object, SdfNumbaBundle]:
    key = (str(sdf_cache_dir.resolve()), int(obj_id))
    cached = _OBJ_ASSET_CACHE.get(key)
    if cached is not None:
        return cached
    p = sdf_cache_dir / f"obj_{int(obj_id):06d}.pkl"
    with p.open("rb") as fh:
        sampled, dex = _load_gc6d_pickle(fh)
    bundle = extract_sdf_bundle(dex)
    res = (np.ascontiguousarray(sampled, dtype=np.float64), dex, bundle)
    _OBJ_ASSET_CACHE[key] = res
    return res


def _get_fc_configs():
    global _FC_CONFIGS
    if _FC_CONFIGS is None:
        _FC_CONFIGS = build_force_closure_configs(get_config())
    return _FC_CONFIGS


def _exact_bg_mask(
    trans_f64: np.ndarray,
    scene: np.ndarray,
    kd: cKDTree,
    thresh: float = GC6D_BG_THRESH,
) -> np.ndarray:
    """Exact match to `np.min(compute_point_distance(trans, scene), axis=1) < 0.05`."""
    if len(trans_f64) == 0 or len(scene) == 0:
        return np.zeros((len(trans_f64),), dtype=bool)
    dists, _ = kd.query(trans_f64, k=1)
    mask = dists < thresh
    border = np.flatnonzero(np.abs(dists - thresh) < 1e-6)
    for idx in border.tolist():
        exact_d = float(np.min(np.linalg.norm(scene - trans_f64[idx][None, :], axis=-1)))
        mask[idx] = exact_d < thresh
    return mask


def _eval_one_ranking(
    fused_f32: np.ndarray,
    gg_base: np.ndarray,
    trans_f64: np.ndarray,
    rots_f64: np.ndarray,
    row_indices_f64: np.ndarray,
    cand_model_id: np.ndarray,
    cand_fc_cache: np.ndarray,
    num_models: int,
    scene: np.ndarray,
    seg_mask: np.ndarray,
    kd: cKDTree,
    model_workspaces: list[np.ndarray],
    sdf_bundles: list[SdfNumbaBundle],
    pose_list: list[np.ndarray],
    pose_inv_list: list[np.ndarray],
    *,
    top_k: int = TOP_K,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    n_cand = len(fused_f32)
    order = np.argsort(-fused_f32, kind="stable")
    s_ord = fused_f32[order]
    ties_arr = (s_ord[:-1] == s_ord[1:]) if n_cand > 1 else EMPTY_BOOL
    has_ties = bool(np.any(ties_arr)) if n_cand > 1 else False
    sig = (order, ties_arr)

    fast_orig_ids: np.ndarray | None = None
    if not has_ties and njit is not None:
        fast_orig_ids = nms_grasp_indices_fast(
            trans_f64,
            rots_f64,
            order,
            0.03,
            30.0 / 180.0 * np.pi,
        )

    if fast_orig_ids is not None:
        if len(fast_orig_ids) == 0:
            return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32), sig
        obj_cnt = [0] * num_models
        surv_orig_list: list[int] = []
        by_obj: dict[int, list[int]] = {}
        n_kept = len(fast_orig_ids)
        for b_st in range(0, n_kept, 128):
            chunk_ids = fast_orig_ids[b_st : b_st + 128]
            miss_mask = cand_model_id[chunk_ids] < 0
            if np.any(miss_mask):
                m_ids = chunk_ids[miss_mask]
                cand_model_id[m_ids] = seg_mask[closest_points(trans_f64[m_ids], scene, tree=kd)]
            for oid_i in chunk_ids.tolist():
                m_id = int(cand_model_id[oid_i])
                if obj_cnt[m_id] < 10:
                    obj_cnt[m_id] += 1
                    surv_orig_list.append(oid_i)
                    if np.isnan(cand_fc_cache[oid_i]):
                        by_obj.setdefault(m_id, []).append(oid_i)
                    if len(surv_orig_list) >= top_k:
                        break
            if len(surv_orig_list) >= top_k:
                break

        if not surv_orig_list:
            return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32), sig
        for m_id, uncached_oids in by_obj.items():
            u_arr = np.asarray(uncached_oids, dtype=np.int64)
            cand_fc_cache[u_arr] = eval_uncached_model_grasps_fast(
                gg_base[u_arr],
                model_workspaces[m_id],
                sdf_bundles[m_id],
                pose_list[m_id],
                pose_inv_list[m_id],
            )
        surv_scores = cand_fc_cache[np.asarray(surv_orig_list, dtype=np.int64)]
        return precision_curve_from_sorted_scores(surv_scores, top_k=top_k), sig

    # Exact C++ grasp_nms tie-breaking fallback.
    nms_grasp = _require_nms_grasp()
    gg_work = gg_base.copy()
    gg_work[:, 0] = fused_f32.astype(np.float64)
    gg_work[:, 16] = row_indices_f64
    nms_arr = nms_grasp(gg_work, 0.03, 30.0 / 180.0 * np.pi)
    if len(nms_arr) == 0:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32), sig

    orig_ids = nms_arr[:, 16].astype(np.int64)
    missing_obj_mask = cand_model_id[orig_ids] < 0
    if np.any(missing_obj_mask):
        missing_ids = orig_ids[missing_obj_mask]
        cand_model_id[missing_ids] = seg_mask[
            closest_points(trans_f64[missing_ids], scene, tree=kd)
        ]
    m_to_g = cand_model_id[orig_ids]

    pre_grasp_list: list[np.ndarray] = []
    for i in range(num_models):
        g_i = nms_arr[m_to_g == i]
        sort_idx = np.argsort(g_i[:, 0])[::-1]
        pre_grasp_list.append(g_i[sort_idx][:10])

    if not pre_grasp_list:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32), sig
    all_pre = np.vstack(pre_grasp_list)
    if len(all_pre) == 0:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32), sig

    remain_order = np.argsort(all_pre[:, 0])[::-1]
    min_score = all_pre[remain_order[min(top_k - 1, len(remain_order) - 1)], 0]

    surviving_grasps: list[np.ndarray] = []
    surviving_scores: list[np.ndarray] = []
    for i in range(num_models):
        keep_i = pre_grasp_list[i][:, 0] >= min_score
        g_surv = pre_grasp_list[i][keep_i]
        if len(g_surv) == 0:
            continue
        surv_orig = g_surv[:, 16].astype(np.int64)
        uncached_mask = np.isnan(cand_fc_cache[surv_orig])
        if np.any(uncached_mask):
            cand_fc_cache[surv_orig[uncached_mask]] = eval_uncached_model_grasps_fast(
                g_surv[uncached_mask],
                model_workspaces[i],
                sdf_bundles[i],
                pose_list[i],
                pose_inv_list[i],
            )
        surviving_grasps.append(g_surv)
        surviving_scores.append(cand_fc_cache[surv_orig])

    if not surviving_grasps:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32), sig
    acc = precision_curve_from_scores(
        np.concatenate(surviving_grasps, axis=0),
        np.concatenate(surviving_scores, axis=0),
        top_k=top_k,
    )
    return acc, sig


def evaluate_gc6d_scene(
    gc6d_root: str | Path,
    sdf_cache_dir: str | Path,
    camera: str,
    scene_id: int,
    cand_npz: str | Path,
    scores_npz_by_est: Mapping[str, str | Path] | None = None,
    *,
    alphas: Sequence[float] = ALPHAS_11,
    compute_oracle: bool = True,
    top_k: int = TOP_K,
) -> tuple[int, dict[str, np.ndarray]]:
    """Evaluate one GraspClutter6D scene (13 views) across all estimators x alphas + optional oracle.

    Returns `(scene_id, results_dict)` where:
      - `results_dict["initial"]` -> float32[13, top_k, 6] (alpha=0.0)
      - `results_dict["oracle"]` -> float32[13, top_k, 6] (if `compute_oracle=True`)
      - `results_dict[f"{est}@{alpha:.1f}"]` -> float32[13, top_k, 6]
    """
    root = Path(gc6d_root)
    cache_dir = Path(sdf_cache_dir)
    img_offset = camera_to_img_offset(camera)

    scene_gt_path = root / "scenes" / f"{int(scene_id):06d}" / "scene_gt.json"
    with scene_gt_path.open("r", encoding="utf-8") as fh:
        scene_gt = json.load(fh)

    # Exact match to GraspClutter6DEval.eval_scene(): model list from annId=0.
    img0 = str(0 * 4 + img_offset)
    obj_ids_0 = [int(obj["obj_id"]) for obj in scene_gt[img0]]
    model_sampled_list: list[np.ndarray] = []
    dex_models: list[object] = []
    sdf_bundles: list[SdfNumbaBundle] = []
    for oid in obj_ids_0:
        sampled, dex, bundle = _load_obj_cached(cache_dir, oid)
        model_sampled_list.append(sampled)
        dex_models.append(dex)
        sdf_bundles.append(bundle)
    num_models = len(obj_ids_0)

    with np.load(Path(cand_npz), allow_pickle=False) as cdata:
        all_grasps = np.asarray(cdata["grasps"], dtype=np.float32)
        offsets = np.asarray(cdata["offsets"], dtype=np.int64)
    if (
        offsets.ndim != 1
        or len(offsets) < 2
        or int(offsets[0]) != 0
        or int(offsets[-1]) != len(all_grasps)
    ):
        raise ValueError(
            f"Invalid candidate offsets in {cand_npz}: len={len(offsets)}, grasps={len(all_grasps)}"
        )

    score_map = dict(scores_npz_by_est or {})
    est_names = sorted(score_map.keys())
    est_scores: dict[str, np.ndarray] = {
        est: load_and_validate_scores(score_map[est], offsets, len(all_grasps)) for est in est_names
    }

    nonzero_alphas = [float(a) for a in alphas if float(a) > 0.0]
    results: dict[str, np.ndarray] = {
        "initial": np.zeros((GC6D_NUM_VIEWS, top_k, len(FRICTION_COEFS)), dtype=np.float32),
    }
    for est in est_names:
        for a in nonzero_alphas:
            results[f"{est}@{format_alpha_key(a)}"] = np.zeros(
                (GC6D_NUM_VIEWS, top_k, len(FRICTION_COEFS)), dtype=np.float32
            )
    if compute_oracle:
        results["oracle"] = np.zeros((GC6D_NUM_VIEWS, top_k, len(FRICTION_COEFS)), dtype=np.float32)

    with accelerated_graspnet_eval(dex_models=dex_models):
        for ann_id in range(GC6D_NUM_VIEWS):
            st, ed = int(offsets[ann_id]), int(offsets[ann_id + 1])
            if ed <= st:
                continue

            img_key = str(ann_id * 4 + img_offset)
            pose_list: list[np.ndarray] = []
            pose_inv_list: list[np.ndarray] = []
            model_trans_list: list[np.ndarray] = []
            seg_parts: list[np.ndarray] = []
            for i, obj in enumerate(scene_gt[img_key]):
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :3] = np.asarray(obj["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                pose[:3, 3] = np.asarray(obj["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
                pose_list.append(pose)
                pose_inv_list.append(np.linalg.inv(pose))
                mt = transform_points(model_sampled_list[i], pose)
                model_trans_list.append(mt)
                seg_parts.append(np.full((len(mt),), i, dtype=np.int32))

            scene = np.concatenate(model_trans_list, axis=0)
            seg_mask = np.concatenate(seg_parts, axis=0)
            kd = cKDTree(scene)

            # Full-frame Winsorized Z-Score BEFORE background_filter.
            g_frame = all_grasps[st:ed]
            raw_full = g_frame[:, 0].astype(np.float32, copy=False)
            z_det_full = winsorized_zscore_1d(raw_full)
            z_pred_full_map = {
                est: winsorized_zscore_1d(est_scores[est][st:ed]) for est in est_names
            }

            gg_full = np.asarray(g_frame, dtype=np.float64)
            bg_mask = _exact_bg_mask(gg_full[:, 13:16], scene, kd, thresh=GC6D_BG_THRESH)
            if not np.any(bg_mask):
                continue

            gg_base = gg_full[bg_mask].copy()
            gg_base[gg_base[:, 1] < 0.0, 1] = 0.0
            gg_base[gg_base[:, 1] > GC6D_MAX_WIDTH, 1] = GC6D_MAX_WIDTH

            raw_f = raw_full[bg_mask]
            z_det_f = z_det_full[bg_mask]
            z_det_zero = bool(np.all(z_det_f == 0.0))
            n_cand = len(gg_base)

            sx, sy, sz = scene[:, 0], scene[:, 1], scene[:, 2]
            model_workspaces: list[np.ndarray] = []
            for mt in model_trans_list:
                xmin, xmax = mt[:, 0].min(), mt[:, 0].max()
                ymin, ymax = mt[:, 1].min(), mt[:, 1].max()
                zmin, zmax = mt[:, 2].min(), mt[:, 2].max()
                ws_m = (
                    (sx > xmin - GC6D_OUTLIER)
                    & (sx < xmax + GC6D_OUTLIER)
                    & (sy > ymin - GC6D_OUTLIER)
                    & (sy < ymax + GC6D_OUTLIER)
                    & (sz > zmin - GC6D_OUTLIER)
                    & (sz < zmax + GC6D_OUTLIER)
                )
                model_workspaces.append(np.ascontiguousarray(scene[ws_m], dtype=np.float64))

            cand_model_id = np.full((n_cand,), -1, dtype=np.int32)
            cand_fc_cache = np.full((n_cand,), np.nan, dtype=np.float64)
            row_indices_f64 = np.arange(n_cand, dtype=np.float64)
            trans_f64 = np.ascontiguousarray(gg_base[:, 13:16], dtype=np.float64)
            rots_f64 = np.ascontiguousarray(gg_base[:, 4:13], dtype=np.float64)

            # 1) Initial Scores (alpha = 0.0)
            init_acc, _ = _eval_one_ranking(
                raw_f,
                gg_base,
                trans_f64,
                rots_f64,
                row_indices_f64,
                cand_model_id,
                cand_fc_cache,
                num_models,
                scene,
                seg_mask,
                kd,
                model_workspaces,
                sdf_bundles,
                pose_list,
                pose_inv_list,
                top_k=top_k,
            )
            results["initial"][ann_id] = init_acc

            # 2) All estimators x non-zero alphas
            for est in est_names:
                z_pred_f = z_pred_full_map[est][bg_mask]
                prev_sig = None
                prev_acc = None
                first_pos_sig = None
                first_pos_acc = None
                for a in nonzero_alphas:
                    fused = (
                        z_pred_f
                        if a == 1.0
                        else ((1.0 - a) * z_det_f + a * z_pred_f).astype(np.float32)
                    )
                    order = np.argsort(-fused, kind="stable")
                    s_ord = fused[order]
                    ties_arr = (s_ord[:-1] == s_ord[1:]) if n_cand > 1 else EMPTY_BOOL
                    sig = (order, ties_arr)
                    alpha_key = f"{est}@{format_alpha_key(a)}"
                    if signatures_equal(prev_sig, sig):
                        results[alpha_key][ann_id] = prev_acc
                        continue
                    if z_det_zero and signatures_equal(first_pos_sig, sig):
                        results[alpha_key][ann_id] = first_pos_acc
                        prev_sig, prev_acc = sig, first_pos_acc
                        continue
                    acc, sig = _eval_one_ranking(
                        fused,
                        gg_base,
                        trans_f64,
                        rots_f64,
                        row_indices_f64,
                        cand_model_id,
                        cand_fc_cache,
                        num_models,
                        scene,
                        seg_mask,
                        kd,
                        model_workspaces,
                        sdf_bundles,
                        pose_list,
                        pose_inv_list,
                        top_k=top_k,
                    )
                    results[alpha_key][ann_id] = acc
                    prev_sig, prev_acc = sig, acc
                    if z_det_zero and first_pos_sig is None:
                        first_pos_sig, first_pos_acc = sig, acc

            # 3) Physical Oracle (exact mu_min ordering on background-filtered pool)
            if compute_oracle:
                miss_obj = cand_model_id < 0
                if np.any(miss_obj):
                    m_ids = np.flatnonzero(miss_obj)
                    cand_model_id[m_ids] = seg_mask[
                        closest_points(trans_f64[m_ids], scene, tree=kd)
                    ]
                uncached = np.isnan(cand_fc_cache)
                if np.any(uncached):
                    u_all = np.flatnonzero(uncached)
                    for m_id in range(num_models):
                        u_m = u_all[cand_model_id[u_all] == m_id]
                        if len(u_m) > 0:
                            cand_fc_cache[u_m] = eval_uncached_model_grasps_fast(
                                gg_base[u_m],
                                model_workspaces[m_id],
                                sdf_bundles[m_id],
                                pose_list[m_id],
                                pose_inv_list[m_id],
                            )
                valid = np.isfinite(cand_fc_cache) & (cand_fc_cache > 0.0)
                mu_key = np.where(valid, np.round(cand_fc_cache, 4), np.inf)
                idx_arr = np.arange(n_cand, dtype=np.int64)
                oracle_order = np.lexsort((idx_arr, -raw_f.astype(np.float64), mu_key, ~valid))
                oracle_scores = np.empty((n_cand,), dtype=np.float32)
                oracle_scores[oracle_order] = np.arange(n_cand, 0, -1, dtype=np.float32)
                ora_acc, _ = _eval_one_ranking(
                    oracle_scores,
                    gg_base,
                    trans_f64,
                    rots_f64,
                    row_indices_f64,
                    cand_model_id,
                    cand_fc_cache,
                    num_models,
                    scene,
                    seg_mask,
                    kd,
                    model_workspaces,
                    sdf_bundles,
                    pose_list,
                    pose_inv_list,
                    top_k=top_k,
                )
                results["oracle"][ann_id] = ora_acc

    return int(scene_id), results


def _eval_scene_job(
    job: tuple[str, str, str, int, str, dict[str, str], list[float], bool, int],
) -> tuple[int, dict[str, np.ndarray]]:
    gc6d_root, sdf_cache_dir, camera, scene_id, cand_npz, score_map, alphas, oracle, top_k = job
    return evaluate_gc6d_scene(
        gc6d_root,
        sdf_cache_dir,
        camera,
        scene_id,
        cand_npz,
        score_map,
        alphas=alphas,
        compute_oracle=oracle,
        top_k=top_k,
    )


def _resolve_scene_npz(directory: Path, scene_id: int) -> Path:
    p4 = directory / f"scene_{int(scene_id):04d}.npz"
    if p4.is_file():
        return p4
    return directory / f"scene_{int(scene_id):06d}.npz"


def evaluate_gc6d_suite(
    *,
    gc6d_root: str | Path,
    sdf_cache_dir: str | Path,
    camera: str,
    scene_ids: Sequence[int],
    cand_dir: str | Path,
    scores_root_by_est: Mapping[str, str | Path] | None = None,
    alphas: Sequence[float] = ALPHAS_11,
    compute_oracle: bool = True,
    workers: int = 8,
    top_k: int = TOP_K,
) -> dict[str, dict[int, np.ndarray]]:
    """Run all requested curves for one `(camera, detector)` across `scene_ids`."""
    warm_up(include_parallel=False)
    cand_root = Path(cand_dir)
    est_dirs = {k: Path(v) for k, v in (scores_root_by_est or {}).items()}
    alpha_list = [float(a) for a in alphas]

    jobs = []
    for sid in scene_ids:
        cand_npz = _resolve_scene_npz(cand_root, int(sid))
        score_map = {est: str(_resolve_scene_npz(sdir, int(sid))) for est, sdir in est_dirs.items()}
        jobs.append(
            (
                str(gc6d_root),
                str(sdf_cache_dir),
                camera,
                int(sid),
                str(cand_npz),
                score_map,
                alpha_list,
                bool(compute_oracle),
                int(top_k),
            )
        )

    per_curve: dict[str, dict[int, np.ndarray]] = {}
    if not jobs:
        return per_curve

    n_workers = max(1, min(int(workers), len(jobs)))
    if n_workers == 1:
        _init_worker()
        for job in jobs:
            sid, res = _eval_scene_job(job)
            for k, arr in res.items():
                per_curve.setdefault(k, {})[sid] = arr
    else:
        with mp.get_context("fork").Pool(processes=n_workers, initializer=_init_worker) as pool:
            for sid, res in pool.imap_unordered(_eval_scene_job, jobs):
                for k, arr in res.items():
                    per_curve.setdefault(k, {})[sid] = arr
    return per_curve


def summarize_gc6d_results(
    per_curve: Mapping[str, Mapping[int, np.ndarray]],
    scene_ids: Sequence[int],
    *,
    env_map: Mapping[int, str] | None = None,
) -> dict[str, dict[str, object]]:
    """Aggregate per-scene `(13, K, 6)` precision arrays into summary AP metrics."""
    sids = [int(s) for s in scene_ids]
    env_buckets = (
        {e: [s for s in sids if env_map.get(s) == e] for e in ("table", "bin", "shelf")}
        if env_map is not None
        else {}
    )
    out: dict[str, dict[str, object]] = {}
    for curve_name, smap in sorted(per_curve.items()):
        stacked = np.stack([smap[s] for s in sids], axis=0)
        entry: dict[str, object] = {
            "ap_all": round(100.0 * float(np.mean(stacked)), 6),
            "ap_04": round(100.0 * float(np.mean(stacked[..., 1])), 6),
            "ap_08": round(100.0 * float(np.mean(stacked[..., 3])), 6),
            "per_scene": {f"{s:04d}": round(100.0 * float(np.mean(smap[s])), 6) for s in sids},
        }
        for env_name in ("table", "bin", "shelf"):
            esids = env_buckets.get(env_name)
            if esids:
                estacked = np.stack([smap[s] for s in esids], axis=0)
                entry[f"ap_{env_name}"] = round(100.0 * float(np.mean(estacked)), 6)
            else:
                entry[f"ap_{env_name}"] = None
        out[curve_name] = entry
    return out


def _resolve_gc6d_det_cand_npz(
    candidates_dir: Path,
    detector: str,
    camera: str,
    scene_id: int,
    *,
    split: str = "test",
) -> Path:
    shard_split = "train" if split.strip().lower() == "train" else "test"
    split_dir = candidates_dir / detector / camera / shard_split
    if split_dir.is_dir():
        p = _resolve_scene_npz(split_dir, scene_id)
        if p.is_file():
            return p
    return _resolve_scene_npz(candidates_dir / detector / camera, scene_id)


def _label_gc6d_frame(
    g_frame: np.ndarray,
    *,
    num_models: int,
    scene: np.ndarray,
    seg_mask: np.ndarray,
    kd: cKDTree,
    model_bounds: list[tuple[float, float, float, float, float, float]],
    sdf_bundles: list[SdfNumbaBundle],
    pose_list: list[np.ndarray],
) -> LabelShard:
    n = len(g_frame)
    mu_min = np.full((n,), -1.0, dtype=np.float32)
    mu_exact = np.full((n,), -1.0, dtype=np.float32)
    is_collision = np.zeros((n,), dtype=bool)
    is_empty = np.ones((n,), dtype=bool)
    obj_id = np.full((n,), -1, dtype=np.int8)
    collision_type = np.zeros((n,), dtype=np.uint8)
    collision_pts = np.zeros((n,), dtype=np.uint16)
    closed_width = np.zeros((n,), dtype=np.float16)
    if n == 0 or num_models == 0 or len(scene) == 0:
        return LabelShard(
            mu_min=mu_min,
            collision=is_collision,
            empty=is_empty,
            object_id=obj_id,
            mu_exact=mu_exact,
            collision_type=collision_type,
            collision_pts=collision_pts,
            closed_width=closed_width,
        )

    gg_full = np.asarray(g_frame, dtype=np.float64)
    bg_mask = _exact_bg_mask(gg_full[:, 13:16], scene, kd, thresh=GC6D_BG_THRESH)
    if not np.any(bg_mask):
        return LabelShard(
            mu_min=mu_min,
            collision=is_collision,
            empty=is_empty,
            object_id=obj_id,
            mu_exact=mu_exact,
            collision_type=collision_type,
            collision_pts=collision_pts,
            closed_width=closed_width,
        )

    bg_idx = np.flatnonzero(bg_mask)
    gg_base = gg_full[bg_idx].copy()
    gg_base[gg_base[:, 1] < 0.0, 1] = 0.0
    gg_base[gg_base[:, 1] > GC6D_MAX_WIDTH, 1] = GC6D_MAX_WIDTH

    local_m_ids = seg_mask[closest_points(gg_base[:, 13:16], scene, tree=kd)].astype(np.int32)
    obj_id[bg_idx] = local_m_ids.astype(np.int8)
    is_empty[bg_idx] = False

    for m_id in range(num_models):
        sel = np.flatnonzero(local_m_ids == m_id)
        if len(sel) == 0:
            continue
        dst_idx = bg_idx[sel]
        obj_grasps = gg_base[sel]
        col, emp, ctype, cpts = collision_detection_batch(
            obj_grasps,
            model_bounds[m_id],
            scene,
            seg_mask,
            m_id,
            outlier=GC6D_OUTLIER,
            empty_thresh=10,
            device="cpu",
        )
        is_collision[dst_idx] = col
        is_empty[dst_idx] = emp
        collision_type[dst_idx] = ctype
        collision_pts[dst_idx] = cpts

        surv = ~(col | emp)
        if np.any(surv):
            surv_idx = dst_idx[surv]
            m6, mex, cw, no_contacts = batch_force_closure_l1(
                obj_grasps[surv], pose_list[m_id], sdf_bundles[m_id]
            )
            mu_min[surv_idx] = m6
            mu_exact[surv_idx] = mex
            closed_width[surv_idx] = cw
            if np.any(no_contacts):
                collision_type[surv_idx[no_contacts]] |= COLLISION_NO_CONTACTS

    return LabelShard(
        mu_min=mu_min,
        collision=is_collision,
        empty=is_empty,
        object_id=obj_id,
        mu_exact=mu_exact,
        collision_type=collision_type,
        collision_pts=collision_pts,
        closed_width=closed_width,
    )


def _concat_frame_labels(parts: list[LabelShard]) -> LabelShard:
    return LabelShard(
        mu_min=np.concatenate([p.mu_min for p in parts], axis=0),
        collision=np.concatenate([p.collision for p in parts], axis=0),
        empty=np.concatenate([p.empty for p in parts], axis=0),
        object_id=np.concatenate([p.object_id for p in parts], axis=0),
        mu_exact=np.concatenate([p.mu_exact for p in parts if p.mu_exact is not None], axis=0),
        collision_type=np.concatenate(
            [p.collision_type for p in parts if p.collision_type is not None], axis=0
        ),
        collision_pts=np.concatenate(
            [p.collision_pts for p in parts if p.collision_pts is not None], axis=0
        ),
        closed_width=np.concatenate(
            [p.closed_width for p in parts if p.closed_width is not None], axis=0
        ),
    )


def label_gc6d_scene(
    *,
    gc6d_root: str | Path,
    sdf_cache_dir: str | Path,
    candidates_dir: str | Path,
    labels_dir: str | Path,
    camera: str,
    scene_id: int,
    detectors: Sequence[str],
    split: str = "test",
    overwrite: bool = False,
) -> tuple[int, dict[str, int]]:
    """Generate L1 force-closure `LabelShard` `.npz` files for one GC6D scene across detectors.

    Stores per-frame scene instance index (`0..num_models-1`, max < 127) in `object_id` (`int8`)
    and `-1` for background-filtered grasps (`>= GC6D_BG_THRESH` from scene models), preserving
    exact `per_obj_k=10` semantics even when scenes contain duplicate `obj_id` instances.
    """
    cam = normalize_camera(camera)
    sid = int(scene_id)
    shard_split = "train" if split.strip().lower() == "train" else "test"
    cand_root = Path(candidates_dir)
    lbl_root = Path(labels_dir)

    pending_dets: list[str] = []
    for det_raw in detectors:
        det = det_raw.strip().lower()
        dst = lbl_root / det / cam / shard_split / f"scene_{sid:04d}.npz"
        if not overwrite and dst.is_file() and dst.stat().st_size > 0:
            continue
        pending_dets.append(det)
    if not pending_dets:
        return sid, {}

    root = Path(gc6d_root)
    cache_dir = Path(sdf_cache_dir)
    img_offset = camera_to_img_offset(cam)
    scene_gt_path = root / "scenes" / f"{sid:06d}" / "scene_gt.json"
    with scene_gt_path.open("r", encoding="utf-8") as fh:
        scene_gt = json.load(fh)

    obj_ids_0 = [int(obj["obj_id"]) for obj in scene_gt[str(0 * 4 + img_offset)]]
    model_sampled_list: list[np.ndarray] = []
    sdf_bundles: list[SdfNumbaBundle] = []
    for oid in obj_ids_0:
        sampled, _, bundle = _load_obj_cached(cache_dir, oid)
        model_sampled_list.append(sampled)
        sdf_bundles.append(bundle)
    num_models = len(obj_ids_0)

    shards = {
        det: load_scene_shard(
            _resolve_gc6d_det_cand_npz(cand_root, det, cam, sid, split=shard_split)
        )
        for det in pending_dets
    }
    per_det_frames: dict[str, list[LabelShard]] = {det: [] for det in pending_dets}

    for ann_id in range(GC6D_NUM_VIEWS):
        img_key = str(ann_id * 4 + img_offset)
        pose_list: list[np.ndarray] = []
        model_bounds: list[tuple[float, float, float, float, float, float]] = []
        model_trans_list: list[np.ndarray] = []
        seg_parts: list[np.ndarray] = []
        for i, obj in enumerate(scene_gt[img_key]):
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = np.asarray(obj["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
            pose[:3, 3] = np.asarray(obj["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
            pose_list.append(pose)
            mt = transform_points(model_sampled_list[i], pose)
            model_trans_list.append(mt)
            model_bounds.append(
                (
                    float(mt[:, 0].min()),
                    float(mt[:, 0].max()),
                    float(mt[:, 1].min()),
                    float(mt[:, 1].max()),
                    float(mt[:, 2].min()),
                    float(mt[:, 2].max()),
                )
            )
            seg_parts.append(np.full((len(mt),), i, dtype=np.int32))
        scene = np.concatenate(model_trans_list, axis=0)
        seg_mask = np.concatenate(seg_parts, axis=0)
        kd = cKDTree(scene)

        for det in pending_dets:
            g_frame = shards[det].frame(ann_id)
            per_det_frames[det].append(
                _label_gc6d_frame(
                    g_frame,
                    num_models=num_models,
                    scene=scene,
                    seg_mask=seg_mask,
                    kd=kd,
                    model_bounds=model_bounds,
                    sdf_bundles=sdf_bundles,
                    pose_list=pose_list,
                )
            )

    counts: dict[str, int] = {}
    for det in pending_dets:
        shard_lbl = _concat_frame_labels(per_det_frames[det])
        dst = lbl_root / det / cam / shard_split / f"scene_{sid:04d}.npz"
        save_label_shard(dst, shard_lbl)
        counts[det] = shard_lbl.num_grasps
    return sid, counts


def _label_scene_job(
    job: tuple[str, str, str, str, str, int, tuple[str, ...], str, bool],
) -> tuple[int, dict[str, int]]:
    gc6d_root, sdf_cache_dir, cand_dir, lbl_dir, camera, sid, detectors, split, overwrite = job
    return label_gc6d_scene(
        gc6d_root=gc6d_root,
        sdf_cache_dir=sdf_cache_dir,
        candidates_dir=cand_dir,
        labels_dir=lbl_dir,
        camera=camera,
        scene_id=sid,
        detectors=detectors,
        split=split,
        overwrite=overwrite,
    )


def label_gc6d_detectors(
    detectors: Sequence[str],
    camera: str,
    *,
    split: str = "test",
    scenes: Sequence[int] | None = None,
    workers: int = 8,
    overwrite: bool = False,
    paths: AssetPaths | None = None,
    gc6d_root: str | Path | None = None,
    sdf_cache_dir: str | Path | None = None,
    candidates_dir: str | Path | None = None,
    labels_dir: str | Path | None = None,
) -> dict[str, dict[str, int]]:
    """Multi-scene parallel L1 force-closure labeler for GraspClutter6D scenes."""
    from genre.datasets.graspclutter6d import GC6D_ENV_SPLITS

    asset_paths = paths or load_paths()
    cam = normalize_camera(camera)
    shard_split = "train" if split.strip().lower() == "train" else "test"
    det_tuple = tuple(d.strip().lower() for d in detectors)
    if not det_tuple:
        return {}
    scene_ids = list(GC6D_ENV_SPLITS[shard_split] if scenes is None else (int(s) for s in scenes))
    g_root = str(gc6d_root or asset_paths.graspclutter6d_root)
    s_dir = str(sdf_cache_dir or asset_paths.dataset_sdf_cache_dir("graspclutter6d"))
    c_dir = str(candidates_dir or asset_paths.dataset_candidates_dir("graspclutter6d"))
    l_dir = str(labels_dir or asset_paths.dataset_labels_dir("graspclutter6d"))

    t0 = time.monotonic()
    warm_up(include_parallel=False)
    jobs = [
        (g_root, s_dir, c_dir, l_dir, cam, sid, det_tuple, shard_split, bool(overwrite))
        for sid in scene_ids
    ]
    n_workers = max(1, min(int(workers), len(jobs))) if jobs else 1
    saved = 0
    total_grasps = 0
    if jobs:
        if n_workers == 1:
            _init_worker()
            for idx, job in enumerate(jobs, 1):
                sid, counts = _label_scene_job(job)
                saved += len(counts)
                total_grasps += sum(counts.values())
                if idx % 25 == 0 or idx == len(jobs):
                    print(
                        f"[gc6d_label] {cam}/{shard_split} {idx}/{len(jobs)} scene_{sid:04d} "
                        f"saved={saved} grasps={total_grasps:,} ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )
        else:
            with mp.get_context("fork").Pool(processes=n_workers, initializer=_init_worker) as pool:
                for idx, (sid, counts) in enumerate(pool.imap_unordered(_label_scene_job, jobs), 1):
                    saved += len(counts)
                    total_grasps += sum(counts.values())
                    if idx % 25 == 0 or idx == len(jobs):
                        print(
                            f"[gc6d_label] {cam}/{shard_split} {idx}/{len(jobs)} scene_{sid:04d} "
                            f"saved={saved} grasps={total_grasps:,} ({time.monotonic() - t0:.1f}s)",
                            flush=True,
                        )
    return {
        shard_split: {
            "scenes": len(scene_ids),
            "detectors": len(det_tuple),
            "saved": saved,
            "grasps": total_grasps,
        }
    }
