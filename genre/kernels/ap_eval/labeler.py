"""Accelerated GPU+Numba analytic labeler for GraspNet-1B train & test scenes (L1 schema).

Shares scene SDF assets, object poses, table geometry, frame KDTree, and GPU
collision workspace across multiple detectors in a single batched pass per frame.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from graspnetAPI import GraspNetEval
from graspnetAPI.utils.eval_utils import create_table_points, transform_points
from scipy.spatial import cKDTree

from genre.core.paths import (
    GRASPNET1B_SPLIT_SCENES as SPLIT_SCENES,
    AssetPaths,
    load_paths,
    normalize_camera,
)
from genre.core.types import (
    COLLISION_NO_CONTACTS,
    LabelShard,
    SceneShard,
    load_scene_shard,
    save_label_shard,
)

from .fast_kernel import (
    SdfNumbaBundle,
    batch_force_closure_l1,
    closest_points,
    collision_detection_batch,
    extract_sdf_bundle,
    warm_up,
)
from .sdf_cache import DEFAULT_VOXEL_SIZE, ensure_sdf_cache, load_scene_assets

NUM_FRAMES_PER_SCENE = 256


def _set_numba_threads(n_threads: int) -> None:
    try:
        import numba

        n = max(1, min(int(n_threads), int(numba.config.NUMBA_NUM_THREADS)))
        numba.set_num_threads(n)
    except Exception:
        pass


def _init_cpu_worker() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    _set_numba_threads(1)


def _resolve_device(device: str) -> str:
    dev = (device or "auto").strip().lower()
    if dev == "auto":
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return dev


def label_frame_grasps(
    grasps: np.ndarray,
    *,
    model_trans_list: list[np.ndarray],
    dex_models: list[object],
    pose_list: list[np.ndarray],
    object_ids: Sequence[int],
    scene_points: np.ndarray,
    seg_mask: np.ndarray,
    collision_scene_points: np.ndarray,
    scene_tree: cKDTree | None,
    fc_configs: dict[float, object] | None = None,
    max_width: float = 0.1,
    collision_scene_labels: np.ndarray | None = None,
    sdf_bundles: Sequence[SdfNumbaBundle] | None = None,
    model_bounds_list: Sequence[tuple[float, float, float, float, float, float]] | None = None,
    device: object | None = None,
    scene_pts_gpu: object | None = None,
    scene_lbl_gpu: object | None = None,
) -> LabelShard:
    """Analytically label every candidate grasp in a single frame with full L1 metadata."""
    del fc_configs  # Retained in signature for backwards compatibility.
    arr = np.asarray(grasps, dtype=np.float32)
    n = len(arr)
    if n == 0:
        return LabelShard(
            mu_min=np.zeros((0,), dtype=np.float32),
            collision=np.zeros((0,), dtype=bool),
            empty=np.zeros((0,), dtype=bool),
            object_id=np.zeros((0,), dtype=np.int8),
            mu_exact=np.zeros((0,), dtype=np.float32),
            collision_type=np.zeros((0,), dtype=np.uint8),
            collision_pts=np.zeros((0,), dtype=np.uint16),
            closed_width=np.zeros((0,), dtype=np.float16),
        )

    clipped = arr.copy()
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, max_width)
    translations = clipped[:, 13:16]

    nearest = closest_points(translations, scene_points, tree=scene_tree)
    local_obj_idx = seg_mask[nearest]

    if collision_scene_labels is None:
        n_table = len(collision_scene_points) - len(seg_mask)
        if n_table > 0:
            collision_scene_labels = np.concatenate(
                [seg_mask.astype(np.int32, copy=False), np.full(n_table, -1, dtype=np.int32)],
                axis=0,
            )
        else:
            collision_scene_labels = seg_mask.astype(np.int32, copy=False)

    bundles = (
        list(sdf_bundles)
        if sdf_bundles is not None
        else [extract_sdf_bundle(d) for d in dex_models]
    )

    mu_min = np.full((n,), -1.0, dtype=np.float32)
    mu_exact = np.full((n,), -1.0, dtype=np.float32)
    is_collision = np.zeros((n,), dtype=bool)
    is_empty = np.zeros((n,), dtype=bool)
    collision_type = np.zeros((n,), dtype=np.uint8)
    collision_pts = np.zeros((n,), dtype=np.uint16)
    closed_width = np.zeros((n,), dtype=np.float16)
    global_ids = np.asarray(object_ids, dtype=np.int8)
    assigned_obj = global_ids[local_obj_idx]

    for obj_i in range(len(model_trans_list)):
        idx_i = np.flatnonzero(local_obj_idx == obj_i)
        if len(idx_i) == 0:
            continue

        if model_bounds_list is not None:
            bounds = model_bounds_list[obj_i]
        else:
            m = model_trans_list[obj_i]
            bounds = (
                float(m[:, 0].min()),
                float(m[:, 0].max()),
                float(m[:, 1].min()),
                float(m[:, 1].max()),
                float(m[:, 2].min()),
                float(m[:, 2].max()),
            )

        obj_grasps = clipped[idx_i]
        col, emp, ctype, cpts = collision_detection_batch(
            obj_grasps,
            bounds,
            collision_scene_points,
            collision_scene_labels,
            obj_i,
            outlier=0.05,
            empty_thresh=10,
            device=device,
            scene_pts_gpu=scene_pts_gpu,
            scene_lbl_gpu=scene_lbl_gpu,
        )
        is_collision[idx_i] = col
        is_empty[idx_i] = emp
        collision_type[idx_i] = ctype
        collision_pts[idx_i] = cpts

        surv = ~(col | emp)
        if np.any(surv):
            surv_idx = idx_i[surv]
            m6, mex, cw, no_contacts = batch_force_closure_l1(
                obj_grasps[surv], pose_list[obj_i], bundles[obj_i]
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
        object_id=assigned_obj,
        mu_exact=mu_exact,
        collision_type=collision_type,
        collision_pts=collision_pts,
        closed_width=closed_width,
    )


def _load_scene_inputs(
    graspnet_root: Path,
    sdf_cache_dir: Path,
    candidates_dir: Path,
    camera: str,
    scene_id: int,
    detectors: tuple[str, ...],
):
    shard_split = "train" if scene_id < 100 else "test"
    sampled_models, dex_models, obj_ids = load_scene_assets(
        graspnet_root, camera, scene_id, sdf_cache_dir
    )
    sdf_bundles = [extract_sdf_bundle(d) for d in dex_models]
    shards: dict[str, SceneShard] = {}
    for det in detectors:
        cand_path = candidates_dir / det / camera / shard_split / f"scene_{scene_id:04d}.npz"
        shards[det] = load_scene_shard(cand_path)
    return shard_split, sampled_models, dex_models, sdf_bundles, obj_ids, shards


def _label_scene_core(
    *,
    graspnet_root: Path,
    labels_dir: Path,
    camera: str,
    scene_id: int,
    detectors: tuple[str, ...],
    shard_split: str,
    sampled_models: list[np.ndarray],
    dex_models: list[object],
    sdf_bundles: list[SdfNumbaBundle],
    obj_ids: list[int],
    shards: dict[str, SceneShard],
    evaluator: GraspNetEval,
    table: np.ndarray,
    device: str,
) -> tuple[int, dict[str, int]]:
    del graspnet_root
    use_gpu = device.startswith("cuda")
    torch_mod = None
    torch_dev = None
    if use_gpu:
        import torch

        torch_mod = torch
        torch_dev = torch.device(device)

    out_mu: dict[str, np.ndarray] = {}
    out_mu_ex: dict[str, np.ndarray] = {}
    out_col: dict[str, np.ndarray] = {}
    out_emp: dict[str, np.ndarray] = {}
    out_ctype: dict[str, np.ndarray] = {}
    out_cpts: dict[str, np.ndarray] = {}
    out_cw: dict[str, np.ndarray] = {}
    out_obj: dict[str, np.ndarray] = {}

    for det in detectors:
        m = shards[det].num_grasps
        out_mu[det] = np.full((m,), -1.0, dtype=np.float32)
        out_mu_ex[det] = np.full((m,), -1.0, dtype=np.float32)
        out_col[det] = np.zeros((m,), dtype=bool)
        out_emp[det] = np.zeros((m,), dtype=bool)
        out_ctype[det] = np.zeros((m,), dtype=np.uint8)
        out_cpts[det] = np.zeros((m,), dtype=np.uint16)
        out_cw[det] = np.zeros((m,), dtype=np.float16)
        out_obj[det] = np.full((m,), -1, dtype=np.int8)

    table_neg_labels = np.full(len(table), -1, dtype=np.int32)

    for ann_id in range(NUM_FRAMES_PER_SCENE):
        active_dets: list[tuple[str, slice, np.ndarray]] = []
        for det in detectors:
            sl = shards[det].frame_slice(ann_id)
            if sl.start < sl.stop:
                active_dets.append((det, sl, shards[det].grasps[sl]))
        if not active_dets:
            continue

        _, pose_list, camera_pose, align_mat = evaluator.get_model_poses(scene_id, ann_id)
        model_trans_list = [
            transform_points(model, pose)
            for model, pose in zip(sampled_models, pose_list, strict=True)
        ]
        model_bounds_list = [
            (
                float(m[:, 0].min()),
                float(m[:, 0].max()),
                float(m[:, 1].min()),
                float(m[:, 1].max()),
                float(m[:, 2].min()),
                float(m[:, 2].max()),
            )
            for m in model_trans_list
        ]
        seg_mask = np.concatenate(
            [np.full(len(pts), i, dtype=np.int32) for i, pts in enumerate(model_trans_list)],
            axis=0,
        )
        scene_points = np.concatenate(model_trans_list, axis=0)
        table_trans = transform_points(table, np.linalg.inv(np.matmul(align_mat, camera_pose)))
        collision_scene = np.concatenate([scene_points, table_trans], axis=0)
        collision_labels = np.concatenate([seg_mask, table_neg_labels], axis=0)
        scene_tree = cKDTree(scene_points) if len(scene_points) > 0 else None

        scene_pts_gpu = None
        scene_lbl_gpu = None
        if use_gpu and torch_mod is not None:
            scene_pts_gpu = torch_mod.as_tensor(
                collision_scene, dtype=torch_mod.float64, device=torch_dev
            )
            scene_lbl_gpu = torch_mod.as_tensor(
                collision_labels, dtype=torch_mod.int32, device=torch_dev
            )

        if len(active_dets) == 1:
            combined_grasps = active_dets[0][2]
        else:
            combined_grasps = np.concatenate([item[2] for item in active_dets], axis=0)

        frame_labels = label_frame_grasps(
            combined_grasps,
            model_trans_list=model_trans_list,
            dex_models=dex_models,
            pose_list=pose_list,
            object_ids=obj_ids,
            scene_points=scene_points,
            seg_mask=seg_mask,
            collision_scene_points=collision_scene,
            scene_tree=scene_tree,
            collision_scene_labels=collision_labels,
            sdf_bundles=sdf_bundles,
            model_bounds_list=model_bounds_list,
            device=torch_dev if use_gpu else None,
            scene_pts_gpu=scene_pts_gpu,
            scene_lbl_gpu=scene_lbl_gpu,
        )

        cursor = 0
        for det, sl, g_arr in active_dets:
            end = cursor + len(g_arr)
            out_mu[det][sl] = frame_labels.mu_min[cursor:end]
            out_mu_ex[det][sl] = frame_labels.mu_exact[cursor:end]
            out_col[det][sl] = frame_labels.collision[cursor:end]
            out_emp[det][sl] = frame_labels.empty[cursor:end]
            out_ctype[det][sl] = frame_labels.collision_type[cursor:end]
            out_cpts[det][sl] = frame_labels.collision_pts[cursor:end]
            out_cw[det][sl] = frame_labels.closed_width[cursor:end]
            out_obj[det][sl] = frame_labels.object_id[cursor:end]
            cursor = end

    counts: dict[str, int] = {}
    for det in detectors:
        label_shard = LabelShard(
            mu_min=out_mu[det],
            collision=out_col[det],
            empty=out_emp[det],
            object_id=out_obj[det],
            mu_exact=out_mu_ex[det],
            collision_type=out_ctype[det],
            collision_pts=out_cpts[det],
            closed_width=out_cw[det],
        )
        dst = labels_dir / det / camera / shard_split / f"scene_{scene_id:04d}.npz"
        save_label_shard(dst, label_shard)
        counts[det] = label_shard.num_grasps
    return scene_id, counts


def _label_scene_cpu_worker(
    job: tuple[Path, Path, Path, Path, str, int, tuple[str, ...]],
) -> tuple[int, dict[str, int]]:
    graspnet_root, sdf_cache_dir, candidates_dir, labels_dir, camera, scene_id, detectors = job
    shard_split, sampled_models, dex_models, sdf_bundles, obj_ids, shards = _load_scene_inputs(
        graspnet_root, sdf_cache_dir, candidates_dir, camera, scene_id, detectors
    )
    evaluator = GraspNetEval(root=str(graspnet_root), camera=camera, split=shard_split)
    table = create_table_points(
        1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=DEFAULT_VOXEL_SIZE
    )
    return _label_scene_core(
        graspnet_root=graspnet_root,
        labels_dir=labels_dir,
        camera=camera,
        scene_id=scene_id,
        detectors=detectors,
        shard_split=shard_split,
        sampled_models=sampled_models,
        dex_models=dex_models,
        sdf_bundles=sdf_bundles,
        obj_ids=obj_ids,
        shards=shards,
        evaluator=evaluator,
        table=table,
        device="cpu",
    )


def label_detectors(
    detectors: Sequence[str],
    camera: str,
    *,
    scenes: Sequence[int] | None = None,
    splits: Sequence[str] = ("train",),
    workers: int = 16,
    device: str = "auto",
    overwrite: bool = False,
    paths: AssetPaths | None = None,
) -> dict[str, dict[str, int]]:
    """Analytically label train and/or test scenes with L1 metadata for one or more detectors."""
    asset_paths = paths or load_paths()
    cam = normalize_camera(camera)
    if scenes is not None:
        scene_ids = sorted(set(int(s) for s in scenes))
    else:
        collected: list[int] = []
        for sp in splits:
            if sp not in SPLIT_SCENES:
                raise ValueError(f"Unknown split {sp!r}; expected one of {tuple(SPLIT_SCENES)}.")
            collected.extend(SPLIT_SCENES[sp])
        scene_ids = sorted(set(collected))

    if any(s < 0 or s >= 190 for s in scene_ids):
        raise ValueError("Scene IDs must lie in [0, 189].")

    sdf_cache_dir = asset_paths.dataset_sdf_cache_dir("graspnet1b")
    candidates_dir = asset_paths.dataset_candidates_dir("graspnet1b")
    labels_dir = asset_paths.dataset_labels_dir("graspnet1b")

    ensure_sdf_cache(asset_paths.graspnet_root, sdf_cache_dir, workers=min(workers, 8))

    jobs: list[tuple[Path, Path, Path, Path, str, int, tuple[str, ...]]] = []
    skipped = 0
    for scene_id in scene_ids:
        shard_split = "train" if scene_id < 100 else "test"
        pending: list[str] = []
        for det in detectors:
            cand = asset_paths.candidate_shard(det, cam, shard_split, scene_id)
            if not cand.is_file():
                raise FileNotFoundError(f"Missing candidate shard for labeling: {cand}")
            lbl = asset_paths.label_shard(det, cam, scene_id, split=shard_split)
            if not overwrite and lbl.is_file() and lbl.stat().st_size > 0:
                skipped += 1
                continue
            pending.append(det)
        if pending:
            jobs.append(
                (
                    asset_paths.graspnet_root,
                    sdf_cache_dir,
                    candidates_dir,
                    labels_dir,
                    cam,
                    scene_id,
                    tuple(pending),
                )
            )

    jobs.sort(key=lambda j: (0 if j[5] < 100 else 1, j[5] % 10, j[5] // 10))
    totals: dict[str, dict[str, int]] = {
        det: {"scenes_labeled": 0, "grasps_labeled": 0} for det in detectors
    }

    if not jobs:
        print(f"[label] all requested scenes already labeled (skipped={skipped})", flush=True)
        return totals

    resolved_dev = _resolve_device(device)
    t0 = time.monotonic()

    if resolved_dev.startswith("cuda"):
        warm_up(include_parallel=True)
        n_threads = max(1, min(int(workers), os.cpu_count() or 16))
        _set_numba_threads(n_threads)
        print(
            f"[label] starting {len(jobs)} scene jobs for {list(detectors)} ({cam}) "
            f"on {resolved_dev} + {n_threads} Numba threads (skipped={skipped})",
            flush=True,
        )
        evaluators: dict[str, GraspNetEval] = {}
        table = create_table_points(
            1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=DEFAULT_VOXEL_SIZE
        )

        def _prefetch(job_item):
            gr, sd, cd, _, c, sid, dets = job_item
            return _load_scene_inputs(gr, sd, cd, c, sid, dets)

        with ThreadPoolExecutor(max_workers=1) as prefetcher:
            next_fut = prefetcher.submit(_prefetch, jobs[0])
            for idx, job in enumerate(jobs, start=1):
                gr, _, _, ld, c, sid, dets = job
                shard_split, sampled_models, dex_models, sdf_bundles, obj_ids, shards = (
                    next_fut.result()
                )
                if idx < len(jobs):
                    next_fut = prefetcher.submit(_prefetch, jobs[idx])
                if shard_split not in evaluators:
                    evaluators[shard_split] = GraspNetEval(
                        root=str(gr), camera=c, split=shard_split
                    )

                scene_id, counts = _label_scene_core(
                    graspnet_root=gr,
                    labels_dir=ld,
                    camera=c,
                    scene_id=sid,
                    detectors=dets,
                    shard_split=shard_split,
                    sampled_models=sampled_models,
                    dex_models=dex_models,
                    sdf_bundles=sdf_bundles,
                    obj_ids=obj_ids,
                    shards=shards,
                    evaluator=evaluators[shard_split],
                    table=table,
                    device=resolved_dev,
                )
                for det, n in counts.items():
                    totals[det]["scenes_labeled"] += 1
                    totals[det]["grasps_labeled"] += n
                if idx == 1 or idx % 5 == 0 or idx == len(jobs):
                    elapsed = time.monotonic() - t0
                    rate = idx / max(elapsed, 1e-3)
                    eta = (len(jobs) - idx) / rate
                    tot_g = sum(v["grasps_labeled"] for v in totals.values())
                    print(
                        f"[label] {idx}/{len(jobs)} scene_{scene_id:04d} ({shard_split}) done "
                        f"({elapsed:.1f}s elapsed, {tot_g / max(elapsed, 1e-3):.0f} g/s, ETA {eta:.0f}s)",
                        flush=True,
                    )
        return totals

    n_workers = max(1, min(int(workers), len(jobs)))
    print(
        f"[label] starting {len(jobs)} scene jobs for {list(detectors)} ({cam}) "
        f"on CPU with {n_workers} workers (skipped={skipped})",
        flush=True,
    )
    if n_workers == 1:
        warm_up(include_parallel=True)
        _init_cpu_worker()
        for idx, job in enumerate(jobs, start=1):
            scene_id, counts = _label_scene_cpu_worker(job)
            for det, n in counts.items():
                totals[det]["scenes_labeled"] += 1
                totals[det]["grasps_labeled"] += n
            elapsed = time.monotonic() - t0
            print(
                f"[label] {idx}/{len(jobs)} scene_{scene_id:04d} done "
                f"({elapsed:.1f}s elapsed, {counts})",
                flush=True,
            )
    else:
        # Use `spawn` (never `fork`) so GNU OpenMP / Numba thread pools never deadlock or die with SIGTERM.
        with mp.get_context("spawn").Pool(
            processes=n_workers, initializer=_init_cpu_worker
        ) as pool:
            for idx, (scene_id, counts) in enumerate(
                pool.imap_unordered(_label_scene_cpu_worker, jobs), start=1
            ):
                for det, n in counts.items():
                    totals[det]["scenes_labeled"] += 1
                    totals[det]["grasps_labeled"] += n
                if idx % 5 == 0 or idx == len(jobs):
                    elapsed = time.monotonic() - t0
                    rate = idx / max(elapsed, 1e-3)
                    eta = (len(jobs) - idx) / rate
                    print(
                        f"[label] {idx}/{len(jobs)} scene_{scene_id:04d} done "
                        f"({elapsed:.1f}s elapsed, ETA {eta:.0f}s)",
                        flush=True,
                    )

    return totals
