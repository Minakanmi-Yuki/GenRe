"""Fast multi-process GraspNet-1B AP evaluator reading compact SceneShard .npz files."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from graspnetAPI import GraspNetEval
from graspnetAPI.grasp import GraspGroup
from graspnetAPI.utils.config import get_config
from graspnetAPI.utils.eval_utils import create_table_points, transform_points

from genre.core.paths import (
    GRASPNET1B_SPLIT_SCENES as SPLIT_SCENES,
    AssetPaths,
    format_alpha_key,
    load_paths,
    normalize_camera,
)
from genre.core.types import SceneShard, load_scene_shard

from ._fusion import load_and_validate_scores, rerank_scene_shard
from .fast_kernel import FRICTION_COEFS, eval_grasp_fast, warm_up
from .sdf_cache import DEFAULT_VOXEL_SIZE, ensure_sdf_cache, load_scene_assets

NUM_FRAMES_PER_SCENE = 256
TOP_K = 50
ANN_SHAPE = (TOP_K, len(FRICTION_COEFS))
SCENE_SHAPE = (NUM_FRAMES_PER_SCENE, TOP_K, len(FRICTION_COEFS))


@dataclass
class EvalResult:
    detector: str
    camera: str
    scenes: list[int]
    per_scene_ap: dict[int, float]
    ap_all: float
    ap_seen: float | None = None
    ap_similar: float | None = None
    ap_novel: float | None = None
    ap_04: float | None = None
    ap_08: float | None = None
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "detector": self.detector,
            "camera": self.camera,
            "num_scenes": len(self.scenes),
            "ap_seen": self.ap_seen,
            "ap_similar": self.ap_similar,
            "ap_novel": self.ap_novel,
            "ap_all": self.ap_all,
            "ap_04": self.ap_04,
            "ap_08": self.ap_08,
            "per_scene_ap": {f"{k:04d}": v for k, v in sorted(self.per_scene_ap.items())},
            **self.extra,
        }


def _init_worker() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    try:
        import numba

        numba.set_num_threads(1)
    except Exception:
        pass


def evaluate_frame_grasps(
    evaluator: GraspNetEval,
    scene_id: int,
    ann_id: int,
    grasps: np.ndarray,
    model_sampled_list: list[np.ndarray],
    dex_models: list[object],
    table: np.ndarray,
    config: dict,
    *,
    max_width: float = 0.1,
    top_k: int = TOP_K,
) -> np.ndarray:
    """Evaluate one frame's (N, 17) grasps under the exact official GraspNet AP protocol."""
    if len(grasps) == 0:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32)

    _, pose_list, camera_pose, align_mat = evaluator.get_model_poses(scene_id, ann_id)
    table_trans = transform_points(table, np.linalg.inv(np.matmul(align_mat, camera_pose)))

    gg_array = np.asarray(grasps, dtype=np.float64).copy()
    gg_array[gg_array[:, 1] < 0, 1] = 0.0
    gg_array[gg_array[:, 1] > max_width, 1] = max_width
    grasp_group = GraspGroup(gg_array)

    grasp_list, score_list, _ = eval_grasp_fast(
        grasp_group,
        model_sampled_list,
        dex_models,
        pose_list,
        config,
        table=table_trans,
        voxel_size=DEFAULT_VOXEL_SIZE,
        TOP_K=top_k,
    )

    grasp_list = [x for x in grasp_list if len(x) != 0]
    score_list = [x for x in score_list if len(x) != 0]
    if not grasp_list:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32)

    all_grasps = np.concatenate(grasp_list, axis=0)
    all_scores = np.concatenate(score_list, axis=0)
    order = np.argsort(-all_grasps[:, 0])
    all_scores = all_scores[order]

    acc = np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32)
    valid = all_scores > 0
    limit = min(top_k, len(all_scores))
    denom = np.arange(1, limit + 1, dtype=np.float32)
    for fric_idx, fric in enumerate(FRICTION_COEFS):
        pos = ((all_scores <= fric) & valid).astype(np.int32)
        cumsum = np.cumsum(pos)
        if limit:
            acc[:limit, fric_idx] = cumsum[:limit] / denom
        if limit < top_k:
            total = int(cumsum[-1]) if cumsum.size else 0
            for k in range(limit, top_k):
                acc[k, fric_idx] = total / float(k + 1)
    return acc


def evaluate_scene_shard(
    shard: SceneShard,
    scene_id: int,
    *,
    graspnet_root: str | Path,
    sdf_cache_dir: str | Path,
    camera: str = "realsense",
    max_width: float = 0.1,
    frames: Sequence[int] | None = None,
) -> np.ndarray:
    """Evaluate all 256 frames (or a subset) of a SceneShard, returning (F, 50, 6)."""
    cam = normalize_camera(camera)
    split = "train" if scene_id < 100 else "test"
    evaluator = GraspNetEval(root=str(graspnet_root), camera=cam, split=split)
    config = get_config()
    table = create_table_points(
        1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=DEFAULT_VOXEL_SIZE
    )
    sampled_models, dex_models, _ = load_scene_assets(graspnet_root, cam, scene_id, sdf_cache_dir)

    frame_ids = list(range(NUM_FRAMES_PER_SCENE) if frames is None else frames)
    out = np.zeros((len(frame_ids), TOP_K, len(FRICTION_COEFS)), dtype=np.float32)
    for idx, ann_id in enumerate(frame_ids):
        out[idx] = evaluate_frame_grasps(
            evaluator,
            scene_id,
            ann_id,
            shard.frame(ann_id),
            sampled_models,
            dex_models,
            table,
            config,
            max_width=max_width,
        )
    return out


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def _eval_scene_worker(
    job: tuple[Path, Path, Path, Path | None, Path | None, float, str, int, bool],
) -> tuple[int, np.ndarray]:
    (
        graspnet_root,
        sdf_cache_dir,
        shard_path,
        score_path,
        cache_npy,
        alpha,
        camera,
        scene_id,
        overwrite,
    ) = job

    if (
        not overwrite
        and cache_npy is not None
        and cache_npy.is_file()
        and cache_npy.stat().st_size > 0
    ):
        arr = np.load(cache_npy, allow_pickle=False)
        if tuple(arr.shape) == SCENE_SHAPE:
            return scene_id, arr.astype(np.float32, copy=False)

    shard = load_scene_shard(shard_path)
    if score_path is not None:
        pred = load_and_validate_scores(score_path, shard.offsets, shard.num_grasps)
        shard = rerank_scene_shard(shard, pred, alpha=alpha)

    scene_acc = evaluate_scene_shard(
        shard,
        scene_id,
        graspnet_root=graspnet_root,
        sdf_cache_dir=sdf_cache_dir,
        camera=camera,
    )
    if cache_npy is not None:
        _atomic_save_npy(cache_npy, scene_acc)
    return scene_id, scene_acc


def _validate_or_write_resume_signature(
    cache_root: Path,
    signature: dict[str, object],
    *,
    overwrite: bool,
) -> None:
    """Guard `resume_dir` against stale results from a different scorer, camera, or alpha."""
    sig_path = cache_root / ".eval_signature.json"
    if sig_path.is_file():
        existing = json.loads(sig_path.read_text(encoding="utf-8"))
        if existing != signature and not overwrite:
            raise ValueError(
                f"Resume cache {cache_root} signature mismatch: cached={existing} vs "
                f"requested={signature}. Pass overwrite=True or use a separate resume_dir."
            )
    cache_root.mkdir(parents=True, exist_ok=True)
    if overwrite or not sig_path.is_file():
        sig_path.write_text(
            json.dumps(signature, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )


def evaluate_detector(
    detector: str,
    camera: str,
    *,
    split: str = "test",
    scenes: Sequence[int] | None = None,
    workers: int = 16,
    scores_dir: str | Path | None = None,
    alpha: float = 0.9,
    resume_dir: str | Path | None = None,
    overwrite: bool = False,
    paths: AssetPaths | None = None,
) -> EvalResult:
    """Evaluate a detector on GraspNet test (or custom) scenes with optional resume."""
    asset_paths = paths or load_paths()
    cam = normalize_camera(camera)
    scene_ids = list(SPLIT_SCENES[split] if scenes is None else scenes)
    sdf_cache_dir = asset_paths.dataset_sdf_cache_dir("graspnet1b")

    ensure_sdf_cache(asset_paths.graspnet_root, sdf_cache_dir, workers=min(workers, 8))

    cache_root = Path(resume_dir) if resume_dir is not None else None
    scores_root = Path(scores_dir) if scores_dir is not None else None
    if cache_root is not None:
        signature: dict[str, object] = {
            "detector": detector,
            "camera": cam,
            "alpha": format_alpha_key(alpha),
            "scores_dir": None if scores_root is None else str(scores_root.resolve()),
        }
        _validate_or_write_resume_signature(cache_root, signature, overwrite=overwrite)

    jobs = []
    cached_results: dict[int, np.ndarray] = {}
    for sid in scene_ids:
        shard_split = "train" if sid < 100 else "test"
        shard_path = asset_paths.candidate_shard(detector, cam, shard_split, sid)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing candidate shard: {shard_path}")
        score_path = (scores_root / f"scene_{sid:04d}.npz") if scores_root is not None else None
        cache_npy = (cache_root / f"scene_{sid:04d}.npy") if cache_root is not None else None
        if (
            cache_npy is not None
            and not overwrite
            and cache_npy.is_file()
            and cache_npy.stat().st_size > 0
        ):
            arr = np.load(cache_npy, allow_pickle=False)
            if tuple(arr.shape) == SCENE_SHAPE:
                cached_results[sid] = arr.astype(np.float32, copy=False)
                continue
        jobs.append(
            (
                asset_paths.graspnet_root,
                sdf_cache_dir,
                shard_path,
                score_path,
                cache_npy,
                float(alpha),
                cam,
                sid,
                bool(overwrite),
            )
        )

    results: dict[int, np.ndarray] = dict(cached_results)
    if jobs:
        t0 = time.monotonic()
        warm_up(include_parallel=False)
        n_workers = max(1, min(int(workers), len(jobs)))
        print(
            f"[eval] {detector}/{cam}: evaluating {len(jobs)} scenes "
            f"(cached={len(cached_results)}, workers={n_workers})",
            flush=True,
        )
        if n_workers == 1:
            _init_worker()
            for idx, job in enumerate(jobs, start=1):
                sid, acc = _eval_scene_worker(job)
                results[sid] = acc
                print(
                    f"[eval] {idx}/{len(jobs)} scene_{sid:04d} "
                    f"AP={100.0 * float(np.mean(acc)):.2f}",
                    flush=True,
                )
        else:
            with mp.get_context("fork").Pool(processes=n_workers, initializer=_init_worker) as pool:
                for idx, (sid, acc) in enumerate(
                    pool.imap_unordered(_eval_scene_worker, jobs), start=1
                ):
                    results[sid] = acc
                    if idx % 10 == 0 or idx == len(jobs):
                        elapsed = time.monotonic() - t0
                        print(
                            f"[eval] {idx}/{len(jobs)} scene_{sid:04d} "
                            f"AP={100.0 * float(np.mean(acc)):.2f} ({elapsed:.1f}s)",
                            flush=True,
                        )

    ordered = [results[sid] for sid in scene_ids]
    stacked = np.stack(ordered, axis=0)  # (S, 256, 50, 6)
    per_scene = {sid: round(100.0 * float(np.mean(results[sid])), 4) for sid in scene_ids}

    def split_mean(target_ids: list[int]) -> float | None:
        present = [results[s] for s in target_ids if s in results]
        if len(present) != len(target_ids):
            return None
        return round(100.0 * float(np.mean(np.stack(present, axis=0))), 4)

    return EvalResult(
        detector=detector,
        camera=cam,
        scenes=scene_ids,
        per_scene_ap=per_scene,
        ap_all=round(100.0 * float(np.mean(stacked)), 4),
        ap_seen=split_mean(SPLIT_SCENES["test_seen"]),
        ap_similar=split_mean(SPLIT_SCENES["test_similar"]),
        ap_novel=split_mean(SPLIT_SCENES["test_novel"]),
        ap_04=round(100.0 * float(np.mean(stacked[..., 1])), 4),
        ap_08=round(100.0 * float(np.mean(stacked[..., 3])), 4),
    )
