"""Physical Oracle score builder and evaluator for GraspNet-1B and GraspClutter6D."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.registry import get_dataset
from genre.core.types import LabelShard, SceneShard, load_label_shard, load_scene_shard
from genre.engine.fusion import winsorized_zscore_1d
from genre.engine.inferencer import save_score_shard


def oracle_frame_order(
    raw_scores: np.ndarray,
    mu_min: np.ndarray,
    collision: np.ndarray,
    empty: np.ndarray,
    *,
    mu_exact: np.ndarray | None = None,
    mode: str = "mu_min",
) -> np.ndarray:
    """Compute exact ground-truth Physical Oracle permutation indices for one frame."""
    mode_key = mode.strip().lower()
    if mode_key not in ("mu_min", "mu_exact"):
        raise ValueError(f"Unknown oracle mode {mode!r}; expected 'mu_min' or 'mu_exact'.")
    if mode_key == "mu_exact" and mu_exact is None:
        raise ValueError("mode='mu_exact' requested but LabelShard has no mu_exact.")

    n = len(raw_scores)
    if n <= 1:
        return np.arange(n, dtype=np.int64)

    mu_m = np.asarray(mu_min, dtype=np.float64)
    raw = np.asarray(raw_scores, dtype=np.float64)
    coll = np.asarray(collision, dtype=bool)
    emp = np.asarray(empty, dtype=bool)
    valid = np.isfinite(mu_m) & (mu_m > 0.0) & (~coll) & (~emp)
    mu_key = np.where(valid, np.round(mu_m, 4), np.inf)
    idx = np.arange(n, dtype=np.int64)

    if mode_key == "mu_min":
        return np.lexsort((idx, -raw, mu_key, ~valid))
    assert mu_exact is not None
    me = np.asarray(mu_exact, dtype=np.float64)
    valid_ex = valid & np.isfinite(me) & (me >= 0.0)
    ex_key = np.where(valid_ex, me, np.inf)
    return np.lexsort((idx, -raw, ex_key, mu_key, ~valid))


def build_oracle_scores_for_scene(
    shard: SceneShard,
    labels: LabelShard,
    *,
    mode: str = "mu_min",
    verify_winsor: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build frame-wise Oracle rank scores aligned 1:1 with `shard` and `labels`."""
    m = shard.num_grasps
    if labels.num_grasps != m:
        raise ValueError(f"Candidate/label grasp count mismatch: {m} != {labels.num_grasps}")

    scores = np.empty((m,), dtype=np.float32)
    offsets = shard.offsets.astype(np.int32, copy=True)
    valid_scene = (
        np.isfinite(labels.mu_min)
        & (labels.mu_min > 0.0)
        & (~np.asarray(labels.collision, dtype=bool))
        & (~np.asarray(labels.empty, dtype=bool))
    )
    total_frames = 0
    max_frame_n = 0
    for fid in range(shard.num_frames):
        st = int(offsets[fid])
        ed = int(offsets[fid + 1])
        n = ed - st
        if n <= 0:
            continue
        total_frames += 1
        max_frame_n = max(max_frame_n, n)
        me_f = None if labels.mu_exact is None else labels.mu_exact[st:ed]
        order = oracle_frame_order(
            shard.grasps[st:ed, 0],
            labels.mu_min[st:ed],
            labels.collision[st:ed],
            labels.empty[st:ed],
            mu_exact=me_f,
            mode=mode,
        )
        rank_scores = np.empty((n,), dtype=np.float32)
        rank_scores[order] = np.arange(n, 0, -1, dtype=np.float32)
        if verify_winsor and n > 1:
            z_order = np.argsort(-winsorized_zscore_1d(rank_scores), kind="stable")
            if not np.array_equal(z_order, order):
                raise AssertionError(
                    f"winsorized_zscore_1d altered Oracle order on frame {fid} (n={n})."
                )
        scores[st:ed] = rank_scores

    stats = {
        "grasps": m,
        "valid": int(valid_scene.sum()),
        "frames": total_frames,
        "max_frame_n": max_frame_n,
    }
    return scores, offsets, stats


def build_graspnet_oracle_scores(
    detectors: Sequence[str],
    camera: str,
    output_root: str | Path,
    *,
    mode: str = "mu_min",
    scenes: Sequence[int] | None = None,
    verify_winsor: bool = True,
    paths: AssetPaths | None = None,
) -> dict[str, dict[str, int]]:
    """Build atomic GraspNet-1B Oracle `.npz` score shards from L1 label shards."""
    asset_paths = paths or load_paths()
    cam = normalize_camera(camera)
    backend = get_dataset("graspnet1b", paths=asset_paths)
    scene_ids = list(backend.scene_ids("test") if scenes is None else scenes)
    shard_split = "train" if (scene_ids and all(s < 100 for s in scene_ids)) else "test"

    summary: dict[str, dict[str, int]] = {}
    for det_raw in detectors:
        det = det_raw.strip().lower()
        out_dir = Path(output_root) / det / cam / shard_split
        totals = {"grasps": 0, "valid": 0, "frames": 0, "max_frame_n": 0}
        for sid in scene_ids:
            s_split = "train" if sid < 100 else "test"
            c_path = asset_paths.candidate_shard(det, cam, s_split, sid, dataset="graspnet1b")
            l_path = asset_paths.label_shard(det, cam, sid, split=s_split, dataset="graspnet1b")
            shard = load_scene_shard(c_path)
            labels = load_label_shard(l_path)
            scores, offsets, stats = build_oracle_scores_for_scene(
                shard, labels, mode=mode, verify_winsor=verify_winsor
            )
            save_score_shard(out_dir / f"scene_{sid:04d}.npz", scores, offsets)
            totals["grasps"] += stats["grasps"]
            totals["valid"] += stats["valid"]
            totals["frames"] += stats["frames"]
            totals["max_frame_n"] = max(totals["max_frame_n"], stats["max_frame_n"])
        summary[det] = totals
    return summary


def _evaluate_gc6d_oracle(
    detectors: Sequence[str],
    camera: str,
    *,
    scenes: Sequence[int] | None,
    workers: int,
    paths: AssetPaths,
) -> dict[str, Any]:
    from genre.datasets.graspclutter6d import GC6D_SCENE_ENV_MAP
    from genre.kernels.ap_eval import gc6d as gc6d_eval

    backend = get_dataset("graspclutter6d", paths=paths)
    cam = normalize_camera(camera)
    target_scenes = list(backend.scene_ids("test") if scenes is None else scenes)
    cand_root = paths.dataset_candidates_dir("graspclutter6d")
    out: dict[str, Any] = {}
    for det_raw in detectors:
        det = det_raw.strip().lower()
        cand_dir = cand_root / det / cam / "test"
        raw_curves = gc6d_eval.evaluate_gc6d_suite(
            gc6d_root=paths.graspclutter6d_root,
            sdf_cache_dir=paths.dataset_sdf_cache_dir("graspclutter6d"),
            camera=cam,
            scene_ids=target_scenes,
            cand_dir=cand_dir,
            scores_root_by_est={},
            alphas=[0.0],
            compute_oracle=True,
            workers=workers,
        )
        summary = gc6d_eval.summarize_gc6d_results(
            raw_curves, target_scenes, env_map=GC6D_SCENE_ENV_MAP
        )
        oracle_entry = summary["oracle"]
        init_entry = summary.get("initial")
        out[det] = {
            "dataset": "graspclutter6d",
            "detector": det,
            "camera": cam,
            "oracle_ap": oracle_entry["ap_all"],
            "oracle_table": oracle_entry["ap_table"],
            "oracle_bin": oracle_entry["ap_bin"],
            "oracle_shelf": oracle_entry["ap_shelf"],
            "raw_ap": None if init_entry is None else init_entry["ap_all"],
            "per_scene": oracle_entry["per_scene"],
        }
    return out


def evaluate_oracle(
    dataset: str,
    detectors: Sequence[str],
    camera: str,
    *,
    output_root: str | Path | None = None,
    mode: str = "mu_min",
    scenes: Sequence[int] | None = None,
    workers: int = 4,
    paths: AssetPaths | None = None,
) -> dict[str, Any]:
    """Compute official Physical Oracle AP for `graspnet1b` or `graspclutter6d`."""
    asset_paths = paths or load_paths()
    ds_name = dataset.strip().lower()
    cam = normalize_camera(camera)

    if ds_name == "graspclutter6d":
        if mode.strip().lower() != "mu_min":
            raise ValueError(
                f"GraspClutter6D oracle evaluation supports only mode='mu_min', got {mode!r}."
            )
        return _evaluate_gc6d_oracle(
            detectors, cam, scenes=scenes, workers=workers, paths=asset_paths
        )
    if ds_name != "graspnet1b":
        raise ValueError(f"Unsupported dataset {dataset!r} for oracle evaluation.")

    backend = get_dataset("graspnet1b", paths=asset_paths)
    target_scenes = list(backend.scene_ids("test") if scenes is None else scenes)
    shard_split = "train" if (target_scenes and all(s < 100 for s in target_scenes)) else "test"

    def _run(root: Path) -> dict[str, Any]:
        build_graspnet_oracle_scores(
            detectors, cam, root, mode=mode, scenes=target_scenes, paths=asset_paths
        )
        out: dict[str, Any] = {}
        for det_raw in detectors:
            det = det_raw.strip().lower()
            s_dir = root / det / cam / shard_split
            res = backend.evaluate_scores(
                detector=det,
                camera=cam,
                scores_dir=s_dir,
                alphas=[1.0],
                scenes=target_scenes,
                workers=workers,
            )
            curve = res["curves"]["1.0"]
            out[det] = {
                "dataset": "graspnet1b",
                "detector": det,
                "camera": cam,
                "oracle_ap": curve["all"],
                "oracle_seen": curve["seen"],
                "oracle_similar": curve["similar"],
                "oracle_novel": curve["novel"],
                "per_scene": curve["per_scene"],
            }
        return out

    if output_root is not None:
        return _run(Path(output_root))
    with tempfile.TemporaryDirectory(prefix="genre_oracle_") as tmp_dir:
        return _run(Path(tmp_dir))
