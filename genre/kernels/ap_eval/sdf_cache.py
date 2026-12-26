"""Lightweight per-object SDF + 0.008m voxel-sampled point cache for all 88 GraspNet objects."""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import open3d as o3d
from graspnetAPI.utils.eval_utils import get_scene_name, load_dexnet_model, voxel_sample_points
from graspnetAPI.utils.xmlhandler import xmlReader

NUM_GRASPNET_OBJECTS = 88
DEFAULT_VOXEL_SIZE = 0.008


def scene_object_ids(
    graspnet_root: str | Path, camera: str, scene_id: int, ann_id: int = 0
) -> list[int]:
    """Read the ordered global object IDs present in a GraspNet scene."""
    annotation = (
        Path(graspnet_root)
        / "scenes"
        / get_scene_name(scene_id)
        / camera
        / "annotations"
        / f"{ann_id:04d}.xml"
    )
    return [int(pose[0]) for pose in xmlReader(str(annotation)).getposevectorlist()]


def _build_single_object(args: tuple[Path, Path, int, float]) -> int:
    graspnet_root, cache_dir, obj_id, voxel_size = args
    entry = cache_dir / f"{obj_id:03d}.pkl"
    if entry.is_file() and entry.stat().st_size > 0:
        return obj_id

    tag = f"{obj_id:03d}"
    mesh_path = graspnet_root / "models" / tag / "nontextured.ply"
    dex_pkl = graspnet_root / "dex_models" / f"{tag}.pkl"

    if dex_pkl.is_file():
        with dex_pkl.open("rb") as fh:
            dex = pickle.load(fh)
    else:
        dex = load_dexnet_model(str(graspnet_root / "models" / tag / "textured"))

    # Keep only the fields actually read by Dex-Net's force-closure path
    # (signed distance grid, grid transforms, and preselected surface indices).
    dex.mesh_ = None
    dex.convex_pieces_ = None
    dex.sdf.gradients_ = None
    dex.sdf.surface_points_ = None
    dex.sdf.surface_points_w_ = None
    dex.sdf.surface_vals_ = None

    points = np.asarray(o3d.io.read_point_cloud(str(mesh_path)).points)
    sampled = voxel_sample_points(points, voxel_size)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = entry.with_name(f".{entry.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            pickle.dump((sampled, dex), fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, entry)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return obj_id


def ensure_sdf_cache(
    graspnet_root: str | Path,
    cache_dir: str | Path,
    object_ids: Iterable[int] | None = None,
    *,
    voxel_size: float = DEFAULT_VOXEL_SIZE,
    workers: int = 8,
) -> Path:
    """Build any missing `<cache_dir>/XXX.pkl` entries (defaults to all 88 objects)."""
    root = Path(graspnet_root)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    ids = sorted(set(range(NUM_GRASPNET_OBJECTS) if object_ids is None else object_ids))
    missing = [
        obj_id
        for obj_id in ids
        if not (
            (cache / f"{obj_id:03d}.pkl").is_file()
            and (cache / f"{obj_id:03d}.pkl").stat().st_size > 0
        )
    ]
    if not missing:
        return cache

    tasks = [(root, cache, obj_id, voxel_size) for obj_id in missing]
    if workers > 1 and len(tasks) > 1:
        with mp.get_context("spawn").Pool(processes=min(workers, len(tasks))) as pool:
            for idx, _ in enumerate(pool.imap_unordered(_build_single_object, tasks), start=1):
                if idx % 16 == 0 or idx == len(tasks):
                    print(f"[sdf_cache] prepared {idx}/{len(tasks)} missing objects", flush=True)
    else:
        for idx, task in enumerate(tasks, start=1):
            _build_single_object(task)
            if idx % 16 == 0 or idx == len(tasks):
                print(f"[sdf_cache] prepared {idx}/{len(tasks)} missing objects", flush=True)
    return cache


def load_object_asset(
    graspnet_root: str | Path,
    cache_dir: str | Path,
    obj_id: int,
    *,
    voxel_size: float = DEFAULT_VOXEL_SIZE,
) -> tuple[np.ndarray, object]:
    """Load `(sampled_points, dex_model)` for one object, generating cache on demand."""
    cache = Path(cache_dir)
    entry = cache / f"{obj_id:03d}.pkl"
    if not (entry.is_file() and entry.stat().st_size > 0):
        _build_single_object((Path(graspnet_root), cache, obj_id, voxel_size))
    with entry.open("rb") as fh:
        sampled, dex = pickle.load(fh)
    return sampled, dex


def load_scene_assets(
    graspnet_root: str | Path,
    camera: str,
    scene_id: int,
    cache_dir: str | Path,
    *,
    voxel_size: float = DEFAULT_VOXEL_SIZE,
) -> tuple[list[np.ndarray], list[object], list[int]]:
    """Load `(sampled_models, dex_models, object_ids)` for all objects in `scene_id`."""
    obj_ids = scene_object_ids(graspnet_root, camera, scene_id, ann_id=0)
    sampled_models: list[np.ndarray] = []
    dex_models: list[object] = []
    for obj_id in obj_ids:
        sampled, dex = load_object_asset(graspnet_root, cache_dir, obj_id, voxel_size=voxel_size)
        sampled_models.append(sampled)
        dex_models.append(dex)
    return sampled_models, dex_models, obj_ids
