"""Training-only CAD Amodal complete-surface distillation for Full GE-HGN.

The teacher lives strictly outside the student `nn.Module` subtree (instantiated
solely by `ScorerTrainer` via `GEHGNScorer.build_privileged_objective()`), ensuring
zero inference overhead and identical student `state_dict` keys.

Strict train/test isolation:
  Every cache reader, builder, and distillation forward pass hard-asserts
  training-split membership (`0 <= scene_id < 100` for GraspNet-1B, or the
  413 official `train` scenes for GraspClutter6D). Uses file existence, byte
  sizes, array shapes/dtypes, and `(scene_id, camera, version)` metadata
  exclusively (no cryptographic hashes).
"""

from __future__ import annotations

import json
import operator
import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import normalize_camera
from genre.core.types import atomic_savez
from genre.engine.losses import SupervisionTargets, _pointwise_balanced_mean
from genre.kernels.crops import crop_gtg2_dual_boxes_batch
from genre.kernels.gehgn import fused_detector_balanced_means_batch, resolve_teacher_chunk_size
from genre.models._gehgn_geom import _compute_centered_t_norm
from genre.models.gehgn import GEHGNGeomConfig, GEHGNIntraEncoder

__all__ = [
    "AmodalDatasetAdapter",
    "AMODAL_ADAPTERS",
    "register_amodal_adapter",
    "get_amodal_adapter",
    "default_amodal_cache_subdir",
    "assert_train_scene_only",
    "detector_balanced_mean",
    "build_amodal_oracle_scene",
    "AmodalOracleCache",
    "AmodalCadDistillation",
]


@dataclass(frozen=True)
class AmodalDatasetAdapter:
    """Extensible per-dataset CAD oracle cache adapter."""

    dataset: str
    cache_subdir: str
    build_scene: Callable[[Path, Path, str, int], Path]
    has_cad_assets: Callable[[Path], bool]
    cad_hint: str


AMODAL_ADAPTERS: dict[str, AmodalDatasetAdapter] = {}


def register_amodal_adapter(adapter: AmodalDatasetAdapter) -> AmodalDatasetAdapter:
    """Register a CAD amodal oracle builder adapter under `adapter.dataset`."""
    key = adapter.dataset.strip().lower()
    if not key:
        raise ValueError("AmodalDatasetAdapter.dataset must be non-empty.")
    AMODAL_ADAPTERS[key] = adapter
    return adapter


def get_amodal_adapter(dataset: str) -> AmodalDatasetAdapter:
    """Look up the registered `AmodalDatasetAdapter` for `dataset`."""
    key = dataset.strip().lower()
    if key not in AMODAL_ADAPTERS:
        raise ValueError(
            f"Unsupported dataset {dataset!r} for CAD amodal oracle building. "
            f"Registered: {sorted(AMODAL_ADAPTERS)}"
        )
    return AMODAL_ADAPTERS[key]


def default_amodal_cache_subdir(dataset: str) -> str:
    """Return the default teacher cache subdirectory name under `teachers/` for `dataset`."""
    key = dataset.strip().lower()
    adapter = AMODAL_ADAPTERS.get(key)
    return adapter.cache_subdir if adapter is not None else f"amodal_oracle_{key}"


_MAX_DET_BUCKETS = 64
_AMODAL_VOXEL_M = 0.005
_AMODAL_VERSION = 1
_GC6D_AMODAL_SIGNATURE_TAG = "graspclutter6d_c2w_v3"
_DISTILL_DEFAULTS: dict[str, Any] = {
    "width": 104,
    "head_hidden": 112,
    "num_layers": 3,
    "gripper_height": 0.03,
    "bound_size": 0.03,
    "max_inner": 70,
    "max_outer": 70,
    "voxel_size": _AMODAL_VOXEL_M,
    "teacher_weight": 1.0,
    "jaw_weight": 0.2,
    "phys_weight": 0.1,
    "max_group_weight_ratio": 10.0,
    "teacher_batch_size": 256,
    "use_fused_kernels": True,
}


@lru_cache(maxsize=1)
def _gc6d_train_scene_set() -> frozenset[int]:
    from genre.datasets.graspclutter6d import GC6D_ENV_SPLITS

    return frozenset(int(s) for s in GC6D_ENV_SPLITS["train"])


def _resolve_gc6d_models_dir(ds_root: Path) -> Path | None:
    for sub in ("models_m", "models"):
        cand = ds_root / sub
        if cand.is_dir():
            return cand
    return None


def assert_train_scene_only(
    scene_id: int,
    *,
    dataset: str = "graspnet1b",
    context: str = "privileged teacher cache",
) -> int:
    """Hard train/test isolation guard for privileged teachers across registered datasets."""
    sid = operator.index(scene_id)
    ds = dataset.strip().lower()
    if ds == "graspnet1b":
        if not (0 <= sid < 100):
            raise ValueError(
                f"Train/test isolation violation in {context}: "
                f"privileged supervision is restricted to scenes [0, 100), got scene_id={sid}."
            )
        return sid
    if ds == "graspclutter6d":
        if sid not in _gc6d_train_scene_set():
            raise ValueError(
                f"Train/test isolation violation in {context}: "
                "privileged supervision for graspclutter6d is restricted to the 413 official "
                f"train scenes, got scene_id={sid}."
            )
        return sid
    from genre.core.registry import DATASET_REGISTRY, _ensure_builtin_datasets_loaded, get_dataset

    _ensure_builtin_datasets_loaded()
    if ds not in DATASET_REGISTRY:
        raise ValueError(f"Unsupported dataset {dataset!r} for privileged teacher cache.")
    allowed = {int(s) for s in get_dataset(ds).scene_ids("train")}
    if sid not in allowed:
        raise ValueError(
            f"Train/test isolation violation in {context}: "
            f"privileged supervision for {ds} is restricted to its train split, got scene_id={sid}."
        )
    return sid


def detector_balanced_mean(
    errors: Tensor,
    detector_id: Tensor | None,
    *,
    valid_mask: Tensor | None = None,
    max_det_buckets: int = _MAX_DET_BUCKETS,
) -> Tensor:
    """Zero-sync equal-weight mean across active source detectors with optional boolean mask."""
    flat_e = errors.float().reshape(-1)
    if flat_e.numel() == 0:
        return flat_e.sum() * 0.0
    if flat_e.is_cuda:
        return fused_detector_balanced_means_batch(
            flat_e,
            None,
            detector_id,
            1,
            valid_mask=valid_mask,
            max_det_buckets=max_det_buckets,
        )[0]
    if valid_mask is not None:
        vm = valid_mask.bool().reshape(-1)
        valid_f = vm.to(dtype=flat_e.dtype)
        masked_e = torch.where(vm, flat_e, flat_e.new_zeros(()))
    else:
        valid_f = torch.ones_like(flat_e)
        masked_e = flat_e
    if detector_id is None:
        denom = valid_f.sum()
        return torch.where(denom > 0.0, masked_e.sum() / denom.clamp_min(1.0), flat_e.sum() * 0.0)
    b_max = max(1, int(max_det_buckets))
    d_safe = detector_id.long().reshape(-1).clamp(0, b_max - 1)
    det_counts = flat_e.new_zeros((b_max,)).scatter_add(0, d_safe, valid_f)
    det_sums = flat_e.new_zeros((b_max,)).scatter_add(0, d_safe, masked_e)
    det_present = det_counts > 0.0
    det_means = torch.where(det_present, det_sums / det_counts.clamp_min(1.0), flat_e.new_zeros(()))
    n_dets = det_present.to(dtype=flat_e.dtype).sum()
    return torch.where(n_dets > 0.0, det_means.sum() / n_dets.clamp_min(1.0), flat_e.sum() * 0.0)


def _transform_np(xyz: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return (xyz @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


def _voxel_stats_np(
    xyz: np.ndarray, instances: np.ndarray, voxel_size: float = _AMODAL_VOXEL_M
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = np.column_stack((instances, np.floor(xyz / float(voxel_size)).astype(np.int64)))
    order = np.lexsort(keys.T[::-1])
    ordered = keys[order]
    first = np.ones(len(keys), dtype=bool)
    first[1:] = (ordered[1:] != ordered[:-1]).any(axis=1)
    index = np.empty_like(order)
    index[order] = first.cumsum() - 1
    reduced_sums = np.stack([np.bincount(index, weights=col) for col in xyz.T], axis=1)
    return (
        ordered[first],
        reduced_sums,
        np.bincount(index, weights=np.ones(len(xyz), dtype=np.float64)),
    )


@lru_cache(maxsize=128)
def _load_cad_model_surface(
    path: Path, size: int, mtime_ns: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    del size, mtime_ns
    import trimesh

    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
        samples = max(64, int(np.ceil(4.0 * float(mesh.area) / (_AMODAL_VOXEL_M**2))))
        xyz, _ = trimesh.sample.sample_surface(mesh, samples, seed=int(seed))
        center = mesh.center_mass if mesh.is_watertight else mesh.centroid
    else:
        xyz = np.asarray(mesh.vertices)
        center = xyz.mean(0) if len(xyz) else np.full(3, np.nan)
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(center).all():
        raise ValueError(f"Invalid CAD object geometry at {path}")
    return xyz.astype(np.float32), np.asarray(center, dtype=np.float32)


def _sample_placed_objects(
    models: Sequence[Path], poses: np.ndarray, seeds: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clouds, instances, centers = [], [], []
    for index, (model_path, seed) in enumerate(zip(models, seeds, strict=True)):
        st = model_path.stat()
        pts, ctr = _load_cad_model_surface(model_path, st.st_size, st.st_mtime_ns, int(seed))
        placed = _transform_np(pts, poses[:, :, index])
        clouds.append(placed)
        instances.append(np.full(len(placed), index, dtype=np.int32))
        centers.append(_transform_np(ctr, poses[:, :, index]))
    return (
        np.concatenate(clouds, axis=0),
        np.concatenate(instances, axis=0),
        np.stack(centers, axis=0),
    )


def _finalize_amodal_oracle_npz(
    output: Path,
    *,
    scene_meta: tuple[str, int, str],
    models: Sequence[Path],
    poses: np.ndarray,
    seeds: Sequence[int],
    object_ids: np.ndarray,
    registrations: np.ndarray,
) -> Path:
    cam, sid, signature = scene_meta
    camera_to_scene = (np.linalg.inv(registrations[0]) @ registrations).astype(np.float32)
    camera_to_scene[0] = np.eye(4, dtype=np.float32)
    placed_xyz, placed_inst, centers = _sample_placed_objects(models, poses, seeds)
    keys, sums, counts = _voxel_stats_np(placed_xyz, placed_inst)
    ids = np.arange(len(models), dtype=np.int64)
    if len(ids) > 65535:
        raise ValueError(f"Too many instances in scene_{sid:04d}")
    return atomic_savez(
        output,
        compressed=True,
        xyz=(sums / counts[:, None]).astype(np.float32),
        point_instance=keys[:, 0].astype(np.uint16),
        instance_ids=ids,
        object_ids=object_ids.astype(np.int32),
        centroids=centers.astype(np.float32),
        camera_to_scene=camera_to_scene,
        camera=np.asarray(cam),
        scene_id=np.asarray(sid),
        version=np.asarray(_AMODAL_VERSION),
        source=np.asarray("train_mesh_oracle"),
        signature=np.asarray(signature),
    )


def _cached_oracle_matches(output: Path, signature: str) -> bool:
    if not output.is_file():
        return False
    with np.load(output, allow_pickle=False) as old:
        return "signature" in old.files and old["signature"].item() == signature


def _is_compatible_amodal_signature(dataset: str, sig_raw: Any) -> bool:
    if dataset.strip().lower() != "graspclutter6d":
        return True
    if not isinstance(sig_raw, str):
        return False
    try:
        parsed = json.loads(sig_raw)
    except ValueError:
        return False
    return isinstance(parsed, list) and len(parsed) >= 3 and parsed[2] == _GC6D_AMODAL_SIGNATURE_TAG


def _archive_matches_runtime(path: Path, dataset: str, cam: str, sid: int) -> bool:
    if not (path.is_file() and path.stat().st_size > 0):
        return False
    if dataset.strip().lower() != "graspclutter6d":
        return True
    try:
        with np.load(path, allow_pickle=False) as archive:
            if (
                int(archive["version"].item()) != _AMODAL_VERSION
                or int(archive["scene_id"].item()) != sid
                or str(archive["camera"].item()) != cam
                or str(archive["source"].item()) != "train_mesh_oracle"
            ):
                return False
            sig = archive["signature"].item() if "signature" in archive.files else None
            return _is_compatible_amodal_signature(dataset, sig)
    except (OSError, ValueError, KeyError, BadZipFile):
        return False


def _build_gc6d_amodal_oracle_scene(
    gc6d_root: Path,
    output_root: Path,
    camera: str,
    scene_id: int,
) -> Path:
    from genre.kernels.ap_eval.gc6d import GC6D_NUM_VIEWS, camera_to_img_offset

    sid = assert_train_scene_only(
        scene_id, dataset="graspclutter6d", context="build_amodal_oracle_scene"
    )
    cam = normalize_camera(camera)
    ds_root = Path(gc6d_root)
    models_dir = _resolve_gc6d_models_dir(ds_root)
    if models_dir is None:
        raise FileNotFoundError(
            f"Missing GraspClutter6D CAD models directory (models_m/ or models/) under {ds_root}."
        )
    scene_dir = ds_root / "scenes" / f"{sid:06d}"
    cam_path = scene_dir / "scene_camera.json"
    gt_path = scene_dir / "scene_gt.json"
    cam_data = json.loads(cam_path.read_text(encoding="utf-8"))
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    img_offset = camera_to_img_offset(cam)

    reg_list = []
    for fid in range(GC6D_NUM_VIEWS):
        key = str(fid * 4 + img_offset)
        if key not in cam_data:
            raise ValueError(f"Missing frame {key} in {cam_path}")
        entry = cam_data[key]
        # Official GraspClutter6D BOP scene_camera.json stores camera-to-world (c2w)
        # under keys `cam_R_w2c`/`cam_t_w2c` (verified against scene_gt.json to <1e-12 mm).
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = np.asarray(entry["cam_R_w2c"], dtype=np.float64).reshape(3, 3)
        mat[:3, 3] = np.asarray(entry["cam_t_w2c"], dtype=np.float64).reshape(3) / 1000.0
        reg_list.append(mat)
    registrations = np.stack(reg_list, axis=0)
    if not np.isfinite(registrations).all():
        raise ValueError(f"Invalid camera transforms at {cam_path}")

    key0 = str(img_offset)
    objs0 = gt_data.get(key0) or []
    if not objs0:
        raise ValueError(f"Missing objects for frame {key0} in {gt_path}")
    bop_obj_ids = [int(obj["obj_id"]) for obj in objs0]
    poses = np.empty((3, 4, len(objs0)), dtype=np.float64)
    for idx, obj in enumerate(objs0):
        poses[:, :3, idx] = np.asarray(obj["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        poses[:, 3, idx] = np.asarray(obj["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
    if not np.isfinite(poses).all():
        raise ValueError(f"Invalid GC6D object poses at {gt_path}")
    models = [models_dir / f"obj_{oid:06d}.ply" for oid in bop_obj_ids]
    signature = json.dumps(
        [
            _AMODAL_VERSION,
            "train_mesh_oracle",
            _GC6D_AMODAL_SIGNATURE_TAG,
            [
                [str(p.resolve()), int(p.stat().st_size), int(p.stat().st_mtime_ns)]
                for p in (cam_path, gt_path, *models)
            ],
        ]
    )
    output = Path(output_root) / cam / f"scene_{sid:04d}.npz"
    if _cached_oracle_matches(output, signature):
        return output
    # GC6D LabelShard.object_id stores per-frame scene instance indices (0..K-1).
    return _finalize_amodal_oracle_npz(
        output,
        scene_meta=(cam, sid, signature),
        models=models,
        poses=poses,
        seeds=bop_obj_ids,
        object_ids=np.arange(len(models), dtype=np.int32),
        registrations=registrations,
    )


def _build_graspnet1b_amodal_oracle_scene(
    graspnet_root: Path,
    output_root: Path,
    camera: str,
    scene_id: int,
) -> Path:
    from scipy.io import loadmat

    sid = assert_train_scene_only(
        scene_id, dataset="graspnet1b", context="build_amodal_oracle_scene"
    )
    cam = normalize_camera(camera)
    ds_root = Path(graspnet_root)
    camera_dir = ds_root / "scenes" / f"scene_{sid:04d}" / cam
    registration_path = camera_dir / "camera_poses.npy"
    meta_path = camera_dir / "meta" / "0000.mat"
    meta = loadmat(meta_path, variable_names=("poses", "cls_indexes"))
    object_ids = meta["cls_indexes"].reshape(-1).astype(np.int32) - 1
    poses = meta["poses"]
    if (
        poses.shape != (3, 4, len(object_ids))
        or not len(object_ids)
        or (object_ids < 0).any()
        or not np.isfinite(poses).all()
    ):
        raise ValueError(f"Invalid GraspNet meta poses or cls_indexes at {meta_path}")
    models = [ds_root / "models" / f"{int(obj):03d}" / "nontextured.ply" for obj in object_ids]
    signature = json.dumps(
        [
            _AMODAL_VERSION,
            "train_mesh_oracle",
            [
                [str(p.resolve()), int(p.stat().st_size), int(p.stat().st_mtime_ns)]
                for p in (registration_path, meta_path, *models)
            ],
        ]
    )
    output = Path(output_root) / cam / f"scene_{sid:04d}.npz"
    if _cached_oracle_matches(output, signature):
        return output
    registrations = np.load(registration_path, allow_pickle=False)
    if (
        registrations.ndim != 3
        or registrations.shape[1:] != (4, 4)
        or not np.isfinite(registrations).all()
    ):
        raise ValueError(f"Invalid camera transforms at {registration_path}")
    return _finalize_amodal_oracle_npz(
        output,
        scene_meta=(cam, sid, signature),
        models=models,
        poses=poses,
        seeds=[int(obj) for obj in object_ids],
        object_ids=object_ids,
        registrations=registrations,
    )


register_amodal_adapter(
    AmodalDatasetAdapter(
        dataset="graspnet1b",
        cache_subdir="amodal_oracle",
        build_scene=_build_graspnet1b_amodal_oracle_scene,
        has_cad_assets=lambda root: (root / "models").is_dir(),
        cad_hint="<graspnet_root>/models/",
    )
)
register_amodal_adapter(
    AmodalDatasetAdapter(
        dataset="graspclutter6d",
        cache_subdir="amodal_oracle_gc6d",
        build_scene=_build_gc6d_amodal_oracle_scene,
        has_cad_assets=lambda root: _resolve_gc6d_models_dir(root) is not None,
        cad_hint=(
            "<graspclutter6d_root>/models_m/ (fix: genre fetch --dataset graspclutter6d "
            "--components raw --split train --cad-models)"
        ),
    )
)


def build_amodal_oracle_scene(
    graspnet_root: str | Path,
    output_root: str | Path,
    camera: str,
    scene_id: int,
    *,
    dataset: str = "graspnet1b",
) -> Path:
    """Reconstruct one training-scene CAD complete-surface oracle cache via registered adapter."""
    sid = assert_train_scene_only(scene_id, dataset=dataset, context="build_amodal_oracle_scene")
    return get_amodal_adapter(dataset).build_scene(
        Path(graspnet_root), Path(output_root), camera, sid
    )


def _compute_amodal_targets(
    poses_t: Tensor,
    amodal_cloud: Tensor,
    amodal_mask: Tensor,
    ctr_t: Tensor,
    obj_t: Tensor,
    object_id: Tensor | np.ndarray | None,
) -> dict[str, Tensor]:
    dev, b = poses_t.device, len(poses_t)
    inner = amodal_mask & (amodal_cloud[..., 3] > 0.5)
    y = amodal_cloud[..., 1]
    rotation, translation = poses_t[:, 3:12].reshape(-1, 3, 3), poses_t[:, 12:15]
    view_y = -(translation * rotation[:, :, 1]).sum(dim=1)
    occ_support = ((inner & ((y * view_y[:, None]) < 0.0)).sum(dim=1) >= 3).float()
    y_max = y.masked_fill(~inner, float("-inf")).amax(dim=1)
    y_min = y.masked_fill(~inner, float("inf")).amin(dim=1)
    span = torch.where(inner.any(dim=1), (y_max - y_min).clamp_min(0.0), torch.zeros_like(y_max))
    amodal_fill = (span / poses_t[:, 0].clamp_min(0.005)).clamp(0.0, 1.0)
    com_lever_arm = torch.zeros((b,), dtype=torch.float32, device=dev)
    com_valid = torch.zeros((b,), dtype=torch.bool, device=dev)
    if len(ctr_t) > 0 and object_id is not None and b > 0:
        assign_t = (
            object_id.to(device=dev, dtype=torch.long).reshape(-1)
            if isinstance(object_id, Tensor)
            else torch.as_tensor(object_id, dtype=torch.long, device=dev).reshape(-1)
        )
        if len(assign_t) != b:
            raise ValueError(f"Expected object_id length {b}, got {len(assign_t)}")
        matches = (obj_t[None, :] == assign_t[:, None]) & (assign_t[:, None] >= 0)
        com_valid = matches.any(dim=1)
        closing = translation + 0.5 * poses_t[:, 2:3] * rotation[:, :, 0]
        dists = (closing[:, None, :] - ctr_t[None, :, :]).norm(dim=-1)
        com_lever_arm = (
            dists.masked_fill(~matches, float("inf"))
            .amin(dim=1)
            .clamp(max=0.25)
            .masked_fill(~com_valid, 0.0)
        )
    return {
        "poses_t": poses_t,
        "amodal_cloud": amodal_cloud,
        "amodal_mask": amodal_mask,
        "occ_support": occ_support,
        "amodal_fill": amodal_fill,
        "com_lever_arm": com_lever_arm,
        "com_valid": com_valid,
    }


class AmodalOracleCache:
    """Training-only reader for CAD complete-surface oracle caches."""

    def __init__(
        self,
        cache_root: str | Path,
        *,
        graspnet_root: str | Path | None = None,
        dataset: str = "graspnet1b",
        dataset_root: str | Path | None = None,
        max_cached_scenes: int = 100,
    ) -> None:
        self.root = Path(cache_root)
        self.dataset = dataset.strip().lower()
        root_override = dataset_root if dataset_root is not None else graspnet_root
        self.graspnet_root = Path(root_override) if root_override is not None else None
        self.max_cached_scenes = max(1, int(max_cached_scenes))
        self._scene_lru: OrderedDict[tuple[Any, ...], tuple[np.ndarray, ...]] = OrderedDict()
        self._device_lru: OrderedDict[tuple[Any, ...], tuple[Tensor, ...]] = OrderedDict()

    def scene_path(self, camera: str, scene_id: int) -> Path:
        sid = assert_train_scene_only(scene_id, dataset=self.dataset, context="AmodalOracleCache")
        return self.root / normalize_camera(camera) / f"scene_{sid:04d}.npz"

    @property
    def cad_hint(self) -> str:
        adapter = AMODAL_ADAPTERS.get(self.dataset)
        return adapter.cad_hint if adapter is not None else f"<{self.dataset}_root>/models/"

    def _can_autobuild(self) -> bool:
        if self.graspnet_root is None:
            return False
        adapter = AMODAL_ADAPTERS.get(self.dataset)
        if adapter is not None:
            return bool(adapter.has_cad_assets(self.graspnet_root))
        return (self.graspnet_root / "models").is_dir()

    def ensure_scenes(self, camera: str, scene_ids: Sequence[int]) -> int:
        """Build any missing training-scene CAD amodal caches from dataset CAD meshes."""
        cam = normalize_camera(camera)
        sids = [
            assert_train_scene_only(int(s), dataset=self.dataset, context="AmodalOracleCache")
            for s in scene_ids
        ]
        missing = [
            sid
            for sid in sids
            if not _archive_matches_runtime(self.scene_path(cam, sid), self.dataset, cam, sid)
        ]
        if not missing:
            return 0
        if not self._can_autobuild():
            stale = [sid for sid in missing if self.scene_path(cam, sid).is_file()]
            if stale:
                raise ValueError(
                    f"Found {len(stale)} stale or incompatible CAD Amodal teacher archive(s) "
                    f"for {self.dataset} under {self.root / cam} "
                    f"(e.g. scene_{stale[0]:04d}.npz, expected {_GC6D_AMODAL_SIGNATURE_TAG!r}) "
                    f"and no CAD assets found at {self.cad_hint} to rebuild."
                )
            raise FileNotFoundError(
                f"Missing {len(missing)} CAD Amodal teacher archive(s) for {self.dataset} "
                f"under {self.root / cam} (e.g. scene_{missing[0]:04d}.npz) and no CAD assets "
                f"found at {self.cad_hint}."
            )
        assert self.graspnet_root is not None
        print(
            f"[amodal] Building {len(missing)} CAD amodal oracle cache(s) for "
            f"{self.dataset}/{cam} -> {self.root / cam}...",
            flush=True,
        )
        for sid in missing:
            build_amodal_oracle_scene(self.graspnet_root, self.root, cam, sid, dataset=self.dataset)
        print(
            f"[amodal] Built {len(missing)}/{len(missing)} scene cache(s) for "
            f"{self.dataset}/{cam}.",
            flush=True,
        )
        return len(missing)

    def _require_path(self, camera: str, scene_id: int) -> tuple[str, int, Path, os.stat_result]:
        sid = assert_train_scene_only(scene_id, dataset=self.dataset, context="AmodalOracleCache")
        cam = normalize_camera(camera)
        path = self.scene_path(cam, sid)
        if not _archive_matches_runtime(path, self.dataset, cam, sid) and self._can_autobuild():
            assert self.graspnet_root is not None
            path = build_amodal_oracle_scene(
                self.graspnet_root, self.root, cam, sid, dataset=self.dataset
            )
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing CAD Amodal teacher archive: {path}. "
                f"Set GENRE_TEACHERS_DIR or populate {self.cad_hint}."
            )
        return cam, sid, path, path.stat()

    def load_scene(
        self, camera: str, scene_id: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cam, sid, path, st = self._require_path(camera, scene_id)
        key = (cam, sid, int(st.st_size), int(st.st_mtime_ns))
        if key in self._scene_lru:
            self._scene_lru.move_to_end(key)
            return self._scene_lru[key]  # type: ignore[return-value]
        with np.load(path, allow_pickle=False) as archive:
            stored_sid = int(archive["scene_id"].item())
            assert_train_scene_only(
                stored_sid, dataset=self.dataset, context=f"AmodalOracleCache({path})"
            )
            stored_ver, stored_cam = int(archive["version"].item()), str(archive["camera"].item())
            if (stored_ver, stored_sid, stored_cam) != (_AMODAL_VERSION, sid, cam):
                raise ValueError(f"Incompatible amodal oracle archive {path}.")
            if str(archive["source"].item()) != "train_mesh_oracle":
                raise ValueError(f"Expected source='train_mesh_oracle' in {path}.")
            sig = archive["signature"].item() if "signature" in archive.files else None
            if not _is_compatible_amodal_signature(self.dataset, sig):
                raise ValueError(
                    f"Stale or incompatible amodal oracle archive {path} "
                    f"(expected {_GC6D_AMODAL_SIGNATURE_TAG!r}); rebuild from {self.cad_hint}."
                )
            entry = tuple(
                np.ascontiguousarray(archive[k], dtype=dt)
                for k, dt in (
                    ("xyz", np.float32),
                    ("centroids", np.float32),
                    ("object_ids", np.int64),
                    ("camera_to_scene", np.float32),
                )
            )
        self._scene_lru[key] = entry
        while len(self._scene_lru) > self.max_cached_scenes:
            self._scene_lru.popitem(last=False)
        return entry  # type: ignore[return-value]

    def load_scene_device(
        self, camera: str, scene_id: int, device: str | torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        cam, sid, _, st = self._require_path(camera, scene_id)
        dev = torch.device(device)
        key = (cam, sid, int(st.st_size), int(st.st_mtime_ns), str(dev))
        if key in self._device_lru:
            self._device_lru.move_to_end(key)
            return self._device_lru[key]  # type: ignore[return-value]
        xyz, centers, objects, registrations = self.load_scene(cam, sid)
        s2c = np.ascontiguousarray(np.linalg.inv(registrations), dtype=np.float32)
        nb = dev.type == "cuda"
        entry = (
            torch.from_numpy(xyz).to(dev, dtype=torch.float32, non_blocking=nb),
            torch.from_numpy(centers).to(dev, dtype=torch.float32, non_blocking=nb),
            torch.from_numpy(objects).to(dev, dtype=torch.long, non_blocking=nb),
            torch.from_numpy(s2c).to(dev, dtype=torch.float32, non_blocking=nb),
        )
        self._device_lru[key] = entry
        while len(self._device_lru) > self.max_cached_scenes:
            self._device_lru.popitem(last=False)
        return entry

    def _resolve_frame_cloud(
        self,
        camera: str,
        sid: int,
        fid: int,
        poses_np: np.ndarray,
        dev: torch.device,
        use_gpu_cache: bool,
    ) -> tuple[Tensor, np.ndarray | Tensor, np.ndarray | Tensor, Tensor, Tensor]:
        poses_t = torch.from_numpy(poses_np).to(dev, non_blocking=(dev.type == "cuda"))
        if use_gpu_cache:
            xyz_t, centers_t, obj_t, s2c_t = self.load_scene_device(camera, sid, dev)
            if not (0 <= fid < len(s2c_t)):
                raise ValueError(f"Invalid frame_id={fid} for amodal scene_{sid:04d}.")
            tf = s2c_t[fid]
            rot_t, trans_t = tf[:3, :3].T, tf[:3, 3]
            ctr_t = (centers_t @ rot_t + trans_t) if len(centers_t) > 0 else centers_t
            return poses_t, xyz_t @ rot_t + trans_t, poses_t, ctr_t, obj_t
        xyz, centers, objects, registrations = self.load_scene(camera, sid)
        if not (0 <= fid < len(registrations)):
            raise ValueError(f"Invalid frame_id={fid} for amodal scene_{sid:04d}.")
        s2c = np.linalg.inv(registrations[fid])
        ctr_cam = _transform_np(centers, s2c) if len(centers) else centers
        return (
            poses_t,
            _transform_np(xyz, s2c),
            poses_np,
            torch.from_numpy(ctr_cam).to(dev, dtype=torch.float32),
            torch.from_numpy(objects).to(dev, dtype=torch.long),
        )

    @torch.no_grad()
    def load_frame(
        self,
        sample: Any,
        object_id: Tensor | np.ndarray | None,
        *,
        device: str | torch.device,
        crop_cfg: dict[str, Any],
        use_gpu_cache: bool = True,
    ) -> dict[str, Tensor]:
        sid = assert_train_scene_only(
            sample.scene_id, dataset=self.dataset, context="AmodalOracleCache.load_frame"
        )
        fid = operator.index(sample.frame_id)
        dev = torch.device(device)
        poses_np = np.ascontiguousarray(sample.poses_15d, dtype=np.float32)
        if poses_np.ndim != 2 or poses_np.shape[1] != 15:
            raise ValueError(f"Expected (B, 15) poses_15d, got {poses_np.shape}")
        if len(poses_np) > 0 and not np.isfinite(poses_np).all():
            raise ValueError("Amodal CAD crops require finite gripper poses.")
        with torch.autocast(device_type=dev.type, enabled=False):
            poses_t, xyz_src, poses_in, ctr_t, obj_t = self._resolve_frame_cloud(
                sample.camera, sid, fid, poses_np, dev, use_gpu_cache
            )
            cloud, mask = crop_gtg2_dual_boxes_batch(
                xyz_src,
                poses_in,
                gripper_depth=float(crop_cfg["gripper_depth"]),
                gripper_height=float(crop_cfg["gripper_height"]),
                bound_size=float(crop_cfg["bound_size"]),
                max_inner=int(crop_cfg["max_inner"]),
                max_outer=int(crop_cfg["max_outer"]),
                voxel_size=float(crop_cfg["voxel_size"]),
                device=dev,
                pre_voxelized=True,
            )
            return _compute_amodal_targets(poses_t, cloud, mask, ctr_t, obj_t, object_id)


def _amodal_jaw_smooth_l1(jaw_pred: Tensor, t_jaws_det: Tensor) -> Tensor:
    """Parameter-free per-jaw LayerNorm before SmoothL1 to prevent Pre-LN teacher scale drift."""
    w = int(jaw_pred.shape[-1])
    pred_n = F.layer_norm(jaw_pred.float(), (w,), eps=1e-5)
    targ_n = F.layer_norm(t_jaws_det.float(), (w,), eps=1e-5)
    return (
        F.smooth_l1_loss(pred_n, targ_n, reduction="none")
        .reshape(jaw_pred.shape[0], -1)
        .mean(dim=1)
    )


def _zero_distill_result(scores: Tensor) -> dict[str, Tensor]:
    zero = scores.sum() * 0.0
    return {
        "loss": zero,
        "amodal_teacher": zero,
        "amodal_jaw": zero,
        "amodal_soft_score": zero,
        "amodal_phys": zero,
    }


def _detector_weights(soft_err: Tensor, det_id: Tensor | None, bsz: int) -> Tensor | None:
    if det_id is None:
        return None
    with torch.no_grad():
        d_safe = det_id.long().reshape(-1).clamp(0, _MAX_DET_BUCKETS - 1)
        d_cnt = soft_err.new_zeros((_MAX_DET_BUCKETS,)).scatter_add_(
            0, d_safe, torch.ones((bsz,), dtype=soft_err.dtype, device=soft_err.device)
        )
        d_pres = d_cnt > 0.0
        n_act = d_pres.to(soft_err.dtype).sum().clamp_min(1.0)
        return torch.where(d_pres, 1.0 / (n_act * d_cnt.clamp_min(1.0)), d_cnt.new_zeros(()))[
            d_safe
        ]


class AmodalCadDistillation(nn.Module):
    """Training-only CAD Amodal Teacher and detector-balanced distillation losses."""

    _amodal_jaw_smooth_l1 = staticmethod(_amodal_jaw_smooth_l1)

    def __init__(
        self,
        *,
        cache_dir: str | Path,
        graspnet_root: str | Path | None = None,
        dataset: str = "graspnet1b",
        dataset_root: str | Path | None = None,
        dataset_specs: dict[str, tuple[str | Path, str | Path | None]] | None = None,
        center_t_norm: bool = False,
        camera_distance_anchor: float | None = None,
        geom_cfg: GEHGNGeomConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        unknown = sorted(set(kwargs) - set(_DISTILL_DEFAULTS))
        if unknown:
            raise ValueError(f"Unsupported AmodalCadDistillation option(s): {unknown}")
        cfg = {**_DISTILL_DEFAULTS, **kwargs}
        gc = geom_cfg or GEHGNGeomConfig()
        self.dataset = dataset.strip().lower()
        self.center_t_norm = bool(center_t_norm)
        self.camera_distance_anchor = (
            float(camera_distance_anchor) if camera_distance_anchor is not None else None
        )
        self.cache = AmodalOracleCache(
            cache_dir,
            graspnet_root=graspnet_root,
            dataset=self.dataset,
            dataset_root=dataset_root,
        )
        self.caches: dict[str, AmodalOracleCache] = {self.dataset: self.cache}
        if dataset_specs:
            for ds_name, (c_dir, ds_root) in dataset_specs.items():
                key = str(ds_name).strip().lower()
                if key not in self.caches:
                    self.caches[key] = AmodalOracleCache(c_dir, dataset=key, dataset_root=ds_root)
        self._crop_cfg = {
            "gripper_depth": gc.gripper_depth,
            "gripper_height": float(cfg["gripper_height"]),
            "bound_size": float(cfg["bound_size"]),
            "max_inner": int(cfg["max_inner"]),
            "max_outer": int(cfg["max_outer"]),
            "voxel_size": float(cfg["voxel_size"]),
        }
        self.teacher_weight = float(cfg["teacher_weight"])
        self.jaw_weight = float(cfg["jaw_weight"])
        self.phys_weight = float(cfg["phys_weight"])
        self.max_group_weight_ratio = float(cfg["max_group_weight_ratio"])
        self.use_fused_kernels = bool(cfg["use_fused_kernels"])
        self.teacher_batch_size = max(1, int(cfg["teacher_batch_size"]))
        self._teacher_batch_size_locked = self.teacher_batch_size < 256
        width, head_hidden = int(cfg["width"]), int(cfg["head_hidden"])
        self.teacher = GEHGNIntraEncoder(
            width=width,
            head_hidden=head_hidden,
            num_layers=int(cfg["num_layers"]),
            geom_cfg=gc,
            use_fused_kernels=self.use_fused_kernels,
        )
        self.teacher_score = nn.Linear(head_hidden, 1)
        self.jaw_proj = nn.Linear(width, width)
        self.physical = nn.Linear(head_hidden, 3)

    def _effective_teacher_batch_size(self, device: torch.device) -> int:
        if not self.use_fused_kernels:
            return self.teacher_batch_size
        return resolve_teacher_chunk_size(
            device,
            self.teacher_batch_size,
            explicit_small=(self._teacher_batch_size_locked or self.teacher_batch_size < 256),
        )

    def _cache_for_sample(self, sample: Any) -> AmodalOracleCache:
        raw_ds = getattr(sample, "dataset", None)
        if not raw_ds:
            obs = getattr(sample, "obs", None)
            raw_ds = getattr(obs, "dataset", None) if obs is not None else None
        ds = str(raw_ds or self.dataset).strip().lower()
        if ds not in self.caches:
            raise KeyError(
                f"No AmodalOracleCache registered for dataset {ds!r} "
                f"(available: {sorted(self.caches)})."
            )
        return self.caches[ds]

    def _encode_teacher(
        self,
        poses_t: Tensor,
        cloud: Tensor,
        mask: Tensor,
        *,
        t_norm_override: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        n, eff_tbs = len(poses_t), self._effective_teacher_batch_size(poses_t.device)
        if n <= eff_tbs:
            feat, hooks = self.teacher(
                poses_t,
                cloud,
                mask,
                return_teacher_jaws=True,
                translation_norm_override=t_norm_override,
            )
            return feat, hooks["jaw_vis_occ"]
        feats, jaws = [], []
        for st in range(0, n, eff_tbs):
            ed = min(n, st + eff_tbs)
            f_c, h_c = self.teacher(
                poses_t[st:ed],
                cloud[st:ed],
                mask[st:ed],
                return_teacher_jaws=True,
                translation_norm_override=(
                    None if t_norm_override is None else t_norm_override[st:ed]
                ),
            )
            feats.append(f_c)
            jaws.append(h_c["jaw_vis_occ"])
        return torch.cat(feats, dim=0), torch.cat(jaws, dim=0)

    def _compute_frame_loss(
        self,
        scores: Tensor,
        t_score: Tensor,
        jaw_pair: tuple[Tensor | None, Tensor],
        phys_pred: Tensor,
        frame_targets: tuple[dict[str, Tensor], SupervisionTargets, Tensor | None],
    ) -> dict[str, Tensor]:
        batch_data, pt, det_id = frame_targets
        l_teacher = _pointwise_balanced_mean(
            F.smooth_l1_loss(t_score, pt.quality.float(), reduction="none"),
            pt.group_id,
            det_id,
            group_balanced=True,
            detector_balanced=True,
            max_group_weight_ratio=self.max_group_weight_ratio,
        )
        soft_err = F.smooth_l1_loss(scores.float(), t_score.detach(), reduction="none")
        occ_logit, fill_pred, lever_pred = phys_pred.unbind(dim=1)
        occ_err = F.binary_cross_entropy_with_logits(
            occ_logit, batch_data["occ_support"].float(), reduction="none"
        )
        fill_err = F.smooth_l1_loss(fill_pred, batch_data["amodal_fill"].float(), reduction="none")
        jaw_pred, t_jaws_det = jaw_pair
        jaw_err = _amodal_jaw_smooth_l1(jaw_pred, t_jaws_det) if jaw_pred is not None else None
        w_det = _detector_weights(soft_err, det_id, len(scores))
        if w_det is None:
            l_jaw = (
                jaw_err.mean() if jaw_err is not None else scores.new_zeros((), dtype=torch.float32)
            )
            l_soft, l_occ, l_fill = soft_err.mean(), occ_err.mean(), fill_err.mean()
        else:
            l_jaw = (
                (jaw_err * w_det).sum()
                if jaw_err is not None
                else scores.new_zeros((), dtype=torch.float32)
            )
            l_soft, l_occ, l_fill = (
                (soft_err * w_det).sum(),
                (occ_err * w_det).sum(),
                (fill_err * w_det).sum(),
            )
        l_com = detector_balanced_mean(
            F.smooth_l1_loss(lever_pred, batch_data["com_lever_arm"].float(), reduction="none"),
            det_id,
            valid_mask=batch_data["com_valid"],
        )
        l_phys = l_occ + l_fill + l_com
        return {
            "loss": self.teacher_weight * l_teacher
            + self.jaw_weight * (l_jaw + 0.1 * l_soft)
            + self.phys_weight * l_phys,
            "amodal_teacher": l_teacher,
            "amodal_jaw": l_jaw,
            "amodal_soft_score": l_soft,
            "amodal_phys": l_phys,
        }

    def forward(
        self,
        student_outputs: dict[str, Tensor],
        *,
        sample: Any,
        primary_targets: SupervisionTargets,
        object_id: Tensor | None = None,
        detector_id: Tensor | None = None,
    ) -> dict[str, Tensor]:
        cache = self._cache_for_sample(sample)
        assert_train_scene_only(
            sample.scene_id, dataset=cache.dataset, context="AmodalCadDistillation"
        )
        scores = student_outputs["score"]
        if len(scores) == 0:
            return _zero_distill_result(scores)
        obj_src = object_id if object_id is not None else getattr(sample, "object_id", None)
        batch_data = cache.load_frame(
            sample,
            obj_src,
            device=scores.device,
            crop_cfg=self._crop_cfg,
            use_gpu_cache=self.use_fused_kernels,
        )
        t_norm_ov = (
            _compute_centered_t_norm(
                sample.poses_15d,
                sample.camera,
                anchor_override=self.camera_distance_anchor,
                device=scores.device,
            )
            if self.center_t_norm
            else None
        )
        t_feat, t_jaws = self._encode_teacher(
            batch_data["poses_t"],
            batch_data["amodal_cloud"],
            batch_data["amodal_mask"],
            t_norm_override=t_norm_ov,
        )
        t_score = self.teacher_score(t_feat).squeeze(-1).float()
        jaw_pred = (
            self.jaw_proj(student_outputs["jaw_vis_occ"]).float()
            if "jaw_vis_occ" in student_outputs
            else None
        )
        phys_pred = self.physical(student_outputs["features"]).float()
        return self._compute_frame_loss(
            scores,
            t_score,
            (jaw_pred, t_jaws.detach().float()),
            phys_pred,
            (batch_data, primary_targets, detector_id),
        )

    def forward_batch(
        self,
        student_outputs_list: Sequence[dict[str, Tensor]],
        *,
        samples: Sequence[Any],
        primary_targets_list: Sequence[SupervisionTargets],
        object_ids: Sequence[Tensor | None] | None = None,
        detector_ids: Sequence[Tensor | None] | None = None,
    ) -> list[dict[str, Tensor]]:
        """Multi-frame batched Teacher forward preserving exact per-frame loss semantics."""
        n_frames = len(samples)
        if not self.use_fused_kernels or n_frames <= 1:
            return [
                self.forward(
                    student_outputs_list[i],
                    sample=samples[i],
                    primary_targets=primary_targets_list[i],
                    object_id=None if object_ids is None else object_ids[i],
                    detector_id=None if detector_ids is None else detector_ids[i],
                )
                for i in range(n_frames)
            ]
        results: list[dict[str, Tensor] | None] = [None] * n_frames
        active, sizes, frame_data, t_norm_parts = [], [], [], []
        for i, sample in enumerate(samples):
            cache = self._cache_for_sample(sample)
            assert_train_scene_only(
                sample.scene_id, dataset=cache.dataset, context="AmodalCadDistillation"
            )
            scores = student_outputs_list[i]["score"]
            if len(scores) == 0:
                results[i] = _zero_distill_result(scores)
                continue
            obj_src = (
                object_ids[i]
                if (object_ids is not None and object_ids[i] is not None)
                else getattr(sample, "object_id", None)
            )
            frame_data.append(
                cache.load_frame(
                    sample,
                    obj_src,
                    device=scores.device,
                    crop_cfg=self._crop_cfg,
                    use_gpu_cache=True,
                )
            )
            if self.center_t_norm:
                t_norm_parts.append(
                    _compute_centered_t_norm(
                        sample.poses_15d,
                        sample.camera,
                        anchor_override=self.camera_distance_anchor,
                        device=scores.device,
                    )
                )
            active.append(i)
            sizes.append(len(scores))
        if not active:
            return [r for r in results if r is not None]
        t_feat_all, t_jaws_all = self._encode_teacher(
            torch.cat([d["poses_t"] for d in frame_data], dim=0),
            torch.cat([d["amodal_cloud"] for d in frame_data], dim=0),
            torch.cat([d["amodal_mask"] for d in frame_data], dim=0),
            t_norm_override=(torch.cat(t_norm_parts, dim=0) if t_norm_parts else None),
        )
        t_scores = self.teacher_score(t_feat_all).squeeze(-1).float().split(sizes, dim=0)
        t_jaws = t_jaws_all.detach().float().split(sizes, dim=0)
        phys_all = self.physical(
            torch.cat([student_outputs_list[i]["features"] for i in active], dim=0)
        ).float()
        phys_split = phys_all.split(sizes, dim=0)
        jaw_preds: list[Tensor | None] = [None] * len(active)
        jaw_pos = [
            pos for pos, f_i in enumerate(active) if "jaw_vis_occ" in student_outputs_list[f_i]
        ]
        if jaw_pos:
            cat_j = torch.cat(
                [student_outputs_list[active[pos]]["jaw_vis_occ"] for pos in jaw_pos], dim=0
            )
            for pos, jp in zip(
                jaw_pos,
                self.jaw_proj(cat_j).float().split([sizes[p] for p in jaw_pos], dim=0),
                strict=True,
            ):
                jaw_preds[pos] = jp
        for pos, f_i in enumerate(active):
            det_id = None if detector_ids is None else detector_ids[f_i]
            results[f_i] = self._compute_frame_loss(
                student_outputs_list[f_i]["score"],
                t_scores[pos],
                (jaw_preds[pos], t_jaws[pos]),
                phys_split[pos],
                (frame_data[pos], primary_targets_list[f_i], det_id),
            )
        return [r for r in results if r is not None]
