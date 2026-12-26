"""Path A zero-coupling importer converting external grasp predictions to `SceneShard`s."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.pose import (
    DEFAULT_GRASP_DEPTH,
    DEFAULT_GRASP_HEIGHT,
    FRANKA_PANDA_SPEC,
    PURE_POSE_DIM,
    ROBOTIQ_2F85_SPEC,
    GripperFrameSpec,
    build_grasp_array,
    orthonormalize_rotations,
    se3_to_graspnet,
)
from genre.core.registry import get_dataset
from genre.core.types import GRASP_DIM, SceneShard
from genre.datasets.shard_store import ShardStore

SUPPORTED_CONVENTIONS = frozenset({"graspnet", "se3", "franka", "robotiq", "custom"})
_SO3_ORTHO_TOL = 1e-3
_SO3_MIN_DET = 0.99
_MAX_DIM_M = 0.5
_BOTTOM_ROW_TOL = 1e-3
_IDENTITY_SPEC = GripperFrameSpec(
    basis_to_graspnet=np.eye(3, dtype=np.float64),
    tip_offset_m=0.0,
    depth=DEFAULT_GRASP_DEPTH,
    height=DEFAULT_GRASP_HEIGHT,
    max_width=0.1,
)
_TRAILING_INT_RE = re.compile(r"(\d+)$")
_NEG_TRAILING_INT_RE = re.compile(r"(?:^|[^A-Za-z0-9])(-\d+)$")
_FRAME_KEY_RE = re.compile(r"^frame_(\d+)$")
_OPTIONAL_FIELDS = ("scores", "widths", "heights", "depths", "object_ids")


def _validate_rotations_so3(rotations: np.ndarray, *, context: str) -> None:
    if rotations.size == 0:
        return
    rots = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
    if not np.isfinite(rots).all():
        raise ValueError(f"{context}: rotation matrices contain NaN or Inf.")
    rtr = np.matmul(np.transpose(rots, (0, 2, 1)), rots)
    max_err = float(np.max(np.abs(rtr - np.eye(3, dtype=np.float64))))
    dets = np.linalg.det(rots)
    min_det = float(np.min(dets))
    if max_err >= _SO3_ORTHO_TOL or min_det <= _SO3_MIN_DET:
        raise ValueError(
            f"{context}: invalid SO(3) rotation(s) "
            f"(max_ortho_err={max_err:.3e}, min_det={min_det:.4f})."
        )


def _validate_dimension_bounds(arr: np.ndarray, *, name: str, context: str) -> None:
    if arr.size == 0:
        return
    vals = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError(f"{context}: {name} contain NaN or Inf.")
    lo = float(np.min(vals))
    if lo < 0.0:
        raise ValueError(f"{context}: {name} contains negative value ({lo:.4g}).")
    hi = float(np.max(vals))
    if hi > _MAX_DIM_M:
        raise ValueError(
            f"{context}: {name} exceeds plausible meter bound {_MAX_DIM_M}m "
            f"(max={hi:.4g}); check for millimeters-vs-meters units."
        )


def _validate_finite_field(arr: np.ndarray, *, name: str, context: str) -> None:
    if arr.size > 0 and not np.isfinite(np.asarray(arr, dtype=np.float64)).all():
        raise ValueError(f"{context}: {name} contain NaN or Inf.")


def _validate_homogeneous_rows(mats: np.ndarray, *, context: str) -> None:
    expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not np.allclose(mats[:, 3, :], expected[None, :], atol=_BOTTOM_ROW_TOL, rtol=0.0):
        raise ValueError(f"{context}: SE(3) transforms must have bottom row [0, 0, 0, 1].")


def _broadcast_field(raw: Any, count: int, default: float) -> np.ndarray:
    if raw is None:
        return np.full((count,), default, dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 0:
        return np.full((count,), float(arr), dtype=np.float32)
    arr = arr.reshape(-1)
    if len(arr) != count:
        raise ValueError(f"Expected field length {count}, got {len(arr)}.")
    return arr


def _convert_graspnet_array(
    arr: np.ndarray,
    *,
    scores: np.ndarray | None,
    context: str,
) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float32)
    if data.size == 0:
        return np.zeros((0, GRASP_DIM), dtype=np.float32)
    if data.ndim != 2 or data.shape[1] not in (GRASP_DIM, PURE_POSE_DIM):
        raise ValueError(
            f"{context}: expected shape (N, {GRASP_DIM}) or (N, {PURE_POSE_DIM}), got {data.shape}."
        )
    if not np.isfinite(data).all():
        raise ValueError(f"{context}: grasp array contains NaN or Inf.")

    if data.shape[1] == GRASP_DIM:
        _validate_dimension_bounds(data[:, 1], name="widths", context=context)
        _validate_dimension_bounds(data[:, 2], name="heights", context=context)
        _validate_dimension_bounds(data[:, 3], name="depths", context=context)
        _validate_rotations_so3(data[:, 4:13], context=context)
        if scores is not None:
            sc = _broadcast_field(scores, len(data), 1.0)
            _validate_finite_field(sc, name="scores", context=context)
            out = data.copy()
            out[:, 0] = sc
            return np.ascontiguousarray(out, dtype=np.float32)
        return np.ascontiguousarray(data, dtype=np.float32)

    n = len(data)
    sc = _broadcast_field(scores, n, 1.0)
    _validate_finite_field(sc, name="scores", context=context)
    _validate_dimension_bounds(data[:, 0], name="widths", context=context)
    _validate_dimension_bounds(data[:, 1], name="heights", context=context)
    _validate_dimension_bounds(data[:, 2], name="depths", context=context)
    _validate_rotations_so3(data[:, 3:12], context=context)
    return build_grasp_array(
        scores=sc,
        widths=data[:, 0],
        rotations=data[:, 3:12].reshape(n, 3, 3),
        translations=data[:, 12:15],
        heights=data[:, 1],
        depths=data[:, 2],
        orthonormalize=False,
    )


def _resolve_se3_spec(convention: str, frame_spec: GripperFrameSpec | None) -> GripperFrameSpec:
    if convention == "franka":
        return FRANKA_PANDA_SPEC
    if convention == "robotiq":
        return ROBOTIQ_2F85_SPEC
    if convention == "custom":
        if frame_spec is None:
            raise ValueError("convention='custom' requires an explicit `frame_spec`.")
        return frame_spec
    return frame_spec if frame_spec is not None else _IDENTITY_SPEC


def _convert_se3_payload(
    transforms: np.ndarray,
    payload: Mapping[str, Any],
    *,
    convention: str,
    frame_spec: GripperFrameSpec | None,
    context: str,
) -> np.ndarray:
    mats = np.asarray(transforms, dtype=np.float64)
    if mats.size == 0:
        return np.zeros((0, GRASP_DIM), dtype=np.float32)
    if mats.ndim != 3 or mats.shape[1:] != (4, 4):
        raise ValueError(f"{context}: expected SE(3) transforms shape (N, 4, 4), got {mats.shape}.")
    if not np.isfinite(mats).all():
        raise ValueError(f"{context}: transforms contain NaN or Inf.")
    _validate_homogeneous_rows(mats, context=context)
    _validate_rotations_so3(mats[:, :3, :3], context=context)

    n = len(mats)
    if "widths" not in payload or payload["widths"] is None:
        raise ValueError(f"{context}: convention={convention!r} requires a 'widths' array.")
    widths = _broadcast_field(payload["widths"], n, 0.0)
    _validate_dimension_bounds(widths, name="widths", context=context)
    scores = _broadcast_field(payload.get("scores"), n, 1.0)
    _validate_finite_field(scores, name="scores", context=context)
    object_ids = _broadcast_field(payload.get("object_ids"), n, -1.0)
    _validate_finite_field(object_ids, name="object_ids", context=context)

    spec = _resolve_se3_spec(convention, frame_spec)
    heights = _broadcast_field(payload.get("heights"), n, float(spec.height))
    depths = _broadcast_field(payload.get("depths"), n, float(spec.depth))
    _validate_dimension_bounds(heights, name="heights", context=context)
    _validate_dimension_bounds(depths, name="depths", context=context)

    if np.all(depths == depths[0]) and np.all(heights == heights[0]):
        eff_spec = replace(spec, depth=float(depths[0]), height=float(heights[0]))
        return np.ascontiguousarray(
            se3_to_graspnet(mats, scores, widths, spec=eff_spec, object_ids=object_ids),
            dtype=np.float32,
        )

    basis = np.asarray(spec.basis_to_graspnet, dtype=np.float64).reshape(3, 3)
    rots_gn = orthonormalize_rotations(np.matmul(mats[:, :3, :3], basis[None, :, :])).astype(
        np.float64
    )
    trans_gn = (
        mats[:, :3, 3]
        + (float(spec.tip_offset_m) - depths.astype(np.float64)[:, None]) * rots_gn[:, :, 0]
    )
    w_clipped = np.clip(
        widths * float(spec.width_scale) + float(spec.width_pad_m),
        0.0,
        float(spec.max_width),
    )
    return np.ascontiguousarray(
        build_grasp_array(
            scores=scores,
            widths=w_clipped,
            rotations=rots_gn,
            translations=trans_gn,
            heights=heights,
            depths=depths,
            object_ids=object_ids,
            orthonormalize=False,
        ),
        dtype=np.float32,
    )


def _convert_payload(
    payload: Mapping[str, Any],
    *,
    convention: str,
    frame_spec: GripperFrameSpec | None,
    context: str,
) -> np.ndarray:
    if convention == "graspnet":
        if "grasps" in payload and payload["grasps"] is not None:
            return _convert_graspnet_array(
                np.asarray(payload["grasps"]),
                scores=payload.get("scores"),
                context=context,
            )
        for key in ("poses", "transforms"):
            if key in payload and payload[key] is not None:
                return _convert_graspnet_array(
                    np.asarray(payload[key]),
                    scores=payload.get("scores"),
                    context=context,
                )
        raise ValueError(f"{context}: expected 'grasps', 'poses', or 'transforms' key.")

    transforms = payload.get("transforms")
    if transforms is None:
        transforms = payload.get("poses")
    if transforms is None:
        raise ValueError(
            f"{context}: convention={convention!r} requires 'transforms' or 'poses' (N, 4, 4)."
        )
    return _convert_se3_payload(
        np.asarray(transforms),
        payload,
        convention=convention,
        frame_spec=frame_spec,
        context=context,
    )


def _slice_optional_field(payload: Mapping[str, Any], key: str, sl: slice) -> np.ndarray | None:
    val = payload.get(key)
    if val is None:
        return None
    arr = np.asarray(val)
    return arr if arr.ndim == 0 else arr[sl]


def _parse_offsets(raw_offsets: np.ndarray, *, context: str) -> np.ndarray:
    arr = np.asarray(raw_offsets)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError(f"{context}: invalid offsets array with shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{context}: offsets must contain integers, not booleans.")
    if np.issubdtype(arr.dtype, np.integer):
        offsets = arr.astype(np.int64)
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all() or not np.all(arr == np.floor(arr)):
            raise ValueError(f"{context}: offsets must contain exact integer values.")
        offsets = arr.astype(np.int64)
    else:
        raise ValueError(f"{context}: unsupported offsets dtype {arr.dtype}.")
    if int(offsets[0]) != 0:
        raise ValueError(f"{context}: invalid offsets starting at {offsets[0]} (expected 0).")
    if np.any(np.diff(offsets) < 0):
        raise ValueError(f"{context}: offsets must be monotonically non-decreasing.")
    return offsets


def _unpack_with_offsets(
    payload: Mapping[str, Any],
    *,
    convention: str,
    frame_spec: GripperFrameSpec | None,
    expected_frames: int,
    context: str,
) -> list[np.ndarray]:
    offsets = _parse_offsets(payload["offsets"], context=context)
    if len(offsets) - 1 > expected_frames:
        raise ValueError(
            f"{context}: offsets contain {len(offsets) - 1} frames, exceeding expected "
            f"{expected_frames}."
        )

    base_key = (
        "grasps" if "grasps" in payload else ("poses" if "poses" in payload else "transforms")
    )
    if base_key not in payload:
        raise ValueError(f"{context}: missing grasps/poses/transforms array alongside offsets.")
    base_arr = np.asarray(payload[base_key])
    if int(offsets[-1]) != len(base_arr):
        raise ValueError(
            f"{context}: offsets[-1]={offsets[-1]} != {base_key} length {len(base_arr)}."
        )

    frames: list[np.ndarray] = []
    for fid in range(len(offsets) - 1):
        sl = slice(int(offsets[fid]), int(offsets[fid + 1]))
        frame_payload: dict[str, Any] = {base_key: base_arr[sl]}
        for opt_key in _OPTIONAL_FIELDS:
            sliced = _slice_optional_field(payload, opt_key, sl)
            if sliced is not None:
                frame_payload[opt_key] = sliced
        frames.append(
            _convert_payload(
                frame_payload,
                convention=convention,
                frame_spec=frame_spec,
                context=f"{context}[frame {fid}]",
            )
        )
    return frames


def _build_keyed_frame_payload(
    payload: Mapping[str, Any],
    key: str,
    convention: str,
) -> dict[str, Any]:
    primary_key = "grasps" if convention == "graspnet" else "transforms"
    frame_payload: dict[str, Any] = {primary_key: payload[key]}
    for opt_key in _OPTIONAL_FIELDS:
        companion = f"{key}_{opt_key}"
        if companion in payload:
            frame_payload[opt_key] = payload[companion]
    return frame_payload


def _load_npz_frames(
    path: Path,
    *,
    convention: str,
    frame_spec: GripperFrameSpec | None,
    expected_frames: int,
) -> list[np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        payload = {k: data[k] for k in data.files}

    if "offsets" in payload:
        raw_frames = _unpack_with_offsets(
            payload,
            convention=convention,
            frame_spec=frame_spec,
            expected_frames=expected_frames,
            context=str(path),
        )
    else:
        frame_keys = sorted(
            (int(m.group(1)), k) for k in payload if (m := _FRAME_KEY_RE.match(k)) is not None
        )
        if not frame_keys:
            raise ValueError(
                f"{path}: expected 'offsets' with grasps/poses/transforms or 'frame_XXXX' keys."
            )
        raw_frames = [np.zeros((0, GRASP_DIM), dtype=np.float32) for _ in range(expected_frames)]
        for fid, key in frame_keys:
            if not (0 <= fid < expected_frames):
                raise ValueError(
                    f"{path}: frame key {key!r} is out of range [0, {expected_frames - 1}]."
                )
            frame_payload = _build_keyed_frame_payload(payload, key, convention)
            raw_frames[fid] = _convert_payload(
                frame_payload,
                convention=convention,
                frame_spec=frame_spec,
                context=f"{path}[{key}]",
            )
    return _fit_frame_count(raw_frames, expected_frames)


def _load_single_frame_file(
    path: Path,
    *,
    convention: str,
    frame_spec: GripperFrameSpec | None,
) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            payload = {k: data[k] for k in data.files}
        return _convert_payload(
            payload, convention=convention, frame_spec=frame_spec, context=str(path)
        )
    if suffix == ".npy":
        if convention != "graspnet":
            raise ValueError(
                f"{path}: .npy per-frame files only support convention='graspnet' "
                f"(use .npz or .json with 'widths' for convention={convention!r})."
            )
        return _convert_graspnet_array(
            np.load(path, allow_pickle=False), scores=None, context=str(path)
        )
    if suffix == ".json":
        decoded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(decoded, list):
            if convention != "graspnet":
                raise ValueError(f"{path}: JSON list input only supports convention='graspnet'.")
            return _convert_graspnet_array(
                np.asarray(decoded, dtype=np.float32), scores=None, context=str(path)
            )
        if not isinstance(decoded, dict):
            raise ValueError(f"{path}: JSON frame file must be an object or array.")
        return _convert_payload(
            decoded, convention=convention, frame_spec=frame_spec, context=str(path)
        )
    raise ValueError(f"Unsupported frame file extension: {path}")


def _fit_frame_count(frames: list[np.ndarray], expected_frames: int) -> list[np.ndarray]:
    if len(frames) > expected_frames:
        raise ValueError(f"Got {len(frames)} frames, exceeding expected {expected_frames}.")
    if len(frames) < expected_frames:
        pad = [
            np.zeros((0, GRASP_DIM), dtype=np.float32) for _ in range(expected_frames - len(frames))
        ]
        return [*frames, *pad]
    return frames


def _infer_single_scene_id(source: Path, scenes: Sequence[int] | None) -> int:
    if scenes is not None:
        unique = list(dict.fromkeys(int(s) for s in scenes))
        if len(unique) != 1:
            raise ValueError(f"Single-scene import requires exactly one scene ID, got {unique}.")
        return unique[0]
    match = _TRAILING_INT_RE.search(source.stem if source.is_file() else source.name)
    if match is None:
        raise ValueError(
            f"Cannot infer scene ID from {source}; pass scenes=[<scene_id>] explicitly."
        )
    return int(match.group(1))


def _save_imported_shard(
    store: ShardStore,
    *,
    detector: str,
    camera: str,
    split: str,
    scene_id: int,
    frames: list[np.ndarray],
    expected_frames: int,
    overwrite: bool,
) -> Path:
    dst = store.candidate_path(detector, camera, split, scene_id)
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Candidate shard already exists (use overwrite=True): {dst}")
    shard = SceneShard.from_frames(frames, expected_frames=expected_frames)
    return store.save_scene(detector, camera, split, scene_id, shard)


@dataclass(frozen=True)
class _ImportContext:
    store: ShardStore
    detector: str
    camera: str
    split: str
    convention: str
    frame_spec: GripperFrameSpec | None
    expected_frames: int
    overwrite: bool


def _import_frame_dir(
    source: Path,
    ctx: _ImportContext,
    scenes: Sequence[int] | None,
) -> list[Path]:
    scene_id = _infer_single_scene_id(source, scenes)
    frame_files: list[tuple[int, Path]] = []
    seen_fids: dict[int, Path] = {}
    for candidate in sorted(source.iterdir()):
        if not candidate.is_file() or candidate.suffix.lower() not in (".npz", ".npy", ".json"):
            continue
        neg_match = _NEG_TRAILING_INT_RE.search(candidate.stem)
        match = neg_match if neg_match is not None else _TRAILING_INT_RE.search(candidate.stem)
        if match is None:
            continue
        fid = int(match.group(1))
        if fid in seen_fids:
            raise ValueError(
                f"Duplicate frame index {fid}: {seen_fids[fid].name!r} and {candidate.name!r}."
            )
        seen_fids[fid] = candidate
        frame_files.append((fid, candidate))
    if not frame_files:
        raise ValueError(f"No per-frame .npz/.npy/.json files found in {source}.")

    frames = [np.zeros((0, GRASP_DIM), dtype=np.float32) for _ in range(ctx.expected_frames)]
    for fid, fpath in frame_files:
        if fid < 0 or fid >= ctx.expected_frames:
            raise ValueError(
                f"Frame index {fid} in {fpath.name!r} out of range [0, {ctx.expected_frames - 1}]."
            )
        frames[fid] = _load_single_frame_file(
            fpath, convention=ctx.convention, frame_spec=ctx.frame_spec
        )
    return [
        _save_imported_shard(
            ctx.store,
            detector=ctx.detector,
            camera=ctx.camera,
            split=ctx.split,
            scene_id=scene_id,
            frames=frames,
            expected_frames=ctx.expected_frames,
            overwrite=ctx.overwrite,
        )
    ]


def import_external_predictions(  # noqa: PLR0913
    source: str | Path,
    *,
    detector: str,
    camera: str,
    dataset: str = "graspnet1b",
    split: str = "test",
    convention: str = "graspnet",
    frame_spec: GripperFrameSpec | None = None,
    scenes: Sequence[int] | None = None,
    overwrite: bool = False,
    paths: AssetPaths | None = None,
) -> list[Path]:
    """Import external grasp predictions into canonical atomic `SceneShard` `.npz` files."""
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"Import source does not exist: {src}")

    conv = convention.strip().lower()
    if conv not in SUPPORTED_CONVENTIONS:
        raise ValueError(
            f"Unknown pose convention {convention!r}; expected {sorted(SUPPORTED_CONVENTIONS)}."
        )
    if conv == "custom" and frame_spec is None:
        raise ValueError("convention='custom' requires an explicit `frame_spec: GripperFrameSpec`.")

    cam = normalize_camera(camera)
    ds = dataset.strip().lower()
    det = detector.strip().lower()
    asset_paths = paths or load_paths()
    expected_frames = int(get_dataset(ds, paths=asset_paths).spec.frames_per_scene)
    store = ShardStore(asset_paths, dataset=ds)

    if src.is_file():
        if src.suffix.lower() != ".npz":
            raise ValueError(f"Single-file import expects a .npz file, got {src}.")
        scene_id = _infer_single_scene_id(src, scenes)
        frames = _load_npz_frames(
            src, convention=conv, frame_spec=frame_spec, expected_frames=expected_frames
        )
        return [
            _save_imported_shard(
                store,
                detector=det,
                camera=cam,
                split=split,
                scene_id=scene_id,
                frames=frames,
                expected_frames=expected_frames,
                overwrite=overwrite,
            )
        ]

    scene_files = sorted(src.glob("scene_*.npz"))
    if scene_files:
        allowed = {int(s) for s in scenes} if scenes is not None else None
        written: list[Path] = []
        for sf in scene_files:
            match = _TRAILING_INT_RE.search(sf.stem)
            if match is None:
                continue
            sid = int(match.group(1))
            if allowed is not None and sid not in allowed:
                continue
            frames = _load_npz_frames(
                sf, convention=conv, frame_spec=frame_spec, expected_frames=expected_frames
            )
            written.append(
                _save_imported_shard(
                    store,
                    detector=det,
                    camera=cam,
                    split=split,
                    scene_id=sid,
                    frames=frames,
                    expected_frames=expected_frames,
                    overwrite=overwrite,
                )
            )
        if not written:
            raise ValueError(f"No matching scene_*.npz files found in {src} for scenes={scenes}.")
        return written

    ctx = _ImportContext(
        store=store,
        detector=det,
        camera=cam,
        split=split,
        convention=conv,
        frame_spec=frame_spec,
        expected_frames=expected_frames,
        overwrite=overwrite,
    )
    return _import_frame_dir(src, ctx, scenes)
