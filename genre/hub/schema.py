"""Shared archive layout contracts, 46-checkpoint model catalog, and structural validators.

Integrity verification relies strictly on archive member lists, exact byte sizes,
tar readability, and `.npz`/`.pkl`/checkpoint structural checks (never cryptographic digests).
"""

from __future__ import annotations

import io
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO

import numpy as np

from genre.core.paths import (
    GRASPCLUTTER6D_CAMERAS,
    GRASPNET1B_CAMERAS,
    MODELS_CONFIG_DIR,
    normalize_camera,
)
from genre.core.types import GRASP_DIM

MANIFEST_SCHEMA_VERSION = "2.0"
DEFAULT_HF_DATASET_REPO = "jibaoyuan/GenRe-Datasets"
DEFAULT_HF_MODEL_REPO = "jibaoyuan/GenRe-Models"

LICENSE_ID = "MITNC-1.0"
LICENSE_SPDX = "LicenseRef-MITNC-1.0"

DATASET_CARD_RELPATH = "README.md"
MODEL_CARD_RELPATH = "README.md"
LICENSE_RELPATH = "LICENSE"
MODELS_MANIFEST_RELPATH = "metadata/models_manifest.json"
EVAL_BASELINES_RELPATH = "eval_baselines/detector_zoo_ap.json"

MIN_FREE_BUFFER_BYTES = 8 * 1024**3
MIN_FETCH_FREE_BUFFER_BYTES = 512 * 1024**2

SUPPORTED_DATASETS: tuple[str, ...] = ("graspnet1b", "graspclutter6d")
SDF_ARCHIVE_FILENAMES: dict[str, str] = {
    "graspnet1b": "sdf_cache_88objs.tar",
    "graspclutter6d": "sdf_cache_200objs.tar",
}
EXPECTED_SPLIT_COUNTS: dict[str, dict[str, int]] = {
    "graspnet1b": {"train": 100, "test": 90, "sdf_cache": 88},
    "graspclutter6d": {"train": 413, "test": 235, "sdf_cache": 200},
}

_DATASET_ALIASES: dict[str, str] = {
    "graspnet1b": "graspnet1b",
    "graspnet": "graspnet1b",
    "graspclutter6d": "graspclutter6d",
    "gc6d": "graspclutter6d",
}
_CAM_SHORT: dict[str, str] = {"realsense": "rs", "kinect": "kn"}
_NON_NEURAL_MODELS: frozenset[str] = frozenset({"gpg_antipodal"})
ZEROSHOT_MODEL_NAMES: tuple[str, ...] = ("gehgn", "gtg2", "neugraspnet", "pointnetgpd", "giga")

_SPLIT_TOKEN_MAP: dict[str, frozenset[str]] = {
    "all": frozenset({"cand_train", "cand_test", "lbl_train", "lbl_test", "sdf_cache"}),
    "train": frozenset({"cand_train"}),
    "test": frozenset({"cand_test"}),
    "labels": frozenset({"lbl_train", "lbl_test"}),
    "labels_train": frozenset({"lbl_train"}),
    "labels_test": frozenset({"lbl_test"}),
    "sdf": frozenset({"sdf_cache"}),
    "sdf_cache": frozenset({"sdf_cache"}),
}


@dataclass(frozen=True)
class ArchiveSpec:
    """Logical descriptor for one uncompressed `.tar` archive in the dual-dataset contract."""

    dataset: str
    kind: str  # "sdf_cache" | "candidates" | "labels"
    archive_path: str
    detector: str | None = None
    camera: str | None = None
    split: str | None = None
    expected_count: int = 0

    @property
    def category(self) -> str:
        if self.kind == "sdf_cache":
            return "sdf_cache"
        prefix = "cand" if self.kind == "candidates" else "lbl"
        return f"{prefix}_{self.split}"


@dataclass(frozen=True)
class ModelEntry:
    """Catalog entry for one released checkpoint in `jibaoyuan/GenRe-Models`."""

    model: str
    camera: str
    protocol: str
    relpath: str
    source_run: str
    source_filename: str
    note: str = ""

    @property
    def source_relpath(self) -> str:
        """Relative path inside a training `outputs/runs/` directory."""
        return f"{self.source_run}/checkpoints/{self.source_filename}"


def normalize_dataset_name(dataset: str) -> str:
    """Canonicalize dataset name (`graspnet1b` or `graspclutter6d`)."""
    key = dataset.strip().lower()
    if key not in _DATASET_ALIASES:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {list(SUPPORTED_DATASETS)}."
        )
    return _DATASET_ALIASES[key]


def parse_datasets_arg(dataset: str | None) -> list[str]:
    """Resolve `graspnet1b`, `graspclutter6d`, or `both`/`all` into canonical names."""
    if dataset is None:
        return ["graspnet1b"]
    key = dataset.strip().lower()
    if key in ("both", "all"):
        return list(SUPPORTED_DATASETS)
    return [normalize_dataset_name(key)]


def candidate_archive_relpath(dataset: str, detector: str, camera: str, split: str) -> str:
    """Return repo-relative path for a candidate archive."""
    ds = normalize_dataset_name(dataset)
    cam = normalize_camera(camera)
    det = detector.strip().lower()
    sp = split.strip().lower()
    return f"{ds}/candidates/{det}_{cam}_{sp}.tar"


def label_archive_relpath(dataset: str, detector: str, camera: str, split: str) -> str:
    """Return repo-relative path for a label archive (`graspnet1b` or `graspclutter6d`)."""
    ds = normalize_dataset_name(dataset)
    cam = normalize_camera(camera)
    det = detector.strip().lower()
    sp = split.strip().lower()
    return f"{ds}/labels/{det}_{cam}_{sp}.tar"


def sdf_archive_relpath(dataset: str) -> str:
    """Return repo-relative path for a dataset's object SDF cache archive."""
    ds = normalize_dataset_name(dataset)
    return f"{ds}/sdf_cache/{SDF_ARCHIVE_FILENAMES[ds]}"


def manifest_relpath(dataset: str) -> str:
    """Return repo-relative path for a dataset's manifest JSON."""
    ds = normalize_dataset_name(dataset)
    return f"{ds}/metadata/manifest.json"


def _expand_camera_token(token: str, *, ds_key: str | None, all_for_ds: list[str]) -> list[str]:
    if token == "both":
        return list(GRASPNET1B_CAMERAS)
    if token == "all":
        return list(all_for_ds)
    cam = normalize_camera(token)
    if ds_key == "graspnet1b" and cam not in GRASPNET1B_CAMERAS:
        raise ValueError(
            f"Dataset 'graspnet1b' does not support camera {token!r} "
            f"(supported: {list(GRASPNET1B_CAMERAS)})."
        )
    return [cam]


def parse_camera_arg(camera: str | None, *, dataset: str | None = None) -> list[str]:
    """Resolve camera selector (`None`/`both`/`all`, CSV, or alias) into canonical names."""
    ds_key = normalize_dataset_name(dataset) if dataset is not None else None
    all_for_ds = list(GRASPCLUTTER6D_CAMERAS if ds_key == "graspclutter6d" else GRASPNET1B_CAMERAS)
    if camera is None or not camera.strip():
        return all_for_ds
    out: list[str] = []
    for raw_tok in camera.strip().lower().split(","):
        clean = raw_tok.strip()
        if not clean:
            continue
        for cam in _expand_camera_token(clean, ds_key=ds_key, all_for_ds=all_for_ds):
            if cam not in out:
                out.append(cam)
    return out or all_for_ds


def parse_splits_arg(splits: Sequence[str] | str | None) -> set[str]:
    """Resolve split selector tokens into internal archive category keys."""
    if splits is None:
        return set(_SPLIT_TOKEN_MAP["all"])
    tokens: list[str] = []
    items = [splits] if isinstance(splits, str) else list(splits)
    for item in items:
        for tok in str(item).split(","):
            clean = tok.strip().lower()
            if clean:
                tokens.append(clean)
    if not tokens:
        return set(_SPLIT_TOKEN_MAP["all"])
    resolved: set[str] = set()
    for tok in tokens:
        if tok not in _SPLIT_TOKEN_MAP:
            valid = ", ".join(sorted(_SPLIT_TOKEN_MAP))
            raise ValueError(f"Unknown split selector {tok!r}; expected one of: {valid}.")
        resolved.update(_SPLIT_TOKEN_MAP[tok])
    return resolved


def neural_model_names(models_dir: Path | None = None) -> tuple[str, ...]:
    """Return sorted names of all neural scorers from `configs/models/*.yaml`."""
    root = models_dir or MODELS_CONFIG_DIR
    if not root.is_dir():
        raise FileNotFoundError(f"Models config directory not found: {root}")
    names = sorted(p.stem for p in root.glob("*.yaml") if p.stem not in _NON_NEURAL_MODELS)
    if not names:
        raise ValueError(f"No neural model YAMLs discovered in {root}")
    return tuple(names)


def _source_spec(model: str, camera: str, protocol: str) -> tuple[str, str, str]:
    cam_short = _CAM_SHORT[camera]
    if protocol == "generalist":
        run = f"{model}_{cam_short}_80ep"
        if model == "pointnetgpd" and camera == "kinect":
            return run, "final_bn_recal.pt", "BN-recalibrated checkpoint (final_bn_recal.pt)"
        return run, "final.pt", ""
    if protocol == "zeroshot":
        return f"{model}_{cam_short}_zs_80ep", "final.pt", ""
    raise ValueError(f"Unknown model protocol {protocol!r}; expected 'generalist' or 'zeroshot'.")


def release_model_entries(models_dir: Path | None = None) -> list[ModelEntry]:
    """Return the complete 46-checkpoint release catalog (36 generalist + 10 zeroshot)."""
    entries: list[ModelEntry] = []
    cameras = ("realsense", "kinect")
    for model in neural_model_names(models_dir):
        for cam in cameras:
            run, fname, note = _source_spec(model, cam, "generalist")
            entries.append(
                ModelEntry(
                    model=model,
                    camera=cam,
                    protocol="generalist",
                    relpath=f"generalist/{model}_{cam}_generalist.pt",
                    source_run=run,
                    source_filename=fname,
                    note=note,
                )
            )
    for model in ZEROSHOT_MODEL_NAMES:
        for cam in cameras:
            run, fname, note = _source_spec(model, cam, "zeroshot")
            entries.append(
                ModelEntry(
                    model=model,
                    camera=cam,
                    protocol="zeroshot",
                    relpath=f"zeroshot/{model}_{cam}_zeroshot.pt",
                    source_run=run,
                    source_filename=fname,
                    note=note,
                )
            )
    return entries


def _normalize_model_filter(models: Sequence[str] | str | None, valid: set[str]) -> set[str] | None:
    if models is None:
        return None
    items = [models] if isinstance(models, str) else list(models)
    selected: set[str] = set()
    for item in items:
        for tok in str(item).split(","):
            clean = tok.strip().lower()
            if clean:
                selected.add(clean)
    if not selected:
        return None
    unknown = sorted(selected - valid)
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}; available neural models: {sorted(valid)}.")
    return selected


def filter_model_entries(
    models: Sequence[str] | str | None = None,
    camera: str | None = None,
    protocol: str = "generalist",
    *,
    models_dir: Path | None = None,
) -> list[ModelEntry]:
    """Filter the 46-checkpoint release catalog by model name, camera, and protocol."""
    proto = protocol.strip().lower()
    if proto in ("all", "both"):
        allowed_protocols = {"generalist", "zeroshot"}
    elif proto in ("generalist", "zeroshot"):
        allowed_protocols = {proto}
    else:
        raise ValueError(
            f"Unknown protocol {protocol!r}; expected 'generalist', 'zeroshot', or 'all'."
        )

    allowed_cams = set(parse_camera_arg(camera))
    catalog = release_model_entries(models_dir)
    valid_names = {entry.model for entry in catalog}
    model_filter = _normalize_model_filter(models, valid_names)

    return [
        entry
        for entry in catalog
        if entry.protocol in allowed_protocols
        and entry.camera in allowed_cams
        and (model_filter is None or entry.model in model_filter)
    ]


def format_bytes(num_bytes: int | float) -> str:
    """Format a byte count using binary IEC units."""
    val = float(num_bytes)
    if val < 1024:
        return f"{int(val)} B"
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        val /= 1024.0
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}"
    return f"{val:.2f} TiB"


def format_gb_decimal(num_bytes: int | float) -> str:
    """Format a byte count in decimal gigabytes."""
    return f"{float(num_bytes) / 1e9:.2f} GB"


def _existing_ancestor(path: Path) -> Path:
    cur = path.expanduser()
    if not cur.is_absolute():
        cur = Path.cwd() / cur
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def check_disk_space(
    target_dir: str | Path,
    estimated_write_bytes: int,
    *,
    min_free_bytes: int = MIN_FREE_BUFFER_BYTES,
    context: str = "staging pack",
) -> Any:
    """Verify target filesystem has at least `estimated_write_bytes + min_free_bytes` free."""
    probe = _existing_ancestor(Path(target_dir))
    usage = shutil.disk_usage(probe)
    required = max(0, int(estimated_write_bytes)) + max(0, int(min_free_bytes))
    if usage.free < required:
        raise RuntimeError(
            f"Insufficient free disk space for {context} at '{target_dir}' "
            f"(checked mount '{probe}'): available {format_bytes(usage.free)}, "
            f"need {format_bytes(estimated_write_bytes)} + {format_bytes(min_free_bytes)} "
            f"safety reserve = {format_bytes(required)}."
        )
    return usage


def estimate_tar_bytes(file_sizes: Sequence[int]) -> int:
    """Conservative upper-bound byte estimate for an uncompressed POSIX/PAX `.tar` archive."""
    total = 0
    for sz in file_sizes:
        data_blocks = ((int(sz) + 511) // 512) * 512
        total += 1536 + data_blocks
    return total + 10240


def dataset_frames_per_scene(dataset: str) -> int:
    """Return expected frames per scene from the registered dataset backend."""
    from genre.core.registry import get_dataset

    return int(get_dataset(normalize_dataset_name(dataset)).spec.frames_per_scene)


def _safe_relpath(relpath: str) -> Path:
    """Validate and normalize a relative POSIX/archive path, blocking traversal."""
    if not relpath or "\x00" in relpath or relpath.startswith(("/", "\\")):
        raise ValueError(f"Path traversal blocked: {relpath!r}")
    if PureWindowsPath(relpath).drive:
        raise ValueError(f"Path traversal blocked: {relpath!r}")
    parts = PurePosixPath(relpath.replace("\\", "/")).parts
    if not parts or any(part in ("..", "") for part in parts):
        raise ValueError(f"Path traversal blocked: {relpath!r}")
    return Path(*parts)


def is_safe_member_path(name: str) -> bool:
    """Reject empty, absolute, or parent-traversing tar member names."""
    try:
        _safe_relpath(name)
    except ValueError:
        return False
    return True


def _check_finite_offsets(offsets: np.ndarray, tag: str, expected_frames: int | None) -> None:
    if offsets.ndim != 1 or offsets.shape[0] < 2:
        raise ValueError(f"Candidate shard {tag} invalid offsets shape {offsets.shape}")
    if expected_frames is not None and offsets.shape != (expected_frames + 1,):
        raise ValueError(
            f"Candidate shard {tag} offsets shape {offsets.shape}, "
            f"expected ({expected_frames + 1},)"
        )
    if offsets.dtype != np.int32:
        raise ValueError(f"Candidate shard {tag} offsets dtype {offsets.dtype}, expected int32")
    if int(offsets[0]) != 0:
        raise ValueError(f"Candidate shard {tag} offsets[0]={offsets[0]}, expected 0")
    if np.any(np.diff(offsets) < 0):
        raise ValueError(f"Candidate shard {tag} offsets are not monotonically non-decreasing")


def validate_candidate_npz(
    source: Path | BinaryIO,
    *,
    expected_frames: int | None = None,
    label: str = "",
) -> dict[str, int]:
    """Validate candidate `SceneShard` `.npz` keys, shapes, dtypes, and offsets invariant."""
    tag = label or (str(source) if isinstance(source, Path) else "<stream>")
    with np.load(source, allow_pickle=False) as data:
        missing = {"grasps", "offsets"} - set(data.files)
        if missing:
            raise ValueError(f"Candidate shard {tag} missing keys: {sorted(missing)}")
        offsets = data["offsets"]
        grasps = data["grasps"]
        _check_finite_offsets(offsets, tag, expected_frames)
        if grasps.ndim != 2 or grasps.shape[1] != GRASP_DIM:
            raise ValueError(
                f"Candidate shard {tag} invalid grasps shape {grasps.shape}, "
                f"expected (M, {GRASP_DIM})"
            )
        if grasps.dtype != np.float32:
            raise ValueError(
                f"Candidate shard {tag} invalid grasps dtype {grasps.dtype}, expected float32"
            )
        num_grasps = int(grasps.shape[0])
        if int(offsets[-1]) != num_grasps:
            raise ValueError(
                f"Candidate shard {tag} offsets[-1]={int(offsets[-1])} != len(grasps)={num_grasps}"
            )
    return {"num_grasps": num_grasps, "num_frames": int(offsets.shape[0]) - 1}


def _check_array_spec(data: Any, key: str, shape: tuple[int, ...], dtype: Any, tag: str) -> None:
    arr = data[key]
    if arr.shape != shape or arr.dtype != dtype:
        raise ValueError(
            f"Label shard {tag} invalid {key} shape/dtype: {arr.shape}/{arr.dtype} "
            f"(expected {shape}/{np.dtype(dtype)})"
        )


def validate_label_npz(source: Path | BinaryIO, *, label: str = "") -> dict[str, Any]:
    """Validate `LabelShard` `.npz` required and optional L1 keys, shapes, and dtypes."""
    tag = label or (str(source) if isinstance(source, Path) else "<stream>")
    with np.load(source, allow_pickle=False) as data:
        keys = set(data.files)
        missing = {"mu_min", "collision", "empty", "object_id"} - keys
        if missing:
            raise ValueError(f"Label shard {tag} missing keys: {sorted(missing)}")
        mu_min = data["mu_min"]
        if mu_min.ndim != 1 or mu_min.dtype != np.float32:
            raise ValueError(
                f"Label shard {tag} invalid mu_min shape/dtype: {mu_min.shape}/{mu_min.dtype}"
            )
        n = int(mu_min.shape[0])
        _check_array_spec(data, "collision", (n,), np.bool_, tag)
        _check_array_spec(data, "empty", (n,), np.bool_, tag)
        _check_array_spec(data, "object_id", (n,), np.int8, tag)

        l1_specs = {
            "mu_exact": np.float32,
            "collision_type": np.uint8,
            "collision_pts": np.uint16,
            "closed_width": np.float16,
        }
        present_l1 = 0
        for field_name, expected_dtype in l1_specs.items():
            if field_name in keys:
                _check_array_spec(data, field_name, (n,), expected_dtype, tag)
                present_l1 += 1
        pos_6level = int(np.sum((mu_min > 0.0) & (~data["collision"]) & (~data["empty"])))
    return {
        "num_grasps": n,
        "pos_6level": pos_6level,
        "has_l1": present_l1 == len(l1_specs),
    }


def validate_sdf_pkl(
    source: Path | BinaryIO,
    *,
    size_bytes: int | None = None,
    label: str = "",
) -> dict[str, int]:
    """Validate that an SDF cache `.pkl` file is non-empty and starts with a pickle opcode."""
    if isinstance(source, Path):
        tag = label or str(source)
        st_size = source.stat().st_size if size_bytes is None else int(size_bytes)
        if st_size <= 0:
            raise ValueError(f"SDF cache file {tag} is empty (0 bytes)")
        with source.open("rb") as fh:
            header = fh.read(16)
    else:
        tag = label or "<stream>"
        header = source.read(16)
        st_size = len(header) if size_bytes is None else int(size_bytes)
        if st_size <= 0 or not header:
            raise ValueError(f"SDF cache stream {tag} is empty")

    is_binary = len(header) >= 2 and header[0] == 0x80 and 2 <= header[1] <= 5
    is_legacy = len(header) >= 1 and header[0] in (0x28, 0x5D, 0x7D, 0x63, 0x49, 0x53, 0x56, 0x4E)
    if not (is_binary or is_legacy):
        raise ValueError(f"SDF cache file {tag} lacks a valid pickle header: {header[:4]!r}")
    return {"size_bytes": st_size}


def validate_member_stream(
    kind: str,
    stream: BinaryIO,
    *,
    size_bytes: int,
    member_name: str,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    """Validate an archive member stream according to archive `kind`."""
    if kind == "sdf_cache":
        return validate_sdf_pkl(stream, size_bytes=size_bytes, label=member_name)
    buf = io.BytesIO(stream.read())
    if kind == "candidates":
        return validate_candidate_npz(buf, expected_frames=expected_frames, label=member_name)
    if kind == "labels":
        return validate_label_npz(buf, label=member_name)
    raise ValueError(f"Unknown archive kind {kind!r} for member {member_name!r}")


def validate_checkpoint_pt(path: str | Path) -> dict[str, Any]:
    """Validate a PyTorch checkpoint file structurally without modifying weights."""
    import torch

    ck_path = Path(path)
    if not ck_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ck_path}")
    size_bytes = ck_path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Checkpoint is empty (0 bytes): {ck_path}")
    payload = torch.load(ck_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError(f"Checkpoint {ck_path} must decode to a non-empty mapping.")
    state_dict: Mapping[str, Any] | None = None
    for key in ("state_dict", "model_state", "model"):
        val = payload.get(key)
        if isinstance(val, Mapping):
            state_dict = val
            break
    if state_dict is None:
        if all(isinstance(v, torch.Tensor) for v in payload.values()):
            state_dict = payload
        else:
            raise ValueError(
                f"Checkpoint {ck_path} missing state_dict mapping (keys: {sorted(payload.keys())})."
            )
    if not state_dict:
        raise ValueError(f"Checkpoint {ck_path} contains an empty state_dict.")
    num_params = sum(int(v.numel()) for v in state_dict.values() if isinstance(v, torch.Tensor))
    return {
        "size_bytes": size_bytes,
        "top_keys": sorted(str(k) for k in payload),
        "strict_keys_count": len(state_dict),
        "num_tensors": sum(1 for v in state_dict.values() if isinstance(v, torch.Tensor)),
        "num_elements": num_params,
        "scorer_name": str(payload["scorer_name"]) if "scorer_name" in payload else None,
        "mode": str(payload["mode"]) if "mode" in payload else None,
    }


def validate_alpha_value(val: Any, *, context: str = "alpha") -> float:
    """Validate that a fusion weight is a finite float in `[0.0, 1.0]`."""
    if isinstance(val, bool):
        raise ValueError(f"Invalid {context}={val!r}; expected float in [0.0, 1.0].")
    fval = float(val)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"Invalid {context}={val!r}; expected finite float in [0.0, 1.0].")
    return fval


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Atomically write UTF-8 text via a sibling temporary file and `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target
