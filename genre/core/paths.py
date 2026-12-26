"""Explicit path resolution and shared domain constants for GenRe."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_configs_dir() -> Path:
    repo_cfg = REPO_ROOT / "configs"
    if (repo_cfg / "paths.yaml").is_file():
        return repo_cfg
    share_cfg = Path(sys.prefix) / "share" / "genre" / "configs"
    if (share_cfg / "paths.yaml").is_file():
        return share_cfg
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "share" / "genre" / "configs"
        if (candidate / "paths.yaml").is_file():
            return candidate
    return repo_cfg


def resolve_license_file() -> Path | None:
    """Locate the repository or wheel-installed `LICENSE` file."""
    candidates = [
        REPO_ROOT / "LICENSE",
        Path(sys.prefix) / "share" / "genre" / "LICENSE",
        *(parent / "share" / "genre" / "LICENSE" for parent in Path(__file__).resolve().parents),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


CONFIGS_DIR = _resolve_configs_dir()
DEFAULT_PATHS_YAML = CONFIGS_DIR / "paths.yaml"
DETECTORS_CONFIG_DIR = CONFIGS_DIR / "detectors"
MODELS_CONFIG_DIR = CONFIGS_DIR / "models"
PROTOCOLS_CONFIG_DIR = CONFIGS_DIR / "protocols"
THIRD_PARTY_DIR = REPO_ROOT / "genre" / "third_party"
EXTERNAL_DIR = REPO_ROOT / "external"
PATCHES_DIR = REPO_ROOT / "patches"

DEFAULT_ASSETS_ROOT = "data/genre-assets"

GRASPNET1B_CAMERAS: tuple[str, ...] = ("realsense", "kinect")
GRASPCLUTTER6D_CAMERAS: tuple[str, ...] = ("realsense", "kinect", "d415", "zivid")
SUPPORTED_CAMERAS: tuple[str, ...] = ("realsense", "kinect", "d415", "zivid")

CAMERA_ALIASES: dict[str, str] = {
    "rs": "realsense",
    "realsense": "realsense",
    "d435": "realsense",
    "realsense-d435": "realsense",
    "realsense_d435": "realsense",
    "kn": "kinect",
    "kinect": "kinect",
    "azure-kinect": "kinect",
    "azure_kinect": "kinect",
    "d415": "d415",
    "realsense-d415": "d415",
    "realsense_d415": "d415",
    "zivid": "zivid",
    "zivid2": "zivid",
    "zivid-2": "zivid",
    "zivid_2": "zivid",
    "zv": "zivid",
}

# GraspNet-1B 100-scene training median camera distances (m) used for zero-retrain
# per-frame camera-distance centering (`t_center = clamp(d_src + (||t|| - med), 0.25, 0.65)`).
# Additional GraspClutter6D sensors (`d415`, `zivid`) default to the RealSense source anchor.
DEFAULT_CAMERA_DISTANCE_ANCHORS: dict[str, float] = {
    "realsense": 0.4155,
    "kinect": 0.4381,
    "d415": 0.4155,
    "zivid": 0.4155,
}
CENTER_T_NORM_CLAMP: tuple[float, float] = (0.25, 0.65)

GRASPNET1B_SPLIT_SCENES: dict[str, list[int]] = {
    "train": list(range(0, 100)),
    "test": list(range(100, 190)),
    "test_seen": list(range(100, 130)),
    "test_similar": list(range(130, 160)),
    "test_novel": list(range(160, 190)),
}


def normalize_camera(camera: str) -> str:
    """Canonicalize camera aliases into `realsense`, `kinect`, `d415`, or `zivid`."""
    key = camera.strip().lower()
    if key not in CAMERA_ALIASES:
        raise ValueError(
            f"Unknown camera {camera!r}; expected realsense/rs/d435, "
            "kinect/kn/azure-kinect, d415/realsense-d415, or zivid/zivid2/zv."
        )
    return CAMERA_ALIASES[key]


def dataset_cameras(dataset: str) -> tuple[str, ...]:
    """Return the canonical camera sensors supported by `dataset`."""
    key = dataset.strip().lower()
    if key in ("graspclutter6d", "gc6d"):
        return GRASPCLUTTER6D_CAMERAS
    return GRASPNET1B_CAMERAS


def format_alpha_key(alpha: float) -> str:
    """Format a fusion weight losslessly (`1.0` -> `'1.0'`, `0.12` -> `'0.12'`)."""
    text = f"{float(alpha):.6f}".rstrip("0")
    return f"{text}0" if text.endswith(".") else text


def default_camera_distance_anchor(camera: str) -> float:
    """Return the source-domain training median camera distance (m) for `camera`."""
    return DEFAULT_CAMERA_DISTANCE_ANCHORS[normalize_camera(camera)]


def resolve_third_party_dir(rel_subpath: str | Path) -> Path:
    """Resolve a vendored directory under `genre/third_party/`, falling back to `external/`."""
    sub = Path(rel_subpath)
    if sub.is_absolute():
        raise ValueError(f"Expected relative subpath, got {rel_subpath!r}")
    for root in (THIRD_PARTY_DIR, EXTERNAL_DIR):
        candidate = root / sub
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Third-party directory {str(sub)!r} not found under {THIRD_PARTY_DIR} or {EXTERNAL_DIR}"
    )


def parse_scenes(
    spec: Iterable[str | int] | None,
    *,
    default_scenes: Iterable[int] | None = None,
    split: str = "test",
) -> list[int]:
    """Parse scene IDs from ints, `scene_0100`, `100-105`, or comma-separated strings."""
    if spec is None:
        if default_scenes is not None:
            return sorted(set(int(s) for s in default_scenes))
        return list(GRASPNET1B_SPLIT_SCENES[split])

    scenes: list[int] = []
    for item in spec:
        if isinstance(item, int):
            scenes.append(item)
            continue
        for token in str(item).split(","):
            clean = token.strip().replace("scene_", "")
            if not clean:
                continue
            if "-" in clean:
                lo, hi = clean.split("-", 1)
                scenes.extend(range(int(lo), int(hi) + 1))
            else:
                scenes.append(int(clean))
    return sorted(set(scenes))


@dataclass(frozen=True)
class AssetPaths:
    """Explicit asset roots for GenRe datasets, shards, caches, and checkpoints."""

    assets_root: Path
    graspnet_root: Path
    graspclutter6d_root: Path
    checkpoints_dir: Path
    sdf_cache_dir: Path
    candidates_dir: Path
    labels_dir: Path
    eval_cache_dir: Path

    def dataset_root(self, dataset: str = "graspnet1b") -> Path:
        """Return raw dataset root directory for `dataset`."""
        name = dataset.strip().lower()
        if name == "graspnet1b":
            return self.graspnet_root
        if name == "graspclutter6d":
            return self.graspclutter6d_root
        return self.assets_root / name

    def dataset_candidates_dir(self, dataset: str = "graspnet1b") -> Path:
        """Return candidate shard directory for `dataset`."""
        name = dataset.strip().lower()
        if name == "graspnet1b":
            nested = self.assets_root / "graspnet1b" / "candidates"
            if nested.is_dir() and not self.candidates_dir.is_dir():
                return nested
            return self.candidates_dir
        if name == "graspclutter6d":
            env_val = os.environ.get("GENRE_GC6D_CANDIDATES_DIR")
            if env_val:
                return _expand(env_val, {"assets_root": str(self.assets_root)})
        return self.assets_root / name / "candidates"

    def dataset_labels_dir(self, dataset: str = "graspnet1b") -> Path:
        """Return L1 label shard directory for `dataset`."""
        name = dataset.strip().lower()
        if name == "graspnet1b":
            nested = self.assets_root / "graspnet1b" / "labels"
            if nested.is_dir() and not self.labels_dir.is_dir():
                return nested
            return self.labels_dir
        return self.assets_root / name / "labels"

    def dataset_sdf_cache_dir(self, dataset: str = "graspnet1b") -> Path:
        """Return object SDF cache directory for `dataset`."""
        name = dataset.strip().lower()
        if name == "graspnet1b":
            nested = self.assets_root / "graspnet1b" / "sdf_cache"
            if nested.is_dir() and not self.sdf_cache_dir.is_dir():
                return nested
            return self.sdf_cache_dir
        if name == "graspclutter6d":
            env_val = os.environ.get("GENRE_GC6D_SDF_CACHE_DIR")
            if env_val:
                return _expand(env_val, {"assets_root": str(self.assets_root)})
        return self.assets_root / name / "sdf_cache"

    def candidate_shard(
        self,
        detector: str,
        camera: str,
        split: str,
        scene_id: int,
        *,
        dataset: str = "graspnet1b",
    ) -> Path:
        """Return `.npz` path for one scene's candidate shard."""
        cam = normalize_camera(camera)
        return (
            self.dataset_candidates_dir(dataset)
            / detector
            / cam
            / split
            / f"scene_{scene_id:04d}.npz"
        )

    def label_shard(
        self,
        detector: str,
        camera: str,
        scene_id: int,
        split: str = "train",
        *,
        dataset: str = "graspnet1b",
    ) -> Path:
        """Return `.npz` path for one scene's L1 label shard."""
        cam = normalize_camera(camera)
        return (
            self.dataset_labels_dir(dataset) / detector / cam / split / f"scene_{scene_id:04d}.npz"
        )


def _expand(value: str | Path, variables: dict[str, str] | None = None) -> Path:
    text = str(value)
    if variables:
        for key, val in variables.items():
            text = text.replace(f"${{{key}}}", val)
    path = Path(os.path.expandvars(text)).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path)


def _resolve_field(
    raw: dict[str, str],
    variables: dict[str, str],
    key: str,
    env_key: str,
    default_path: Path,
    override: str | Path | None = None,
) -> Path:
    if override is not None:
        return _expand(override, variables)
    env_val = os.environ.get(env_key)
    if env_val:
        return _expand(env_val, variables)
    cfg_val = raw.get(key)
    if cfg_val:
        return _expand(str(cfg_val), variables)
    return default_path


def load_paths(
    config_path: str | Path | None = None,
    *,
    assets_root: str | Path | None = None,
    graspnet_root: str | Path | None = None,
    graspclutter6d_root: str | Path | None = None,
) -> AssetPaths:
    """Resolve `AssetPaths` from CLI overrides, environment variables, and `configs/paths.yaml`."""
    cfg_file = Path(config_path or os.environ.get("GENRE_PATHS_YAML", DEFAULT_PATHS_YAML))
    raw: dict[str, str] = {}
    if cfg_file.is_file():
        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = {str(k): str(v) for k, v in loaded.items() if v is not None}

    root_raw = (
        assets_root
        or os.environ.get("GENRE_ASSETS_ROOT")
        or raw.get("assets_root")
        or DEFAULT_ASSETS_ROOT
    )
    resolved_root = _expand(root_raw)
    variables = {"assets_root": str(resolved_root)}

    return AssetPaths(
        assets_root=resolved_root,
        graspnet_root=_resolve_field(
            raw,
            variables,
            "graspnet_root",
            "GENRE_GRASPNET_ROOT",
            resolved_root / "graspnet",
            graspnet_root,
        ),
        graspclutter6d_root=_resolve_field(
            raw,
            variables,
            "graspclutter6d_root",
            "GENRE_GRASPCLUTTER6D_ROOT",
            resolved_root / "graspclutter6d",
            graspclutter6d_root,
        ),
        checkpoints_dir=_resolve_field(
            raw,
            variables,
            "checkpoints_dir",
            "GENRE_CHECKPOINTS_DIR",
            resolved_root / "checkpoints",
        ),
        sdf_cache_dir=_resolve_field(
            raw, variables, "sdf_cache_dir", "GENRE_SDF_CACHE_DIR", resolved_root / "sdf_cache"
        ),
        candidates_dir=_resolve_field(
            raw, variables, "candidates_dir", "GENRE_CANDIDATES_DIR", resolved_root / "candidates"
        ),
        labels_dir=_resolve_field(
            raw, variables, "labels_dir", "GENRE_LABELS_DIR", resolved_root / "labels"
        ),
        eval_cache_dir=_resolve_field(
            raw, variables, "eval_cache_dir", "GENRE_EVAL_CACHE_DIR", resolved_root / "eval_cache"
        ),
    )
