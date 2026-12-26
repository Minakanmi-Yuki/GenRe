"""Official GraspClutter6D raw RGB-D & CAD asset downloader and selective 7-Zip extractor.

Downloads official archives from ``GraspClutter6D/GraspClutter6D`` on Hugging Face Hub
(honoring ``HF_ENDPOINT`` mirrors and ``HF_TOKEN``), validates 7-Zip archive member paths
against traversal, selectively extracts requested splits/cameras via ``7zz``/``7z``/``7za``,
and verifies extracted scenes and CAD assets without cryptographic digests.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genre.core.paths import (
    GRASPCLUTTER6D_CAMERAS,
    GRASPNET1B_CAMERAS,
    AssetPaths,
    load_paths,
    normalize_camera,
)
from genre.datasets.graspclutter6d import GC6D_ENV_SPLITS
from genre.kernels.ap_eval.gc6d import GC6D_NUM_VIEWS, NUM_GC6D_OBJECTS, camera_to_img_offset

from .schema import (
    MIN_FETCH_FREE_BUFFER_BYTES,
    _existing_ancestor,
    check_disk_space,
    is_safe_member_path,
)

DEFAULT_GC6D_RAW_REPO = "GraspClutter6D/GraspClutter6D"
GC6D_SPLIT_INFO_ARCHIVE = "split_info.7z"
GC6D_SCENE_ARCHIVE_PARTS: tuple[str, ...] = (
    "scenes.7z.001",
    "scenes.7z.002",
    "scenes.7z.003",
    "scenes.7z.004",
    "scenes.7z.005",
)
GC6D_CAD_MODELS_ARCHIVE = "models_m.7z"
GC6D_DEX_MODELS_ARCHIVE = "dex_models.7z"

GC6D_ARCHIVE_BYTES: dict[str, int] = {
    "split_info.7z": 11_878,
    "scenes.7z.001": 48_318_382_080,
    "scenes.7z.002": 48_318_382_080,
    "scenes.7z.003": 48_318_382_080,
    "scenes.7z.004": 48_318_382_080,
    "scenes.7z.005": 10_097_323_420,
    "models_m.7z": 1_331_586_734,
    "dex_models.7z": 2_651_154_234,
}
_EXPECTED_SPLIT_SCENE_COUNTS: dict[str, int] = {"test": 235, "train": 413, "all": 648}
_EST_SCENE_BYTES_WITH_RGB = 220 * 1024**2
_EST_SCENE_BYTES_NO_RGB = 65 * 1024**2
_EST_MODELS_M_UNPACKED = 2 * 1024**3
_EST_DEX_MODELS_UNPACKED = 14 * 1024**3
_GC6D_RAW_OPTS = frozenset(
    {
        "include_models",
        "include_dex_models",
        "clean_cache",
        "overwrite",
        "scenes",
        "repo_id",
        "from_staging",
        "token",
        "endpoint",
    }
)


def _require_hf_download() -> Any:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Downloading raw GraspClutter6D from Hugging Face Hub requires "
            '`huggingface_hub>=0.23`. Install it via `pip install -e ".[hub]"`.'
        ) from exc
    return hf_hub_download


def find_7z_binary() -> str:
    """Locate a 7-Zip extractor binary (`7zz`, `7z`, or `7za`) on PATH."""
    for name in ("7zz", "7z", "7za"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError(
        "7-Zip (`7zz`, `7z`, or `7za`) is required to extract official GraspClutter6D `.7z` "
        "archives. Install via `apt-get install -y p7zip-full`, "
        "`conda install -c conda-forge p7zip`, or `brew install sevenzip`."
    )


def normalize_gc6d_raw_split(split: str | None) -> str:
    """Validate and canonicalize raw GraspClutter6D split (`test` | `train` | `all`)."""
    if split is None:
        return "test"
    key = split.strip().lower()
    if key not in ("test", "train", "all"):
        raise ValueError(
            f"Unknown GraspClutter6D raw split {split!r}; expected 'test', 'train', or 'all'."
        )
    return key


def parse_gc6d_raw_cameras(camera: str | None) -> tuple[str, ...]:
    """Parse camera selector into canonical GraspClutter6D camera tuple."""
    if camera is None:
        return GRASPCLUTTER6D_CAMERAS
    key = camera.strip().lower()
    if not key or key == "all":
        return GRASPCLUTTER6D_CAMERAS
    if key == "both":
        return GRASPNET1B_CAMERAS
    cams: list[str] = []
    for tok in key.split(","):
        clean = tok.strip()
        if not clean:
            continue
        if clean == "all":
            return GRASPCLUTTER6D_CAMERAS
        if clean == "both":
            for c in GRASPNET1B_CAMERAS:
                if c not in cams:
                    cams.append(c)
            continue
        norm = normalize_camera(clean)
        if norm not in cams:
            cams.append(norm)
    return tuple(cams) if cams else GRASPCLUTTER6D_CAMERAS


def _read_split_json(path: Path) -> list[int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return sorted({int(item) for item in raw})


def load_gc6d_split_scene_ids(dest: Path, split: str) -> list[int]:
    """Load official GraspClutter6D scene IDs for `test`, `train`, or `all` from `split_info/`."""
    sp = normalize_gc6d_raw_split(split)
    split_dir = Path(dest) / "split_info"
    test_file = split_dir / "grasp_test_scene_ids.json"
    train_file = split_dir / "grasp_train_scene_ids.json"
    if sp == "test":
        return _read_split_json(test_file) if test_file.is_file() else list(GC6D_ENV_SPLITS["test"])
    if sp == "train":
        if not train_file.is_file():
            raise FileNotFoundError(f"Missing GraspClutter6D split file: {train_file}")
        return _read_split_json(train_file)
    if not (train_file.is_file() and test_file.is_file()):
        raise FileNotFoundError(
            f"Missing GraspClutter6D split files under {split_dir} "
            "(expected grasp_train_scene_ids.json and grasp_test_scene_ids.json)."
        )
    return sorted({*_read_split_json(train_file), *_read_split_json(test_file)})


def build_gc6d_extract_patterns(
    scene_ids: Sequence[int] | None,
    *,
    cameras: Sequence[str],
    include_rgb: bool = False,
) -> list[str] | None:
    """Build 7-Zip `-i@` include patterns for selected scenes, cameras, and RGB mode."""
    cams = tuple(dict.fromkeys(normalize_camera(c) for c in cameras))
    all_cams = set(cams) == set(GRASPCLUTTER6D_CAMERAS)
    if scene_ids is None and all_cams and include_rgb:
        return None
    if scene_ids is None:
        raise ValueError(
            "Explicit `scene_ids` are required for filtered GraspClutter6D extraction."
        )

    patterns: list[str] = []
    for sid in sorted({int(s) for s in scene_ids}):
        prefix = f"scenes/{sid:06d}"
        patterns.append(f"{prefix}/*.json")
        if all_cams:
            patterns.append(f"{prefix}/depth/*")
            patterns.append(f"{prefix}/label/*")
            if include_rgb:
                patterns.append(f"{prefix}/rgb/*")
            continue
        for cam in cams:
            offset = camera_to_img_offset(cam)
            for fid in range(GC6D_NUM_VIEWS):
                img_id = fid * 4 + offset
                patterns.append(f"{prefix}/depth/{img_id:06d}.png")
                patterns.append(f"{prefix}/label/{img_id:06d}.png")
                if include_rgb:
                    patterns.append(f"{prefix}/rgb/{img_id:06d}.*")
    return patterns


def _audit_7z_member_paths(archive_path: Path, sevenzip_bin: str) -> None:
    """Inspect 7-Zip header member list and reject absolute or parent-traversing paths."""
    proc = subprocess.run(
        [sevenzip_bin, "l", "-slt", str(archive_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-400:]
        raise RuntimeError(f"7-Zip failed to list archive {archive_path}: {detail}")

    in_members = False
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped == "----------":
            in_members = True
            continue
        if in_members and stripped.startswith("Path = "):
            member = stripped.removeprefix("Path = ").strip()
            if member and not is_safe_member_path(member):
                raise ValueError(f"Unsafe path in 7-Zip archive {archive_path.name}: {member!r}")


def extract_7z_archive(
    archive_path: Path,
    dest_dir: Path,
    *,
    include_patterns: Sequence[str] | None = None,
    workers: int = 8,
    sevenzip_bin: str | None = None,
) -> None:
    """Safely extract a `.7z` (or `.7z.001` multi-volume) archive into `dest_dir`."""
    exe = sevenzip_bin or find_7z_binary()
    _audit_7z_member_paths(archive_path, exe)
    dest_dir.mkdir(parents=True, exist_ok=True)

    list_file: Path | None = None
    try:
        cmd = [exe, "x", str(archive_path), f"-o{dest_dir}", f"-mmt={max(1, int(workers))}", "-y"]
        if include_patterns is not None:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=".gc6d_7z_list_",
                suffix=".txt",
                delete=False,
            ) as fh:
                fh.write("\n".join(include_patterns) + "\n")
                list_file = Path(fh.name)
            cmd.append(f"-i@{list_file}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-600:]
            raise RuntimeError(
                f"7-Zip extraction failed for {archive_path.name} (rc={proc.returncode}): {detail}"
            )
    finally:
        if list_file is not None:
            list_file.unlink(missing_ok=True)


def verify_gc6d_raw_scenes(
    dest: Path,
    *,
    cameras: Sequence[str],
    scene_ids: Sequence[int],
    include_rgb: bool = False,
) -> dict[str, int]:
    """Verify extracted GraspClutter6D scene files per camera (zero-hash file checks)."""
    scenes_root = Path(dest) / "scenes"
    cams = tuple(dict.fromkeys(normalize_camera(c) for c in cameras))
    counts: dict[str, int] = {}
    for cam in cams:
        offset = camera_to_img_offset(cam)
        ok = 0
        for sid in scene_ids:
            sdir = scenes_root / f"{int(sid):06d}"
            depth_dir = sdir / "depth"
            if not (
                (sdir / "scene_camera.json").is_file()
                and (sdir / "scene_gt.json").is_file()
                and depth_dir.is_dir()
            ):
                continue
            depth_ok = all(
                (depth_dir / f"{fid * 4 + offset:06d}.png").is_file()
                for fid in range(GC6D_NUM_VIEWS)
            )
            if not depth_ok:
                continue
            if include_rgb:
                rgb_dir = sdir / "rgb"
                rgb_ok = rgb_dir.is_dir() and all(
                    (rgb_dir / f"{fid * 4 + offset:06d}.png").is_file()
                    or (rgb_dir / f"{fid * 4 + offset:06d}.jpg").is_file()
                    for fid in range(GC6D_NUM_VIEWS)
                )
                if not rgb_ok:
                    continue
            ok += 1
        counts[cam] = ok
    return counts


def verify_gc6d_models(dest: Path, *, include_dex: bool = False) -> dict[str, int]:
    """Verify extracted 200-object GraspClutter6D CAD meshes (`models_m/`) and optional Dex-Net."""
    root = Path(dest)
    models_dir = root / "models_m"
    models_present = sum(
        1
        for oid in range(1, NUM_GC6D_OBJECTS + 1)
        if (p := models_dir / f"obj_{oid:06d}.ply").is_file() and p.stat().st_size > 0
    )
    out: dict[str, int] = {"models_present": models_present, "expected": NUM_GC6D_OBJECTS}
    if include_dex:
        dex_dir = root / "dex_models"
        out["dex_models_present"] = sum(
            1
            for oid in range(1, NUM_GC6D_OBJECTS + 1)
            if (p := dex_dir / f"obj_{oid:06d}.pkl").is_file() and p.stat().st_size > 0
        )
    return out


def _clean_hf_cache_file(cached_path: Path) -> None:
    try:
        resolved = cached_path.resolve() if cached_path.is_symlink() else cached_path
        if cached_path.is_symlink():
            cached_path.unlink(missing_ok=True)
        if resolved.is_file() and ("blobs" in resolved.parts or "huggingface" in str(resolved)):
            resolved.unlink(missing_ok=True)
    except OSError:
        pass


def _hf_cache_root() -> Path:
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        return Path(hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _is_archive_cached(repo_id: str, filename: str, cache_root: Path) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            cache_dir=cache_root,
            repo_type="dataset",
        )
    except Exception:
        return False
    return isinstance(hit, str) and bool(hit)


def _remaining_download_bytes(
    req: _GC6DRawRequest,
    archives: Sequence[str],
    cache_root: Path,
) -> int:
    return sum(
        GC6D_ARCHIVE_BYTES[name]
        for name in archives
        if req.overwrite or not _is_archive_cached(req.repo_id, name, cache_root)
    )


def _same_filesystem(path_a: Path, path_b: Path) -> bool:
    return os.stat(_existing_ancestor(path_a)).st_dev == os.stat(_existing_ancestor(path_b)).st_dev


def _check_extract_and_cache_disk_space(
    req: _GC6DRawRequest,
    *,
    unpacked_bytes: int,
    archives: Sequence[str],
    context: str,
) -> None:
    if req.from_staging is not None:
        check_disk_space(
            req.dest,
            unpacked_bytes,
            min_free_bytes=MIN_FETCH_FREE_BUFFER_BYTES,
            context=context,
        )
        return
    cache_root = _hf_cache_root()
    remaining_dl = _remaining_download_bytes(req, archives, cache_root)
    if _same_filesystem(req.dest, cache_root):
        combined_ctx = (
            f"{context} (download cache + extraction on same filesystem)"
            if remaining_dl > 0
            else context
        )
        check_disk_space(
            req.dest,
            unpacked_bytes + remaining_dl,
            min_free_bytes=MIN_FETCH_FREE_BUFFER_BYTES,
            context=combined_ctx,
        )
        return
    check_disk_space(
        req.dest,
        unpacked_bytes,
        min_free_bytes=MIN_FETCH_FREE_BUFFER_BYTES,
        context=context,
    )
    if remaining_dl > 0:
        check_disk_space(
            cache_root,
            remaining_dl,
            min_free_bytes=MIN_FETCH_FREE_BUFFER_BYTES,
            context=f"{context} download cache",
        )


def _resolve_raw_archive(
    filename: str,
    *,
    repo_id: str,
    from_staging: Path | None,
    overwrite: bool,
    token: str | None,
    endpoint: str | None,
) -> Path:
    if from_staging is not None:
        local = Path(from_staging) / filename
        if not local.is_file():
            raise FileNotFoundError(f"Staging archive missing: {local}")
        return local
    hf_hub_download = _require_hf_download()
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            force_download=overwrite,
            token=token,
            endpoint=endpoint,
        )
    )


def _estimate_unpacked_bytes(
    *,
    num_scenes: int,
    num_cameras: int,
    include_rgb: bool,
    include_models: bool,
    include_dex_models: bool,
) -> int:
    per_scene = _EST_SCENE_BYTES_WITH_RGB if include_rgb else _EST_SCENE_BYTES_NO_RGB
    cam_scale = max(1, num_cameras) / float(len(GRASPCLUTTER6D_CAMERAS))
    total = int(num_scenes * per_scene * cam_scale)
    if include_models:
        total += _EST_MODELS_M_UNPACKED
    if include_dex_models:
        total += _EST_DEX_MODELS_UNPACKED
    return total


def _planned_archives(
    *,
    include_models: bool,
    include_dex_models: bool,
) -> list[dict[str, Any]]:
    names: list[str] = [GC6D_SPLIT_INFO_ARCHIVE, *GC6D_SCENE_ARCHIVE_PARTS]
    if include_models:
        names.append(GC6D_CAD_MODELS_ARCHIVE)
    if include_dex_models:
        names.append(GC6D_DEX_MODELS_ARCHIVE)
    return [{"filename": name, "size_bytes": GC6D_ARCHIVE_BYTES[name]} for name in names]


def _extract_multivolume_scenes(
    part_paths: Sequence[tuple[str, Path]],
    dest: Path,
    *,
    include_patterns: Sequence[str] | None,
    workers: int,
    sevenzip_bin: str,
) -> None:
    with tempfile.TemporaryDirectory(prefix=".gc6d_vols_") as tmp_dir:
        stage = Path(tmp_dir)
        for name, src in part_paths:
            (stage / name).symlink_to(src.resolve())
        extract_7z_archive(
            stage / GC6D_SCENE_ARCHIVE_PARTS[0],
            dest,
            include_patterns=include_patterns,
            workers=workers,
            sevenzip_bin=sevenzip_bin,
        )


@dataclass(frozen=True)
class _GC6DRawRequest:
    dest: Path
    cams: tuple[str, ...]
    split: str
    workers: int
    include_rgb: bool
    include_models: bool
    include_dex_models: bool
    clean_cache: bool
    overwrite: bool
    explicit_scenes: list[int] | None
    repo_id: str
    from_staging: Path | None
    token: str | None
    endpoint: str | None


def _resolve_req_archive(req: _GC6DRawRequest, filename: str) -> Path:
    return _resolve_raw_archive(
        filename,
        repo_id=req.repo_id,
        from_staging=req.from_staging,
        overwrite=req.overwrite,
        token=req.token,
        endpoint=req.endpoint,
    )


def _fetch_single_model_archive(
    req: _GC6DRawRequest,
    *,
    archive: str,
    count_key: str,
    est_bytes: int,
    include_dex: bool,
    sevenzip_bin: str,
) -> dict[str, Any]:
    existing = verify_gc6d_models(req.dest, include_dex=include_dex)
    if not req.overwrite and existing.get(count_key) == NUM_GC6D_OBJECTS:
        return {"skipped": True, count_key: NUM_GC6D_OBJECTS}
    _check_extract_and_cache_disk_space(
        req,
        unpacked_bytes=est_bytes,
        archives=(archive,),
        context=f"graspclutter6d {archive}",
    )
    arc = _resolve_req_archive(req, archive)
    extract_7z_archive(arc, req.dest, workers=req.workers, sevenzip_bin=sevenzip_bin)
    verified = verify_gc6d_models(req.dest, include_dex=include_dex)
    if verified.get(count_key) != NUM_GC6D_OBJECTS:
        raise RuntimeError(
            f"Extracted GraspClutter6D {archive} incomplete: "
            f"{verified.get(count_key)}/{NUM_GC6D_OBJECTS}."
        )
    if req.clean_cache and req.from_staging is None:
        _clean_hf_cache_file(arc)
    return {"skipped": False, count_key: verified[count_key]}


def _fetch_optional_gc6d_models(req: _GC6DRawRequest, sevenzip_bin: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if req.include_models:
        out["models_m"] = _fetch_single_model_archive(
            req,
            archive=GC6D_CAD_MODELS_ARCHIVE,
            count_key="models_present",
            est_bytes=_EST_MODELS_M_UNPACKED,
            include_dex=False,
            sevenzip_bin=sevenzip_bin,
        )
    if req.include_dex_models:
        out["dex_models"] = _fetch_single_model_archive(
            req,
            archive=GC6D_DEX_MODELS_ARCHIVE,
            count_key="dex_models_present",
            est_bytes=_EST_DEX_MODELS_UNPACKED,
            include_dex=True,
            sevenzip_bin=sevenzip_bin,
        )
    return out


def _ensure_split_info(req: _GC6DRawRequest, sevenzip_bin: str) -> None:
    split_dir = req.dest / "split_info"
    have_splits = (split_dir / "grasp_test_scene_ids.json").is_file() and (
        split_dir / "grasp_train_scene_ids.json"
    ).is_file()
    if req.overwrite or not have_splits:
        split_arc = _resolve_req_archive(req, GC6D_SPLIT_INFO_ARCHIVE)
        extract_7z_archive(split_arc, req.dest, workers=req.workers, sevenzip_bin=sevenzip_bin)
        if req.clean_cache and req.from_staging is None:
            _clean_hf_cache_file(split_arc)


def _fetch_raw_scenes(req: _GC6DRawRequest, sevenzip_bin: str) -> dict[str, Any]:
    target_scenes = (
        req.explicit_scenes
        if req.explicit_scenes is not None
        else load_gc6d_split_scene_ids(req.dest, req.split)
    )
    existing = verify_gc6d_raw_scenes(
        req.dest, cameras=req.cams, scene_ids=target_scenes, include_rgb=req.include_rgb
    )
    if (
        not req.overwrite
        and target_scenes
        and all(count == len(target_scenes) for count in existing.values())
    ):
        return {
            "repo_id": req.repo_id,
            "dest": str(req.dest.resolve()),
            "split": req.split,
            "cameras": list(req.cams),
            "expected_scenes": len(target_scenes),
            "include_rgb": req.include_rgb,
            "skipped": True,
            "verified_complete_scenes": existing,
        }

    need_bytes = _estimate_unpacked_bytes(
        num_scenes=len(target_scenes),
        num_cameras=len(req.cams),
        include_rgb=req.include_rgb,
        include_models=False,
        include_dex_models=False,
    )
    _check_extract_and_cache_disk_space(
        req,
        unpacked_bytes=need_bytes,
        archives=GC6D_SCENE_ARCHIVE_PARTS,
        context=f"graspclutter6d raw scenes ({req.split})",
    )
    part_paths = [(part, _resolve_req_archive(req, part)) for part in GC6D_SCENE_ARCHIVE_PARTS]
    full_extract = (
        req.split == "all"
        and req.explicit_scenes is None
        and set(req.cams) == set(GRASPCLUTTER6D_CAMERAS)
        and req.include_rgb
    )
    patterns = build_gc6d_extract_patterns(
        None if full_extract else target_scenes,
        cameras=req.cams,
        include_rgb=req.include_rgb,
    )
    _extract_multivolume_scenes(
        part_paths,
        req.dest,
        include_patterns=patterns,
        workers=req.workers,
        sevenzip_bin=sevenzip_bin,
    )
    verified = verify_gc6d_raw_scenes(
        req.dest, cameras=req.cams, scene_ids=target_scenes, include_rgb=req.include_rgb
    )
    incomplete = {c: n for c, n in verified.items() if n != len(target_scenes)}
    if incomplete:
        raise RuntimeError(
            f"Extracted GraspClutter6D raw scenes incomplete (expected {len(target_scenes)} "
            f"per camera): {incomplete}"
        )
    if req.clean_cache and req.from_staging is None:
        for _, cached in part_paths:
            _clean_hf_cache_file(cached)
    return {
        "repo_id": req.repo_id,
        "dest": str(req.dest.resolve()),
        "split": req.split,
        "cameras": list(req.cams),
        "expected_scenes": len(target_scenes),
        "include_rgb": req.include_rgb,
        "skipped": False,
        "verified_complete_scenes": verified,
    }


def _build_raw_request(
    camera: str | None,
    split: str,
    workers: int,
    paths: AssetPaths | None,
    include_rgb: bool,
    kwargs: dict[str, Any],
) -> _GC6DRawRequest:
    extra = sorted(set(kwargs) - _GC6D_RAW_OPTS)
    if extra:
        raise TypeError(
            f"fetch_graspclutter6d_raw() got unexpected keyword argument(s): {', '.join(extra)}"
        )
    asset_paths = paths or load_paths()
    return _GC6DRawRequest(
        dest=asset_paths.graspclutter6d_root,
        cams=parse_gc6d_raw_cameras(camera),
        split=normalize_gc6d_raw_split(split),
        workers=int(workers),
        include_rgb=bool(include_rgb),
        include_models=bool(kwargs.get("include_models", False)),
        include_dex_models=bool(kwargs.get("include_dex_models", False)),
        clean_cache=bool(kwargs.get("clean_cache", False)),
        overwrite=bool(kwargs.get("overwrite", False)),
        explicit_scenes=(
            sorted({int(s) for s in kwargs["scenes"]}) if kwargs.get("scenes") is not None else None
        ),
        repo_id=str(
            kwargs.get("repo_id") or os.environ.get("GENRE_GC6D_RAW_REPO") or DEFAULT_GC6D_RAW_REPO
        ),
        from_staging=(
            Path(kwargs["from_staging"]) if kwargs.get("from_staging") is not None else None
        ),
        token=kwargs["token"] if "token" in kwargs else os.environ.get("HF_TOKEN"),
        endpoint=kwargs["endpoint"] if "endpoint" in kwargs else os.environ.get("HF_ENDPOINT"),
    )


def fetch_graspclutter6d_raw(
    *,
    camera: str | None = "all",
    split: str = "test",
    workers: int = 8,
    dry_run: bool = False,
    paths: AssetPaths | None = None,
    include_rgb: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Download and extract official GraspClutter6D raw scenes into `graspclutter6d_root`.

    Optional keyword arguments: ``include_models`` (False), ``include_dex_models`` (False),
    ``clean_cache`` (False), ``overwrite`` (False), ``scenes`` (explicit scene ID sequence),
    ``repo_id``, ``from_staging``, ``token``, ``endpoint``.
    """
    req = _build_raw_request(camera, split, workers, paths, include_rgb, kwargs)
    if dry_run:
        archives = _planned_archives(
            include_models=req.include_models, include_dex_models=req.include_dex_models
        )
        expected_n = (
            len(req.explicit_scenes)
            if req.explicit_scenes is not None
            else _EXPECTED_SPLIT_SCENE_COUNTS[req.split]
        )
        est_unpacked = _estimate_unpacked_bytes(
            num_scenes=expected_n,
            num_cameras=len(req.cams),
            include_rgb=req.include_rgb,
            include_models=req.include_models,
            include_dex_models=req.include_dex_models,
        )
        return {
            "dry_run": True,
            "repo_id": req.repo_id,
            "dest": str(req.dest),
            "split": req.split,
            "cameras": list(req.cams),
            "expected_scenes": expected_n,
            "include_rgb": req.include_rgb,
            "include_models": req.include_models,
            "include_dex_models": req.include_dex_models,
            "clean_cache": req.clean_cache,
            "workers": req.workers,
            "archives": archives,
            "total_download_bytes": sum(int(item["size_bytes"]) for item in archives),
            "estimated_unpacked_bytes": est_unpacked,
        }

    sevenzip_bin = find_7z_binary()
    _ensure_split_info(req, sevenzip_bin)
    report = _fetch_raw_scenes(req, sevenzip_bin)
    if req.include_models or req.include_dex_models:
        report["models"] = _fetch_optional_gc6d_models(req, sevenzip_bin)
    return report
