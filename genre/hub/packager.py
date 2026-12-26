"""Uncompressed `.tar` dataset packager and 46-checkpoint model release packager."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from genre.core.paths import AssetPaths, load_paths, resolve_license_file
from genre.core.registry import list_detector_specs

from .metadata import render_dataset_card, render_model_card
from .schema import (
    DATASET_CARD_RELPATH,
    DEFAULT_HF_DATASET_REPO,
    DEFAULT_HF_MODEL_REPO,
    EXPECTED_SPLIT_COUNTS,
    LICENSE_ID,
    LICENSE_RELPATH,
    LICENSE_SPDX,
    MANIFEST_SCHEMA_VERSION,
    MIN_FETCH_FREE_BUFFER_BYTES,
    MODEL_CARD_RELPATH,
    MODELS_MANIFEST_RELPATH,
    ArchiveSpec,
    ModelEntry,
    _safe_relpath,
    atomic_write_text,
    candidate_archive_relpath,
    check_disk_space,
    dataset_frames_per_scene,
    estimate_tar_bytes,
    format_bytes,
    is_safe_member_path,
    label_archive_relpath,
    manifest_relpath,
    normalize_dataset_name,
    parse_camera_arg,
    parse_splits_arg,
    release_model_entries,
    sdf_archive_relpath,
    validate_candidate_npz,
    validate_checkpoint_pt,
    validate_label_npz,
    validate_member_stream,
    validate_sdf_pkl,
)

_CAM_ORDER = {"realsense": 0, "kinect": 1, "d415": 2, "zivid": 3}
_KIND_ORDER = {"sdf_cache": 0, "candidates": 1, "labels": 2}
_PACK_DATASET_OPTS = frozenset(
    {"workers", "overwrite", "strict_counts", "repo_id", "min_free_bytes", "write_card"}
)


@dataclass(frozen=True)
class PlannedArchive:
    """Resolved local source files and size estimate for one `.tar` bundle."""

    spec: ArchiveSpec
    source_files: tuple[tuple[Path, str], ...]
    unpacked_bytes: int
    estimated_tar_bytes: int


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a dataset or model manifest JSON file."""
    return dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _allowed_splits_for_dataset(dataset: str) -> tuple[str, ...]:
    del dataset
    return ("train", "test")


def _discover_groups(
    paths: AssetPaths,
    dataset: str,
    *,
    detectors: Sequence[str] | None,
    cameras: Sequence[str],
) -> list[tuple[str, str]]:
    det_filter = {d.strip().lower() for d in detectors} if detectors else None
    cam_filter = set(cameras)
    specs = list_detector_specs()
    roots = [
        paths.dataset_candidates_dir(dataset),
        paths.dataset_labels_dir(dataset),
    ]

    allowed_splits = _allowed_splits_for_dataset(dataset)
    found: set[tuple[str, str]] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for det_dir in root.iterdir():
            if not det_dir.is_dir():
                continue
            det = det_dir.name
            if det_filter is not None and det not in det_filter:
                continue
            for cam_dir in det_dir.iterdir():
                if not cam_dir.is_dir() or cam_dir.name not in cam_filter:
                    continue
                if any((cam_dir / sp).is_dir() for sp in allowed_splits):
                    found.add((det, cam_dir.name))

    def _sort_key(item: tuple[str, str]) -> tuple[int, str, int]:
        spec = specs.get(item[0])
        tier = int(spec.tier) if spec is not None else 99
        return (tier, item[0], _CAM_ORDER.get(item[1], 9))

    return sorted(found, key=_sort_key)


def _plan_sdf_archive(
    paths: AssetPaths, dataset: str, categories: set[str]
) -> PlannedArchive | None:
    if "sdf_cache" not in categories:
        return None
    sdf_dir = paths.dataset_sdf_cache_dir(dataset)
    if not sdf_dir.is_dir():
        return None
    sdf_files = sorted(
        p for p in sdf_dir.glob("*.pkl") if p.is_file() and not p.name.startswith(".")
    )
    if not sdf_files:
        return None
    sizes = [p.stat().st_size for p in sdf_files]
    return PlannedArchive(
        spec=ArchiveSpec(
            dataset=dataset,
            kind="sdf_cache",
            archive_path=sdf_archive_relpath(dataset),
            expected_count=EXPECTED_SPLIT_COUNTS[dataset]["sdf_cache"],
        ),
        source_files=tuple((p, p.name) for p in sdf_files),
        unpacked_bytes=sum(sizes),
        estimated_tar_bytes=estimate_tar_bytes(sizes),
    )


def _plan_shard_archive(
    src_root: Path,
    dataset: str,
    kind: str,
    det_cam_split: tuple[str, str, str],
) -> PlannedArchive | None:
    det, cam, split = det_cam_split
    src_dir = src_root / det / cam / split
    if not src_dir.is_dir():
        return None
    shards = sorted(
        p for p in src_dir.glob("scene_*.npz") if p.is_file() and not p.name.startswith(".")
    )
    if not shards:
        return None
    sizes = [p.stat().st_size for p in shards]
    rel = (
        candidate_archive_relpath(dataset, det, cam, split)
        if kind == "candidates"
        else label_archive_relpath(dataset, det, cam, split)
    )
    return PlannedArchive(
        spec=ArchiveSpec(
            dataset=dataset,
            kind=kind,
            archive_path=rel,
            detector=det,
            camera=cam,
            split=split,
            expected_count=EXPECTED_SPLIT_COUNTS[dataset][split],
        ),
        source_files=tuple((p, f"{det}/{cam}/{split}/{p.name}") for p in shards),
        unpacked_bytes=sum(sizes),
        estimated_tar_bytes=estimate_tar_bytes(sizes),
    )


def plan_dataset_archives(
    paths: AssetPaths | None = None,
    *,
    dataset: str = "graspnet1b",
    detectors: Sequence[str] | None = None,
    camera: str | None = None,
    splits: Sequence[str] | str | None = None,
) -> list[PlannedArchive]:
    """Plan uncompressed `.tar` archives for `graspnet1b` or `graspclutter6d`."""
    ds = normalize_dataset_name(dataset)
    asset_paths = paths or load_paths()
    cameras = parse_camera_arg(camera, dataset=ds)
    categories = parse_splits_arg(splits)

    plans: list[PlannedArchive] = []
    sdf_plan = _plan_sdf_archive(asset_paths, ds, categories)
    if sdf_plan is not None:
        plans.append(sdf_plan)

    cand_root = asset_paths.dataset_candidates_dir(ds)
    lbl_root = asset_paths.dataset_labels_dir(ds)
    groups = _discover_groups(asset_paths, ds, detectors=detectors, cameras=cameras)

    for det, cam in groups:
        for split in _allowed_splits_for_dataset(ds):
            if f"cand_{split}" in categories:
                plan = _plan_shard_archive(cand_root, ds, "candidates", (det, cam, split))
                if plan is not None:
                    plans.append(plan)
            if f"lbl_{split}" in categories:
                plan = _plan_shard_archive(lbl_root, ds, "labels", (det, cam, split))
                if plan is not None:
                    plans.append(plan)

    if not plans:
        raise FileNotFoundError(
            f"No matching {ds} shards found under '{asset_paths.assets_root}' "
            f"(detectors={detectors}, camera={camera!r}, splits={splits!r})."
        )
    return plans


def _validate_plan_sources(plan: PlannedArchive) -> tuple[list[dict[str, Any]], int, int, bool]:
    spec = plan.spec
    expected_frames = dataset_frames_per_scene(spec.dataset)
    file_records: list[dict[str, Any]] = []
    total_grasps = 0
    total_pos = 0
    all_l1 = spec.kind == "labels"

    for src_path, member_name in plan.source_files:
        if not is_safe_member_path(member_name):
            raise ValueError(f"Unsafe archive member path: {member_name!r}")
        size_bytes = src_path.stat().st_size
        if spec.kind == "candidates":
            info = validate_candidate_npz(
                src_path, expected_frames=expected_frames, label=member_name
            )
            total_grasps += info["num_grasps"]
        elif spec.kind == "labels":
            info = validate_label_npz(src_path, label=member_name)
            total_grasps += info["num_grasps"]
            total_pos += info["pos_6level"]
            all_l1 = all_l1 and bool(info["has_l1"])
        elif spec.kind == "sdf_cache":
            validate_sdf_pkl(src_path, size_bytes=size_bytes, label=member_name)
        else:
            raise ValueError(f"Unsupported archive kind: {spec.kind!r}")
        file_records.append({"path": member_name, "size_bytes": size_bytes})
    return file_records, total_grasps, total_pos, all_l1


def _is_entry_up_to_date(
    plan: PlannedArchive,
    dst: Path,
    existing_entry: Mapping[str, Any] | None,
) -> bool:
    return (
        existing_entry is not None
        and dst.is_file()
        and dst.stat().st_size == existing_entry.get("tar_size_bytes")
        and existing_entry.get("file_count") == len(plan.source_files)
        and existing_entry.get("unpacked_bytes") == plan.unpacked_bytes
    )


def pack_single_archive(
    plan: PlannedArchive,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    strict_counts: bool = False,
    existing_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate source files and atomically pack one uncompressed POSIX `.tar` archive."""
    spec = plan.spec
    if strict_counts and len(plan.source_files) != spec.expected_count:
        raise ValueError(
            f"Incomplete shard count for {spec.archive_path}: "
            f"found {len(plan.source_files)}, expected {spec.expected_count}."
        )
    dst = Path(output_dir) / spec.archive_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if (
        not overwrite
        and existing_entry is not None
        and _is_entry_up_to_date(plan, dst, existing_entry)
    ):
        return existing_entry

    file_records, total_grasps, total_pos, all_l1 = _validate_plan_sources(plan)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        with tarfile.open(tmp, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for src_path, member_name in plan.source_files:
                ti = tf.gettarinfo(str(src_path), arcname=member_name)
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                with src_path.open("rb") as fh:
                    tf.addfile(ti, fh)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    entry: dict[str, Any] = {
        "dataset": spec.dataset,
        "archive_path": spec.archive_path,
        "kind": spec.kind,
        "detector": spec.detector,
        "camera": spec.camera,
        "split": spec.split,
        "file_count": len(file_records),
        "expected_count": spec.expected_count,
        "tar_size_bytes": dst.stat().st_size,
        "unpacked_bytes": plan.unpacked_bytes,
        "files": file_records,
    }
    if spec.kind in ("candidates", "labels"):
        entry["num_grasps"] = total_grasps
    if spec.kind == "labels":
        entry["pos_6level"] = total_pos
        entry["has_l1"] = all_l1
    return entry


def build_dataset_manifest(
    entries: Sequence[dict[str, Any]],
    *,
    dataset: str,
    repo_id: str = DEFAULT_HF_DATASET_REPO,
) -> dict[str, Any]:
    """Assemble a schema-v2 `<dataset>/metadata/manifest.json` document."""
    ds = normalize_dataset_name(dataset)
    ordered = sorted(
        entries,
        key=lambda e: (
            _KIND_ORDER.get(str(e.get("kind")), 9),
            str(e.get("detector") or ""),
            _CAM_ORDER.get(str(e.get("camera") or ""), 9),
            str(e.get("split") or ""),
            str(e.get("archive_path") or ""),
        ),
    )
    cand_grasps = sum(int(e.get("num_grasps", 0)) for e in ordered if e.get("kind") == "candidates")
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset": ds,
        "repo_id": repo_id,
        "license": LICENSE_ID,
        "spdx_license_identifier": LICENSE_SPDX,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verification_method": "archive_member_list_exact_byte_size_and_structural_checks",
        "totals": {
            "num_archives": len(ordered),
            "total_files": sum(int(e["file_count"]) for e in ordered),
            "total_tar_bytes": sum(int(e["tar_size_bytes"]) for e in ordered),
            "total_unpacked_bytes": sum(int(e["unpacked_bytes"]) for e in ordered),
            "total_candidate_grasps": cand_grasps,
        },
        "archives": ordered,
    }


def _collect_existing_manifests(out_root: Path) -> dict[str, dict[str, Any]]:
    collected: dict[str, dict[str, Any]] = {}
    for ds_name in ("graspnet1b", "graspclutter6d"):
        path = out_root / manifest_relpath(ds_name)
        if path.is_file():
            collected[ds_name] = load_manifest(path)
    return collected


def _check_unknown_kwargs(kwargs: dict[str, Any], allowed: frozenset[str], fn_name: str) -> None:
    extra = sorted(set(kwargs) - allowed)
    if extra:
        raise TypeError(f"{fn_name}() got unexpected keyword argument(s): {', '.join(extra)}")


def package_dataset(
    *,
    dataset: str = "graspnet1b",
    output_dir: str | Path,
    camera: str | None = None,
    detectors: Sequence[str] | None = None,
    splits: Sequence[str] | str | None = None,
    paths: AssetPaths | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Pack dataset shards into `<output_dir>/<dataset>/...` + manifest + Dataset Card.

    Optional keyword arguments: ``workers`` (default 4), ``overwrite`` (False),
    ``strict_counts`` (False), ``repo_id``, ``min_free_bytes``, ``write_card`` (True).
    """
    _check_unknown_kwargs(kwargs, _PACK_DATASET_OPTS, "package_dataset")
    ds = normalize_dataset_name(dataset)
    asset_paths = paths or load_paths()
    out_root = Path(output_dir)
    workers = max(1, int(kwargs.get("workers", 4)))
    overwrite = bool(kwargs.get("overwrite", False))
    strict_counts = bool(kwargs.get("strict_counts", False))
    repo_id = str(kwargs.get("repo_id") or DEFAULT_HF_DATASET_REPO)
    min_free_bytes = int(kwargs.get("min_free_bytes", MIN_FETCH_FREE_BUFFER_BYTES))
    write_card = bool(kwargs.get("write_card", True))

    plans = plan_dataset_archives(
        asset_paths, dataset=ds, detectors=detectors, camera=camera, splits=splits
    )
    mpath = out_root / manifest_relpath(ds)
    existing_by_path: dict[str, dict[str, Any]] = {}
    if mpath.is_file():
        for item in load_manifest(mpath).get("archives", []):
            existing_by_path[_safe_relpath(str(item["archive_path"])).as_posix()] = item

    est_bytes = 4 * 1024 * 1024 + sum(
        p.estimated_tar_bytes
        for p in plans
        if overwrite
        or not _is_entry_up_to_date(
            p, out_root / p.spec.archive_path, existing_by_path.get(p.spec.archive_path)
        )
    )
    check_disk_space(
        out_root, est_bytes, min_free_bytes=min_free_bytes, context=f"package_dataset({ds})"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    def _run_one(plan: PlannedArchive) -> dict[str, Any]:
        return pack_single_archive(
            plan,
            out_root,
            overwrite=overwrite,
            strict_counts=strict_counts,
            existing_entry=existing_by_path.get(plan.spec.archive_path),
        )

    n_workers = min(workers, len(plans))
    if n_workers == 1:
        packed = [_run_one(p) for p in plans]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            packed = list(pool.map(_run_one, plans))

    merged = dict(existing_by_path)
    for entry in packed:
        merged[str(entry["archive_path"])] = entry
    manifest = build_dataset_manifest(list(merged.values()), dataset=ds, repo_id=repo_id)
    atomic_write_text(mpath, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    if write_card:
        all_manifests = _collect_existing_manifests(out_root)
        all_manifests[ds] = manifest
        atomic_write_text(
            out_root / DATASET_CARD_RELPATH, render_dataset_card(all_manifests, repo_id=repo_id)
        )
    _copy_license(out_root)
    return manifest


def _validate_tar_members(
    members: list[tarfile.TarInfo],
    entry: Mapping[str, Any],
    rel: str,
) -> list[tarfile.TarInfo]:
    file_members: list[tarfile.TarInfo] = []
    for member in members:
        if not is_safe_member_path(member.name):
            raise ValueError(f"Unsafe member path {member.name!r} inside {rel}")
        if member.issym() or member.islnk() or member.isdev():
            raise ValueError(f"Disallowed link/device member {member.name!r} inside {rel}")
        if member.isfile():
            file_members.append(member)
    if len(file_members) != int(entry["file_count"]):
        raise ValueError(
            f"Member count mismatch for {rel}: actual={len(file_members)}, "
            f"expected={entry['file_count']}"
        )
    actual_unpacked = sum(m.size for m in file_members)
    if actual_unpacked != int(entry["unpacked_bytes"]):
        raise ValueError(
            f"Unpacked byte sum mismatch for {rel}: actual={actual_unpacked}, "
            f"expected={entry['unpacked_bytes']}"
        )
    expected_files = list(entry.get("files") or [])
    if expected_files:
        expected_map = {
            _safe_relpath(str(f["path"])).as_posix(): int(f["size_bytes"]) for f in expected_files
        }
        actual_map = {_safe_relpath(m.name).as_posix(): int(m.size) for m in file_members}
        if actual_map != expected_map:
            raise ValueError(f"Member manifest mismatch for {rel}")
    return file_members


def verify_archive_file(
    tar_path: str | Path,
    entry: Mapping[str, Any],
    *,
    full_npz_check: bool = False,
) -> dict[str, Any]:
    """Verify one `.tar` archive via byte sizes, member list, and structural sampling."""
    path = Path(tar_path)
    rel = str(entry["archive_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing archive file: {path}")
    actual_tar_size = path.stat().st_size
    if actual_tar_size != int(entry["tar_size_bytes"]):
        raise ValueError(
            f"Archive size mismatch for {rel}: actual={actual_tar_size}, "
            f"expected={entry['tar_size_bytes']}"
        )
    ds = str(entry.get("dataset") or "graspnet1b")
    expected_frames = dataset_frames_per_scene(ds)
    checked_members = 0
    with tarfile.open(path, mode="r") as tf:
        file_members = _validate_tar_members(tf.getmembers(), entry, rel)
        to_inspect = (
            file_members
            if (full_npz_check or len(file_members) <= 2)
            else [file_members[0], file_members[-1]]
        )
        kind = str(entry["kind"])
        for member in to_inspect:
            stream = tf.extractfile(member)
            if stream is None:
                raise ValueError(f"Unable to read member {member.name!r} from {rel}")
            validate_member_stream(
                kind,
                stream,
                size_bytes=member.size,
                member_name=member.name,
                expected_frames=expected_frames,
            )
            checked_members += 1
    return {
        "archive_path": rel,
        "tar_size_bytes": actual_tar_size,
        "file_count": len(file_members),
        "unpacked_bytes": int(entry["unpacked_bytes"]),
        "checked_members": checked_members,
    }


def verify_staging(
    staging_dir: str | Path,
    *,
    dataset: str = "graspnet1b",
    full_npz_check: bool = False,
) -> dict[str, Any]:
    """Verify every archive listed in `<staging_dir>/<dataset>/metadata/manifest.json`."""
    ds = normalize_dataset_name(dataset)
    staging_root = Path(staging_dir)
    mpath = staging_root / manifest_relpath(ds)
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest not found: {mpath}")
    manifest = load_manifest(mpath)
    archives = list(manifest.get("archives") or [])
    if not archives:
        raise ValueError(f"Manifest {mpath} contains zero archives.")
    verified = [
        verify_archive_file(
            staging_root / _safe_relpath(str(entry["archive_path"])),
            entry,
            full_npz_check=full_npz_check,
        )
        for entry in archives
    ]
    return {
        "dataset": ds,
        "staging_dir": str(staging_root),
        "schema_version": manifest.get("schema_version"),
        "archives_verified": len(verified),
        "total_files_verified": sum(v["file_count"] for v in verified),
        "total_tar_bytes": sum(v["tar_size_bytes"] for v in verified),
        "total_unpacked_bytes": sum(v["unpacked_bytes"] for v in verified),
        "checked_members": sum(v["checked_members"] for v in verified),
    }


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _copy_license(out_root: Path) -> None:
    src = resolve_license_file()
    if src is None:
        raise FileNotFoundError(f"Release license file not found: {LICENSE_RELPATH}")
    _copy_atomic(src, out_root / LICENSE_RELPATH)


def _resolve_model_entries(protocols: Sequence[str] | str) -> list[ModelEntry]:
    raw = [protocols] if isinstance(protocols, str) else list(protocols)
    proto_set = {p.strip().lower() for p in raw if p.strip()}
    if "all" in proto_set or "both" in proto_set:
        proto_set = {"generalist", "zeroshot"}
    invalid = sorted(proto_set - {"generalist", "zeroshot"})
    if invalid:
        raise ValueError(
            f"Unknown model protocol(s) {invalid}; expected 'generalist', 'zeroshot', or 'all'."
        )
    return [entry for entry in release_model_entries() if entry.protocol in proto_set]


def _scan_model_sources(
    entries: Sequence[ModelEntry],
    runs_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for entry in entries:
        src = runs_root / entry.source_run / "checkpoints" / entry.source_filename
        exists = src.is_file()
        size_bytes = src.stat().st_size if exists else 0
        rec: dict[str, Any] = {
            "model": entry.model,
            "camera": entry.camera,
            "protocol": entry.protocol,
            "relpath": entry.relpath,
            "source_run": entry.source_run,
            "source_filename": entry.source_filename,
            "source_path": str(src),
            "exists": exists,
            "size_bytes": size_bytes,
            "note": entry.note,
        }
        records.append(rec)
        if not exists:
            missing.append(rec)
    return records, missing


def package_models(
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
    protocols: Sequence[str] | str = ("generalist", "zeroshot"),
    dry_run: bool = False,
    repo_id: str = DEFAULT_HF_MODEL_REPO,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stage released checkpoints into `<output_dir>/{generalist,zeroshot}/` with manifest."""
    runs_root = Path(runs_dir)
    out_root = Path(output_dir)
    entries = _resolve_model_entries(protocols)
    records, missing = _scan_model_sources(entries, runs_root)
    total_bytes = sum(int(r["size_bytes"]) for r in records if r["exists"])

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": repo_id,
            "runs_dir": str(runs_root),
            "output_dir": str(out_root),
            "total_expected": len(entries),
            "found_count": len(entries) - len(missing),
            "missing_count": len(missing),
            "missing": [r["source_path"] for r in missing],
            "total_bytes": total_bytes,
            "entries": records,
        }

    if missing:
        sample = ", ".join(r["source_path"] for r in missing[:5])
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(entries)} source checkpoints (e.g. {sample})."
        )

    check_disk_space(
        out_root,
        total_bytes + 4 * 1024 * 1024,
        min_free_bytes=MIN_FETCH_FREE_BUFFER_BYTES,
        context="package_models",
    )
    out_root.mkdir(parents=True, exist_ok=True)

    staged_entries: list[dict[str, Any]] = []
    for rec in records:
        src = Path(rec["source_path"])
        dst = out_root / rec["relpath"]
        if overwrite or not dst.is_file() or dst.stat().st_size != int(rec["size_bytes"]):
            _copy_atomic(src, dst)
        info = validate_checkpoint_pt(dst)
        if info["size_bytes"] != int(rec["size_bytes"]):
            raise ValueError(
                f"Staged checkpoint size mismatch for {rec['relpath']}: "
                f"{info['size_bytes']} != {rec['size_bytes']}"
            )
        staged_entries.append(
            {
                **{k: v for k, v in rec.items() if k not in ("source_path", "exists")},
                "strict_keys_count": info["strict_keys_count"],
                "num_tensors": info["num_tensors"],
                "num_elements": info["num_elements"],
                "scorer_name": info["scorer_name"],
                "mode": info["mode"],
            }
        )
        print(
            f"[pack:models] {rec['relpath']} "
            f"({format_bytes(info['size_bytes'])}, {info['strict_keys_count']} keys)",
            flush=True,
        )

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "repo_id": repo_id,
        "license": LICENSE_ID,
        "spdx_license_identifier": LICENSE_SPDX,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verification_method": "checkpoint_state_dict_structure_and_exact_byte_size",
        "total_checkpoints": len(staged_entries),
        "total_bytes": sum(int(e["size_bytes"]) for e in staged_entries),
        "entries": staged_entries,
    }
    manifest_path = out_root / MODELS_MANIFEST_RELPATH
    card_path = out_root / MODEL_CARD_RELPATH
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    atomic_write_text(card_path, render_model_card(entries, manifest=manifest, repo_id=repo_id))
    _copy_license(out_root)
    return {
        "dry_run": False,
        "repo_id": repo_id,
        "output_dir": str(out_root),
        "total_expected": len(entries),
        "found_count": len(staged_entries),
        "missing_count": 0,
        "missing": [],
        "total_bytes": manifest["total_bytes"],
        "manifest_path": str(manifest_path),
        "card_path": str(card_path),
        "entries": staged_entries,
    }
