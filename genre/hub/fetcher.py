"""Selective dataset and 46-checkpoint model downloader for GenRe Hugging Face releases."""

from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genre.core.paths import AssetPaths, load_paths
from genre.core.registry import (
    detector_supports_camera,
    list_detector_specs,
    load_protocol_spec,
)

from .gc6d_raw import fetch_graspclutter6d_raw
from .graspnet_stream import (
    DEFAULT_GRASPNET_MODELS_FILENAME,
    StreamOptions,
    normalize_camera_set,
    resolve_graspnet_scenes_url,
    stream_graspnet_models,
    stream_graspnet_scenes,
    verify_graspnet_models,
    verify_graspnet_scenes,
)
from .packager import load_manifest
from .schema import (
    DEFAULT_HF_DATASET_REPO,
    DEFAULT_HF_MODEL_REPO,
    MIN_FETCH_FREE_BUFFER_BYTES,
    _safe_relpath,
    candidate_archive_relpath,
    check_disk_space,
    dataset_frames_per_scene,
    filter_model_entries as _filter_model_entries,
    format_bytes,
    label_archive_relpath,
    manifest_relpath,
    parse_camera_arg,
    parse_datasets_arg,
    parse_splits_arg,
    sdf_archive_relpath,
    validate_candidate_npz,
    validate_label_npz,
    validate_sdf_pkl,
)

_VALID_COMPONENTS = frozenset({"candidates", "labels", "sdf", "raw", "all"})
_FETCH_DATASET_OPTS = frozenset(
    {
        "with_labels",
        "include_unseen",
        "clean_cache",
        "repo_id",
        "paths",
        "from_staging",
        "overwrite",
        "token",
        "endpoint",
    }
)
_FETCH_MODEL_OPTS = frozenset({"from_staging", "overwrite", "token", "endpoint"})
_FETCH_RAW_OPTS = frozenset({"include_models", "overwrite", "url", "repo_id"})


@dataclass(frozen=True)
class _DatasetRequest:
    protocol: str | Path | None
    detectors: Sequence[str] | str | None
    camera: str | None
    splits: Sequence[str] | str | None
    components: set[str]
    with_labels: bool
    include_unseen: bool
    dry_run: bool
    clean_cache: bool
    repo_id: str
    paths: AssetPaths
    from_staging: Path | None
    overwrite: bool
    token: str | None
    endpoint: str | None


def _check_unknown_kwargs(kwargs: dict[str, Any], allowed: frozenset[str], fn_name: str) -> None:
    extra = sorted(set(kwargs) - allowed)
    if extra:
        raise TypeError(f"{fn_name}() got unexpected keyword argument(s): {', '.join(extra)}")


def _require_hf_download() -> Any:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Downloading from Hugging Face Hub requires `huggingface_hub>=0.23`. "
            'Install it via `pip install -e ".[hub]"`.'
        ) from exc
    return hf_hub_download


def _parse_components(components: Sequence[str] | str | None, *, with_labels: bool) -> set[str]:
    if components is None:
        return {"sdf", "candidates", "labels"} if with_labels else {"sdf", "candidates"}
    raw = [components] if isinstance(components, str) else list(components)
    tokens: set[str] = set()
    for item in raw:
        for tok in str(item).split(","):
            clean = tok.strip().lower()
            if clean:
                tokens.add(clean)
    if not tokens:
        return {"sdf", "candidates", "labels"} if with_labels else {"sdf", "candidates"}
    unknown = sorted(tokens - _VALID_COMPONENTS)
    if unknown:
        raise ValueError(
            f"Unknown component(s) {unknown}; expected subset of {sorted(_VALID_COMPONENTS)}."
        )
    if "all" in tokens:
        return {"sdf", "candidates", "labels", "raw"}
    if with_labels:
        tokens.add("labels")
    return tokens


def _normalize_det_list(detectors: Sequence[str] | str | None) -> list[str]:
    if detectors is None:
        return []
    raw = [detectors] if isinstance(detectors, str) else list(detectors)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for tok in str(item).split(","):
            clean = tok.strip().lower()
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
    return out


def _dest_root_for_kind(kind: str, dataset: str, paths: AssetPaths) -> Path:
    if kind == "sdf_cache":
        return paths.dataset_sdf_cache_dir(dataset)
    if kind == "candidates":
        return paths.dataset_candidates_dir(dataset)
    if kind == "labels":
        return paths.dataset_labels_dir(dataset)
    raise ValueError(f"Unknown archive kind: {kind!r}")


def _resolve_protocol_selectors(
    protocol: str | Path,
    *,
    dataset: str,
    camera: str | None,
    include_unseen: bool,
    with_labels: bool,
    components: set[str] | None = None,
    splits: Sequence[str] | str | None = None,
) -> tuple[set[str], set[str], set[str], set[tuple[str, str]] | None]:
    proto = load_protocol_spec(protocol)
    matching_sources = [s for s in proto.resolved_train_sources if s.dataset == dataset]
    use_source_pairs = bool(proto.train_sources and matching_sources and camera is None)
    want_labels = bool(with_labels or (components is not None and "labels" in components))

    if use_source_pairs:
        source_pairs: set[tuple[str, str]] = {
            (src.camera, det) for src in matching_sources for det in src.detectors
        }
        if proto.eval_dataset == dataset:
            eval_cam = proto.resolved_eval_camera
            eval_dets = set(proto.eval_detectors)
            if include_unseen:
                eval_dets |= set(proto.unseen_eval_detectors)
            source_pairs.update((eval_cam, det) for det in eval_dets)
        cams = {c for c, _ in source_pairs}
        dets = {d for _, d in source_pairs}
    else:
        source_pairs = set()
        cams = set(parse_camera_arg(camera or proto.camera, dataset=dataset))
        seen = set(proto.train_detectors) | set(proto.eval_detectors)
        unseen = set(proto.unseen_eval_detectors) - seen
        dets = set(seen) | (unseen if include_unseen else set())

    if dataset == "graspclutter6d":
        include_train = splits is not None or bool(matching_sources)
        cats = {"cand_test", "sdf_cache"}
        if include_train:
            cats.add("cand_train")
        if want_labels:
            cats.add("lbl_test")
            if include_train:
                cats.add("lbl_train")
        elif matching_sources:
            cats.add("lbl_train")
        return cams, dets, cats, (source_pairs if use_source_pairs else None)

    cats = {"cand_train", "cand_test", "sdf_cache"}
    if dets or include_unseen:
        cats.add("lbl_train")
    if want_labels:
        cats.update({"lbl_train", "lbl_test"})
    return cams, dets, cats, (source_pairs if use_source_pairs else None)


def _resolve_label_categories(raw_splits: set[str] | None) -> set[str]:
    if raw_splits is None:
        return {"lbl_train", "lbl_test"}
    paired = {c for c in raw_splits if c.startswith("lbl_")}
    if "cand_train" in raw_splits:
        paired.add("lbl_train")
    if "cand_test" in raw_splits:
        paired.add("lbl_test")
    return paired


def _narrow_protocol_categories(
    cats: set[str],
    *,
    splits: Sequence[str] | str | None,
    components: set[str],
    with_labels: bool,
) -> set[str]:
    result = set(cats)
    if splits is not None:
        raw_splits = parse_splits_arg(splits)
        allowed = set(raw_splits) | _resolve_label_categories(raw_splits)
        if "sdf" in components:
            allowed.add("sdf_cache")
        result &= allowed
    if "sdf" not in components:
        result.discard("sdf_cache")
    if "candidates" not in components:
        result = {c for c in result if not c.startswith("cand_")}
    if "labels" not in components and not with_labels:
        result = {c for c in result if not c.startswith("lbl_")}
    return result


def _resolve_selector_sets(
    dataset: str, req: _DatasetRequest
) -> tuple[set[str], set[str], set[str], set[tuple[str, str]] | None]:
    if req.protocol is not None:
        cams, dets, cats, allowed_pairs = _resolve_protocol_selectors(
            req.protocol,
            dataset=dataset,
            camera=req.camera,
            include_unseen=req.include_unseen,
            with_labels=req.with_labels,
            components=req.components,
            splits=req.splits,
        )
        det_override = _normalize_det_list(req.detectors)
        if det_override:
            dets = set(det_override)
            allowed_pairs = None
        cats = _narrow_protocol_categories(
            cats, splits=req.splits, components=req.components, with_labels=req.with_labels
        )
        return cams, dets, cats, allowed_pairs

    cams = set(parse_camera_arg(req.camera, dataset=dataset))
    det_list = _normalize_det_list(req.detectors)
    if det_list:
        dets = set(det_list)
    else:
        specs = list_detector_specs()
        dets = {
            name
            for name, spec in specs.items()
            if dataset in spec.datasets
            and any(detector_supports_camera(spec, c, dataset=dataset) for c in cams)
        }

    cats: set[str] = set()
    if "sdf" in req.components:
        cats.add("sdf_cache")
    raw_splits = parse_splits_arg(req.splits) if req.splits is not None else None
    if "candidates" in req.components:
        cand_splits = (
            {c for c in raw_splits if c.startswith("cand_")}
            if raw_splits is not None
            else ({"cand_train", "cand_test"} if dataset == "graspnet1b" else {"cand_test"})
        )
        cats.update(cand_splits)
    if "labels" in req.components or req.with_labels:
        if raw_splits is None and dataset == "graspclutter6d":
            cats.add("lbl_test")
        else:
            cats.update(_resolve_label_categories(raw_splits))
    return cams, dets, cats, None


def _select_from_manifest(
    manifest: Mapping[str, Any],
    dataset: str,
    req: _DatasetRequest,
) -> list[dict[str, Any]]:
    cams, dets, cats, allowed_pairs = _resolve_selector_sets(dataset, req)
    selected: list[dict[str, Any]] = []
    for entry in manifest.get("archives") or []:
        kind = str(entry.get("kind"))
        if kind == "sdf_cache":
            if "sdf_cache" in cats:
                selected.append(dict(entry))
            continue
        det = str(entry.get("detector") or "")
        cam = str(entry.get("camera") or "")
        split = str(entry.get("split") or "")
        cat = f"{'cand' if kind == 'candidates' else 'lbl'}_{split}"
        pair_ok = allowed_pairs is None or (cam, det) in allowed_pairs
        if pair_ok and det in dets and cam in cams and cat in cats:
            selected.append(dict(entry))
    return selected


def _plan_offline_archives(dataset: str, req: _DatasetRequest) -> list[dict[str, Any]]:
    cams, dets, cats, allowed_pairs = _resolve_selector_sets(dataset, req)
    specs = list_detector_specs()
    planned: list[dict[str, Any]] = []
    if "sdf_cache" in cats:
        planned.append(
            {
                "dataset": dataset,
                "archive_path": sdf_archive_relpath(dataset),
                "kind": "sdf_cache",
                "file_count": None,
                "tar_size_bytes": None,
                "unpacked_bytes": None,
                "status": "PLANNED_OFFLINE",
            }
        )
    split_names = ("train", "test")
    for det in sorted(dets):
        det_spec = specs.get(det)
        for cam in sorted(cams):
            if allowed_pairs is not None and (cam, det) not in allowed_pairs:
                continue
            if det_spec is not None and not detector_supports_camera(
                det_spec, cam, dataset=dataset
            ):
                continue
            for sp in split_names:
                if f"cand_{sp}" in cats:
                    planned.append(
                        {
                            "dataset": dataset,
                            "archive_path": candidate_archive_relpath(dataset, det, cam, sp),
                            "kind": "candidates",
                            "detector": det,
                            "camera": cam,
                            "split": sp,
                            "file_count": None,
                            "tar_size_bytes": None,
                            "unpacked_bytes": None,
                            "status": "PLANNED_OFFLINE",
                        }
                    )
                if f"lbl_{sp}" in cats:
                    planned.append(
                        {
                            "dataset": dataset,
                            "archive_path": label_archive_relpath(dataset, det, cam, sp),
                            "kind": "labels",
                            "detector": det,
                            "camera": cam,
                            "split": sp,
                            "file_count": None,
                            "tar_size_bytes": None,
                            "unpacked_bytes": None,
                            "status": "PLANNED_OFFLINE",
                        }
                    )
    return planned


def _try_load_manifest(dataset: str, req: _DatasetRequest) -> tuple[dict[str, Any] | None, str]:
    rel = manifest_relpath(dataset)
    if req.from_staging is not None:
        local = req.from_staging / _safe_relpath(rel)
        if not local.is_file():
            raise FileNotFoundError(f"Staging manifest not found: {local}")
        return load_manifest(local), f"staging:{req.from_staging}"

    if req.dry_run:
        try:
            hf_hub_download = _require_hf_download()
        except ImportError:
            return None, f"offline_plan:{req.repo_id}"
        try:
            cached = hf_hub_download(
                repo_id=req.repo_id,
                filename=rel,
                repo_type="dataset",
                local_files_only=True,
                token=req.token,
                endpoint=req.endpoint,
            )
            return load_manifest(cached), f"hf_cache:{req.repo_id}"
        except Exception:
            return None, f"offline_plan:{req.repo_id}"

    hf_hub_download = _require_hf_download()
    downloaded = hf_hub_download(
        repo_id=req.repo_id,
        filename=rel,
        repo_type="dataset",
        token=req.token,
        endpoint=req.endpoint,
    )
    return load_manifest(downloaded), f"hf:{req.repo_id}"


def _resolve_confined(root: Path, relpath: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / _safe_relpath(relpath)).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Path traversal blocked: {relpath!r}")
    return target


def _is_archive_satisfied_locally(
    entry: Mapping[str, Any], dataset: str, paths: AssetPaths
) -> bool:
    dest_root = _dest_root_for_kind(str(entry["kind"]), dataset, paths)
    files = list(entry.get("files") or [])
    if files:
        return all(
            (p := _resolve_confined(dest_root, str(item["path"]))).is_file()
            and p.stat().st_size == int(item["size_bytes"])
            for item in files
        )
    return False


def _validate_archive_members(
    members: list[tarfile.TarInfo],
    entry: Mapping[str, Any],
    rel: str,
) -> list[tuple[tarfile.TarInfo, Path]]:
    file_pairs: list[tuple[tarfile.TarInfo, Path]] = []
    for member in members:
        safe_rel = _safe_relpath(member.name)
        if member.issym() or member.islnk() or member.isdev():
            raise ValueError(f"Disallowed link/device entry in {rel}: {member.name!r}")
        if member.isfile():
            file_pairs.append((member, safe_rel))
    if len(file_pairs) != int(entry["file_count"]):
        raise ValueError(
            f"Member count mismatch for {rel}: found {len(file_pairs)}, "
            f"expected {entry['file_count']}"
        )
    declared = list(entry.get("files") or [])
    if declared:
        expected_map = {
            _safe_relpath(str(f["path"])).as_posix(): int(f["size_bytes"]) for f in declared
        }
        actual_map = {safe_rel.as_posix(): int(member.size) for member, safe_rel in file_pairs}
        if actual_map != expected_map:
            raise ValueError(f"Archive member manifest mismatch for {rel}")
    return file_pairs


def _validate_extracted_member(
    path: Path,
    kind: str,
    expected_frames: int | None,
) -> None:
    if kind == "candidates":
        validate_candidate_npz(path, expected_frames=expected_frames)
    elif kind == "labels":
        validate_label_npz(path)
    elif kind == "sdf_cache":
        validate_sdf_pkl(path)
    else:
        raise ValueError(f"Unknown archive kind: {kind!r}")


def _safe_extract_tar(tar_path: Path, dest_dir: Path, entry: Mapping[str, Any]) -> None:
    rel = str(entry["archive_path"])
    kind = str(entry.get("kind") or "")
    dataset = entry.get("dataset")
    expected_frames = dataset_frames_per_scene(str(dataset)) if dataset else None
    with tarfile.open(tar_path, mode="r") as tf:
        file_pairs = _validate_archive_members(tf.getmembers(), entry, rel)
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_root = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.extract.", dir=dest_dir.parent))
        staged_targets: list[tuple[Path, Path]] = []
        try:
            total_bytes = 0
            for member, safe_rel in file_pairs:
                staged = _resolve_confined(tmp_root, safe_rel.as_posix())
                staged.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    raise ValueError(f"Failed to read archive member {member.name!r} from {rel}")
                with src_fh, staged.open("wb") as out_fh:
                    shutil.copyfileobj(src_fh, out_fh, length=1024 * 1024)
                total_bytes += staged.stat().st_size
                if kind:
                    _validate_extracted_member(staged, kind, expected_frames)
                staged_targets.append((staged, safe_rel))
            if "unpacked_bytes" in entry and total_bytes != int(entry["unpacked_bytes"]):
                raise ValueError(
                    f"Extracted unpacked_bytes mismatch for {rel}: actual={total_bytes}, "
                    f"expected={entry['unpacked_bytes']}"
                )
            dest_dir.mkdir(parents=True, exist_ok=True)
            resolved_targets: list[tuple[Path, Path]] = []
            for staged, safe_rel in staged_targets:
                target = _resolve_confined(dest_dir, safe_rel.as_posix())
                if target.is_dir():
                    raise IsADirectoryError(f"Extraction target is an existing directory: {target}")
                resolved_targets.append((staged, target))
            for staged, target in resolved_targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged, target)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


def _verify_extracted(entry: Mapping[str, Any], dataset: str, dest_dir: Path) -> None:
    rel = str(entry["archive_path"])
    kind = str(entry["kind"])
    files = list(entry.get("files") or [])
    checked: list[Path] = []
    total_bytes = 0
    for item in files:
        p = _resolve_confined(dest_dir, str(item["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"Extracted file missing for {rel}: {p}")
        sz = p.stat().st_size
        if sz != int(item["size_bytes"]):
            raise ValueError(
                f"Extracted size mismatch for {item['path']}: actual={sz}, "
                f"expected={item['size_bytes']}"
            )
        total_bytes += sz
        checked.append(p)
    if files and total_bytes != int(entry["unpacked_bytes"]):
        raise ValueError(
            f"Extracted unpacked_bytes mismatch for {rel}: actual={total_bytes}, "
            f"expected={entry['unpacked_bytes']}"
        )
    if checked:
        sample = [checked[0]] if len(checked) == 1 else [checked[0], checked[-1]]
        expected_frames = dataset_frames_per_scene(dataset)
        for path in sample:
            _validate_extracted_member(path, kind, expected_frames)


def _clean_hf_cache_file(cached_path: Path) -> None:
    try:
        resolved = cached_path.resolve() if cached_path.is_symlink() else cached_path
        if cached_path.is_symlink():
            cached_path.unlink(missing_ok=True)
        if resolved.is_file() and ("blobs" in resolved.parts or "huggingface" in str(resolved)):
            resolved.unlink(missing_ok=True)
    except OSError:
        pass


def _fetch_one_dataset(dataset: str, req: _DatasetRequest) -> dict[str, Any]:
    manifest, source_label = _try_load_manifest(dataset, req)
    if manifest is None:
        planned = _plan_offline_archives(dataset, req)
        return {
            "dataset": dataset,
            "source": source_label,
            "selected_archives": len(planned),
            "fetched": 0,
            "skipped": 0,
            "total_tar_bytes": None,
            "total_unpacked_bytes": None,
            "archives": planned,
        }

    selected = _select_from_manifest(manifest, dataset, req)
    plan_rows: list[dict[str, Any]] = []
    need_unpacked = 0
    for entry in selected:
        ok = (not req.overwrite) and _is_archive_satisfied_locally(entry, dataset, req.paths)
        status = "LOCAL_OK" if ok else "FETCH"
        if not ok:
            need_unpacked += int(entry["unpacked_bytes"])
        plan_rows.append(
            {
                "dataset": dataset,
                "archive_path": str(entry["archive_path"]),
                "kind": str(entry["kind"]),
                "file_count": int(entry["file_count"]),
                "tar_size_bytes": int(entry["tar_size_bytes"]),
                "unpacked_bytes": int(entry["unpacked_bytes"]),
                "status": status,
                "_entry": entry,
            }
        )

    if req.dry_run:
        return {
            "dataset": dataset,
            "source": source_label,
            "selected_archives": len(plan_rows),
            "fetched": 0,
            "skipped": sum(1 for r in plan_rows if r["status"] == "LOCAL_OK"),
            "total_tar_bytes": sum(r["tar_size_bytes"] for r in plan_rows),
            "total_unpacked_bytes": sum(r["unpacked_bytes"] for r in plan_rows),
            "archives": [{k: v for k, v in r.items() if k != "_entry"} for r in plan_rows],
        }

    if need_unpacked > 0:
        check_disk_space(
            req.paths.assets_root,
            need_unpacked,
            min_free_bytes=MIN_FETCH_FREE_BUFFER_BYTES,
            context=f"genre fetch ({dataset})",
        )

    fetched = 0
    skipped = 0
    for row in plan_rows:
        entry = row["_entry"]
        rel = str(entry["archive_path"])
        if row["status"] == "LOCAL_OK":
            skipped += 1
            continue
        if req.from_staging is not None:
            tar_path = _resolve_confined(req.from_staging, rel)
            if not tar_path.is_file():
                raise FileNotFoundError(f"Staging archive missing: {tar_path}")
        else:
            hf_hub_download = _require_hf_download()
            tar_path = Path(
                hf_hub_download(
                    repo_id=req.repo_id,
                    filename=rel,
                    repo_type="dataset",
                    force_download=req.overwrite,
                    token=req.token,
                    endpoint=req.endpoint,
                )
            )
        if tar_path.stat().st_size != int(entry["tar_size_bytes"]):
            raise ValueError(
                f"Downloaded archive size mismatch for {rel}: "
                f"{tar_path.stat().st_size} != {entry['tar_size_bytes']}"
            )
        dest_dir = _dest_root_for_kind(str(entry["kind"]), dataset, req.paths)
        _safe_extract_tar(tar_path, dest_dir, entry)
        _verify_extracted(entry, dataset, dest_dir)
        fetched += 1
        print(
            f"[fetch] unpacked {rel} ({entry['file_count']} files, "
            f"{format_bytes(entry['unpacked_bytes'])})",
            flush=True,
        )
        if req.clean_cache and req.from_staging is None:
            _clean_hf_cache_file(tar_path)

    return {
        "dataset": dataset,
        "source": source_label,
        "selected_archives": len(plan_rows),
        "fetched": fetched,
        "skipped": skipped,
        "total_tar_bytes": sum(r["tar_size_bytes"] for r in plan_rows),
        "total_unpacked_bytes": sum(r["unpacked_bytes"] for r in plan_rows),
        "archives": [{k: v for k, v in r.items() if k != "_entry"} for r in plan_rows],
    }


def fetch_dataset(
    *,
    dataset: str = "graspnet1b",
    protocol: str | Path | None = None,
    detectors: Sequence[str] | str | None = None,
    camera: str | None = None,
    splits: Sequence[str] | str | None = None,
    components: Sequence[str] | str | None = None,
    dry_run: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Selectively fetch `graspnet1b`, `graspclutter6d`, or `both` from `GenRe-Datasets`.

    Optional keyword arguments: ``with_labels``, ``include_unseen``, ``clean_cache``,
    ``repo_id``, ``paths``, ``from_staging``, ``overwrite``, ``token``, ``endpoint``.
    """
    _check_unknown_kwargs(kwargs, _FETCH_DATASET_OPTS, "fetch_dataset")
    with_labels = bool(kwargs.get("with_labels", False))
    req = _DatasetRequest(
        protocol=protocol,
        detectors=detectors,
        camera=camera,
        splits=splits,
        components=_parse_components(components, with_labels=with_labels),
        with_labels=with_labels,
        include_unseen=bool(kwargs.get("include_unseen", False)),
        dry_run=dry_run,
        clean_cache=bool(kwargs.get("clean_cache", False)),
        repo_id=str(
            kwargs.get("repo_id")
            or os.environ.get("GENRE_HF_DATASET_REPO")
            or DEFAULT_HF_DATASET_REPO
        ),
        paths=kwargs.get("paths") or load_paths(),
        from_staging=Path(kwargs["from_staging"])
        if kwargs.get("from_staging") is not None
        else None,
        overwrite=bool(kwargs.get("overwrite", False)),
        token=kwargs.get("token")
        if kwargs.get("token") is not None
        else os.environ.get("HF_TOKEN"),
        endpoint=(
            kwargs.get("endpoint")
            if kwargs.get("endpoint") is not None
            else os.environ.get("HF_ENDPOINT")
        ),
    )
    datasets = parse_datasets_arg(dataset)
    results: dict[str, Any] = {}
    raw_results: dict[str, Any] = {}
    want_archives = bool(req.components & {"sdf", "candidates", "labels"})

    for ds in datasets:
        if want_archives:
            results[ds] = _fetch_one_dataset(ds, req)
        if "raw" in req.components:
            if ds == "graspnet1b":
                cam_for_raw = (
                    "both"
                    if (req.camera is None or req.camera.strip().lower() == "all")
                    else req.camera
                )
                raw_results[ds] = fetch_graspnet_raw(
                    camera=cam_for_raw,
                    dry_run=req.dry_run,
                    paths=req.paths,
                    overwrite=req.overwrite,
                )
            else:
                raw_split = (
                    req.splits
                    if isinstance(req.splits, str)
                    and req.splits.strip().lower() in ("test", "train", "all")
                    else "test"
                )
                raw_results[ds] = fetch_graspclutter6d_raw(
                    camera=req.camera or "all",
                    split=raw_split,
                    dry_run=req.dry_run,
                    paths=req.paths,
                    clean_cache=req.clean_cache,
                    overwrite=req.overwrite,
                    token=req.token,
                    endpoint=req.endpoint,
                )

    archives = [item for res in results.values() for item in res["archives"]]
    return {
        "dry_run": dry_run,
        "repo_id": req.repo_id,
        "datasets": datasets,
        "selected_archives": len(archives),
        "archives": archives,
        "by_dataset": results,
        "raw": raw_results,
    }


def fetch_models(
    *,
    models: Sequence[str] | str | None = None,
    camera: str | None = None,
    protocol: str = "generalist",
    dry_run: bool = False,
    repo_id: str | None = None,
    output_dir: str | Path | None = None,
    paths: AssetPaths | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Download selected checkpoints from the 46-checkpoint `GenRe-Models` catalog.

    Optional keyword arguments: ``from_staging``, ``overwrite``, ``token``, ``endpoint``.
    """
    _check_unknown_kwargs(kwargs, _FETCH_MODEL_OPTS, "fetch_models")
    asset_paths = paths or load_paths()
    resolved_repo = repo_id or os.environ.get("GENRE_HF_MODEL_REPO") or DEFAULT_HF_MODEL_REPO
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else (asset_paths.checkpoints_dir / "genre_models")
    )
    from_staging = Path(kwargs["from_staging"]) if kwargs.get("from_staging") is not None else None
    overwrite = bool(kwargs.get("overwrite", False))
    tok = kwargs.get("token") if kwargs.get("token") is not None else os.environ.get("HF_TOKEN")
    ep = (
        kwargs.get("endpoint")
        if kwargs.get("endpoint") is not None
        else os.environ.get("HF_ENDPOINT")
    )

    entries = _filter_model_entries(models=models, camera=camera, protocol=protocol)
    if not entries:
        raise ValueError(
            f"No release checkpoints match models={models!r}, camera={camera!r}, "
            f"protocol={protocol!r}."
        )

    plan_rows = [
        {
            "model": e.model,
            "camera": e.camera,
            "protocol": e.protocol,
            "relpath": e.relpath,
            "dest": str(target_dir / e.relpath),
            "status": "LOCAL_OK"
            if (not overwrite and (target_dir / e.relpath).is_file())
            else "FETCH",
        }
        for e in entries
    ]
    if dry_run:
        return {
            "dry_run": True,
            "repo_id": resolved_repo,
            "output_dir": str(target_dir),
            "selected": len(plan_rows),
            "models": plan_rows,
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    skipped = 0
    for row in plan_rows:
        dst = Path(row["dest"])
        if row["status"] == "LOCAL_OK":
            skipped += 1
            continue
        if from_staging is not None:
            src = _resolve_confined(from_staging, row["relpath"])
            if not src.is_file():
                raise FileNotFoundError(f"Staging checkpoint missing: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            hf_hub_download = _require_hf_download()
            hf_hub_download(
                repo_id=resolved_repo,
                filename=row["relpath"],
                repo_type="model",
                local_dir=str(target_dir),
                force_download=overwrite,
                token=tok or None,
                endpoint=ep or None,
            )
        if not dst.is_file() or dst.stat().st_size <= 0:
            raise ValueError(f"Downloaded checkpoint missing or empty: {dst}")
        fetched += 1
        print(f"[fetch:models] ready {row['relpath']} -> {dst}", flush=True)

    return {
        "dry_run": False,
        "repo_id": resolved_repo,
        "output_dir": str(target_dir),
        "selected": len(plan_rows),
        "fetched": fetched,
        "skipped": skipped,
        "models": plan_rows,
    }


def fetch_graspnet_raw(
    *,
    camera: str = "realsense",
    workers: int = 8,
    dry_run: bool = False,
    paths: AssetPaths | None = None,
    scene_range: tuple[int, int] = (0, 189),
    include_rgb: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Stream lightweight non-RGB GraspNet-1B observations (and CAD meshes) into `graspnet_root`.

    Optional keyword arguments: ``include_models`` (True), ``overwrite`` (False),
    ``url``, ``repo_id``.
    """
    _check_unknown_kwargs(kwargs, _FETCH_RAW_OPTS, "fetch_graspnet_raw")
    include_models = bool(kwargs.get("include_models", True))
    overwrite = bool(kwargs.get("overwrite", False))
    url = kwargs.get("url")
    repo_id = kwargs.get("repo_id")
    asset_paths = paths or load_paths()
    cams = normalize_camera_set(camera)
    resolved_url = resolve_graspnet_scenes_url(url=url, repo_id=repo_id)
    models_url = resolve_graspnet_scenes_url(
        repo_id=repo_id, filename=DEFAULT_GRASPNET_MODELS_FILENAME
    )
    if dry_run:
        return {
            "dry_run": True,
            "url": resolved_url,
            "models_url": models_url if include_models else None,
            "dest": str(asset_paths.graspnet_root),
            "camera": camera,
            "workers": int(workers),
            "scene_range": [int(scene_range[0]), int(scene_range[1])],
            "include_rgb": bool(include_rgb),
            "include_models": include_models,
        }
    opts = StreamOptions(workers=workers, token=os.environ.get("HF_TOKEN"))
    expected_n = max(0, int(scene_range[1]) - int(scene_range[0]) + 1)
    existing_scenes = verify_graspnet_scenes(
        asset_paths.graspnet_root,
        cameras=cams,
        min_scene=scene_range[0],
        max_scene=scene_range[1],
        include_rgb=include_rgb,
    )
    if not overwrite and expected_n > 0 and all(v == expected_n for v in existing_scenes.values()):
        report: dict[str, Any] = {
            "dest": str(asset_paths.graspnet_root.resolve()),
            "cameras": sorted(cams),
            "scene_range": [int(scene_range[0]), int(scene_range[1])],
            "skipped": True,
            "verified_complete_scenes": existing_scenes,
        }
    else:
        report = stream_graspnet_scenes(
            asset_paths.graspnet_root,
            camera=camera,
            scene_range=scene_range,
            include_rgb=include_rgb,
            url=resolved_url,
            dry_run=False,
            options=opts,
        )
    if include_models:
        existing = verify_graspnet_models(asset_paths.graspnet_root)
        if not overwrite and existing["models_present"] == existing["expected"]:
            report["models"] = {"skipped": True, "verified_models": existing}
        else:
            report["models"] = stream_graspnet_models(
                asset_paths.graspnet_root,
                repo_id=repo_id,
                dry_run=False,
                options=opts,
            )
    return report
