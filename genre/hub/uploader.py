"""Hugging Face Hub upload and remote byte-size verification for GenRe releases."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .packager import load_manifest
from .schema import (
    DATASET_CARD_RELPATH,
    DEFAULT_HF_DATASET_REPO,
    DEFAULT_HF_MODEL_REPO,
    LICENSE_RELPATH,
    MODELS_MANIFEST_RELPATH,
    SUPPORTED_DATASETS,
    _safe_relpath,
    manifest_relpath,
    normalize_dataset_name,
)

_UPLOAD_DATASET_OPTS = frozenset({"batch_size", "num_threads", "overwrite", "token", "endpoint"})


def _check_unknown_kwargs(kwargs: dict[str, Any], allowed: frozenset[str], fn_name: str) -> None:
    extra = sorted(set(kwargs) - allowed)
    if extra:
        raise TypeError(f"{fn_name}() got unexpected keyword argument(s): {', '.join(extra)}")


def _require_hf_hub() -> tuple[Any, Any, Any]:
    try:
        from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Hugging Face Hub operations require `huggingface_hub>=0.23`. "
            'Install it via `pip install -e ".[hub]"`.'
        ) from exc
    return HfApi, CommitOperationAdd, hf_hub_download


def _resolve_api(token: str | None = None, endpoint: str | None = None) -> Any:
    HfApi, _, _ = _require_hf_hub()
    tok = token if token is not None else os.environ.get("HF_TOKEN")
    ep = endpoint if endpoint is not None else os.environ.get("HF_ENDPOINT")
    kwargs: dict[str, Any] = {}
    if tok:
        kwargs["token"] = tok
    if ep:
        kwargs["endpoint"] = ep
    return HfApi(**kwargs)


def _list_remote_sizes(api: Any, repo_id: str, repo_type: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    tree = api.list_repo_tree(repo_id=repo_id, recursive=True, repo_type=repo_type)
    for item in tree:
        path = getattr(item, "path", None)
        if not path:
            continue
        size = getattr(item, "size", None)
        if size is None and getattr(item, "lfs", None) is not None:
            size = getattr(item.lfs, "size", None)
        if size is not None:
            sizes[str(path)] = int(size)
    return sizes


def _commit_with_retry(
    api: Any,
    *,
    repo_id: str,
    repo_type: str,
    operations: Sequence[Any],
    commit_message: str,
    num_threads: int = 16,
) -> Any:
    max_attempts = 4
    base_delay_s = 15.0
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return api.create_commit(
                repo_id=repo_id,
                repo_type=repo_type,
                operations=list(operations),
                commit_message=commit_message,
                num_threads=max(1, int(num_threads)),
            )
        except Exception as exc:
            if isinstance(exc, (ValueError, TypeError)):
                raise
            last_exc = exc
            if attempt >= max_attempts:
                raise
            wait_s = base_delay_s * (2 ** (attempt - 1))
            print(
                f"[upload] commit attempt {attempt}/{max_attempts} failed ({type(exc).__name__}); "
                f"retrying in {wait_s:.0f}s...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Commit failed after {max_attempts} attempts") from last_exc


def _resolve_confined(root: Path, relpath: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / _safe_relpath(relpath)).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Path traversal blocked: {relpath!r}")
    return target


def _collect_dataset_staging_files(root: Path) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    datasets: list[str] = []
    meta_files: list[str] = []
    archives: list[dict[str, Any]] = []
    for rel in (DATASET_CARD_RELPATH, LICENSE_RELPATH):
        if (root / rel).is_file():
            meta_files.append(rel)
    for ds in SUPPORTED_DATASETS:
        mrel = manifest_relpath(ds)
        mpath = root / mrel
        if not mpath.is_file():
            continue
        datasets.append(ds)
        meta_files.append(mrel)
        manifest = load_manifest(mpath)
        for entry in manifest.get("archives") or []:
            rel = _safe_relpath(str(entry["archive_path"])).as_posix()
            tar_path = _resolve_confined(root, rel)
            if not tar_path.is_file():
                raise FileNotFoundError(f"Archive listed in manifest is missing: {tar_path}")
            archives.append({"relpath": rel, "size_bytes": tar_path.stat().st_size})
    if not datasets:
        raise FileNotFoundError(
            f"No dataset manifests found under {root} (expected graspnet1b/ or graspclutter6d/)."
        )
    return datasets, meta_files, archives


def upload_dataset(
    staging_dir: str | Path,
    *,
    repo_id: str | None = None,
    private: bool = True,
    dry_run: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Upload a dual-dataset staging directory to `GenRe-Datasets` with byte-size resume.

    Optional keyword arguments: ``batch_size`` (6), ``num_threads`` (16), ``overwrite`` (False),
    ``token``, ``endpoint``.
    """
    _check_unknown_kwargs(kwargs, _UPLOAD_DATASET_OPTS, "upload_dataset")
    root = Path(staging_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Staging directory not found: {root}")
    resolved_repo = repo_id or os.environ.get("GENRE_HF_DATASET_REPO") or DEFAULT_HF_DATASET_REPO
    datasets, meta_files, archives = _collect_dataset_staging_files(root)
    planned_files = [
        {"path": rel, "size_bytes": (root / rel).stat().st_size} for rel in meta_files
    ] + [{"path": a["relpath"], "size_bytes": a["size_bytes"]} for a in archives]

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": resolved_repo,
            "repo_type": "dataset",
            "private": private,
            "datasets": datasets,
            "num_files": len(planned_files),
            "total_bytes": sum(int(f["size_bytes"]) for f in planned_files),
            "files": planned_files,
        }

    _, CommitOperationAdd, _ = _require_hf_hub()
    overwrite = bool(kwargs.get("overwrite", False))
    batch_size = max(1, int(kwargs.get("batch_size", 6)))
    num_threads = max(1, int(kwargs.get("num_threads", 16)))
    api = _resolve_api(token=kwargs.get("token"), endpoint=kwargs.get("endpoint"))
    api.create_repo(repo_id=resolved_repo, repo_type="dataset", private=private, exist_ok=True)

    meta_ops = [
        CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(root / rel)) for rel in meta_files
    ]
    if meta_ops:
        _commit_with_retry(
            api,
            repo_id=resolved_repo,
            repo_type="dataset",
            operations=meta_ops,
            commit_message="Update GenRe dataset card and manifest(s)",
            num_threads=num_threads,
        )

    remote_sizes: dict[str, int] = {}
    if not overwrite:
        try:
            remote_sizes = _list_remote_sizes(api, resolved_repo, "dataset")
        except Exception:
            remote_sizes = {}
    pending = [
        a for a in archives if overwrite or remote_sizes.get(a["relpath"]) != a["size_bytes"]
    ]
    skipped = len(archives) - len(pending)
    uploaded = 0
    for idx in range(0, len(pending), batch_size):
        chunk = pending[idx : idx + batch_size]
        ops = [
            CommitOperationAdd(path_in_repo=a["relpath"], path_or_fileobj=str(root / a["relpath"]))
            for a in chunk
        ]
        _commit_with_retry(
            api,
            repo_id=resolved_repo,
            repo_type="dataset",
            operations=ops,
            commit_message=(
                f"Upload GenRe dataset archives ({idx + 1}-{idx + len(chunk)}/{len(pending)})"
            ),
            num_threads=num_threads,
        )
        uploaded += len(chunk)

    return {
        "dry_run": False,
        "repo_id": resolved_repo,
        "repo_type": "dataset",
        "datasets": datasets,
        "uploaded": uploaded,
        "skipped": skipped,
    }


def upload_models(
    staging_dir: str | Path,
    *,
    repo_id: str | None = None,
    private: bool = True,
    dry_run: bool = False,
    overwrite: bool = False,
    token: str | None = None,
    endpoint: str | None = None,
) -> dict[str, Any]:
    """Upload a staged 46-checkpoint directory to `GenRe-Models`."""
    root = Path(staging_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Model staging directory not found: {root}")
    manifest_path = root / MODELS_MANIFEST_RELPATH
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing model manifest: {manifest_path}")
    manifest = load_manifest(manifest_path)
    resolved_repo = repo_id or os.environ.get("GENRE_HF_MODEL_REPO") or DEFAULT_HF_MODEL_REPO

    files: list[dict[str, Any]] = []
    for rel in (DATASET_CARD_RELPATH, LICENSE_RELPATH, MODELS_MANIFEST_RELPATH):
        p = root / rel
        if p.is_file():
            files.append({"path": rel, "size_bytes": p.stat().st_size})
    for entry in manifest.get("entries") or []:
        rel = _safe_relpath(str(entry["relpath"])).as_posix()
        p = _resolve_confined(root, rel)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint listed in manifest is missing: {p}")
        files.append({"path": rel, "size_bytes": p.stat().st_size})

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": resolved_repo,
            "repo_type": "model",
            "private": private,
            "num_files": len(files),
            "total_bytes": sum(int(f["size_bytes"]) for f in files),
            "files": files,
        }

    _, CommitOperationAdd, _ = _require_hf_hub()
    api = _resolve_api(token=token, endpoint=endpoint)
    api.create_repo(repo_id=resolved_repo, repo_type="model", private=private, exist_ok=True)
    remote_sizes: dict[str, int] = {}
    if not overwrite:
        try:
            remote_sizes = _list_remote_sizes(api, resolved_repo, "model")
        except Exception:
            remote_sizes = {}
    pending = [
        item for item in files if overwrite or remote_sizes.get(item["path"]) != item["size_bytes"]
    ]
    skipped = len(files) - len(pending)
    if pending:
        ops = [
            CommitOperationAdd(path_in_repo=item["path"], path_or_fileobj=str(root / item["path"]))
            for item in pending
        ]
        _commit_with_retry(
            api,
            repo_id=resolved_repo,
            repo_type="model",
            operations=ops,
            commit_message="Upload GenRe pretrained scorer checkpoints",
        )
    return {
        "dry_run": False,
        "repo_id": resolved_repo,
        "repo_type": "model",
        "num_files": len(files),
        "uploaded": len(pending),
        "skipped": skipped,
        "total_bytes": sum(int(f["size_bytes"]) for f in files),
    }


def _expected_sizes_from_manifest(manifest: Mapping[str, Any]) -> dict[str, int]:
    expected: dict[str, int] = {}
    for entry in manifest.get("archives") or []:
        expected[str(entry["archive_path"])] = int(entry["tar_size_bytes"])
    for entry in manifest.get("entries") or []:
        expected[str(entry["relpath"])] = int(entry["size_bytes"])
    return expected


def _load_expected_sizes(
    repo_id: str,
    *,
    repo_type: str,
    manifest_path: str | Path | None,
    dataset: str | None,
    token: str | None,
    endpoint: str | None,
) -> dict[str, int]:
    if manifest_path is not None:
        return _expected_sizes_from_manifest(load_manifest(manifest_path))
    _, _, hf_hub_download = _require_hf_hub()
    tok = token if token is not None else os.environ.get("HF_TOKEN")
    ep = endpoint if endpoint is not None else os.environ.get("HF_ENDPOINT")
    targets = (
        [MODELS_MANIFEST_RELPATH]
        if repo_type == "model"
        else [manifest_relpath(normalize_dataset_name(dataset))]
        if dataset is not None
        else [manifest_relpath(ds) for ds in SUPPORTED_DATASETS]
    )
    expected: dict[str, int] = {}
    for rel in targets:
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                repo_type=repo_type,
                token=tok or None,
                endpoint=ep or None,
            )
            expected.update(_expected_sizes_from_manifest(load_manifest(local)))
        except Exception:
            if len(targets) == 1:
                raise
    return expected


def verify_remote(
    repo_id: str,
    *,
    repo_type: str = "dataset",
    manifest_path: str | Path | None = None,
    dataset: str | None = None,
    token: str | None = None,
    endpoint: str | None = None,
) -> dict[str, Any]:
    """Verify remote HF file presence and exact byte sizes against manifest(s)."""
    api = _resolve_api(token=token, endpoint=endpoint)
    expected = _load_expected_sizes(
        repo_id,
        repo_type=repo_type,
        manifest_path=manifest_path,
        dataset=dataset,
        token=token,
        endpoint=endpoint,
    )
    if not expected:
        raise ValueError(f"No manifest entries found to verify against {repo_id!r}.")
    remote = _list_remote_sizes(api, repo_id, repo_type)
    missing = sorted(path for path in expected if path not in remote)
    mismatches = [
        {"path": path, "expected_bytes": exp, "remote_bytes": remote[path]}
        for path, exp in sorted(expected.items())
        if path in remote and remote[path] != exp
    ]
    matched = len(expected) - len(missing) - len(mismatches)
    return {
        "ok": not missing and not mismatches,
        "repo_id": repo_id,
        "repo_type": repo_type,
        "expected_files": len(expected),
        "matched_files": matched,
        "missing": missing,
        "size_mismatches": mismatches,
        "remote_files_seen": len(remote),
    }
