"""Release hub contracts exercised with local staging and offline dry runs."""

import io
import json
import os
import pickle
import re
import tarfile
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml

from genre.core.paths import REPO_ROOT
from genre.core.types import LabelShard, SceneShard, save_label_shard, save_scene_shard
from genre.hub import (
    DEFAULT_HF_DATASET_REPO,
    DEFAULT_HF_MODEL_REPO,
    fetch_dataset,
    fetch_models,
    fetcher,
    filter_model_entries,
    graspnet_stream,
    package_dataset,
    package_models,
    packager,
    release_model_entries,
    upload_dataset,
    upload_models,
    uploader,
    verify_staging,
)

GENERALIST_MODELS = {
    "edge_grasp",
    "gehgn",
    "generalizing_grasp",
    "giga",
    "gpd",
    "gpnet",
    "grare",
    "graspgen",
    "gtg2",
    "l2g",
    "mscq_opnet",
    "neugraspnet",
    "pointnetgpd",
    "regnet",
    "se3_dif",
    "sixdof_graspnet",
    "vgn",
    "vn_edge_grasp",
}
ZEROSHOT_MODELS = {"gehgn", "giga", "gtg2", "neugraspnet", "pointnetgpd"}
CAMERAS = {"realsense": "rs", "kinect": "kn"}
DATASETS = ("graspnet1b", "graspclutter6d")


def test_release_hub_repository_ids():
    assert DEFAULT_HF_DATASET_REPO == "jibaoyuan/GenRe-Datasets"
    assert DEFAULT_HF_MODEL_REPO == "jibaoyuan/GenRe-Models"


def test_hub_source_excludes_disallowed_digest_names():
    forbidden = re.compile(rb"sha[-_ ]?" + str(256).encode("ascii"), re.IGNORECASE)
    sources = sorted(
        p
        for p in (REPO_ROOT / "genre/hub").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    assert sources
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{number}"
        for path in sources
        for number, line in enumerate(path.read_bytes().splitlines(), start=1)
        if forbidden.search(line)
    ]
    assert not offenders, "Disallowed digest reference in " + ", ".join(offenders)


def _expected_checkpoints():
    for protocol, models in (("generalist", GENERALIST_MODELS), ("zeroshot", ZEROSHOT_MODELS)):
        for model in sorted(models):
            for camera, short in CAMERAS.items():
                suffix = "_zs_80ep" if protocol == "zeroshot" else "_80ep"
                run = f"{model}_{short}{suffix}"
                key = (model, camera, protocol)
                filename = (
                    "final_bn_recal.pt"
                    if key == ("pointnetgpd", "kinect", "generalist")
                    else "final.pt"
                )
                yield (
                    key,
                    f"{protocol}/{model}_{camera}_{protocol}.pt",
                    Path(run) / "checkpoints" / filename,
                )


def test_model_catalog_has_all_46_checkpoints_and_the_unique_recalibrated_weights():
    entries = release_model_entries()
    assert len(entries) == 46
    assert Counter(entry.protocol for entry in entries) == {"generalist": 36, "zeroshot": 10}
    assert Counter(entry.source_filename for entry in entries) == {
        "final.pt": 45,
        "final_bn_recal.pt": 1,
    }
    assert {
        (e.model, e.camera, e.protocol): (e.relpath, Path(e.source_relpath)) for e in entries
    } == {key: (dest, source) for key, dest, source in _expected_checkpoints()}


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        pytest.param(
            {"models": ["gpd"]},
            {"generalist/gpd_realsense_generalist.pt", "generalist/gpd_kinect_generalist.pt"},
            id="models-and-default-protocol",
        ),
        pytest.param(
            {"camera": "rs", "protocol": "zeroshot"},
            {f"zeroshot/{model}_realsense_zeroshot.pt" for model in ZEROSHOT_MODELS},
            id="camera-alias-and-zeroshot",
        ),
        pytest.param(
            {"models": "GEHGN, pointnetgpd", "camera": "kn", "protocol": "all"},
            {
                "generalist/gehgn_kinect_generalist.pt",
                "generalist/pointnetgpd_kinect_generalist.pt",
                "zeroshot/gehgn_kinect_zeroshot.pt",
                "zeroshot/pointnetgpd_kinect_zeroshot.pt",
            },
            id="intersection-of-all-three-selectors",
        ),
        pytest.param({"models": "gpd", "protocol": "zeroshot"}, set(), id="empty-intersection"),
    ],
)
def test_model_catalog_filters_apply_together(filters, expected):
    entries = filter_model_entries(**filters)
    assert len(entries) == len(expected)
    assert {entry.relpath for entry in entries} == expected


def test_package_models_dry_run_finds_all_reference_checkpoints(tmp_path):
    runs_dir = os.environ.get("GENRE_REF_RUNS_DIR")
    if not runs_dir:
        pytest.skip("Set GENRE_REF_RUNS_DIR to inspect the 46 reference checkpoints")
    root = Path(runs_dir)
    assert root.is_dir(), f"GENRE_REF_RUNS_DIR is not a directory: {root}"
    staging = tmp_path / "model-staging"
    plan = package_models(runs_dir=root, output_dir=staging, dry_run=True)

    assert plan["dry_run"] is True and plan["repo_id"] == DEFAULT_HF_MODEL_REPO
    assert plan["total_expected"] == plan["found_count"] == len(plan["entries"]) == 46, plan[
        "missing"
    ]
    assert plan["missing_count"] == 0 and plan["missing"] == []
    records = {entry["relpath"]: entry for entry in plan["entries"]}
    total_bytes = 0
    for key, dest, relative_source in _expected_checkpoints():
        source = root / relative_source
        record = records[dest]
        assert (record["model"], record["camera"], record["protocol"]) == key
        assert record["exists"] is True and Path(record["source_path"]) == source
        size = source.stat().st_size
        assert record["size_bytes"] == size > 0, source
        total_bytes += size
    assert plan["total_bytes"] == total_bytes
    assert not staging.exists()


@pytest.fixture
def dataset_staging(tmp_path, asset_paths, grasp_rows, monkeypatch):
    monkeypatch.delenv("GENRE_GC6D_CANDIDATES_DIR", raising=False)
    monkeypatch.delenv("GENRE_GC6D_SDF_CACHE_DIR", raising=False)
    staging = tmp_path / "dataset-staging"
    archive_sources = {}
    for dataset, camera, scene_id, frame_count, sdf_name in (
        ("graspnet1b", "realsense", 100, 256, "sdf_cache_88objs.tar"),
        ("graspclutter6d", "kinect", 7, 13, "sdf_cache_200objs.tar"),
    ):
        candidate = asset_paths.candidate_shard("gn", camera, "test", scene_id, dataset=dataset)
        candidate.parent.mkdir(parents=True)
        offsets = np.full(frame_count + 1, 2, dtype=np.int32)
        offsets[:3] = [0, 1, 1]
        np.savez(candidate, grasps=grasp_rows[:2], offsets=offsets)
        archive_sources[f"{dataset}/candidates/gn_{camera}_test.tar"] = candidate

        sdf = asset_paths.dataset_sdf_cache_dir(dataset) / "000.pkl"
        sdf.parent.mkdir(parents=True)
        sdf.write_bytes(pickle.dumps((np.zeros((3, 3)), None), protocol=4))
        archive_sources[f"{dataset}/sdf_cache/{sdf_name}"] = sdf

    labels = asset_paths.label_shard("gn", "rs", 100, split="test")
    labels.parent.mkdir(parents=True)
    np.savez(
        labels,
        mu_min=np.array([0.2, -1], dtype=np.float32),
        collision=np.array([False, True]),
        empty=np.array([False, False]),
        object_id=np.array([0, -1], dtype=np.int8),
    )
    archive_sources["graspnet1b/labels/gn_realsense_test.tar"] = labels

    for dataset in DATASETS:
        package_dataset(dataset=dataset, output_dir=staging, paths=asset_paths, workers=1)
    return staging, archive_sources


def _assert_card_license(path, repo_id):
    card = path.read_text(encoding="utf-8")
    delimiter, frontmatter, body = card.split("---\n", 2)
    assert delimiter == ""
    metadata = yaml.safe_load(frontmatter)
    assert metadata["license_name"] == "mitnc-1.0"
    assert metadata["spdx_license_identifier"] == "LicenseRef-MITNC-1.0"
    assert repo_id in body


def test_dual_dataset_staging_verifies_and_fetches_then_skips_cached_archives(
    tmp_path, asset_paths, dataset_staging, monkeypatch
):
    staging, archive_sources = dataset_staging
    _assert_card_license(staging / "README.md", DEFAULT_HF_DATASET_REPO)
    counts = {"graspnet1b": 3, "graspclutter6d": 2}
    for dataset, count in counts.items():
        manifest = json.loads(
            (staging / dataset / "metadata/manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["dataset"] == dataset
        assert manifest["repo_id"] == DEFAULT_HF_DATASET_REPO and manifest["license"] == "MITNC-1.0"
        expected = {
            rel: path for rel, path in archive_sources.items() if rel.startswith(f"{dataset}/")
        }
        assert {entry["archive_path"] for entry in manifest["archives"]} == expected.keys()
        verified = verify_staging(staging, dataset=dataset, full_npz_check=True)
        assert verified["archives_verified"] == verified["checked_members"] == count
        assert verified["total_files_verified"] == count
        assert verified["total_tar_bytes"] == sum(
            (staging / rel).stat().st_size for rel in expected
        )
        assert verified["total_unpacked_bytes"] == sum(
            path.stat().st_size for path in expected.values()
        )

    dest = tmp_path / "restored-assets"
    dest_paths = replace(
        asset_paths,
        assets_root=dest,
        candidates_dir=dest / "candidates",
        labels_dir=dest / "labels",
        sdf_cache_dir=dest / "sdf_cache",
    )
    download = Mock(side_effect=AssertionError("Local staging must not load the Hub client"))
    monkeypatch.setattr(fetcher, "_require_hf_download", download)
    fetch_options = {
        "dataset": "both",
        "detectors": ["gn"],
        "with_labels": True,
        "from_staging": staging,
        "paths": dest_paths,
    }
    first = fetch_dataset(**fetch_options)
    assert first["dry_run"] is False and first["selected_archives"] == 5
    assert first["datasets"] == list(DATASETS)
    assert {row["status"] for row in first["archives"]} == {"FETCH"}
    for dataset, count in counts.items():
        assert first["by_dataset"][dataset]["fetched"] == count
        assert first["by_dataset"][dataset]["skipped"] == 0

    mtimes = {}
    for rel, source in archive_sources.items():
        extracted = dest / source.relative_to(asset_paths.assets_root)
        assert extracted.read_bytes() == source.read_bytes(), rel
        mtimes[extracted] = extracted.stat().st_mtime_ns
        (staging / rel).unlink()

    second = fetch_dataset(**fetch_options)
    assert second["selected_archives"] == 5
    assert {row["status"] for row in second["archives"]} == {"LOCAL_OK"}
    for dataset, count in counts.items():
        assert second["by_dataset"][dataset]["fetched"] == 0
        assert second["by_dataset"][dataset]["skipped"] == count
    assert {path: path.stat().st_mtime_ns for path in mtimes} == mtimes
    download.assert_not_called()


def test_tar_extraction_rejects_a_parent_member_before_writing(tmp_path):
    archive = tmp_path / "candidates.tar"
    content = b"synthetic member bytes"
    with tarfile.open(archive, "w") as tar:
        for name in ("gn/realsense/test/scene_0100.npz", "../outside.npz"):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))

    destination = tmp_path / "extract"
    with pytest.raises(ValueError, match=r"Path traversal blocked.*\.\./outside\.npz"):
        fetcher._safe_extract_tar(
            archive, destination, {"archive_path": archive.name, "file_count": 2}
        )
    assert not (tmp_path / "outside.npz").exists()
    assert not list(destination.rglob("*"))


def test_tar_extraction_preflights_directory_targets_before_writing_any_file(tmp_path):
    destination = tmp_path / "extract"
    first = destination / "scene_0100.npz"
    conflict = destination / "scene_0101.npz"
    conflict.mkdir(parents=True)
    first.write_bytes(b"existing shard")
    marker = conflict / "keep.txt"
    marker.write_bytes(b"existing directory contents")

    archive = tmp_path / "candidates.tar"
    content = b"new shard contents"
    with tarfile.open(archive, "w") as tar:
        for target in (first, conflict):
            member = tarfile.TarInfo(target.name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))

    with pytest.raises(IsADirectoryError, match=r"scene_0101\.npz"):
        fetcher._safe_extract_tar(
            archive, destination, {"archive_path": archive.name, "file_count": 2}
        )
    assert first.read_bytes() == b"existing shard"
    assert marker.read_bytes() == b"existing directory contents"
    assert set(destination.rglob("*")) == {first, conflict, marker}
    assert set(tmp_path.iterdir()) == {archive, destination}


def test_graspnet_stream_rejects_empty_valid_tar(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w"):
        pass
    size = buffer.tell()
    buffer.seek(0)
    stream = Mock(
        wraps=buffer,
        pos=size,
        total_size=size,
        extracted_files=0,
        extracted_bytes=0,
        skipped_files=0,
    )
    monkeypatch.setattr(graspnet_stream, "ParallelRangeHTTPStream", Mock(return_value=stream))

    destination = tmp_path / "graspnet"
    with pytest.raises(RuntimeError, match="zero complete scenes"):
        graspnet_stream.stream_graspnet_scenes(
            destination, scene_range=(0, 0), options=graspnet_stream.StreamOptions(quiet=True)
        )
    stream.close.assert_called_once_with()
    assert not list(destination.iterdir())


def test_graspnet_models_stream_filters_nontextured_ply_and_rejects_empty(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tf:
        for name, payload in (
            ("models/000/nontextured.ply", b"ply\nend_header\n"),
            ("models/000/textured.sdf", b"skip-sdf"),
            ("models/000/textured.obj", b"skip-obj"),
            ("models/001/nontextured.ply", b"ply\nend_header\n"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    size = buffer.tell()
    buffer.seek(0)
    stream = Mock(
        wraps=buffer,
        pos=size,
        total_size=size,
        extracted_files=0,
        extracted_bytes=0,
        skipped_files=0,
    )
    monkeypatch.setattr(graspnet_stream, "ParallelRangeHTTPStream", Mock(return_value=stream))

    destination = tmp_path / "graspnet"
    report = graspnet_stream.stream_graspnet_models(
        destination, options=graspnet_stream.StreamOptions(quiet=True)
    )
    stream.close.assert_called_once_with()
    assert report["models_seen"] == 2
    assert report["extracted_files"] == 2
    assert report["skipped_files"] == 2
    assert report["verified_models"] == {"models_present": 2, "expected": 88}
    assert (destination / "models/000/nontextured.ply").is_file()
    assert (destination / "models/001/nontextured.ply").is_file()
    assert not (destination / "models/000/textured.sdf").exists()

    empty_buf = io.BytesIO()
    with tarfile.open(fileobj=empty_buf, mode="w"):
        pass
    empty_size = empty_buf.tell()
    empty_buf.seek(0)
    empty_stream = Mock(
        wraps=empty_buf,
        pos=empty_size,
        total_size=empty_size,
        extracted_files=0,
        extracted_bytes=0,
        skipped_files=0,
    )
    monkeypatch.setattr(graspnet_stream, "ParallelRangeHTTPStream", Mock(return_value=empty_stream))
    with pytest.raises(RuntimeError, match="zero CAD meshes"):
        graspnet_stream.stream_graspnet_models(
            tmp_path / "empty", options=graspnet_stream.StreamOptions(quiet=True)
        )


def test_fetch_graspnet_raw_dry_run_includes_models_url_toggle(asset_paths):
    plan = fetcher.fetch_graspnet_raw(camera="rs", dry_run=True, paths=asset_paths)
    assert plan["include_models"] is True
    assert str(plan["models_url"]).endswith("/models.tar")
    plan_no = fetcher.fetch_graspnet_raw(
        camera="rs", dry_run=True, paths=asset_paths, include_models=False
    )
    assert plan_no["include_models"] is False
    assert plan_no["models_url"] is None


def test_fetch_dataset_dry_run_uses_only_the_local_manifest_cache(
    tmp_path, asset_paths, monkeypatch
):
    cached_manifest = Mock(side_effect=FileNotFoundError("Empty local Hub cache"))
    monkeypatch.setattr(fetcher, "_require_hf_download", Mock(return_value=cached_manifest))
    plan = fetch_dataset(
        dataset="both",
        detectors="gn",
        camera="rs",
        splits="test",
        components="candidates",
        dry_run=True,
        repo_id=DEFAULT_HF_DATASET_REPO,
        paths=asset_paths,
    )

    assert plan["dry_run"] is True and plan["selected_archives"] == 2
    assert {row["archive_path"] for row in plan["archives"]} == {
        "graspnet1b/candidates/gn_realsense_test.tar",
        "graspclutter6d/candidates/gn_realsense_test.tar",
    }
    assert {row["status"] for row in plan["archives"]} == {"PLANNED_OFFLINE"}
    assert cached_manifest.call_count == 2
    for download_call, dataset in zip(cached_manifest.call_args_list, DATASETS, strict=True):
        assert download_call.kwargs["local_files_only"] is True
        assert download_call.kwargs["repo_type"] == "dataset"
        assert download_call.kwargs["filename"] == f"{dataset}/metadata/manifest.json"
        assert plan["by_dataset"][dataset]["fetched"] == 0
    assert list(tmp_path.iterdir()) == []


def test_fetch_models_dry_run_neither_downloads_nor_creates_a_destination(
    tmp_path, asset_paths, monkeypatch
):
    download = Mock(side_effect=AssertionError("Model dry run must not load the Hub client"))
    monkeypatch.setattr(fetcher, "_require_hf_download", download)
    destination = tmp_path / "models"
    plan = fetch_models(
        models="gehgn",
        camera="rs",
        dry_run=True,
        output_dir=destination,
        paths=asset_paths,
        repo_id=DEFAULT_HF_MODEL_REPO,
    )

    assert plan["dry_run"] is True and plan["selected"] == 1
    (entry,) = plan["models"]
    assert entry["relpath"] == "generalist/gehgn_realsense_generalist.pt"
    assert entry["status"] == "FETCH" and Path(entry["dest"]) == destination / entry["relpath"]
    assert not destination.exists()
    download.assert_not_called()


def test_fetch_models_rejects_empty_download_and_recovers_on_forced_retry(
    tmp_path, asset_paths, monkeypatch
):
    destination = tmp_path / "models"
    relpath = "generalist/gehgn_realsense_generalist.pt"
    checkpoint = destination / relpath
    weight = torch.tensor([0.5])

    def download_checkpoint(*, filename, local_dir, force_download, **_kwargs):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if force_download:
            torch.save({"state_dict": {"bias": weight}}, path)
        else:
            path.touch()
        return str(path)

    download = Mock(side_effect=download_checkpoint)
    monkeypatch.setattr(fetcher, "_require_hf_download", lambda: download)
    options = {
        "models": "gehgn",
        "camera": "rs",
        "paths": asset_paths,
        "output_dir": destination,
        "repo_id": DEFAULT_HF_MODEL_REPO,
    }
    with pytest.raises(ValueError, match=r"Downloaded checkpoint missing or empty: .*\.pt"):
        fetch_models(**options)
    assert checkpoint.stat().st_size == 0

    result = fetch_models(**options, overwrite=True)

    assert (result["fetched"], result["skipped"]) == (1, 0)
    assert [call.kwargs["force_download"] for call in download.call_args_list] == [False, True]
    assert all(call.kwargs["filename"] == relpath for call in download.call_args_list)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.testing.assert_close(payload["state_dict"]["bias"], weight)


@pytest.fixture
def forbid_hub_upload(monkeypatch):
    api = Mock(side_effect=AssertionError("Upload dry run must not create a Hub API client"))
    hub = Mock(side_effect=AssertionError("Upload dry run must not load the Hub client"))
    monkeypatch.setattr(uploader, "_resolve_api", api)
    monkeypatch.setattr(uploader, "_require_hf_hub", hub)
    yield
    api.assert_not_called()
    hub.assert_not_called()


def _assert_upload_plan(plan, staging, expected_files):
    assert plan["dry_run"] is True and plan["private"] is True
    assert plan["num_files"] == len(expected_files)
    sizes = {rel: (staging / rel).stat().st_size for rel in expected_files}
    assert {item["path"]: item["size_bytes"] for item in plan["files"]} == sizes
    assert plan["total_bytes"] == sum(sizes.values()) > 0


@pytest.mark.usefixtures("forbid_hub_upload")
def test_upload_dataset_dry_run_plans_both_manifests_and_all_archives(dataset_staging):
    staging, archive_sources = dataset_staging
    plan = upload_dataset(staging, repo_id=DEFAULT_HF_DATASET_REPO, dry_run=True)
    assert plan["repo_type"] == "dataset" and plan["repo_id"] == DEFAULT_HF_DATASET_REPO
    assert plan["datasets"] == list(DATASETS)
    _assert_upload_plan(
        plan,
        staging,
        {
            "README.md",
            "LICENSE",
            *archive_sources,
            *(f"{ds}/metadata/manifest.json" for ds in DATASETS),
        },
    )


@pytest.mark.usefixtures("forbid_hub_upload")
def test_missing_staging_archive_blocks_fetch_and_upload(dataset_staging, asset_paths, tmp_path):
    staging, _ = dataset_staging
    archive = staging / "graspclutter6d/candidates/gn_kinect_test.tar"
    archive.unlink()
    dest = tmp_path / "missing_archive_fetch"
    paths = replace(asset_paths, assets_root=dest)

    with pytest.raises(FileNotFoundError, match=r"Staging archive missing: .*gn_kinect_test\.tar"):
        fetch_dataset(
            dataset="graspclutter6d",
            camera="kinect",
            detectors="gn",
            components="candidates",
            from_staging=staging,
            paths=paths,
        )
    assert not list(dest.rglob("*.npz"))

    with pytest.raises(FileNotFoundError, match=r"Archive listed in manifest is missing: .*\.tar"):
        upload_dataset(staging)


def test_upload_dataset_retries_only_the_pending_archive(dataset_staging, monkeypatch):
    staging, sources = dataset_staging
    pending = "graspclutter6d/candidates/gn_kinect_test.tar"
    api = Mock()
    api.list_repo_tree.return_value = [
        SimpleNamespace(path=rel, size=(staging / rel).stat().st_size)
        for rel in sources
        if rel != pending
    ]
    api.create_commit.side_effect = [None, TimeoutError("transient upload failure"), None]
    sleep = Mock()
    monkeypatch.setattr(uploader, "_resolve_api", lambda **_kwargs: api)
    monkeypatch.setattr(uploader, "_require_hf_hub", lambda: (None, SimpleNamespace, None))
    monkeypatch.setattr(uploader.time, "sleep", sleep)

    result = upload_dataset(staging, repo_id=DEFAULT_HF_DATASET_REPO, batch_size=1)

    assert (result["uploaded"], result["skipped"]) == (1, len(sources) - 1)
    metadata_commit, first_attempt, retry = api.create_commit.call_args_list
    assert {op.path_in_repo for op in metadata_commit.kwargs["operations"]} == {
        "README.md",
        "LICENSE",
        *(f"{dataset}/metadata/manifest.json" for dataset in DATASETS),
    }
    assert first_attempt == retry
    (operation,) = retry.kwargs["operations"]
    assert (operation.path_in_repo, operation.path_or_fileobj) == (pending, str(staging / pending))
    sleep.assert_called_once()


def test_verify_remote_reports_missing_and_short_archives(dataset_staging, monkeypatch):
    staging, _ = dataset_staging
    manifest = staging / "graspnet1b/metadata/manifest.json"
    sizes = {
        entry["archive_path"]: entry["tar_size_bytes"]
        for entry in json.loads(manifest.read_text(encoding="utf-8"))["archives"]
    }
    candidates = "graspnet1b/candidates/gn_realsense_test.tar"
    labels = "graspnet1b/labels/gn_realsense_test.tar"
    sdf = "graspnet1b/sdf_cache/sdf_cache_88objs.tar"
    api = Mock()
    api.list_repo_tree.return_value = [
        SimpleNamespace(path=candidates, lfs=SimpleNamespace(size=sizes[candidates])),
        SimpleNamespace(path=labels, size=sizes[labels] - 1),
        SimpleNamespace(path="README.md", size=100),
    ]
    monkeypatch.setattr(uploader, "_resolve_api", lambda **_kwargs: api)

    result = uploader.verify_remote(DEFAULT_HF_DATASET_REPO, manifest_path=manifest)

    assert result["ok"] is False
    assert (result["expected_files"], result["matched_files"], result["remote_files_seen"]) == (
        3,
        1,
        3,
    )
    assert result["missing"] == [sdf]
    assert result["size_mismatches"] == [
        {"path": labels, "expected_bytes": sizes[labels], "remote_bytes": sizes[labels] - 1}
    ]
    api.list_repo_tree.assert_called_once_with(
        repo_id=DEFAULT_HF_DATASET_REPO, recursive=True, repo_type="dataset"
    )


@pytest.mark.usefixtures("forbid_hub_upload")
def test_package_models_writes_licensed_card_and_upload_dry_run_plans_all_staged_files(tmp_path):
    runs_root = tmp_path / "fake-runs"
    runs_root.mkdir()
    seed_checkpoint = runs_root / "fixture.pt"
    torch.save({"state_dict": {"linear.weight": torch.tensor([[0.25, 0.75]])}}, seed_checkpoint)
    relpaths = set()
    for _, relpath, source in _expected_checkpoints():
        checkpoint = runs_root / source
        checkpoint.parent.mkdir(parents=True)
        checkpoint.hardlink_to(seed_checkpoint)
        relpaths.add(relpath)

    staging = tmp_path / "model-staging"
    packaged = package_models(runs_dir=runs_root, output_dir=staging)
    assert packaged["found_count"] == 46 and packaged["missing_count"] == 0
    assert {entry["relpath"] for entry in packaged["entries"]} == relpaths
    _assert_card_license(staging / "README.md", DEFAULT_HF_MODEL_REPO)
    manifest_relpath = "metadata/models_manifest.json"
    manifest = json.loads((staging / manifest_relpath).read_text(encoding="utf-8"))
    assert manifest["license"] == "MITNC-1.0" and manifest["total_checkpoints"] == 46
    assert manifest["repo_id"] == DEFAULT_HF_MODEL_REPO

    plan = upload_models(staging, repo_id=DEFAULT_HF_MODEL_REPO, dry_run=True)
    assert plan["repo_type"] == "model" and plan["repo_id"] == DEFAULT_HF_MODEL_REPO
    _assert_upload_plan(plan, staging, {"README.md", "LICENSE", manifest_relpath, *relpaths})


def test_package_models_recovers_truncated_cache_and_rejects_same_size_corruption(
    tmp_path, monkeypatch
):
    (entry,) = filter_model_entries(models="gpd", camera="rs", protocol="generalist")
    monkeypatch.setattr(packager, "release_model_entries", lambda: [entry])
    runs = tmp_path / "runs"
    source = runs / entry.source_run / "checkpoints" / entry.source_filename
    source.parent.mkdir(parents=True)
    weight = torch.tensor([[0.25, 0.75]])
    torch.save({"state_dict": {"linear.weight": weight}}, source)
    original = source.read_bytes()
    half = original[: len(original) // 2]
    staging = tmp_path / "model_staging"
    cached = staging / entry.relpath
    cached.parent.mkdir(parents=True)
    cached.write_bytes(half)

    packaged = package_models(runs_dir=runs, output_dir=staging, protocols="generalist")
    assert packaged["entries"][0]["size_bytes"] == len(original)
    assert cached.read_bytes() == original

    cached.write_bytes(half.ljust(len(original), b"\0"))
    with pytest.raises(RuntimeError, match="failed finding central directory"):
        package_models(runs_dir=runs, output_dir=staging, protocols="generalist")

    package_models(runs_dir=runs, output_dir=staging, protocols="generalist", overwrite=True)
    loaded = torch.load(cached, map_location="cpu", weights_only=True)
    torch.testing.assert_close(loaded["state_dict"]["linear.weight"], weight)


def test_commit_with_retry_fails_fast_on_value_error(monkeypatch):
    from genre.hub import uploader

    calls = 0

    class FakeApi:
        def create_commit(self, **kwargs):
            nonlocal calls
            calls += 1
            raise ValueError("Invalid metadata in README.md")

    monkeypatch.setattr(uploader.time, "sleep", lambda _: (_ for _ in ()).throw(AssertionError()))
    with pytest.raises(ValueError, match="Invalid metadata"):
        uploader._commit_with_retry(
            FakeApi(),
            repo_id="user/repo",
            repo_type="model",
            operations=[],
            commit_message="test",
        )
    assert calls == 1


def test_gc6d_labels_pack_and_fetch_round_trip(tmp_path, asset_paths, monkeypatch):
    from genre.hub.schema import label_archive_relpath

    assert label_archive_relpath("graspclutter6d", "gn", "kn", "test") == (
        "graspclutter6d/labels/gn_kinect_test.tar"
    )
    cand = asset_paths.candidate_shard("gn", "kn", "test", 199, dataset="graspclutter6d")
    lbl = asset_paths.label_shard("gn", "kn", 199, split="test", dataset="graspclutter6d")
    cand.parent.mkdir(parents=True, exist_ok=True)
    lbl.parent.mkdir(parents=True, exist_ok=True)
    grasps = np.zeros((2, 17), dtype=np.float32)
    offsets = np.array([0] * 13 + [2], dtype=np.int32)
    save_scene_shard(cand, SceneShard(grasps=grasps, offsets=offsets))
    save_label_shard(
        lbl,
        LabelShard(
            mu_min=np.array([0.4, -1.0], dtype=np.float32),
            collision=np.array([False, False]),
            empty=np.array([False, True]),
            object_id=np.array([0, -1], dtype=np.int8),
            mu_exact=np.array([0.35, -1.0], dtype=np.float32),
            collision_type=np.array([0, 0], dtype=np.uint8),
            collision_pts=np.array([0, 0], dtype=np.uint16),
            closed_width=np.array([0.04, 0.0], dtype=np.float16),
        ),
    )
    staging = tmp_path / "staging"
    manifest = package_dataset(
        dataset="graspclutter6d",
        output_dir=staging,
        camera="kinect",
        detectors=["gn"],
        splits=["test", "labels_test"],
        paths=asset_paths,
        workers=1,
    )
    assert {e["archive_path"] for e in manifest["archives"]} == {
        "graspclutter6d/candidates/gn_kinect_test.tar",
        "graspclutter6d/labels/gn_kinect_test.tar",
    }
    verified = verify_staging(staging, dataset="graspclutter6d", full_npz_check=True)
    assert verified["archives_verified"] == 2
    dest = tmp_path / "dest"
    dest_paths = replace(
        asset_paths,
        assets_root=dest,
        candidates_dir=dest / "candidates",
        labels_dir=dest / "labels",
        sdf_cache_dir=dest / "sdf_cache",
    )
    monkeypatch.setattr(
        fetcher,
        "_require_hf_download",
        Mock(side_effect=AssertionError("Local staging must not hit Hub")),
    )
    res = fetch_dataset(
        dataset="graspclutter6d",
        camera="kinect",
        detectors=["gn"],
        components=["candidates", "labels"],
        from_staging=staging,
        paths=dest_paths,
    )
    assert res["selected_archives"] == 2
    restored = dest_paths.label_shard("gn", "kn", 199, split="test", dataset="graspclutter6d")
    assert restored.read_bytes() == lbl.read_bytes()


def test_parse_camera_arg_supports_four_gc6d_cameras_and_guards_graspnet():
    from genre.hub.schema import parse_camera_arg

    assert parse_camera_arg("all", dataset="graspclutter6d") == [
        "realsense",
        "kinect",
        "d415",
        "zivid",
    ]
    assert parse_camera_arg("both", dataset="graspclutter6d") == ["realsense", "kinect"]
    assert parse_camera_arg("realsense-d415,zivid2", dataset="graspclutter6d") == ["d415", "zivid"]
    assert parse_camera_arg("all", dataset="graspnet1b") == ["realsense", "kinect"]
    with pytest.raises(ValueError, match="graspnet1b.*does not support camera"):
        parse_camera_arg("zivid", dataset="graspnet1b")


def test_gc6d_four_camera_pack_and_fetch_round_trip(tmp_path, asset_paths, monkeypatch):
    for cam in ("d415", "zivid"):
        cand = asset_paths.candidate_shard("gn", cam, "test", 199, dataset="graspclutter6d")
        cand.parent.mkdir(parents=True, exist_ok=True)
        save_scene_shard(
            cand,
            SceneShard(
                grasps=np.zeros((1, 17), dtype=np.float32),
                offsets=np.array([0] * 13 + [1], dtype=np.int32),
            ),
        )
    staging = tmp_path / "staging"
    manifest = package_dataset(
        dataset="graspclutter6d",
        output_dir=staging,
        camera="all",
        detectors=["gn"],
        splits=["test"],
        paths=asset_paths,
        workers=1,
    )
    assert {e["archive_path"] for e in manifest["archives"]} == {
        "graspclutter6d/candidates/gn_d415_test.tar",
        "graspclutter6d/candidates/gn_zivid_test.tar",
    }
    dest = tmp_path / "dest"
    dest_paths = replace(asset_paths, assets_root=dest)
    monkeypatch.setattr(
        fetcher,
        "_require_hf_download",
        Mock(side_effect=AssertionError("Local staging must not hit Hub")),
    )
    res = fetch_dataset(
        dataset="graspclutter6d",
        camera="d415,zivid",
        detectors=["gn"],
        components=["candidates"],
        from_staging=staging,
        paths=dest_paths,
    )
    assert res["selected_archives"] == 2
    assert dest_paths.candidate_shard("gn", "d415", "test", 199, dataset="graspclutter6d").is_file()
    assert dest_paths.candidate_shard(
        "gn", "zivid", "test", 199, dataset="graspclutter6d"
    ).is_file()


def test_fetch_gc6d_raw_dry_run_and_disk_guard(tmp_path, asset_paths, monkeypatch):
    from genre.hub import gc6d_raw

    plan = gc6d_raw.fetch_graspclutter6d_raw(
        camera="all",
        split="test",
        dry_run=True,
        paths=asset_paths,
    )
    assert plan["dry_run"] is True
    assert plan["repo_id"] == gc6d_raw.DEFAULT_GC6D_RAW_REPO
    assert plan["cameras"] == ["realsense", "kinect", "d415", "zivid"]
    assert plan["expected_scenes"] == 235
    assert [a["filename"] for a in plan["archives"]] == [
        "split_info.7z",
        "scenes.7z.001",
        "scenes.7z.002",
        "scenes.7z.003",
        "scenes.7z.004",
        "scenes.7z.005",
    ]
    assert plan["include_models"] is False
    assert not asset_paths.graspclutter6d_root.exists()

    plan_all = gc6d_raw.fetch_graspclutter6d_raw(
        camera="d415,zivid2",
        split="all",
        include_models=True,
        include_dex_models=True,
        dry_run=True,
        paths=asset_paths,
    )
    assert plan_all["cameras"] == ["d415", "zivid"]
    assert plan_all["expected_scenes"] == 648
    names = [a["filename"] for a in plan_all["archives"]]
    assert "models_m.7z" in names and "dex_models.7z" in names

    # Verify disk space preflight rejects insufficient space before downloading 189 GiB.
    monkeypatch.setattr(gc6d_raw, "find_7z_binary", Mock(return_value="7z"))
    split_dir = asset_paths.graspclutter6d_root / "split_info"
    split_dir.mkdir(parents=True)
    (split_dir / "grasp_test_scene_ids.json").write_text('["000002"]', encoding="utf-8")
    (split_dir / "grasp_train_scene_ids.json").write_text('["000005"]', encoding="utf-8")
    monkeypatch.setattr(
        gc6d_raw,
        "check_disk_space",
        Mock(side_effect=RuntimeError("Insufficient free disk space")),
    )
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        gc6d_raw.fetch_graspclutter6d_raw(camera="zivid", split="test", paths=asset_paths)


def test_gc6d_raw_audit_blocks_path_traversal(tmp_path, monkeypatch):
    from genre.hub import gc6d_raw

    fake = Mock(
        returncode=0,
        stdout=(
            "Path = fake.7z\n----------\nPath = scenes/000002/scene_gt.json\nPath = ../evil.txt\n"
        ),
        stderr="",
    )
    monkeypatch.setattr(gc6d_raw.subprocess, "run", Mock(return_value=fake))
    with pytest.raises(ValueError, match="Unsafe path"):
        gc6d_raw._audit_7z_member_paths(tmp_path / "fake.7z", "7z")


def test_fetch_gc6d_raw_7z_selective_extract_and_idempotent_skip(tmp_path, asset_paths):
    import shutil
    import subprocess

    from genre.hub import gc6d_raw

    sevenzip = shutil.which("7zz") or shutil.which("7z") or shutil.which("7za")
    if sevenzip is None:
        pytest.skip("7-Zip binary unavailable in test environment")

    src = tmp_path / "raw_src"
    (src / "split_info").mkdir(parents=True)
    (src / "split_info" / "grasp_test_scene_ids.json").write_text('["000002"]', encoding="utf-8")
    (src / "split_info" / "grasp_train_scene_ids.json").write_text('["000005"]', encoding="utf-8")

    # Build one test scene (2) and one train scene (5), each with all 4 cameras + rgb.
    for sid in (2, 5):
        sdir = src / "scenes" / f"{sid:06d}"
        for sub in ("depth", "label", "rgb"):
            (sdir / sub).mkdir(parents=True)
        (sdir / "scene_camera.json").write_text("{}", encoding="utf-8")
        (sdir / "scene_gt.json").write_text("{}", encoding="utf-8")
        for fid in range(13):
            for off in (1, 2, 3, 4):
                img_id = fid * 4 + off
                (sdir / "depth" / f"{img_id:06d}.png").write_bytes(b"depth")
                (sdir / "label" / f"{img_id:06d}.png").write_bytes(b"label")
                (sdir / "rgb" / f"{img_id:06d}.png").write_bytes(b"rgb")

    staging = tmp_path / "gc6d_staging"
    staging.mkdir()
    subprocess.run(
        [sevenzip, "a", str(staging / "split_info.7z"), "split_info"],
        cwd=src,
        check=True,
        capture_output=True,
    )
    # Create a real 5-part multi-volume archive (`scenes.7z.001..005`) via small split volume size.
    raw_scenes_7z = tmp_path / "scenes_single.7z"
    subprocess.run(
        [sevenzip, "a", "-mx=0", str(raw_scenes_7z), "scenes"],
        cwd=src,
        check=True,
        capture_output=True,
    )
    blob = raw_scenes_7z.read_bytes()
    part_sz = max(1, (len(blob) + 4) // 5)
    for idx, part_name in enumerate(gc6d_raw.GC6D_SCENE_ARCHIVE_PARTS):
        chunk = blob[idx * part_sz : (idx + 1) * part_sz]
        (staging / part_name).write_bytes(chunk)

    report = gc6d_raw.fetch_graspclutter6d_raw(
        camera="d415,zivid",
        split="test",
        include_rgb=False,
        from_staging=staging,
        paths=asset_paths,
        workers=2,
    )
    assert report["skipped"] is False
    assert report["verified_complete_scenes"] == {"d415": 1, "zivid": 1}
    dest = asset_paths.graspclutter6d_root
    # Test scene 2 extracted for d415/zivid only: no RGB, no RS/KN, no train scene 5.
    assert (dest / "scenes/000002/depth/000001.png").is_file()
    assert (dest / "scenes/000002/depth/000004.png").is_file()
    assert not (dest / "scenes/000002/depth/000002.png").exists()
    assert not (dest / "scenes/000002/rgb").exists()
    assert not (dest / "scenes/000005").exists()

    # Second call skips extraction idempotently.
    report2 = gc6d_raw.fetch_graspclutter6d_raw(
        camera="d415,zivid",
        split="test",
        include_rgb=False,
        from_staging=staging,
        paths=asset_paths,
        workers=2,
    )
    assert report2["skipped"] is True
    assert report2["verified_complete_scenes"] == {"d415": 1, "zivid": 1}


def _seed_gc6d_splits(dest: Path) -> None:
    from genre.datasets.graspclutter6d import GC6D_ENV_SPLITS

    split_dir = dest / "split_info"
    split_dir.mkdir(parents=True, exist_ok=True)
    test_ids = [f"{sid:06d}" for sid in GC6D_ENV_SPLITS["test"]]
    (split_dir / "grasp_test_scene_ids.json").write_text(json.dumps(test_ids), encoding="utf-8")
    (split_dir / "grasp_train_scene_ids.json").write_text('["000005"]', encoding="utf-8")


def _seed_hf_cache(cache_dir: Path, filenames: tuple[str, ...]) -> None:
    repo_cache = cache_dir / "datasets--GraspClutter6D--GraspClutter6D"
    refs_dir = repo_cache / "refs"
    snap_dir = repo_cache / "snapshots" / "rev1"
    refs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text("rev1", encoding="utf-8")
    for name in filenames:
        (snap_dir / name).write_bytes(b"x")


def _install_fs_mocks(
    monkeypatch,
    *,
    dest_root: Path,
    cache_dir: Path,
    dest_dev: int,
    cache_dev: int,
    dest_free_bytes: int,
    cache_free_bytes: int,
) -> None:
    import shutil

    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    dest_prefix = os.path.abspath(dest_root)
    cache_prefix = os.path.abspath(cache_dir)
    real_stat = os.stat

    def _is_under(path_str: str, prefix: str) -> bool:
        return path_str == prefix or path_str.startswith(prefix + os.sep)

    def _fake_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        if isinstance(path, int):
            return st
        abs_path = os.path.abspath(os.fspath(path))
        if _is_under(abs_path, cache_prefix):
            dev = cache_dev
        elif _is_under(abs_path, dest_prefix):
            dev = dest_dev
        else:
            return st
        return os.stat_result(
            (
                st.st_mode,
                st.st_ino,
                dev,
                st.st_nlink,
                st.st_uid,
                st.st_gid,
                st.st_size,
                st.st_atime,
                st.st_mtime,
                st.st_ctime,
            )
        )

    def _fake_disk_usage(path):
        abs_path = os.path.abspath(os.fspath(path))
        free = cache_free_bytes if _is_under(abs_path, cache_prefix) else dest_free_bytes
        total = max(free, 500 * 1024**3)
        return shutil._ntuple_diskusage(total, total - free, free)

    monkeypatch.setattr(os, "stat", _fake_stat)
    monkeypatch.setattr(shutil, "disk_usage", _fake_disk_usage)


def test_gc6d_raw_same_fs_combined_disk_preflight_blocks_before_download(
    tmp_path, asset_paths, monkeypatch
):
    from genre.hub import gc6d_raw

    dest_paths = replace(asset_paths, graspclutter6d_root=tmp_path / "dest")
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    _seed_gc6d_splits(dest_paths.graspclutter6d_root)
    gib = 1024**3
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=101,
        dest_free_bytes=195 * gib,
        cache_free_bytes=195 * gib,
    )
    monkeypatch.setattr(gc6d_raw, "find_7z_binary", Mock(return_value="7z"))
    forbid_dl = Mock(side_effect=AssertionError("must not download"))
    monkeypatch.setattr(gc6d_raw, "_require_hf_download", forbid_dl)

    with pytest.raises(
        RuntimeError,
        match=r"Insufficient free disk space.*download cache \+ extraction",
    ):
        gc6d_raw.fetch_graspclutter6d_raw(camera="all", split="test", paths=dest_paths)
    forbid_dl.assert_not_called()


def test_gc6d_raw_cross_fs_disk_preflight(tmp_path, asset_paths, monkeypatch):
    from genre.hub import gc6d_raw

    dest_paths = replace(asset_paths, graspclutter6d_root=tmp_path / "dest")
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    _seed_gc6d_splits(dest_paths.graspclutter6d_root)
    gib = 1024**3
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=202,
        dest_free_bytes=30 * gib,
        cache_free_bytes=195 * gib,
    )
    monkeypatch.setattr(gc6d_raw, "find_7z_binary", Mock(return_value="7z"))
    resolve_mock = Mock(side_effect=lambda filename, **_: tmp_path / filename)
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", resolve_mock)
    monkeypatch.setattr(gc6d_raw, "_extract_multivolume_scenes", Mock())
    full = dict.fromkeys(("realsense", "kinect", "d415", "zivid"), 235)
    empty = dict.fromkeys(("realsense", "kinect", "d415", "zivid"), 0)
    monkeypatch.setattr(gc6d_raw, "verify_gc6d_raw_scenes", Mock(side_effect=[empty, full]))

    report = gc6d_raw.fetch_graspclutter6d_raw(camera="all", split="test", paths=dest_paths)
    assert report["skipped"] is False
    assert [c.args[0] for c in resolve_mock.call_args_list] == list(
        gc6d_raw.GC6D_SCENE_ARCHIVE_PARTS
    )

    # Insufficient cache-mount space still fails before downloading.
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=202,
        dest_free_bytes=30 * gib,
        cache_free_bytes=100 * gib,
    )
    resolve_fail = Mock(side_effect=AssertionError("must not download"))
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", resolve_fail)
    monkeypatch.setattr(gc6d_raw, "verify_gc6d_raw_scenes", Mock(return_value=empty))
    with pytest.raises(RuntimeError, match=r"Insufficient free disk space.*download cache"):
        gc6d_raw.fetch_graspclutter6d_raw(camera="all", split="test", paths=dest_paths)
    resolve_fail.assert_not_called()


def test_gc6d_raw_resume_skips_cached_volumes_in_preflight(tmp_path, asset_paths, monkeypatch):
    from genre.hub import gc6d_raw

    dest_paths = replace(asset_paths, graspclutter6d_root=tmp_path / "dest")
    cache_dir = tmp_path / "hf_cache"
    _seed_gc6d_splits(dest_paths.graspclutter6d_root)
    _seed_hf_cache(cache_dir, ("scenes.7z.001", "scenes.7z.002"))
    gib = 1024**3
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=101,
        dest_free_bytes=125 * gib,
        cache_free_bytes=125 * gib,
    )
    monkeypatch.setattr(gc6d_raw, "find_7z_binary", Mock(return_value="7z"))
    monkeypatch.setattr(gc6d_raw, "_extract_multivolume_scenes", Mock())
    full = dict.fromkeys(("realsense", "kinect", "d415", "zivid"), 235)
    empty = dict.fromkeys(("realsense", "kinect", "d415", "zivid"), 0)

    # With 2 of 5 volumes already cached (~99.4 GiB remaining + ~14.9 GiB unpacked + 0.5 GiB),
    # 125 GiB free is enough when overwrite=False.
    resolve_ok = Mock(side_effect=lambda filename, **_: tmp_path / filename)
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", resolve_ok)
    monkeypatch.setattr(gc6d_raw, "verify_gc6d_raw_scenes", Mock(side_effect=[empty, full]))
    report = gc6d_raw.fetch_graspclutter6d_raw(camera="all", split="test", paths=dest_paths)
    assert report["skipped"] is False
    assert resolve_ok.call_count == len(gc6d_raw.GC6D_SCENE_ARCHIVE_PARTS)

    # With overwrite=True, cached volumes are not discounted so 125 GiB fails preflight.
    monkeypatch.setattr(gc6d_raw, "_ensure_split_info", Mock())
    resolve_fail = Mock(side_effect=AssertionError("must not download"))
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", resolve_fail)
    monkeypatch.setattr(gc6d_raw, "verify_gc6d_raw_scenes", Mock(return_value=empty))
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        gc6d_raw.fetch_graspclutter6d_raw(
            camera="all",
            split="test",
            overwrite=True,
            paths=dest_paths,
        )
    resolve_fail.assert_not_called()

    # Local staging skips download cache space entirely.
    staging = tmp_path / "staging"
    staging.mkdir()
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=101,
        dest_free_bytes=20 * gib,
        cache_free_bytes=20 * gib,
    )
    resolve_stage = Mock(side_effect=lambda filename, **_: staging / filename)
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", resolve_stage)
    monkeypatch.setattr(gc6d_raw, "verify_gc6d_raw_scenes", Mock(side_effect=[empty, full]))
    staged_report = gc6d_raw.fetch_graspclutter6d_raw(
        camera="all",
        split="test",
        from_staging=staging,
        paths=dest_paths,
    )
    assert staged_report["skipped"] is False


def test_gc6d_model_archives_combined_and_cross_fs_disk_preflight(
    tmp_path, asset_paths, monkeypatch
):
    from genre.hub import gc6d_raw

    dest_paths = replace(asset_paths, graspclutter6d_root=tmp_path / "dest")
    dest_paths.graspclutter6d_root.mkdir(parents=True)
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    gib = 1024**3

    def _make_req(overwrite: bool = False):
        return gc6d_raw._build_raw_request(
            "all",
            "test",
            2,
            dest_paths,
            False,
            {"overwrite": overwrite},
        )

    # Same FS: models_m.7z needs ~2.0 + 1.24 + 0.5 = 3.74 GiB; 3.0 GiB must fail before download.
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=101,
        dest_free_bytes=3 * gib,
        cache_free_bytes=3 * gib,
    )
    forbid_dl = Mock(side_effect=AssertionError("must not download"))
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", forbid_dl)
    with pytest.raises(
        RuntimeError,
        match=r"Insufficient free disk space.*download cache \+ extraction",
    ):
        gc6d_raw._fetch_single_model_archive(
            _make_req(),
            archive=gc6d_raw.GC6D_CAD_MODELS_ARCHIVE,
            count_key="models_present",
            est_bytes=gc6d_raw._EST_MODELS_M_UNPACKED,
            include_dex=False,
            sevenzip_bin="7z",
        )
    forbid_dl.assert_not_called()

    # Same FS: dex_models.7z needs ~14.0 + 2.47 + 0.5 = 16.97 GiB; 15.5 GiB must fail uncached.
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=101,
        dest_free_bytes=int(15.5 * gib),
        cache_free_bytes=int(15.5 * gib),
    )
    with pytest.raises(
        RuntimeError,
        match=r"Insufficient free disk space.*download cache \+ extraction",
    ):
        gc6d_raw._fetch_single_model_archive(
            _make_req(),
            archive=gc6d_raw.GC6D_DEX_MODELS_ARCHIVE,
            count_key="dex_models_present",
            est_bytes=gc6d_raw._EST_DEX_MODELS_UNPACKED,
            include_dex=True,
            sevenzip_bin="7z",
        )
    forbid_dl.assert_not_called()

    # Same FS with dex_models.7z cached and overwrite=False: 15.5 GiB passes (needs 14.5 GiB).
    _seed_hf_cache(cache_dir, (gc6d_raw.GC6D_DEX_MODELS_ARCHIVE,))
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", Mock(return_value=tmp_path / "dex.7z"))
    monkeypatch.setattr(gc6d_raw, "extract_7z_archive", Mock())
    monkeypatch.setattr(
        gc6d_raw,
        "verify_gc6d_models",
        Mock(side_effect=[{"dex_models_present": 0}, {"dex_models_present": 200}]),
    )
    res = gc6d_raw._fetch_single_model_archive(
        _make_req(overwrite=False),
        archive=gc6d_raw.GC6D_DEX_MODELS_ARCHIVE,
        count_key="dex_models_present",
        est_bytes=gc6d_raw._EST_DEX_MODELS_UNPACKED,
        include_dex=True,
        sevenzip_bin="7z",
    )
    assert res == {"skipped": False, "dex_models_present": 200}

    # Cross FS: dex_models.7z uncached (overwrite=True) with 16 GiB dest and 1 GiB cache must fail.
    _install_fs_mocks(
        monkeypatch,
        dest_root=dest_paths.graspclutter6d_root,
        cache_dir=cache_dir,
        dest_dev=101,
        cache_dev=202,
        dest_free_bytes=16 * gib,
        cache_free_bytes=1 * gib,
    )
    forbid_dl_cross = Mock(side_effect=AssertionError("must not download"))
    monkeypatch.setattr(gc6d_raw, "_resolve_raw_archive", forbid_dl_cross)
    monkeypatch.setattr(
        gc6d_raw,
        "verify_gc6d_models",
        Mock(return_value={"dex_models_present": 0}),
    )
    with pytest.raises(RuntimeError, match=r"Insufficient free disk space.*download cache"):
        gc6d_raw._fetch_single_model_archive(
            _make_req(overwrite=True),
            archive=gc6d_raw.GC6D_DEX_MODELS_ARCHIVE,
            count_key="dex_models_present",
            est_bytes=gc6d_raw._EST_DEX_MODELS_UNPACKED,
            include_dex=True,
            sevenzip_bin="7z",
        )
    forbid_dl_cross.assert_not_called()


@pytest.mark.parametrize("mixed", [False, True], ids=["single-source", "paired-sources"])
def test_gc6d_protocol_fetch_only_extracts_selected_train_shards(
    tmp_path, asset_paths, grasp_rows, monkeypatch, mixed
):
    monkeypatch.delenv("GENRE_GC6D_CANDIDATES_DIR", raising=False)
    monkeypatch.setattr(
        fetcher, "_require_hf_download", Mock(side_effect=AssertionError("Expected local staging"))
    )
    dataset = "graspclutter6d"
    cameras = ("d415", "zivid") if mixed else ("d415",)
    detectors = ("gn", "eg") if mixed else ("gn",)
    pairs = (("d415", "gn"), ("zivid", "eg")) if mixed else (("d415", "gn"),)
    staging = tmp_path / "gc6d-train-staging"
    offsets = np.full(14, 2, dtype=np.int32)
    offsets[:3] = [0, 1, 1]
    for camera, detector, (split, scene) in product(
        cameras, detectors, (("train", 5), ("test", 199))
    ):
        save_scene_shard(
            asset_paths.candidate_shard(detector, camera, split, scene, dataset=dataset),
            SceneShard(grasps=grasp_rows[:2], offsets=offsets),
        )
        save_label_shard(
            asset_paths.label_shard(detector, camera, scene, split=split, dataset=dataset),
            LabelShard(
                mu_min=np.array([0.2, -1.0], dtype=np.float32),
                collision=np.array([False, True]),
                empty=np.array([False, False]),
                object_id=np.array([0, -1], dtype=np.int8),
                mu_exact=np.array([0.18, -1.0], dtype=np.float32),
                collision_type=np.array([0, 1], dtype=np.uint8),
                collision_pts=np.array([0, 3], dtype=np.uint16),
                closed_width=np.array([0.04, 0.0], dtype=np.float16),
            ),
        )

    manifest = package_dataset(
        dataset=dataset,
        output_dir=staging,
        paths=asset_paths,
        camera="all" if mixed else "d415",
        detectors=detectors,
        splits="train,test,labels_train,labels_test",
        strict_counts=False,
        workers=1,
    )
    # Both cross-pairs and the test split are present in staging as decoys.
    assert {entry["archive_path"] for entry in manifest["archives"]} == {
        f"{dataset}/{kind}/{detector}_{camera}_{split}.tar"
        for kind, camera, detector, split in product(
            ("candidates", "labels"), cameras, detectors, ("train", "test")
        )
    }
    verified = verify_staging(staging, dataset=dataset, full_npz_check=True)
    assert verified["archives_verified"] == 4 * len(cameras) * len(detectors)

    dest = tmp_path / "dest-train"
    dest_paths = replace(asset_paths, assets_root=dest)
    default_plan = fetch_dataset(
        dataset=dataset,
        camera="d415",
        detectors=["gn"],
        with_labels=True,
        dry_run=True,
        paths=dest_paths,
        from_staging=staging,
    )
    assert {archive["archive_path"] for archive in default_plan["archives"]} == {
        f"{dataset}/{kind}/gn_d415_test.tar" for kind in ("candidates", "labels")
    }

    protocol = tmp_path / "gc6d_protocol.yaml"
    recipe = {"eval_dataset": dataset, "eval_camera": "d415", "eval_detectors": ["gn"]}
    if mixed:
        recipe["train_sources"] = [
            {"dataset": dataset, "camera": camera, "detectors": [detector]}
            for camera, detector in pairs
        ]
    else:
        recipe.update(train_dataset=dataset, camera="d415", train_detectors=["gn"])
    protocol.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    result = fetch_dataset(
        dataset=dataset,
        protocol=protocol,
        splits="train",
        with_labels=True,
        paths=dest_paths,
        from_staging=staging,
    )
    assert result["by_dataset"][dataset]["fetched"] == 2 * len(pairs)
    assert {archive["archive_path"] for archive in result["archives"]} == {
        f"{dataset}/{kind}/{detector}_{camera}_train.tar"
        for kind in ("candidates", "labels")
        for camera, detector in pairs
    }
    assert {path.relative_to(dest).as_posix() for path in dest.rglob("*.npz")} == {
        f"{dataset}/{kind}/{detector}/{camera}/train/scene_0005.npz"
        for kind in ("candidates", "labels")
        for camera, detector in pairs
    }
