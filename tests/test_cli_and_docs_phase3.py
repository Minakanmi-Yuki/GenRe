"""Exercise the public CLI offline and check the release documentation assets."""

import ast
import csv
import json
import math
import os
import pickle
import re
import shlex
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from genre.cli import bench, check, eval as eval_cli, main as genre_main, train
from genre.core.paths import REPO_ROOT
from genre.core.types import DataCheckReport, TrainSourceSpec
from genre.datasets import preflight
from genre.hub import render_model_card

DATASET_REPO = "jibaoyuan/GenRe-Datasets"
MODEL_REPO = "jibaoyuan/GenRe-Models"
DETECTOR_NAMES = sorted(p.stem for p in (REPO_ROOT / "configs/detectors").glob("*.yaml"))
MARKDOWN_FILES = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
GRASPNET_FRAMES = 256
MIXED_CLI_SOURCES = ("graspnet1b:rs=0.75", "graspclutter6d:d415")


@pytest.fixture
def cli_assets(tmp_path):
    return tmp_path / "assets"


@pytest.fixture
def cli(tmp_path, cli_assets):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GENRE_", "HF_", "HUGGINGFACE_"))
    }
    env.update(
        PYTHONPATH=str(REPO_ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        GENRE_ASSETS_ROOT=str(cli_assets),
        HF_HOME=str(tmp_path / "hf"),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        MPLCONFIGDIR=str(tmp_path / "matplotlib"),
        XDG_CACHE_HOME=str(tmp_path / "cache"),
        NUMBA_CACHE_DIR=str(tmp_path / "numba"),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )

    def run(*args, expected_code=0):
        command = [sys.executable, "-m", "genre", *(str(arg) for arg in args)]
        result = subprocess.run(
            command,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if expected_code is not None:
            assert result.returncode == expected_code, (
                f"{command} exited {result.returncode}, expected {expected_code}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        return result

    return run


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_cli_option(result, option):
    if result.returncode == 2 and f"unrecognized arguments: {option}" in result.stderr:
        result.check_returncode()
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_module_help_lists_each_public_subcommand(cli):
    help_text = cli("--help").stdout
    assert "usage: genre" in help_text
    listed = re.findall(r"(?m)^\s{4}(\w+)\s{2,}\S", help_text)
    assert listed == ["fetch", "check", "train", "eval", "bench", "detector", "hub"]


def test_module_unknown_command_returns_usage_error(cli):
    result = cli("unknown-phase3-command", expected_code=2)
    assert "usage: genre" in result.stderr
    assert "unknown command 'unknown-phase3-command'" in result.stderr


@pytest.mark.parametrize(
    ("command", "feature"),
    [
        ("fetch", "--dry-run"),
        ("check", "--detectors"),
        ("train", "--model"),
        ("eval", "--oracle"),
        ("bench", "--skip-train"),
        ("detector", "validate"),
        ("hub", "list-models"),
    ],
    ids=["fetch", "check", "train", "eval", "bench", "detector", "hub"],
)
def test_module_dispatches_each_subcommand_help(cli, command, feature):
    help_text = cli(command, "--help").stdout
    assert f"usage: genre {command}" in help_text
    assert feature in help_text


def test_cli_detector_list_includes_all_verified_detectors(cli):
    header, separator, *rows = cli("detector", "list").stdout.splitlines()
    assert header.split()[0] == "NAME" and separator.startswith("---")
    names = [row.split()[0] for row in rows if row.strip()]
    assert len(names) == 19 and sorted(names) == DETECTOR_NAMES


def test_cli_detector_init_scaffolds_at_an_explicit_output_root(cli, tmp_path):
    output = tmp_path / "detector-staging"
    result = cli("detector", "init", "custom_det", "--output-root", output, expected_code=None)
    files = _check_cli_option(result, "--output-root")
    yaml_path = output / "configs/detectors/custom_det.yaml"
    runner_path = output / "genre/detectors/adapters/custom_det_runner.py"
    assert files == {"config": str(yaml_path), "runner": str(runner_path)}
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert config["name"] == "custom_det" and output / config["runner"] == runner_path
    ast.parse(runner_path.read_text(encoding="utf-8"), filename=str(runner_path))


def test_cli_detector_import_and_validate_share_the_same_on_disk_shard(
    cli, cli_assets, tmp_path, grasp_rows
):
    source = tmp_path / "predictions.npz"
    np.savez(source, frame_0000=grasp_rows[:2], frame_0012=grasp_rows[2:3])
    selection = (
        "--detector",
        "custom_det",
        "--dataset",
        "graspclutter6d",
        "--camera",
        "kn",
        "--scenes",
        "7",
    )
    imported = cli("detector", "import", "--input", source, *selection)
    shard = cli_assets / "graspclutter6d/candidates/custom_det/kinect/test/scene_0007.npz"
    assert json.loads(imported.stdout) == {"written": 1, "paths": [str(shard)]}
    with np.load(shard, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["grasps"], grasp_rows[:3])
        np.testing.assert_array_equal(archive["offsets"], [0, *[2] * 12, 3])

    validated = json.loads(cli("detector", "validate", *selection).stdout)
    assert validated["ok"] is True and validated["issues"] == []
    assert (validated["scenes_checked"], validated["total_grasps"]) == (1, 3)
    assert validated["summary"]["expected_frames"] == 13

    rejected = json.loads(cli("detector", "validate", *selection[:-1], "8", expected_code=1).stdout)
    assert rejected["ok"] is False
    (issue,) = rejected["issues"]
    assert issue["scope"] == "scene_0008" and "Missing or empty shard" in issue["message"]


def test_cli_hub_lists_46_checkpoints(cli):
    entries = json.loads(cli("hub", "list-models", "--json").stdout)
    assert len(entries) == len({row["relpath"] for row in entries}) == 46
    assert sum(row["protocol"] == "generalist" for row in entries) == 36
    assert sum(row["protocol"] == "zeroshot" for row in entries) == 10
    (recalibrated,) = [row for row in entries if row["source_filename"] == "final_bn_recal.pt"]
    assert recalibrated["relpath"] == "generalist/pointnetgpd_kinect_generalist.pt"


def test_cli_hub_help_lists_supported_commands_and_pack_cameras(cli):
    help_text = cli("hub", "--help").stdout
    assert not re.search(r"\bverify\b", help_text)

    pack_help = cli("hub", "pack", "--help").stdout
    camera_help = pack_help.partition("  --camera CAMERA")[2].partition("\n  --")[0]
    assert {"d415", "zivid", "all"} <= set(re.findall(r"\w+", camera_help))


def test_cli_hub_packs_both_datasets_in_one_staging_root(cli, cli_assets, tmp_path, grasp_rows):
    for root, frame_count in ((cli_assets, 256), (cli_assets / "graspclutter6d", 13)):
        candidate = root / "candidates/gn/realsense/test/scene_0100.npz"
        candidate.parent.mkdir(parents=True)
        offsets = np.ones(frame_count + 1, dtype=np.int32)
        offsets[0] = 0
        np.savez(candidate, grasps=grasp_rows[:1], offsets=offsets)

    staging = tmp_path / "staging"
    cli("hub", "pack", "--dataset", "both", "--staging-dir", staging, "--workers", "1")
    for dataset in ("graspnet1b", "graspclutter6d"):
        manifest = _read_json(staging / dataset / "metadata/manifest.json")
        assert manifest["dataset"] == dataset and manifest["repo_id"] == DATASET_REPO
        assert manifest["totals"]["total_candidate_grasps"] == 1
        (archive,) = manifest["archives"]
        assert archive["archive_path"] == f"{dataset}/candidates/gn_realsense_test.tar"
        assert archive["tar_size_bytes"] == (staging / archive["archive_path"]).stat().st_size > 0


def test_cli_hub_pack_models_dry_run_with_reference_checkpoints(cli, tmp_path):
    runs = os.environ.get("GENRE_REF_RUNS_DIR")
    if not runs:
        pytest.skip("Set GENRE_REF_RUNS_DIR to exercise the reference checkpoint dry run")
    assert Path(runs).is_dir(), f"GENRE_REF_RUNS_DIR is not a directory: {runs}"
    output = tmp_path / "models"
    result = cli(
        "hub",
        "pack-models",
        "--runs-root",
        runs,
        "--staging-dir",
        output,
        "--dry-run",
        expected_code=None,
    )
    plan = _check_cli_option(result, "--dry-run")
    assert plan["dry_run"] is True
    assert plan["total_expected"] == plan["found_count"] == 46 and plan["missing_count"] == 0
    assert len(plan["entries"]) == 46 and all(row["size_bytes"] > 0 for row in plan["entries"])
    assert not output.exists()


@pytest.mark.parametrize(
    ("dataset", "camera_alias", "split", "expected_archive"),
    [
        pytest.param(
            "graspnet1b", "rs", ("--split", "test"), "gn_realsense_test.tar", id="graspnet1b"
        ),
        pytest.param("graspclutter6d", "kn", (), "gn_kinect_test.tar", id="graspclutter6d"),
        pytest.param("graspclutter6d", "d415", (), "gn_d415_test.tar", id="gc6d-d415"),
        pytest.param("graspclutter6d", "zivid2", (), "gn_zivid_test.tar", id="gc6d-zivid"),
    ],
)
def test_cli_fetch_dataset_plans_correct_archive_offline(
    cli, cli_assets, dataset, camera_alias, split, expected_archive
):
    result = cli(
        "fetch",
        "--dataset",
        dataset,
        "--camera",
        camera_alias,
        "--detectors",
        "gn",
        *split,
        "--dry-run",
    )
    plan = json.loads(result.stdout)["datasets"][dataset]
    assert plan["dry_run"] is True and plan["repo_id"] == DATASET_REPO
    assert plan["selected_archives"] == 1
    (entry,) = plan["archives"]
    assert entry["archive_path"] == f"{dataset}/candidates/{expected_archive}"
    assert entry["status"] == "PLANNED_OFFLINE"
    assert plan["by_dataset"][dataset]["fetched"] == 0
    assert not cli_assets.exists()


def test_cli_fetch_gc6d_raw_dry_run_plans_official_archives(cli, cli_assets):
    result = cli("fetch", "--dataset", "graspclutter6d", "--components", "raw", "--dry-run")
    payload = json.loads(result.stdout)
    assert set(payload) == {"graspclutter6d_raw"}
    raw = payload["graspclutter6d_raw"]
    assert raw["dry_run"] is True
    assert raw["repo_id"] == "GraspClutter6D/GraspClutter6D"
    assert raw["cameras"] == ["realsense", "kinect", "d415", "zivid"]
    assert raw["split"] == "test" and raw["expected_scenes"] == 235
    assert raw["include_models"] is False
    assert len(raw["archives"]) == 6
    assert not cli_assets.exists()

    result_all = cli(
        "fetch",
        "--dataset",
        "graspclutter6d",
        "--components",
        "raw",
        "--split",
        "all",
        "--camera",
        "d415,zivid",
        "--cad-models",
        "--dry-run",
    )
    raw_all = json.loads(result_all.stdout)["graspclutter6d_raw"]
    assert raw_all["cameras"] == ["d415", "zivid"]
    assert raw_all["split"] == "all" and raw_all["expected_scenes"] == 648
    assert raw_all["include_models"] is True
    assert len(raw_all["archives"]) == 7

    bad = cli(
        "fetch",
        "--dataset",
        "graspnet1b",
        "--camera",
        "zivid",
        "--components",
        "raw",
        "--dry-run",
        expected_code=None,
    )
    assert bad.returncode != 0


@pytest.mark.parametrize(
    ("options", "archives"),
    [
        pytest.param((), {"candidates/gn_realsense_test.tar"}, id="standalone-default-test"),
        pytest.param(
            ("--protocol", "realsense_generalist"),
            {"candidates/gn_realsense_train.tar", "candidates/gn_realsense_test.tar"},
            id="protocol-default-all",
        ),
        pytest.param(
            (
                "--protocol",
                "realsense_generalist",
                "--split",
                "test",
                "--components",
                "candidates,sdf",
            ),
            {"candidates/gn_realsense_test.tar", "sdf_cache/sdf_cache_88objs.tar"},
            id="protocol-test-with-sdf",
        ),
    ],
)
def test_cli_fetch_graspnet_split_selection(cli, cli_assets, options, archives):
    result = cli("fetch", "--detectors", "gn", *options, "--dry-run")
    plan = json.loads(result.stdout)["datasets"]["graspnet1b"]
    assert plan["selected_archives"] == len(archives)
    assert {row["archive_path"] for row in plan["archives"]} == {
        f"graspnet1b/{archive}" for archive in archives
    }
    assert not cli_assets.exists()


def test_cli_fetch_models_plans_only_requested_model_and_camera_offline(cli, cli_assets):
    payload = json.loads(cli("fetch", "--models", "gehgn", "--camera", "rs", "--dry-run").stdout)
    assert set(payload) == {"models"}
    plan = payload["models"]
    assert plan["dry_run"] is True and plan["repo_id"] == MODEL_REPO
    assert plan["selected"] == len(plan["models"]) == 2
    assert {row["relpath"] for row in plan["models"]} == {
        "generalist/gehgn_realsense_generalist.pt",
        "zeroshot/gehgn_realsense_zeroshot.pt",
    }
    assert {row["status"] for row in plan["models"]} == {"FETCH"}
    assert not cli_assets.exists()


def test_model_card_preview_command_plans_all_46_checkpoints(cli):
    (command,) = [
        shlex.split(line)
        for line in render_model_card().splitlines()
        if line.startswith("genre fetch ") and "--dry-run" in line
    ]
    result = cli(*command[1:], expected_code=None)
    if result.returncode == 1 and "Protocol config not found: all" in result.stderr:
        result.check_returncode()
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert set(payload) == {"models"}
    assert payload["models"]["dry_run"] is True and payload["models"]["selected"] == 46


def test_cli_check_cpu_emits_valid_detector_json(cli):
    payload = json.loads(cli("check", "--device", "cpu", "--detectors", "--json").stdout)
    assert payload["ok"] is True and payload["preflight"] == []
    (device,) = [row for row in payload["runtime"] if row["name"] == "Device"]
    assert device["status"] == "PASS" and device["detail"].startswith("cpu")
    names = [row["name"] for row in payload["detectors"]]
    assert len(names) == 19 and sorted(names) == DETECTOR_NAMES


@pytest.fixture
def tiny_protocol(tmp_path):
    protocol = tmp_path / "tiny_protocol.yaml"
    protocol.write_text(
        yaml.safe_dump(
            {
                "name": "synthetic_cpu",
                "camera": "realsense",
                "train_detectors": ["gn"],
                "eval_detectors": ["gn"],
                "train_scenes": [0],
                "eval_scenes": [100],
                "eval_alphas": [0.5, 1.0],
            }
        ),
        encoding="utf-8",
    )
    return protocol


def test_cli_check_protocol_reports_missing_assets_and_fetch_commands(
    cli, cli_assets, tiny_protocol
):
    cli_assets.mkdir()
    result = cli("check", "--device", "cpu", "--protocol", tiny_protocol, "--json", expected_code=1)
    assert "Traceback" not in result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    train, evaluation = payload["preflight"]
    assert (train["summary"]["split"], evaluation["summary"]["split"]) == ("train", "test")
    issues = {issue["scope"]: issue for issue in train["issues"]}
    assert {"raw", "candidates:gn", "labels:gn"} <= issues.keys()
    assert issues["raw"]["suggested_command"] == "genre fetch --dataset graspnet1b --components raw"
    assert issues["labels:gn"]["suggested_command"] == (
        "genre fetch --dataset graspnet1b --camera realsense --detectors gn "
        "--split train --with-labels"
    )
    assert all(issue["severity"] == "error" for issue in evaluation["issues"])
    assert list(cli_assets.iterdir()) == []


def test_cli_check_text_preflight_shows_how_to_fetch_missing_assets(cli, cli_assets, tiny_protocol):
    cli_assets.mkdir()
    result = cli("check", "--device", "cpu", "--protocol", tiny_protocol, expected_code=1)
    assert "[FAIL] Preflight graspnet1b/realsense" in result.stdout
    assert "Traceback" not in result.stderr
    if "genre fetch" not in result.stdout + result.stderr:
        pytest.fail("Text preflight for an empty assets root omitted the genre fetch commands")
    assert "genre fetch --dataset graspnet1b" in result.stdout + result.stderr


def test_cli_check_train_sources_alone_triggers_preflight(asset_paths, monkeypatch, capsys):
    parser = check.build_parser()
    args = parser.parse_args(["--train-sources", *MIXED_CLI_SOURCES])
    assert args.train_sources == list(MIXED_CLI_SOURCES)
    assert check._wants_preflight(args)
    assert not check._wants_preflight(parser.parse_args([]))

    def inspect_preflight(protocol, paths, *, check_train, check_eval, require_sdf):
        assert paths is asset_paths
        assert check_train and check_eval and not require_sdf
        sources = protocol.resolved_train_sources
        assert [(s.dataset, s.camera, s.weight) for s in sources] == [
            ("graspnet1b", "realsense", 0.75),
            ("graspclutter6d", "d415", 1.0),
        ]
        return [DataCheckReport(dataset=s.dataset, camera=s.camera, issues=()) for s in sources]

    monkeypatch.setattr(check, "load_paths", lambda _: asset_paths)
    monkeypatch.setattr(check, "_check_runtime", lambda device: ([], device))
    monkeypatch.setattr(check, "_check_packages", list)
    monkeypatch.setattr(preflight, "check_protocol_assets", inspect_preflight)
    assert (
        genre_main(["check", "--device", "cpu", "--json", "--train-sources", *MIXED_CLI_SOURCES])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert [(r["dataset"], r["camera"]) for r in payload["preflight"]] == [
        ("graspnet1b", "realsense"),
        ("graspclutter6d", "d415"),
    ]


def _write_rgbd_scene(assets, obs):
    scene = assets / "graspnet/scenes" / f"scene_{obs.scene_id:04d}" / "realsense"
    for directory, image in (("depth", obs.depth), ("label", obs.seg_mask)):
        frames = scene / directory
        frames.mkdir(parents=True)
        first = frames / "0000.png"
        Image.fromarray(image).save(first)
        for frame_id in range(1, GRASPNET_FRAMES):
            (frames / f"{frame_id:04d}.png").hardlink_to(first)
    np.save(scene / "camK.npy", obs.intrinsic)
    np.save(scene / "camera_poses.npy", np.repeat(obs.cam_pose[None], GRASPNET_FRAMES, axis=0))
    np.save(scene / "cam0_wrt_table.npy", obs.align_mat)
    return scene


def _write_labeled_scene(assets, split, scene_id, rows, friction, *, frames):
    relpath = f"gn/realsense/{split}/scene_{scene_id:04d}.npz"
    candidates = assets / "candidates" / relpath
    labels = assets / "labels" / relpath
    candidates.parent.mkdir(parents=True)
    labels.parent.mkdir(parents=True)
    offsets = np.minimum(np.arange(GRASPNET_FRAMES + 1, dtype=np.int32), frames) * len(rows)
    np.savez(candidates, grasps=np.tile(rows, (frames, 1)), offsets=offsets)
    count = int(offsets[-1])
    np.savez(
        labels,
        mu_min=np.tile(np.array(friction, dtype=np.float32), frames),
        collision=np.zeros(count, dtype=bool),
        empty=np.zeros(count, dtype=bool),
        object_id=np.zeros(count, dtype=np.int8),
    )
    return offsets


def _assert_l1_report(out, offsets, checkpoint):
    score_path = out / "scores/gn/realsense/test/scene_0100.npz"
    with np.load(score_path, allow_pickle=False) as shard:
        scores = shard["scores"]
        np.testing.assert_array_equal(shard["offsets"], offsets)
        assert scores.shape == (int(offsets[-1]),) and np.isfinite(scores).all()
    meta = _read_json(out / "scores/score_meta.json")
    assert meta["checkpoint_path"] == str(checkpoint)
    assert meta["checkpoint_size_bytes"] == checkpoint.stat().st_size
    assert meta["scored_scenes"] == 1 and meta["total_grasps"] == offsets[-1]
    report = _read_json(out / "report.json")
    assert (report["scorer"], report["backend"], report["dataset"], report["camera"]) == (
        "gpd",
        "l1_fast",
        "graspnet1b",
        "realsense",
    )
    (row,) = report["detectors"]
    assert row["detector"] == "gn" and row["num_scenes"] == 1
    assert set(row["alpha_ap"]) == {"0.0", "0.5", "1.0"}
    assert 0 < row["raw_ap"] <= 100
    assert f"| `{row['detector']}` |" in (out / "report.md").read_text(encoding="utf-8")
    with (out / "report.csv").open(encoding="utf-8", newline="") as csv_file:
        (csv_row,) = list(csv.DictReader(csv_file))
    assert csv_row["detector"] == "gn" and float(csv_row["raw_ap"]) == row["raw_ap"]
    return scores, row["alpha_ap"]


@pytest.mark.parametrize(("backend", "require_sdf"), [("l1_fast", False), ("official", True)])
def test_cli_eval_gc6d_preflight_uses_selected_split_and_backend(
    backend, require_sdf, asset_paths, monkeypatch
):
    check_assets = Mock(return_value=[])
    report_mode = Mock(return_value=0)
    monkeypatch.setattr(preflight, "check_protocol_assets", check_assets)
    monkeypatch.setattr(eval_cli, "load_paths", lambda _: asset_paths)
    monkeypatch.setattr(eval_cli, "_run_report_mode", report_mode)

    assert (
        genre_main(
            [
                "eval",
                "--dataset",
                "graspclutter6d",
                "--eval-camera",
                "d415",
                "--detectors",
                "gn",
                "--backend",
                backend,
                "--split",
                "train",
                "--scenes",
                "5",
            ]
        )
        == 0
    )

    check_assets.assert_called_once()
    protocol, paths = check_assets.call_args.args
    assert paths is asset_paths
    assert (protocol.eval_dataset, protocol.resolved_eval_camera, protocol.eval_scenes) == (
        "graspclutter6d",
        "d415",
        ("5",),
    )
    assert check_assets.call_args.kwargs == {
        "check_train": False,
        "check_eval": True,
        "eval_split": "train",
        "require_sdf": require_sdf,
        "require_eval_labels": backend == "l1_fast",
    }
    report_mode.assert_called_once()


def test_cli_eval_rejects_train_sources_as_an_unknown_option(capsys):
    with pytest.raises(SystemExit) as error:
        genre_main(["eval", "--train-sources", "graspclutter6d:d415"])

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "usage: genre eval" in stderr
    assert "unrecognized arguments: --train-sources" in stderr


@pytest.mark.parametrize(
    ("model", "flags", "succeeds"),
    [
        pytest.param("gpd", (), False, id="neural-requires-checkpoint"),
        pytest.param("gpd", ("--allow-untrained",), True, id="neural-explicit-opt-in"),
        pytest.param("gpg_antipodal", (), True, id="analytic"),
    ],
)
def test_cli_eval_checkpoint_requirement(
    cli, cli_assets, tmp_path, tiny_protocol, rgbd_frame, grasp_rows, model, flags, succeeds
):
    _write_rgbd_scene(cli_assets, rgbd_frame(scene_id=100))
    offsets = _write_labeled_scene(cli_assets, "test", 100, grasp_rows[:2], [0.2, -1.0], frames=1)
    out = tmp_path / "eval"
    result = cli(
        "eval",
        "--model",
        model,
        "--protocol",
        tiny_protocol,
        "--backend",
        "l1_fast",
        "--device",
        "cpu",
        "--workers",
        1,
        "--output-dir",
        out,
        *flags,
        expected_code=0 if succeeds else None,
    )

    if not succeeds:
        assert result.returncode != 0
        assert "--checkpoint is required to evaluate neural scorer" in result.stderr
        assert not (out / "scores").exists()
        return

    with np.load(out / "scores/gn/realsense/test/scene_0100.npz", allow_pickle=False) as shard:
        np.testing.assert_array_equal(shard["offsets"], offsets)
        assert shard["scores"].shape == (2,) and np.isfinite(shard["scores"]).all()
    assert _read_json(out / "report.json")["scorer"] == model


@pytest.mark.parametrize(
    ("flag", "value", "protocol_field"),
    [
        pytest.param("--eval-camera", "kinect", "resolved_eval_camera", id="camera"),
        pytest.param("--eval-dataset", "graspclutter6d", "eval_dataset", id="dataset"),
    ],
)
def test_bench_allows_transfer_eval_with_training_validation(
    tmp_path, cli_assets, tiny_protocol, monkeypatch, flag, value, protocol_field
):
    class ConfigBuilt(Exception):
        """Stop the benchmark after constructing the training config."""

    build_train_config = bench.build_train_config

    def check_train_config(args, protocol, model_meta, paths, **kwargs):
        config = build_train_config(args, protocol, model_meta, paths, **kwargs)
        assert getattr(protocol, protocol_field) == value
        assert (config.dataset, config.camera) == ("graspnet1b", "realsense")
        assert config.val_scenes == [99]
        raise ConfigBuilt

    monkeypatch.setenv("GENRE_ASSETS_ROOT", str(cli_assets))
    monkeypatch.setattr(bench, "build_train_config", check_train_config)
    args = [
        "--protocol",
        str(tiny_protocol),
        "--model",
        "gpd",
        "--device",
        "cpu",
        "--val-scenes",
        "99",
    ]
    args.extend([flag, value])
    with pytest.raises(ConfigBuilt):
        genre_main(["bench", *args, "--output-dir", str(tmp_path / "bench")])
    with pytest.raises(ValueError, match=f"--val-scenes requires {flag} to match"):
        genre_main(["train", *args, "--output-dir", str(tmp_path / "train")])


@pytest.mark.parametrize(
    ("command", "flags", "enabled"),
    [
        pytest.param("train", [], None, id="train-auto"),
        pytest.param("train", ["--train-center-t-norm"], True, id="train-enable"),
        pytest.param("train", ["--no-train-center-t-norm"], False, id="train-disable"),
        pytest.param("bench", ["--train-center-t-norm"], True, id="bench-enable"),
    ],
)
def test_cli_builds_mixed_training_config(
    command, flags, enabled, asset_paths, tmp_path, monkeypatch
):
    class ConfigBuilt(Exception):
        """Stop after building the training configuration."""

    module = train if command == "train" else bench
    build_train_config = module.build_train_config
    configs = []

    def capture_config(args, protocol, model_meta, paths, **kwargs):
        assert args.train_sources == list(MIXED_CLI_SOURCES)
        assert args.train_center_t_norm is enabled
        configs.append(build_train_config(args, protocol, model_meta, paths, **kwargs))
        raise ConfigBuilt

    monkeypatch.setattr(module, "load_paths", lambda _: asset_paths)
    monkeypatch.setattr(module, "build_train_config", capture_config)
    if command == "bench":
        monkeypatch.setattr(bench, "_load_bench_scorer", lambda *_: (None, None))
    with pytest.raises(ConfigBuilt):
        genre_main(
            [
                command,
                "--model",
                "gpd",
                "--device",
                "cpu",
                "--output-dir",
                str(tmp_path / command),
                "--train-sources",
                *MIXED_CLI_SOURCES,
                "--train-detectors",
                "gn",
                *flags,
            ]
        )
    (cfg,) = configs
    assert cfg.resolved_sources() == (
        TrainSourceSpec("graspnet1b", "realsense", ("gn",), weight=0.75),
        TrainSourceSpec("graspclutter6d", "d415", ("gn",)),
    )
    assert cfg.train_center_t_norm is enabled
    assert cfg.train_scenes is None and cfg.val_scenes is None


@pytest.mark.parametrize("flag", ["--train-scenes", "--val-scenes"])
def test_cli_train_rejects_global_scene_flags_with_mixed_sources(
    flag, asset_paths, tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "load_paths", lambda _: asset_paths)
    with pytest.raises(ValueError, match=rf"{flag}.*multi-source"):
        genre_main(
            [
                "train",
                "--model",
                "gpd",
                "--device",
                "cpu",
                "--output-dir",
                str(tmp_path / "mixed"),
                "--train-sources",
                *MIXED_CLI_SOURCES,
                flag,
                "5",
            ]
        )


@pytest.mark.parametrize("training_command", ["train", "bench"], ids=["standalone", "full-bench"])
def test_cli_trains_one_cpu_step_then_scores_evaluates_and_reports(
    cli, cli_assets, tmp_path, tiny_protocol, rgbd_frame, grasp_rows, training_command
):
    rows = grasp_rows[:4]
    friction = [0.2, -1.0, 0.6, -1.0]
    _write_rgbd_scene(cli_assets, rgbd_frame(scene_id=0))
    _write_rgbd_scene(cli_assets, rgbd_frame(scene_id=100, depth_shift=3))
    _write_labeled_scene(cli_assets, "train", 0, rows, friction, frames=GRASPNET_FRAMES)
    eval_rows = rows.copy()
    eval_rows[:, 13] = [-0.055, -0.018, 0.018, 0.055]
    offsets = _write_labeled_scene(cli_assets, "test", 100, eval_rows, friction, frames=1)

    run = tmp_path / "training_run"
    common = ("--protocol", tiny_protocol, "--device", "cpu", "--model", "gpd", "--amp", "off")
    evaluation = ("--backend", "l1_fast", "--workers", 1)
    cli(
        training_command,
        *common,
        *(evaluation if training_command == "bench" else ()),
        "--epochs",
        1,
        "--max-steps-per-epoch",
        1,
        "--frames-per-step",
        1,
        "--grad-accum-steps",
        1,
        "--candidates-per-frame",
        4,
        "--num-workers",
        0,
        "--loss",
        "bce",
        "--no-c2-augment",
        "--output-dir",
        run,
    )
    checkpoint = run / "checkpoints/final.pt"
    assert checkpoint.is_file() and checkpoint.stat().st_size > 0
    history = (checkpoint.parent / "train_history.jsonl").read_text(encoding="utf-8").splitlines()
    (record,) = [json.loads(line) for line in history]
    assert record["epoch"] == record["steps"] == 1 and record["candidates"] == 4
    assert 0 < record["train_loss"] < math.inf
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["state_dict"] and payload["scorer_name"] == "gpd"
    # The locally generated resume checkpoint includes the optimizer and RNG state.
    latest = torch.load(checkpoint.parent / "latest.pt", map_location="cpu", weights_only=False)
    optimizer_state = latest["extra"]["optimizer_state_dict"]["state"]
    assert {state["step"].item() for state in optimizer_state.values()} == {1}

    if training_command == "bench":
        _assert_l1_report(run, offsets, checkpoint)
        stages = _read_json(run / "run_meta.json")["stages"]
        assert all(stages[stage]["status"] == "completed" for stage in ("train", "score", "eval"))
        return

    eval_args = (*common, "--checkpoint", checkpoint, *evaluation)
    eval_dir = tmp_path / "eval"
    cli("eval", *eval_args, "--output-dir", eval_dir)
    eval_scores, eval_ap = _assert_l1_report(eval_dir, offsets, checkpoint)

    bench_dir = tmp_path / "bench"
    cli("bench", *eval_args, "--skip-train", "--output-dir", bench_dir)
    bench_scores, bench_ap = _assert_l1_report(bench_dir, offsets, checkpoint)
    np.testing.assert_allclose(bench_scores, eval_scores)
    assert bench_ap == eval_ap
    metadata = _read_json(bench_dir / "run_meta.json")
    stages = metadata["stages"]
    assert stages["train"]["status"] == "skipped" and stages["train"]["reason"] == "--skip-train"
    assert stages["score"]["status"] == stages["eval"]["status"] == "completed"
    assert not (bench_dir / "checkpoints/final.pt").exists()


def _write_oracle_geometry(assets, raw_scene, monkeypatch):
    import trimesh
    from graspnetAPI.utils.dexnet.grasping.graspable_object import GraspableObject3D
    from graspnetAPI.utils.dexnet.grasping.meshpy.mesh import Mesh3D
    from graspnetAPI.utils.dexnet.grasping.meshpy.sdf import Sdf3D

    annotations = raw_scene / "annotations"
    annotations.mkdir()
    (annotations / "0000.xml").write_text(
        "<scene><obj><obj_id>0</obj_id><obj_name>sphere</obj_name><obj_path>sphere</obj_path>"
        "<pos_in_world>0 0 0.415</pos_in_world><ori_in_world>1 0 0 0</ori_in_world></obj></scene>",
        encoding="utf-8",
    )
    # The upstream evaluator reads the object index for every test scene during construction.
    for scene_id in range(100, 190):
        scene = raw_scene.parent.parent / f"scene_{scene_id:04d}"
        scene.mkdir(exist_ok=True)
        (scene / "object_id_list.txt").write_text("0\n", encoding="utf-8")

    resolution = 0.002
    radius = 0.015
    grid = (np.indices((41, 41, 41), dtype=np.float64) - 20) * resolution
    signed_distances = np.linalg.norm(grid, axis=0) - radius
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    with monkeypatch.context() as patch:
        # The upstream cache builder still uses the legacy NumPy integer alias.
        patch.setattr(np, "int", int, raising=False)
        sdf = Sdf3D(signed_distances, grid[:, 0, 0, 0], resolution)
    obj = GraspableObject3D(sdf, Mesh3D(sphere.vertices, sphere.faces))
    cache = assets / "sdf_cache"
    cache.mkdir()
    model = cache / "000.pkl"
    model.write_bytes(pickle.dumps((sphere.vertices, obj), protocol=4))
    for object_id in range(1, 88):
        (cache / f"{object_id:03d}.pkl").hardlink_to(model)


def test_cli_eval_oracle_ranks_synthetic_grasps_and_evaluates_them_on_cpu(
    cli, cli_assets, tmp_path, tiny_protocol, rgbd_frame, grasp_rows, monkeypatch
):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "fixture-matplotlib"))
    scene = _write_rgbd_scene(cli_assets, rgbd_frame(scene_id=100))
    _write_oracle_geometry(cli_assets, scene, monkeypatch)
    rows = grasp_rows[:4].copy()
    rows[:, 0] = [0.95, 0.8, 0.2, 0.4]
    rows[:, 1:4] = [0.06, 0.02, 0.02]
    rows[:, 4:13] = np.eye(3).ravel()
    rows[:, 13:16] = [[-0.065, 0, 0.415], [0.04, 0, 0.415], [-0.03, 0, 0.410], [0.09, 0, 0.415]]
    rows[2, 3] = 0.03
    offsets = _write_labeled_scene(cli_assets, "test", 100, rows, [-1, -1, 0.4, -1], frames=1)

    out = tmp_path / "oracle"
    cli(
        "eval",
        "--oracle",
        "--protocol",
        tiny_protocol,
        "--device",
        "cpu",
        "--workers",
        1,
        "--output-dir",
        out,
    )
    with np.load(
        out / "oracle_scores/gn/realsense/test/scene_0100.npz", allow_pickle=False
    ) as shard:
        np.testing.assert_array_equal(shard["offsets"], offsets)
        np.testing.assert_array_equal(shard["scores"], [3.0, 2.0, 4.0, 1.0])
    report = _read_json(out / "oracle_report.json")
    assert (report["dataset"], report["camera"], report["mode"]) == (
        "graspnet1b",
        "realsense",
        "mu_min",
    )
    assert set(report["detectors"]) == {"gn"}
    evidence = report["detectors"]["gn"]
    assert 0 < evidence["oracle_ap"] <= 100
    assert evidence["per_scene"] == {"0100": evidence["oracle_ap"]}


def test_setup_script_passes_bash_syntax_check():
    result = subprocess.run(
        ["bash", "-n", "scripts/setup_env.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("cuda_version", [None, "12.8"], ids=["cpu-only", "compatible-cuda"])
def test_setup_script_reinstalls_only_incompatible_existing_torch(tmp_path, cuda_version):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    for name in ("conda", "g++", "genre", "pip"):
        stub = stub_dir / name
        stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)

    pip_log = tmp_path / "pip.jsonl"
    fake_python = stub_dir / "python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        + dedent(
            f"""\
            import json
            import sys
            from types import SimpleNamespace

            if sys.argv[1] == "-c":
                sys.modules["torch"] = SimpleNamespace(
                    __version__="fixture", version=SimpleNamespace(cuda={cuda_version!r})
                )
                for name in ("torchvision", "cv2"):
                    sys.modules[name] = SimpleNamespace(__version__="fixture")
                exec(sys.argv[2])
            elif sys.argv[1:4] == ["-m", "pip", "install"]:
                with open({str(pip_log)!r}, "a", encoding="utf-8") as log:
                    print(json.dumps(sys.argv[4:]), file=log)
            else:
                sys.exit(f"Unexpected setup command: {{sys.argv[1:]}}")
            """
        ),
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    result = subprocess.run(
        ["bash", "scripts/setup_env.sh", "--skip-conda-create", "--skip-check", "--cuda", "cu128"],
        cwd=REPO_ROOT,
        env={**os.environ, "PATH": f"{stub_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}"},
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    installs = [json.loads(line) for line in pip_log.read_text(encoding="utf-8").splitlines()]
    torch_installs = [args for args in installs if "torch" in args or "torchvision" in args]
    if cuda_version is None:
        (args,) = torch_installs
        assert {"--upgrade", "--force-reinstall", "torch", "torchvision"} <= set(args)
        assert args[args.index("--index-url") + 1] == "https://download.pytorch.org/whl/cu128"
    else:
        assert not torch_installs


def test_badge_inventory_and_xml():
    badges = sorted((REPO_ROOT / "assets/badges").glob("*.svg"))
    assert {badge.name for badge in badges} == {
        "cite-bibtex.svg",
        "dataset-huggingface.svg",
        "license-mitnc.svg",
        "model-huggingface.svg",
        "nav-docs.svg",
        "nav-highlights.svg",
        "nav-quickstart.svg",
        "nav-results.svg",
        "paper-arxiv.svg",
        "python-3.10.svg",
    }
    for badge in badges:
        assert ElementTree.parse(badge).getroot().tag == "{http://www.w3.org/2000/svg}svg", badge


def _link_targets(markdown):
    content = re.sub(r"(?ms)^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$", "", markdown)
    destination = r"(<[^>\n]+>|[^\s)]+)"
    for pattern in (rf"\]\(\s*{destination}", rf"(?m)^ {{0,3}}\[[^\]\n]+\]:\s*{destination}"):
        yield from (target.strip("<>") for target in re.findall(pattern, content))
    yield from re.findall(r"""\b(?:href|src)\s*=\s*["']([^"']+)["']""", content)


@pytest.mark.parametrize("markdown", MARKDOWN_FILES, ids=lambda path: path.name)
def test_documentation_local_file_links_resolve_within_checkout(markdown):
    missing = []
    for target in _link_targets(markdown.read_text(encoding="utf-8")):
        url = urlsplit(target)
        if not url.path or url.scheme or url.netloc:
            continue
        path = unquote(url.path)
        linked_file = (
            REPO_ROOT / path.lstrip("/") if path.startswith("/") else markdown.parent / path
        ).resolve()
        if not linked_file.is_relative_to(REPO_ROOT) or not linked_file.is_file():
            missing.append(target)
    assert not missing, f"{markdown.relative_to(REPO_ROOT)} has broken local links: {missing}"


def test_release_badges_docs_and_project_metadata_have_consistent_ids():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    hub_docs = (REPO_ROOT / "docs/datasets_and_hub.md").read_text(encoding="utf-8")
    project = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    for repo_id, url in (
        (DATASET_REPO, f"https://huggingface.co/datasets/{DATASET_REPO}"),
        (MODEL_REPO, f"https://huggingface.co/{MODEL_REPO}"),
    ):
        assert repo_id in readme and repo_id in hub_docs
        assert url in set(_link_targets(readme)) & set(_link_targets(hub_docs))
        assert f'"{url}"' in project
    assert "MITNC-1.0" in readme and "LICENSE" in set(_link_targets(readme))
    assert "SPDX-License-Identifier: LicenseRef-MITNC-1.0" in license_text.splitlines()
    for badge, identifier in (
        ("license-mitnc", "MITNC-1.0"),
        ("dataset-huggingface", "GenRe-Datasets"),
        ("model-huggingface", "GenRe-Models"),
    ):
        root = ElementTree.parse(REPO_ROOT / f"assets/badges/{badge}.svg").getroot()
        assert identifier in root.attrib["aria-label"] and identifier in "".join(root.itertext())


def test_documented_detector_init_options_are_supported(cli):
    docs = (REPO_ROOT / "docs/detector_toolkit.md").read_text(encoding="utf-8")
    example = re.search(r"(?ms)^genre detector init\s+[^\n]+.*?(?=^```)", docs)
    assert example is not None
    options = set(re.findall(r"--[a-z][a-z-]*", example.group()))
    supported = set(re.findall(r"--[a-z][a-z-]*", cli("detector", "init", "--help").stdout))
    missing = options - supported
    if missing == {"--display-name"}:
        pytest.fail(
            "The documented 'genre detector init my_detector --display-name NAME' is rejected"
        )
    assert not missing, f"Documented detector init options absent from help: {sorted(missing)}"


def test_documented_detector_support_tiers_cover_registered_adapters():
    docs = (REPO_ROOT / "docs/detector_toolkit.md").read_text(encoding="utf-8")
    tiers = {
        tier: set(re.findall(r"`([^`]+)`", description)) & set(DETECTOR_NAMES)
        for tier, description in re.findall(r"(?m)^- \*\*Tier ([ABC]) [^*\n]+\*\*: (.+)$", docs)
    }
    assert tiers == {
        "A": {"gpg"},
        "B": set(DETECTOR_NAMES) - {"gpg", "hggd", "rngnet"},
        "C": {"hggd", "rngnet"},
    }
    assert "genre detector pipeline --detector gpg " in docs
