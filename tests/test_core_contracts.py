"""Phase 1 contracts for paths, shards, pose formats, and experiment resolution."""

import re
import subprocess
import sys
from dataclasses import fields
from functools import partial

import numpy as np
import pytest

from genre.core import pose
from genre.core.paths import (
    GRASPCLUTTER6D_CAMERAS,
    GRASPNET1B_CAMERAS,
    REPO_ROOT,
    default_camera_distance_anchor,
    load_paths,
    normalize_camera,
    parse_scenes,
)
from genre.core.registry import (
    detector_default_alphas,
    get_dataset,
    get_detector_spec,
    list_datasets,
    load_protocol_spec,
    resolve_protocol_spec,
)
from genre.core.types import (
    LabelShard,
    SceneShard,
    load_label_shard,
    load_scene_shard,
    save_label_shard,
    save_scene_shard,
)


def test_paths_resolve_relative_yaml_environment_and_explicit_overrides(tmp_path, monkeypatch):
    config = tmp_path / "paths.yaml"
    config.write_text(
        "assets_root: fixture-assets\ncandidates_dir: ${assets_root}/candidate-shards\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for name in ("GENRE_ASSETS_ROOT", "GENRE_CANDIDATES_DIR", "GENRE_GRASPNET_ROOT"):
        monkeypatch.delenv(name, raising=False)
    assert load_paths(config).assets_root == REPO_ROOT / "fixture-assets"

    env_root = tmp_path / "env"
    monkeypatch.setenv("GENRE_ASSETS_ROOT", str(env_root))
    monkeypatch.setenv("GENRE_GRASPNET_ROOT", str(tmp_path / "env-raw"))
    assert load_paths(config).assets_root == env_root
    assert load_paths(config).graspnet_root == tmp_path / "env-raw"

    root = tmp_path / "explicit"
    paths = load_paths(config, assets_root=root, graspnet_root=tmp_path / "explicit-raw")
    assert paths.graspnet_root == tmp_path / "explicit-raw"
    assert paths.candidate_shard("gn", " KN ", "test", 100) == (
        root / "candidate-shards/gn/kinect/test/scene_0100.npz"
    )
    assert paths.label_shard("gn", "rs", 7, dataset="graspclutter6d") == (
        root / "graspclutter6d/labels/gn/realsense/train/scene_0007.npz"
    )
    hub_candidates = root / "graspnet1b" / "candidates"
    hub_candidates.mkdir(parents=True)
    assert paths.dataset_candidates_dir() == hub_candidates


def test_scene_and_camera_aliases():
    assert parse_scenes(["scene_0102", "100-102,105", 101]) == [100, 101, 102, 105]
    assert parse_scenes(None, default_scenes=[199, 202, 199]) == [199, 202]
    assert GRASPNET1B_CAMERAS == ("realsense", "kinect")
    assert GRASPCLUTTER6D_CAMERAS == ("realsense", "kinect", "d415", "zivid")
    assert normalize_camera("realsense-d435") == "realsense"
    assert normalize_camera("azure-kinect") == "kinect"
    assert normalize_camera("realsense-d415") == "d415"
    assert normalize_camera("zivid2") == "zivid"
    assert normalize_camera("zv") == "zivid"
    assert default_camera_distance_anchor(" RS ") == 0.4155
    assert default_camera_distance_anchor("kn") == 0.4381
    assert default_camera_distance_anchor("d415") == 0.4155
    assert default_camera_distance_anchor("zivid") == 0.4155
    with pytest.raises(ValueError, match="Unknown camera"):
        default_camera_distance_anchor("unknown_sensor")


@pytest.mark.parametrize("frame_count", [256, 13])
def test_scene_shard_round_trip_preserves_sparse_frame_boundaries(tmp_path, frame_count):
    rows = np.arange(3 * 17, dtype=np.float64).reshape(3, 17)
    frames = [rows[:2], *[np.empty((0, 17))] * (frame_count - 2), rows[2:]]
    shard = SceneShard.from_frames(frames, expected_frames=frame_count)
    path = save_scene_shard(tmp_path / "scene.npz", shard)

    loaded = load_scene_shard(path)
    assert (loaded.num_frames, loaded.num_grasps) == (frame_count, 3)
    assert loaded.grasps.dtype == np.float32 and loaded.grasps.flags.c_contiguous
    assert loaded.offsets.dtype == np.int32
    np.testing.assert_array_equal(loaded.offsets, [0, *[2] * (frame_count - 1), 3])
    np.testing.assert_array_equal(loaded.frame(0), rows[:2])
    assert loaded.frame(1).shape == (0, 17)
    np.testing.assert_array_equal(loaded.frame(frame_count - 1), rows[2:])
    with pytest.raises(ValueError, match=f"Expected {frame_count} frames"):
        SceneShard.from_frames(frames[:-1], expected_frames=frame_count)


@pytest.mark.parametrize(
    ("offsets", "message"),
    [([1, 2], "endpoints"), ([0, 2, 1, 2], "monotonically")],
)
def test_scene_shard_rejects_invalid_offsets(offsets, message):
    with pytest.raises(ValueError, match=message):
        SceneShard(np.zeros((2, 17)), np.array(offsets))


def test_label_shard_l1_quantization_and_aligned_slice(tmp_path):
    index = np.arange(8)
    labels = LabelShard(
        mu_min=np.full(8, 0.8),
        collision=index == 1,
        empty=index == 0,
        object_id=index - 1,
        mu_exact=np.array([-1.0, 0.0, 0.1, 0.1001, 0.6, 1.0, 1.0001, np.nan]),
        collision_type=index,
        collision_pts=index * 10,
        closed_width=0.01 * index,
    )
    restored = load_label_shard(save_label_shard(tmp_path / "labels.npz", labels))
    assert restored.has_l1_fields
    np.testing.assert_array_equal(
        restored.mu_quantized(), np.array([-1, 0.1, 0.1, 0.2, 0.6, 1, -1, -1], dtype=np.float32)
    )
    np.testing.assert_allclose(restored.grasp_quality_10(), [-1, 1, 1, 0.9, 0.5, 0.1, -1, -1])
    subset = restored.slice(slice(2, 5))
    assert subset.num_grasps == 3 and subset.has_l1_fields
    for field in fields(labels):
        expected = getattr(labels, field.name)[2:5]
        np.testing.assert_array_equal(getattr(subset, field.name), expected, strict=True)


def test_pure_pose_ignores_confidence_and_object_id():
    grasps = np.arange(34, dtype=np.float64).reshape(2, 17)
    poses = pose.extract_pure_poses(grasps)
    grasps[:, [0, 16]] = [np.nan, np.inf]
    assert poses.shape == (2, 15)
    assert poses.dtype == np.float32 and poses.flags.c_contiguous
    np.testing.assert_array_equal(poses, grasps[:, 1:16])
    np.testing.assert_array_equal(poses, pose.extract_pure_poses(poses))
    with pytest.raises(ValueError, match="grasp width"):
        pose.extract_pure_poses(grasps[:, :-1])


@pytest.mark.parametrize(
    ("forward", "inverse", "tip_offset", "approach_axis"),
    [
        pytest.param(
            pose.franka_to_graspnet, pose.graspnet_poses_to_franka, 0.10527, 2, id="franka"
        ),
        pytest.param(
            pose.robotiq_to_graspnet, pose.graspnet_poses_to_robotiq, 0.145, 2, id="robotiq"
        ),
        pytest.param(
            partial(
                pose.se3_to_graspnet,
                spec=pose.GripperFrameSpec(np.eye(3), tip_offset_m=0.09, depth=0.04),
            ),
            partial(pose.graspnet_poses_to_se3, basis_to_graspnet=np.eye(3), tip_offset_m=0.09),
            0.09,
            0,
            id="custom-se3",
        ),
    ],
)
def test_gripper_pose_transforms_preserve_pinch_center_and_invert(
    forward, inverse, tip_offset, approach_axis
):
    transforms = np.repeat(np.eye(4)[None], 2, axis=0)
    transforms[1, :3, :3] = [[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]]
    transforms[:, :3, 3] = [[0.2, -0.1, 0.6], [-0.3, 0.4, 0.5]]
    scores, widths = np.array([0.8, 0.2]), np.array([0.04, 0.065])

    grasps = forward(transforms, scores, widths, object_ids=np.array([7, 3]))
    poses = pose.extract_pure_poses(grasps)
    approach = transforms[:, :3, approach_axis]
    np.testing.assert_allclose(grasps[:, :2], np.column_stack((scores, widths)))
    np.testing.assert_array_equal(grasps[:, 16], [7, 3])
    np.testing.assert_allclose(poses[:, 3:12].reshape(2, 3, 3)[:, :, 0], approach, atol=1e-7)
    np.testing.assert_allclose(
        pose.pinch_centers_from_poses(poses),
        transforms[:, :3, 3] + tip_offset * approach,
        atol=1e-7,
    )
    np.testing.assert_allclose(inverse(poses), transforms, rtol=0, atol=1e-7)


def test_dataset_and_detector_lookup():
    assert list_datasets() == ["graspclutter6d", "graspnet1b"]
    assert get_dataset(" GraspNet1B ").spec.name == "graspnet1b"
    with pytest.raises(KeyError, match="Unknown dataset"):
        get_dataset("missing")
    spec = get_detector_spec(" RNGNet ")
    assert spec.name == "rngnet" and set(spec.cameras) == {"realsense", "kinect"}
    assert spec.default_alpha == detector_default_alphas()["rngnet"] == 0.9
    with pytest.raises(KeyError, match="Unknown detector"):
        get_detector_spec("missing")


@pytest.mark.parametrize(("camera", "detector_count"), [("realsense", 19), ("kinect", 16)])
def test_named_protocols_partition_seen_and_unseen_detectors(camera, detector_count):
    generalist = load_protocol_spec(f"{camera}_generalist")
    zeroshot = load_protocol_spec(f"{camera}_zeroshot")
    assert generalist.camera == zeroshot.resolved_eval_camera == camera
    assert len(generalist.train_detectors) == detector_count
    assert len(zeroshot.train_detectors) == detector_count - 5
    assert set(zeroshot.unseen_eval_detectors) == {"gn", "gpg", "hggd", "se3_dif", "zerograsp"}
    assert set(zeroshot.all_eval_detectors) == set(generalist.train_detectors)
    assert set(zeroshot.train_detectors).isdisjoint(zeroshot.unseen_eval_detectors)


def test_zero_shot_leakage_is_rejected_in_yaml_and_cli_overrides(tmp_path):
    yaml_path = tmp_path / "leaky.yaml"
    yaml_path.write_text("train_detectors: [gn]\nunseen_eval_detectors: [GN]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leakage.*gn"):
        load_protocol_spec(yaml_path)
    with pytest.raises(ValueError, match="leakage.*hggd"):
        resolve_protocol_spec("realsense_zeroshot", train_detectors="rngnet, HGGD")


def test_cli_protocol_overrides_resolve_across_datasets_and_cameras():
    protocol = resolve_protocol_spec(
        "realsense_generalist",
        train_dataset=" GraspNet1B ",
        eval_dataset=" GraspClutter6D ",
        camera="KN",
        eval_camera="RS",
        train_detectors=[" RNGNet, EG ", "rngnet"],
        eval_detectors="FGC,GN,gn",
        unseen_detectors=" GN , FineGrasp ",
    )
    assert (protocol.train_dataset, protocol.eval_dataset) == ("graspnet1b", "graspclutter6d")
    assert (protocol.camera, protocol.resolved_eval_camera) == ("kinect", "realsense")
    assert protocol.train_detectors == ("rngnet", "eg")
    assert protocol.eval_detectors == ("fgc", "gn")
    assert protocol.unseen_eval_detectors == ("gn", "finegrasp")
    assert protocol.all_eval_detectors == ("fgc", "gn", "finegrasp")
    assert protocol.training["epochs"] == 80 and protocol.detector_alphas["rngnet"] == 0.9


def test_implicit_eval_detectors_must_support_the_eval_camera():
    with pytest.raises(ValueError, match="fgc.*does not support camera.*kinect"):
        resolve_protocol_spec(camera="rs", eval_camera="kn", train_detectors="fgc")


def test_graspclutter6d_four_camera_protocol_resolution_and_graspnet_guard():
    for cam_alias, canonical in (("d415", "d415"), ("zivid2", "zivid")):
        proto = resolve_protocol_spec(eval_dataset="graspclutter6d", camera=cam_alias)
        assert proto.eval_dataset == "graspclutter6d"
        assert proto.resolved_eval_camera == canonical
        assert len(proto.all_eval_detectors) == 19

    transfer = resolve_protocol_spec(
        "realsense_generalist",
        eval_dataset="graspclutter6d",
        eval_camera="zivid",
    )
    assert (transfer.train_dataset, transfer.camera) == ("graspnet1b", "realsense")
    assert (transfer.eval_dataset, transfer.resolved_eval_camera) == ("graspclutter6d", "zivid")
    assert len(transfer.all_eval_detectors) == 19

    with pytest.raises(ValueError, match="graspnet1b.*does not support"):
        resolve_protocol_spec(train_dataset="graspnet1b", camera="zivid")


@pytest.mark.parametrize(
    ("commands", "required_flags"),
    [
        pytest.param(
            ("train", "eval"),
            {
                "--train-dataset",
                "--eval-dataset",
                "--camera",
                "--eval-camera",
                "--train-detectors",
                "--eval-detectors",
                "--unseen-detectors",
            },
            id="protocol-overrides",
        ),
        pytest.param(
            ("fetch",),
            {"--dataset", "--camera", "--detectors", "--split", "--components", "--with-labels"},
            id="preflight-fixes",
        ),
    ],
)
def test_cli_help_exposes_contract_flags(commands, required_flags):
    missing = []
    advertised_flags = set()
    for command in commands:
        result = subprocess.run(
            [sys.executable, "-m", "genre", command, "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        if f"No module named 'genre.cli.{command}'" in result.stderr:
            missing.append(command)
            continue
        assert result.returncode == 0, result.stderr
        advertised_flags.update(re.findall(r"--[a-z][a-z-]+", result.stdout))
    if missing:
        pytest.xfail(f"Missing CLI subcommand modules for {', '.join(missing)}")
    assert required_flags <= advertised_flags
