"""Exercise dataset backends and preflight against miniature on-disk fixtures."""

import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from genre.core.paths import AssetPaths
from genre.core.registry import (
    get_dataset,
    load_protocol_spec,
    parse_train_sources,
    resolve_protocol_spec,
)
from genre.core.types import DataCheckReport, LabelShard, SceneShard, TrainSourceSpec
from genre.datasets.graspclutter6d import GC6D_SCENE_ENV_MAP
from genre.datasets.obs import FrameObservation, load_scene_poses
from genre.datasets.preflight import (
    assert_assets_ready,
    check_protocol_assets,
    format_preflight_reports,
)
from genre.datasets.shard_store import ShardStore, export_shard_to_npy_dir

INTRINSIC = np.diag([2.0, 4.0, 1.0])


@pytest.fixture
def paths(tmp_path: Path) -> AssetPaths:
    return AssetPaths(
        assets_root=tmp_path,
        graspnet_root=tmp_path / "graspnet",
        graspclutter6d_root=tmp_path / "graspclutter6d",
        checkpoints_dir=tmp_path / "checkpoints",
        sdf_cache_dir=tmp_path / "sdf_cache",
        candidates_dir=tmp_path / "candidates",
        labels_dir=tmp_path / "labels",
        eval_cache_dir=tmp_path / "eval_cache",
    )


def _write_png(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def _write_graspnet_frame(paths: AssetPaths, frame_id: int) -> None:
    root = paths.graspnet_root / "scenes/scene_0100/realsense"
    filename = f"{frame_id:04d}.png"
    _write_png(root / "depth" / filename, np.array([[1000, 0], [500, 2500]], dtype=np.uint16))
    labels = np.array([[4, 4], [0, 0]], dtype=np.uint8)
    _write_png(root / "label" / filename, np.repeat(labels[..., None], 3, axis=2))
    camera_poses = np.repeat(np.eye(4)[None], 256, axis=0)
    camera_poses[frame_id, :3, 3] = [0.2, 0, 0]
    alignment = np.eye(4)
    alignment[1, 3] = -0.3
    np.save(root / "camera_poses.npy", camera_poses)
    np.save(root / "cam0_wrt_table.npy", alignment)
    np.save(root / "camK.npy", INTRINSIC)


def _write_gc6d_scene(paths: AssetPaths, camera: str, *, scene_id=199, frames=range(13)) -> Path:
    root = paths.graspclutter6d_root / "scenes" / f"{scene_id:06d}"
    cam_cfg = {
        "d415": (1, 500, None),
        "realsense": (2, 500, None),
        "kinect": (3, 5000, 0.1),
        "zivid": (4, 5000, 0.1),
    }
    offset, raw_half_meter, depth_scale = cam_cfg[camera]
    depth = np.array([[raw_half_meter, 0], [raw_half_meter // 2, 5 * raw_half_meter]], np.uint16)
    cameras = {}
    for frame_id in range(13):
        image_id = frame_id * 4 + offset
        cameras[str(image_id)] = {
            "cam_K": INTRINSIC.ravel().tolist(),
            "cam_R_w2c": np.eye(3).ravel().tolist(),
            "cam_t_w2c": [0, 0, 10 * frame_id],
        }
        if depth_scale is not None:
            cameras[str(image_id)]["depth_scale"] = depth_scale
        if frame_id in frames:
            _write_png(root / "depth" / f"{image_id:06d}.png", depth)
    (root / "scene_camera.json").write_text(json.dumps(cameras), encoding="utf-8")
    (root / "scene_gt.json").write_text(json.dumps(dict.fromkeys(cameras, [])), encoding="utf-8")
    return root


def _scene_shard(frame_count: int) -> SceneShard:
    grasps = np.zeros((3, 17), dtype=np.float32)
    grasps[:, 0] = [0.9, 0.3, 0.2]
    grasps[:, 1:4] = [0.04, 0.02, 0.02]
    grasps[:, 4:13] = np.eye(3).ravel()
    grasps[:, 15:17] = [0.5, -1]
    return SceneShard.from_frames([grasps[:1], grasps[1:], *[grasps[:0]] * (frame_count - 2)])


def test_graspnet_backend_splits_and_frame_calibration(paths):
    backend = get_dataset("graspnet1b", paths=paths)
    assert backend.spec.frames_per_scene == 256 and backend.spec.supports_training
    for split, start, stop in [
        ("train", 0, 100),
        ("test", 100, 190),
        ("test_seen", 100, 130),
        ("test_similar", 130, 160),
        ("test_novel", 160, 190),
    ]:
        assert backend.scene_ids(split) == list(range(start, stop))

    _write_graspnet_frame(paths, 255)
    obs = backend.load_frame_observation(100, 255, "RS")
    assert (obs.dataset, obs.scene_id, obs.frame_id, obs.camera) == (
        "graspnet1b",
        100,
        255,
        "realsense",
    )
    assert obs.factor_depth == 1000
    np.testing.assert_array_equal(obs.seg_mask, [[4, 4], [0, 0]])
    np.testing.assert_allclose(obs.table_from_cam[:3, 3], [0.2, -0.3, 0])
    np.testing.assert_allclose(obs.scene_points(workspace_margin=0), [[0, 0, 1], [0, 0.125, 0.5]])
    np.testing.assert_allclose(obs.foreground_points(), [[0, 0, 1]])


def test_gc6d_cross_object_split_is_a_disjoint_partition(paths):
    backend = get_dataset("graspclutter6d", paths=paths)
    assert backend.spec.cameras == ("realsense", "kinect", "d415", "zivid")
    assert backend.spec.frames_per_scene == 13
    assert backend.spec.supports_oracle and backend.spec.supports_training
    assignment = {}
    for environment, expected in [("table", 80), ("bin", 79), ("shelf", 76)]:
        scenes = backend.scene_ids(environment)
        assert len(set(scenes)) == len(scenes) == expected
        assert set(assignment).isdisjoint(scenes)
        assignment.update(dict.fromkeys(scenes, environment))
    assert len(assignment) == 235
    assert backend.scene_ids("test") == sorted(assignment)
    assert assignment == GC6D_SCENE_ENV_MAP
    train_scenes = backend.scene_ids("train")
    assert len(train_scenes) == len(set(train_scenes)) == 413
    assert set(train_scenes).isdisjoint(assignment)
    assert len(set(train_scenes) | set(assignment)) == 648
    with pytest.raises(ValueError, match="Unknown GraspClutter6D split"):
        backend.scene_ids("unknown_split")


@pytest.mark.parametrize(
    ("camera", "image_id", "factor"),
    [
        ("d415", 49, 1000),
        ("realsense", 50, 1000),
        ("kinect", 51, 10000),
        ("zivid", 52, 10000),
    ],
)
def test_gc6d_backprojects_all_four_cameras_with_full_scene_zero_masks(
    paths, camera, image_id, factor
):
    root = _write_gc6d_scene(paths, camera)
    _write_png(root / "label" / f"{image_id:06d}.png", np.full((2, 2), 7, dtype=np.uint8))
    obs = get_dataset("graspclutter6d", paths=paths).load_frame_observation(199, 12, camera)

    assert obs.dataset == "graspclutter6d" and obs.factor_depth == factor
    assert obs.rgb_path.stem == f"{image_id:06d}"
    # Official GraspClutter6D scene_camera.json stores c2w under cam_R_w2c/cam_t_w2c.
    np.testing.assert_allclose(obs.camera_to_table[:3, 3], [0, 0, 0.12])
    np.testing.assert_array_equal(obs.seg_mask, np.zeros((2, 2), dtype=np.uint8))
    np.testing.assert_array_equal(obs.valid_mask, [[True, False], [True, False]])
    np.testing.assert_allclose(obs.scene_points(), [[0, 0, 0.5], [0, 0.0625, 0.25]])
    assert obs.foreground_points().shape == (0, 3)
    assert obs.segmented_objects(min_points=1) == []


def test_gc6d_support_z_falls_back_to_zivid_when_d435_absent(paths):
    root = _write_gc6d_scene(paths, "zivid", frames=(0,))
    cam_data = json.loads((root / "scene_camera.json").read_text(encoding="utf-8"))
    cam_data["4"]["cam_t_w2c"] = [0, 0, -500]
    (root / "scene_camera.json").write_text(json.dumps(cam_data), encoding="utf-8")
    _write_png(root / "depth" / "000004.png", np.full((8, 8), 8000, dtype=np.uint16))
    _write_png(root / "label" / "000004.png", np.ones((8, 8), dtype=np.uint8))
    _, align_lbl = load_scene_poses(199, "zivid", dataset="graspclutter6d", paths=paths)
    np.testing.assert_allclose(align_lbl[2, 3], 0.5 - 1.3, atol=1e-6)


def test_graspnet_backend_rejects_gc6d_only_cameras(paths):
    backend = get_dataset("graspnet1b", paths=paths)
    with pytest.raises(ValueError, match="GraspNet-1B only supports cameras"):
        backend.check_assets(camera="zivid", detectors=("gn",), scenes=[100])
    with pytest.raises(ValueError, match="GraspNet-1B only supports cameras"):
        backend.load_frame_observation(100, 0, "d415")


def test_gc6d_load_scene_poses_aligns_support_plane_z(paths):
    root = _write_gc6d_scene(paths, "realsense", frames=(0,))
    cam_data = json.loads((root / "scene_camera.json").read_text(encoding="utf-8"))
    cam_data["2"]["cam_t_w2c"] = [0, 0, -500]  # world origin is +0.5 m along camera +Z
    (root / "scene_camera.json").write_text(json.dumps(cam_data), encoding="utf-8")
    (root / "scene_gt.json").write_text(
        json.dumps({"2": [{"cam_t_m2c": [0, 0, 1000]}]}), encoding="utf-8"
    )
    # Fallback via scene_gt.json: obj_z_w = 1.0 + 0.5 = 1.5 -> z_support = 1.47.
    _, align_gt = load_scene_poses(199, "realsense", dataset="graspclutter6d", paths=paths)
    np.testing.assert_allclose(align_gt[2, 3], 0.5 - 1.47, atol=1e-6)

    # View-0 label PNG overrides fallback (8x8 = 64 valid fg pixels at depth 0.8 m -> z_w = 1.3).
    _write_png(root / "depth" / "000002.png", np.full((8, 8), 800, dtype=np.uint16))
    _write_png(root / "label" / "000002.png", np.ones((8, 8), dtype=np.uint8))
    _, align_lbl = load_scene_poses(199, "realsense", dataset="graspclutter6d", paths=paths)
    np.testing.assert_allclose(align_lbl[2, 3], 0.5 - 1.3, atol=1e-6)

    obs = get_dataset("graspclutter6d", paths=paths).load_frame_observation(199, 0, "realsense")
    np.testing.assert_array_equal(obs.seg_mask, np.zeros((8, 8), dtype=np.uint8))


@pytest.mark.parametrize("channels", [3, 4])
def test_color_masks_preserve_instance_ids_and_ignore_alpha(channels):
    mask = np.array([[[0, 3, 0], [0, 0, 0]], [[2, 0, 0], [0, 0, 5]]], dtype=np.uint8)
    if channels == 4:
        mask = np.dstack((mask, np.full((2, 2), 255, dtype=np.uint8)))
    obs = FrameObservation(0, 0, "realsense", np.array([[500, 1000], [0, 1500]], np.uint16), mask)
    np.testing.assert_array_equal(obs.seg_mask, [[3, 0], [2, 5]])
    np.testing.assert_allclose(obs.foreground_points(), [[0, 0, 0.5], [1.5, 1.5, 1.5]])
    assert {obj.seg_id for obj in obs.segmented_objects(min_points=1)} == {3, 5}
    np.testing.assert_allclose(obs.object_points(5), [[1.5, 1.5, 1.5]])


def test_observation_voxelization_returns_centroids_in_both_modes():
    obs = FrameObservation(
        0,
        0,
        "realsense",
        np.full((1, 4), 500, dtype=np.uint16),
        np.zeros((1, 4), dtype=np.uint8),
        intrinsic=np.diag([64.0, 64.0, 1.0]),
    )
    for mode, expected_x in [
        ("round", [0.00390625, 0.01953125]),
        ("floor", [0.0078125, 0.0234375]),
    ]:
        assert obs.cached_voxel_points(voxel_size=0.02, mode=mode) is None
        cloud = obs.voxelized_scene_points(voxel_size=0.02, mode=mode)
        np.testing.assert_allclose(cloud, [[x, 0.0, 0.5] for x in expected_x])
        assert cloud is obs.cached_voxel_points(voxel_size=0.02, mode=mode)


@pytest.mark.parametrize("side", [4, 192], ids=["small", "ipc-sized"])
def test_frame_observation_pickle_preserves_raw_and_cached_arrays(side):
    depth = np.full((side, side), 500, np.uint16)
    mask = np.zeros_like(depth, dtype=np.uint8)
    mask[:, ::2] = 5
    obs = FrameObservation(100, 8, "kinect", depth, mask, intrinsic=INTRINSIC)
    organized = obs.organized_cloud
    objects = obs.foreground_points()

    restored = pickle.loads(pickle.dumps(obs))
    assert (restored.scene_id, restored.frame_id, restored.camera) == (100, 8, "kinect")
    np.testing.assert_array_equal(restored.depth, depth, strict=True)
    np.testing.assert_array_equal(restored.seg_mask, mask, strict=True)
    np.testing.assert_array_equal(restored.intrinsic, INTRINSIC)
    np.testing.assert_array_equal(restored.organized_cloud, organized, strict=True)
    np.testing.assert_array_equal(restored.foreground_points(), objects, strict=True)


def test_shard_store_loads_aligned_frames_and_evicts_across_datasets(paths):
    store = ShardStore(paths, cache_scenes=1)
    shard = _scene_shard(256)
    candidate_path = store.save_scene("gn", "rs", "train", 0, shard)
    labels = LabelShard([0.2, 0.4, 0.6], [False, True, False], [False] * 3, [5, 6, 7])
    store.save_labels("gn", "rs", 0, labels)
    assert store.has_candidates("gn", "realsense", "train", 0)
    assert store.has_labels("gn", "rs", 0)
    assert store.count_shards("gn", "rs", "train") == (1, candidate_path.stat().st_size)

    first_load = store.load_scene("gn", "rs", "train", 0)
    assert store.load_scene("gn", "realsense", "train", 0) is first_load
    frame, frame_labels = store.load_frame("gn", "rs", "train", 0, 1, with_labels=True)
    np.testing.assert_array_equal(frame, shard.frame(1))
    np.testing.assert_array_equal(frame_labels.object_id, [6, 7])
    assert frame_labels.num_grasps == len(frame)

    legacy = store.candidate_path("gn", "rs", "test", 199, dataset="graspclutter6d").with_suffix("")
    export_shard_to_npy_dir(_scene_shard(13), legacy / "realsense")
    gc6d_shard = store.load_scene("gn", "rs", "test", 199, dataset="graspclutter6d")
    assert gc6d_shard.num_frames == 13
    np.testing.assert_array_equal(gc6d_shard.frame(1), frame)
    assert store.load_scene("gn", "rs", "train", 0) is not first_load


def test_shard_store_rejects_labels_that_do_not_match_candidate_count(paths):
    store = ShardStore(paths)
    store.save_scene("gn", "rs", "train", 0, _scene_shard(256))
    labels = LabelShard([0.2, 0.4], [False, True], [False, False], [5, 6])
    with pytest.raises(ValueError, match=r"(?i)label|grasp"):
        store.save_labels("gn", "rs", 0, labels)
        store.load_frame("gn", "rs", "train", 0, 1, with_labels=True)


def test_cross_dataset_preflight_reports_missing_assets_and_fix_commands(paths):
    protocol = resolve_protocol_spec(
        camera="kn",
        eval_camera="rs",
        eval_dataset="graspclutter6d",
        train_detectors="rngnet",
        eval_detectors="gn",
        unseen_detectors="gpg",
    )
    protocol = replace(protocol, train_scenes=("0",), eval_scenes=("199",))
    empty_shard = paths.candidate_shard("rngnet", "kn", "train", 0)
    empty_shard.parent.mkdir(parents=True)
    empty_shard.touch()
    reports = check_protocol_assets(protocol, paths, require_sdf=True)

    train, evaluation = reports
    assert isinstance(train, DataCheckReport) and isinstance(evaluation, DataCheckReport)
    assert (train.dataset, train.camera, train.ok) == ("graspnet1b", "kinect", False)
    assert (evaluation.dataset, evaluation.camera, evaluation.ok) == (
        "graspclutter6d",
        "realsense",
        False,
    )
    assert train.summary["scene_count"] == evaluation.summary["scene_count"] == 1
    assert train.summary["detectors"]["rngnet"] == {
        "candidates_present": 0,
        "candidates_missing": 1,
        "labels_missing": 1,
    }
    train_fetch = "genre fetch --dataset graspnet1b"
    eval_fetch = "genre fetch --dataset graspclutter6d"
    train_candidates = f"{train_fetch} --camera kinect --detectors rngnet --split train"
    expected_train = {
        "raw": f"{train_fetch} --components raw",
        "sdf_cache": f"{train_fetch} --components sdf",
        "candidates:rngnet": train_candidates,
        "labels:rngnet": f"{train_candidates} --with-labels",
    }
    expected_eval = {
        "raw": f"{eval_fetch} --split test --components raw",
        "sdf_cache": f"{eval_fetch} --components sdf",
        "candidates:gn": f"{eval_fetch} --camera realsense --detectors gn --split test",
        "candidates:gpg": f"{eval_fetch} --camera realsense --detectors gpg --split test",
    }
    assert {issue.scope: issue.suggested_command for issue in train.issues} == expected_train
    assert {issue.scope: issue.suggested_command for issue in evaluation.issues} == expected_eval
    with pytest.raises(RuntimeError, match=r"Dataset preflight failed \(2 report\(s\)\)") as error:
        assert_assets_ready(reports)
    assert format_preflight_reports(reports) in str(error.value)
    for command in (*expected_train.values(), *expected_eval.values()):
        assert f"Fix: {command}" in str(error.value)


@pytest.mark.parametrize("camera", ["kinect", "d415", "zivid"])
def test_gc6d_preflight_accepts_a_complete_scene_and_shard(paths, camera):
    _write_gc6d_scene(paths, camera)
    ShardStore(paths, dataset="graspclutter6d").save_scene(
        "gn", camera, "test", 199, _scene_shard(13)
    )
    backend = get_dataset("graspclutter6d", paths=paths)
    report = backend.check_assets(camera=camera, detectors=("gn",), scenes=[199])

    assert report.ok and report.issues == ()
    assert report.summary["raw_scenes_present"] == 1
    assert report.summary["detectors"]["gn"]["candidates_present"] == 1
    assert_assets_ready([report])


def test_gc6d_preflight_checks_train_split_dirs(paths):
    backend = get_dataset("graspclutter6d", paths=paths)
    report = backend.check_assets(
        camera="d415",
        detectors=("gn",),
        split="train",
        require_labels=True,
        scenes=[5],
    )
    by_scope = {issue.scope: issue for issue in report.issues}
    assert "--split train" in by_scope["candidates:gn"].suggested_command
    assert "--split train --with-labels" in by_scope["labels:gn"].suggested_command

    store = ShardStore(paths, dataset="graspclutter6d")
    store.save_scene("gn", "d415", "train", 5, _scene_shard(13))
    lbl_path = paths.label_shard("gn", "d415", 5, split="train", dataset="graspclutter6d")
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        lbl_path,
        mu_min=np.array([0.2, 0.4, -1.0], dtype=np.float32),
        collision=np.array([False, False, True]),
        empty=np.array([False, False, False]),
        object_id=np.array([0, 0, -1], dtype=np.int8),
    )
    report2 = backend.check_assets(
        camera="d415",
        detectors=("gn",),
        split="train",
        require_labels=True,
        scenes=[5],
    )
    assert report2.summary["detectors"]["gn"] == {
        "candidates_present": 1,
        "candidates_missing": 0,
        "labels_present": 1,
        "labels_missing": 0,
    }


@pytest.mark.parametrize("dataset", ["graspnet1b", "graspclutter6d"])
def test_preflight_rejects_raw_scenes_missing_required_frames(paths, dataset):
    if dataset == "graspnet1b":
        _write_graspnet_frame(paths, 0)
        scene_id = 100
    else:
        _write_gc6d_scene(paths, "realsense", frames=(0,))
        scene_id = 199
    report = get_dataset(dataset, paths=paths).check_assets(
        camera="rs", detectors=(), scenes=[scene_id]
    )
    assert any(issue.scope == "raw" and issue.severity == "error" for issue in report.issues), (
        report.format_text()
    )


def test_gc6d_protocol_resolution_resets_scene_defaults():
    from genre.core.registry import resolve_protocol_spec

    custom = resolve_protocol_spec(train_dataset="graspclutter6d", camera="d415")
    assert custom.train_scenes is None
    assert len(custom.train_detectors) == 19

    override = resolve_protocol_spec("realsense_generalist", train_dataset="graspclutter6d")
    assert override.train_scenes is None
    assert override.eval_scenes is None


@pytest.mark.parametrize(
    "raw",
    [
        " GraspNet1B:rs=2.5 , graspnet1b:kn, graspclutter6d:d415=0.25, graspclutter6d:zv ",
        ["GraspNet1B:rs=2.5", "graspnet1b:kn", "graspclutter6d:d415=0.25,graspclutter6d:zv"],
    ],
    ids=["comma-separated", "cli-tokens"],
)
def test_parse_train_sources_normalizes_aliases_and_weights(raw):
    sources = parse_train_sources(raw, default_detectors=[" GN "])
    assert [(src.dataset, src.camera, src.weight) for src in sources] == [
        ("graspnet1b", "realsense", 2.5),
        ("graspnet1b", "kinect", 1.0),
        ("graspclutter6d", "d415", 0.25),
        ("graspclutter6d", "zivid", 1.0),
    ]
    assert all(src.detectors == ("gn",) and src.scenes is None for src in sources)


def test_parse_train_sources_keeps_mapping_detectors_and_scene_selection():
    first, second = parse_train_sources(
        [
            {
                "dataset": " GraspNet1B ",
                "camera": "rs",
                "detectors": [" EG, gn ", "eg"],
                "scenes": [0, "3-4"],
                "weight": "1.25",
            },
            {"dataset": "graspclutter6d", "camera": "d415", "scenes": "12"},
        ],
        default_detectors=["gpg"],
    )
    assert first == TrainSourceSpec("graspnet1b", "realsense", ("eg", "gn"), ("0", "3-4"), 1.25)
    assert second == TrainSourceSpec("graspclutter6d", "d415", ("gpg",), ("12",))


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        pytest.param(
            [{"dataset": "graspnet1b", "camera": "rs", "weights": 1}],
            "Unknown train_sources entry keys.*weights",
            id="unknown-key",
        ),
        pytest.param(
            ["graspnet1b:rs", {"dataset": "GRASPNET1B", "camera": "realsense", "weight": 2}],
            "Duplicate train source pair.*graspnet1b.*realsense",
            id="duplicate-after-normalization",
        ),
        pytest.param("graspnet1b:rs=oops", "Invalid train source weight", id="invalid-string"),
        pytest.param(
            "graspnet1b:zv", "does not support train camera.*zivid", id="unsupported-camera"
        ),
    ],
)
def test_parse_train_sources_rejects_invalid_source_specs(raw, error):
    with pytest.raises(ValueError, match=error):
        parse_train_sources(raw)


@pytest.mark.parametrize(
    "weight",
    [
        pytest.param("invalid", id="nonnumeric"),
        pytest.param(0, id="zero"),
        pytest.param(-0.25, id="negative"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="infinite"),
        pytest.param(False, id="false"),
        pytest.param(True, id="true"),
    ],
)
def test_parse_train_sources_rejects_invalid_mapping_weights(weight):
    with pytest.raises(ValueError):
        parse_train_sources([{"dataset": "graspnet1b", "camera": "rs", "weight": weight}])


@pytest.mark.parametrize("weight", ["0", "-1", "nan", "inf", "true"])
def test_parse_train_sources_rejects_invalid_string_weights(weight):
    with pytest.raises(ValueError, match="weight"):
        parse_train_sources(f"graspnet1b:rs={weight}")


@pytest.fixture
def mixed_protocol_yaml(tmp_path):
    path = tmp_path / "mixed.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "train_sources": [
                    {
                        "dataset": "graspnet1b",
                        "camera": "rs",
                        "detectors": ["eg", "gn"],
                        "scenes": [0, "3-4"],
                        "weight": 0.75,
                    },
                    {
                        "dataset": "graspclutter6d",
                        "camera": "d415",
                        "detectors": ["gn", "gpg"],
                        "scenes": [5],
                        "weight": 1.25,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "load", [load_protocol_spec, resolve_protocol_spec], ids=["load", "resolve"]
)
def test_mixed_protocol_yaml_preserves_source_options_and_infers_primary_source(
    mixed_protocol_yaml, load
):
    protocol = load(mixed_protocol_yaml)
    assert (
        protocol.resolved_train_sources
        == protocol.train_sources
        == (
            TrainSourceSpec("graspnet1b", "realsense", ("eg", "gn"), ("0", "3-4"), 0.75),
            TrainSourceSpec("graspclutter6d", "d415", ("gn", "gpg"), ("5",), 1.25),
        )
    )
    assert (protocol.train_dataset, protocol.camera) == ("graspnet1b", "realsense")
    assert (protocol.eval_dataset, protocol.resolved_eval_camera) == ("graspnet1b", "realsense")
    assert protocol.train_detectors == ("eg", "gn", "gpg")
    assert protocol.train_scenes is None


def test_resolve_protocol_replaces_explicit_source_detectors_with_cli_override(mixed_protocol_yaml):
    original = load_protocol_spec(mixed_protocol_yaml)
    updated = resolve_protocol_spec(mixed_protocol_yaml, train_detectors=[" GIGA, gn ", "gn"])

    assert updated.train_detectors == ("giga", "gn")
    assert updated.resolved_train_sources == tuple(
        replace(src, detectors=("giga", "gn")) for src in original.train_sources
    )


def test_resolve_protocol_refreshes_auto_eval_detectors_after_train_override(mixed_protocol_yaml):
    updated = resolve_protocol_spec(mixed_protocol_yaml, train_detectors=["giga"])
    assert updated.all_eval_detectors == ("giga",)


@pytest.mark.parametrize(("key", "value"), [("train_dataset", "graspclutter6d"), ("camera", "kn")])
def test_resolve_protocol_rejects_legacy_flags_with_cli_sources(key, value):
    with pytest.raises(
        ValueError, match="Cannot combine train_sources with train_dataset or camera"
    ):
        resolve_protocol_spec(train_sources="graspnet1b:rs,graspclutter6d:d415", **{key: value})


@pytest.mark.parametrize(("key", "value"), [("train_dataset", "graspclutter6d"), ("camera", "kn")])
def test_resolve_protocol_rejects_legacy_flags_with_yaml_sources(mixed_protocol_yaml, key, value):
    with pytest.raises(ValueError, match="train_sources"):
        resolve_protocol_spec(mixed_protocol_yaml, **{key: value})


@pytest.mark.parametrize(
    ("key", "value"),
    [("train_dataset", "graspclutter6d"), ("camera", "kn"), ("train_scenes", [0])],
)
def test_load_protocol_rejects_conflicting_yaml_training_fields(mixed_protocol_yaml, key, value):
    raw = yaml.safe_load(mixed_protocol_yaml.read_text(encoding="utf-8"))
    raw[key] = value
    mixed_protocol_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="train_sources"):
        load_protocol_spec(mixed_protocol_yaml)


@pytest.mark.parametrize(
    ("camera", "eval_detectors"), [("kn", ("gn",)), ("rs", ("gn", "sbg"))], ids=["kn", "rs"]
)
def test_mixed_protocol_filters_auto_eval_detectors_for_eval_camera(camera, eval_detectors):
    protocol = resolve_protocol_spec(
        train_sources=[
            {"dataset": "graspnet1b", "camera": "kn", "detectors": ["gn"]},
            {"dataset": "graspnet1b", "camera": "rs", "detectors": ["sbg", "gn"]},
        ],
        eval_camera=camera,
    )
    assert protocol.train_detectors == ("gn", "sbg")
    assert protocol.all_eval_detectors == eval_detectors


def test_mixed_preflight_checks_each_sources_scenes_camera_detectors_and_labels(paths):
    protocol = resolve_protocol_spec(
        train_sources=[
            {"dataset": "graspnet1b", "camera": "rs", "detectors": ["gn"], "scenes": [0, 6]},
            {"dataset": "graspclutter6d", "camera": "d415", "detectors": ["gpg"], "scenes": [5]},
        ],
    )
    _write_gc6d_scene(paths, "d415", scene_id=5)
    store = ShardStore(paths, dataset="graspclutter6d")
    store.save_scene("gpg", "d415", "train", 5, _scene_shard(13))

    graspnet, clutter = check_protocol_assets(protocol, paths, check_eval=False)
    assert (graspnet.dataset, graspnet.camera, graspnet.summary["scene_count"]) == (
        "graspnet1b",
        "realsense",
        2,
    )
    assert (clutter.dataset, clutter.camera, clutter.summary["scene_count"]) == (
        "graspclutter6d",
        "d415",
        1,
    )
    assert graspnet.summary["detectors"]["gn"]["labels_missing"] == 2
    assert set(graspnet.summary["detectors"]) == {"gn"}
    assert set(clutter.summary["detectors"]) == {"gpg"}
    assert {issue.scope for issue in clutter.issues} == {"labels:gpg"}
    assert graspnet.summary["split"] == clutter.summary["split"] == "train"

    store.save_labels(
        "gpg", "d415", 5, LabelShard([0.2, 0.4, 0.6], [False] * 3, [False] * 3, [0] * 3)
    )
    graspnet, clutter = check_protocol_assets(protocol, paths, check_eval=False)
    assert not graspnet.ok and clutter.ok
