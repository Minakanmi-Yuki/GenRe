"""Detector adapter inventory, external pose imports, and managed pipeline gates."""

import ast
import re
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from genre.core.paths import REPO_ROOT
from genre.core.pose import GripperFrameSpec
from genre.core.types import DataCheckIssue
from genre.detectors import (
    BaseDetectorAdapter,
    ValidationReport,
    build_detector_adapter,
    import_external_predictions,
    pipeline,
    run_detector_pipeline,
    scaffold_detector,
    validate_detector_shards,
)

DETECTOR_CONFIGS = sorted((REPO_ROOT / "configs/detectors").glob("*.yaml"))
ADAPTERS_DIR = REPO_ROOT / "genre/detectors/adapters"
LEGACY_MODULES = ("genre.paths", "genre.schema", "grare")
SCENE_ID = 104
DETECTOR = "external_det"


@pytest.fixture(
    params=[
        pytest.param(("graspnet1b", "rs", "realsense", 256), id="graspnet1b"),
        pytest.param(("graspclutter6d", "kn", "kinect", 13), id="graspclutter6d"),
    ]
)
def scene_case(request, monkeypatch):
    monkeypatch.delenv("GENRE_GC6D_CANDIDATES_DIR", raising=False)
    return request.param


def _import_names(node):
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        yield node.module
        yield from (f"{node.module}.{alias.name}" for alias in node.names)
    elif isinstance(node, ast.Call) and node.args:
        func, name = node.func, node.args[0]
        dynamic_import = (
            isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}
        ) or (isinstance(func, ast.Attribute) and func.attr == "import_module")
        if dynamic_import and isinstance(name, ast.Constant) and isinstance(name.value, str):
            yield name.value


def test_verified_runner_inventory_has_19_detector_yamls():
    assert len(DETECTOR_CONFIGS) == 19


@pytest.mark.parametrize("config_path", DETECTOR_CONFIGS, ids=lambda path: path.stem)
def test_verified_detector_resolves_to_a_compilable_current_runner(config_path, asset_paths):
    adapter = build_detector_adapter(config_path, paths=asset_paths)
    assert adapter.spec.name == config_path.stem
    runner = adapter.runner_path()
    assert runner is not None, f"{config_path.name} has no existing runner"
    assert runner.suffix == ".py" and runner.resolve().is_relative_to(ADAPTERS_DIR.resolve())
    source = runner.read_text(encoding="utf-8")
    compile(source, str(runner), "exec", dont_inherit=True)
    legacy = [
        f"{runner.name}:{node.lineno}: {name}"
        for node in ast.walk(ast.parse(source, filename=str(runner)))
        for name in _import_names(node)
        if any(name == module or name.startswith(f"{module}.") for module in LEGACY_MODULES)
    ]
    assert not legacy, "\n".join(legacy)


def _pose_payload(encoding, rows):
    expected = rows.copy()
    if encoding == "graspnet-17d":
        return {"grasps": rows}, expected, None
    if encoding == "graspnet-15d":
        expected[:, 16] = -1
        return {"poses": rows[:, 1:16], "scores": rows[:, 0]}, expected, None

    transforms = np.repeat(np.eye(4)[None, :, :], len(rows), axis=0)
    transforms[:, :3, :3] = rows[:, 4:13].reshape(-1, 3, 3)
    transforms[:, :3, 3] = rows[:, 13:16]
    widths = np.array([0.03, 0.07, 0.12])
    payload = {
        "transforms": transforms,
        "widths": widths,
        "scores": rows[:, 0],
        "object_ids": rows[:, 16],
    }

    frame_spec = None
    expected[:, 2:4] = 0.02
    rotations = transforms[:, :3, :3]
    if encoding == "se3":
        expected[:, 1] = [0.03, 0.07, 0.1]
        translation_shift = -0.02 * rotations[:, :, 0]
    elif encoding in ("franka", "robotiq"):
        # Both grippers use local +Z for approach and local +X for jaw closing.
        rotations = rotations[:, :, [2, 0, 1]]
        if encoding == "franka":
            expected[:, 1] = [0.03, 0.07, 0.08]
            translation_shift = 0.08527 * rotations[:, :, 0]
        else:
            expected[:, 1] = [0.03, 0.07, 0.085]
            translation_shift = 0.125 * rotations[:, :, 0]
    else:
        frame_spec = GripperFrameSpec(
            basis_to_graspnet=np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            tip_offset_m=0.07,
            depth=0.035,
            height=0.025,
            width_scale=1.5,
            width_pad_m=0.005,
            max_width=0.11,
        )
        rotations = np.stack((rotations[:, :, 1], -rotations[:, :, 0], rotations[:, :, 2]), axis=2)
        translation_shift = 0.035 * rotations[:, :, 0]
        expected[:, 1:4] = [[0.05, 0.025, 0.035], [0.11, 0.025, 0.035], [0.11, 0.025, 0.035]]
    expected[:, 4:13] = rotations.reshape(-1, 9)
    expected[:, 13:16] += translation_shift
    return payload, expected, frame_spec


def _prediction_source(tmp_path, layout, payload, offsets):
    if layout == "single-npz":
        source = tmp_path / f"predictions_{SCENE_ID:04d}.npz"
        np.savez(source, offsets=offsets, **payload)
        return source

    source = tmp_path / f"predictions_{SCENE_ID:04d}"
    source.mkdir()
    if layout == "scene-directory":
        np.savez(source / f"scene_{SCENE_ID:04d}.npz", offsets=offsets, **payload)
        reversed_payload = {key: value[::-1] for key, value in payload.items()}
        np.savez(source / f"scene_{SCENE_ID + 1:04d}.npz", offsets=offsets, **reversed_payload)
    else:
        for frame, rows in ((0, slice(2)), (len(offsets) - 2, slice(2, None))):
            np.savez(source / f"frame_{frame:04d}.npz", **{k: v[rows] for k, v in payload.items()})
    return source


@pytest.mark.parametrize("layout", ["single-npz", "scene-directory", "frame-directory"])
@pytest.mark.parametrize(
    "encoding", ["graspnet-17d", "graspnet-15d", "se3", "franka", "robotiq", "custom"]
)
def test_import_external_predictions_preserves_canonical_poses_and_frame_boundaries(
    tmp_path, asset_paths, grasp_rows, scene_case, layout, encoding
):
    dataset, camera_alias, camera, frame_count = scene_case
    payload, expected, frame_spec = _pose_payload(encoding, grasp_rows[:3])
    offsets = np.full(frame_count + 1, 2, dtype=np.int32)
    offsets[0], offsets[-1] = 0, 3
    source = _prediction_source(tmp_path, layout, payload, offsets)

    written = import_external_predictions(
        source,
        dataset=dataset,
        detector="External_Det",
        camera=camera_alias,
        convention=encoding.split("-")[0],
        frame_spec=frame_spec,
        paths=asset_paths,
    )

    expected_scenes = {SCENE_ID: expected}
    if layout == "scene-directory":
        expected_scenes[SCENE_ID + 1] = expected[::-1]
    root = tmp_path if dataset == "graspnet1b" else tmp_path / dataset
    assert written == [
        root / "candidates" / DETECTOR / camera / "test" / f"scene_{scene_id:04d}.npz"
        for scene_id in expected_scenes
    ]
    for path, expected_rows in zip(written, expected_scenes.values(), strict=True):
        with np.load(path, allow_pickle=False) as shard:
            assert shard["grasps"].dtype == np.float32 and shard["offsets"].dtype == np.int32
            np.testing.assert_array_equal(shard["offsets"], offsets)
            np.testing.assert_allclose(shard["grasps"], expected_rows, atol=1e-7, rtol=1e-6)


def test_import_sparse_frame_keys_defaults_scores_for_pure_poses(
    tmp_path, asset_paths, grasp_rows, scene_case
):
    dataset, camera, _, frame_count = scene_case
    source = tmp_path / "named_frames.npz"
    np.savez(source, frame_0003=grasp_rows[:1, 1:16], frame_0000=grasp_rows[1:2])
    (path,) = import_external_predictions(
        source,
        detector=DETECTOR,
        camera=camera,
        dataset=dataset,
        scenes=[SCENE_ID],
        paths=asset_paths,
    )
    offsets = np.full(frame_count + 1, 2, dtype=np.int32)
    offsets[:4] = [0, 1, 1, 1]
    expected = grasp_rows[[1, 0]].copy()
    expected[1, [0, 16]] = [1.0, -1.0]
    with np.load(path, allow_pickle=False) as shard:
        np.testing.assert_array_equal(shard["offsets"], offsets)
        np.testing.assert_array_equal(shard["grasps"], expected)


@pytest.mark.parametrize(
    ("filename", "diagnostic"),
    [
        pytest.param("frame_{frame_count:04d}.npy", "out of range", id="one-past-end"),
        pytest.param("frame_-1.npy", "out of range", id="negative"),
        pytest.param("frame_0000.npz", "Duplicate frame index 0", id="duplicate"),
    ],
)
def test_import_frame_directory_boundaries_preserve_existing_shard_on_failure(
    tmp_path, asset_paths, grasp_rows, scene_case, filename, diagnostic
):
    dataset, camera, _, frame_count = scene_case
    source = tmp_path / "predictions"
    source.mkdir()
    first = source / "frame_0000.npy"
    np.save(first, grasp_rows[:1])
    np.save(source / f"frame_{frame_count - 1:04d}.npy", grasp_rows[1:2])
    options = {
        "dataset": dataset,
        "camera": camera,
        "detector": DETECTOR,
        "scenes": [SCENE_ID],
        "paths": asset_paths,
    }
    (path,) = import_external_predictions(source, **options)
    offsets = np.ones(frame_count + 1, dtype=np.int32)
    offsets[0], offsets[-1] = 0, 2
    with np.load(path, allow_pickle=False) as shard:
        np.testing.assert_array_equal(shard["offsets"], offsets)
        np.testing.assert_array_equal(shard["grasps"], grasp_rows[:2])
    original = path.read_bytes()

    np.save(first, grasp_rows[2:3])
    invalid = source / filename.format(frame_count=frame_count)
    if invalid.suffix == ".npz":
        np.savez(invalid, grasps=grasp_rows[3:4])
    else:
        np.save(invalid, grasp_rows[3:4])

    with pytest.raises(ValueError, match=diagnostic) as rejected:
        import_external_predictions(source, overwrite=True, **options)
    assert invalid.name in str(rejected.value)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("column", "value", "diagnostic"),
    [
        pytest.param(0, np.nan, "NaN or Inf", id="nan-score"),
        pytest.param(13, np.inf, "NaN or Inf", id="infinite-translation"),
        pytest.param(4, -1.0, r"invalid SO\(3\).*min_det=-1", id="reflection"),
        pytest.param(5, 0.25, r"invalid SO\(3\).*min_det=1", id="shear"),
        pytest.param(1, -0.01, "widths contains negative", id="negative-width"),
        pytest.param(2, -0.01, "heights contains negative", id="negative-height"),
        pytest.param(3, -0.01, "depths contains negative", id="negative-depth"),
    ],
)
def test_import_rejects_invalid_graspnet_rows(
    tmp_path, asset_paths, grasp_rows, scene_case, column, value, diagnostic
):
    dataset, camera, _, _ = scene_case
    source = tmp_path / f"predictions_{SCENE_ID:04d}.npz"
    rows = grasp_rows[:1].copy()
    rows[0, column] = value
    np.savez(source, grasps=rows, offsets=np.array([0, 1], dtype=np.int32))

    with pytest.raises(ValueError, match=rf"\[frame 0\].*{diagnostic}"):
        import_external_predictions(
            source, detector=DETECTOR, camera=camera, dataset=dataset, paths=asset_paths
        )
    assert not asset_paths.candidate_shard(
        DETECTOR, camera, "test", SCENE_ID, dataset=dataset
    ).exists()


@pytest.mark.parametrize(
    ("field", "index", "value", "diagnostic"),
    [
        pytest.param(
            "transforms", (0, 1, 3), np.nan, "transforms contain NaN or Inf", id="nan-pose"
        ),
        pytest.param("transforms", (0, 0, 0), -1.0, r"invalid SO\(3\)", id="reflection"),
        pytest.param("transforms", (0, 0, 1), 0.25, r"invalid SO\(3\)", id="shear"),
        pytest.param("scores", (0,), np.inf, "scores contain NaN or Inf", id="infinite-score"),
        pytest.param("widths", (0,), -0.01, "widths contains negative", id="negative-width"),
        pytest.param("heights", (0,), -0.01, "heights contains negative", id="negative-height"),
        pytest.param("depths", (0,), -0.01, "depths contains negative", id="negative-depth"),
        pytest.param("object_ids", (0,), np.nan, "NaN or Inf", id="nan-object-id"),
    ],
)
def test_import_rejects_invalid_se3_fields(tmp_path, asset_paths, field, index, value, diagnostic):
    source = tmp_path / f"poses_{SCENE_ID:04d}.npz"
    payload = {
        "transforms": np.eye(4)[None, :, :],
        "widths": np.array([0.04]),
        "heights": np.array([0.02]),
        "depths": np.array([0.02]),
        "scores": np.array([0.7]),
        "object_ids": np.array([1.0]),
    }
    payload[field][index] = value
    np.savez(source, offsets=np.array([0, 1], dtype=np.int32), **payload)

    with pytest.raises(ValueError, match=diagnostic):
        import_external_predictions(
            source, detector=DETECTOR, camera="rs", convention="se3", paths=asset_paths
        )
    assert not asset_paths.candidate_shard(DETECTOR, "rs", "test", SCENE_ID).exists()


def test_import_requires_an_explicit_custom_frame_spec(tmp_path, asset_paths):
    source = tmp_path / f"poses_{SCENE_ID:04d}.npz"
    np.savez(source, transforms=np.eye(4)[None], offsets=[0, 1], widths=[0.04])
    with pytest.raises(ValueError, match=r"custom.*requires an explicit.*GripperFrameSpec"):
        import_external_predictions(
            source, detector=DETECTOR, camera="rs", convention="custom", paths=asset_paths
        )


def test_import_protects_existing_shard_until_overwrite_is_enabled(
    tmp_path, asset_paths, grasp_rows, scene_case
):
    dataset, camera, _, _ = scene_case
    source = tmp_path / f"predictions_{SCENE_ID:04d}.npz"
    opts = {"detector": DETECTOR, "camera": camera, "dataset": dataset, "paths": asset_paths}
    np.savez(source, frame_0000=grasp_rows[:1])
    (path,) = import_external_predictions(source, **opts)
    original = path.read_bytes()

    np.savez(source, frame_0000=grasp_rows[1:2])
    with pytest.raises(FileExistsError, match=r"already exists.*overwrite=True"):
        import_external_predictions(source, overwrite=False, **opts)
    assert path.read_bytes() == original

    assert import_external_predictions(source, overwrite=True, **opts) == [path]
    with np.load(path, allow_pickle=False) as shard:
        np.testing.assert_array_equal(shard["grasps"], grasp_rows[1:2])


@pytest.mark.parametrize(
    ("problem", "diagnostic"),
    [
        pytest.param("clean", None, id="clean"),
        pytest.param("corrupt", "Unreadable shard archive", id="corrupt"),
        pytest.param("frame-count", "frames in offsets", id="frame-count"),
        pytest.param("non-monotonic", "offsets must be monotonic", id="non-monotonic"),
        pytest.param("non-finite", "contains NaN or Inf", id="non-finite"),
        pytest.param("reflection", "Invalid SO(3) determinant", id="reflection"),
        pytest.param("shear", "Ortho err", id="shear"),
        pytest.param("width-in-mm", "millimeters-vs-meters", id="width-in-mm"),
        pytest.param("translation-in-mm", "millimeters-vs-meters", id="translation-in-mm"),
        pytest.param("empty-file", "Missing or empty shard", id="empty-file"),
        pytest.param("zero-grasps", "Shard contains zero grasps", id="zero-grasps"),
    ],
)
def test_validate_detector_shards_reports_specific_integrity_errors(
    asset_paths, grasp_rows, scene_case, problem, diagnostic
):
    dataset, camera_alias, camera, frame_count = scene_case
    shard = asset_paths.candidate_shard(DETECTOR, camera, "test", SCENE_ID, dataset=dataset)
    shard.parent.mkdir(parents=True)
    rows = grasp_rows[:2].copy()
    offsets = np.full(frame_count + 1, 2, dtype=np.int32)
    offsets[:2] = [0, 1]
    if problem == "frame-count":
        offsets = offsets[:-1]
    elif problem == "non-monotonic":
        offsets[:3] = [0, 2, 1]
    elif problem == "non-finite":
        rows[0, 13] = np.nan
    elif problem == "reflection":
        rows[0, 4] = -1
    elif problem == "shear":
        rows[0, 5] = 0.25
    elif problem == "width-in-mm":
        rows[:, 1] *= 1000
    elif problem == "translation-in-mm":
        rows[:, 13:16] *= 1000
    elif problem == "zero-grasps":
        rows = rows[:0]
        offsets.fill(0)
    np.savez(shard, grasps=rows, offsets=offsets)
    if problem == "corrupt":
        shard.write_bytes(shard.read_bytes()[:40])
    elif problem == "empty-file":
        shard.write_bytes(b"")

    report = validate_detector_shards(
        DETECTOR, camera_alias, dataset=dataset, scenes=[SCENE_ID], paths=asset_paths
    )
    assert (report.dataset, report.camera, report.scenes_checked) == (dataset, camera, 1)
    assert report.summary["expected_frames"] == frame_count
    if diagnostic is None:
        assert report.ok and report.issues == ()
        assert report.total_grasps == 2 and report.empty_scenes == ()
        assert "[PASS]" in report.format_text()
    else:
        assert not report.ok, report.format_text()
        (issue,) = report.issues
        assert (issue.severity, issue.scope) == ("error", f"scene_{SCENE_ID:04d}")
        assert diagnostic in issue.message
        assert report.empty_scenes == ((SCENE_ID,) if problem == "zero-grasps" else ())
        assert "[FAIL]" in report.format_text()


def test_validate_rejects_decreasing_unsigned_offsets(asset_paths, grasp_rows):
    shard = asset_paths.candidate_shard(DETECTOR, "rs", "test", SCENE_ID)
    shard.parent.mkdir(parents=True)
    offsets = np.full(257, 2, dtype=np.uint32)
    offsets[:3] = [0, 2, 1]
    np.savez(shard, grasps=grasp_rows[:2], offsets=offsets)

    report = validate_detector_shards(DETECTOR, "rs", scenes=[SCENE_ID], paths=asset_paths)
    if report.ok:
        pytest.fail("Validator accepted a shard with decreasing uint32 offsets at frames 0 and 1")
    assert any("offsets" in issue.message for issue in report.issues)


def test_scaffold_detector_generates_linked_yaml_and_runner(tmp_path):
    generated = scaffold_detector(
        "custom_det",
        cameras=("rs", "kn", "rs"),
        conda_env="custom_env",
        default_alpha=0.35,
        output_root=tmp_path,
    )
    config_path = tmp_path / "configs/detectors/custom_det.yaml"
    runner_path = tmp_path / "genre/detectors/adapters/custom_det_runner.py"
    assert generated == {"config": config_path, "runner": runner_path}
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["name"] == "custom_det"
    assert config["cameras"] == ["realsense", "kinect"]
    assert config["datasets"] == ["graspnet1b", "graspclutter6d"]
    assert config["conda_env"] == "custom_env" and config["default_alpha"] == 0.35
    assert tmp_path / config["runner"] == runner_path
    tree = ast.parse(runner_path.read_text(encoding="utf-8"), filename=str(runner_path))
    (runner,) = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    assert runner.name == "CustomDetRunner"
    assert [ast.unparse(base) for base in runner.bases] == ["BaseSceneRunner"]
    assert {node.name for node in runner.body if isinstance(node, ast.FunctionDef)} >= {
        "load_model",
        "predict_frame",
    }


@pytest.mark.parametrize("existing", ["config", "runner"])
def test_scaffold_refuses_to_modify_either_output_when_one_exists(tmp_path, existing):
    paths = {
        "config": tmp_path / "configs/detectors/custom_det.yaml",
        "runner": tmp_path / "genre/detectors/adapters/custom_det_runner.py",
    }
    protected = paths[existing]
    protected.parent.mkdir(parents=True)
    protected.write_text("# existing user content\n", encoding="utf-8")
    with pytest.raises(
        FileExistsError, match=rf"Refusing to overwrite.*{re.escape(protected.name)}"
    ):
        scaffold_detector("custom_det", output_root=tmp_path, force=False)
    assert protected.read_text(encoding="utf-8") == "# existing user content\n"
    assert not any(path.exists() for role, path in paths.items() if role != existing)


def test_managed_adapter_dispatches_labeling_graspclutter6d_and_rejects_unknown(
    asset_paths, monkeypatch
):
    from genre.kernels.ap_eval import gc6d as gc6d_mod

    recorded = {}

    def fake_label_gc6d(**kwargs):
        recorded.update(kwargs)
        return {"test": {"scenes": 1, "detectors": 1, "saved": 1, "grasps": 2}}

    monkeypatch.setattr(gc6d_mod, "label_gc6d_detectors", fake_label_gc6d)
    adapter = build_detector_adapter("gn", paths=asset_paths)
    res = adapter.label(camera="kn", dataset="graspclutter6d", scenes=[199], device="cpu")
    assert res["test"]["saved"] == 1
    assert recorded["detectors"] == ("gn",)
    assert recorded["camera"] == "kinect"
    assert recorded["scenes"] == [199]
    with pytest.raises(ValueError, match=r"only supported for 'graspnet1b' or 'graspclutter6d'"):
        adapter.label(camera="kn", dataset="unknown_ds", device="cpu")


def test_managed_adapter_labels_gc6d_train_split(asset_paths, monkeypatch):
    from genre.kernels.ap_eval import gc6d

    result = {"train": {"scenes": 1, "detectors": 1, "saved": 1, "grasps": 2}}
    label = Mock(return_value=result)
    monkeypatch.setattr(gc6d, "label_gc6d_detectors", label)
    adapter = build_detector_adapter("gn", paths=asset_paths)

    actual = adapter.label(camera="d415", split="train", dataset="graspclutter6d", scenes=[5])
    assert actual == result
    label.assert_called_once_with(
        detectors=("gn",),
        camera="d415",
        split="train",
        scenes=[5],
        workers=4,
        overwrite=False,
        paths=asset_paths,
    )


@pytest.fixture
def managed_pipeline(monkeypatch):
    adapter = Mock(spec=BaseDetectorAdapter)
    adapter.spec = SimpleNamespace(name="gn")
    adapter.check.return_value = {"ok": True, "import_msg": "ready"}
    adapter.label.return_value = {"train": {"saved": 2}}
    build = Mock(return_value=adapter)
    validate = Mock()
    ordered = Mock()
    ordered.attach_mock(adapter, "adapter")
    ordered.attach_mock(validate, "validate")
    monkeypatch.setattr(pipeline, "build_detector_adapter", build)
    monkeypatch.setattr(pipeline, "validate_detector_shards", validate)
    return adapter, build, validate, ordered


@pytest.mark.parametrize("validation_ok", [True, False], ids=["valid", "invalid"])
def test_managed_pipeline_invokes_gates_in_order(asset_paths, managed_pipeline, validation_ok):
    _, build, validate, ordered = managed_pipeline
    issues = () if validation_ok else (DataCheckIssue("error", "scene_0002", "bad shard"),)
    validation = ValidationReport("gn", "realsense", "graspnet1b", "train", 2, 4, issues=issues)
    validate.return_value = validation
    result = run_detector_pipeline(
        "gn",
        camera="rs",
        split="train",
        scenes=[3, 2, 3],
        do_setup=True,
        cuda_device=2,
        workers=1,
        overwrite=True,
        paths=asset_paths,
    )

    build.assert_called_once_with("gn", paths=asset_paths)
    destination = {
        "camera": "realsense",
        "split": "train",
        "scenes": [2, 3],
        "dataset": "graspnet1b",
    }
    assert ordered.mock_calls == [
        call.adapter.setup(force=True),
        call.adapter.check("realsense"),
        call.adapter.dump(**destination, cuda_device=2, overwrite=True),
        call.adapter.label(**destination, workers=1, overwrite=True),
        call.validate(
            "gn", "realsense", split="train", scenes=[2, 3], dataset="graspnet1b", paths=asset_paths
        ),
    ]
    assert result["scenes"] == [2, 3]
    assert result["dump"] == {"skipped": False, "scenes": 2}
    assert result["label"] == {"train": {"saved": 2}}
    assert result["validation"] is validation
    assert result["ok"] is validation_ok


def test_managed_pipeline_halts_at_failed_check(asset_paths, managed_pipeline):
    adapter, _, _, ordered = managed_pipeline
    adapter.check.return_value = {"ok": False, "import_msg": "missing upstream runtime"}
    with pytest.raises(
        RuntimeError, match="Gate 1 check failed for gn/realsense: missing upstream"
    ):
        run_detector_pipeline("gn", camera="rs", scenes=[SCENE_ID], paths=asset_paths)
    assert ordered.mock_calls == [call.adapter.check("realsense")]


def test_managed_pipeline_can_validate_existing_gc6d_shards(asset_paths, managed_pipeline):
    adapter, _, validate, ordered = managed_pipeline
    adapter.check.return_value = {"ok": False, "import_msg": "missing upstream runtime"}
    validate.return_value = ValidationReport("gn", "kinect", "graspclutter6d", "test", 1, 4)
    result = run_detector_pipeline(
        "gn",
        camera="kn",
        dataset="graspclutter6d",
        scenes=[SCENE_ID],
        do_dump=False,
        do_label=True,
        paths=asset_paths,
    )
    assert ordered.mock_calls == [
        call.adapter.check("kinect"),
        call.validate(
            "gn",
            "kinect",
            dataset="graspclutter6d",
            split="test",
            scenes=[SCENE_ID],
            paths=asset_paths,
        ),
    ]
    assert result["dump"] == {"skipped": True}
    assert result["label"]["skipped"] is True
    assert "No offline L1 label shards" in result["label"]["reason"]
    assert result["ok"] is True
