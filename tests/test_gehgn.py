"""Full GE-HGN geometry, inference adaptation, and CAD distillation contracts."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from genre.core.paths import MODELS_CONFIG_DIR
from genre.core.pose import extract_pure_poses
from genre.core.registry import DATASET_REGISTRY, parse_train_sources, register_dataset
from genre.core.types import DatasetSpec, LabelShard, SceneShard, TrainSourceSpec, atomic_savez
from genre.datasets import graspclutter6d, graspnet1b
from genre.datasets.base import BaseDatasetBackend
from genre.datasets.shard_store import ShardStore
from genre.engine.losses import (
    CriterionConfig,
    FrameLabels,
    ScorerCriterion,
    build_supervision_targets,
)
from genre.engine.trainer import ScorerTrainer, TrainConfig
from genre.models import build_scorer, build_scorer_from_yaml, gehgn
from genre.models.amodal_distill import (
    AMODAL_ADAPTERS,
    AmodalCadDistillation,
    AmodalDatasetAdapter,
    AmodalOracleCache,
    assert_train_scene_only,
    build_amodal_oracle_scene,
    register_amodal_adapter,
)
from genre.models.gehgn import AntipodalCrossGraph, GEHGNScorer, build_gehgn_geometry

pytestmark = pytest.mark.usefixtures("single_torch_thread", "seeded_torch")
CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA_REQUIRED)]
MIXED_CAD_SOURCES = (
    TrainSourceSpec("graspnet1b", "realsense", ("gn",), ("5",)),
    TrainSourceSpec("graspclutter6d", "d415", ("eg",), ("5",)),
)


@pytest.fixture
def full_gehgn(asset_paths):
    def build(device="cpu", **overrides):
        return build_scorer_from_yaml(
            MODELS_CONFIG_DIR / "gehgn.yaml", paths=asset_paths, device=device, **overrides
        )

    return build


@pytest.fixture
def compact_gehgn(full_gehgn):
    def build(**overrides):
        defaults = {
            "width": 16,
            "head_hidden": 24,
            "num_layers": 1,
            "knn_k": 3,
            "k_opp": 2,
            "max_inner": 12,
            "max_outer": 12,
            "dropout": 0.0,
        }
        return full_gehgn(**(defaults | overrides))

    return build


@pytest.fixture
def cuda_gehgn_pair(compact_gehgn):
    if not gehgn.can_use_gehgn_triton(torch.empty(0, device="cuda")):
        pytest.skip("GE-HGN Triton kernels unavailable")

    def build(**overrides):
        fused = compact_gehgn(device="cuda", use_fused_kernels=True, **overrides)
        reference = compact_gehgn(device="cuda", use_fused_kernels=False, **overrides)
        reference.load_state_dict(fused.state_dict())
        return fused.train(), reference.train()

    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield build
    finally:
        torch.set_float32_matmul_precision(previous_precision)


def _assert_gehgn_gradients_close(fused, reference, *, active, **tolerance):
    fused_grads = {name: param.grad for name, param in fused.named_parameters()}
    reference_grads = {name: param.grad for name, param in reference.named_parameters()}
    torch.testing.assert_close(fused_grads, reference_grads, **tolerance)
    for name in active:
        grad = fused_grads[name]
        assert grad is not None and grad.count_nonzero().item() > 0, name


@CUDA_REQUIRED
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_cuda_gehgn_dense_forward_and_backward_match_reference(
    cuda_gehgn_pair, grasp_rows, dtype, monkeypatch
):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native CUDA BF16 unavailable")
    fused, reference = cuda_gehgn_pair(num_layers=2)
    device = fused.device
    poses = torch.as_tensor(extract_pure_poses(grasp_rows[:4]), device=device)
    # Preserve empty crops, short neighborhoods, opposite jaws, and outer points.
    points = torch.tensor(
        [
            [0.010, -0.010, 0.002, 1, 0],
            [0.014, 0.012, -0.005, 1, 0],
            [0.024, -0.008, 0.007, 1, 0],
            [0.026, 0.017, 0.003, 1, 0],
            [0.033, -0.016, -0.008, 1, 0],
            [0.042, 0.035, 0.011, 0, 1],
            [-0.012, -0.030, -0.019, 0, 1],
        ],
        device=device,
    )
    cloud = points.repeat(len(poses), 1, 1)
    counts = torch.tensor([0, 2, 5, 7], device=device)
    mask = torch.arange(len(points), device=device) < counts[:, None]
    objective_weights = torch.tensor([0.25, -0.7, 0.1, 1.0], device=device)
    graph_stack = Mock(wraps=gehgn.fused_local_graph_stack)
    monkeypatch.setattr(gehgn, "fused_local_graph_stack", graph_stack)

    def forward_backward(model):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            output = model._forward_chunk(
                poses, cloud, mask, t_norm_override=None, score_only=False, need_amodal_hooks=True
            )
        assert output["score"].dtype == dtype and output["score"].shape == (len(poses),)
        (output["score"].float() * objective_weights).sum().backward()
        return output

    expected = forward_backward(reference)
    graph_stack.assert_not_called()
    actual = forward_backward(fused)
    assert graph_stack.call_count > 0

    tolerance = (
        {"atol": 2e-2, "rtol": 5e-2, "check_dtype": False}
        if dtype == torch.bfloat16
        else {"atol": 5e-5, "rtol": 5e-4}
    )
    torch.testing.assert_close(actual, expected, **tolerance)
    grad_tol = {"atol": tolerance["atol"], "rtol": tolerance["rtol"]}
    _assert_gehgn_gradients_close(
        fused,
        reference,
        active=(
            "encoder.point_encoder.0.weight",
            "encoder.layers.0.norm.weight",
            "encoder.antipodal.layer.update.weight",
            "heads.score_head.weight",
        ),
        **grad_tol,
    )


def test_full_gehgn_builds_from_release_yaml(full_gehgn):
    model = full_gehgn()
    assert isinstance(model, GEHGNScorer) and model.mode == "trainable"
    assert model.training and model.privileged_mode == "amodal_cad"
    assert (model.width, model.head_hidden) == (104, 112)
    assert len(model.encoder.layers) == model.num_layers == 3
    assert (model.knn_k, model.k_opp) == (8, 4)
    assert isinstance(model.encoder.antipodal, AntipodalCrossGraph)
    assert model.encoder.jaw_readout.part_types.numel() == 4
    assert model.c2_augment is False


@pytest.mark.parametrize("device", DEVICES)
def test_exact_c2_jaw_equivariance_and_score_invariance(device, full_gehgn, grasp_rows, rgbd_frame):
    model = full_gehgn(device).eval()
    obs = rgbd_frame()
    poses = extract_pure_poses(grasp_rows)
    # Right multiplication by diag(1, -1, -1) rotates about the local approach axis.
    flipped = poses.copy()
    flipped[:, 3:12].reshape(-1, 3, 3)[:, :, 1:] *= -1

    with torch.no_grad():
        original = model.forward_frame(poses, obs)
        swapped = model.forward_frame(flipped, obs)
        pose_t, cloud, mask, t_norm = model._crop_frame_inputs(poses, obs)
    assert original["score"].std() > 1e-4
    assert mask.sum() > len(poses)
    for key in original:
        torch.testing.assert_close(swapped[key], original[key], rtol=0, atol=5e-6)

    flipped_cloud = cloud.clone()
    flipped_cloud[..., 1:3] *= -1
    options = {"cfg": model.encoder.geom_cfg, "translation_norm_override": t_norm}
    geometry = build_gehgn_geometry(cloud, mask, pose_t, **options)
    swapped_geometry = build_gehgn_geometry(
        flipped_cloud, mask, torch.as_tensor(flipped, device=device), **options
    )
    part_order = [1, 0, 2, 3]
    for key in ("slots", "mask", "nbr_idx", "nbr_mask"):
        torch.testing.assert_close(getattr(swapped_geometry, key), getattr(geometry, key))
    torch.testing.assert_close(swapped_geometry.jaw, geometry.jaw[:, part_order], rtol=0, atol=0)
    torch.testing.assert_close(
        swapped_geometry.relative, geometry.relative[:, part_order], rtol=0, atol=2e-6
    )
    torch.testing.assert_close(swapped_geometry.point, geometry.point, rtol=0, atol=2e-6)
    torch.testing.assert_close(swapped_geometry.edge, geometry.edge, rtol=0, atol=2e-6)
    assert geometry.antipodal is not None and swapped_geometry.antipodal is not None
    assert geometry.antipodal[1].any()
    for actual, expected in zip(swapped_geometry.antipodal, geometry.antipodal, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-6)


@pytest.fixture
def captured_geometry(monkeypatch):
    calls = []
    build = gehgn.build_gehgn_geometry

    def capture(cloud, mask, poses, **kwargs):
        geometry = build(cloud, mask, poses, **kwargs)
        calls.append((poses.clone(), cloud.clone(), mask.clone(), geometry.jaw))
        return geometry

    monkeypatch.setattr(gehgn, "build_gehgn_geometry", capture)
    return calls


@pytest.mark.parametrize(
    ("camera", "anchor_override", "expected_anchor"),
    [
        ("realsense", None, 0.4155),
        ("kinect", None, 0.4381),
        ("kinect", 0.53, 0.53),
    ],
)
def test_t_norm_centers_and_clamps_only_the_jaw_scalar_in_eval(
    camera, anchor_override, expected_anchor, full_gehgn, grasp_rows, rgbd_frame, captured_geometry
):
    model = full_gehgn(camera_distance_anchor=anchor_override)
    poses = extract_pure_poses(grasp_rows[:5])
    poses[0, 12:15] = [0.06, 0.08, 0.0]
    poses[-1, 12:15] = [0.12, 0.0, 0.9]
    obs = rgbd_frame(camera=camera)

    with torch.no_grad():
        training = model.train().forward_frame(poses, obs)
        inference = model.eval().forward_frame(poses, obs)
    pose_t, train_cloud, train_mask, train_jaw = captured_geometry[0]
    eval_poses, eval_cloud, eval_mask, eval_jaw = captured_geometry[1]
    assert len(captured_geometry) == 2
    assert "jaw_vis_occ" in training and "jaw_vis_occ" not in inference
    assert train_cloud[..., 3].any()
    torch.testing.assert_close(pose_t, torch.from_numpy(poses), rtol=0, atol=0)
    torch.testing.assert_close(eval_poses, pose_t, rtol=0, atol=0)
    torch.testing.assert_close(eval_cloud, train_cloud, rtol=0, atol=0)
    torch.testing.assert_close(eval_mask, train_mask)

    translation = pose_t[:, 12:15]
    raw = translation.norm(dim=1)
    centered = (expected_anchor + raw - raw.median()).clamp(0.25, 0.65)
    torch.testing.assert_close(train_jaw[..., 5], raw[:, None].expand(-1, 4))
    torch.testing.assert_close(eval_jaw[..., 5], centered[:, None].expand(-1, 4), rtol=0, atol=1e-7)
    torch.testing.assert_close(eval_jaw[[0, -1], 0, 5], torch.tensor([0.25, 0.65]))
    torch.testing.assert_close(
        eval_jaw[..., [0, 1, 2, 3, 4, 6, 7, 8]],
        train_jaw[..., [0, 1, 2, 3, 4, 6, 7, 8]],
        rtol=0,
        atol=0,
    )
    origin = -torch.einsum("ni,nij->nj", translation, pose_t[:, 3:12].reshape(-1, 3, 3))
    view = origin / (raw[:, None] + 1e-6)
    view[:, 2] = view[:, 2].abs()
    torch.testing.assert_close(eval_jaw[:, 1, 2:5], view, rtol=0, atol=1e-7)


def test_single_kinect_pose_centers_from_07963_to_04381_m(
    full_gehgn, grasp_rows, rgbd_frame, captured_geometry
):
    model = full_gehgn()
    poses = extract_pure_poses(grasp_rows[:1])
    poses[0, 12:15] = [0, 0, 0.7963]
    obs = rgbd_frame(camera="kinect")
    with torch.no_grad():
        model.train().forward_frame(poses, obs)
        model.eval().forward_frame(poses, obs)
    torch.testing.assert_close(captured_geometry[0][3][0, :, 5], torch.full((4,), 0.7963))
    torch.testing.assert_close(captured_geometry[1][3][0, :, 5], torch.full((4,), 0.4381))


@pytest.mark.parametrize("z", [[0.01, 0.02, 0.8], [np.nan, 0.14, 0.55], []])
def test_center_t_norm_handles_invalid_or_empty_frame_median(z):
    poses = np.zeros((len(z), 15), dtype=np.float32)
    poses[:, 14] = z
    norms = gehgn._compute_centered_t_norm(
        poses, "kinect", anchor_override=None, device=torch.device("cpu")
    )
    assert norms.shape == (len(z),)
    finite = np.isfinite(z)
    expected = torch.tensor(np.clip(np.asarray(z)[finite], 0.25, 0.65), dtype=torch.float32)
    torch.testing.assert_close(norms[torch.from_numpy(finite)], expected)


@pytest.mark.parametrize("device", DEVICES)
def test_center_t_norm_is_invariant_to_chunking_and_frame_batching(
    device, full_gehgn, grasp_rows, rgbd_frame
):
    model = full_gehgn(device).eval()
    poses = extract_pure_poses(grasp_rows)
    poses[0, 14], poses[-1, 14] = 0.24, 0.83
    farther = poses[1:4].copy()
    farther[:, 12:15] += [0, 0, 0.35]
    first = rgbd_frame()
    second = rgbd_frame(frame_id=2, camera="kinect")
    frame_inputs = [(poses, first), (poses[:0], first), (farther, second)]
    with torch.no_grad():
        model.batch_size = 32
        expected = [
            model.forward_frame(p, obs, score_only=True)["score"] for p, obs in frame_inputs
        ]
        for size in (1, 2, 4):
            model.batch_size = size
            assert model._effective_batch_size() == size
            individual = model.forward_frame(poses, first, score_only=True)["score"]
            torch.testing.assert_close(individual, expected[0], rtol=0, atol=5e-6)
            batched = model.forward_frames(frame_inputs, score_only=True)
            for out, want in zip(batched, expected, strict=True):
                torch.testing.assert_close(out["score"], want, rtol=0, atol=5e-6)


@pytest.mark.parametrize(
    "name",
    ["gehgn_base", "gehgn_geo", "gehgn_cadfree", "gehgn_wo_equiv", "gehgn_l1_k8", "gehgn_sam3d"],
)
def test_removed_gehgn_variants_cannot_be_built(name):
    with pytest.raises(KeyError, match=f"Unknown scorer {name!r}"):
        build_scorer(name, device="cpu")


@pytest.mark.parametrize(
    ("flag", "value", "error"),
    [
        ("variant", "base", "Unsupported.*variant"),
        ("sam3d_cache_dir", "teacher-cache", "Unsupported.*sam3d_cache_dir"),
        ("privileged_mode", "sam3d_latent", "privileged_mode.*sam3d_latent"),
        ("raw", True, "Unsupported.*raw"),
        ("t_norm_mode", "raw", "Unsupported.*t_norm_mode"),
        ("t_norm_mode", "center", "Unsupported.*t_norm_mode"),
        ("c2_augment", True, "requires external synchronized c2_augment"),
    ],
    ids=["ablation", "sam-cache", "sam-mode", "raw", "norm-raw", "norm-center", "internal-c2"],
)
def test_removed_gehgn_flags_are_rejected(full_gehgn, flag, value, error):
    with pytest.raises(ValueError, match=error):
        full_gehgn(**{flag: value})


@pytest.mark.parametrize("scene_id", [-1, 100, 189])
def test_amodal_distillation_rejects_non_training_scenes_before_io(tmp_path, scene_id):
    distill = AmodalCadDistillation(cache_dir=tmp_path)
    empty = torch.empty(0)
    targets = build_supervision_targets(empty, empty.bool(), empty.bool())
    output = {"score": empty}
    sample = SimpleNamespace(scene_id=scene_id)
    err = rf"Train/test isolation violation.*scene_id={scene_id}"
    with pytest.raises(ValueError, match=err):
        distill(output, sample=sample, primary_targets=targets)
    with pytest.raises(ValueError, match=err):
        distill.forward_batch(
            [output, output],
            samples=[SimpleNamespace(scene_id=0), sample],
            primary_targets_list=[targets, targets],
        )
    with pytest.raises(ValueError, match=err):
        distill.cache.load_scene("realsense", scene_id)


def _save_amodal_cache(cache, obs, object_id):
    visible = obs.scene_points(workspace_margin=0.0)
    complete = np.concatenate((visible, visible + np.array([0, 0, 0.01], dtype=np.float32)))
    atomic_savez(
        cache.scene_path(obs.camera, obs.scene_id),
        version=np.array(1),
        scene_id=np.array(obs.scene_id),
        camera=np.array(obs.camera),
        source=np.array("train_mesh_oracle"),
        xyz=complete,
        centroids=complete.mean(axis=0, keepdims=True),
        object_ids=np.array([object_id]),
        camera_to_scene=np.eye(4, dtype=np.float32)[None],
    )


@CUDA_REQUIRED
def test_cuda_gehgn_packed_cad_distillation_matches_reference_forward_and_backward(
    cuda_gehgn_pair, tmp_path, rgbd_frame, grasp_rows
):
    fused, reference = cuda_gehgn_pair(
        train_center_t_norm=True, batch_size=5, amodal_cache_dir=tmp_path / "amodal"
    )
    fused_teacher = fused.build_privileged_objective()
    reference_teacher = reference.build_privileged_objective()
    reference_teacher.load_state_dict(fused_teacher.state_dict())
    fused_teacher.teacher_batch_size = reference_teacher.teacher_batch_size = 5

    device = fused.device
    criterion = ScorerCriterion(CriterionConfig(loss_type="bce"))
    frame_inputs, samples, labels = [], [], []
    for scene_id, camera, depth_shift, count in (
        (0, "realsense", 0, 4),
        (1, "realsense", 0, 0),
        (2, "kinect", 21, 3),
    ):
        obs = rgbd_frame(scene_id=scene_id, camera=camera, depth_shift=depth_shift)
        poses = extract_pure_poses(grasp_rows[:count]).copy()
        if count:
            _save_amodal_cache(fused_teacher.cache, obs, object_id=4)
            poses[:, 14] += depth_shift / 1000
        frame_inputs.append((poses, obs))
        samples.append(
            SimpleNamespace(scene_id=obs.scene_id, camera=obs.camera, frame_id=0, poses_15d=poses)
        )
        mu = torch.tensor([0.2, 0.8, -1.0, 0.6], device=device)[:count]
        collision, empty = mu < 0, torch.zeros_like(mu, dtype=torch.bool)
        labels.append(
            FrameLabels(
                mu_min=mu,
                collision=collision,
                empty=empty,
                object_id=torch.tensor([4, 4, -1, 4], device=device)[:count],
                detector_id=torch.tensor([0, 0, 1, 1], device=device)[:count],
                primary_targets=build_supervision_targets(mu, collision, empty),
            )
        )

    def forward_backward(student, teacher):
        chunk_sizes = []

        def record_chunk(_module, args):
            chunk_sizes.append(len(args[0]))

        outputs = student.forward_frames(frame_inputs)
        student_losses = [
            criterion.compute_frame(output, frame_labels)["loss"]
            for output, frame_labels in zip(outputs, labels, strict=True)
        ]
        with teacher.teacher.register_forward_pre_hook(record_chunk):
            distillation_losses = teacher.forward_batch(
                outputs,
                samples=samples,
                primary_targets_list=[frame.primary_targets for frame in labels],
                object_ids=[frame.object_id for frame in labels],
                detector_ids=[frame.detector_id for frame in labels],
            )
        total = sum(student_losses) + sum(loss["loss"] for loss in distillation_losses)
        total.backward()
        return outputs, student_losses, distillation_losses, chunk_sizes

    *expected, reference_chunks = forward_backward(reference, reference_teacher)
    *actual, fused_chunks = forward_backward(fused, fused_teacher)
    assert reference_chunks == [4, 3] and fused_chunks == [5, 2]
    outputs, student_losses, distillation_losses = actual
    assert [len(output["score"]) for output in outputs] == [4, 0, 3]
    assert student_losses[1].item() == distillation_losses[1]["loss"].item() == 0
    for index in (0, 2):
        assert student_losses[index].item() > 0
        assert distillation_losses[index]["loss"].item() > 0

    # Triton tl.dot uses TF32 tensor-core accumulation on Ampere+/Blackwell GPUs (~5e-4).
    tolerance = {"atol": 2e-3, "rtol": 1e-2}
    torch.testing.assert_close(actual, expected, **tolerance)
    _assert_gehgn_gradients_close(
        fused,
        reference,
        active=("encoder.point_encoder.0.weight", "heads.score_head.weight"),
        **tolerance,
    )
    _assert_gehgn_gradients_close(
        fused_teacher,
        reference_teacher,
        active=(
            "teacher.point_encoder.0.weight",
            "teacher_score.weight",
            "jaw_proj.weight",
            "physical.weight",
        ),
        **tolerance,
    )


@pytest.mark.parametrize("scene_id", [0, 99])
def test_amodal_cad_runs_one_finite_student_and_teacher_update(
    tmp_path, scene_id, full_gehgn, grasp_rows, rgbd_frame
):
    student = full_gehgn(amodal_cache_dir=tmp_path / "amodal").train()
    student_keys = set(student.state_dict())
    teacher = student.build_privileged_objective()
    assert isinstance(teacher, AmodalCadDistillation)
    assert set(student.state_dict()) == student_keys
    assert set(student.parameters()).isdisjoint(teacher.parameters())

    obs = rgbd_frame(scene_id=scene_id)
    _save_amodal_cache(teacher.cache, obs, object_id=4)
    poses = extract_pure_poses(grasp_rows)
    sample = SimpleNamespace(
        scene_id=scene_id,
        frame_id=0,
        camera=obs.camera,
        poses_15d=poses,
    )
    mu = torch.tensor([0.2, 0.4, -1.0, 0.6, 0.4, 0.8])
    targets = build_supervision_targets(mu, mu == 0.8, torch.zeros_like(mu, dtype=torch.bool))
    tracked = [
        student.heads.score_head.weight,
        student.encoder.point_encoder[0].weight,
        teacher.teacher_score.weight,
        teacher.jaw_proj.weight,
        teacher.physical.weight,
    ]
    before = [p.detach().clone() for p in tracked]
    optimizer = torch.optim.SGD([*student.parameters(), *teacher.parameters()], lr=0.01)
    losses = teacher(
        student.forward_frame(poses, obs),
        sample=sample,
        primary_targets=targets,
        object_id=torch.full((len(poses),), 4),
        detector_id=torch.tensor([0, 0, 0, 0, 1, 1]),
    )
    assert set(losses) == {
        "loss",
        "amodal_teacher",
        "amodal_jaw",
        "amodal_soft_score",
        "amodal_phys",
    }
    assert all(torch.isfinite(value) and value > 0 for value in losses.values())
    losses["loss"].backward()
    for param in tracked:
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert torch.count_nonzero(param.grad)
    optimizer.step()
    for param, previous in zip(tracked, before, strict=True):
        assert torch.isfinite(param).all() and not torch.equal(param, previous)


def _write_graspnet_cad_scene(paths, *, scene_id=0):
    import trimesh
    from scipy.io import savemat

    cam_dir = paths.graspnet_root / "scenes" / f"scene_{scene_id:04d}" / "realsense"
    (cam_dir / "meta").mkdir(parents=True)
    np.save(cam_dir / "camera_poses.npy", np.eye(4, dtype=np.float32)[None])
    pose = np.zeros((3, 4, 1), dtype=np.float32)
    pose[:, :3, 0] = np.eye(3, dtype=np.float32)
    pose[:, 3, 0] = np.array([0.0, 0.0, 0.45], dtype=np.float32)
    savemat(cam_dir / "meta" / "0000.mat", {"poses": pose, "cls_indexes": np.array([[1]])})

    model_dir = paths.graspnet_root / "models" / "000"
    model_dir.mkdir(parents=True)
    trimesh.creation.box(extents=(0.04, 0.04, 0.04)).export(model_dir / "nontextured.ply")
    return cam_dir


def test_amodal_oracle_autobuilds_from_graspnet_models(asset_paths, full_gehgn):
    from genre.engine._trainer_setup import _check_privileged_cad_assets

    paths = asset_paths
    _write_graspnet_cad_scene(paths)

    student = full_gehgn().train()
    teacher = student.build_privileged_objective(paths=paths)
    assert isinstance(teacher, AmodalCadDistillation)
    assert not teacher.cache.scene_path("realsense", 0).exists()

    _check_privileged_cad_assets(teacher, paths, "realsense", [0])
    built = teacher.cache.scene_path("realsense", 0)
    assert built.is_file() and built.stat().st_size > 0
    xyz, centers, obj_ids, regs = teacher.cache.load_scene("realsense", 0)
    assert len(xyz) > 0 and centers.shape == (1, 3) and list(obj_ids) == [0] and len(regs) == 1
    assert teacher.cache.ensure_scenes("realsense", [0]) == 0
    with pytest.raises(ValueError, match="Train/test isolation violation"):
        teacher.cache.ensure_scenes("realsense", [100])


def _write_gc6d_cad_scene(paths, *, distance_mm=450):
    import trimesh

    sdir = paths.graspclutter6d_root / "scenes" / "000005"
    (sdir / "depth").mkdir(parents=True)
    (sdir / "label").mkdir(parents=True)
    cam_data = {}
    eye_r = np.eye(3).ravel().tolist()
    depth_arr = np.full((4, 4), distance_mm, dtype=np.uint16)
    lbl_arr = np.zeros((4, 4), dtype=np.uint8)
    lbl_arr[1:3, 1:3] = 1
    for fid in range(13):
        img_id = fid * 4 + 1
        Image.fromarray(depth_arr).save(sdir / "depth" / f"{img_id:06d}.png")
        Image.fromarray(lbl_arr).save(sdir / "label" / f"{img_id:06d}.png")
        cam_data[str(img_id)] = {
            "cam_R_w2c": eye_r,
            "cam_t_w2c": [0.0, 0.0, float(fid * 10)],
            "cam_K": [4.0, 0.0, 2.0, 0.0, 4.0, 2.0, 0.0, 0.0, 1.0],
            "depth_scale": 1.0,
        }
    (sdir / "scene_camera.json").write_text(json.dumps(cam_data), encoding="utf-8")
    gt_data = {
        "1": [
            {"obj_id": 1, "cam_R_m2c": eye_r, "cam_t_m2c": [0.0, 0.0, distance_mm]},
            {"obj_id": 1, "cam_R_m2c": eye_r, "cam_t_m2c": [60.0, 0.0, distance_mm]},
        ]
    }
    (sdir / "scene_gt.json").write_text(json.dumps(gt_data), encoding="utf-8")

    models_dir = paths.graspclutter6d_root / "models_m"
    models_dir.mkdir(parents=True)
    trimesh.creation.box(extents=(0.04, 0.04, 0.04)).export(models_dir / "obj_000001.ply")


@pytest.fixture
def stale_gc6d_cache(tmp_path, asset_paths):
    cache = AmodalOracleCache(
        tmp_path / "amodal", dataset="graspclutter6d", dataset_root=asset_paths.graspclutter6d_root
    )
    path = cache.scene_path("d415", 5)
    atomic_savez(
        path,
        version=np.array(1),
        source=np.array("train_mesh_oracle"),
        scene_id=np.array(5),
        camera=np.array("d415"),
        signature=np.array(json.dumps([1, "train_mesh_oracle", []])),
        xyz=np.array([[0.0, 0.0, 0.45]], dtype=np.float32),
        centroids=np.array([[0.0, 0.0, 0.45]], dtype=np.float32),
        object_ids=np.array([1]),
        camera_to_scene=np.repeat(np.eye(4, dtype=np.float32)[None], 13, axis=0),
    )
    return cache, path


@pytest.mark.parametrize("entrypoint", ["ensure_scenes", "_require_path"])
def test_gc6d_rebuilds_legacy_amodal_archive_from_cad(stale_gc6d_cache, asset_paths, entrypoint):
    cache, path = stale_gc6d_cache
    _write_gc6d_cad_scene(asset_paths)

    if entrypoint == "ensure_scenes":
        assert cache.ensure_scenes("d415", [5]) == 1
    else:
        assert cache._require_path("d415", 5)[:3] == ("d415", 5, path)

    # Check the archive before calling any reader that could also rebuild it.
    with np.load(path, allow_pickle=False) as rebuilt:
        assert json.loads(rebuilt["signature"].item())[2] == "graspclutter6d_c2w_v3"
        np.testing.assert_array_equal(rebuilt["object_ids"], [0, 1])
        np.testing.assert_allclose(rebuilt["centroids"], [[0, 0, 0.45], [0.06, 0, 0.45]])
    assert cache.ensure_scenes("d415", [5]) == 0


def test_gc6d_rejects_legacy_amodal_archive_without_cad(stale_gc6d_cache):
    cache, path = stale_gc6d_cache
    original = path.read_bytes()

    with pytest.raises(ValueError, match=r"stale or incompatible.*scene_0005.*no CAD assets"):
        cache.ensure_scenes("d415", [5])
    with pytest.raises(ValueError, match=r"Stale or incompatible.*scene_0005.*rebuild"):
        cache.load_scene("d415", 5)

    assert path.read_bytes() == original


def test_gc6d_amodal_oracle_and_gehgn_training(asset_paths, full_gehgn, tmp_path):
    from genre.core.types import save_label_shard, save_scene_shard

    with pytest.raises(ValueError, match="Train/test isolation violation"):
        assert_train_scene_only(2, dataset="graspclutter6d")

    paths = asset_paths
    _write_gc6d_cad_scene(paths)

    grasps = np.zeros((4, 17), dtype=np.float32)
    grasps[:, 0] = 0.5
    grasps[:, 1] = 0.06
    grasps[:, 2] = 0.02
    grasps[:, 3] = 0.02
    grasps[:, 4:13] = np.eye(3, dtype=np.float32).ravel()
    grasps[:, 13:16] = np.array(
        [[0.0, 0.0, 0.45], [0.06, 0.0, 0.45], [0.01, 0.0, 0.45], [0.05, 0.0, 0.45]],
        dtype=np.float32,
    )
    grasps[:, 16] = -1.0
    frames = [grasps.copy() for _ in range(13)]
    cand_path = (
        paths.dataset_candidates_dir("graspclutter6d") / "gn" / "d415" / "train" / "scene_0005.npz"
    )
    save_scene_shard(cand_path, SceneShard.from_frames(frames))
    lbl_path = (
        paths.dataset_labels_dir("graspclutter6d") / "gn" / "d415" / "train" / "scene_0005.npz"
    )
    save_label_shard(
        lbl_path,
        LabelShard(
            mu_min=np.tile(np.array([0.2, 0.8, 0.0, 0.4], dtype=np.float32), 13),
            collision=np.tile(np.array([False, False, True, False]), 13),
            empty=np.tile(np.array([False, False, False, False]), 13),
            object_id=np.tile(np.array([0, 1, 0, 1], dtype=np.int8), 13),
            mu_exact=np.tile(np.array([0.18, 0.75, 0.0, 0.36], dtype=np.float32), 13),
        ),
    )

    student = full_gehgn().train()
    before = [p.detach().clone() for p in student.parameters() if p.requires_grad]
    cfg = TrainConfig(
        train_detectors=["gn"],
        dataset="graspclutter6d",
        camera="d415",
        train_scenes=[5],
        epochs=1,
        frames_per_step=1,
        candidates_per_frame=4,
        max_steps_per_epoch=1,
        num_workers=0,
        amp="off",
        seed=42,
    )
    trainer = ScorerTrainer(student, cfg, tmp_path / "ckpt", paths=paths)
    history = trainer.fit()

    built = paths.assets_root / "teachers" / "amodal_oracle_gc6d" / "d415" / "scene_0005.npz"
    assert built.is_file() and built.stat().st_size > 0
    assert isinstance(trainer.priv_objective, AmodalCadDistillation)
    xyz, centers, obj_ids, regs = trainer.priv_objective.cache.load_scene("d415", 5)
    assert len(xyz) > 0 and centers.shape == (2, 3) and list(obj_ids) == [0, 1] and len(regs) == 13
    assert len(history) == 1 and math.isfinite(history[0]["train_loss"])
    after = [p.detach() for p in student.parameters() if p.requires_grad]
    assert any(not torch.equal(a, b) for a, b in zip(after, before, strict=True))


@pytest.mark.parametrize(
    ("source_count", "override", "enabled"),
    [
        pytest.param(1, None, False, id="single-default"),
        pytest.param(2, None, True, id="mixed-default"),
        pytest.param(1, True, True, id="single-enabled"),
        pytest.param(2, False, False, id="mixed-disabled"),
    ],
)
def test_trainer_sets_student_and_teacher_training_centering(
    source_count, override, enabled, compact_gehgn, asset_paths, tmp_path
):
    student = compact_gehgn()
    cfg = TrainConfig(
        train_detectors=[],
        train_sources=list(MIXED_CAD_SOURCES[:source_count]),
        train_center_t_norm=override,
    )
    trainer = ScorerTrainer(student, cfg, tmp_path / "center_policy", paths=asset_paths)
    assert student.train_center_t_norm is enabled
    assert isinstance(trainer.priv_objective, AmodalCadDistillation)
    assert trainer.priv_objective.center_t_norm is enabled


@pytest.mark.parametrize(
    "anchor_override", [None, 0.5], ids=["per-camera-anchors", "custom-anchor"]
)
def test_training_norm_matches_exactly_between_student_and_teacher_single_and_batched(
    compact_gehgn, tmp_path, rgbd_frame, grasp_rows, anchor_override
):
    student = compact_gehgn(
        train_center_t_norm=True,
        camera_distance_anchor=anchor_override,
        batch_size=3,
        amodal_cache_dir=tmp_path / "amodal",
    ).train()
    teacher = student.build_privileged_objective()
    assert isinstance(teacher, AmodalCadDistillation)
    teacher.teacher_batch_size = 3
    frame_inputs, samples, targets = [], [], []
    for obs, depths in (
        (rgbd_frame(scene_id=0), [0.15, 0.37, 0.43, 0.80]),
        (rgbd_frame(scene_id=1, camera="kinect", depth_shift=210), [0.58, 0.63, 0.70]),
    ):
        _save_amodal_cache(teacher.cache, obs, object_id=4)
        poses = extract_pure_poses(grasp_rows[: len(depths)])
        poses[:, 12:14] = 0.0
        poses[:, 14] = depths
        frame_inputs.append((poses, obs))
        samples.append(
            SimpleNamespace(
                dataset=obs.dataset,
                camera=obs.camera,
                scene_id=obs.scene_id,
                frame_id=0,
                poses_15d=poses,
                object_id=np.full(len(poses), 4),
            )
        )
        flags = torch.zeros(len(poses), dtype=torch.bool)
        targets.append(
            build_supervision_targets(torch.linspace(0.2, 0.8, len(poses)), flags, flags)
        )

    def capture(chunks):
        def hook(_module, _args, kwargs):
            norm = kwargs["translation_norm_override"]
            assert norm is not None
            chunks.append(norm.detach().clone())

        return hook

    student_chunks, teacher_chunks = [], []
    with (
        student.encoder.register_forward_pre_hook(capture(student_chunks), with_kwargs=True),
        teacher.teacher.register_forward_pre_hook(capture(teacher_chunks), with_kwargs=True),
        torch.no_grad(),
    ):
        single_outputs = [student.forward_frame(poses, obs) for poses, obs in frame_inputs]
        single_losses = [
            teacher(out, sample=sample, primary_targets=target)["loss"]
            for out, sample, target in zip(single_outputs, samples, targets, strict=True)
        ]
        single_student = torch.cat(student_chunks)
        single_teacher = torch.cat(teacher_chunks)
        student_chunks.clear()
        teacher_chunks.clear()

        batch_outputs = student.forward_frames(frame_inputs)
        batch_losses = teacher.forward_batch(
            batch_outputs, samples=samples, primary_targets_list=targets
        )
        # The middle packed chunk straddles the two frames.
        assert [len(chunk) for chunk in teacher_chunks] == [3, 3, 1]

    expected = (
        [0.25, 0.3855, 0.4455, 0.65, 0.3881, 0.4381, 0.5081]
        if anchor_override is None
        else [0.25, 0.47, 0.53, 0.65, 0.45, 0.50, 0.57]
    )
    torch.testing.assert_close(single_student, torch.tensor(expected), rtol=0, atol=1e-7)
    for actual in (single_teacher, torch.cat(student_chunks), torch.cat(teacher_chunks)):
        torch.testing.assert_close(actual, single_student, rtol=0, atol=0)
    for single_loss, batched in zip(single_losses, batch_losses, strict=True):
        assert torch.isfinite(single_loss)
        torch.testing.assert_close(batched["loss"], single_loss, atol=1e-6, rtol=1e-6)


@pytest.fixture
def mixed_cad_assets(asset_paths, grasp_rows, monkeypatch):
    # Keep the real adapters and preflight, with one training frame per source.
    monkeypatch.setattr(graspnet1b, "_NUM_GRASPNET_FRAMES", 1)
    for backend in (graspnet1b.GraspNet1BBackend, graspclutter6d.GraspClutter6DBackend):
        monkeypatch.setattr(backend, "spec", replace(backend.spec, frames_per_scene=1))
    monkeypatch.delenv("GENRE_TEACHERS_DIR", raising=False)

    cam_dir = _write_graspnet_cad_scene(asset_paths, scene_id=5)
    for folder, pixels in (
        ("depth", np.full((8, 8), 450, dtype=np.uint16)),
        ("label", np.ones((8, 8), dtype=np.uint8)),
    ):
        (cam_dir / folder).mkdir()
        Image.fromarray(pixels).save(cam_dir / folder / "0000.png")
    np.save(cam_dir / "camK.npy", [[70.0, 0, 3.5], [0, 70.0, 3.5], [0, 0, 1]])
    np.save(cam_dir / "cam0_wrt_table.npy", np.eye(4))
    _write_gc6d_cad_scene(asset_paths, distance_mm=620)

    label = LabelShard(
        [0.2, 0.4, -1.0, 0.8],
        [False, False, True, False],
        [False] * 4,
        [0] * 4,
        mu_exact=[0.18, 0.39, -1.0, 0.75],
    )
    for src, depth in zip(MIXED_CAD_SOURCES, (0.45, 0.62), strict=True):
        rows = grasp_rows[:4].copy()
        rows[:, 15] += depth - 0.415
        (detector,) = src.detectors
        store = ShardStore(asset_paths, dataset=src.dataset)
        store.save_scene(detector, src.camera, "train", 5, SceneShard.from_frames([rows]))
        store.save_labels(detector, src.camera, 5, label)
    return asset_paths


def test_mixed_gehgn_fit_batches_both_sources_and_autobuilds_isolated_cad_caches(
    mixed_cad_assets, compact_gehgn, tmp_path, monkeypatch
):
    student = compact_gehgn()
    cfg = TrainConfig(
        train_detectors=[],
        train_sources=list(MIXED_CAD_SOURCES),
        epochs=1,
        frames_per_step=2,
        candidates_per_frame=4,
        preload_shards="on",
        num_workers=0,
        c2_augment=False,
        amp="off",
    )
    output = tmp_path / "mixed_gehgn"
    trainer = ScorerTrainer(student, cfg, output, paths=mixed_cad_assets)
    teacher = trainer.priv_objective
    assert isinstance(teacher, AmodalCadDistillation)
    assert student.train_center_t_norm and teacher.center_t_norm
    assert set(teacher.caches) == {"graspnet1b", "graspclutter6d"}
    for cache in teacher.caches.values():
        assert not cache.root.exists()
    student_forward = Mock(wraps=student.forward_frames)
    teacher_forward = Mock(wraps=teacher.forward_batch)
    monkeypatch.setattr(student, "forward_frames", student_forward)
    monkeypatch.setattr(teacher, "forward_batch", teacher_forward)
    tracked = [student.heads.score_head.weight, teacher.teacher_score.weight]
    initial = [param.detach().clone() for param in tracked]

    (record,) = trainer.fit()

    student_forward.assert_called_once()
    teacher_forward.assert_called_once()
    student_sources = [(obs.dataset, obs.camera) for _, obs in student_forward.call_args.args[0]]
    teacher_sources = [(s.dataset, s.camera) for s in teacher_forward.call_args.kwargs["samples"]]
    assert student_sources == teacher_sources
    assert sorted(teacher_sources) == [("graspclutter6d", "d415"), ("graspnet1b", "realsense")]
    assert (record["steps"], record["candidates"]) == (1, 8)
    assert 0 < record["train_loss"] < math.inf
    for param, before in zip(tracked, initial, strict=True):
        assert trainer.optimizer.state[param]["step"].item() == 1
        assert torch.isfinite(param).all() and not torch.equal(param, before)
    assert (output / "final.pt").is_file()

    teachers_root = mixed_cad_assets.assets_root / "teachers"
    for dataset, camera, subdir, centroids, reg_count, held_out in (
        ("graspnet1b", "realsense", "amodal_oracle", [[0, 0, 0.45]], 1, 100),
        ("graspclutter6d", "d415", "amodal_oracle_gc6d", [[0, 0, 0.62], [0.06, 0, 0.62]], 13, 2),
    ):
        cache = teacher.caches[dataset]
        scene_path = teachers_root / subdir / camera / "scene_0005.npz"
        assert cache.scene_path(camera, 5) == scene_path and scene_path.is_file()
        xyz, centers, object_ids, registrations = cache.load_scene(camera, 5)
        assert len(xyz) > 0 and np.isfinite(xyz).all()
        np.testing.assert_allclose(centers, centroids, atol=1e-7)
        np.testing.assert_array_equal(object_ids, np.arange(len(centroids)))
        assert registrations.shape == (reg_count, 4, 4)
        assert assert_train_scene_only(5, dataset=dataset) == 5
        with pytest.raises(
            ValueError, match=rf"Train/test isolation violation.*scene_id={held_out}"
        ):
            assert_train_scene_only(held_out, dataset=dataset)
        with pytest.raises(ValueError, match="Train/test isolation violation"):
            cache.ensure_scenes(camera, [held_out])


def test_registered_third_dataset_extends_sources_scene_guard_and_amodal_objective(
    asset_paths, compact_gehgn, monkeypatch
):
    name = "synthetic3d"
    assert name not in DATASET_REGISTRY and name not in AMODAL_ADAPTERS
    monkeypatch.delenv("GENRE_TEACHERS_DIR", raising=False)
    monkeypatch.setenv("GENRE_ASSETS_ROOT", str(asset_paths.assets_root))
    train_scene, held_out = 701, 702
    build_calls = []

    def build_scene(dataset_root, cache_root, camera, scene_id):
        build_calls.append((dataset_root, cache_root, camera, scene_id))
        return atomic_savez(
            cache_root / camera / f"scene_{scene_id:04d}.npz",
            scene_id=np.array(scene_id),
            camera=np.array(camera),
            version=np.array(1),
            source=np.array("train_mesh_oracle"),
            xyz=np.array([[0.1, 0.0, 0.6]]),
            centroids=np.array([[0.1, 0.0, 0.6]]),
            object_ids=np.array([3]),
            camera_to_scene=np.eye(4)[None],
        )

    try:

        @register_dataset(name)
        class Synthetic3D(BaseDatasetBackend):
            spec = DatasetSpec(name, "Synthetic 3D", ("zivid",), ("train", "test"), 1, True)

            def scene_ids(self, split="test"):
                return {"train": [train_scene], "test": [held_out]}[split]

            def load_frame_observation(self, *args, **kwargs):
                raise NotImplementedError

            def check_assets(self, *args, **kwargs):
                raise NotImplementedError

            def evaluate_scores(self, *args, **kwargs):
                raise NotImplementedError

        register_amodal_adapter(
            AmodalDatasetAdapter(
                dataset=name,
                cache_subdir="synthetic_teacher",
                build_scene=build_scene,
                has_cad_assets=lambda root: (root / "meshes").is_dir(),
                cad_hint="<synthetic3d_root>/meshes/",
            )
        )
        raw_root = asset_paths.dataset_root(name)
        assert raw_root == asset_paths.assets_root / name
        (raw_root / "meshes").mkdir(parents=True)
        (source,) = parse_train_sources("synthetic3d:zivid")
        assert (source.dataset, source.camera, source.weight) == (name, "zivid", 1.0)
        assert assert_train_scene_only(train_scene, dataset=name) == train_scene
        with pytest.raises(
            ValueError, match=rf"Train/test isolation violation.*scene_id={held_out}"
        ):
            assert_train_scene_only(held_out, dataset=name)

        teacher = compact_gehgn().build_privileged_objective(
            paths=asset_paths, datasets=("graspnet1b", name)
        )
        assert isinstance(teacher, AmodalCadDistillation)
        assert teacher.cache is teacher.caches["graspnet1b"]
        cache = teacher.caches[name]
        root = asset_paths.assets_root / "teachers/synthetic_teacher"
        assert cache.root == root
        assert cache.ensure_scenes("zivid", [train_scene]) == 1
        with pytest.raises(ValueError, match="Train/test isolation violation"):
            cache.ensure_scenes("zivid", [held_out])
        with pytest.raises(ValueError, match="Train/test isolation violation"):
            build_amodal_oracle_scene(raw_root, root, "zivid", held_out, dataset=name)
        assert build_calls == [(raw_root, root, "zivid", train_scene)]
        xyz, _, object_ids, _ = cache.load_scene("zivid", train_scene)
        np.testing.assert_allclose(xyz, [[0.1, 0.0, 0.6]])
        np.testing.assert_array_equal(object_ids, [3])
    finally:
        AMODAL_ADAPTERS.pop(name, None)
        DATASET_REGISTRY.pop(name, None)


def test_gc6d_amodal_oracle_transforms_duplicate_cad_instances_into_each_view(tmp_path):
    import trimesh

    gc6d_root = tmp_path / "gc6d"
    models_dir = gc6d_root / "models_m"
    scene_dir = gc6d_root / "scenes" / "000005"
    models_dir.mkdir(parents=True)
    scene_dir.mkdir(parents=True)
    trimesh.creation.box(extents=(0.02, 0.02, 0.02)).export(models_dir / "obj_000001.ply")

    c2w_0 = np.eye(4, dtype=np.float64)
    c2w_0[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    c2w_0[:3, 3] = [0.04, 0.02, 0.03]
    c2w_1 = np.eye(4, dtype=np.float64)
    c2w_1[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    c2w_1[:3, 3] = [0.10, 0.20, 0.45]
    cam_data = {}
    for fid in range(13):
        mat = c2w_1 if fid == 1 else c2w_0
        cam_data[str(fid * 4 + 1)] = {
            "cam_R_w2c": mat[:3, :3].ravel().tolist(),
            "cam_t_w2c": (mat[:3, 3] * 1000.0).tolist(),
        }
    gt_data = {
        "1": [
            {
                "obj_id": 1,
                "cam_R_m2c": np.eye(3).ravel().tolist(),
                "cam_t_m2c": center_mm,
            }
            for center_mm in ([100, 0, 500], [160, -30, 520])
        ]
    }
    (scene_dir / "scene_camera.json").write_text(json.dumps(cam_data), encoding="utf-8")
    (scene_dir / "scene_gt.json").write_text(json.dumps(gt_data), encoding="utf-8")

    cache_root = tmp_path / "cache"
    build_amodal_oracle_scene(gc6d_root, cache_root, "d415", 5, dataset="graspclutter6d")
    cache = AmodalOracleCache(cache_root, dataset="graspclutter6d", dataset_root=gc6d_root)
    _, centers, object_ids, cam_to_scene = cache.load_scene("d415", 5)
    np.testing.assert_array_equal(object_ids, [0, 1])
    np.testing.assert_allclose(centers, [[0.10, 0, 0.50], [0.16, -0.03, 0.52]], atol=1e-7)
    np.testing.assert_array_equal(cam_to_scene[0], np.eye(4))
    expected_s2c_1 = np.linalg.inv(c2w_1) @ c2w_0
    np.testing.assert_allclose(np.linalg.inv(cam_to_scene[1]), expected_s2c_1, atol=1e-6)

    expected_centers_1 = centers @ expected_s2c_1[:3, :3].T + expected_s2c_1[:3, 3]
    poses = np.zeros((2, 15), dtype=np.float32)
    poses[:, :3] = [0.05, 0.02, 0.06]
    poses[:, 3:12] = np.eye(3, dtype=np.float32).ravel()
    # closing center = translation + 0.5 * depth * R[:, 0]
    poses[:, 12:15] = expected_centers_1 - np.array([0.03, 0.0, 0.0])
    sample = SimpleNamespace(
        dataset="graspclutter6d",
        camera="d415",
        scene_id=5,
        frame_id=1,
        poses_15d=poses,
    )
    out = cache.load_frame(
        sample,
        np.array([0, 1]),
        device="cpu",
        crop_cfg={
            "gripper_depth": 0.06,
            "gripper_height": 0.03,
            "bound_size": 0.03,
            "max_inner": 32,
            "max_outer": 32,
            "voxel_size": 0.005,
        },
        use_gpu_cache=False,
    )
    assert out["com_valid"].tolist() == [True, True]
    torch.testing.assert_close(out["com_lever_arm"], torch.zeros(2), atol=1e-6, rtol=0)
