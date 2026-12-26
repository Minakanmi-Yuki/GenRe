"""Numerical and call-boundary contracts for the Phase 1 kernels."""

import io
import pickle
import re
import sys
from base64 import b64decode
from importlib import import_module
from pathlib import Path
from unittest.mock import call, create_autospec

import numpy as np
import pytest
import torch

from genre.core.paths import load_paths
from genre.core.registry import get_dataset
from genre.core.types import SceneShard, save_scene_shard
from genre.kernels import gehgn
from genre.kernels.ap_eval import (
    fuse_frame_scores,
    gc6d,
    graspnet,
    precision_curve_from_scores,
    precision_curve_from_sorted_scores,
    rerank_scene_shard,
    winsorized_zscore_1d,
)
from genre.kernels.crops import crop_gripper_boxes_batch, crop_gtg2_dual_boxes_batch
from genre.kernels.geom import estimate_normals_pca_torch, voxel_downsample_torch
from genre.kernels.pointnet2 import PointNetFPBlock, PointNetSABlock, PointNetSAMSGBlock

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def test_winsorized_zscore_preserves_rank_and_bounds_soft_tails():
    scores = np.array([-100.0, -2.0, 0.0, 2.0, 100.0])
    result = winsorized_zscore_1d(scores, min_winsor_count=5, q_lo=0.25, q_hi=0.75)
    edge = 2.0 / np.sqrt(3.2)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[1:4], [-edge, 0.0, edge])
    assert -edge - 1 < result[0] < result[1] < result[3] < result[4] < edge + 1
    np.testing.assert_array_equal(winsorized_zscore_1d(np.ones(60)), np.zeros(60))
    with pytest.raises(ValueError, match="non-finite"):
        winsorized_zscore_1d(np.array([0.0, np.nan]))


def test_fusion_changes_only_scores_and_normalizes_each_frame_independently():
    grasps = np.arange(5 * 17, dtype=np.float32).reshape(5, 17)
    grasps[:, 0] = [10, 20, 1000, 1007, 1014]
    predicted = np.array([2.0, -2.0, 6.0, 7.0, 8.0])
    shard = SceneShard(grasps, np.array([0, 2, 2, 5]))

    np.testing.assert_array_equal(rerank_scene_shard(shard, predicted, alpha=0).grasps, grasps)
    np.testing.assert_array_equal(
        fuse_frame_scores(grasps[:2, 0], predicted[:2], alpha=1.0), [1, -1]
    )
    np.testing.assert_allclose(
        fuse_frame_scores(grasps[:2, 0], predicted[:2]), [0.8, -0.8], atol=1e-6
    )
    fused = rerank_scene_shard(shard, predicted, alpha=0.25)
    z = np.sqrt(1.5)
    np.testing.assert_allclose(fused.grasps[:, 0], [-0.5, 0.5, -z, 0, z])
    np.testing.assert_array_equal(fused.offsets, shard.offsets)
    np.testing.assert_array_equal(fused.grasps[:, 1:], grasps[:, 1:])
    np.testing.assert_array_equal(shard.grasps[:, 0], [10, 20, 1000, 1007, 1014])
    with pytest.raises(ValueError, match="Score count"):
        rerank_scene_shard(shard, predicted[:-1])


def test_precision_curve_respects_confidence_friction_thresholds_and_padding():
    grasps = np.zeros((3, 17), dtype=np.float32)
    grasps[:, 0] = [0.2, 0.9, 0.5]
    friction = np.array([0.4, 0.8, -1.0])
    expected = [
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 1 / 2, 1 / 2, 1 / 2],
        [0, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3],
        [0, 1 / 4, 1 / 4, 1 / 2, 1 / 2, 1 / 2],
    ]
    np.testing.assert_allclose(precision_curve_from_scores(grasps, friction, top_k=4), expected)
    np.testing.assert_allclose(
        precision_curve_from_sorted_scores(friction[[1, 2, 0]], top_k=4), expected
    )


@pytest.fixture
def crop_inputs():
    local = torch.tensor(
        [
            [-0.012, -0.006, 0.005],
            [0.005, 0.009, 0.001],
            [0.03, 0.0, 0.0],
            [0.01, 0.055, 0.0],
            [-0.01, 0.0, 0.03],
            [0.15, 0.0, 0.0],
        ]
    )
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    translation = torch.tensor([0.2, 0.1, 0.6])
    points = local @ rotation.T + translation
    pose = torch.cat((torch.tensor([0.08, 0.04, 0.02]), rotation.flatten(), translation))
    poses = torch.stack((pose, pose.clone()))
    poses[1, 12:] += 1.0
    return points, poses, local


def test_cpu_closing_box_crop_uses_gripper_coordinates(crop_inputs):
    points, poses, local = crop_inputs
    cloud, mask = crop_gripper_boxes_batch(points, poses, num_points=2)
    torch.testing.assert_close(mask, torch.tensor([[True, True], [False, False]]))
    torch.testing.assert_close(cloud[0, cloud[0, :, 0].argsort()], local[:2], atol=1e-7, rtol=0)
    torch.testing.assert_close(cloud[1], torch.zeros_like(cloud[1]))


def test_cpu_dual_box_crop_distinguishes_inner_outer_and_empty(crop_inputs):
    points, poses, local = crop_inputs
    cloud, mask = crop_gtg2_dual_boxes_batch(
        points, poses, pre_voxelized=True, max_inner=2, max_outer=3
    )
    torch.testing.assert_close(mask, torch.tensor([[True] * 5, [True, False, False, False, False]]))
    torch.testing.assert_close(cloud[0, :, 3:], torch.tensor([[1.0, 0.0]] * 2 + [[0.0, 1.0]] * 3))
    order = local[:5, 0].argsort()
    xyz = cloud[0, cloud[0, :, 0].argsort(), :3]
    torch.testing.assert_close(xyz, local[order] + torch.tensor([0.04, 0, 0]), atol=1e-7, rtol=0)
    torch.testing.assert_close(cloud[1], torch.zeros_like(cloud[1]))


@CUDA_REQUIRED
@pytest.mark.parametrize(
    ("crop", "options"),
    [
        pytest.param(crop_gripper_boxes_batch, {"num_points": 2}, id="closing-box"),
        pytest.param(
            crop_gtg2_dual_boxes_batch,
            {"pre_voxelized": True, "max_inner": 2, "max_outer": 3},
            id="dual-box",
        ),
    ],
)
def test_crop_cpu_cuda_parity(crop_inputs, crop, options):
    points, poses, _ = crop_inputs
    cpu_cloud, cpu_mask = crop(points, poses, device="cpu", **options)
    cuda_cloud, cuda_mask = crop(points.cuda(), poses.cuda(), device="cuda", **options)
    torch.testing.assert_close(cuda_mask.cpu(), cpu_mask)
    torch.testing.assert_close(cuda_cloud.cpu(), cpu_cloud, rtol=0, atol=1e-6)


def test_geometry_voxel_centroids_and_viewpoint_oriented_pca_normals():
    cloud = torch.tensor([[-0.125, 0, 0.5], [-0.0625, 0, 0.5], [0.1875, 0, 0.5], [0.21875, 0, 0.5]])
    expected = torch.tensor([[-0.09375, 0, 0.5], [0.203125, 0, 0.5]])
    torch.testing.assert_close(voxel_downsample_torch(cloud, 0.25), expected)

    xy = torch.cartesian_prod(torch.arange(-1.0, 2.0), torch.arange(-1.0, 2.0))
    plane = torch.column_stack((xy, 1.0 + 0.5 * xy[:, 0]))
    queries = torch.tensor([1, 7])
    normal = torch.nn.functional.normalize(torch.tensor([[-0.5, 0.0, 1.0]]), dim=1).expand(2, -1)
    down = estimate_normals_pca_torch(plane, k=9, query_indices=queries)
    up = estimate_normals_pca_torch(
        plane, k=9, viewpoint=torch.tensor([0, 0, 2]), query_indices=queries
    )
    torch.testing.assert_close(down, -normal, atol=1e-6, rtol=0)
    torch.testing.assert_close(up, normal, atol=1e-6, rtol=0)


@torch.no_grad()
def test_pointnet2_abstraction_grouping_and_feature_propagation_forward():
    xyz = torch.tensor([[[0.0, 0, 0], [0.2, 0, 0], [0.5, 0, 0], [1.1, 0, 0]]])
    features = torch.tensor([[[1.0, 2.0, 4.0, 8.0]]])
    sa = PointNetSABlock(npoint=2, radius=0.05, nsample=3, mlp=[1, 1], use_xyz=False, bn=False)
    msg = PointNetSAMSGBlock(
        npoint=2, radii=[0.05, 2.0], nsamples=[3, 4], mlps=[[1, 1], [1, 1]], use_xyz=False, bn=False
    )
    fp = PointNetFPBlock([2, 1], bn=False)
    for mlp in (sa.mlp, *msg.mlps, fp.mlp):
        mlp[0].weight.fill_(1.0)
        mlp[0].bias.zero_()

    sampled, local_features = sa(xyz, features)
    msg_xyz, multi_features = msg(xyz, features)
    torch.testing.assert_close(sampled, xyz[:, [3, 0]])
    torch.testing.assert_close(msg_xyz, sampled)
    torch.testing.assert_close(local_features, torch.tensor([[[8.0, 1.0]]]))
    torch.testing.assert_close(multi_features, torch.tensor([[[8.0, 1.0], [8.0, 8.0]]]))

    query = torch.tensor([[[0.0, 0, 0], [0.55, 0, 0], [1.1, 0, 0]]])
    skip_features = torch.tensor([[[1.0, 2.0, 3.0]]])
    torch.testing.assert_close(
        fp(query, sampled, skip_features, local_features), torch.tensor([[[2.0, 6.5, 11.0]]])
    )


def test_gehgn_kernel_source_has_no_removed_ablation_or_distillation():
    source = Path(gehgn.__file__).read_text(encoding="utf-8")
    assert re.search(r"sam[-_ ]?3d|global_pool", source, flags=re.IGNORECASE) is None


def test_gehgn_cpu_masked_segment_mean_handles_empty_segments():
    nodes = torch.tensor([[1.0, 2.0], [100.0, 200.0], [5.0, 6.0], [3.0, 4.0]])
    weights = torch.tensor([1.0, 0.0, 1.0, 0.0])
    lengths = torch.tensor([3, 0, 1])
    expected = torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.0, 0.0]])
    torch.testing.assert_close(gehgn.fused_segment_masked_mean(nodes, weights, lengths), expected)


@CUDA_REQUIRED
def test_gehgn_cuda_translation_norm_override_changes_only_jaw_slot_five(monkeypatch):
    rotation = torch.tensor(
        [[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], [[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]],
        device="cuda",
    )
    translation = torch.tensor([[0.09, 0.04, 0.55], [-0.11, 0.07, 0.35]], device="cuda")
    dimensions = torch.tensor([[0.08, 0.04, 0.02], [0.07, 0.03, 0.025]], device="cuda")
    poses = torch.cat((dimensions, rotation.reshape(2, 9), translation), dim=1)
    if not gehgn.can_use_gehgn_triton(poses):
        pytest.skip("GE-HGN requires an enabled Triton CUDA backend")
    points = torch.tensor(
        [
            [0.01, -0.02, 0.004, 1, 0],
            [0.02, 0.02, 0.005, 1, 0],
            [0.03, 0.01, -0.005, 1, 0],
            [0.04, -0.01, 0, 1, 0],
            [0.032, 0.05, -0.015, 0, 1],
            [0.05, -0.05, 0.015, 0, 1],
        ],
        device="cuda",
    )
    cloud = points.repeat(2, 1, 1)
    mask = torch.ones(cloud.shape[:2], dtype=torch.bool, device="cuda")
    mask[1, -1] = False
    override = torch.tensor([0.31, 0.62], device="cuda")
    kernel = gehgn._gehgn_pose_jaw_dense_kernel
    views = []

    class CaptureView:
        def __getitem__(self, grid):
            def launch(poses, cloud, mask, origin, view, *args, **kwargs):
                kernel[grid](poses, cloud, mask, origin, view, *args, **kwargs)
                views.append(view)

            return launch

    monkeypatch.setattr(gehgn, "_gehgn_pose_jaw_dense_kernel", CaptureView())
    options = dict(
        knn_k=4,
        use_antipodal=True,
        k_opp=2,
        build_local_edges=True,
        gripper_depth=0.06,
        knn_cutoff=0.12,
        antipodal_cutoff=0.12,
    )
    baseline = gehgn.gehgn_dense_geometry_infer_cuda(cloud, mask, poses, **options)
    modified = gehgn.gehgn_dense_geometry_infer_cuda(
        cloud, mask, poses, translation_norm_override=override, **options
    )

    raw_norm = torch.linalg.vector_norm(translation, dim=1, keepdim=True)
    expected_view = -(rotation.transpose(1, 2) @ translation.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(views[0], expected_view / (raw_norm + 1e-6))
    torch.testing.assert_close(views[1], views[0], atol=0, rtol=0)
    raw_jaw = baseline.pop("jaw")
    torch.testing.assert_close(raw_jaw[..., 5], raw_norm.expand(-1, 4))
    assert torch.all(raw_jaw[..., 5] != override[:, None])
    expected_jaw = raw_jaw.clone()
    expected_jaw[..., 5] = override[:, None]
    torch.testing.assert_close(modified.pop("jaw"), expected_jaw, atol=0, rtol=0)
    assert all(baseline[key] is not None for key in ("point", "edge", "knn_idx"))
    torch.testing.assert_close(modified, baseline, atol=0, rtol=0)


def test_graspnet_backend_calls_evaluator_with_compatible_scored_and_raw_arguments(
    tmp_path, monkeypatch
):
    paths = load_paths(assets_root=tmp_path)
    backend = get_dataset("graspnet1b", paths=paths)
    assert backend.spec.frames_per_scene == graspnet.NUM_FRAMES_PER_SCENE
    evaluator = create_autospec(
        graspnet.evaluate_detector,
        return_value=graspnet.EvalResult("gn", "kinect", [100], {100: 23.5}, 23.5),
    )
    monkeypatch.setattr(graspnet, "evaluate_detector", evaluator)
    args = dict(detector="gn", camera="kn", scenes=[100], workers=2, alphas=[0.3, 0.8])
    scored = backend.evaluate_scores(scores_dir=tmp_path / "scores", **args)
    raw = backend.evaluate_scores(scores_dir=None, **args)
    assert evaluator.call_args_list == [
        call(
            "gn",
            "kinect",
            scenes=[100],
            workers=2,
            scores_dir=tmp_path / "scores",
            alpha=0.3,
            paths=paths,
        ),
        call(
            "gn",
            "kinect",
            scenes=[100],
            workers=2,
            scores_dir=tmp_path / "scores",
            alpha=0.8,
            paths=paths,
        ),
        call("gn", "kinect", scenes=[100], workers=2, scores_dir=None, alpha=0.0, paths=paths),
    ]
    assert set(scored["curves"]) == {"0.3", "0.8"}
    assert raw["curves"]["initial"]["per_scene"] == {"0100": 23.5}


def test_graspnet_evaluator_uses_the_same_sdf_cache_as_preflight(tmp_path, monkeypatch):
    monkeypatch.setenv("GENRE_CANDIDATES_DIR", str(tmp_path / "candidates"))
    monkeypatch.setenv("GENRE_SDF_CACHE_DIR", str(tmp_path / "sdf_cache"))
    paths = load_paths(assets_root=tmp_path, graspnet_root=tmp_path / "graspnet")
    hub_cache = tmp_path / "graspnet1b/sdf_cache"
    hub_cache.mkdir(parents=True)
    assert paths.dataset_sdf_cache_dir("graspnet1b") == hub_cache
    candidate = SceneShard.from_frames([np.empty((0, 17))] * graspnet.NUM_FRAMES_PER_SCENE)
    save_scene_shard(paths.candidate_shard("gn", "rs", "test", 100), candidate)
    ensure_cache = create_autospec(graspnet.ensure_sdf_cache, return_value=hub_cache)
    worker = create_autospec(
        graspnet._eval_scene_worker, return_value=(100, np.zeros(graspnet.SCENE_SHAPE))
    )
    monkeypatch.setattr(graspnet, "ensure_sdf_cache", ensure_cache)
    monkeypatch.setattr(graspnet, "_eval_scene_worker", worker)
    monkeypatch.setattr(graspnet, "_init_worker", lambda: None)
    monkeypatch.setattr(graspnet, "warm_up", lambda **kwargs: None)

    get_dataset("graspnet1b", paths=paths).evaluate_scores(
        detector="gn", camera="rs", scores_dir=None, alphas=[0.0], scenes=[100], workers=1
    )
    ensure_cache.assert_called_once_with(paths.graspnet_root, hub_cache, workers=1)
    assert worker.call_args.args[0][1] == hub_cache


def test_gc6d_backend_calls_evaluator_with_compatible_arguments_and_curves(tmp_path, monkeypatch):
    paths = load_paths(assets_root=tmp_path)
    backend = get_dataset("graspclutter6d", paths=paths)
    assert backend.spec.frames_per_scene == gc6d.GC6D_NUM_VIEWS
    scene_ids = [199, 2, 102]
    curve = {
        scene: np.full((13, 2, 6), value, dtype=np.float32)
        for scene, value in zip(scene_ids, [0.25, 0.5, 0.75], strict=True)
    }
    evaluator = create_autospec(gc6d.evaluate_gc6d_suite, return_value={"scorer@0.8": curve})
    monkeypatch.setattr(gc6d, "evaluate_gc6d_suite", evaluator)
    report = backend.evaluate_scores(
        detector="gn",
        camera="rs",
        scenes=scene_ids,
        scores_dir=tmp_path / "scores",
        alphas=[0.8],
        workers=2,
    )
    evaluator.assert_called_once_with(
        gc6d_root=paths.graspclutter6d_root,
        sdf_cache_dir=paths.dataset_sdf_cache_dir("graspclutter6d"),
        camera="realsense",
        scene_ids=scene_ids,
        cand_dir=tmp_path / "graspclutter6d/candidates/gn/realsense/test",
        scores_root_by_est={"scorer": tmp_path / "scores"},
        alphas=[0.8],
        compute_oracle=False,
        workers=2,
    )
    ap = report["curves"]["scorer@0.8"]
    assert (ap["all"], ap["ap_04"], ap["ap_08"]) == (50.0, 50.0, 50.0)
    assert (ap["table"], ap["bin"], ap["shelf"]) == (25.0, 50.0, 75.0)


def test_gc6d_unpickler_falls_back_to_graspnet_api(monkeypatch):
    import types

    fake_mod = types.ModuleType("graspnetAPI._fake_gc6d_test_mod")

    class DummyPayload:
        pass

    fake_mod.DummyPayload = DummyPayload
    monkeypatch.setitem(sys.modules, "graspnetAPI._fake_gc6d_test_mod", fake_mod)
    monkeypatch.delitem(sys.modules, "graspclutter6dAPI._fake_gc6d_test_mod", raising=False)
    monkeypatch.setattr(sys.modules["graspnetAPI"], "_fake_gc6d_test_mod", fake_mod, raising=False)

    raw = b"cgraspclutter6dAPI._fake_gc6d_test_mod\nDummyPayload\n(tR."
    loaded = gc6d._load_gc6d_pickle(io.BytesIO(raw))
    assert isinstance(loaded, DummyPayload)


@pytest.mark.filterwarnings(
    r"ignore:numpy\.core\.(numeric|multiarray) is deprecated:DeprecationWarning"
)
def test_gc6d_unpickles_numpy2_sdf_arrays_with_only_numpy1_module_paths(monkeypatch):
    # NumPy 2 protocol-5 pickle of a contiguous float32 SDF grid and a strided origin.
    # They use numeric._frombuffer and multiarray._reconstruct in a single payload.
    payload = b64decode(
        "gAWV+gAAAAAAAACME251bXB5Ll9jb3JlLm51bWVyaWOUjAtfZnJvbWJ1ZmZlcpSTlCiWIAAAAAAAAAAAAI"
        "DAAABAwAAAAMAAAIC/AAAAAAAAgD8AAABAAABAQJSMBW51bXB5lIwFZHR5cGWUk5SMAmY0lImIh5RSlChL"
        "A4wBPJROTk5K/////0r/////SwB0lGJLAksCSwKHlIwBQ5R0lFKUjBZudW1weS5fY29yZS5tdWx0aWFycm"
        "F5lIwMX3JlY29uc3RydWN0lJOUaASMB25kYXJyYXmUk5RLAIWUQwFilIeUUpQoSwFLA4WUaAmJQwwAAAAA"
        "AAAAQAAAgECUdJRihpQu"
    )
    for module in ("numeric", "multiarray"):
        import_module(f"numpy.core.{module}")
        monkeypatch.setitem(sys.modules, f"numpy._core.{module}", None)

    with pytest.raises(ModuleNotFoundError, match=r"numpy\._core\.numeric"):
        pickle.loads(payload)

    grid, origin = gc6d._load_gc6d_pickle(io.BytesIO(payload))
    np.testing.assert_array_equal(grid, np.arange(-4, 4, dtype=np.float32).reshape(2, 2, 2))
    np.testing.assert_array_equal(origin, [0.0, 2.0, 4.0])
    assert grid.dtype == origin.dtype == np.float32


def test_triton_kernels_avoid_chained_boolean_and_compare_ops():
    """Triton 3.2 (PyTorch 2.6 cu124) rejects chained `a or b or c` and `a < b < c` in @jit."""
    import ast
    from pathlib import Path

    kernels_root = Path(__file__).resolve().parents[1] / "genre" / "kernels"
    violations: list[str] = []
    for path in sorted(kernels_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_jit = any(
                (isinstance(d, ast.Attribute) and d.attr in ("jit", "autotune"))
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and d.func.attr in ("jit", "autotune")
                )
                for d in node.decorator_list
            )
            if not is_jit:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.BoolOp) and len(sub.values) > 2:
                    violations.append(
                        f"{path.name}:{sub.lineno} ({node.name}): chained {type(sub.op).__name__}"
                    )
                if isinstance(sub, ast.Compare) and len(sub.ops) > 1:
                    violations.append(f"{path.name}:{sub.lineno} ({node.name}): chained Compare")
    assert violations == []
