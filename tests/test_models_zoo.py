"""Exercise every registered release scorer and published checkpoint configuration."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from genre.core.paths import MODELS_CONFIG_DIR
from genre.core.pose import extract_pure_poses
from genre.models import SCORER_REGISTRY, TorchScorer, build_scorer_from_yaml, list_scorers

pytestmark = pytest.mark.usefixtures("single_torch_thread", "seeded_torch")
MODEL_CONFIGS = {path.stem: path for path in sorted(MODELS_CONFIG_DIR.glob("*.yaml"))}
ANALYTIC = "gpg_antipodal"
ZERO_SHOT = ("gehgn", "gtg2", "neugraspnet", "pointnetgpd", "giga")
CHECKPOINT_CASES = [
    pytest.param(protocol, name, camera, id=f"{protocol}-{name}-{camera}")
    for protocol, names in (
        ("generalist", [name for name in MODEL_CONFIGS if name != ANALYTIC]),
        ("zeroshot", ZERO_SHOT),
    )
    for name in names
    for camera in ("rs", "kn")
]


def _build_release_scorer(name, paths):
    # The release checkpoints use the trainable architecture. Some YAMLs default
    # to off-the-shelf models, which have a different architecture or require vendor weights.
    options = {} if name == ANALYTIC else {"mode": "trainable"}
    return build_scorer_from_yaml(MODEL_CONFIGS[name], paths=paths, device="cpu", **options)


def test_release_scoring_registry_contains_all_19_scorers():
    assert len(MODEL_CONFIGS) == 19
    assert list_scorers() == sorted(MODEL_CONFIGS)
    assert len(CHECKPOINT_CASES) == 46


@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_yaml_scorer_forward_and_neural_backward(name, asset_paths, grasp_rows, rgbd_frame):
    scorer = _build_release_scorer(name, asset_paths)
    obs = rgbd_frame()
    assert type(scorer) is SCORER_REGISTRY[name] and scorer.name == name
    assert scorer.device.type == "cpu"
    if name == ANALYTIC:
        scores = scorer.score_frame(grasp_rows, {"obs": obs})
        assert scores.shape == (len(grasp_rows),) and scores.dtype == np.float32
        assert np.isfinite(scores).all() and np.ptp(scores) > 0
        return

    assert isinstance(scorer, TorchScorer) and scorer.mode == "trainable"
    scorer.train()
    outputs = scorer.forward_frame(extract_pure_poses(grasp_rows), obs)
    scores = outputs["score"]
    assert scores.shape == (len(grasp_rows),)
    assert scores.requires_grad and all(torch.isfinite(t).all() for t in outputs.values())
    objective = F.mse_loss(scores, torch.linspace(-0.2, 0.9, len(scores)))
    optimizer = torch.optim.SGD(scorer.parameters(), lr=0.01)
    objective.backward()
    active = [p for p in scorer.parameters() if p.grad is not None]
    assert active and all(torch.isfinite(p.grad).all() for p in active)
    changing = [p for p in active if torch.count_nonzero(p.grad)]
    assert changing, f"{name} produced zero gradients for all parameters"
    param = changing[0]
    previous = param.detach().clone()
    optimizer.step()
    assert torch.isfinite(param).all() and not torch.equal(param, previous)


@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_scorer_uses_only_15d_poses(name, asset_paths, grasp_rows, rgbd_frame):
    scorer = _build_release_scorer(name, asset_paths)
    poses = extract_pure_poses(grasp_rows)
    obs = rgbd_frame()
    context = {"obs": obs}
    if isinstance(scorer, TorchScorer):
        scorer.eval()
    expected = scorer.score_frame(poses, context)
    assert poses.shape == (len(grasp_rows), 15) and np.isfinite(expected).all()
    np.testing.assert_array_equal(scorer.score_frame(grasp_rows, context), expected, strict=True)

    perturbed = grasp_rows.copy()
    perturbed[:, 0] = np.linspace(0.97, 0.03, len(perturbed))
    np.testing.assert_array_equal(scorer.score_frame(perturbed, context), expected, strict=True)
    perturbed[:, 16] = [42, -1, 79, 5, 88, 16]
    np.testing.assert_array_equal(scorer.score_frame(perturbed, context), expected, strict=True)
    perturbed[:, 0] = grasp_rows[:, 0]
    np.testing.assert_array_equal(scorer.score_frame(perturbed, context), expected, strict=True)

    if isinstance(scorer, TorchScorer):
        perturbed[:, 0] = np.linspace(0.97, 0.03, len(perturbed))
        with torch.no_grad():
            direct = scorer.forward_frame(perturbed, obs, score_only=True)["score"]
        torch.testing.assert_close(direct, torch.from_numpy(expected), rtol=0, atol=0)


@pytest.mark.parametrize("name", ["vgn", "giga", "neugraspnet"])
def test_gc6d_zero_mask_tsdf_gives_finite_nonconstant_depth_sensitive_scores(
    name, asset_paths, grasp_rows, rgbd_frame
):
    scorer = _build_release_scorer(name, asset_paths).eval()
    assert scorer.requires_raw_depth()
    obs = rgbd_frame(zero_mask=True)
    shifted = rgbd_frame(zero_mask=True, depth_shift=18)
    assert obs.dataset == "graspclutter6d" and not obs.seg_mask.any()
    assert obs.foreground_points().shape == (0, 3) and len(obs.scene_points()) > 0
    scores = scorer.score_frame(grasp_rows, {"obs": obs})
    shifted_scores = scorer.score_frame(grasp_rows, {"obs": shifted})
    assert np.isfinite(scores).all() and np.isfinite(shifted_scores).all()
    assert np.ptp(scores) > 1e-5
    assert np.max(np.abs(scores - shifted_scores)) > 1e-6


@pytest.fixture(scope="module")
def ref_runs():
    value = os.environ.get("GENRE_REF_RUNS_DIR")
    if not value:
        pytest.skip("Set GENRE_REF_RUNS_DIR to check the 46 release checkpoints")
    path = Path(value).expanduser()
    assert path.is_dir(), f"Missing reference runs directory: {path}"
    return path


@pytest.mark.parametrize(("protocol", "name", "camera"), CHECKPOINT_CASES)
def test_release_checkpoint_loads_strict(
    protocol, name, camera, ref_runs, asset_paths, grasp_rows, rgbd_frame
):
    suffix = "_zs" if protocol == "zeroshot" else ""
    run = f"{name}_{camera}{suffix}_80ep"
    filename = "final_bn_recal.pt" if run == "pointnetgpd_kn_80ep" else "final.pt"
    checkpoint = ref_runs / run / "checkpoints" / filename
    assert checkpoint.is_file(), f"Missing release checkpoint: {checkpoint}"
    scorer = _build_release_scorer(name, asset_paths)
    assert isinstance(scorer, TorchScorer)
    scorer.load_scorer_checkpoint(checkpoint, strict=True)
    assert scorer.checkpoint_path == checkpoint
    obs = rgbd_frame(camera={"rs": "realsense", "kn": "kinect"}[camera])
    scores = scorer.score_frame(grasp_rows, {"obs": obs})
    assert scores.shape == (len(grasp_rows),) and np.isfinite(scores).all()
