"""Synthetic inputs shared by the Phase 2 scorer and engine tests."""

import numpy as np
import pytest
import torch

from genre.core.paths import AssetPaths
from genre.datasets.obs import FrameObservation


@pytest.fixture(scope="module")
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def seeded_torch():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        yield


@pytest.fixture
def asset_paths(tmp_path):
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


@pytest.fixture
def rgbd_frame():
    def make(*, scene_id=0, frame_id=0, camera="realsense", zero_mask=False, depth_shift=0):
        v, u = np.indices((40, 48))
        depth = (407 + (u + 2 * v) // 12 + 7 * ((u < 25) & (v < 18)) + depth_shift).astype(
            np.uint16
        )
        mask = np.zeros(depth.shape, dtype=np.uint8)
        if not zero_mask:
            mask[3:37, 4:44] = 1
        alignment = np.diag([1.0, -1.0, -1.0, 1.0])
        alignment[2, 3] = 0.51
        return FrameObservation(
            scene_id=scene_id,
            frame_id=frame_id,
            camera=camera,
            depth=depth,
            seg_mask=mask,
            intrinsic=np.array([[155.0, 0, 23.5], [0, 160.0, 19.5], [0, 0, 1.0]]),
            align_mat=alignment,
            dataset="graspclutter6d" if zero_mask else "graspnet1b",
        )

    return make


@pytest.fixture
def grasp_rows():
    grasps = np.zeros((6, 17), dtype=np.float32)
    grasps[:, 0] = [0.12, 0.75, 0.2, 0.55, 0.88, 0.4]
    grasps[:, 1] = np.linspace(0.035, 0.065, len(grasps))
    grasps[:, 2:4] = [0.03, 0.04]
    for grasp, angle in zip(grasps, [0.0, 0.15, -0.24, 0.31, 0.42, -0.1], strict=True):
        c, s = np.cos(angle), np.sin(angle)
        grasp[4:13] = [c, -s, 0, s, c, 0, 0, 0, 1]
    grasps[:, 13:16] = [
        [-0.023, -0.014, 0.415],
        [-0.010, 0.009, 0.419],
        [0.001, -0.002, 0.411],
        [0.011, 0.017, 0.405],
        [0.022, -0.013, 0.421],
        [0.036, 0.006, 0.407],
    ]
    grasps[:, 16] = [0, 0, 1, 1, 2, 2]
    return grasps
