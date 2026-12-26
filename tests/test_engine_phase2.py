"""Phase 2 engine contracts on synthetic on-disk shards and calibrated RGB-D frames."""

import csv
import json
import math
import os
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from genre.core.pose import extract_pure_poses
from genre.core.registry import load_protocol_spec
from genre.core.types import LabelShard, SceneShard, TrainSourceSpec
from genre.datasets import graspclutter6d, graspnet1b
from genre.datasets.graspnet1b import GraspNet1BBackend
from genre.datasets.shard_store import ShardStore
from genre.engine import evaluator, fusion, inferencer, sampler
from genre.engine._trainer_setup import build_train_val_loaders
from genre.engine.evaluator import EvalOptions, evaluate_detectors_alphas
from genre.engine.inferencer import ScoreOptions, save_score_shard, score_detectors_frame_major
from genre.engine.losses import CriterionConfig, ScorerCriterion
from genre.engine.oracle import build_oracle_scores_for_scene
from genre.engine.report import (
    ReportContext,
    build_rerank_report,
    format_rerank_markdown,
    save_rerank_report,
)
from genre.engine.sampler import (
    MultiSourceScorerDataset,
    PhysicalFrameKey,
    PreloadedShardBank,
    SamplerConfig,
    SceneWindowBatchSampler,
    SynchronizedScorerDataset,
    WeightedMultiSourceBatchSampler,
    _allocate_source_quotas,
    _cyclic_interleaved_frame_slice,
)
from genre.engine.trainer import ScorerTrainer, TrainConfig
from genre.kernels.ap_eval import _fusion, gc6d
from genre.models import BaseScorer, build_scorer, build_scorer_from_yaml

pytestmark = pytest.mark.usefixtures("single_torch_thread", "seeded_torch")
CAMERA = "realsense"
GRASPNET_FRAMES = 256


@pytest.mark.parametrize("loss_type", ["bce", "smooth_l1", "ranknet", "listmle", "hybrid"])
def test_criterion_matches_reference_loss_and_backpropagates(loss_type):
    criterion = ScorerCriterion(
        CriterionConfig(loss_type=loss_type, group_balanced=False, detector_balanced=False)
    )
    labels = {
        "mu_min": torch.tensor([0.2, 0.6, -1.0, 0.4]),
        "mu_exact": torch.tensor([0.18, 0.56, -1.0, 0.37]),
        "collision": torch.tensor([False, False, False, True]),
        "empty": torch.zeros(4, dtype=torch.bool),
    }
    scores = torch.tensor([1.8, 0.7, -0.2, -1.0], requires_grad=True)
    ordered = scores.detach().numpy().astype(np.float64)
    errors = np.abs(ordered - [1.22, 0.84, 0.0, -0.2])
    regression = np.where(errors < 1, 0.5 * errors**2, errors - 0.5).mean()
    pairs = [
        np.logaddexp(0, worse - best)
        for i, best in enumerate(ordered)
        for worse in ordered[i + 1 :]
    ]
    ranks = [np.logaddexp.reduce(ordered[i:]) - score for i, score in enumerate(ordered[:-1])]
    expected = {
        "bce": np.logaddexp(0, ordered * [-1, -1, 1, 1]).mean(),
        "smooth_l1": regression,
        "ranknet": np.mean(pairs),
        "listmle": np.mean(ranks),
        "hybrid": regression + 0.5 * np.mean(pairs),
    }
    aligned = criterion({"score": scores}, **labels)
    reversed_order = criterion({"score": -scores.detach()}, **labels)
    assert set(aligned) == {"loss", "score_loss"}
    torch.testing.assert_close(aligned["loss"], aligned["score_loss"])
    assert aligned["score_loss"].item() == pytest.approx(expected[loss_type], abs=1e-7)
    assert torch.isfinite(aligned["loss"])
    assert 0 < aligned["loss"] < reversed_order["loss"]
    aligned["loss"].backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()
    assert torch.count_nonzero(scores.grad)


@pytest.mark.parametrize(
    ("balance_groups", "balance_detectors", "weights"),
    [
        (False, False, [1 / 7] * 7),
        (True, False, [1 / 12, 1 / 12, 1 / 12, 1 / 3, 1 / 6, 1 / 12, 1 / 6]),
        (False, True, [0.1] * 5 + [0.25, 0.25]),
        (True, True, [1 / 18, 1 / 18, 1 / 18, 1 / 6, 1 / 6, 1 / 4, 1 / 4]),
    ],
    ids=["unbalanced", "groups", "detectors", "groups-within-detectors"],
)
def test_criterion_balance_weights_match_hand_computed_gradients(
    balance_groups, balance_detectors, weights
):
    criterion = ScorerCriterion(
        CriterionConfig(
            loss_type="smooth_l1",
            group_balanced=balance_groups,
            detector_balanced=balance_detectors,
        )
    )
    targets = torch.tensor([1.2, 1.2, 1.2, 0.0, -0.2, 1.2, -0.2])
    errors = torch.tensor([2.0, 2.0, 2.0, 4.0, 8.0, 5.0, 11.0])
    scores = (targets + errors).requires_grad_()
    expected_weights = torch.tensor(weights)
    loss = criterion(
        {"score": scores},
        mu_min=torch.tensor([0.2, 0.2, 0.2, -1.0, 0.4, 0.2, 0.4]),
        collision=torch.tensor([False, False, False, False, True, False, False]),
        empty=torch.tensor([False, False, False, False, False, False, True]),
        detector_id=torch.tensor([2, 2, 2, 2, 2, 41, 41]),
    )["loss"]
    torch.testing.assert_close(loss, (expected_weights * (errors - 0.5)).sum())
    loss.backward()
    torch.testing.assert_close(scores.grad, expected_weights)


def _labels(ids):
    ids = np.asarray(ids)
    mu = (1 + ids % 5).astype(np.float32) / 10
    return LabelShard(
        mu_min=mu,
        collision=ids % 5 == 3,
        empty=ids % 5 == 4,
        object_id=ids,
        mu_exact=mu - 0.01,
    )


def _shard(*frames, frame_count=GRASPNET_FRAMES):
    empty = np.empty((0, 17), dtype=np.float32)
    return SceneShard.from_frames([*frames, *[empty] * (frame_count - len(frames))])


def _save_raw_scene(paths, obs, *, frame_count=GRASPNET_FRAMES):
    root = paths.graspnet_root / "scenes" / f"scene_{obs.scene_id:04d}" / obs.camera
    for subdir, pixels in (("depth", obs.depth), ("label", obs.seg_mask)):
        directory = root / subdir
        directory.mkdir(parents=True)
        first = directory / "0000.png"
        Image.fromarray(pixels).save(first)
        for i in range(1, frame_count):
            (directory / f"{i:04d}.png").hardlink_to(first)
    np.save(root / "camK.npy", obs.intrinsic)
    np.save(root / "camera_poses.npy", np.repeat(obs.cam_pose[None], GRASPNET_FRAMES, axis=0))
    np.save(root / "cam0_wrt_table.npy", obs.align_mat)


@pytest.fixture
def bank_shards(asset_paths, grasp_rows):
    store = ShardStore(asset_paths)
    for name, ids in (("gn", np.arange(5)), ("eg", np.arange(5, 8))):
        rows = grasp_rows[: len(ids)].copy()
        rows[:, 13] = ids / 100
        # Detector-provided object IDs differ from the force-closure labels.
        rows[:, 16] = -1
        shard = _shard(rows, rows[:0], rows[:1])
        store.save_scene(name, CAMERA, "train", 0, shard)
        store.save_labels(name, CAMERA, 0, _labels(np.r_[ids, ids[:1]]))
    return store


def test_preloaded_bank_preserves_ragged_offsets_and_aligned_labels(bank_shards):
    bank = PreloadedShardBank(
        bank_shards, ["gn", "eg"], CAMERA, "train", [0], expected_frames=GRASPNET_FRAMES
    )
    assert bank.total_bytes > 0 and not bank.has("gn", 1)
    for detector in ("gn", "eg"):
        assert bank.has(detector, 0)
        for frame in (0, 1, 2, GRASPNET_FRAMES - 1):
            rows, labels = bank_shards.load_frame(
                detector, CAMERA, "train", 0, frame, with_labels=True
            )
            views = bank.get_frame(detector, 0, frame)
            expected = (
                extract_pure_poses(rows),
                labels.mu_min,
                labels.collision,
                labels.empty,
                labels.object_id,
                labels.mu_exact,
            )
            for actual, want in zip(views, expected, strict=True):
                np.testing.assert_array_equal(actual, want, strict=True)
            assert views[0].shape == (len(rows), 15)
            if len(rows):
                assert np.shares_memory(views[0], bank.get_frame(detector, 0, frame)[0])


def test_preloaded_bank_reports_the_missing_detector_scene_pair(bank_shards):
    with pytest.raises(FileNotFoundError, match=r"\(eg, scene_0001: missing candidates\+labels\)"):
        PreloadedShardBank(bank_shards, ["gn", "eg"], CAMERA, "train", [0, 1])


@pytest.mark.parametrize(("lengths", "budget"), [([5, 3], 3), ([0, 7, 2, 4], 5), ([2, 3], 8)])
def test_cyclic_ring_has_unique_epoch_windows_and_covers_each_complete_cycle(lengths, budget):
    population = sum(lengths)
    width = min(population, budget)
    epochs = 3 * population // math.gcd(population, width)
    windows = [
        _cyclic_interleaved_frame_slice(lengths, budget, epoch, base_seed=96)
        for epoch in range(epochs)
    ]
    for window in windows:
        assert window.shape == (width,) and len(set(window)) == width
    stream = np.concatenate(windows).reshape(-1, population)
    expected = np.broadcast_to(np.arange(population), stream.shape)
    np.testing.assert_array_equal(np.sort(stream, axis=1), expected)
    np.testing.assert_array_equal(
        _cyclic_interleaved_frame_slice(lengths, budget, epochs - 1, 96), windows[-1]
    )


def test_preloaded_dataset_cyclic_epochs_keep_pose_label_and_detector_rows_aligned(
    asset_paths, bank_shards, rgbd_frame
):
    _save_raw_scene(asset_paths, rgbd_frame(), frame_count=1)
    dataset = SynchronizedScorerDataset(
        ["gn", "eg"],
        CAMERA,
        scenes=[0],
        frames=[0],
        paths=bank_shards.paths,
        config=SamplerConfig(
            preload_shards="on", candidates_per_frame=3, c2_augment=False, precompute_obs=False
        ),
    )
    assert dataset.is_preloaded
    counts = Counter()
    for epoch in range(8):
        dataset.set_epoch(epoch)
        sample = dataset[0]
        ids = np.rint(sample.poses_15d[:, 12] * 100).astype(int)
        assert len(ids) == len(set(ids)) == 3
        np.testing.assert_array_equal(sample.object_id, ids)
        np.testing.assert_array_equal(sample.detector_id, ids >= 5)
        np.testing.assert_array_equal(sample.mu_exact, _labels(ids).mu_exact)
        counts.update(ids)
    assert counts == {row: 3 for row in range(8)}


def test_scene_window_sampler_visits_each_physical_frame_once():
    keys = [PhysicalFrameKey(scene, fid) for scene in (0, 4, 99) for fid in range(5)]
    sampler = SceneWindowBatchSampler(keys, batch_size=4, window_scenes=2)
    for epoch in (0, 1):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert [len(b) for b in batches] == [4, 4, 4, 3]
        assert sorted(index for batch in batches for index in batch) == list(range(len(keys)))


@pytest.mark.parametrize(
    ("total", "weights", "quotas"),
    [
        pytest.param(11, [0.5, 1.25, 2.25], [1, 4, 6], id="fractional-weights"),
        pytest.param(5, [1.0, 1.0, 1.0], [2, 2, 1], id="remainder-tie"),
        pytest.param(5, [0.125, 1.5, 2.375], [0, 2, 3], id="quota-rounds-to-zero"),
        pytest.param(11, [1e308, 1e308, 1e308], [4, 4, 3], id="large-finite-weights"),
    ],
)
def test_weighted_sampler_allocates_exact_source_quotas(total, weights, quotas):
    assert _allocate_source_quotas(total, weights) == quotas
    ranges = [(0, 7), (7, 19), (19, 28), (28, 28)]
    batch_sampler = WeightedMultiSourceBatchSampler(
        ranges, [*weights, 100.0], batch_size=4, epoch_frames=total, seed=21
    )
    batches = list(batch_sampler)
    indices = [index for batch in batches for index in batch]
    assert len(batches) == len(batch_sampler) == math.ceil(total / 4)
    assert len(indices) == len(set(indices)) == total
    assert all(len(batch) == 4 for batch in batches[:-1])
    assert [sum(start <= idx < end for idx in indices) for start, end in ranges] == [*quotas, 0]


def test_weighted_sampler_starts_at_epoch_zero_and_cycles_the_entire_large_source():
    seed = 87
    batch_sampler = WeightedMultiSourceBatchSampler(
        [(0, 9), (9, 11)], [1.5, 1.0], batch_size=2, epoch_frames=5, seed=seed
    )
    batch_sampler.set_epoch(0)
    large_source_windows = []
    for _ in range(6):
        indices = [index for batch in batch_sampler for index in batch]
        assert sorted(idx for idx in indices if idx >= 9) == [9, 10]
        large_source_windows.append([idx for idx in indices if idx < 9])
        assert len(large_source_windows[-1]) == 3

    assert sorted(large_source_windows[0]) == sorted(np.random.default_rng(seed).permutation(9)[:3])
    for start in (0, 3):
        cycle = [idx for window in large_source_windows[start : start + 3] for idx in window]
        assert sorted(cycle) == list(range(9))


def test_weighted_sampler_replays_seeded_epochs_and_rejects_negative_epochs():
    def make(seed):
        return WeightedMultiSourceBatchSampler([(0, 11), (11, 19)], [2, 1], seed=seed)

    first, same, different = make(73), make(73), make(74)
    for batch_sampler in (first, same, different):
        batch_sampler.set_epoch(4)
    replay = list(first)
    assert list(same) == replay
    assert list(different) != replay
    first.set_epoch(4)
    assert list(first) == replay
    with pytest.raises(ValueError, match="epoch >= 0"):
        first.set_epoch(-1)


@pytest.fixture
def mixed_train_sources():
    return [
        TrainSourceSpec("graspnet1b", "realsense", ("eg", "gn"), ("0",)),
        TrainSourceSpec("graspclutter6d", "d415", ("gn", "gpg"), ("5",), weight=2.0),
    ]


@pytest.fixture
def mixed_train_config(mixed_train_sources):
    return TrainConfig(
        train_detectors=[],
        train_sources=mixed_train_sources,
        epochs=1,
        frames_per_step=2,
        num_workers=0,
        preload_shards="on",
        c2_augment=False,
        amp="off",
    )


@pytest.fixture
def mixed_train_assets(asset_paths, mixed_train_sources, grasp_rows, rgbd_frame, monkeypatch):
    monkeypatch.delenv("GENRE_GC6D_CANDIDATES_DIR", raising=False)
    for module, backend, frame_constant, frame_count in (
        (graspnet1b, GraspNet1BBackend, "_NUM_GRASPNET_FRAMES", 2),
        (graspclutter6d, graspclutter6d.GraspClutter6DBackend, "_GC6D_FRAMES_PER_SCENE", 1),
    ):
        monkeypatch.setattr(module, frame_constant, frame_count)
        monkeypatch.setattr(backend, "spec", replace(backend.spec, frames_per_scene=frame_count))

    _save_raw_scene(asset_paths, rgbd_frame(), frame_count=2)
    gc_obs = rgbd_frame(scene_id=5, camera="d415", zero_mask=True, depth_shift=12)
    gc_root = asset_paths.graspclutter6d_root / "scenes/000005"
    (gc_root / "depth").mkdir(parents=True)
    Image.fromarray(gc_obs.depth).save(gc_root / "depth/000001.png")
    (gc_root / "scene_camera.json").write_text(
        json.dumps({"1": {"cam_K": gc_obs.intrinsic.ravel().tolist(), "depth_scale": 1.0}}),
        encoding="utf-8",
    )
    (gc_root / "scene_gt.json").write_text('{"1": []}', encoding="utf-8")

    detector_ids = {"eg": [0, 1, 2], "gn": [3, 4, 5], "gpg": [6, 7, 8]}
    for source, scene_id, frames in zip(mixed_train_sources, (0, 5), (2, 1), strict=True):
        store = ShardStore(asset_paths, dataset=source.dataset)
        for detector in source.detectors:
            store.save_scene(
                detector,
                source.camera,
                "train",
                scene_id,
                SceneShard.from_frames([grasp_rows[:3]] * frames),
            )
            store.save_labels(
                detector, source.camera, scene_id, _labels(np.tile(detector_ids[detector], frames))
            )
    return asset_paths


def test_mixed_loader_indexes_sources_with_global_detector_ids_and_propagates_epoch(
    mixed_train_assets, mixed_train_config, monkeypatch
):
    dataset, loader, val_loader, batch_sampler, shuffle_gen = build_train_val_loaders(
        _FrameRecordingScorer(), mixed_train_config, mixed_train_assets, CAMERA, 0
    )
    assert isinstance(dataset, MultiSourceScorerDataset) and loader.dataset is dataset
    assert isinstance(batch_sampler, WeightedMultiSourceBatchSampler)
    assert val_loader is None and shuffle_gen is None
    assert dataset.source_ranges == [(0, 2), (2, 3)] and len(dataset) == 3
    assert dataset.detectors == mixed_train_config.train_detectors == ["eg", "gn", "gpg"]
    assert dataset.weights == [1.0, 2.0]
    assert dataset.is_preloaded
    bank_sizes = [source.bank.total_bytes for source in dataset.datasets]
    assert min(bank_sizes) > 0 and dataset.bank_total_bytes == sum(bank_sizes)

    expected_frames = [
        ("graspnet1b", "realsense", 0, 0),
        ("graspnet1b", "realsense", 0, 1),
        ("graspclutter6d", "d415", 5, 0),
    ]
    for local_idx, expected in enumerate(expected_frames):
        for index in (local_idx, local_idx - len(dataset)):
            sample = dataset[index]
            assert (sample.dataset, sample.camera, sample.scene_id, sample.frame_id) == expected
            assert (sample.obs.dataset, sample.obs.camera) == expected[:2]
            gids = [0, 1] if expected[0] == "graspnet1b" else [1, 2]
            assert Counter(sample.detector_id) == dict.fromkeys(gids, 3)
            np.testing.assert_array_equal(sample.detector_id, sample.object_id // 3)
    for index in (len(dataset), -len(dataset) - 1):
        with pytest.raises(IndexError):
            dataset[index]

    epoch_spies = [Mock(wraps=source.set_epoch) for source in dataset.datasets]
    for source, spy in zip(dataset.datasets, epoch_spies, strict=True):
        monkeypatch.setattr(source, "set_epoch", spy)
    dataset.set_epoch(3)
    for spy in epoch_spies:
        spy.assert_called_once_with(3)


@pytest.mark.parametrize("second_size_gib", [6, 7], ids=["fits-remaining", "exceeds-remaining"])
def test_mixed_loader_shares_auto_preload_budget(
    mixed_train_assets, mixed_train_config, monkeypatch, second_size_gib
):
    # Simulate large size reports while loading only the tiny fixture shards.
    gib = 1024**3
    sizes = {"graspnet1b": 10 * gib, "graspclutter6d": second_size_gib * gib}

    def load_bank(store, *args, **kwargs):
        bank = PreloadedShardBank(store, *args, **kwargs)
        bank.total_bytes = sizes[store.dataset]
        return bank

    monkeypatch.setattr(sampler, "_effective_preload_limit_gb", float)
    monkeypatch.setattr(
        sampler, "_exact_uncompressed_bytes", lambda store, *_: sizes[store.dataset]
    )
    monkeypatch.setattr(sampler, "PreloadedShardBank", load_bank)
    cfg = replace(mixed_train_config, preload_shards="auto")
    dataset, *_ = build_train_val_loaders(
        _FrameRecordingScorer(), cfg, mixed_train_assets, CAMERA, 0
    )

    first, second = dataset.datasets
    assert first.is_preloaded
    assert second.effective_preload_limit_gb == 6
    assert second.is_preloaded is (second_size_gib == 6)
    assert dataset.bank_total_bytes == (16 if second.is_preloaded else 10) * gib
    np.testing.assert_array_equal(dataset[-1].detector_id, dataset[-1].object_id // 3)


@pytest.mark.parametrize("field", ["train_scenes", "val_scenes"])
def test_train_config_rejects_global_scene_lists_for_mixed_sources(mixed_train_sources, field):
    with pytest.raises(ValueError, match=rf"{field}.*multi-source"):
        TrainConfig(train_detectors=[], train_sources=mixed_train_sources, **{field: [7]})


def test_mixed_source_trainer_updates_pointnetgpd_on_both_datasets(
    mixed_train_assets, mixed_train_config, tmp_path, monkeypatch
):
    model = build_scorer(
        "pointnetgpd", paths=mixed_train_assets, device="cpu", num_points=12, dropout=0.0
    )
    forward = Mock(wraps=model.forward_frame)
    monkeypatch.setattr(model, "forward_frame", forward)
    set_epoch = WeightedMultiSourceBatchSampler.set_epoch
    sampler_epochs = []

    def record_epoch(batch_sampler, epoch):
        sampler_epochs.append(epoch)
        set_epoch(batch_sampler, epoch)

    monkeypatch.setattr(WeightedMultiSourceBatchSampler, "set_epoch", record_epoch)
    output = tmp_path / "mixed_baseline"
    trainer = ScorerTrainer(model, mixed_train_config, output, paths=mixed_train_assets)
    weight = model.heads.score_head.weight
    initial = weight.detach().clone()

    (record,) = trainer.fit()

    assert trainer.priv_objective is None
    assert sampler_epochs == [0]
    assert Counter(
        (call.args[1].dataset, call.args[1].camera) for call in forward.call_args_list
    ) == {
        ("graspnet1b", "realsense"): 1,
        ("graspclutter6d", "d415"): 2,
    }
    assert (record["epoch"], record["steps"], record["candidates"]) == (1, 2, 18)
    assert 0 < record["train_loss"] < math.inf
    assert trainer.optimizer.state[weight]["step"].item() == 2
    assert torch.isfinite(weight).all() and not torch.equal(weight, initial)
    assert (output / "final.pt").is_file()


@pytest.mark.parametrize("mixed", [False, True], ids=["single-source", "multi-source"])
def test_scorer_trainer_resumes_latest_at_the_epoch_boundary(
    mixed, mixed_train_assets, mixed_train_config, tmp_path, monkeypatch
):
    paths = mixed_train_assets
    config = replace(mixed_train_config, epochs=2, candidates_per_frame=4)
    if not mixed:
        config = replace(
            config,
            train_sources=None,
            train_detectors=["eg", "gn"],
            train_scenes=[0],
            frames_per_step=1,
        )

    def build_model():
        return build_scorer("pointnetgpd", paths=paths, device="cpu", num_points=12, dropout=0.2)

    initial = build_model().state_dict()

    def make_trainer(output, *, resume=None):
        model = build_model()
        if resume is None:
            model.load_state_dict(initial)
        trainer = ScorerTrainer(model, replace(config, resume=resume), output, paths=paths)
        prepare = Mock(wraps=trainer._prepare_frame_tensors)
        monkeypatch.setattr(trainer, "_prepare_frame_tensors", prepare)
        step_lrs = []

        def record_lr(optimizer, _args, _kwargs):
            step_lrs.append(optimizer.param_groups[0]["lr"])

        trainer.optimizer.register_step_pre_hook(record_lr)
        return trainer, prepare, step_lrs

    def sample_order(prepare):
        return [
            (sample.dataset, sample.scene_id, sample.frame_id, sample.object_id.tolist())
            for (sample,), _ in prepare.call_args_list
        ]

    whole, whole_samples, whole_lrs = make_trainer(tmp_path / "whole")
    assert [(row["epoch"], row["steps"]) for row in whole.fit()] == [(1, 2), (2, 2)]

    output = tmp_path / "resumed"
    first, first_samples, first_lrs = make_trainer(output)
    record_epoch = first._record_epoch_outputs

    def interrupt_after_save(*args, **kwargs):
        record_epoch(*args, **kwargs)
        raise KeyboardInterrupt("simulated stop after checkpoint")

    # Interrupt a two-epoch schedule after the first durable checkpoint.
    monkeypatch.setattr(first, "_record_epoch_outputs", interrupt_after_save)
    with pytest.raises(KeyboardInterrupt, match="after checkpoint"):
        first.fit()
    latest = output / "latest.pt"
    saved = torch.load(latest, map_location="cpu", weights_only=False)["extra"]
    assert saved["epoch"] == 1 and saved["scheduler_state_dict"]["last_epoch"] == 2

    resumed, resumed_samples, resumed_lrs = make_trainer(output, resume=str(latest))
    (record,) = resumed.fit()
    assert (record["epoch"], record["steps"]) == (2, 2)
    history = (output / "train_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["epoch"] for line in history] == [1, 2]
    assert sample_order(first_samples) != sample_order(resumed_samples)
    assert sample_order(first_samples) + sample_order(resumed_samples) == sample_order(
        whole_samples
    )
    assert first_lrs + resumed_lrs == whole_lrs and len(set(whole_lrs)) > 1

    expected = torch.load(whole.output_dir / "latest.pt", map_location="cpu", weights_only=False)
    actual = torch.load(latest, map_location="cpu", weights_only=False)
    final = torch.load(output / "final.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(final["state_dict"], expected["state_dict"], atol=0, rtol=0)
    assert actual["extra"]["scheduler_state_dict"] == expected["extra"]["scheduler_state_dict"]
    optimizer = actual["extra"]["optimizer_state_dict"]
    assert {state["step"].item() for state in optimizer["state"].values()} == {4}
    torch.testing.assert_close(optimizer, expected["extra"]["optimizer_state_dict"], atol=0, rtol=0)


@pytest.mark.parametrize("alpha", [0.0, 0.12, 1.0])
def test_fusion_reexports_canonical_implementation_and_preserves_frame_order(alpha, grasp_rows):
    for name in (
        "fuse_frame_scores",
        "load_and_validate_scores",
        "rerank_scene_shard",
        "winsorized_zscore_1d",
    ):
        assert getattr(fusion, name) is getattr(_fusion, name)
    shard = _shard(grasp_rows[:3], grasp_rows[:0], grasp_rows[3:4], frame_count=3)
    raw = shard.grasps[:, 0].copy()
    predicted = np.array([0.25, -0.5, 0.15, 500], dtype=np.float32)
    reranked = fusion.rerank_scene_shard(shard, predicted, alpha=alpha)
    np.testing.assert_array_equal(reranked.offsets, [0, 3, 3, 4])
    np.testing.assert_array_equal(reranked.grasps[:, 1:], shard.grasps[:, 1:])
    np.testing.assert_array_equal(shard.grasps[:, 0], raw)
    if alpha == 0:
        np.testing.assert_array_equal(reranked.grasps[:, 0], raw)
    else:
        detector = (raw[:3] - raw[:3].mean()) / raw[:3].std()
        model = (predicted[:3] - predicted[:3].mean()) / predicted[:3].std()
        expected = np.r_[(1 - alpha) * detector + alpha * model, 0]
        np.testing.assert_allclose(reranked.grasps[:, 0], expected, rtol=0, atol=2e-7)


def test_fusion_rejects_offsets_even_when_grasp_counts_match(tmp_path, grasp_rows):
    shard = _shard(grasp_rows[:3], grasp_rows[3:], frame_count=2)
    scores = np.arange(len(grasp_rows), dtype=np.float32)
    mismatched = np.array([0, 2, 6], dtype=np.int32)
    score_file = save_score_shard(tmp_path / "scores.npz", scores, mismatched)
    with pytest.raises(ValueError, match="Score offsets mismatch"):
        fusion.load_and_validate_scores(score_file, shard.offsets, shard.num_grasps)
    with pytest.raises(ValueError, match="Score offsets mismatch"):
        fusion.rerank_scene_shard(shard, scores, score_offsets=mismatched)
    save_score_shard(score_file, scores, shard.offsets)
    np.testing.assert_array_equal(
        fusion.load_and_validate_scores(score_file, shard.offsets, shard.num_grasps),
        scores,
        strict=True,
    )


@pytest.mark.parametrize(
    ("mode", "first_order"),
    [
        ("mu_min", [5, 1, 2, 0, 6, 3, 4, 7]),
        ("mu_exact", [5, 0, 1, 2, 6, 3, 4, 7]),
    ],
)
def test_oracle_physical_order_and_winsor_rank_invariance(grasp_rows, mode, first_order):
    small = np.repeat(grasp_rows[:1], 8, axis=0)
    small[:, 0] = [0.2, 0.9, 0.9, 0.95, 0.83, 0.88, 0.99, 0.4]
    large = np.repeat(grasp_rows[:1], 128, axis=0)
    large[:, 0] = np.random.default_rng(31).permutation(len(large))
    shard = _shard(small, small[:0], large, frame_count=3)
    labels = LabelShard(
        mu_min=np.r_[[0.4, 0.4, 0.4, 0.2, 0.1, 0.2, -1.0, np.nan], np.full(128, 0.6)],
        collision=np.arange(136) == 3,
        empty=np.arange(136) == 4,
        object_id=np.zeros(136),
        mu_exact=np.r_[[0.31, 0.36, 0.36, 0.1, 0.05, 0.18, -1.0, np.nan], np.full(128, 0.55)],
    )
    scores, offsets, summary = build_oracle_scores_for_scene(shard, labels, mode=mode)
    np.testing.assert_array_equal(offsets, [0, 8, 8, 136])
    assert summary == {"grasps": 136, "valid": 132, "frames": 2, "max_frame_n": 128}
    for fid, order in ((0, first_order), (2, np.argsort(-large[:, 0]))):
        frame_scores = scores[shard.frame_slice(fid)]
        np.testing.assert_array_equal(frame_scores[order], np.arange(len(order), 0, -1))
        normalized = fusion.winsorized_zscore_1d(frame_scores)
        np.testing.assert_array_equal(np.argsort(-normalized, kind="stable"), order)
        np.testing.assert_array_equal(
            fusion.winsorized_zscore_1d(3 * frame_scores + 100), normalized
        )


@pytest.fixture
def l1_evaluation(asset_paths, grasp_rows, tmp_path, monkeypatch):
    candidates = grasp_rows[:4].copy()
    candidates[:, 0] = [1.0, 0.83, 0.25, 0.0]
    candidates[:, 13] = [0.0, 0.06, 0.12, 0.18]
    shard = _shard(candidates)
    labels = LabelShard(
        mu_min=np.array([-1.0, 0.2, -1.0, -1.0]),
        collision=np.zeros(4),
        empty=np.zeros(4),
        object_id=np.zeros(4),
    )
    store = ShardStore(asset_paths)
    store.save_scene("gn", CAMERA, "test", 100, shard)
    store.save_labels("gn", CAMERA, 100, labels, split="test")
    scores_dir = tmp_path / "l1_scores"
    save_score_shard(scores_dir / "scene_0100.npz", np.array([0, 1, 0.49, 0.51]), shard.offsets)
    monkeypatch.setattr(evaluator, "_init_worker", lambda: None)

    def evaluate(alphas):
        return evaluate_detectors_alphas(
            ["gn"],
            CAMERA,
            scores_dirs={"gn": scores_dir},
            options=EvalOptions(
                backend="l1_fast", scenes=[100], alphas=alphas, workers=1, paths=asset_paths
            ),
        )["gn"]["curves"]

    return evaluate


def test_l1_evaluator_retains_distinct_close_alphas_and_their_curves(l1_evaluation):
    curves = l1_evaluation([0.0, 0.12, 0.14])
    assert set(curves) == {"initial", "0.12", "0.14"}
    assert 0 < curves["initial"]["all"] == curves["0.12"]["all"] < curves["0.14"]["all"]
    for key in curves:
        assert curves[key]["per_scene"] == {"0100": curves[key]["all"]}


def test_l1_evaluator_retains_distinct_alphas_beyond_six_decimals(l1_evaluation):
    curves = l1_evaluation([0.1200001, 0.1200002])
    assert set(curves) == {"0.1200001", "0.1200002"}


@pytest.fixture
def gc6d_evaluation(asset_paths, tmp_path, monkeypatch):
    monkeypatch.delenv("GENRE_GC6D_CANDIDATES_DIR", raising=False)
    # Empty frames exercise the real key generation and aggregation without loading meshes.
    monkeypatch.setattr(gc6d, "accelerated_graspnet_eval", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(gc6d, "_init_worker", lambda: None)

    def evaluate(split, scene_id, camera=CAMERA):
        scene_dir = asset_paths.graspclutter6d_root / "scenes" / f"{scene_id:06d}"
        scene_dir.mkdir(parents=True)
        (scene_dir / "scene_gt.json").write_text(
            json.dumps({str(gc6d.camera_to_img_offset(camera)): []}), encoding="utf-8"
        )
        shard = _shard(frame_count=13)
        ShardStore(asset_paths, dataset="graspclutter6d").save_scene(
            "gn", camera, split, scene_id, shard
        )
        scores_root = tmp_path / "gc6d_scores"
        scores_dir = scores_root / "gn" / camera / split
        save_score_shard(scores_dir / f"scene_{scene_id:04d}.npz", np.empty(0), shard.offsets)
        return evaluate_detectors_alphas(
            ["gn"],
            camera,
            scores_root=scores_root,
            options=EvalOptions(
                dataset="graspclutter6d",
                split=split,
                scenes=[scene_id],
                alphas=[0.0, 0.12, 0.14],
                workers=1,
                paths=asset_paths,
            ),
        )

    return evaluate


def test_gc6d_train_evaluation_reads_train_candidates_and_scores(gc6d_evaluation):
    assert inferencer._scene_shard_split("graspclutter6d", "train", 5) == "train"
    assert evaluator._scene_shard_split("graspclutter6d", "train", 5) == "train"

    curves = gc6d_evaluation("train", 5, camera="d415")["gn"]["curves"]
    assert curves["scorer@0.12"]["per_scene"] == {"0005": 0.0}


def test_gc6d_evaluator_retains_both_close_alphas(gc6d_evaluation):
    curves = gc6d_evaluation("test", 199)["gn"]["curves"]
    assert set(curves) == {"initial", "scorer@0.12", "scorer@0.14"}
    assert all(curve["per_scene"] == {"0199": 0.0} for curve in curves.values())


def test_gc6d_evaluator_output_can_build_report(gc6d_evaluation):
    report = build_rerank_report(
        gc6d_evaluation("test", 199), ReportContext("test-scorer", CAMERA, dataset="graspclutter6d")
    )
    assert report["alphas"] == [0.12, 0.14]
    assert report["detectors"][0]["num_scenes"] == 1


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def unseen_report():
    protocol = load_protocol_spec("realsense_zeroshot")
    unseen = protocol.unseen_eval_detectors
    seen = ("rngnet", "gsnet")
    assert set(unseen) == {"gn", "gpg", "hggd", "se3_dif", "zerograsp"}
    assert set(seen) <= set(protocol.train_detectors)
    results = {}
    for idx, detector in enumerate(seen + unseen):
        is_seen = detector in seen
        raw = 30 + idx if is_seen else 20 + idx - len(seen)
        results[detector] = {
            "num_scenes": 90,
            "curves": {
                "initial": {"all": raw},
                "0.12": {"all": raw + (7 if is_seen else 2)},
                "0.14": {"all": raw + (3 if is_seen else 9)},
                "0.5": {"all": raw + 1},
                "1.0": {"all": raw + 4},
            },
        }
    return build_rerank_report(
        results,
        ReportContext(
            "gehgn",
            CAMERA,
            seen_detectors=seen,
            unseen_detectors=unseen,
            detector_alphas=dict.fromkeys(results, 0.14),
        ),
    )


def test_report_graspnet_unseen_five_preserves_seen_alpha_transfer_in_all_formats(
    tmp_path, unseen_report
):
    files = save_rerank_report(unseen_report, tmp_path / "unseen")
    assert set(files) == {"json", "md", "csv"}
    assert json.loads(files["json"].read_text(encoding="utf-8")) == unseen_report
    groups = unseen_report["summary"]
    assert groups["seen_detectors"]["global_fixed_alpha"] == 0.12
    held_out = groups["unseen_detectors"]
    assert held_out["count"] == 5
    assert held_out["global_fixed_alpha"] == 0.14
    assert held_out["unseen_transfer_alpha"] == 0.12
    assert held_out["unseen_transfer_ap"] == 24 and held_out["unseen_transfer_delta"] == 2
    assert held_out["mean_pure_ap_a1"] == 26 and held_out["mean_preset_ap"] == 31
    markdown = files["md"].read_text(encoding="utf-8")
    assert "Zero-Shot Unseen Detectors (`n=5`)" in markdown
    transfer = next(line for line in markdown.splitlines() if line.startswith("| Zero-Leakage"))
    assert transfer.endswith("| `24.00` | `+2.00` |")
    csv_unseen = [row for row in _read_csv(files["csv"]) if row["role"] == "unseen"]
    assert {row["detector"] for row in csv_unseen} == {"gn", "gpg", "hggd", "se3_dif", "zerograsp"}
    for row in csv_unseen:
        assert float(row["transfer_alpha"]) == 0.12 and float(row["best_alpha"]) == 0.14
        assert float(row["transfer_ap"]) == float(row["ap_a0.12"])
        assert float(row["best_ap"]) == float(row["ap_a0.14"])


def test_report_markdown_formats_unseen_transfer_alpha_as_single_code_span(unseen_report):
    markdown = format_rerank_markdown(unseen_report)
    transfer = next(line for line in markdown.splitlines() if line.startswith("| Zero-Leakage"))
    assert "(`a_seen*=0.12`)" in transfer


@pytest.fixture
def gc6d_report():
    return build_rerank_report(
        {
            "gn": {
                "num_scenes": 235,
                "curves": {
                    "initial": {"all": 30, "table": 36, "bin": 30, "shelf": 24},
                    "0.12": {"all": 36, "table": 42, "bin": 36, "shelf": 30},
                    "0.14": {"all": 45, "table": 60, "bin": 45, "shelf": 30},
                    "0.5": {"all": 39, "table": 44, "bin": 39, "shelf": 34},
                    "1.0": {"all": 38, "table": 41, "bin": 38, "shelf": 35},
                },
            }
        },
        ReportContext("gehgn", "kn", dataset="graspclutter6d", detector_alphas={"gn": 0.12}),
    )


def test_report_gc6d_keeps_table_bin_and_shelf_metrics_in_all_formats(tmp_path, gc6d_report):
    files = save_rerank_report(gc6d_report, tmp_path / "cross-object")
    payload = json.loads(files["json"].read_text(encoding="utf-8"))
    assert payload == gc6d_report
    assert payload["dataset"] == "graspclutter6d" and payload["camera"] == "kinect"
    (row,) = payload["detectors"]
    (csv_row,) = _read_csv(files["csv"])
    assert row["num_scenes"] == int(csv_row["num_scenes"]) == 235
    summary = payload["summary"]["all_detectors"]
    for environment, best, preset in (("table", 60, 42), ("bin", 45, 36), ("shelf", 30, 30)):
        assert row[f"best_ap_{environment}"] == float(csv_row[f"best_ap_{environment}"]) == best
        assert (
            row[f"preset_ap_{environment}"] == float(csv_row[f"preset_ap_{environment}"]) == preset
        )
        assert summary[f"mean_preset_ap_{environment}"] == preset
    markdown = files["md"].read_text(encoding="utf-8")
    assert "| Table | Bin | Shelf |" in markdown
    assert "| 60.00 | 45.00 | 30.00 |" in markdown
    assert "Table=42.00, Bin=36.00, Shelf=30.00" in markdown


def test_report_csv_fixed_half_alpha_column_matches_json(tmp_path, gc6d_report):
    (row,) = gc6d_report["detectors"]
    assert row["ap_a05"] == row["alpha_ap"]["0.5"] == 39
    files = save_rerank_report(gc6d_report, tmp_path / "cross-object")
    (csv_row,) = _read_csv(files["csv"])
    assert csv_row["ap_a05"] == csv_row["ap_a0.5"]


def _make_trainer(paths, output):
    model = build_scorer_from_yaml("gpd", device="cpu", paths=paths)
    config = TrainConfig(
        train_detectors=["gn"],
        train_scenes=[0],
        epochs=1,
        max_steps_per_epoch=1,
        frames_per_step=1,
        candidates_per_frame=4,
        preload_shards="on",
        num_workers=0,
        amp="off",
        c2_augment=False,
    )
    return ScorerTrainer(model, config, output, paths=paths)


def test_scorer_trainer_runs_one_real_cpu_step_and_saves_loadable_checkpoint(
    asset_paths, tmp_path, grasp_rows, rgbd_frame
):
    _save_raw_scene(asset_paths, rgbd_frame())
    store = ShardStore(asset_paths)
    store.save_scene(
        "gn", CAMERA, "train", 0, SceneShard.from_frames([grasp_rows] * GRASPNET_FRAMES)
    )
    store.save_labels(
        "gn", CAMERA, 0, _labels(np.tile(np.arange(len(grasp_rows)), GRASPNET_FRAMES))
    )
    output = tmp_path / "train_run"
    trainer = _make_trainer(asset_paths, output)
    weight = trainer.scorer.heads.score_head.weight
    before = weight.detach().clone()
    (record,) = trainer.fit()
    assert record["epoch"] == record["steps"] == 1 and record["candidates"] == 4
    assert 0 < record["train_loss"] < math.inf
    assert 0 <= record["train_ndcg50"] <= 1
    assert trainer.optimizer.state[weight]["step"].item() == 1
    assert torch.isfinite(weight).all() and not torch.equal(weight, before)
    assert json.loads((output / "train_history.jsonl").read_text(encoding="utf-8")) == record
    restored = build_scorer_from_yaml("gpd", device="cpu", paths=asset_paths)
    restored.load_scorer_checkpoint(output / "final.pt", strict=True)
    torch.testing.assert_close(restored.heads.score_head.weight, weight, rtol=0, atol=0)


def test_scorer_trainer_preflight_fails_before_opening_loaders(asset_paths, tmp_path, monkeypatch):
    output = tmp_path / "preflight_run"
    trainer = _make_trainer(asset_paths, output)
    loaders = Mock(side_effect=AssertionError("preflight must precede loader construction"))
    monkeypatch.setattr(trainer, "_build_loaders", loaders)
    with pytest.raises(RuntimeError, match="Dataset preflight failed") as error:
        trainer.fit()
    message = str(error.value)
    assert "[candidates:gn]" in message and "[labels:gn]" in message and "[raw]" in message
    assert "0000" in message and "genre fetch" in message
    loaders.assert_not_called()
    assert not list(output.iterdir()) and not trainer.optimizer.state


class _FrameRecordingScorer(BaseScorer):
    name = "frame-recorder"

    def __init__(self):
        self.calls = []

    def _score_pure_frame(self, poses_15d, context):
        frame_id = context["frame_id"]
        assert context["obs"].frame_id == frame_id
        assert poses_15d.shape[1] == 15
        self.calls.append((frame_id, poses_15d.copy()))
        return 10 * frame_id + poses_15d[:, 12]


def test_inferencer_scores_physical_frames_once_and_atomically_exports_shards_and_meta(
    tmp_path, asset_paths, grasp_rows, rgbd_frame, monkeypatch
):
    scene_id = 100
    _save_raw_scene(asset_paths, rgbd_frame(scene_id=scene_id), frame_count=3)
    empty = grasp_rows[:0]
    rows = grasp_rows.copy()
    rows[:, 13] = np.arange(len(rows), dtype=np.float32) / 16
    detector_shards = {
        "gn": _shard(rows[:2], empty, rows[2:3], empty, rows[3:4]),
        "eg": _shard(rows[4:5], empty, rows[3:5], empty, rows[5:6]),
    }
    store = ShardStore(asset_paths)
    for detector, shard in detector_shards.items():
        store.save_scene(detector, CAMERA, "test", scene_id, shard)

    read_frames = []
    read_frame = GraspNet1BBackend.load_frame_observation

    def observe(backend, sid, fid, camera, **kwargs):
        read_frames.append((sid, fid, camera))
        return read_frame(backend, sid, fid, camera, **kwargs)

    monkeypatch.setattr(GraspNet1BBackend, "load_frame_observation", observe)
    scorer = _FrameRecordingScorer()
    out = tmp_path / "inference"
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixture checkpoint")
    options = ScoreOptions(
        scenes=[scene_id],
        frames=[0, 1, 2],
        paths=asset_paths,
        prefetch_workers=1,
        checkpoint_path=checkpoint,
    )
    renames = []
    replace = os.replace

    def record_atomic_replace(source, target):
        src, dst = Path(source), Path(target)
        if dst.is_relative_to(out):
            assert src.parent == dst.parent and src != dst
            assert src.is_file() and not dst.exists()
            if dst.suffix == ".npz":
                with np.load(src, allow_pickle=False) as archive:
                    assert set(archive.files) == {"scores", "offsets", "scored_frames"}
                    assert archive["offsets"][-1] == len(archive["scores"])
            else:
                assert json.loads(src.read_text(encoding="utf-8"))["scorer_name"] == scorer.name
            renames.append(dst)
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", record_atomic_replace)
        files = score_detectors_frame_major(
            scorer, ["gn", "eg"], CAMERA, output_root=out, options=options
        )

    assert read_frames == [(100, 0, CAMERA), (100, 2, CAMERA)]
    assert [frame for frame, _ in scorer.calls] == [0, 2]
    for frame, poses in scorer.calls:
        expected = np.concatenate([detector_shards[det].frame(frame) for det in ("gn", "eg")])
        np.testing.assert_array_equal(poses, expected[:, 1:16])
    paths = {det: out / det / CAMERA / "test" / "scene_0100.npz" for det in ("gn", "eg")}
    assert files == {det: [path] for det, path in paths.items()}
    expected_scores = {
        "gn": [0, 1 / 16, 20 + 2 / 16, 0],
        "eg": [4 / 16, 20 + 3 / 16, 20 + 4 / 16, 0],
    }
    for det, path in paths.items():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(
                data["scores"], np.array(expected_scores[det], np.float32), strict=True
            )
            np.testing.assert_array_equal(
                data["offsets"], detector_shards[det].offsets, strict=True
            )
            np.testing.assert_array_equal(
                data["scored_frames"], np.array([0, 1, 2], dtype=np.int32), strict=True
            )
    meta_path = out / "score_meta.json"
    assert renames[-1] == meta_path and set(renames) == {*paths.values(), meta_path}
    assert not list(out.rglob("*.tmp"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (meta["dataset"], meta["scorer_name"], meta["mode"]) == (
        "graspnet1b",
        scorer.name,
        "analytic",
    )
    assert (meta["camera"], meta["split"], meta["shard_split"]) == (CAMERA, "test", "test")
    assert meta["detectors"] == ["gn", "eg"] and meta["scored_scenes"] == 1
    assert meta["total_frames_scored"] == 2 and meta["total_grasps"] == 6
    assert meta["checkpoint_path"] == str(checkpoint)
    assert meta["checkpoint_size_bytes"] == checkpoint.stat().st_size
    assert meta["amp"] == "off" and meta["amp_active"] is False

    assert (
        score_detectors_frame_major(scorer, ["gn", "eg"], CAMERA, output_root=out, options=options)
        == files
    )
    assert len(scorer.calls) == len(read_frames) == 2
    cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert cached_meta["scored_scenes"] == 0 and cached_meta["skipped_cached_detector_scenes"] == 2


def test_inferencer_guards_checkpoint_identity_in_single_scores_dir(
    tmp_path, asset_paths, grasp_rows, rgbd_frame, monkeypatch
):
    _save_raw_scene(asset_paths, rgbd_frame(scene_id=100), frame_count=1)
    ShardStore(asset_paths).save_scene("gn", CAMERA, "test", 100, _shard(grasp_rows))
    scorer = _FrameRecordingScorer()
    checkpoint = tmp_path / "original.pt"
    checkpoint.write_bytes(b"original checkpoint")
    scores_dir = tmp_path / "single-scores"
    options = ScoreOptions(
        scenes=[100], frames=[0], paths=asset_paths, prefetch_workers=1, checkpoint_path=checkpoint
    )
    write_shard = Mock(wraps=save_score_shard)
    monkeypatch.setattr(inferencer, "save_score_shard", write_shard)

    def score(options):
        return score_detectors_frame_major(
            scorer, ["gn"], CAMERA, output_dirs={"gn": scores_dir}, options=options
        )

    score_file = scores_dir / "scene_0100.npz"
    meta_path = scores_dir / "score_meta.json"
    assert score(options) == {"gn": [score_file]}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["checkpoint_path"] == str(checkpoint)
    assert meta["checkpoint_size_bytes"] == checkpoint.stat().st_size
    assert meta["scored_scenes"] == 1
    original_shard = score_file.read_bytes()
    write_shard.reset_mock()
    scorer.calls.clear()

    assert score(options) == {"gn": [score_file]}
    write_shard.assert_not_called()
    assert not scorer.calls
    cached_meta = meta_path.read_bytes()
    assert json.loads(cached_meta)["skipped_cached_detector_scenes"] == 1

    other_checkpoint = tmp_path / "replacement.pt"
    other_checkpoint.write_bytes(b"updated checkpoint!")
    changed = replace(options, checkpoint_path=other_checkpoint)
    with pytest.raises(FileExistsError, match="different identity.*overwrite=True"):
        score(changed)
    write_shard.assert_not_called()
    assert not scorer.calls
    assert score_file.read_bytes() == original_shard
    assert meta_path.read_bytes() == cached_meta

    assert score(replace(changed, overwrite=True)) == {"gn": [score_file]}
    write_shard.assert_called_once()
    assert [frame for frame, _ in scorer.calls] == [0]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["checkpoint_path"] == str(other_checkpoint)
    assert meta["scored_scenes"] == 1 and meta["skipped_cached_detector_scenes"] == 0


def test_score_shard_atomic_replace_failure_preserves_previous_archive(tmp_path, monkeypatch):
    target = tmp_path / "scene.npz"
    save_score_shard(target, np.array([0.1, 0.3]), np.array([0, 2]))
    before = target.read_bytes()
    replace = os.replace

    def fail_for_target(src, dst):
        if Path(dst) == target:
            raise OSError("simulated publication failure")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_for_target)
    with pytest.raises(OSError, match="simulated publication failure"):
        save_score_shard(target, np.array([1.0, 2.0]), np.array([0, 2]))
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]


def test_inferencer_recomputes_cached_scores_with_mismatched_frame_offsets(
    tmp_path, asset_paths, grasp_rows, rgbd_frame
):
    _save_raw_scene(asset_paths, rgbd_frame(scene_id=100), frame_count=1)
    shard = _shard(grasp_rows)
    ShardStore(asset_paths).save_scene("gn", CAMERA, "test", 100, shard)
    root = tmp_path / "inference"
    score_file = root / "gn" / CAMERA / "test" / "scene_0100.npz"
    wrong_offsets = shard.offsets.copy()
    wrong_offsets[1] = 0
    save_score_shard(score_file, np.zeros(shard.num_grasps), wrong_offsets, scored_frames=[0])
    scorer = _FrameRecordingScorer()
    score_detectors_frame_major(
        scorer,
        ["gn"],
        CAMERA,
        output_root=root,
        options=ScoreOptions(scenes=[100], frames=[0], paths=asset_paths, prefetch_workers=1),
    )
    with np.load(score_file, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["offsets"], shard.offsets)
        np.testing.assert_array_equal(data["scores"], grasp_rows[:, 13])
    assert len(scorer.calls) == 1


def test_l1_fast_gc6d_normalizes_full_frame_before_background_filter():
    from genre.engine.evaluator import evaluate_scene_shard_alphas_l1
    from genre.kernels.ap_eval._fusion import winsorized_zscore_1d

    # 3 grasps: index 0 is kept instance 0, index 1 is kept instance 1, index 2 is background (-1).
    grasps = np.zeros((3, 17), dtype=np.float32)
    grasps[:, 0] = [0.2, 0.3, 10.0]  # Background outlier shifts full-frame Z-score!
    grasps[:, 1] = 0.12  # Within GC6D max_width=0.14
    grasps[:, 4:13] = np.eye(3, dtype=np.float32).reshape(1, 9)
    grasps[0, 13:16] = [0.0, 0.0, 0.5]
    grasps[1, 13:16] = [0.2, 0.0, 0.5]
    grasps[2, 13:16] = [5.0, 5.0, 5.0]
    shard = SceneShard(grasps=grasps, offsets=np.array([0, 3], dtype=np.int32))
    labels = LabelShard(
        mu_min=np.array([0.2, 0.8, 0.2], dtype=np.float32),
        collision=np.zeros(3, dtype=bool),
        empty=np.array([False, False, True], dtype=bool),
        object_id=np.array([0, 1, -1], dtype=np.int8),
    )
    # Full-frame Z-score makes idx 0 strictly beat idx 1 at alpha=0.5 (unlike post-filter Z-score,
    # where raw=[-1, +1] and pred=[+1, -1] would tie at 0.0 and preserve input order or raw order).
    pred = np.array([0.5, 0.2, -10.0], dtype=np.float32)
    z_det = winsorized_zscore_1d(grasps[:, 0])
    z_pred = winsorized_zscore_1d(pred)
    assert float(0.5 * z_det[0] + 0.5 * z_pred[0]) > float(0.5 * z_det[1] + 0.5 * z_pred[1])
    z_det_filt = winsorized_zscore_1d(grasps[:2, 0])
    z_pred_filt = winsorized_zscore_1d(pred[:2])
    assert float(0.5 * z_det_filt[0] + 0.5 * z_pred_filt[0]) == pytest.approx(
        float(0.5 * z_det_filt[1] + 0.5 * z_pred_filt[1])
    )
    out = evaluate_scene_shard_alphas_l1(
        shard,
        labels,
        pred,
        alphas=[0.0, 0.5, 1.0],
        max_width=0.14,
        filter_negative_obj_id=True,
    )
    # At alpha=0.0, idx 1 (raw=0.3, mu=0.8) ranks first -> AP@0.2 is 0.0.
    assert out[0, 0, 0, 0] == 0.0
    # At alpha=0.5 and 1.0, idx 0 (mu=0.2) ranks first -> AP@0.2 is 1.0.
    assert out[1, 0, 0, 0] == 1.0
    assert out[2, 0, 0, 0] == 1.0
    # Only 2 non-background grasps survive, so top-2 at mu=1.2 has precision 1.0 (not 3/2).
    assert out[0, 0, 1, 5] == 1.0
    assert out[0, 0, 2, 5] == pytest.approx(2.0 / 3.0)


def test_synchronized_dataset_delegates_observation_loading_to_third_party_backend(asset_paths):
    from genre.core.registry import DATASET_REGISTRY, register_dataset
    from genre.core.types import DatasetSpec
    from genre.datasets.base import BaseDatasetBackend
    from genre.datasets.obs import FrameObservation

    name = "custom3d_loader"
    calls = []
    assert name not in DATASET_REGISTRY
    try:

        @register_dataset(name)
        class Custom3DBackend(BaseDatasetBackend):
            spec = DatasetSpec(name, "Custom 3D", ("realsense",), ("train",), 1, True)

            def scene_ids(self, split="test"):
                return [0]

            def load_frame_observation(self, scene_id, frame_id, camera, *, scene_poses_cache=None):
                calls.append((scene_id, frame_id, camera))
                return FrameObservation(
                    scene_id=scene_id,
                    frame_id=frame_id,
                    camera=camera,
                    depth=np.full((4, 4), 500, dtype=np.uint16),
                    seg_mask=np.zeros((4, 4), dtype=np.uint8),
                    dataset=name,
                )

            def check_assets(self, **kwargs):
                raise NotImplementedError

            def evaluate_scores(self, **kwargs):
                raise NotImplementedError

        store = ShardStore(asset_paths, dataset=name)
        grasps = np.zeros((2, 17), dtype=np.float32)
        grasps[:, 1:4] = [0.05, 0.02, 0.02]
        grasps[:, 4:13] = np.eye(3, dtype=np.float32).ravel()
        grasps[:, 15] = 0.5
        store.save_scene("gn", "realsense", "train", 0, SceneShard.from_frames([grasps]))
        store.save_labels(
            "gn",
            "realsense",
            0,
            LabelShard([0.2, 0.4], [False, False], [False, False], [0, 0]),
            split="train",
        )
        ds = SynchronizedScorerDataset(
            ["gn"],
            "realsense",
            scenes=[0],
            config=SamplerConfig(
                dataset=name, split="train", preload_shards="off", c2_augment=False
            ),
            paths=asset_paths,
        )
        sample = ds[0]
        assert calls == [(0, 0, "realsense")]
        assert sample.dataset == name and sample.obs.dataset == name
    finally:
        DATASET_REGISTRY.pop(name, None)
