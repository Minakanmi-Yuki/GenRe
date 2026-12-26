"""Internal setup, preflight, loader, RNG, and checkpoint helpers for `ScorerTrainer`."""

from __future__ import annotations

import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from genre.core.paths import AssetPaths, parse_scenes
from genre.core.registry import get_dataset
from genre.core.types import ProtocolSpec, TrainSourceSpec
from genre.datasets.preflight import assert_assets_ready, check_protocol_assets
from genre.engine.sampler import (
    MultiSourceScorerDataset,
    SamplerConfig,
    SceneWindowBatchSampler,
    SynchronizedScorerDataset,
    WeightedMultiSourceBatchSampler,
    collate_frame_samples,
)
from genre.kernels.runtime import dataloader_worker_init_fn, resolve_mp_context
from genre.models.base import TorchScorer

_NO_DECAY_MODULE_TYPES = (
    nn.Embedding,
    nn.LayerNorm,
    nn.GroupNorm,
    nn.modules.batchnorm._BatchNorm,
)
_NO_DECAY_NAME_SUBSTRINGS = ("pos_embed", "shell_pos", "tier_embedding", "film")


def resolve_amp(amp: str, device: torch.device) -> tuple[bool, torch.dtype | None]:
    """Resolve `(amp_enabled, autocast_dtype)` for the target device."""
    mode = amp.strip().lower()
    if mode not in ("auto", "bf16", "fp16", "off"):
        raise ValueError(f"Unknown amp mode {amp!r}; expected 'auto'|'bf16'|'fp16'|'off'.")
    if device.type != "cuda" or mode == "off":
        return False, None
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if mode == "bf16":
        if not bf16_ok:
            raise RuntimeError("amp='bf16' requested, but CUDA device lacks bfloat16 support.")
        return True, torch.bfloat16
    if mode == "fp16":
        return True, torch.float16
    return True, (torch.bfloat16 if bf16_ok else torch.float16)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create linear-warmup + cosine-decay LR scheduler."""
    min_ratio = min(1.0, max(0.0, float(min_lr) / max(float(base_lr), 1e-12)))
    tot = max(1, int(total_steps))
    warm = max(0, min(int(warmup_steps), tot - 1))

    def _lr_lambda(step: int) -> float:
        if warm > 0 and step < warm:
            return float(step + 1) / float(warm)
        if tot <= warm:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warm) / float(max(tot - warm, 1))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def configure_obj_head_grad(module: nn.Module, lambda_obj_id: float) -> None:
    """Freeze `*.obj_head.*` when `lambda_obj_id <= 0.0`, else unfreeze."""
    enable = float(lambda_obj_id) > 0.0
    for name, param in module.named_parameters():
        if name.startswith("obj_head.") or ".obj_head." in name:
            param.requires_grad_(enable)


def build_optimizer_param_groups(
    module: nn.Module,
    weight_decay: float,
    *,
    lr: float | None = None,
) -> list[dict[str, Any]]:
    """Split trainable parameters into `decay` and `no_decay` AdamW parameter groups."""
    no_decay_ids = {
        id(p)
        for mod in module.modules()
        if isinstance(mod, _NO_DECAY_MODULE_TYPES)
        for p in mod.parameters(recurse=False)
    }
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = (
            param.ndim < 2
            or id(param) in no_decay_ids
            or any(tok in lname for tok in _NO_DECAY_NAME_SUBSTRINGS)
        )
        (no_decay if is_no_decay else decay).append(param)

    groups: list[dict[str, Any]] = []
    for params, wd in ((decay, float(weight_decay)), (no_decay, 0.0)):
        if params:
            entry: dict[str, Any] = {"params": params, "weight_decay": wd}
            if lr is not None:
                entry["lr"] = float(lr)
            groups.append(entry)
    return groups


def create_adamw(
    param_groups: list[dict[str, Any]],
    lr: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Instantiate AdamW preferring `fused`, then `foreach`, then default."""
    kwargs: dict[str, Any] = {"lr": float(lr)}
    if device.type == "cuda":
        for opt_flag in ({"fused": True}, {"foreach": True}, {}):
            try:
                return torch.optim.AdamW(param_groups, **opt_flag, **kwargs)
            except (RuntimeError, ValueError, TypeError):
                continue
    return torch.optim.AdamW(param_groups, **kwargs)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and optional CUDA RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: Any) -> None:
    """Restore RNG states saved by `capture_rng_state` when present."""
    if not isinstance(state, dict):
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    cuda_state = state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def check_train_val_overlap(
    train_scenes: list[int],
    val_scenes: list[int] | None,
) -> None:
    """Raise `ValueError` when training and validation scenes overlap."""
    if not val_scenes:
        return
    overlap = sorted({int(s) for s in train_scenes} & {int(s) for s in val_scenes})
    if overlap:
        raise ValueError(f"Train/validation scene leakage detected: {overlap}")


def _check_privileged_cad_assets(
    priv_objective: nn.Module,
    paths: AssetPaths,
    cam: str,
    train_scenes: list[int],
    *,
    dataset: str = "graspnet1b",
) -> None:
    ds = dataset.strip().lower()
    caches = getattr(priv_objective, "caches", None)
    cache = caches.get(ds) if isinstance(caches, dict) else getattr(priv_objective, "cache", None)
    scene_path_fn = getattr(cache, "scene_path", None)
    if callable(scene_path_fn):
        all_cached = all(
            (p := Path(scene_path_fn(cam, int(sid)))).is_file() and p.stat().st_size > 0
            for sid in train_scenes
        )
        if all_cached:
            return
    ds_root = paths.dataset_root(ds)
    can_autobuild_fn = getattr(cache, "_can_autobuild", None)
    can_autobuild = (
        bool(can_autobuild_fn()) if callable(can_autobuild_fn) else (ds_root / "models").is_dir()
    )
    if can_autobuild:
        ensure_fn = getattr(cache, "ensure_scenes", None)
        if callable(ensure_fn):
            ensure_fn(cam, train_scenes)
        return
    cad_hint = getattr(cache, "cad_hint", None) or str(ds_root / "models")
    raise RuntimeError(
        f"Privileged CAD distillation assets missing for {ds}: neither complete Amodal CAD cache "
        f"files nor {cad_hint} were found for {len(train_scenes)} train scene(s)."
    )


def run_train_preflight(
    cfg: Any,
    paths: AssetPaths,
    cam: str,
    priv_objective: nn.Module | None,
) -> None:
    """Run train/val overlap check, dataset preflight (`require_sdf=False`), and CAD check."""
    del cam
    sources = cfg.resolved_sources()
    resolved: list[tuple[TrainSourceSpec, list[int]]] = []
    for src in sources:
        backend = get_dataset(src.dataset, paths=paths)
        src_scenes = (
            backend.scene_ids("train")
            if src.scenes is None
            else parse_scenes(src.scenes, split="train")
        )
        resolved.append((src, src_scenes))
    if len(resolved) == 1:
        check_train_val_overlap(resolved[0][1], cfg.val_scenes)
    if cfg.skip_preflight:
        return
    concrete_sources = tuple(
        TrainSourceSpec(
            dataset=src.dataset,
            camera=src.camera,
            detectors=src.detectors,
            scenes=tuple(str(sid) for sid in src_scenes),
            weight=src.weight,
        )
        for src, src_scenes in resolved
    )
    proto = ProtocolSpec(
        name="train_preflight",
        description="",
        camera=concrete_sources[0].camera,
        train_dataset=concrete_sources[0].dataset,
        train_detectors=tuple(cfg.train_detectors),
        train_sources=concrete_sources,
    )
    reports = check_protocol_assets(
        proto,
        paths,
        check_train=True,
        check_eval=False,
        require_sdf=False,
    )
    assert_assets_ready(reports)
    if priv_objective is not None:
        for src, src_scenes in resolved:
            _check_privileged_cad_assets(
                priv_objective, paths, src.camera, src_scenes, dataset=src.dataset
            )


def _make_sampler_config(
    cfg: Any,
    dataset: str,
    *,
    nw: int,
    vox_spec: tuple[float, float, str] | None,
    release_raw: bool,
    preload_shards: str,
    max_preload_gb: float = 16.0,
) -> SamplerConfig:
    return SamplerConfig(
        dataset=dataset,
        split="train",
        candidates_per_frame=cfg.candidates_per_frame,
        max_candidates_per_detector=cfg.max_candidates_per_detector,
        sampling=cfg.sampling,
        tau_mu=cfg.criterion.tau_mu,
        c2_augment=cfg.c2_augment,
        preload_shards=preload_shards,
        max_preload_gb=max_preload_gb,
        precompute_obs=(nw == 0 and vox_spec is None),
        precompute_voxel_spec=vox_spec,
        release_raw_arrays=release_raw,
        seed=cfg.seed,
    )


def build_train_val_loaders(
    scorer: TorchScorer,
    cfg: Any,
    paths: AssetPaths,
    cam: str,
    nw: int,
) -> tuple[
    SynchronizedScorerDataset | MultiSourceScorerDataset,
    DataLoader,
    DataLoader | None,
    SceneWindowBatchSampler | WeightedMultiSourceBatchSampler | None,
    torch.Generator | None,
]:
    """Construct synchronized single- or multi-source training and optional validation loaders."""
    del cam
    vox_spec = scorer.obs_voxel_precompute_spec()
    release_raw = not bool(scorer.requires_raw_depth())
    loader_kwargs: dict[str, Any] = {
        "num_workers": nw,
        "persistent_workers": nw > 0,
        "prefetch_factor": (2 if nw > 0 else None),
        "multiprocessing_context": resolve_mp_context(prefer_fork=True) if nw > 0 else None,
        "worker_init_fn": dataloader_worker_init_fn if nw > 0 else None,
        "collate_fn": collate_frame_samples,
    }
    sources = cfg.resolved_sources()
    if len(sources) > 1:
        ordered_union = list(dict.fromkeys(d for src in sources for d in src.detectors))
        detector_id_map = {det: idx for idx, det in enumerate(ordered_union)}
        preload_mode = str(cfg.preload_shards).strip().lower()
        max_gb = 16.0
        used_gb = 0.0
        sub_datasets: list[SynchronizedScorerDataset] = []
        for src in sources:
            remaining_gb = max(0.0, max_gb - used_gb)
            eff_preload = (
                "off" if (preload_mode == "auto" and used_gb >= max_gb) else cfg.preload_shards
            )
            sub_cfg = _make_sampler_config(
                cfg,
                src.dataset,
                nw=nw,
                vox_spec=vox_spec,
                release_raw=release_raw,
                preload_shards=eff_preload,
                max_preload_gb=max_gb if preload_mode == "on" else remaining_gb,
            )
            src_scenes = parse_scenes(src.scenes, split="train") if src.scenes is not None else None
            sub_ds = SynchronizedScorerDataset(
                list(src.detectors),
                src.camera,
                scenes=src_scenes,
                config=sub_cfg,
                paths=paths,
                detector_id_map=detector_id_map,
            )
            used_gb += sub_ds.bank_total_bytes / float(1024**3)
            sub_datasets.append(sub_ds)
        multi_ds = MultiSourceScorerDataset(sub_datasets, weights=[src.weight for src in sources])
        batch_sampler = WeightedMultiSourceBatchSampler(
            multi_ds.source_ranges,
            multi_ds.weights,
            batch_size=cfg.frames_per_step,
            seed=cfg.seed,
        )
        train_loader = DataLoader(multi_ds, batch_sampler=batch_sampler, **loader_kwargs)
        return multi_ds, train_loader, None, batch_sampler, None

    src0 = sources[0]
    src0_scenes = parse_scenes(src0.scenes, split="train") if src0.scenes is not None else None
    train_cfg = _make_sampler_config(
        cfg,
        src0.dataset,
        nw=nw,
        vox_spec=vox_spec,
        release_raw=release_raw,
        preload_shards=cfg.preload_shards,
    )
    train_ds = SynchronizedScorerDataset(
        list(src0.detectors), src0.camera, scenes=src0_scenes, config=train_cfg, paths=paths
    )
    scene_sampler: SceneWindowBatchSampler | None = None
    shuffle_gen: torch.Generator | None = None
    if train_ds.is_preloaded:
        shuffle_gen = torch.Generator().manual_seed(cfg.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.frames_per_step,
            shuffle=True,
            generator=shuffle_gen,
            **loader_kwargs,
        )
    else:
        scene_sampler = SceneWindowBatchSampler(
            train_ds.keys, batch_size=cfg.frames_per_step, window_scenes=12, seed=cfg.seed
        )
        train_loader = DataLoader(train_ds, batch_sampler=scene_sampler, **loader_kwargs)

    val_loader: DataLoader | None = None
    if cfg.val_scenes:
        val_cfg = SamplerConfig(
            dataset=src0.dataset,
            split="train",
            sampling="uniform",
            tau_mu=cfg.criterion.tau_mu,
            c2_augment=False,
            preload_shards="off",
            precompute_obs=(vox_spec is None),
            precompute_voxel_spec=vox_spec,
            release_raw_arrays=release_raw,
            seed=cfg.seed + 999,
        )
        val_ds = SynchronizedScorerDataset(
            cfg.val_detectors or list(src0.detectors),
            src0.camera,
            scenes=cfg.val_scenes,
            config=val_cfg,
            paths=paths,
        )
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds, batch_size=1, shuffle=False, collate_fn=collate_frame_samples
            )
    return train_ds, train_loader, val_loader, scene_sampler, shuffle_gen


def save_epoch_checkpoints(
    trainer: Any,
    epoch: int,
    record: dict[str, Any],
    *,
    is_best: bool,
    best_ndcg: float,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
) -> None:
    """Persist `latest.pt`, optional `best.pt`, periodic `epoch_XXXX.pt`, and `final.pt`."""
    cfg_dict = asdict(trainer.cfg)
    best_metric_name = "val_ndcg50" if "val_ndcg50" in record else "train_ndcg50"
    resumable_extra: dict[str, Any] = {
        "epoch": epoch,
        "best_ndcg": best_ndcg,
        "best_metric_name": best_metric_name,
        "config": cfg_dict,
        "metrics": record,
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": trainer.scaler.state_dict(),
        "rng_state": capture_rng_state(),
    }
    if trainer.priv_objective is not None:
        resumable_extra["priv_state_dict"] = trainer.priv_objective.state_dict()
    trainer.scorer.save_checkpoint(trainer.output_dir / "latest.pt", extra=resumable_extra)
    if is_best:
        trainer.scorer.save_checkpoint(
            trainer.output_dir / "best.pt",
            extra={
                "epoch": epoch,
                "best_metric_name": best_metric_name,
                "config": cfg_dict,
                "metrics": record,
            },
        )
    if trainer.cfg.save_every_epochs > 0 and (epoch % int(trainer.cfg.save_every_epochs) == 0):
        trainer.scorer.save_checkpoint(
            trainer.output_dir / f"epoch_{epoch:04d}.pt", extra=resumable_extra
        )
    if epoch == trainer.cfg.epochs:
        trainer.scorer.save_checkpoint(
            trainer.output_dir / "final.pt",
            extra={"epoch": epoch, "config": cfg_dict, "metrics": record},
        )
