"""Generalist multi-detector trainer for GenRe's trainable 6-DoF grasp scorers."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.types import TrainSourceSpec
from genre.engine._trainer_setup import (
    build_optimizer_param_groups,
    build_train_val_loaders,
    build_warmup_cosine_scheduler,
    check_train_val_overlap,
    configure_obj_head_grad,
    create_adamw,
    resolve_amp,
    restore_rng_state,
    run_train_preflight,
    save_epoch_checkpoints,
)
from genre.engine.losses import (
    CriterionConfig,
    FrameLabels,
    ScorerCriterion,
    SupervisionTargets,
    build_supervision_targets_with_rank,
    ndcg_at_k_tensor,
)
from genre.engine.run_logger import RunLogger, format_duration, truncate_jsonl_by_epoch
from genre.engine.sampler import (
    FrameTrainingSample,
    MultiSourceScorerDataset,
    SceneWindowBatchSampler,
    SynchronizedScorerDataset,
    WeightedMultiSourceBatchSampler,
)
from genre.kernels.runtime import get_cuda_device_caps, resolve_num_workers, seed_everything
from genre.models.base import TorchScorer

__all__ = ["ScorerTrainer", "TrainConfig", "configure_obj_head_grad"]


@dataclass
class TrainConfig:
    """Configuration for multi-detector Generalist Scorer training."""

    train_detectors: list[str]
    dataset: str = "graspnet1b"
    camera: str = "realsense"
    train_scenes: list[int] | None = None
    train_sources: list[TrainSourceSpec] | None = None
    train_center_t_norm: bool | None = None
    val_detectors: list[str] | None = None
    val_scenes: list[int] | None = None
    epochs: int = 80
    frames_per_step: int = 2
    grad_accum_steps: int = 1
    candidates_per_frame: int | None = 1024
    max_candidates_per_detector: int | None = None
    sampling: str = "cyclic"
    c2_augment: bool = True
    preload_shards: str = "auto"
    lr: float = 3e-4
    min_lr: float = 3e-6
    warmup_epochs: int = 1
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    amp: str = "auto"
    num_workers: int | str = "auto"
    save_every_epochs: int = 5
    log_every_steps: int = 100
    tensorboard: bool = False
    resume: str | None = None
    max_steps_per_epoch: int | None = None
    max_val_batches: int | None = None
    seed: int = 42
    skip_preflight: bool = False
    criterion: CriterionConfig = field(default_factory=CriterionConfig)

    def __post_init__(self) -> None:
        self.train_detectors = [
            str(d).strip().lower() for d in self.train_detectors if str(d).strip()
        ]
        if self.train_sources is not None:
            self.train_sources = list(self.train_sources)
            if not self.train_sources:
                raise ValueError("TrainConfig.train_sources must be non-empty when provided.")
            for src in self.train_sources:
                if not isinstance(src, TrainSourceSpec) or not src.detectors:
                    raise ValueError(
                        "Each TrainConfig.train_sources entry must be a TrainSourceSpec "
                        "with non-empty detectors."
                    )
            if not self.train_detectors:
                self.train_detectors = list(
                    dict.fromkeys(d for src in self.train_sources for d in src.detectors)
                )
        if not self.train_detectors:
            raise ValueError("TrainConfig.train_detectors must be non-empty.")
        self.dataset = self.dataset.strip().lower()
        self.sampling = str(self.sampling).strip().lower()
        self.amp = str(self.amp).strip().lower()
        _validate_train_config_ranges(self)

    def resolved_sources(self) -> tuple[TrainSourceSpec, ...]:
        """Return explicit `train_sources`, or synthesize a single-source tuple."""
        if self.train_sources:
            return tuple(self.train_sources)
        sc = tuple(str(s) for s in self.train_scenes) if self.train_scenes is not None else None
        return (
            TrainSourceSpec(
                dataset=self.dataset,
                camera=self.camera,
                detectors=tuple(self.train_detectors),
                scenes=sc,
                weight=1.0,
            ),
        )

    def resolved_datasets(self) -> tuple[str, ...]:
        """Return ordered unique dataset names across `resolved_sources()`."""
        return tuple(dict.fromkeys(src.dataset for src in self.resolved_sources()))


def _validate_train_config_ranges(cfg: TrainConfig) -> None:
    if cfg.epochs < 1 or cfg.frames_per_step < 1 or cfg.grad_accum_steps < 1:
        raise ValueError("epochs, frames_per_step, and grad_accum_steps must be >= 1.")
    if cfg.lr <= 0.0 or cfg.min_lr < 0.0 or cfg.warmup_epochs < 0:
        raise ValueError("Invalid learning rate or warmup_epochs.")
    if cfg.sampling not in ("cyclic", "stratified", "uniform"):
        raise ValueError(f"Unsupported sampling mode: {cfg.sampling!r}")
    if cfg.amp not in ("auto", "bf16", "fp16", "off"):
        raise ValueError(f"Unsupported amp mode: {cfg.amp!r}")
    if cfg.candidates_per_frame is not None and cfg.candidates_per_frame < 1:
        raise ValueError("candidates_per_frame must be None or >= 1.")
    if cfg.max_candidates_per_detector is not None and cfg.max_candidates_per_detector < 1:
        raise ValueError("max_candidates_per_detector must be None or >= 1.")
    if cfg.train_sources and len(cfg.train_sources) > 1:
        if cfg.train_scenes is not None:
            raise ValueError(
                "TrainConfig.train_scenes cannot be set with multi-source train_sources; "
                "specify per-source scenes inside each TrainSourceSpec."
            )
        if cfg.val_scenes:
            raise ValueError("TrainConfig.val_scenes is not supported with multi-source training.")
    elif cfg.train_scenes is not None:
        check_train_val_overlap(cfg.train_scenes, cfg.val_scenes)


@dataclass
class _PreparedFrame:
    mu_t: Tensor
    mu_ex_t: Tensor | None
    col_t: Tensor
    emp_t: Tensor
    obj_t: Tensor | None
    det_t: Tensor
    ndcg_mode: str
    eff_primary_mode: str
    primary_targets: SupervisionTargets
    rank_targets: SupervisionTargets


@dataclass
class _EpochState:
    epoch: int
    total_epochs: int
    steps_per_epoch: int
    t0: float
    t_win: float
    loss_sum: float = 0.0
    score_loss_sum: float = 0.0
    ndcg_sum: float = 0.0
    cand_sum: float = 0.0
    frame_sum: float = 0.0
    steps: int = 0
    win_cand_sum: float = 0.0
    win_frame_sum: float = 0.0
    win_steps: int = 0
    last_logged_step: int = 0


class ScorerTrainer:
    """Trains any `TorchScorer` (`mode='trainable'`) with `ScorerCriterion` and preflight checks."""

    def __init__(
        self,
        scorer: TorchScorer,
        config: TrainConfig,
        output_dir: str | Path,
        *,
        paths: AssetPaths | None = None,
        run_logger: RunLogger | None = None,
    ) -> None:
        if scorer.mode != "trainable":
            raise ValueError(
                f"Scorer {scorer.name!r} has mode={scorer.mode!r}; expected 'trainable'."
            )
        self.scorer = scorer
        self.cfg = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.paths = paths or load_paths()
        self.run_logger = run_logger
        self.criterion = ScorerCriterion(config.criterion).to(scorer.device)
        configure_obj_head_grad(self.scorer, config.criterion.lambda_obj_id)
        sources = config.resolved_sources()
        datasets = config.resolved_datasets()
        if hasattr(self.scorer, "train_center_t_norm"):
            if config.train_center_t_norm is not None:
                self.scorer.train_center_t_norm = bool(config.train_center_t_norm)
            elif len(sources) > 1:
                self.scorer.train_center_t_norm = True
        self.priv_objective: nn.Module | None = self.scorer.build_privileged_objective(
            paths=self.paths,
            camera=normalize_camera(sources[0].camera),
            dataset=datasets[0],
            datasets=datasets,
        )
        if self.priv_objective is not None:
            self.priv_objective.to(scorer.device)

        self._init_optimizer()
        self._amp_on, self._amp_dtype = resolve_amp(self.cfg.amp, self.scorer.device)
        self._use_scaler = bool(
            self._amp_on and self._amp_dtype == torch.float16 and self.scorer.device.type == "cuda"
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self._use_scaler)
        self._clip_foreach_supported = self.scorer.device.type == "cuda"

    def _init_optimizer(self) -> None:
        groups = build_optimizer_param_groups(
            self.scorer, weight_decay=self.cfg.weight_decay, lr=self.cfg.lr
        )
        if self.priv_objective is not None:
            groups.extend(
                build_optimizer_param_groups(
                    self.priv_objective, weight_decay=self.cfg.weight_decay, lr=self.cfg.lr
                )
            )
        self._trainable_params = [p for group in groups for p in group["params"]]
        if not self._trainable_params:
            raise ValueError(f"Scorer {self.scorer.name!r} has no trainable parameters.")
        self.optimizer = create_adamw(groups, self.cfg.lr, self.scorer.device)

    def _log(self, msg: str) -> None:
        if self.run_logger is not None:
            self.run_logger.info(msg, stage="train")
        else:
            print(f"[train] {msg}", flush=True)

    def _run_preflight(self, cam: str) -> None:
        run_train_preflight(self.cfg, self.paths, cam, self.priv_objective)

    def _build_loaders(
        self, cam: str, nw: int
    ) -> tuple[
        SynchronizedScorerDataset | MultiSourceScorerDataset,
        DataLoader,
        DataLoader | None,
        SceneWindowBatchSampler | WeightedMultiSourceBatchSampler | None,
        torch.Generator | None,
    ]:
        return build_train_val_loaders(self.scorer, self.cfg, self.paths, cam, nw)

    def _init_tb_writer(self) -> Any:
        if not self.cfg.tensorboard:
            return None
        tb_dir = (
            (self.run_logger.exp_dir / "tb")
            if self.run_logger is not None
            else (self.output_dir / "tb")
        )
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir=str(tb_dir))
            self._log(f"TensorBoard logging enabled -> {tb_dir}")
            return writer
        except ImportError as exc:
            self._log(f"TensorBoard unavailable ({exc}); continuing without TensorBoard.")
            return None

    def _prepare_frame_tensors(self, sample: FrameTrainingSample) -> _PreparedFrame:
        dev = self.scorer.device
        nb = dev.type == "cuda"
        need_obj = self.cfg.criterion.lambda_obj_id > 0.0 or self.priv_objective is not None
        mu_t = torch.from_numpy(sample.mu_min).to(dev, non_blocking=nb)
        mu_ex_t = (
            torch.from_numpy(sample.mu_exact).to(dev, non_blocking=nb)
            if sample.mu_exact is not None
            else None
        )
        col_t = torch.from_numpy(sample.collision).to(dev, non_blocking=nb)
        emp_t = torch.from_numpy(sample.empty).to(dev, non_blocking=nb)
        obj_t = torch.from_numpy(sample.object_id).to(dev, non_blocking=nb) if need_obj else None
        det_t = torch.from_numpy(sample.detector_id).to(dev, non_blocking=nb)
        primary_cfg, rank_cfg = self.criterion.resolve_modes_for_loss()
        auto_mode = self.cfg.criterion.mu_mode.strip().lower() == "auto"
        eff_p = "mu_6" if (auto_mode and mu_ex_t is None) else primary_cfg
        eff_r = "mu_6" if (auto_mode and mu_ex_t is None) else rank_cfg
        p_targets, r_targets = build_supervision_targets_with_rank(
            mu_t,
            col_t,
            emp_t,
            tau_mu=self.cfg.criterion.tau_mu,
            mu_exact=mu_ex_t,
            primary_mode=eff_p,
            rank_mode=eff_r,
        )
        return _PreparedFrame(
            mu_t=mu_t,
            mu_ex_t=mu_ex_t,
            col_t=col_t,
            emp_t=emp_t,
            obj_t=obj_t,
            det_t=det_t,
            ndcg_mode=("mu_exact" if mu_ex_t is not None else "mu_6"),
            eff_primary_mode=eff_p,
            primary_targets=p_targets,
            rank_targets=r_targets,
        )

    def _backward_loss(self, loss_t: Tensor) -> None:
        if self._use_scaler:
            self.scaler.scale(loss_t).backward()
        else:
            loss_t.backward()

    def _run_batched_forward(
        self,
        valid_samples: list[tuple[int, FrameTrainingSample]],
        merge_backward: bool,
        ctx: Any,
    ) -> tuple[
        list[dict[str, Tensor]] | None,
        list[_PreparedFrame],
        list[dict[str, Tensor]] | None,
    ]:
        has_custom = (
            merge_backward and type(self.scorer).forward_frames is not TorchScorer.forward_frames
        )
        batched_outputs = None
        if has_custom:
            with ctx:
                batched_outputs = self.scorer.forward_frames(
                    [(s.poses_15d, s.obs) for _, s in valid_samples], score_only=False
                )
        prepared = [self._prepare_frame_tensors(s) for _, s in valid_samples]
        batched_priv = None
        if (
            merge_backward
            and len(valid_samples) > 1
            and batched_outputs is not None
            and self.priv_objective is not None
            and callable(getattr(self.priv_objective, "forward_batch", None))
        ):
            with ctx:
                batched_priv = self.priv_objective.forward_batch(
                    batched_outputs,
                    samples=[s for _, s in valid_samples],
                    primary_targets_list=[p.primary_targets for p in prepared],
                    object_ids=[p.obj_t for p in prepared],
                    detector_ids=[p.det_t for p in prepared],
                )
        return batched_outputs, prepared, batched_priv

    def _forward_microbatch_tensors(
        self,
        batch: Sequence[FrameTrainingSample],
        *,
        step_seed: int,
        loss_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Run microbatch forward+backward accumulating metrics on-device."""
        dev = self.scorer.device
        ctx = (
            torch.autocast(device_type=dev.type, dtype=self._amp_dtype)
            if self._amp_on
            else nullcontext()
        )
        valid_samples = [(idx, s) for idx, s in enumerate(batch) if len(s.poses_15d) > 0]
        if not valid_samples:
            zero = torch.zeros((), dtype=torch.float32, device=dev)
            return {
                "loss": zero,
                "score_loss": zero,
                "ndcg50": zero,
                "candidates": 0,
                "frames": 0,
                "did_bwd": False,
            }

        caps = get_cuda_device_caps(dev) if dev.type == "cuda" else None
        min_cands = min(len(s.poses_15d) for _, s in valid_samples)
        merge_bwd = (
            len(valid_samples) > 1
            and min_cands >= 4
            and (
                dev.type != "cuda"
                or (caps is not None and caps.total_memory >= int(14.5 * 1024**3))
            )
        )
        batched_out, prepared, batched_priv = self._run_batched_forward(
            valid_samples, merge_bwd, ctx
        )
        frame_weight = float(loss_scale) / float(len(valid_samples))
        loss_sum_t = torch.zeros((), dtype=torch.float32, device=dev)
        score_sum_t = torch.zeros((), dtype=torch.float32, device=dev)
        ndcg_sum_t = torch.zeros((), dtype=torch.float32, device=dev)
        accum_loss: Tensor | None = None
        total_cands = 0

        for f_i, (idx, sample) in enumerate(valid_samples):
            total_cands += len(sample.poses_15d)
            pf = prepared[f_i]
            with ctx:
                outputs = (
                    batched_out[f_i]
                    if batched_out is not None
                    else self.scorer.forward_frame(sample.poses_15d, sample.obs, score_only=False)
                )
                ld = self.criterion.compute_frame(
                    outputs,
                    FrameLabels(
                        mu_min=pf.mu_t,
                        mu_exact=pf.mu_ex_t,
                        collision=pf.col_t,
                        empty=pf.emp_t,
                        object_id=pf.obj_t,
                        detector_id=pf.det_t,
                        primary_targets=pf.primary_targets,
                        rank_targets=pf.rank_targets,
                    ),
                    seed=step_seed + idx,
                )
                frame_loss = ld["loss"]
                if self.priv_objective is not None:
                    priv_d = (
                        batched_priv[f_i]
                        if batched_priv is not None
                        else self.priv_objective(
                            outputs,
                            sample=sample,
                            primary_targets=pf.primary_targets,
                            object_id=pf.obj_t,
                            detector_id=pf.det_t,
                        )
                    )
                    frame_loss = frame_loss + priv_d["loss"]

            loss_sum_t = loss_sum_t + frame_loss.detach().float()
            score_sum_t = score_sum_t + ld["score_loss"].detach().float()
            ndcg_sum_t = ndcg_sum_t + ndcg_at_k_tensor(
                outputs["score"].detach(),
                pf.mu_t,
                pf.col_t,
                pf.emp_t,
                k=50,
                tau_mu=self.cfg.criterion.tau_mu,
                mu_exact=pf.mu_ex_t,
                targets=(pf.primary_targets if pf.eff_primary_mode == pf.ndcg_mode else None),
            )
            scaled = frame_loss * frame_weight
            if merge_bwd:
                accum_loss = scaled if accum_loss is None else (accum_loss + scaled)
            else:
                self._backward_loss(scaled)

        if accum_loss is not None:
            self._backward_loss(accum_loss)
        inv = 1.0 / float(len(valid_samples))
        return {
            "loss": loss_sum_t * inv,
            "score_loss": score_sum_t * inv,
            "ndcg50": ndcg_sum_t * inv,
            "candidates": total_cands,
            "frames": len(valid_samples),
            "did_bwd": True,
        }

    def _optimizer_step(self) -> bool:
        if self._use_scaler:
            self.scaler.unscale_(self.optimizer)
        if self.cfg.grad_clip_norm and self.cfg.grad_clip_norm > 0:
            self._clip_grads(float(self.cfg.grad_clip_norm))
        if self._use_scaler:
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            did_step = self.scaler.get_scale() >= old_scale
        else:
            self.optimizer.step()
            did_step = True
        self.optimizer.zero_grad(set_to_none=True)
        return did_step

    def _clip_grads(self, max_norm: float) -> None:
        if self._clip_foreach_supported:
            try:
                torch.nn.utils.clip_grad_norm_(
                    self._trainable_params, max_norm=max_norm, foreach=True
                )
                return
            except (TypeError, RuntimeError):
                self._clip_foreach_supported = False
        torch.nn.utils.clip_grad_norm_(self._trainable_params, max_norm=max_norm)

    def train_step(
        self, batch: Sequence[FrameTrainingSample], *, step_seed: int = 0
    ) -> dict[str, float]:
        """Run one standalone forward + backward + optimizer update step."""
        self.scorer.train(True)
        if self.priv_objective is not None:
            self.priv_objective.train(True)
        self.optimizer.zero_grad(set_to_none=True)
        raw = self._forward_microbatch_tensors(batch, step_seed=step_seed, loss_scale=1.0)
        if not raw["did_bwd"]:
            return {"loss": 0.0, "score_loss": 0.0, "ndcg50": 0.0, "candidates": 0.0, "frames": 0.0}
        if not self._use_scaler and not bool(torch.isfinite(raw["loss"]).item()):
            self.optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("Non-finite loss in train_step")
        self._optimizer_step()
        vals = torch.stack([raw["loss"], raw["score_loss"], raw["ndcg50"]]).detach().cpu().tolist()
        return {
            "loss": float(vals[0]),
            "score_loss": float(vals[1]),
            "ndcg50": float(vals[2]),
            "candidates": float(raw["candidates"]),
            "frames": float(raw["frames"]),
        }

    @torch.no_grad()
    def evaluate_validation(
        self, loader: DataLoader, *, max_batches: int | None = None
    ) -> dict[str, float]:
        """Evaluate held-out validation frames returning mean score loss and NDCG@50."""
        dev = self.scorer.device
        amp_on, amp_dtype = resolve_amp(self.cfg.amp, dev)
        ctx = torch.autocast(device_type=dev.type, dtype=amp_dtype) if amp_on else nullcontext()
        nb = dev.type == "cuda"
        self.scorer.eval()
        ndcgs: list[Tensor] = []
        losses: list[Tensor] = []
        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            for sample in batch:
                if len(sample.poses_15d) == 0:
                    continue
                mu_t = torch.from_numpy(sample.mu_min).to(dev, non_blocking=nb)
                mu_ex_t = (
                    torch.from_numpy(sample.mu_exact).to(dev, non_blocking=nb)
                    if sample.mu_exact is not None
                    else None
                )
                col_t = torch.from_numpy(sample.collision).to(dev, non_blocking=nb)
                emp_t = torch.from_numpy(sample.empty).to(dev, non_blocking=nb)
                det_t = torch.from_numpy(sample.detector_id).to(dev, non_blocking=nb)
                with ctx:
                    outputs = self.scorer.forward_frame(
                        sample.poses_15d, sample.obs, score_only=True
                    )
                    ld = self.criterion(
                        outputs,
                        mu_min=mu_t,
                        mu_exact=mu_ex_t,
                        collision=col_t,
                        empty=emp_t,
                        detector_id=det_t,
                    )
                losses.append(ld["score_loss"].detach().float())
                ndcgs.append(
                    ndcg_at_k_tensor(
                        outputs["score"],
                        mu_t,
                        col_t,
                        emp_t,
                        k=50,
                        tau_mu=self.cfg.criterion.tau_mu,
                        mu_exact=mu_ex_t,
                    )
                )
        if not losses:
            return {"val_score_loss": 0.0, "val_ndcg50": 0.0}
        vals = torch.stack([torch.stack(losses).mean(), torch.stack(ndcgs).mean()]).cpu().tolist()
        return {"val_score_loss": float(vals[0]), "val_ndcg50": float(vals[1])}

    def _restore_resume(
        self,
        total_epochs: int,
        opt_steps_per_epoch: int,
        warmup_epochs: int,
    ) -> tuple[int, float, torch.optim.lr_scheduler.LambdaLR]:
        scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_steps=total_epochs * opt_steps_per_epoch,
            warmup_steps=warmup_epochs * opt_steps_per_epoch,
            base_lr=self.cfg.lr,
            min_lr=self.cfg.min_lr,
        )
        if not self.cfg.resume:
            return 1, -1.0, scheduler

        resume_path = Path(self.cfg.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        extra = ckpt.get("extra") if isinstance(ckpt, dict) else None
        if not isinstance(extra, dict):
            raise ValueError(f"Invalid resumable checkpoint: {resume_path}")
        missing = [
            k
            for k in ("epoch", "optimizer_state_dict", "scheduler_state_dict")
            if extra.get(k) is None
        ]
        if missing:
            raise ValueError(f"Resume checkpoint {resume_path} missing keys: {missing}")

        prev_ids = {id(p) for p in self._trainable_params}
        self.scorer.load_scorer_checkpoint(resume_path, strict=True)
        configure_obj_head_grad(self.scorer, self.cfg.criterion.lambda_obj_id)
        curr_ids = {id(p) for p in self.scorer.parameters() if p.requires_grad}
        if self.priv_objective is not None:
            if extra.get("priv_state_dict") is None:
                raise ValueError(f"Resume checkpoint {resume_path} missing 'priv_state_dict'.")
            self.priv_objective.load_state_dict(extra["priv_state_dict"], strict=True)
            self.priv_objective.to(self.scorer.device)
            curr_ids |= {id(p) for p in self.priv_objective.parameters() if p.requires_grad}
        if curr_ids != prev_ids:
            self._init_optimizer()
            scheduler = build_warmup_cosine_scheduler(
                self.optimizer,
                total_steps=total_epochs * opt_steps_per_epoch,
                warmup_steps=warmup_epochs * opt_steps_per_epoch,
                base_lr=self.cfg.lr,
                min_lr=self.cfg.min_lr,
            )
        self.optimizer.load_state_dict(extra["optimizer_state_dict"])
        scheduler.load_state_dict(extra["scheduler_state_dict"])
        scaler_sd = extra.get("scaler_state_dict")
        if self._use_scaler and isinstance(scaler_sd, dict) and scaler_sd:
            self.scaler.load_state_dict(scaler_sd)
        restore_rng_state(extra.get("rng_state"))
        start_epoch = int(extra["epoch"]) + 1
        best_ndcg = float(extra.get("best_ndcg", -1.0))
        self._log(f"Resumed from {resume_path} at epoch {start_epoch}/{total_epochs}")
        return start_epoch, best_ndcg, scheduler

    def _emit_step_log(
        self,
        st: _EpochState,
        win_tensors: list[Tensor],
        steps_log_path: Path,
        session: tuple[int, float],
        *,
        tb_writer: Any,
        force_zero_eta: bool = False,
    ) -> None:
        if st.win_steps <= 0:
            return
        vals = torch.stack(win_tensors).detach().cpu().tolist()
        w_loss, w_score, w_ndcg = float(vals[0]), float(vals[1]), float(vals[2])
        if not self._use_scaler and not (math.isfinite(w_loss) and math.isfinite(w_score)):
            raise FloatingPointError(
                f"{self.scorer.name}: non-finite loss at E{st.epoch} step {st.steps}"
            )
        st.loss_sum += w_loss
        st.score_loss_sum += w_score
        st.ndcg_sum += w_ndcg
        for t in win_tensors:
            t.zero_()

        now_ts = time.monotonic()
        win_elapsed = max(now_ts - st.t_win, 1e-6)
        ep_elapsed = max(now_ts - st.t0, 1e-6)
        rem_ep = 0 if force_zero_eta else max(0, st.steps_per_epoch - st.steps)
        eta_ep = round((ep_elapsed / max(st.steps, 1)) * rem_ep, 2)
        tot_steps = session[0] + st.steps
        tot_sec = session[1] + ep_elapsed
        rem_tot = rem_ep + max(0, st.total_epochs - st.epoch) * st.steps_per_epoch
        eta_tot = round((tot_sec / max(tot_steps, 1)) * rem_tot, 2)
        vram_mb = (
            round(torch.cuda.max_memory_allocated(self.scorer.device) / (1024**2), 1)
            if self.scorer.device.type == "cuda"
            else 0.0
        )
        cur_lr = float(self.optimizer.param_groups[0]["lr"])
        global_step = (st.epoch - 1) * st.steps_per_epoch + st.steps
        rec: dict[str, Any] = {
            "epoch": st.epoch,
            "step": st.steps,
            "steps_per_epoch": st.steps_per_epoch,
            "global_step": global_step,
            "lr": round(cur_lr, 8),
            "loss": round(w_loss / st.win_steps, 6),
            "score_loss": round(w_score / st.win_steps, 6),
            "ndcg50": round(w_ndcg / st.win_steps, 6),
            "grasps_per_sec": round(st.win_cand_sum / win_elapsed, 1),
            "frames_per_sec": round(st.win_frame_sum / win_elapsed, 2),
            "peak_vram_mb": vram_mb,
            "eta_epoch_sec": eta_ep,
            "eta_total_sec": eta_tot,
        }
        with steps_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._log(
            f"{self.scorer.name} E{st.epoch}/{st.total_epochs} "
            f"step {st.steps}/{st.steps_per_epoch} | "
            f"loss={rec['loss']:.4f} score={rec['score_loss']:.4f} ndcg50={rec['ndcg50']:.4f} "
            f"lr={cur_lr:.2e} | {rec['grasps_per_sec']:.0f} g/s vram={vram_mb:.0f}MB | "
            f"eta_ep={format_duration(eta_ep)} eta_tot={format_duration(eta_tot)}"
        )
        if tb_writer is not None:
            for key in ("loss", "score_loss", "ndcg50", "lr", "grasps_per_sec"):
                tb_writer.add_scalar(f"train_step/{key}", rec[key], global_step)
        st.win_cand_sum = 0.0
        st.win_frame_sum = 0.0
        st.win_steps = 0
        st.t_win = now_ts
        st.last_logged_step = st.steps

    def _record_step_stats(
        self, st: _EpochState, win_t: list[Tensor], stats_t: dict[str, Any]
    ) -> None:
        win_t[0] = win_t[0] + stats_t["loss"]
        win_t[1] = win_t[1] + stats_t["score_loss"]
        win_t[2] = win_t[2] + stats_t["ndcg50"]
        cands = float(stats_t["candidates"])
        frames = float(stats_t["frames"])
        st.cand_sum += cands
        st.frame_sum += frames
        st.win_cand_sum += cands
        st.win_frame_sum += frames
        st.steps += 1
        st.win_steps += 1

    def _finalize_epoch(
        self,
        st: _EpochState,
        win_t: list[Tensor],
        pending_bwd: int,
        scheduler: torch.optim.lr_scheduler.LambdaLR,
        *,
        steps_log_path: Path,
        session: tuple[int, float],
        tb_writer: Any,
    ) -> None:
        if pending_bwd > 0 and self._optimizer_step():
            scheduler.step()
        if st.frame_sum <= 0:
            raise RuntimeError(
                f"{self.scorer.name}: epoch {st.epoch} had zero valid training frames; aborting."
            )
        if st.steps > 0 and st.last_logged_step != st.steps:
            self._emit_step_log(
                st, win_t, steps_log_path, session, tb_writer=tb_writer, force_zero_eta=True
            )

    def _run_one_epoch(
        self,
        epoch: int,
        train_loader: DataLoader,
        scheduler: torch.optim.lr_scheduler.LambdaLR,
        steps_per_epoch: int,
        *,
        steps_log_path: Path,
        session: tuple[int, float],
        tb_writer: Any,
    ) -> _EpochState:
        dev = self.scorer.device
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        self.scorer.train(True)
        if self.priv_objective is not None:
            self.priv_objective.train(True)
        self.optimizer.zero_grad(set_to_none=True)

        t0 = time.monotonic()
        st = _EpochState(
            epoch=epoch,
            total_epochs=self.cfg.epochs,
            steps_per_epoch=steps_per_epoch,
            t0=t0,
            t_win=t0,
        )
        win_t = [torch.zeros((), dtype=torch.float32, device=dev) for _ in range(3)]
        pending_bwd = 0
        accum = self.cfg.grad_accum_steps
        win_len = min(accum, max(1, steps_per_epoch))
        log_every = self.cfg.log_every_steps

        for step_idx, batch in enumerate(train_loader, start=1):
            if self.cfg.max_steps_per_epoch is not None and step_idx > self.cfg.max_steps_per_epoch:
                break
            if pending_bwd == 0:
                win_len = min(accum, max(1, steps_per_epoch - (step_idx - 1)))
            stats_t = self._forward_microbatch_tensors(
                batch,
                step_seed=self.cfg.seed + epoch * 100_000 + step_idx * 17,
                loss_scale=1.0 / float(win_len),
            )
            self._record_step_stats(st, win_t, stats_t)
            pending_bwd += int(bool(stats_t["did_bwd"]))
            if pending_bwd >= win_len:
                if self._optimizer_step():
                    scheduler.step()
                pending_bwd = 0
            if (log_every > 0 and step_idx % log_every == 0) or (step_idx == steps_per_epoch):
                self._emit_step_log(st, win_t, steps_log_path, session, tb_writer=tb_writer)

        self._finalize_epoch(
            st,
            win_t,
            pending_bwd,
            scheduler,
            steps_log_path=steps_log_path,
            session=session,
            tb_writer=tb_writer,
        )
        return st

    def _build_epoch_record(
        self,
        st: _EpochState,
        primary_mu: str,
        rank_mu: str,
        val_loader: DataLoader | None,
    ) -> dict[str, Any]:
        elapsed = max(time.monotonic() - st.t0, 1e-6)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(self.scorer.device) / (1024**2), 1)
            if self.scorer.device.type == "cuda"
            else 0.0
        )
        record: dict[str, Any] = {
            "epoch": st.epoch,
            "steps": st.steps,
            "lr": round(float(self.optimizer.param_groups[0]["lr"]), 8),
            "mu_mode": f"{primary_mu}/{rank_mu}" if primary_mu != rank_mu else primary_mu,
            "train_loss": round(st.loss_sum / max(st.steps, 1), 6),
            "train_score_loss": round(st.score_loss_sum / max(st.steps, 1), 6),
            "train_ndcg50": round(st.ndcg_sum / max(st.steps, 1), 6),
            "candidates": int(st.cand_sum),
            "grasps_per_sec": round(st.cand_sum / elapsed, 1),
            "frames_per_sec": round(st.frame_sum / elapsed, 2),
            "peak_vram_mb": peak_vram_mb,
            "elapsed_sec": round(elapsed, 2),
        }
        if val_loader is not None:
            val_cap = (
                self.cfg.max_val_batches
                if self.cfg.max_val_batches is not None
                else self.cfg.max_steps_per_epoch
            )
            record.update(self.evaluate_validation(val_loader, max_batches=val_cap))
        return record

    def _record_epoch_outputs(
        self,
        epoch: int,
        record: dict[str, Any],
        log_path: Path,
        tb_writer: Any,
    ) -> None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if tb_writer is not None:
            for key in ("train_loss", "train_score_loss", "train_ndcg50", "lr", "peak_vram_mb"):
                tb_writer.add_scalar(f"train_epoch/{key}", record[key], epoch)
            for key in ("val_score_loss", "val_ndcg50"):
                if key in record:
                    tb_writer.add_scalar(f"val/{key}", record[key], epoch)
        self._log(f"{self.scorer.name} epoch {epoch}/{self.cfg.epochs}: {record}")

    def fit(self) -> list[dict[str, Any]]:
        """Run full multi-epoch training loop with preflight, logging, and atomic checkpoints."""
        seed_everything(self.cfg.seed)
        cam = normalize_camera(self.cfg.camera)
        self._run_preflight(cam)

        t_init = time.monotonic()
        nw = resolve_num_workers(
            self.cfg.num_workers, default_cap=8, allow_zero=True, cpu_fraction=0.5
        )
        train_ds, train_loader, val_loader, scene_sampler, shuffle_gen = self._build_loaders(
            cam, nw
        )
        preload_mb = round(train_ds.bank_total_bytes / (1024**2), 1)
        primary_mu, rank_mu = self.criterion.resolve_modes_for_loss()
        sources = self.cfg.resolved_sources()
        source_desc = (
            f"{self.cfg.dataset}/{cam}"
            if len(sources) == 1
            else "+".join(f"{s.dataset}:{s.camera}({s.weight:g})" for s in sources)
        )
        center_desc = (
            f" | center_t_norm={self.scorer.train_center_t_norm}"
            if hasattr(self.scorer, "train_center_t_norm")
            else ""
        )
        self._log(
            f"{self.scorer.name} ({source_desc}) | scenes={len(train_ds.scenes)} "
            f"frames={len(train_ds)} | detectors={self.cfg.train_detectors} | "
            f"loss={self.cfg.criterion.loss_type} ({primary_mu}/{rank_mu}){center_desc} | "
            f"preloaded={train_ds.is_preloaded} ({preload_mb} MiB in "
            f"{time.monotonic() - t_init:.2f}s) | workers={nw}"
        )

        batches_per_epoch = len(train_loader)
        if self.cfg.max_steps_per_epoch is not None:
            batches_per_epoch = min(batches_per_epoch, self.cfg.max_steps_per_epoch)
        steps_per_epoch = max(1, batches_per_epoch)
        opt_steps_per_epoch = max(1, math.ceil(batches_per_epoch / self.cfg.grad_accum_steps))
        warmup_epochs = self.cfg.warmup_epochs if self.cfg.epochs > 1 else 0
        start_epoch, best_ndcg, scheduler = self._restore_resume(
            self.cfg.epochs, opt_steps_per_epoch, warmup_epochs
        )

        log_path = self.output_dir / "train_history.jsonl"
        steps_log_path = self.output_dir / "train_steps.jsonl"
        truncate_jsonl_by_epoch(log_path, start_epoch)
        truncate_jsonl_by_epoch(steps_log_path, start_epoch)

        tb_writer = self._init_tb_writer()
        history: list[dict[str, Any]] = []
        session_steps, session_sec = 0, 0.0
        try:
            for epoch in range(start_epoch, self.cfg.epochs + 1):
                train_ds.set_epoch(epoch - 1)
                if shuffle_gen is not None:
                    shuffle_gen.manual_seed(self.cfg.seed + epoch * 10007)
                if isinstance(scene_sampler, WeightedMultiSourceBatchSampler):
                    scene_sampler.set_epoch(epoch - 1)
                elif scene_sampler is not None:
                    scene_sampler.set_epoch(epoch)

                st = self._run_one_epoch(
                    epoch,
                    train_loader,
                    scheduler,
                    steps_per_epoch,
                    steps_log_path=steps_log_path,
                    session=(session_steps, session_sec),
                    tb_writer=tb_writer,
                )
                session_steps += st.steps
                session_sec += max(time.monotonic() - st.t0, 1e-6)
                record = self._build_epoch_record(st, primary_mu, rank_mu, val_loader)
                metric_key = "val_ndcg50" if "val_ndcg50" in record else "train_ndcg50"
                is_best = float(record[metric_key]) >= best_ndcg
                if is_best:
                    best_ndcg = float(record[metric_key])
                save_epoch_checkpoints(
                    self, epoch, record, is_best=is_best, best_ndcg=best_ndcg, scheduler=scheduler
                )
                history.append(record)
                self._record_epoch_outputs(epoch, record, log_path, tb_writer)
        finally:
            if tb_writer is not None:
                tb_writer.close()
        return history
