"""CLI subcommand: `genre train` — train GE-HGN or any of the 18 baseline scorers."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from genre.core.paths import AssetPaths, load_paths, parse_scenes
from genre.core.registry import get_dataset, resolve_protocol_spec
from genre.core.types import ProtocolSpec, TrainSourceSpec
from genre.kernels.runtime import parse_workers_arg


def _add_protocol_flags(
    parser: argparse.ArgumentParser, *, include_train_sources: bool = True
) -> None:
    parser.add_argument(
        "--train-dataset",
        default=None,
        help="Override training dataset name (e.g. graspnet1b, graspclutter6d).",
    )
    parser.add_argument(
        "--eval-dataset",
        default=None,
        help="Override evaluation dataset name (e.g. graspnet1b, graspclutter6d).",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="Override training camera (realsense|rs|d435|kinect|kn|d415|zivid).",
    )
    parser.add_argument(
        "--eval-camera",
        default=None,
        help="Override evaluation camera (realsense|rs|d435|kinect|kn|d415|zivid).",
    )
    parser.add_argument(
        "--train-detectors",
        nargs="+",
        default=None,
        help="Override training detector list (space- or comma-separated).",
    )
    parser.add_argument(
        "--eval-detectors",
        nargs="+",
        default=None,
        help="Override evaluation detector list (space- or comma-separated).",
    )
    parser.add_argument(
        "--unseen-detectors",
        nargs="+",
        default=None,
        help="Override held-out zero-shot unseen detector list.",
    )
    if include_train_sources:
        parser.add_argument(
            "--train-sources",
            nargs="+",
            default=None,
            help=(
                "Multi-source training list as 'dataset:camera[=weight]' "
                "(space- or comma-separated)."
            ),
        )


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `genre train`."""
    parser = argparse.ArgumentParser(
        prog="genre train",
        description="Train GE-HGN or any registered baseline 6-DoF grasp scorer.",
    )
    parser.add_argument(
        "--model",
        "--scorer",
        dest="model",
        required=True,
        help="Scorer name (e.g. gehgn, gtg2, pointnetgpd) or path to model YAML.",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="Preset protocol name (e.g. realsense_generalist) or YAML path.",
    )
    _add_protocol_flags(parser)
    parser.add_argument("--mode", default="trainable", choices=("trainable",), help="Scorer mode.")
    parser.add_argument(
        "--loss",
        default=None,
        choices=("bce", "smooth_l1", "ranknet", "listmle", "hybrid"),
        help="Training objective override.",
    )
    parser.add_argument(
        "--mu-mode",
        default=None,
        choices=("auto", "mu_exact", "mu_12", "mu_6"),
        help="Friction supervision resolution override.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs override.")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate override.")
    parser.add_argument("--min-lr", type=float, default=None, help="Cosine floor LR override.")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay.")
    parser.add_argument("--warmup-epochs", type=int, default=None, help="Linear warmup epochs.")
    parser.add_argument(
        "--frames-per-step", type=int, default=None, help="Frames sampled per microbatch step."
    )
    parser.add_argument(
        "--grad-accum-steps", type=int, default=None, help="Gradient accumulation steps."
    )
    parser.add_argument(
        "--candidates-per-frame",
        type=int,
        default=None,
        help="Total candidates sampled per frame across detectors.",
    )
    parser.add_argument(
        "--max-steps-per-epoch", type=int, default=None, help="Optional cap on steps per epoch."
    )
    parser.add_argument(
        "--train-scenes", nargs="+", default=None, help="Override training scene IDs/ranges."
    )
    parser.add_argument(
        "--val-scenes", nargs="+", default=None, help="Optional held-out validation scene IDs."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--amp",
        default=None,
        choices=("auto", "bf16", "fp16", "off"),
        help="Mixed precision mode override.",
    )
    parser.add_argument("--device", default="auto", help="Compute device: auto | cuda:0 | cpu.")
    parser.add_argument("--num-workers", default=None, help="DataLoader workers ('auto' or int).")
    parser.add_argument(
        "--preload-shards",
        default=None,
        choices=("auto", "on", "off"),
        help="Shard preloading mode override.",
    )
    parser.add_argument(
        "--c2-augment",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Enable/disable C2 jaw-flip augmentation.",
    )
    parser.add_argument(
        "--train-center-t-norm",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Center camera distance t_norm during training (auto-enabled for multi-source).",
    )
    parser.add_argument("--resume", default=None, help="Resume training from a checkpoint path.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output dir.")
    parser.add_argument(
        "--skip-preflight", action="store_true", help="Skip dataset integrity preflight checks."
    )
    parser.add_argument("--output-dir", default=None, help="Explicit experiment output directory.")
    parser.add_argument("--runs-root", default="outputs/runs", help="Root dir for auto run dirs.")
    parser.add_argument("--run-name", default=None, help="Custom run directory name prefix.")
    parser.add_argument("--tag", default=None, help="Optional suffix tag for auto run dir.")
    parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard logging.")
    parser.add_argument("--paths-config", default=None, help="Path to paths.yaml override.")
    return parser


def resolve_device(device_arg: str) -> str:
    """Resolve `auto|cpu|cuda[:idx]` into a concrete PyTorch device string."""
    import torch

    key = str(device_arg).strip().lower()
    if key == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return key


def _pick(override: Any, mapping: dict[str, Any], key: str, default: Any) -> Any:
    if override is not None:
        return override
    if key in mapping and mapping[key] is not None:
        return mapping[key]
    return default


def build_train_config(
    args: argparse.Namespace,
    protocol: ProtocolSpec,
    model_meta: dict[str, Any],
    paths: AssetPaths,
    *,
    allow_transfer_eval: bool = False,
) -> Any:
    """Construct `TrainConfig` from resolved protocol, model YAML defaults, and CLI overrides."""
    from genre.engine.losses import CriterionConfig
    from genre.engine.trainer import TrainConfig

    tr_map = protocol.training
    cr_map = protocol.criterion
    default_lr = float(model_meta.get("default_lr", tr_map.get("lr", 3e-4)))
    criterion = CriterionConfig(
        loss_type=str(_pick(args.loss, cr_map, "loss_type", "hybrid")),
        mu_mode=str(_pick(args.mu_mode, cr_map, "mu_mode", "auto")),
        tau_mu=float(cr_map.get("tau_mu", 1.2)),
        group_balanced=bool(cr_map.get("group_balanced", True)),
        max_group_weight_ratio=float(cr_map.get("max_group_weight_ratio", 10.0)),
        detector_balanced=bool(cr_map.get("detector_balanced", True)),
        cross_detector_rank=bool(cr_map.get("cross_detector_rank", True)),
        hybrid_rank_weight=float(cr_map.get("hybrid_rank_weight", 0.5)),
        lambda_collision=float(cr_map.get("lambda_collision", 0.2)),
        lambda_empty=float(cr_map.get("lambda_empty", 0.2)),
        lambda_obj_id=float(cr_map.get("lambda_obj_id", 0.0)),
    )
    sources = protocol.train_sources
    val_scenes = parse_scenes(args.val_scenes) if args.val_scenes is not None else None
    val_detectors: list[str] | None = None
    if len(sources) > 1:
        if args.train_scenes is not None:
            raise ValueError(
                "--train-scenes cannot be combined with multi-source --train-sources; "
                "set per-source scenes in the protocol YAML."
            )
        if val_scenes is not None:
            raise ValueError("--val-scenes is not supported with multi-source --train-sources.")
        train_scenes: list[int] | None = None
        cfg_sources: list[TrainSourceSpec] | None = list(sources)
    elif len(sources) == 1:
        s0 = sources[0]
        train_backend = get_dataset(s0.dataset, paths=paths)
        train_scenes = (
            parse_scenes(args.train_scenes, split="train")
            if args.train_scenes is not None
            else parse_scenes(
                s0.scenes, default_scenes=train_backend.scene_ids("train"), split="train"
            )
        )
        cfg_sources = [
            TrainSourceSpec(
                dataset=s0.dataset,
                camera=s0.camera,
                detectors=s0.detectors,
                scenes=tuple(str(s) for s in train_scenes),
                weight=s0.weight,
            )
        ]
    else:
        train_backend = get_dataset(protocol.train_dataset, paths=paths)
        train_scenes = (
            parse_scenes(args.train_scenes, split="train")
            if args.train_scenes is not None
            else parse_scenes(
                protocol.train_scenes,
                default_scenes=train_backend.scene_ids("train"),
                split="train",
            )
        )
        cfg_sources = None
    if val_scenes is not None and not allow_transfer_eval:
        if protocol.resolved_eval_camera != protocol.camera:
            raise ValueError(
                "--val-scenes requires --eval-camera to match --camera "
                f"({protocol.resolved_eval_camera!r} != {protocol.camera!r})."
            )
        if protocol.eval_dataset != protocol.train_dataset:
            raise ValueError(
                "--val-scenes requires --eval-dataset to match --train-dataset "
                f"({protocol.eval_dataset!r} != {protocol.train_dataset!r})."
            )
        if args.eval_detectors is not None:
            val_detectors = list(protocol.all_eval_detectors)
    nw_raw = args.num_workers if args.num_workers is not None else tr_map.get("num_workers", "auto")
    center_raw = _pick(
        getattr(args, "train_center_t_norm", None), tr_map, "train_center_t_norm", None
    )
    train_center_t_norm = None if center_raw is None else bool(center_raw)
    return TrainConfig(
        train_detectors=list(protocol.train_detectors),
        dataset=protocol.train_dataset,
        camera=protocol.camera,
        train_scenes=train_scenes,
        train_sources=cfg_sources,
        train_center_t_norm=train_center_t_norm,
        val_detectors=val_detectors,
        val_scenes=val_scenes,
        epochs=int(_pick(args.epochs, tr_map, "epochs", 80)),
        frames_per_step=int(_pick(args.frames_per_step, tr_map, "frames_per_step", 2)),
        grad_accum_steps=int(_pick(args.grad_accum_steps, tr_map, "grad_accum_steps", 1)),
        candidates_per_frame=_pick(args.candidates_per_frame, tr_map, "candidates_per_frame", 1024),
        max_candidates_per_detector=tr_map.get("max_candidates_per_detector"),
        sampling=str(tr_map.get("sampling", "cyclic")),
        c2_augment=bool(_pick(args.c2_augment, tr_map, "c2_augment", True)),
        preload_shards=str(_pick(args.preload_shards, tr_map, "preload_shards", "auto")),
        lr=float(args.lr) if args.lr is not None else default_lr,
        min_lr=float(_pick(args.min_lr, tr_map, "min_lr", 3e-6)),
        warmup_epochs=int(_pick(args.warmup_epochs, tr_map, "warmup_epochs", 1)),
        weight_decay=float(_pick(args.weight_decay, tr_map, "weight_decay", 1e-4)),
        grad_clip_norm=float(tr_map.get("grad_clip_norm", 1.0)),
        amp=str(_pick(args.amp, tr_map, "amp", "auto")),
        num_workers=parse_workers_arg(nw_raw),
        save_every_epochs=int(tr_map.get("save_every_epochs", 5)),
        tensorboard=bool(args.tensorboard),
        resume=args.resume,
        max_steps_per_epoch=args.max_steps_per_epoch,
        seed=int(args.seed),
        skip_preflight=bool(args.skip_preflight),
        criterion=criterion,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run `genre train`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    paths = load_paths(args.paths_config)
    protocol = resolve_protocol_spec(
        args.protocol,
        train_dataset=args.train_dataset,
        eval_dataset=args.eval_dataset,
        camera=args.camera,
        eval_camera=args.eval_camera,
        train_detectors=args.train_detectors,
        eval_detectors=args.eval_detectors,
        unseen_detectors=args.unseen_detectors,
        train_sources=args.train_sources,
    )

    from genre.engine.run_logger import RunLogger, load_model_config_dict, resolve_experiment_dir
    from genre.engine.trainer import ScorerTrainer
    from genre.models.base import TorchScorer, build_scorer_from_yaml

    _, model_meta = load_model_config_dict(args.model)
    scorer_label = str(model_meta.get("name") or Path(args.model).stem)
    exp_dir = resolve_experiment_dir(
        output_dir=args.output_dir,
        runs_root=args.runs_root,
        run_name=args.run_name,
        scorer_name=scorer_label,
        camera=protocol.camera,
        tag=args.tag,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    train_cfg = build_train_config(args, protocol, model_meta, paths)
    device = resolve_device(args.device)
    scorer = build_scorer_from_yaml(args.model, paths=paths, mode=args.mode, device=device)
    if not isinstance(scorer, TorchScorer):
        raise TypeError(f"Scorer {scorer.name!r} is not trainable (got {type(scorer).__name__}).")

    with RunLogger(exp_dir, command="genre train", resume=bool(args.resume)) as logger:
        logger.set_model_info(
            scorer,
            camera=protocol.camera,
            protocol=protocol.name,
            loss_type=train_cfg.criterion.loss_type,
            mu_mode=train_cfg.criterion.mu_mode,
        )
        logger.save_resolved_config(
            {
                "model": args.model,
                "protocol": asdict(protocol),
                "training": asdict(train_cfg),
            }
        )
        trainer = ScorerTrainer(
            scorer,
            train_cfg,
            exp_dir / "checkpoints",
            paths=paths,
            run_logger=logger,
        )
        with logger.stage("train", epochs=train_cfg.epochs):
            history = trainer.fit()
        if history:
            logger.update_meta(last_epoch_metrics=history[-1])
    print(f"[train] Done -> {exp_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
