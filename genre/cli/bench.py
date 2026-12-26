"""CLI subcommand: `genre bench` — end-to-end train -> score -> eval -> report runner."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from genre.cli.train import _add_protocol_flags, build_train_config, resolve_device
from genre.core.paths import load_paths, parse_scenes
from genre.core.registry import get_dataset, resolve_protocol_spec
from genre.core.types import ProtocolSpec
from genre.kernels.runtime import parse_workers_arg


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `genre bench`."""
    parser = argparse.ArgumentParser(
        prog="genre bench",
        description="Run end-to-end training, rescoring, evaluation, and reporting.",
    )
    parser.add_argument(
        "--model",
        "--scorer",
        dest="model",
        required=True,
        help="Scorer name or path to model YAML.",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="Preset protocol name (e.g. realsense_generalist) or YAML path.",
    )
    _add_protocol_flags(parser)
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
    parser.add_argument("--warmup-epochs", type=int, default=None, help="Warmup epochs.")
    parser.add_argument("--frames-per-step", type=int, default=None, help="Frames per microbatch.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Grad accum steps.")
    parser.add_argument(
        "--candidates-per-frame", type=int, default=None, help="Candidates sampled per frame."
    )
    parser.add_argument("--max-steps-per-epoch", type=int, default=None, help="Optional step cap.")
    parser.add_argument("--train-scenes", nargs="+", default=None, help="Train scene IDs/ranges.")
    parser.add_argument("--val-scenes", nargs="+", default=None, help="Optional val scene IDs.")
    parser.add_argument("--eval-scenes", nargs="+", default=None, help="Eval scene IDs/ranges.")
    parser.add_argument("--split", default="test", help="Evaluation split (default: test).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--backend",
        default="official",
        choices=("official", "l1_fast"),
        help="Evaluation backend (default: official).",
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=None,
        help="Fusion weights alpha to sweep during evaluation.",
    )
    parser.add_argument("--workers", default="auto", help="Workers for scoring/evaluation.")
    parser.add_argument("--num-workers", default=None, help="DataLoader workers for training.")
    parser.add_argument("--preload-shards", default=None, choices=("auto", "on", "off"))
    parser.add_argument("--c2-augment", default=None, action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--train-center-t-norm",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Center camera distance t_norm during training (auto-enabled for multi-source).",
    )
    parser.add_argument("--device", default="auto", help="Compute device: auto | cuda:0 | cpu.")
    parser.add_argument(
        "--amp",
        default=None,
        choices=("auto", "bf16", "fp16", "off"),
        help="Mixed precision mode override.",
    )
    parser.add_argument("--output-dir", default=None, help="Explicit experiment output directory.")
    parser.add_argument("--runs-root", default="outputs/runs", help="Root dir for auto run dirs.")
    parser.add_argument("--run-name", default=None, help="Custom run directory name prefix.")
    parser.add_argument("--tag", default=None, help="Optional suffix tag for auto run dir.")
    parser.add_argument("--resume", default=None, help="Resume training from checkpoint.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing run artifacts."
    )
    parser.add_argument("--skip-train", action="store_true", help="Skip training stage.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint used when --skip-train.")
    parser.add_argument(
        "--mode",
        default=None,
        choices=("trainable", "pretrained"),
        help="Optional scorer mode override when --skip-train (default: YAML 'trainable').",
    )
    parser.add_argument("--skip-preflight", action="store_true", help="Skip preflight checks.")
    parser.add_argument("--tensorboard", action="store_true", help="Enable TensorBoard logging.")
    parser.add_argument("--paths-config", default=None, help="Path to paths.yaml override.")
    return parser


def _resolve_eval_scenes(args: argparse.Namespace, protocol: ProtocolSpec, paths: Any) -> list[int]:
    backend = get_dataset(protocol.eval_dataset, paths=paths)
    if args.eval_scenes is not None:
        return parse_scenes(args.eval_scenes, split=args.split)
    if protocol.eval_scenes is not None:
        return parse_scenes(
            protocol.eval_scenes, default_scenes=backend.scene_ids(args.split), split=args.split
        )
    return backend.scene_ids(args.split)


def _select_eval_checkpoint(exp_dir: Path, has_val: bool) -> Path:
    best_path = exp_dir / "checkpoints" / "best.pt"
    final_path = exp_dir / "checkpoints" / "final.pt"
    if has_val and best_path.is_file():
        return best_path
    if final_path.is_file():
        return final_path
    return best_path if best_path.is_file() else (exp_dir / "checkpoints" / "latest.pt")


def _run_bench_eval(
    args: argparse.Namespace,
    protocol: ProtocolSpec,
    scorer: Any,
    ckpt_path: Path | None,
    exp_dir: Path,
    paths: Any,
    logger: Any,
) -> dict[str, Any]:
    from genre.engine.evaluator import EvalOptions, evaluate_detectors_alphas
    from genre.engine.inferencer import ScoreOptions, score_detectors_frame_major
    from genre.engine.report import ReportContext, build_rerank_report, save_rerank_report
    from genre.engine.run_logger import extract_results_summary

    eval_dets = list(protocol.all_eval_detectors)
    eval_cam = protocol.resolved_eval_camera
    eval_scenes = _resolve_eval_scenes(args, protocol, paths)
    alphas = tuple(
        float(a) for a in (args.alphas if args.alphas is not None else protocol.eval_alphas)
    )
    scores_root = exp_dir / "scores"
    workers = parse_workers_arg(args.workers)
    eval_amp = args.amp or "auto"

    with logger.stage("score", detectors=eval_dets, dataset=protocol.eval_dataset):
        score_detectors_frame_major(
            scorer,
            eval_dets,
            eval_cam,
            dataset=protocol.eval_dataset,
            output_root=scores_root,
            options=ScoreOptions(
                split=args.split,
                scenes=eval_scenes,
                overwrite=args.overwrite,
                amp=eval_amp,
                prefetch_workers=workers,
                checkpoint_path=ckpt_path,
                paths=paths,
            ),
            run_logger=logger,
        )

    with logger.stage("eval", backend=args.backend, dataset=protocol.eval_dataset):
        raw_results = evaluate_detectors_alphas(
            eval_dets,
            eval_cam,
            scores_root=scores_root,
            options=EvalOptions(
                dataset=protocol.eval_dataset,
                split=args.split,
                scenes=eval_scenes,
                alphas=(0.0, *alphas) if 0.0 not in alphas else alphas,
                workers=workers,
                backend=args.backend,
                paths=paths,
                run_logger=logger,
            ),
        )
        seen_dets = protocol.eval_detectors or protocol.train_detectors
        report = build_rerank_report(
            raw_results,
            ReportContext(
                scorer_name=scorer.name,
                camera=eval_cam,
                dataset=protocol.eval_dataset,
                backend=args.backend,
                seen_detectors=tuple(seen_dets) if protocol.unseen_eval_detectors else (),
                unseen_detectors=tuple(protocol.unseen_eval_detectors),
                detector_alphas=protocol.detector_alphas,
            ),
        )
        save_rerank_report(report, exp_dir / "report")
        logger.set_results_summary(extract_results_summary(report))
    return report


def _load_bench_scorer(
    args: argparse.Namespace,
    model_meta: dict[str, Any],
    paths: Any,
    device: str,
) -> tuple[Any, Path | None]:
    from genre.cli.eval import load_eval_scorer
    from genre.models.base import build_scorer_from_yaml

    is_analytic = str(model_meta.get("paradigm", "")).strip().lower() == "analytic"
    if args.skip_train:
        if is_analytic:
            return build_scorer_from_yaml(args.model, paths=paths, device=device), None
        ckpt = Path(args.checkpoint) if args.checkpoint else None
        if ckpt is None:
            raise ValueError("--checkpoint is required with --skip-train for learned scorers.")
        scorer = load_eval_scorer(
            args.model,
            checkpoint=str(ckpt),
            mode=args.mode,
            device=device,
            paths=paths,
        )
        return scorer, ckpt
    scorer = build_scorer_from_yaml(args.model, paths=paths, mode="trainable", device=device)
    return scorer, None


def main(argv: Sequence[str] | None = None) -> int:
    """Run `genre bench`."""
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
    from genre.models.base import TorchScorer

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
    device = resolve_device(args.device)
    scorer, ckpt_path = _load_bench_scorer(args, model_meta, paths, device)
    train_cfg = (
        None
        if args.skip_train
        else build_train_config(args, protocol, model_meta, paths, allow_transfer_eval=True)
    )

    with RunLogger(exp_dir, command="genre bench", resume=bool(args.resume)) as logger:
        logger.set_model_info(
            scorer,
            camera=protocol.camera,
            protocol=protocol.name,
            loss_type=None if train_cfg is None else train_cfg.criterion.loss_type,
            mu_mode=None if train_cfg is None else train_cfg.criterion.mu_mode,
        )
        logger.save_resolved_config(
            {
                "model": args.model,
                "protocol": asdict(protocol),
                "training": None if train_cfg is None else asdict(train_cfg),
            }
        )
        if args.skip_train:
            logger.record_stage_skipped("train", reason="--skip-train")
        else:
            assert train_cfg is not None and isinstance(scorer, TorchScorer)
            trainer = ScorerTrainer(
                scorer, train_cfg, exp_dir / "checkpoints", paths=paths, run_logger=logger
            )
            with logger.stage("train", epochs=train_cfg.epochs):
                trainer.fit()
            ckpt_path = _select_eval_checkpoint(exp_dir, bool(train_cfg.val_scenes))
            scorer.load_scorer_checkpoint(ckpt_path, strict=True)
            scorer.eval()
        _run_bench_eval(args, protocol, scorer, ckpt_path, exp_dir, paths, logger)
    print(f"[bench] Done -> {exp_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
