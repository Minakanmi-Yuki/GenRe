"""CLI subcommand: `genre eval` — score, evaluate AP, report, or run Physical Oracle."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from genre.cli.train import _add_protocol_flags, resolve_device
from genre.core.paths import load_paths, parse_scenes
from genre.core.registry import get_dataset, normalize_detector_list, resolve_protocol_spec
from genre.core.types import ProtocolSpec
from genre.kernels.runtime import parse_workers_arg, resolve_num_workers


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `genre eval`."""
    parser = argparse.ArgumentParser(
        prog="genre eval",
        description="Rescore candidates, evaluate official/l1_fast AP, or compute Physical Oracle.",
    )
    parser.add_argument(
        "--model",
        "--scorer",
        dest="model",
        default=None,
        help="Scorer name (e.g. gehgn, gtg2) or YAML path.",
    )
    parser.add_argument("--checkpoint", default=None, help="Path to scorer checkpoint (.pt).")
    parser.add_argument(
        "--mode",
        default=None,
        choices=("trainable", "pretrained"),
        help="Optional scorer mode override (release checkpoints use YAML default 'trainable').",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Allow evaluating a neural scorer without --checkpoint (random initialization).",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="Preset protocol name (e.g. realsense_generalist) or YAML path.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Alias for --eval-dataset (e.g. graspnet1b, graspclutter6d).",
    )
    _add_protocol_flags(parser, include_train_sources=False)
    parser.add_argument(
        "--detector",
        "--detectors",
        dest="detectors",
        nargs="+",
        default=None,
        help="Shortcut overriding evaluated detector(s).",
    )
    parser.add_argument(
        "--split", default="test", help="Dataset split to evaluate (default: test)."
    )
    parser.add_argument("--scenes", nargs="+", default=None, help="Scene IDs or ranges.")
    parser.add_argument(
        "--frames", nargs="+", type=int, default=None, help="Optional frame subset."
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=None,
        help="Fusion weights alpha to evaluate (0.0 = raw detector baseline).",
    )
    parser.add_argument(
        "--detector-alphas",
        nargs="+",
        default=None,
        help=(
            "Optional per-detector alpha override YAML/JSON or det=alpha pairs "
            "(default: 0.9 for all detectors)."
        ),
    )
    parser.add_argument(
        "--backend",
        default="official",
        choices=("official", "l1_fast"),
        help="Evaluation backend (default: official).",
    )
    parser.add_argument("--oracle", action="store_true", help="Compute Physical Oracle AP.")
    parser.add_argument(
        "--oracle-mode",
        default="mu_min",
        choices=("mu_min", "mu_exact"),
        help="Friction tie-breaking mode for GraspNet-1B Oracle (default: mu_min).",
    )
    parser.add_argument("--scores-root", default=None, help="Root dir for score shards.")
    parser.add_argument("--scores-dir", default=None, help="Single-detector score shard dir.")
    parser.add_argument("--skip-score", action="store_true", help="Evaluate existing score shards.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite cached score shards.")
    parser.add_argument("--device", default="auto", help="Compute device: auto | cuda:0 | cpu.")
    parser.add_argument(
        "--amp",
        default="auto",
        choices=("auto", "bf16", "fp16", "off"),
        help="Inference mixed precision mode (default: auto).",
    )
    parser.add_argument("--workers", default="auto", help="Workers for prefetch and AP eval.")
    parser.add_argument("--report-prefix", default=None, help="Output prefix for json/md/csv.")
    parser.add_argument("--output-dir", default=None, help="Output directory for scores/reports.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip asset preflight.")
    parser.add_argument("--paths-config", default=None, help="Path to paths.yaml override.")
    return parser


def _resolve_eval_spec(args: argparse.Namespace) -> ProtocolSpec:
    eval_ds = args.eval_dataset or args.dataset
    eval_dets = args.eval_detectors if args.eval_detectors is not None else args.detectors
    return resolve_protocol_spec(
        args.protocol,
        train_dataset=args.train_dataset,
        eval_dataset=eval_ds,
        camera=args.camera,
        eval_camera=args.eval_camera,
        train_detectors=args.train_detectors,
        eval_detectors=eval_dets,
        unseen_detectors=args.unseen_detectors,
    )


def _resolve_scenes(args: argparse.Namespace, protocol: ProtocolSpec, paths: Any) -> list[int]:
    backend = get_dataset(protocol.eval_dataset, paths=paths)
    if args.scenes is not None:
        return parse_scenes(args.scenes, split=args.split)
    if protocol.eval_scenes is not None:
        return parse_scenes(
            protocol.eval_scenes, default_scenes=backend.scene_ids(args.split), split=args.split
        )
    return backend.scene_ids(args.split)


def _maybe_preflight(
    args: argparse.Namespace,
    protocol: ProtocolSpec,
    detectors: list[str],
    scenes: list[int],
    paths: Any,
) -> None:
    if args.skip_preflight:
        return
    from genre.datasets.preflight import assert_assets_ready, check_protocol_assets

    effective = ProtocolSpec(
        name=protocol.name,
        description=protocol.description,
        camera=protocol.camera,
        train_dataset=protocol.train_dataset,
        eval_dataset=protocol.eval_dataset,
        eval_camera=protocol.resolved_eval_camera,
        train_detectors=protocol.train_detectors,
        eval_detectors=tuple(detectors),
        unseen_eval_detectors=(),
        train_scenes=protocol.train_scenes,
        eval_scenes=tuple(str(s) for s in scenes),
        eval_alphas=protocol.eval_alphas,
        detector_alphas=protocol.detector_alphas,
        training=protocol.training,
        criterion=protocol.criterion,
    )
    require_sdf = effective.eval_dataset == "graspclutter6d" and (
        args.backend == "official" or bool(args.oracle)
    )
    require_eval_labels = args.backend == "l1_fast" or (
        bool(args.oracle) and effective.eval_dataset == "graspnet1b"
    )
    reports = check_protocol_assets(
        effective,
        paths,
        check_train=False,
        check_eval=True,
        eval_split=args.split,
        require_sdf=require_sdf,
        require_eval_labels=require_eval_labels,
    )
    assert_assets_ready(reports)


def _run_oracle_mode(
    args: argparse.Namespace,
    protocol: ProtocolSpec,
    scenes: list[int],
    paths: Any,
) -> int:
    from genre.engine.oracle import evaluate_oracle
    from genre.engine.run_logger import atomic_write_json

    detectors = list(normalize_detector_list(args.detectors) or protocol.all_eval_detectors)
    workers = resolve_num_workers(parse_workers_arg(args.workers), default_cap=16, allow_zero=False)
    out_root = Path(args.output_dir) / "oracle_scores" if args.output_dir else None
    results = evaluate_oracle(
        protocol.eval_dataset,
        detectors,
        protocol.resolved_eval_camera,
        output_root=out_root,
        mode=args.oracle_mode,
        scenes=scenes,
        workers=workers,
        paths=paths,
    )
    payload = {
        "dataset": protocol.eval_dataset,
        "camera": protocol.resolved_eval_camera,
        "mode": args.oracle_mode,
        "detectors": results,
    }
    if args.report_prefix:
        out_path = Path(args.report_prefix)
        target = out_path if out_path.suffix == ".json" else Path(f"{out_path}.json")
        atomic_write_json(target, payload)
    elif args.output_dir:
        atomic_write_json(Path(args.output_dir) / "oracle_report.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def load_eval_scorer(
    model_spec: str,
    *,
    checkpoint: str | None,
    mode: str | None,
    device: str,
    paths: Any,
    allow_untrained: bool = False,
) -> Any:
    """Build a scorer using YAML default mode unless overridden, loading checkpoints strictly."""
    from genre.engine.run_logger import load_model_config_dict
    from genre.models.base import TorchScorer, build_scorer_from_yaml

    _, model_meta = load_model_config_dict(model_spec)
    is_analytic = str(model_meta.get("paradigm", "")).strip().lower() == "analytic"
    if is_analytic:
        return build_scorer_from_yaml(model_spec, paths=paths, device=device)

    if checkpoint is None and mode != "pretrained" and not allow_untrained:
        raise ValueError(
            f"--checkpoint is required to evaluate neural scorer {model_spec!r} "
            "(pass --allow-untrained to explicitly score with random weights)."
        )
    overrides: dict[str, Any] = {"device": device}
    if mode is not None:
        overrides["mode"] = mode
    if mode == "pretrained" and checkpoint:
        overrides["checkpoint"] = checkpoint
    scorer = build_scorer_from_yaml(model_spec, paths=paths, **overrides)
    if checkpoint and mode != "pretrained":
        if not isinstance(scorer, TorchScorer):
            raise TypeError(f"Scorer {scorer.name!r} does not accept checkpoints.")
        scorer.load_scorer_checkpoint(checkpoint, strict=True)
    if isinstance(scorer, TorchScorer):
        scorer.eval()
    return scorer


def _score_predictions(
    args: argparse.Namespace,
    protocol: ProtocolSpec,
    detectors: list[str],
    scenes: list[int],
    scores_dirs: dict[str, Path] | None,
    scores_root: Path,
    paths: Any,
) -> str:
    from genre.engine.inferencer import ScoreOptions, score_detectors_frame_major

    if not args.model:
        raise ValueError("--model is required unless --skip-score or --oracle is specified.")
    scorer = load_eval_scorer(
        args.model,
        checkpoint=args.checkpoint,
        mode=args.mode,
        device=resolve_device(args.device),
        paths=paths,
        allow_untrained=bool(getattr(args, "allow_untrained", False)),
    )
    opts = ScoreOptions(
        split=args.split,
        scenes=scenes,
        frames=args.frames,
        overwrite=args.overwrite,
        amp=args.amp,
        prefetch_workers=parse_workers_arg(args.workers),
        checkpoint_path=args.checkpoint,
        paths=paths,
    )
    score_detectors_frame_major(
        scorer,
        detectors,
        protocol.resolved_eval_camera,
        dataset=protocol.eval_dataset,
        output_dirs=scores_dirs,
        output_root=None if scores_dirs is not None else scores_root,
        options=opts,
    )
    return scorer.name


def _validate_eval_frames(
    frames: Sequence[int] | None,
    skip_score: bool,
    dataset: str,
    paths: Any,
) -> None:
    if frames is None or skip_score:
        return
    expected = get_dataset(dataset, paths=paths).spec.frames_per_scene
    if not set(range(expected)).issubset({int(f) for f in frames}):
        raise ValueError(
            "--frames subset cannot be used with full-scene AP evaluation "
            f"(got {len(set(frames))} frame(s), expected all {expected})."
        )


def _run_report_mode(
    args: argparse.Namespace,
    protocol: ProtocolSpec,
    detectors: list[str],
    scenes: list[int],
    paths: Any,
) -> int:
    from genre.engine.evaluator import EvalOptions, evaluate_detectors_alphas
    from genre.engine.report import (
        ReportContext,
        build_rerank_report,
        format_rerank_markdown,
        parse_detector_alphas_spec,
        save_rerank_report,
    )

    _validate_eval_frames(args.frames, args.skip_score, protocol.eval_dataset, paths)
    cam = protocol.resolved_eval_camera
    if args.scores_dir and len(detectors) != 1:
        raise ValueError("--scores-dir supports exactly one detector; use --scores-root otherwise.")
    scores_dirs = {detectors[0]: Path(args.scores_dir)} if args.scores_dir else None
    scores_root = (
        Path(args.scores_root)
        if args.scores_root
        else (Path(args.output_dir) / "scores" if args.output_dir else Path("outputs/eval/scores"))
    )

    scorer_name = args.model or scores_root.name
    if not args.skip_score:
        scorer_name = _score_predictions(
            args, protocol, detectors, scenes, scores_dirs, scores_root, paths
        )

    alphas_raw = tuple(
        float(a) for a in (args.alphas if args.alphas is not None else protocol.eval_alphas)
    )
    alphas = (0.0, *alphas_raw) if 0.0 not in alphas_raw else alphas_raw
    eval_results = evaluate_detectors_alphas(
        detectors,
        cam,
        scores_dirs=scores_dirs,
        scores_root=None if scores_dirs is not None else scores_root,
        options=EvalOptions(
            dataset=protocol.eval_dataset,
            split=args.split,
            scenes=scenes,
            alphas=alphas,
            workers=parse_workers_arg(args.workers),
            backend=args.backend,
            paths=paths,
        ),
    )
    preset_alphas = parse_detector_alphas_spec(args.detector_alphas, base=protocol.detector_alphas)
    seen_dets = protocol.eval_detectors or protocol.train_detectors
    report = build_rerank_report(
        eval_results,
        ReportContext(
            scorer_name=scorer_name,
            camera=cam,
            dataset=protocol.eval_dataset,
            backend=args.backend,
            seen_detectors=tuple(seen_dets) if protocol.unseen_eval_detectors else (),
            unseen_detectors=tuple(protocol.unseen_eval_detectors),
            detector_alphas=preset_alphas,
        ),
    )
    prefix = args.report_prefix or (
        str(Path(args.output_dir) / "report") if args.output_dir else None
    )
    if prefix:
        saved = save_rerank_report(report, prefix)
        print(f"[eval] Saved report: {', '.join(str(p) for p in saved.values())}", flush=True)
    print(format_rerank_markdown(report))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run `genre eval`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    paths = load_paths(args.paths_config)
    protocol = _resolve_eval_spec(args)
    detectors = list(normalize_detector_list(args.detectors) or protocol.all_eval_detectors)
    scenes = _resolve_scenes(args, protocol, paths)
    _maybe_preflight(args, protocol, detectors, scenes, paths)
    if args.oracle:
        return _run_oracle_mode(args, protocol, scenes, paths)
    return _run_report_mode(args, protocol, detectors, scenes, paths)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
