"""CLI subcommand: `genre fetch` — download datasets, raw GraspNet-1B, and model checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from genre.core.paths import load_paths, normalize_camera
from genre.core.registry import load_protocol_spec, normalize_detector_list

_VALID_COMPONENTS = frozenset({"candidates", "labels", "sdf", "raw", "all"})
_MODEL_PROTOCOLS = frozenset({"generalist", "zeroshot", "all"})


def _parse_components(raw: Sequence[str] | None, *, with_labels: bool) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for item in raw or ("candidates",):
        for piece in str(item).split(","):
            key = piece.strip().lower()
            if not key:
                continue
            if key not in _VALID_COMPONENTS:
                raise ValueError(
                    f"Unknown component {key!r}; expected one of {sorted(_VALID_COMPONENTS)}."
                )
            if key not in seen:
                seen.add(key)
                tokens.append(key)
    if with_labels and "labels" not in seen and "all" not in seen:
        tokens.append("labels")
    return tokens or ["candidates"]


def _resolve_datasets(dataset_arg: str) -> list[str]:
    key = dataset_arg.strip().lower()
    if key == "both":
        return ["graspnet1b", "graspclutter6d"]
    return [key]


def _resolve_cameras(camera_arg: str) -> str:
    raw = camera_arg.strip().lower()
    if raw in ("both", "all"):
        return raw
    if "," in raw:
        cams: list[str] = []
        for tok in raw.split(","):
            clean = tok.strip()
            if not clean:
                continue
            if clean in ("both", "all"):
                return clean
            norm = normalize_camera(clean)
            if norm not in cams:
                cams.append(norm)
        if cams:
            return ",".join(cams)
    return normalize_camera(raw)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `genre fetch`."""
    parser = argparse.ArgumentParser(
        prog="genre fetch",
        description="Download GenRe-Datasets (GraspNet-1B / GraspClutter6D) and GenRe-Models.",
    )
    parser.add_argument(
        "--dataset",
        default="graspnet1b",
        choices=("graspnet1b", "graspclutter6d", "both"),
        help="Target benchmark dataset (default: graspnet1b).",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help=(
            "Camera sensor: realsense|rs|d435, kinect|kn|azure-kinect, d415, zivid|zivid2, "
            "both, all, or comma-separated list."
        ),
    )
    parser.add_argument(
        "--detectors",
        nargs="+",
        default=None,
        help="Optional detector name(s) (space- or comma-separated).",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Dataset split: train | test | all (default: all with --protocol, else test).",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        default=["candidates"],
        help="Components to fetch: candidates,labels,sdf,raw,all (default: candidates).",
    )
    parser.add_argument(
        "--with-labels",
        action="store_true",
        help="Also download L1 analytic label shards alongside candidates.",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="Protocol name or YAML path used to select detectors/camera.",
    )
    parser.add_argument(
        "--models",
        "--scorers",
        dest="models",
        nargs="*",
        default=None,
        help="Download released scorer checkpoints (omit names to fetch the protocol subset).",
    )
    parser.add_argument(
        "--model-protocol",
        default=None,
        choices=("generalist", "zeroshot", "all"),
        help="Checkpoint protocol filter when --models is specified (default: all).",
    )
    parser.add_argument(
        "--raw-graspnet",
        action="store_true",
        help="Stream-extract raw GraspNet-1B scenes (depth/label/meta/annotations).",
    )
    parser.add_argument(
        "--include-unseen",
        action="store_true",
        help="Include held-out unseen detectors when fetching by --protocol.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview selected files and sizes without downloading.",
    )
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Remove downloaded archives from local HF cache after extraction.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Concurrent download/stream workers (default: 16).",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Override Hugging Face dataset/model repository ID.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional destination directory override for model downloads.",
    )
    parser.add_argument(
        "--include-rgb",
        action="store_true",
        help="Also extract RGB frames when downloading raw GraspNet-1B or GraspClutter6D scenes.",
    )
    parser.add_argument(
        "--cad-models",
        default=None,
        action=argparse.BooleanOptionalAction,
        help=(
            "Include CAD meshes when fetching raw datasets "
            "(default: on for graspnet1b, off for graspclutter6d)."
        ),
    )
    parser.add_argument("--min-scene", type=int, default=0, help="First raw scene ID (default: 0).")
    parser.add_argument(
        "--max-scene", type=int, default=189, help="Last raw scene ID (default: 189)."
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing artifacts.")
    parser.add_argument("--paths-config", default=None, help="Path to paths.yaml override.")
    return parser


def _fetch_requested_models(
    args: argparse.Namespace,
    paths: Any,
    camera: str,
    model_protocol: str,
) -> dict[str, Any]:
    from genre.hub import DEFAULT_HF_MODEL_REPO, fetch_models

    model_list = normalize_detector_list(args.models) if args.models else None
    repo_id = args.repo_id or DEFAULT_HF_MODEL_REPO
    return fetch_models(
        models=model_list,
        camera=None if camera in ("both", "all") else camera,
        protocol=model_protocol,
        dry_run=args.dry_run,
        repo_id=repo_id,
        output_dir=args.output_dir,
        paths=paths,
        overwrite=args.overwrite,
    )


def _fetch_requested_raw(args: argparse.Namespace, paths: Any, camera: str) -> dict[str, Any]:
    from genre.hub import fetch_graspnet_raw

    gn_cam = "both" if camera == "all" else camera
    include_models = True if args.cad_models is None else bool(args.cad_models)
    return fetch_graspnet_raw(
        camera=gn_cam,
        workers=args.workers,
        dry_run=args.dry_run,
        paths=paths,
        scene_range=(args.min_scene, args.max_scene),
        include_rgb=args.include_rgb,
        include_models=include_models,
        overwrite=args.overwrite,
    )


def _fetch_requested_gc6d_raw(
    args: argparse.Namespace,
    paths: Any,
    camera: str,
    *,
    standalone_raw: bool,
) -> dict[str, Any]:
    from genre.hub import fetch_graspclutter6d_raw

    include_models = False if args.cad_models is None else bool(args.cad_models)
    return fetch_graspclutter6d_raw(
        camera=camera,
        split=args.split or "test",
        workers=args.workers,
        dry_run=args.dry_run,
        paths=paths,
        include_rgb=args.include_rgb,
        include_models=include_models,
        clean_cache=args.clean_cache,
        overwrite=args.overwrite,
        repo_id=args.repo_id if standalone_raw else None,
    )


def _fetch_requested_datasets(
    args: argparse.Namespace,
    paths: Any,
    camera: str,
    components: list[str],
    protocol_arg: str | None,
) -> dict[str, Any]:
    from genre.hub import DEFAULT_HF_DATASET_REPO, fetch_dataset

    repo_id = args.repo_id or DEFAULT_HF_DATASET_REPO
    detectors = normalize_detector_list(args.detectors) if args.detectors else None
    ds_components = ["candidates", "labels", "sdf"] if "all" in components else []
    if not ds_components:
        ds_components = [c for c in components if c != "raw"]
    if not ds_components:
        return {}
    effective_split = (
        args.split if args.split is not None else ("all" if protocol_arg is not None else "test")
    )
    results: dict[str, Any] = {}
    for ds_name in _resolve_datasets(args.dataset):
        results[ds_name] = fetch_dataset(
            dataset=ds_name,
            protocol=protocol_arg,
            detectors=detectors,
            camera=camera,
            splits=effective_split,
            components=ds_components,
            dry_run=args.dry_run,
            with_labels=args.with_labels,
            include_unseen=args.include_unseen,
            clean_cache=args.clean_cache,
            repo_id=repo_id,
            paths=paths,
            overwrite=args.overwrite,
        )
    return results


def _resolve_protocol_and_camera(
    args: argparse.Namespace,
    components: Sequence[str],
) -> tuple[str | None, str, str]:
    want_models = args.models is not None or args.model_protocol is not None
    raw_proto = args.protocol
    model_protocol = args.model_protocol
    protocol_arg = raw_proto
    if want_models and raw_proto in _MODEL_PROTOCOLS:
        if model_protocol is None:
            model_protocol = raw_proto
        protocol_arg = None
    if model_protocol is None:
        model_protocol = "all"
    if args.camera is not None:
        camera = _resolve_cameras(args.camera)
    elif protocol_arg is not None:
        camera = _resolve_cameras(load_protocol_spec(protocol_arg).camera)
    elif args.dataset == "graspclutter6d" and ("raw" in components or "all" in components):
        camera = "all"
    else:
        camera = "realsense"
    return protocol_arg, model_protocol, camera


def main(argv: Sequence[str] | None = None) -> int:
    """Run `genre fetch`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    paths = load_paths(args.paths_config)
    components = _parse_components(args.components, with_labels=args.with_labels)
    protocol_arg, model_protocol, camera = _resolve_protocol_and_camera(args, components)

    report: dict[str, Any] = {}
    want_models = args.models is not None or args.model_protocol is not None
    want_raw = args.raw_graspnet or ("raw" in components) or ("all" in components)
    want_dataset = any(c != "raw" for c in components) or bool(protocol_arg or args.detectors)
    if want_models and not want_raw and protocol_arg is None and args.detectors is None:
        # Standalone `--models`/`--model-protocol` skips dataset fetch unless labels/SDF asked.
        want_dataset = "labels" in components or "sdf" in components or args.with_labels

    if want_models:
        report["models"] = _fetch_requested_models(args, paths, camera, model_protocol)
    if want_raw and args.dataset in ("graspnet1b", "both"):
        report["graspnet1b_raw"] = _fetch_requested_raw(args, paths, camera)
    if want_raw and args.dataset in ("graspclutter6d", "both") and not args.raw_graspnet:
        report["graspclutter6d_raw"] = _fetch_requested_gc6d_raw(
            args, paths, camera, standalone_raw=(not want_dataset and not want_models)
        )
    if want_dataset:
        ds_report = _fetch_requested_datasets(args, paths, camera, components, protocol_arg)
        if ds_report:
            report["datasets"] = ds_report

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
