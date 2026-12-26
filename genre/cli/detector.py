"""CLI subcommand: `genre detector` — dual-path external detector onboarding & pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from genre.core.paths import load_paths, normalize_camera, parse_scenes
from genre.core.registry import get_dataset, list_detector_specs


def _format_detector_table() -> str:
    specs = list_detector_specs()
    rows = [
        ("NAME", "CAMERAS", "ALPHA", "ENV", "TIER", "DISPLAY NAME"),
        ("-" * 16, "-" * 18, "-" * 5, "-" * 10, "-" * 4, "-" * 24),
    ]
    short_cam = {"realsense": "rs", "kinect": "kn", "d415": "d415", "zivid": "zivid"}
    for name, spec in sorted(specs.items()):
        cams = ",".join(short_cam.get(c, c) for c in spec.cameras)
        rows.append(
            (
                name,
                cams,
                f"{spec.default_alpha:g}",
                spec.conda_env,
                str(spec.tier),
                spec.display_name,
            )
        )
    return "\n".join(f"{r[0]:<18} {r[1]:<12} {r[2]:>5}  {r[3]:<12} {r[4]:>4}  {r[5]}" for r in rows)


def _add_subcommands(sub: Any) -> None:
    p_list = sub.add_parser(
        "list", help="List all registered detectors, cameras, and default alphas (0.9)."
    )
    p_list.add_argument("--json", action="store_true", help="Output detector specs as JSON.")

    p_init = sub.add_parser("init", help="Scaffold a new detector YAML config and runner stub.")
    p_init.add_argument("name", help="New detector name (lowercase slug).")
    p_init.add_argument("--display-name", default=None, help="Human-readable detector name.")
    p_init.add_argument("--output-root", default=None, help="Optional scaffold output root dir.")
    p_init.add_argument("--cameras", nargs="+", default=["realsense", "kinect"])
    p_init.add_argument("--alpha", type=float, default=0.9, help="Initial default_alpha.")
    p_init.add_argument("--conda-env", default="genre", help="Conda env name.")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing scaffold files.")

    p_imp = sub.add_parser("import", help="Import external poses (SE3/Franka/Robotiq/GraspNet).")
    p_imp.add_argument("--detector", required=True, help="Target detector name.")
    p_imp.add_argument("--input", required=True, help="Input directory or prediction file.")
    p_imp.add_argument(
        "--camera",
        default="realsense",
        help="Camera: realsense|rs|d435|kinect|kn|d415|zivid.",
    )
    p_imp.add_argument("--dataset", default="graspnet1b", help="Target dataset name.")
    p_imp.add_argument("--split", default="test", help="Target split (train|test).")
    p_imp.add_argument(
        "--format",
        dest="convention",
        default="graspnet",
        choices=("graspnet", "franka", "robotiq", "se3", "custom"),
        help="Input grasp pose convention (default: graspnet).",
    )
    p_imp.add_argument(
        "--axis-order",
        default=None,
        help="Custom SE(3) axis order mapping to GraspNet (+X,+Y,+Z), e.g. 'zxy' or '2,0,1'.",
    )
    p_imp.add_argument(
        "--axis-signs",
        default=None,
        help="Custom SE(3) axis signs matching --axis-order, e.g. '1,1,1' or '-1,1,1'.",
    )
    p_imp.add_argument(
        "--tip-offset",
        type=float,
        default=0.0,
        help="Custom SE(3) tip offset in meters (default: 0.0).",
    )
    p_imp.add_argument("--scenes", nargs="+", default=None, help="Optional scene IDs/ranges.")
    p_imp.add_argument("--overwrite", action="store_true", help="Overwrite existing shards.")

    p_val = sub.add_parser("validate", help="Validate schema, NaN, SO(3), and ranges of shards.")
    p_val.add_argument("--detector", required=True, help="Detector name.")
    p_val.add_argument(
        "--camera",
        default="realsense",
        help="Camera: realsense|rs|d435|kinect|kn|d415|zivid.",
    )
    p_val.add_argument("--dataset", default="graspnet1b", help="Dataset name.")
    p_val.add_argument("--split", default="test", help="Split (train|test).")
    p_val.add_argument("--scenes", nargs="+", default=None, help="Optional scene ID subset.")
    p_val.add_argument("--smoke-ap", action="store_true", help="Run 3-scene smoke AP evaluation.")

    p_setup = sub.add_parser("setup", help="Clone repo, apply patches, and build extensions.")
    p_setup.add_argument("detector", help="Registered detector name.")
    p_setup.add_argument("--force", action="store_true", help="Force rebuild.")

    p_chk = sub.add_parser("check", help="Check conda env, repo, checkpoints, and imports.")
    p_chk.add_argument("detector", help="Registered detector name.")
    p_chk.add_argument("--camera", default=None, help="Optional camera filter.")

    for name, text in (
        ("dump", "Dump frozen detector candidate shards."),
        ("label", "Compute L1 analytic force-closure labels for detector shards."),
        ("pipeline", "Run dump -> label -> validate pipeline for a detector."),
    ):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--detector", required=True, help="Registered detector name.")
        sp.add_argument(
            "--camera",
            default="realsense",
            help="Camera: realsense|rs|d435|kinect|kn|d415|zivid.",
        )
        sp.add_argument("--dataset", default="graspnet1b", help="Dataset name.")
        sp.add_argument("--split", default="test", help="Split (train|test).")
        sp.add_argument("--scenes", nargs="+", default=None, help="Optional scene IDs/ranges.")
        sp.add_argument("--cuda-device", type=int, default=0, help="CUDA device index.")
        sp.add_argument("--device", default="auto", help="Compute device for labeling.")
        sp.add_argument("--workers", type=int, default=8, help="Worker count.")
        sp.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `genre detector`."""
    parser = argparse.ArgumentParser(
        prog="genre detector",
        description="Onboard custom 6-DoF detectors or manage the 19 verified detector adapters.",
    )
    parser.add_argument("--paths-config", default=None, help="Path to paths.yaml override.")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_subcommands(sub)
    return parser


def _handle_list(as_json: bool) -> int:
    if as_json:
        specs = list_detector_specs()
        payload = [
            {
                "name": name,
                "display_name": s.display_name,
                "cameras": list(s.cameras),
                "datasets": list(s.datasets),
                "default_alpha": s.default_alpha,
                "conda_env": s.conda_env,
                "tier": s.tier,
            }
            for name, s in sorted(specs.items())
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(_format_detector_table())
    return 0


def _parse_axis_order(raw: str | None) -> list[int]:
    if not raw:
        return [0, 1, 2]
    axis_map = {"x": 0, "y": 1, "z": 2}
    cleaned = raw.strip().lower()
    tokens = (
        [t.strip() for t in cleaned.split(",") if t.strip()] if "," in cleaned else list(cleaned)
    )
    if len(tokens) != 3:
        raise ValueError(f"Expected 3 axes in --axis-order, got {raw!r}.")
    order = [axis_map[t] if t in axis_map else int(t) for t in tokens]
    if sorted(order) != [0, 1, 2]:
        raise ValueError(f"--axis-order must be a permutation of x,y,z (got {raw!r}).")
    return order


def _parse_axis_signs(raw: str | None) -> list[float]:
    if not raw:
        return [1.0, 1.0, 1.0]
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if len(tokens) != 3:
        raise ValueError(f"Expected 3 values in --axis-signs, got {raw!r}.")
    signs = [float(t) for t in tokens]
    if any(s not in (-1.0, 1.0) for s in signs):
        raise ValueError(f"--axis-signs entries must be +1 or -1 (got {raw!r}).")
    return signs


def _build_custom_frame_spec(args: argparse.Namespace) -> Any:
    if args.convention != "custom":
        return None
    import numpy as np

    from genre.core.pose import GripperFrameSpec

    order = _parse_axis_order(args.axis_order)
    signs = _parse_axis_signs(args.axis_signs)
    basis = np.zeros((3, 3), dtype=np.float64)
    for col, (axis_idx, sign) in enumerate(zip(order, signs, strict=True)):
        basis[axis_idx, col] = sign
    if round(float(np.linalg.det(basis))) != 1:
        raise ValueError(
            "Custom --axis-order/--axis-signs must form a right-handed basis (det=+1)."
        )
    return GripperFrameSpec(basis_to_graspnet=basis, tip_offset_m=float(args.tip_offset))


def _handle_onboarding(args: argparse.Namespace, paths: Any) -> int:
    from genre.detectors import (
        import_external_predictions,
        scaffold_detector,
        validate_detector_shards,
    )

    if args.command == "init":
        init_kwargs: dict[str, Any] = {
            "cameras": [normalize_camera(c) for c in args.cameras],
            "default_alpha": args.alpha,
            "conda_env": args.conda_env,
            "output_root": args.output_root,
            "force": args.force,
        }
        if args.display_name is not None:
            init_kwargs["display_name"] = args.display_name
        result = scaffold_detector(args.name, **init_kwargs)
        print(json.dumps({k: str(v) for k, v in result.items()}, indent=2, ensure_ascii=False))
        return 0
    if args.command == "import":
        scenes = parse_scenes(args.scenes) if args.scenes is not None else None
        frame_spec = _build_custom_frame_spec(args)
        written = import_external_predictions(
            Path(args.input),
            detector=args.detector,
            camera=normalize_camera(args.camera),
            dataset=args.dataset,
            split=args.split,
            convention=args.convention,
            frame_spec=frame_spec,
            scenes=scenes,
            overwrite=args.overwrite,
            paths=paths,
        )
        payload = {"written": len(written), "paths": [str(p) for p in written]}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    scenes = parse_scenes(args.scenes) if args.scenes is not None else None
    report = validate_detector_shards(
        args.detector,
        normalize_camera(args.camera),
        dataset=args.dataset,
        split=args.split,
        scenes=scenes,
        run_smoke_ap=args.smoke_ap,
        paths=paths,
    )
    print(
        json.dumps({**asdict(report), "ok": report.ok}, indent=2, default=str, ensure_ascii=False)
    )
    return 0 if report.ok else 1


def _handle_managed(args: argparse.Namespace, paths: Any) -> int:
    from genre.detectors import build_detector_adapter, run_detector_pipeline

    adapter = build_detector_adapter(args.detector, paths=paths)
    if args.command == "setup":
        adapter.setup(force=args.force)
        return 0
    if args.command == "check":
        report = adapter.check(normalize_camera(args.camera) if args.camera else None)
        print(json.dumps(report, indent=2, default=str, ensure_ascii=False))
        return 0 if report.get("ok", False) else 1

    cam = normalize_camera(args.camera)
    scenes = parse_scenes(args.scenes, split=args.split) if args.scenes is not None else None
    if args.command == "dump":
        target = (
            scenes
            if scenes is not None
            else get_dataset(args.dataset, paths=paths).scene_ids(args.split)
        )
        adapter.dump(
            camera=cam,
            split=args.split,
            scenes=target,
            dataset=args.dataset,
            cuda_device=args.cuda_device,
            overwrite=args.overwrite,
        )
        return 0
    if args.command == "label":
        result = adapter.label(
            camera=cam,
            split=args.split,
            scenes=scenes,
            dataset=args.dataset,
            workers=args.workers,
            device=args.device,
            overwrite=args.overwrite,
        )
        print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
        return 0
    pipe = run_detector_pipeline(
        args.detector,
        camera=cam,
        dataset=args.dataset,
        split=args.split,
        scenes=scenes,
        do_dump=True,
        do_label=True,
        do_validate=True,
        cuda_device=args.cuda_device,
        device=args.device,
        workers=args.workers,
        overwrite=args.overwrite,
        paths=paths,
    )
    if pipe.get("validation") is not None:
        pipe["validation"] = asdict(pipe["validation"])
    print(json.dumps(pipe, indent=2, default=str, ensure_ascii=False))
    return 0 if pipe.get("ok", False) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run `genre detector`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "list":
        return _handle_list(args.json)
    paths = load_paths(args.paths_config)
    if args.command in ("init", "import", "validate"):
        return _handle_onboarding(args, paths)
    return _handle_managed(args, paths)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
