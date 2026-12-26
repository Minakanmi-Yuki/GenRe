"""CLI subcommand: `genre hub` — package, list, and publish GenRe-Datasets / GenRe-Models."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from genre.core.paths import load_paths


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `genre hub`."""
    parser = argparse.ArgumentParser(
        prog="genre hub",
        description="Package, list, and publish GenRe-Datasets and GenRe-Models.",
    )
    parser.add_argument("--paths-config", default=None, help="Path to paths.yaml override.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Package dataset shards into release archives.")
    p_pack.add_argument("--staging-dir", required=True, help="Output staging directory.")
    p_pack.add_argument(
        "--dataset",
        default="graspnet1b",
        choices=("graspnet1b", "graspclutter6d", "both"),
    )
    p_pack.add_argument(
        "--camera", default="both", help="Camera filter: rs | kn | d415 | zivid | both | all."
    )
    p_pack.add_argument("--detectors", nargs="+", default=None)
    p_pack.add_argument("--workers", type=int, default=8)
    p_pack.add_argument("--overwrite", action="store_true")

    p_pm = sub.add_parser("pack-models", help="Package the 46 canonical model checkpoints.")
    p_pm.add_argument("--runs-root", required=True, help="Source runs directory.")
    p_pm.add_argument("--staging-dir", required=True, help="Output staging directory.")
    p_pm.add_argument(
        "--protocols",
        nargs="+",
        default=["generalist", "zeroshot"],
        choices=("generalist", "zeroshot"),
        help="Model protocols to package (default: generalist zeroshot).",
    )
    p_pm.add_argument("--dry-run", action="store_true", help="Inspect checkpoints without copying.")
    p_pm.add_argument("--overwrite", action="store_true")

    p_up = sub.add_parser("upload", help="Upload packaged dataset staging dir to HF Hub.")
    p_up.add_argument("--staging-dir", required=True, help="Staging directory to upload.")
    p_up.add_argument("--repo-id", default=None, help="Override HF dataset repo ID.")
    p_up.add_argument("--dry-run", action="store_true", help="Preview uploads without committing.")
    p_up.add_argument("--private", action="store_true")
    p_up.add_argument("--overwrite", action="store_true")

    p_um = sub.add_parser("upload-models", help="Upload packaged model staging dir to HF Hub.")
    p_um.add_argument("--staging-dir", required=True, help="Model staging directory.")
    p_um.add_argument("--repo-id", default=None, help="Override HF model repo ID.")
    p_um.add_argument("--dry-run", action="store_true", help="Preview uploads without committing.")
    p_um.add_argument("--private", action="store_true")
    p_um.add_argument("--overwrite", action="store_true")

    p_lm = sub.add_parser("list-models", help="List canonical GenRe-Models checkpoint entries.")
    p_lm.add_argument(
        "--protocol",
        default="all",
        choices=("generalist", "zeroshot", "all"),
        help="Filter by training protocol (default: all).",
    )
    p_lm.add_argument("--json", action="store_true", help="Output entries as JSON.")
    return parser


def _handle_list_models(protocol: str, as_json: bool) -> int:
    from dataclasses import asdict

    from genre.hub import filter_model_entries

    entries = filter_model_entries(protocol=protocol)
    if as_json:
        print(json.dumps([asdict(e) for e in entries], indent=2, ensure_ascii=False))
        return 0
    for item in entries:
        suffix = f"  ({item.note})" if item.note else ""
        print(f"{item.relpath}{suffix}")
    print(f"\nTotal: {len(entries)} checkpoint(s)")
    return 0


def _dispatch(args: argparse.Namespace, paths: Any) -> dict[str, Any]:
    from genre.hub import (
        DEFAULT_HF_DATASET_REPO,
        DEFAULT_HF_MODEL_REPO,
        package_dataset,
        package_models,
        upload_dataset,
        upload_models,
    )

    if args.command == "pack":
        datasets = ("graspnet1b", "graspclutter6d") if args.dataset == "both" else (args.dataset,)
        return {
            ds: package_dataset(
                dataset=ds,
                output_dir=args.staging_dir,
                camera=args.camera,
                detectors=args.detectors,
                paths=paths,
                workers=args.workers,
                overwrite=args.overwrite,
            )
            for ds in datasets
        }
    if args.command == "pack-models":
        return package_models(
            runs_dir=args.runs_root,
            output_dir=args.staging_dir,
            protocols=args.protocols,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
    if args.command == "upload":
        return upload_dataset(
            args.staging_dir,
            repo_id=args.repo_id or DEFAULT_HF_DATASET_REPO,
            private=args.private,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
    return upload_models(
        args.staging_dir,
        repo_id=args.repo_id or DEFAULT_HF_MODEL_REPO,
        private=args.private,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run `genre hub`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "list-models":
        return _handle_list_models(args.protocol, args.json)
    paths = load_paths(args.paths_config)
    result = _dispatch(args, paths)
    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
