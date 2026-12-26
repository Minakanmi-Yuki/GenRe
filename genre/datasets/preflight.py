"""High-level zero-hash asset preflight checks across training and evaluation protocols."""

from __future__ import annotations

from collections.abc import Sequence

from genre.core.paths import AssetPaths, parse_scenes
from genre.core.registry import get_dataset
from genre.core.types import DataCheckReport, ProtocolSpec


def check_protocol_assets(  # noqa: PLR0913
    protocol: ProtocolSpec,
    paths: AssetPaths,
    *,
    check_train: bool = True,
    check_eval: bool = True,
    eval_split: str = "test",
    require_sdf: bool = False,
    require_eval_labels: bool = False,
) -> list[DataCheckReport]:
    """Run zero-hash structural preflight for all train/eval assets required by `protocol`."""
    reports: list[DataCheckReport] = []
    if check_train:
        for src in protocol.resolved_train_sources:
            train_backend = get_dataset(src.dataset, paths=paths)
            train_scenes = parse_scenes(
                src.scenes,
                default_scenes=train_backend.scene_ids("train"),
                split="train",
            )
            reports.append(
                train_backend.check_assets(
                    camera=src.camera,
                    detectors=src.detectors,
                    split="train",
                    require_labels=True,
                    require_sdf=require_sdf,
                    scenes=train_scenes,
                )
            )
    if check_eval and protocol.all_eval_detectors:
        eval_backend = get_dataset(protocol.eval_dataset, paths=paths)
        eval_scenes = parse_scenes(
            protocol.eval_scenes,
            default_scenes=eval_backend.scene_ids(eval_split),
            split=eval_split,
        )
        reports.append(
            eval_backend.check_assets(
                camera=protocol.resolved_eval_camera,
                detectors=protocol.all_eval_detectors,
                split=eval_split,
                require_labels=require_eval_labels,
                require_sdf=require_sdf,
                scenes=eval_scenes,
            )
        )
    return reports


def format_preflight_reports(reports: Sequence[DataCheckReport]) -> str:
    """Format one or more `DataCheckReport` entries into readable CLI output."""
    return "\n\n".join(report.format_text() for report in reports)


def assert_assets_ready(reports: Sequence[DataCheckReport]) -> None:
    """Raise `RuntimeError` listing actionable fix commands if any preflight check failed."""
    failed = [report for report in reports if not report.ok]
    if not failed:
        return
    body = format_preflight_reports(failed)
    raise RuntimeError(f"Dataset preflight failed ({len(failed)} report(s)):\n{body}")
