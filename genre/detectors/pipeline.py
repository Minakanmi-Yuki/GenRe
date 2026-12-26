"""Path B 3-gate managed detector pipeline: setup/check -> dump -> label -> validate."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.registry import get_dataset

from .base import build_detector_adapter
from .validator import validate_detector_shards


def run_detector_pipeline(  # noqa: PLR0913
    detector: str,
    *,
    camera: str,
    split: str = "test",
    scenes: Sequence[int] | None = None,
    dataset: str = "graspnet1b",
    do_setup: bool = False,
    do_dump: bool = True,
    do_label: bool = True,
    do_validate: bool = True,
    cuda_device: int = 0,
    workers: int = 4,
    device: str = "auto",
    overwrite: bool = False,
    paths: AssetPaths | None = None,
) -> dict[str, Any]:
    """Execute Gate 1 (setup/check) -> Gate 2 (dump) -> Gate 3 (label) -> validation."""
    cam = normalize_camera(camera)
    ds = dataset.strip().lower()
    asset_paths = paths or load_paths()
    adapter = build_detector_adapter(detector, paths=asset_paths)
    backend = get_dataset(ds, paths=asset_paths)
    target_scenes = (
        sorted(set(int(s) for s in scenes)) if scenes is not None else backend.scene_ids(split)
    )

    if do_setup:
        adapter.setup(force=overwrite)

    check_result = adapter.check(cam)
    if do_dump and not check_result["ok"]:
        raise RuntimeError(
            f"Gate 1 check failed for {adapter.spec.name}/{cam}: {check_result['import_msg']}"
        )

    dump_result: dict[str, Any] = {"skipped": not do_dump}
    if do_dump:
        adapter.dump(
            camera=cam,
            split=split,
            scenes=target_scenes,
            dataset=ds,
            cuda_device=cuda_device,
            overwrite=overwrite,
        )
        dump_result = {"skipped": False, "scenes": len(target_scenes)}

    label_result: dict[str, Any]
    if do_label and ds == "graspnet1b":
        label_kwargs: dict[str, Any] = {
            "camera": cam,
            "split": split,
            "scenes": target_scenes,
            "dataset": ds,
            "workers": workers,
            "overwrite": overwrite,
        }
        if device != "auto":
            label_kwargs["device"] = device
        label_result = adapter.label(**label_kwargs)
    elif do_label:
        label_result = {
            "skipped": True,
            "reason": f"No offline L1 label shards for dataset={ds!r}.",
        }
    else:
        label_result = {"skipped": True}

    val_report = None
    if do_validate:
        val_report = validate_detector_shards(
            adapter.spec.name,
            cam,
            dataset=ds,
            split=split,
            scenes=target_scenes,
            paths=asset_paths,
        )

    ok = bool(check_result["ok"] if do_dump else True) and (
        True if val_report is None else val_report.ok
    )
    return {
        "detector": adapter.spec.name,
        "camera": cam,
        "dataset": ds,
        "split": split,
        "scenes": target_scenes,
        "check": check_result,
        "dump": dump_result,
        "label": label_result,
        "validation": val_report,
        "ok": ok,
    }
