"""Unified Dataset, Detector, and Protocol registries with high-level resolution."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import yaml

from .paths import (
    DETECTORS_CONFIG_DIR,
    PROTOCOLS_CONFIG_DIR,
    AssetPaths,
    dataset_cameras,
    load_paths,
    normalize_camera,
)
from .types import DetectorSpec, ProtocolSpec, TrainSourceSpec

if TYPE_CHECKING:
    from genre.datasets.base import BaseDatasetBackend

TBackend = TypeVar("TBackend", bound="BaseDatasetBackend")

DATASET_REGISTRY: dict[str, type[BaseDatasetBackend]] = {}
_BUILTIN_DATASETS_LOADED: bool = False

ALLOWED_PROTOCOL_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "camera",
        "train_dataset",
        "eval_dataset",
        "eval_camera",
        "train_detectors",
        "eval_detectors",
        "unseen_eval_detectors",
        "train_scenes",
        "train_sources",
        "eval_scenes",
        "eval_alphas",
        "detector_alphas",
        "training",
        "criterion",
    }
)


def register_dataset(name: str) -> Callable[[type[TBackend]], type[TBackend]]:
    """Register a dataset backend under `name`."""
    key = name.strip().lower()

    def decorator(cls: type[TBackend]) -> type[TBackend]:
        DATASET_REGISTRY[key] = cls
        return cls

    return decorator


def _ensure_builtin_datasets_loaded() -> None:
    global _BUILTIN_DATASETS_LOADED
    if _BUILTIN_DATASETS_LOADED:
        return
    try:
        from genre.datasets import graspclutter6d, graspnet1b  # noqa: F401
    except ImportError:
        return
    _BUILTIN_DATASETS_LOADED = True


def list_datasets() -> list[str]:
    """Return sorted names of all registered dataset backends."""
    _ensure_builtin_datasets_loaded()
    return sorted(DATASET_REGISTRY.keys())


def get_dataset(name: str, *, paths: AssetPaths | None = None) -> BaseDatasetBackend:
    """Instantiate a registered dataset backend by name."""
    _ensure_builtin_datasets_loaded()
    key = name.strip().lower()
    if key not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Registered: {list_datasets()}")
    return DATASET_REGISTRY[key](paths=paths or load_paths())


def validate_alpha(value: Any, *, context: str = "alpha") -> float:
    """Validate that a fusion weight is a finite float in `[0.0, 1.0]`."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid {context}={value!r}; expected float in [0.0, 1.0].")
    alpha = float(value)
    if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Invalid {context}={value!r}; expected finite float in [0.0, 1.0].")
    return alpha


def load_detector_spec(path: Path) -> DetectorSpec:
    """Parse one `configs/detectors/<name>.yaml` file into a `DetectorSpec`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Detector YAML {path} must decode to a mapping.")
    name = str(raw.get("name") or path.stem).strip().lower()
    cams = tuple(normalize_camera(str(c)) for c in (raw.get("cameras") or ("realsense",)))
    datasets = tuple(
        str(d).strip().lower() for d in (raw.get("datasets") or ("graspnet1b", "graspclutter6d"))
    )
    return DetectorSpec(
        name=name,
        display_name=str(raw.get("display_name") or name),
        tier=int(raw.get("tier", 1)),
        cameras=cams,
        datasets=datasets,
        default_alpha=validate_alpha(raw.get("default_alpha", 0.9), context=f"{name}.alpha"),
        conda_env=str(raw.get("conda_env", "genre")),
        adapter=str(raw.get("adapter") or name),
        runner=str(raw.get("runner") or ""),
        repo_url=str(raw.get("repo_url") or ""),
        repo_dir=str(raw.get("repo_dir") or ""),
        setup=dict(raw.get("setup") or {}),
        checkpoints=dict(raw.get("checkpoints") or {}),
        infer_defaults=dict(raw.get("infer_defaults") or {}),
        status_note=str(raw.get("status_note") or ""),
    )


def list_detector_specs(config_dir: Path | None = None) -> dict[str, DetectorSpec]:
    """Auto-discover all registered detectors from `configs/detectors/*.yaml`."""
    root = config_dir or DETECTORS_CONFIG_DIR
    if not root.is_dir():
        return {}
    specs: dict[str, DetectorSpec] = {}
    for yaml_path in sorted(root.glob("*.yaml")):
        spec = load_detector_spec(yaml_path)
        specs[spec.name] = spec
    return specs


def get_detector_spec(name: str, config_dir: Path | None = None) -> DetectorSpec:
    """Look up one `DetectorSpec` by lowercase detector name."""
    key = name.strip().lower()
    specs = list_detector_specs(config_dir)
    if key not in specs:
        raise KeyError(f"Unknown detector {name!r}. Registered: {sorted(specs.keys())}")
    return specs[key]


def known_detector_cameras(config_dir: Path | None = None) -> dict[str, set[str]]:
    """Return `{detector_name: {cameras}}` from registered detector YAMLs."""
    return {name: set(spec.cameras) for name, spec in list_detector_specs(config_dir).items()}


def detector_default_alphas(config_dir: Path | None = None) -> dict[str, float]:
    """Return `{detector_name: default_alpha}` from registered detector YAMLs."""
    return {name: spec.default_alpha for name, spec in list_detector_specs(config_dir).items()}


def normalize_detector_list(raw: Sequence[str] | str | None) -> tuple[str, ...]:
    """Normalize and deduplicate detector names while preserving order."""
    if raw is None:
        return ()
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for tok in str(item).split(","):
            clean = tok.strip().lower()
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
    return tuple(out)


def _supported_dataset_cameras(dataset: str) -> tuple[str, ...]:
    _ensure_builtin_datasets_loaded()
    key = dataset.strip().lower()
    cls = DATASET_REGISTRY.get(key)
    spec = getattr(cls, "spec", None) if cls is not None else None
    if spec is not None and getattr(spec, "cameras", None):
        return tuple(normalize_camera(c) for c in spec.cameras)
    return dataset_cameras(key)


def detector_supports_camera(
    spec: DetectorSpec,
    camera: str,
    *,
    dataset: str = "graspnet1b",
) -> bool:
    """Return True iff `spec` can run on `(dataset, camera)`."""
    cam = normalize_camera(camera)
    ds = dataset.strip().lower()
    if cam not in _supported_dataset_cameras(ds):
        return False
    if cam in spec.cameras:
        return True
    # GraspClutter6D D415/Zivid2 reuse each detector's RealSense RGB-D model family.
    return (
        ds == "graspclutter6d"
        and cam in ("d415", "zivid")
        and "graspclutter6d" in spec.datasets
        and "realsense" in spec.cameras
    )


def _validate_detector_support(
    detectors: Sequence[str],
    camera: str,
    specs: dict[str, DetectorSpec],
    *,
    role: str,
    dataset: str = "graspnet1b",
) -> None:
    cam = normalize_camera(camera)
    ds = dataset.strip().lower()
    allowed_ds_cams = _supported_dataset_cameras(ds)
    if cam not in allowed_ds_cams:
        raise ValueError(
            f"Dataset {ds!r} does not support {role} camera {cam!r} "
            f"(supported: {list(allowed_ds_cams)})."
        )
    if not specs:
        return
    for det in detectors:
        if det not in specs:
            raise ValueError(
                f"Unknown {role} detector {det!r}; register configs/detectors/{det}.yaml first."
            )
        if not detector_supports_camera(specs[det], cam, dataset=ds):
            raise ValueError(
                f"Detector {det!r} does not support camera {cam!r} on {ds!r} "
                f"(supported: {list(specs[det].cameras)})."
            )


def _parse_train_source_string(raw: str) -> TrainSourceSpec:
    token = raw.strip()
    weight = 1.0
    if "=" in token:
        token, w_str = token.rsplit("=", 1)
        try:
            weight = float(w_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid train source weight in {raw!r}.") from exc
    if ":" not in token:
        raise ValueError(f"Invalid train source spec {raw!r}; expected 'dataset:camera[=weight]'.")
    ds, cam = token.split(":", 1)
    return TrainSourceSpec(dataset=ds, camera=cam, weight=weight)


def _coerce_train_source_item(item: TrainSourceSpec | dict[str, Any] | str) -> TrainSourceSpec:
    if isinstance(item, TrainSourceSpec):
        return item
    if isinstance(item, dict):
        allowed = {"dataset", "camera", "detectors", "scenes", "weight"}
        unknown = sorted(set(item.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown train_sources entry keys: {unknown}")
        dets_raw = item.get("detectors")
        scenes_raw = item.get("scenes")
        if scenes_raw is None:
            scenes: tuple[str, ...] | None = None
        elif isinstance(scenes_raw, (str, int)):
            scenes = (str(scenes_raw),)
        else:
            scenes = tuple(str(s) for s in scenes_raw)
        raw_weight = item.get("weight", 1.0)
        if isinstance(raw_weight, bool):
            raise ValueError(f"Invalid boolean weight {raw_weight!r} in train_sources entry.")
        return TrainSourceSpec(
            dataset=str(item["dataset"]),
            camera=str(item["camera"]),
            detectors=normalize_detector_list(dets_raw) if dets_raw is not None else (),
            scenes=scenes,
            weight=float(raw_weight),
        )
    return _parse_train_source_string(str(item))


def _default_detectors_for_source(
    det_specs: dict[str, DetectorSpec], camera: str, dataset: str
) -> tuple[str, ...]:
    return tuple(
        name
        for name, spec in sorted(det_specs.items())
        if detector_supports_camera(spec, camera, dataset=dataset)
    )


def _filter_eval_detectors(
    tr_dets: tuple[str, ...],
    sources: tuple[TrainSourceSpec, ...],
    ev_cam: str,
    ev_ds: str,
    specs: dict[str, DetectorSpec],
) -> tuple[str, ...]:
    if not specs:
        return sources[0].detectors if sources else tr_dets
    return tuple(
        d
        for d in tr_dets
        if d in specs and detector_supports_camera(specs[d], ev_cam, dataset=ev_ds)
    )


def parse_train_sources(
    raw: Sequence[TrainSourceSpec | dict[str, Any] | str] | str,
    *,
    default_detectors: Sequence[str] | None = None,
    override_detectors: bool = False,
    specs: dict[str, DetectorSpec] | None = None,
) -> tuple[TrainSourceSpec, ...]:
    """Parse and validate multi-source `(dataset, camera, detectors, weight)` training specs."""
    tokens = [raw] if isinstance(raw, str) else list(raw)
    raw_items: list[Any] = []
    for entry in tokens:
        if isinstance(entry, str):
            raw_items.extend(tok.strip() for tok in entry.split(",") if tok.strip())
        else:
            raw_items.append(entry)
    if not raw_items:
        raise ValueError("train_sources must contain at least one source.")

    det_specs = list_detector_specs() if specs is None else specs
    explicit_dets = normalize_detector_list(default_detectors) if default_detectors else ()
    resolved: list[TrainSourceSpec] = []
    seen_pairs: set[tuple[str, str]] = set()
    for item in raw_items:
        src = _coerce_train_source_item(item)
        pair = (src.dataset, src.camera)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate train source pair {pair!r} in train_sources.")
        seen_pairs.add(pair)
        allowed_cams = _supported_dataset_cameras(src.dataset)
        if src.camera not in allowed_cams:
            raise ValueError(
                f"Dataset {src.dataset!r} does not support train camera {src.camera!r} "
                f"(supported: {list(allowed_cams)})."
            )
        if override_detectors and explicit_dets:
            dets = explicit_dets
        elif src.detectors:
            dets = src.detectors
        elif explicit_dets:
            dets = explicit_dets
        else:
            dets = _default_detectors_for_source(det_specs, src.camera, src.dataset)
        _validate_detector_support(dets, src.camera, det_specs, role="train", dataset=src.dataset)
        resolved.append(
            TrainSourceSpec(
                dataset=src.dataset,
                camera=src.camera,
                detectors=dets,
                scenes=src.scenes,
                weight=src.weight,
            )
        )
    return tuple(resolved)


def _ordered_union(groups: Sequence[Sequence[str]]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for grp in groups:
        for item in grp:
            if item not in seen:
                seen.add(item)
                out.append(item)
    return tuple(out)


def load_protocol_spec(
    protocol_or_path: str | Path,
    *,
    config_dir: Path | None = None,
) -> ProtocolSpec:
    """Load and validate a protocol YAML by name or path."""
    path = Path(protocol_or_path)
    if not path.is_file():
        candidate = (config_dir or PROTOCOLS_CONFIG_DIR) / f"{str(protocol_or_path).strip()}.yaml"
        if not candidate.is_file():
            raise FileNotFoundError(f"Protocol config not found: {protocol_or_path}")
        path = candidate

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Protocol YAML {path} must decode to a mapping.")
    unknown = sorted(set(raw.keys()) - ALLOWED_PROTOCOL_KEYS)
    if unknown:
        raise ValueError(f"Unknown protocol keys in {path}: {unknown}")

    specs = list_detector_specs()
    raw_sources = raw.get("train_sources")
    explicit_tr_dets = normalize_detector_list(raw.get("train_detectors"))
    if raw_sources is not None:
        conflicts = [
            k for k in ("train_dataset", "camera", "train_scenes") if raw.get(k) is not None
        ]
        if conflicts:
            raise ValueError(
                f"Cannot specify legacy training key(s) {conflicts} alongside "
                f"train_sources in {path}."
            )
        sources = parse_train_sources(
            raw_sources,
            default_detectors=(explicit_tr_dets or None),
            specs=specs,
        )
        tr_ds = sources[0].dataset
        cam = sources[0].camera
        train_dets = _ordered_union([s.detectors for s in sources])
    else:
        sources = ()
        tr_ds = str(raw.get("train_dataset", "graspnet1b")).strip().lower()
        cam = normalize_camera(str(raw.get("camera", "realsense")))
        train_dets = explicit_tr_dets
        _validate_detector_support(train_dets, cam, specs, role="train", dataset=tr_ds)

    ev_ds = (
        str(raw.get("eval_dataset") or (sources[0].dataset if sources else "graspnet1b"))
        .strip()
        .lower()
    )
    eval_cam = normalize_camera(str(raw["eval_camera"])) if raw.get("eval_camera") else None
    eval_dets = normalize_detector_list(raw.get("eval_detectors"))
    unseen_dets = normalize_detector_list(raw.get("unseen_eval_detectors"))

    overlap = sorted(set(train_dets) & set(unseen_dets))
    if overlap:
        raise ValueError(f"Protocol leakage: unseen detectors also in train_detectors: {overlap}")

    if sources and not eval_dets:
        eval_dets = _filter_eval_detectors(train_dets, sources, eval_cam or cam, ev_ds, specs)
    effective_eval_dets = eval_dets or (() if (sources and unseen_dets) else train_dets)
    _validate_detector_support(
        effective_eval_dets, eval_cam or cam, specs, role="eval", dataset=ev_ds
    )
    _validate_detector_support(unseen_dets, eval_cam or cam, specs, role="unseen", dataset=ev_ds)

    alphas = detector_default_alphas()
    for det, val in dict(raw.get("detector_alphas") or {}).items():
        alphas[det.strip().lower()] = validate_alpha(val, context=f"detector_alphas[{det}]")

    eval_alphas = tuple(
        validate_alpha(a, context="eval_alphas")
        for a in (raw.get("eval_alphas") or (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
    )

    return ProtocolSpec(
        name=str(raw.get("name") or path.stem),
        description=str(raw.get("description") or "").strip(),
        camera=cam,
        train_dataset=tr_ds,
        eval_dataset=ev_ds,
        eval_camera=eval_cam,
        train_detectors=train_dets,
        eval_detectors=eval_dets,
        unseen_eval_detectors=unseen_dets,
        train_scenes=(
            None
            if sources
            else (
                tuple(str(s) for s in raw["train_scenes"])
                if raw.get("train_scenes") is not None
                else None
            )
        ),
        train_sources=sources,
        eval_scenes=(
            tuple(str(s) for s in raw["eval_scenes"])
            if raw.get("eval_scenes") is not None
            else None
        ),
        eval_alphas=eval_alphas,
        detector_alphas=alphas,
        training=dict(raw.get("training") or {}),
        criterion=dict(raw.get("criterion") or {}),
    )


def _build_default_cli_protocol(
    *,
    train_dataset: str | None,
    eval_dataset: str | None,
    camera: str | None,
    eval_camera: str | None,
    specs: dict[str, DetectorSpec],
) -> ProtocolSpec:
    cam = normalize_camera(camera or eval_camera or "realsense")
    ev_ds_default = (eval_dataset or train_dataset or "graspnet1b").strip().lower()
    gc6d_eval_only = (
        train_dataset is None
        and eval_dataset is not None
        and cam not in _supported_dataset_cameras("graspnet1b")
        and cam in _supported_dataset_cameras(ev_ds_default)
    )
    tr_ds_default = (
        ev_ds_default if gc6d_eval_only else (train_dataset or "graspnet1b").strip().lower()
    )
    all_for_cam = _default_detectors_for_source(
        specs, cam, ev_ds_default if gc6d_eval_only else tr_ds_default
    )
    return ProtocolSpec(
        name=f"custom_{cam}",
        description="Custom CLI experiment specification",
        camera=cam,
        train_dataset=tr_ds_default,
        eval_dataset=ev_ds_default,
        train_detectors=() if gc6d_eval_only else all_for_cam,
        eval_detectors=all_for_cam if gc6d_eval_only else (),
        detector_alphas=detector_default_alphas(),
    )


def resolve_protocol_spec(  # noqa: PLR0913
    protocol_or_path: str | Path | None = None,
    *,
    train_dataset: str | None = None,
    eval_dataset: str | None = None,
    camera: str | None = None,
    eval_camera: str | None = None,
    train_detectors: Sequence[str] | str | None = None,
    eval_detectors: Sequence[str] | str | None = None,
    unseen_detectors: Sequence[str] | str | None = None,
    train_sources: Sequence[TrainSourceSpec | dict[str, Any] | str] | str | None = None,
) -> ProtocolSpec:
    """Resolve an experiment spec from an optional preset protocol plus high-level CLI overrides."""
    if train_sources is not None and (train_dataset is not None or camera is not None):
        raise ValueError(
            "Cannot combine train_sources with train_dataset or camera; "
            "specify dataset:camera pairs in train_sources."
        )
    specs = list_detector_specs()
    if protocol_or_path is not None:
        base = load_protocol_spec(protocol_or_path)
    elif train_sources is not None:
        base = ProtocolSpec(
            name="custom_multisource",
            description="Custom multi-source CLI experiment specification",
            camera=normalize_camera(eval_camera or "realsense"),
            detector_alphas=detector_default_alphas(),
        )
    else:
        base = _build_default_cli_protocol(
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            camera=camera,
            eval_camera=eval_camera,
            specs=specs,
        )
    if base.train_sources and (train_dataset is not None or camera is not None):
        raise ValueError(
            "Cannot combine train_sources with train_dataset or camera; "
            "specify dataset:camera pairs in train_sources."
        )

    explicit_tr_dets = (
        normalize_detector_list(train_detectors) if train_detectors is not None else None
    )
    if train_sources is not None:
        sources = parse_train_sources(
            train_sources, default_detectors=explicit_tr_dets, specs=specs
        )
    elif base.train_sources:
        sources = parse_train_sources(
            base.train_sources,
            default_detectors=explicit_tr_dets,
            override_detectors=(explicit_tr_dets is not None),
            specs=specs,
        )
    else:
        sources = ()

    if sources:
        tr_ds = sources[0].dataset
        cam = sources[0].camera
        tr_dets = _ordered_union([s.detectors for s in sources])
        tr_scenes: tuple[str, ...] | None = None
        ev_ds = (
            (
                eval_dataset
                or (base.eval_dataset if protocol_or_path is not None else sources[0].dataset)
            )
            .strip()
            .lower()
        )
        ev_cam = (
            normalize_camera(eval_camera)
            if eval_camera
            else (
                base.eval_camera
                or (base.camera if protocol_or_path is not None else sources[0].camera)
            )
        )
        keep_base_eval = (
            protocol_or_path is not None
            and bool(base.eval_detectors)
            and train_sources is None
            and explicit_tr_dets is None
            and ev_ds == base.eval_dataset
            and ev_cam == base.resolved_eval_camera
        )
        ev_dets = (
            normalize_detector_list(eval_detectors)
            if eval_detectors is not None
            else (
                base.eval_detectors
                if keep_base_eval
                else _filter_eval_detectors(tr_dets, sources, ev_cam, ev_ds, specs)
            )
        )
    else:
        tr_ds = (train_dataset or base.train_dataset).strip().lower()
        cam = normalize_camera(camera) if camera else base.camera
        tr_dets = explicit_tr_dets if explicit_tr_dets is not None else base.train_detectors
        tr_scenes = base.train_scenes if tr_ds == base.train_dataset else None
        ev_ds = (eval_dataset or base.eval_dataset).strip().lower()
        ev_cam = normalize_camera(eval_camera) if eval_camera else (base.eval_camera or cam)
        ev_dets = (
            normalize_detector_list(eval_detectors)
            if eval_detectors is not None
            else base.eval_detectors
        )

    un_dets = (
        normalize_detector_list(unseen_detectors)
        if unseen_detectors is not None
        else base.unseen_eval_detectors
    )

    overlap = sorted(set(tr_dets) & set(un_dets))
    if overlap:
        raise ValueError(f"Zero-shot leakage: unseen detectors also in train_detectors: {overlap}")

    effective_ev_dets = ev_dets or (() if (sources and un_dets) else tr_dets)
    if not sources:
        _validate_detector_support(tr_dets, cam, specs, role="train", dataset=tr_ds)
    _validate_detector_support(effective_ev_dets, ev_cam, specs, role="eval", dataset=ev_ds)
    _validate_detector_support(un_dets, ev_cam, specs, role="unseen", dataset=ev_ds)

    ev_scenes = base.eval_scenes if ev_ds == base.eval_dataset else None
    return ProtocolSpec(
        name=base.name,
        description=base.description,
        camera=cam,
        train_dataset=tr_ds,
        eval_dataset=ev_ds,
        eval_camera=ev_cam,
        train_detectors=tr_dets,
        eval_detectors=ev_dets,
        unseen_eval_detectors=un_dets,
        train_scenes=tr_scenes,
        train_sources=sources,
        eval_scenes=ev_scenes,
        eval_alphas=base.eval_alphas,
        detector_alphas=base.detector_alphas,
        training=base.training,
        criterion=base.criterion,
    )
