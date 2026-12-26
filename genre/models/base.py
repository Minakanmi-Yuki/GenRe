"""Base scorer contract, pure 15-D pose isolation guard, and model registry."""

from __future__ import annotations

import functools
import os
import types
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

from genre.core.paths import MODELS_CONFIG_DIR, AssetPaths, load_paths, normalize_camera
from genre.core.pose import extract_pure_poses
from genre.core.types import SceneShard

SCORER_REGISTRY: dict[str, type[BaseScorer]] = {}
_BUILTIN_SCORERS_LOADED: bool = False

ALLOWED_MODEL_YAML_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "scorer",
        "display_name",
        "paradigm",
        "venue",
        "official_repo",
        "mode",
        "checkpoint",
        "default_lr",
        "params",
    }
)

TScorer = TypeVar("TScorer", bound="BaseScorer")


def register_scorer(name: str) -> Callable[[type[TScorer]], type[TScorer]]:
    """Register a 6-DoF grasp scorer under lowercase `name`."""
    key = name.strip().lower()

    def decorator(cls: type[TScorer]) -> type[TScorer]:
        SCORER_REGISTRY[key] = cls
        cls.name = key
        return cls

    return decorator


def _ensure_builtin_scorers_loaded() -> None:
    global _BUILTIN_SCORERS_LOADED
    if _BUILTIN_SCORERS_LOADED:
        return
    try:
        from genre.models import gehgn  # noqa: F401
        from genre.models.analytic import gpg_antipodal  # noqa: F401
        from genre.models.equivariant import (  # noqa: F401
            giga,
            graspgen,
            neugraspnet,
            se3_dif,
            vgn,
            vn_edge_grasp,
        )
        from genre.models.graph import edge_grasp, gpnet, grare, gtg2, l2g  # noqa: F401
        from genre.models.local import (  # noqa: F401
            generalizing_grasp,
            gpd,
            mscq_opnet,
            pointnetgpd,
            regnet,
            sixdof_graspnet,
        )
    except ImportError:
        return
    _BUILTIN_SCORERS_LOADED = True


def list_scorers() -> list[str]:
    """Return sorted names of all registered 6-DoF grasp scorers."""
    _ensure_builtin_scorers_loaded()
    return sorted(SCORER_REGISTRY.keys())


def build_scorer(name: str, **kwargs: Any) -> BaseScorer:
    """Instantiate a registered scorer directly by name."""
    _ensure_builtin_scorers_loaded()
    key = name.strip().lower()
    if key not in SCORER_REGISTRY:
        raise KeyError(f"Unknown scorer {name!r}. Registered: {list_scorers()}")
    return SCORER_REGISTRY[key](**kwargs)


def _resolve_model_yaml(config_or_name: str | Path) -> Path | None:
    raw = str(config_or_name)
    p = Path(config_or_name)
    is_path = p.suffix.lower() in {".yaml", ".yml"} or "/" in raw or os.sep in raw
    if is_path:
        if not p.is_file():
            raise FileNotFoundError(f"Model config YAML not found: {config_or_name}")
        return p
    if p.is_file():
        return p
    candidate = MODELS_CONFIG_DIR / f"{raw.strip().lower()}.yaml"
    return candidate if candidate.is_file() else None


def build_scorer_from_yaml(
    config_or_name: str | Path,
    *,
    paths: AssetPaths | None = None,
    **overrides: Any,
) -> BaseScorer:
    """Instantiate a scorer from `configs/models/<name>.yaml` or an explicit YAML path."""
    _ensure_builtin_scorers_loaded()
    yaml_path = _resolve_model_yaml(config_or_name)
    if yaml_path is None:
        return build_scorer(str(config_or_name), paths=paths, **overrides)

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Model YAML {yaml_path} must decode to a mapping.")
    unknown = sorted(set(raw.keys()) - ALLOWED_MODEL_YAML_KEYS)
    if unknown:
        raise ValueError(f"Unknown keys in {yaml_path}: {unknown}")

    scorer_name = str(raw.get("scorer") or raw.get("name") or yaml_path.stem)
    params = dict(raw.get("params") or {})
    if "mode" in raw and "mode" not in params:
        params["mode"] = raw["mode"]
    mode = str(overrides.get("mode", params.get("mode", "trainable"))).strip().lower()
    if mode == "pretrained" and "checkpoint" in raw and "checkpoint" not in overrides:
        params.setdefault("checkpoint", raw["checkpoint"])
    params["paths"] = paths or load_paths()
    params.update(overrides)
    return build_scorer(scorer_name, **params)


class BaseScorer(ABC):
    """Minimal contract for a grasp reranker enforcing pure 15-D pose isolation."""

    name: str = "base"

    def preferred_obs_voxel_size(self) -> float | None:
        """Optional scene-cloud voxel size (m) that data loaders may precompute."""
        return None

    def obs_voxel_precompute_spec(self) -> tuple[float, float, str] | None:
        """Optional `(voxel_size, workspace_margin, mode)` precomputation hint."""
        vs = self.preferred_obs_voxel_size()
        return (float(vs), 0.0, "round") if vs is not None and float(vs) > 0.0 else None

    def requires_raw_depth(self) -> bool:
        """Return True iff the scorer directly consumes raw depth images (e.g., TSDF models)."""
        return False

    def supports_cross_detector_batching(self, obs: Any = None) -> bool:
        """Return True iff scoring concatenated multi-detector poses matches per-detector scores."""
        del obs
        return True

    def score_frame(self, grasps: np.ndarray, context: dict[str, Any]) -> np.ndarray:
        """Score `(N_f, 17)` or `(N_f, 15)` candidates, returning `float32[N_f]`."""
        pure_poses = extract_pure_poses(grasps)
        if len(pure_poses) == 0:
            return np.zeros((0,), dtype=np.float32)
        scores = np.asarray(self._score_pure_frame(pure_poses, context), dtype=np.float32).reshape(
            -1
        )
        if len(scores) != len(pure_poses):
            raise ValueError(f"{self.name}: expected {len(pure_poses)} scores, got {len(scores)}")
        return scores

    @abstractmethod
    def _score_pure_frame(self, poses_15d: np.ndarray, context: dict[str, Any]) -> np.ndarray:
        """Score stripped 15-D geometric poses `[w, h, d, R(9), t(3)]`."""

    def score_scene(
        self,
        shard: SceneShard,
        *,
        scene_id: int,
        camera: str,
        dataset: str = "graspnet1b",
        paths: AssetPaths | None = None,
        frames: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Score all frames (or a subset) of a `SceneShard`, returning `float32[M]`."""
        from genre.core.registry import get_dataset

        asset_paths = paths or load_paths()
        backend = get_dataset(dataset, paths=asset_paths)
        cam = normalize_camera(camera)
        out = np.zeros((shard.num_grasps,), dtype=np.float32)
        poses_cache: dict[Any, Any] = {}
        target_frames = range(shard.num_frames) if frames is None else frames
        for fid in target_frames:
            sl = shard.frame_slice(fid)
            if sl.stop <= sl.start:
                continue
            obs = backend.load_frame_observation(scene_id, fid, cam, scene_poses_cache=poses_cache)
            out[sl] = self.score_frame(
                shard.grasps[sl],
                {
                    "obs": obs,
                    "scene_id": scene_id,
                    "frame_id": fid,
                    "camera": cam,
                    "dataset": dataset,
                    "paths": asset_paths,
                },
            )
        return out


class TorchScorer(BaseScorer, nn.Module):
    """PyTorch-backed grasp scorer with pure-pose isolation and single-sample-safe BatchNorm."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _wrap_pure_pose_methods(cls)
        _wrap_bn_init(cls)

    def __init__(
        self,
        *,
        mode: str = "trainable",
        device: str | torch.device | None = None,
        paths: AssetPaths | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.mode = str(mode).strip().lower()
        if self.mode not in {"pretrained", "trainable"}:
            raise ValueError(f"Expected mode in ('pretrained', 'trainable'), got {mode!r}")
        self._device = (
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        self.paths = paths or load_paths()
        self.checkpoint_path: Path | None = None

    @property
    def device(self) -> torch.device:
        return self._device

    def to_device(self, device: str | torch.device) -> TorchScorer:
        self._device = torch.device(device)
        self.to(self._device)
        return self

    def train(self, mode: bool = True) -> TorchScorer:
        nn.Module.train(self, mode)
        if mode:
            _make_bn_single_sample_safe(self)
        return self

    def build_privileged_objective(
        self,
        *,
        paths: AssetPaths | None = None,
        camera: str | None = None,
        dataset: str = "graspnet1b",
        datasets: Sequence[str] | None = None,
    ) -> nn.Module | None:
        """Optional training-only distillation module held outside `self` by `ScorerTrainer`."""
        del paths, camera, dataset, datasets
        return None

    @abstractmethod
    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: Any,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        """Differentiable forward pass for one frame's pure 15-D candidates."""

    def forward_frames(
        self,
        frame_inputs: Sequence[tuple[np.ndarray, Any]],
        *,
        score_only: bool = False,
    ) -> list[dict[str, Tensor]]:
        """Optional batched multi-frame forward; defaults to sequential `forward_frame`."""
        return [self.forward_frame(p, obs, score_only=score_only) for p, obs in frame_inputs]

    def _score_pure_frame(self, poses_15d: np.ndarray, context: dict[str, Any]) -> np.ndarray:
        obs = context.get("obs")
        if obs is None:
            from genre.core.registry import get_dataset

            backend = get_dataset(str(context.get("dataset", "graspnet1b")), paths=self.paths)
            obs = backend.load_frame_observation(
                int(context["scene_id"]),
                int(context["frame_id"]),
                str(context["camera"]),
                scene_poses_cache=context.get("scene_poses_cache"),
            )
        was_training = self.training
        if was_training:
            self.eval()
        try:
            with torch.no_grad():
                outputs = self.forward_frame(poses_15d, obs, score_only=True)
                return outputs["score"].detach().float().cpu().numpy().reshape(-1)
        finally:
            if was_training:
                self.train(True)

    def save_checkpoint(self, path: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
        """Atomically save scorer weights and metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scorer_name": self.name,
            "mode": self.mode,
            "state_dict": self.state_dict(),
            "extra": extra or {},
        }
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            torch.save(payload, tmp)
            tmp.replace(target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return target

    def resolve_checkpoint_path(self, checkpoint: str | Path, *, allow_dir: bool = False) -> Path:
        """Resolve an explicit or `checkpoints_dir`-relative checkpoint path."""
        raw = Path(checkpoint)
        if raw.is_file() or (allow_dir and raw.is_dir()):
            return raw
        if not raw.is_absolute():
            candidate = self.paths.checkpoints_dir / raw
            if candidate.is_file() or (allow_dir and candidate.is_dir()):
                return candidate
        raise FileNotFoundError(f"{self.name}: checkpoint not found: {checkpoint}")

    def load_scorer_checkpoint(self, path: str | Path, *, strict: bool = True) -> None:
        """Load weights from a GenRe checkpoint or raw `state_dict`."""
        ckpt_path = self.resolve_checkpoint_path(path, allow_dir=False)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.load_state_dict(sd, strict=strict)
        self.checkpoint_path = ckpt_path
        self.to(self._device)

    def _finalize_no_ots_init(self, checkpoint: str | Path | None) -> None:
        """Finalize device placement and eval/train guards for scorers without bundled weights."""
        if checkpoint is not None:
            self.load_scorer_checkpoint(checkpoint)
        elif self.mode == "pretrained":
            raise ValueError(
                f"Scorer {self.name!r} has no bundled off-the-shelf weights; "
                "pass `checkpoint=<path>` or use `mode='trainable'`."
            )
        self.to(self._device)
        if self.mode == "pretrained":
            self.eval()
            for param in self.parameters():
                param.requires_grad_(False)
        elif self.training:
            _make_bn_single_sample_safe(self)


def _wrap_pure_pose_methods(cls: type[TorchScorer]) -> None:
    raw_frame = cls.__dict__.get("forward_frame")
    if (
        raw_frame is not None
        and callable(raw_frame)
        and not getattr(raw_frame, "__isabstractmethod__", False)
        and not getattr(raw_frame, "_genre_pure_pose_guarded", False)
    ):

        @functools.wraps(raw_frame)
        def _guarded_frame(
            self: TorchScorer, poses_15d: np.ndarray, obs: Any, *args: Any, **kw: Any
        ) -> dict[str, Tensor]:
            return raw_frame(self, extract_pure_poses(poses_15d), obs, *args, **kw)

        _guarded_frame._genre_pure_pose_guarded = True  # type: ignore[attr-defined]
        cls.forward_frame = _guarded_frame  # type: ignore[method-assign]

    raw_frames = cls.__dict__.get("forward_frames")
    if (
        raw_frames is not None
        and callable(raw_frames)
        and not getattr(raw_frames, "_genre_pure_pose_guarded", False)
    ):

        @functools.wraps(raw_frames)
        def _guarded_frames(
            self: TorchScorer,
            frame_inputs: Sequence[tuple[np.ndarray, Any]],
            *args: Any,
            **kw: Any,
        ) -> list[dict[str, Tensor]]:
            pure = [(extract_pure_poses(p), obs) for p, obs in frame_inputs]
            return raw_frames(self, pure, *args, **kw)

        _guarded_frames._genre_pure_pose_guarded = True  # type: ignore[attr-defined]
        cls.forward_frames = _guarded_frames  # type: ignore[method-assign]


def _wrap_bn_init(cls: type[TorchScorer]) -> None:
    raw_init = cls.__dict__.get("__init__")
    if (
        raw_init is not None
        and callable(raw_init)
        and not getattr(raw_init, "_genre_bn_init_guarded", False)
    ):

        @functools.wraps(raw_init)
        def _guarded_init(self: TorchScorer, *args: Any, **kw: Any) -> None:
            raw_init(self, *args, **kw)
            if getattr(self, "mode", None) == "trainable" and self.training:
                _make_bn_single_sample_safe(self)

        _guarded_init._genre_bn_init_guarded = True  # type: ignore[attr-defined]
        cls.__init__ = _guarded_init  # type: ignore[method-assign]


def _make_bn_single_sample_safe(root: nn.Module) -> None:
    """Prevent BatchNorm training crashes on tiny tail batches (`elems_per_ch < 4`)."""

    def _safe_bn_forward(self_bn: _BatchNorm, x: Tensor) -> Tensor:
        if self_bn.training and x.ndim >= 2 and x.shape[1] > 0:
            elems_per_ch = x.numel() // x.shape[1]
            if elems_per_ch == 0:
                return x
            if elems_per_ch < 4:
                return torch.nn.functional.batch_norm(
                    x,
                    self_bn.running_mean,
                    self_bn.running_var,
                    self_bn.weight,
                    self_bn.bias,
                    training=False,
                    momentum=0.0,
                    eps=self_bn.eps,
                )
        return type(self_bn).forward(self_bn, x)

    for sub in root.modules():
        if type(sub) in (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d) and not getattr(
            sub, "_genre_bn_safe", False
        ):
            sub.forward = types.MethodType(_safe_bn_forward, sub)  # type: ignore[method-assign]
            sub._genre_bn_safe = True  # type: ignore[attr-defined]
