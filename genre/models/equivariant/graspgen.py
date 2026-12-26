"""NVIDIA GraspGen / GraspGenX PointTransformerV3 Discriminator (ICRA 2026).

Reference:
    Murali, Sundaralingam, Fox, Eppner et al. (NVIDIA), "GraspGen: A Diffusion-based
    Framework for 6-DOF Grasping with On-Generator Training", ICRA 2026.
    Official repos: https://github.com/NVlabs/GraspGen & https://github.com/NVlabs/GraspGenX
    Local repo: `GraspGenX`
    Local official weights: `checkpoints/graspgenx/release/dis/epoch_1056.pth`

Segments foreground objects via `label/*.png`, encodes each object cloud once
with `PointTransformerV3Vanilla` (`512-D`), conditions on `franka_panda` `sweep_volume_v2`,
and evaluates arbitrary external `(N_f, 15)` candidates in batch.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from genre.core.paths import AssetPaths, resolve_third_party_dir
from genre.datasets.obs import FrameObservation
from genre.kernels.crops import assign_candidates_to_segmented_objects_torch
from genre.kernels.pointnet2 import graspnet_poses_to_franka_torch
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


@dataclass(frozen=True)
class _GraspGenConfig:
    gripper_name: str = "franka_panda"
    num_obj_points: int = 3500
    tip_offset_m: float = 0.125
    dropout: float = 0.1
    batch_size: int = 256


_GRASPGEN_PARAM_KEYS = frozenset(_GraspGenConfig.__dataclass_fields__)


def _parse_graspgen_config(params: dict[str, Any]) -> _GraspGenConfig:
    unknown = sorted(set(params) - _GRASPGEN_PARAM_KEYS)
    if unknown:
        raise TypeError(
            f"GraspGenDiscriminatorScorer got unexpected keyword argument(s): {unknown}"
        )
    return _GraspGenConfig(**params)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def _load_gripper_sweep_volume_vec(repo_dir: Path, gripper_name: str) -> np.ndarray:
    """Load 12-D `[extents, offset, extents2, offset2]` directly from gripper `config.json`."""
    cfg_path = repo_dir / "assets" / "x_grippers" / gripper_name / "config.json"
    if cfg_path.is_file():
        sv = json.loads(cfg_path.read_text(encoding="utf-8"))["sweep_volume"]
        sweep_volume = np.concatenate(
            [
                np.asarray(sv["extents"], dtype=np.float64),
                np.asarray(sv["offset"], dtype=np.float64),
            ],
            axis=0,
        )
        sweep_volume_mid = np.concatenate(
            [
                np.asarray(sv["extents2"], dtype=np.float64),
                np.asarray(sv["offset2"], dtype=np.float64),
            ],
            axis=0,
        )
        return np.concatenate([sweep_volume, sweep_volume_mid], axis=0).astype(np.float32)

    from graspgenx.x_grippers import resolve_gripper_info

    gripper_info = resolve_gripper_info(gripper_name, str(repo_dir / "assets"))
    return np.concatenate(
        [gripper_info.sweep_volume, gripper_info.sweep_volume_mid], axis=0
    ).astype(np.float32)


def _set_ptv3_flash_for_device(module: nn.Module, device: torch.device) -> None:
    """Configure PTv3 attention for CPU/CUDA and deterministic serialization in eval mode."""
    use_flash = device.type == "cuda"
    for sub in module.modules():
        if hasattr(sub, "shuffle_orders"):
            sub.shuffle_orders = bool(sub.training)
        if sub.__class__.__name__ == "VanillaSerializedAttention":
            sub.enable_flash = use_flash
            if not use_flash:
                sub.enable_rpe = False
                sub.upcast_attention = True
                sub.upcast_softmax = True


_DEFAULT_GRASPGEN_DIS_CFG: dict[str, Any] = {
    "checkpoint": None,
    "checkpoint_object_encoder_pretrained": None,
    "object_backbone": "ptv3vanilla",
    "gripper_backbone": "sweep_volume_v2",
    "pointnet_version": "v2",
    "num_embed_dim": 256,
    "num_object_dim": 512,
    "num_gripper_dim": 512,
    "grasp_repr": "r3_so3",
    "pose_repr": "mlp",
    "topk_ratio": 1.0,
    "kappa": 3.27,
    "ptv3": {"grid_size": 0.01},
    "ptv3vanilla": {"grid_size": 0.01, "output_dim": 512, "enable_flash": True},
}


def _resolve_graspgen_ckpt_and_cfg(
    scorer: GraspGenDiscriminatorScorer,
    checkpoint: str | Path | None,
    default_dis_dir: Path,
) -> tuple[Path | None, Path]:
    if checkpoint is not None:
        resolved = scorer.resolve_checkpoint_path(checkpoint, allow_dir=True)
        if resolved.is_dir():
            dis_sub = resolved / "dis" if (resolved / "dis").is_dir() else resolved
            pth_files = sorted(dis_sub.glob("*.pth"))
            if not pth_files:
                raise FileNotFoundError(f"graspgen: no *.pth checkpoint found in {dis_sub}")
            return pth_files[0], dis_sub / "config.yaml"
        parent_cfg = resolved.parent / "config.yaml"
        return resolved, parent_cfg if parent_cfg.is_file() else (default_dis_dir / "config.yaml")
    if scorer.mode == "pretrained":
        ckpt = scorer.resolve_checkpoint_path(default_dis_dir / "epoch_1056.pth", allow_dir=False)
        return ckpt, default_dis_dir / "config.yaml"
    return None, default_dis_dir / "config.yaml"


def _load_graspgen_weights(scorer: GraspGenDiscriminatorScorer, ckpt_path: Path) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "scorer_name" in payload and "state_dict" in payload:
        scorer.load_scorer_checkpoint(ckpt_path)
        return
    sd_raw = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    cleaned: dict[str, Any] = {}
    for k, v in sd_raw.items():
        key = k[len("module.") :] if k.startswith("module.") else k
        if key.startswith("discriminator."):
            key = key[len("discriminator.") :]
        if scorer.mode == "trainable" and key.startswith("prediction_head.4."):
            continue
        cleaned[key] = v
    scorer.discriminator.load_state_dict(cleaned, strict=True)


def _build_ptv3_input(scaled_pcs: Tensor, grid_size: float, device: torch.device) -> dict[str, Any]:
    k_obj, n_obj_pts = int(scaled_pcs.shape[0]), int(scaled_pcs.shape[1])
    flat_pcs = scaled_pcs.reshape(-1, 3)
    return {
        "coord": flat_pcs,
        "feat": flat_pcs,
        "grid_size": grid_size,
        "offset": torch.arange(1, k_obj + 1, device=device, dtype=torch.long) * n_obj_pts,
        "batch": torch.arange(k_obj, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(k_obj, n_obj_pts)
        .reshape(-1),
        "_num_objs": k_obj,
        "_bincount_list": [n_obj_pts] * k_obj,
    }


@register_scorer("graspgen")
class GraspGenDiscriminatorScorer(TorchScorer):
    """NVIDIA GraspGen / GraspGenX PTv3 Discriminator (`pretrained` OTS & `trainable`)."""

    total_feat_dim = 256 + 512 + 512  # sample(256) + object(512) + gripper(512) = 1280

    def __init__(
        self,
        *,
        mode: str = "pretrained",
        checkpoint: str | Path | None = None,
        device: str | torch.device | None = None,
        paths: AssetPaths | None = None,
        **params: Any,
    ) -> None:
        super().__init__(mode=mode, device=device, paths=paths)
        cfg = _parse_graspgen_config(params)
        self.num_obj_points = int(cfg.num_obj_points)
        self.tip_offset_m = float(cfg.tip_offset_m)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"graspgen: batch_size must be >= 1, got {cfg.batch_size}")

        repo_dir = resolve_third_party_dir("GraspGenX")
        gd_dir = repo_dir / "ext" / "gripper_descriptions"
        os.environ.setdefault(
            "GRASPGENX_GRIPPER_CFG_DIR",
            str(gd_dir if gd_dir.is_dir() else (repo_dir / "assets")),
        )
        _prepend_sys_path(repo_dir)
        logging.getLogger("graspgenx").setLevel(logging.WARNING)

        import omegaconf
        from graspgenx.models.discriminator import GraspGenDiscriminator
        from graspgenx.models.model_utils import convert_to_ptv3_pc_format
        from graspgenx.utils.transformations import matrix_to_rt

        self._convert_to_ptv3 = convert_to_ptv3_pc_format
        self._matrix_to_rt = matrix_to_rt

        default_dis_dir = self.paths.checkpoints_dir / "graspgenx" / "release" / "dis"
        ckpt_path, cfg_yaml = _resolve_graspgen_ckpt_and_cfg(self, checkpoint, default_dis_dir)
        if cfg_yaml.is_file():
            self.dis_cfg = omegaconf.OmegaConf.load(str(cfg_yaml)).discriminator
        elif self.mode == "trainable" and checkpoint is None:
            self.dis_cfg = omegaconf.OmegaConf.create(_DEFAULT_GRASPGEN_DIS_CFG)
        else:
            raise FileNotFoundError(
                f"graspgen: required discriminator config.yaml not found: {cfg_yaml}"
            )
        self.discriminator = GraspGenDiscriminator.from_config(self.dis_cfg)

        sweep_vec = _load_gripper_sweep_volume_vec(repo_dir, str(cfg.gripper_name))
        self.register_buffer(
            "sweep_volume_vec", torch.from_numpy(sweep_vec).unsqueeze(0), persistent=False
        )
        self._init_heads(float(cfg.dropout))
        if ckpt_path is not None:
            _load_graspgen_weights(self, ckpt_path)

        self.to(self.device)
        _set_ptv3_flash_for_device(self.discriminator, self.device)
        self._ptv3_cfg_state: tuple[torch.device, bool] = (self.device, bool(self.training))
        if self.mode == "pretrained":
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    def _init_heads(self, dropout: float) -> None:
        if self.mode == "trainable":
            pred_dim = int(self.discriminator.prediction_head[-1].in_features)
            self.readout_dim = pred_dim
            self.discriminator.prediction_head[-1] = nn.Identity()
            self.geom_proj: nn.Module | None = nn.Sequential(
                nn.Linear(3, 64), nn.LayerNorm(64), nn.GELU()
            )
            self.readout_fusion: nn.Module | None = nn.Sequential(
                nn.Linear(pred_dim + 64, pred_dim), nn.LayerNorm(pred_dim), nn.GELU()
            )
            self.heads: ScorerHeadBundle | None = ScorerHeadBundle(pred_dim, dropout=dropout)
            return
        self.readout_dim = self.total_feat_dim
        self.geom_proj = None
        self.readout_fusion = None
        self.heads = None

    def train(self, mode: bool = True) -> GraspGenDiscriminatorScorer:
        super().train(mode)
        if hasattr(self, "discriminator"):
            state = (self.device, bool(mode))
            if getattr(self, "_ptv3_cfg_state", None) != state:
                _set_ptv3_flash_for_device(self.discriminator, self.device)
                self._ptv3_cfg_state = state
        return self

    def to_device(self, device: str | torch.device) -> GraspGenDiscriminatorScorer:
        super().to_device(device)
        if hasattr(self, "discriminator"):
            _set_ptv3_flash_for_device(self.discriminator, self.device)
            self._ptv3_cfg_state = (self.device, bool(self.training))
        return self

    def _empty_output(self, n: int, *, score_only: bool) -> dict[str, Tensor]:
        if self.heads is not None:
            zeros = torch.zeros((n, self.readout_dim), dtype=torch.float32, device=self.device)
            return self.heads(zeros, score_only=score_only)
        return {"score": torch.zeros((n,), dtype=torch.float32, device=self.device)}

    def _score_pretrained(
        self,
        grasps_rt: Tensor,
        obj_embs: Tensor,
        grip_emb_single: Tensor,
        cand_obj_t: Tensor,
        *,
        eff_bs: int,
    ) -> dict[str, Tensor]:
        n = int(grasps_rt.shape[0])
        score_chunks: list[Tensor] = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            s_emb = self.discriminator.sample_encoder(grasps_rt[st:ed])
            o_emb = obj_embs[cand_obj_t[st:ed]]
            g_emb = grip_emb_single.expand(ed - st, -1)
            logits = self.discriminator.prediction_head(torch.cat([s_emb, o_emb, g_emb], dim=-1))
            score_chunks.append(torch.sigmoid(logits.squeeze(-1)))
        scores = score_chunks[0] if len(score_chunks) == 1 else torch.cat(score_chunks, dim=0)
        return {"score": scores}

    def _score_trainable(
        self,
        poses_15d: np.ndarray,
        grasps_rt: Tensor,
        obj_embs: Tensor,
        grip_emb_single: Tensor,
        cand_obj_t: Tensor,
        *,
        eff_bs: int,
        score_only: bool,
    ) -> dict[str, Tensor]:
        assert (
            self.heads is not None
            and self.geom_proj is not None
            and self.readout_fusion is not None
        )
        n = int(grasps_rt.shape[0])
        geom_emb = self.geom_proj(
            torch.from_numpy(poses_15d[:, 0:3]).to(self.device, dtype=torch.float32)
        )
        feat_chunks: list[Tensor] = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            s_emb = self.discriminator.sample_encoder(grasps_rt[st:ed])
            o_emb = obj_embs[cand_obj_t[st:ed]]
            g_emb = grip_emb_single.expand(ed - st, -1)
            h_pred = self.discriminator.prediction_head(torch.cat([s_emb, o_emb, g_emb], dim=-1))
            feat_chunks.append(self.readout_fusion(torch.cat([h_pred, geom_emb[st:ed]], dim=-1)))
        feats = feat_chunks[0] if len(feat_chunks) == 1 else torch.cat(feat_chunks, dim=0)
        return self.heads(feats, score_only=score_only)

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            return self._empty_output(0, score_only=score_only)

        obj_clouds_t, obj_means_t, cand_obj_t = assign_candidates_to_segmented_objects_torch(
            obs,
            poses_15d,
            num_obj_points=self.num_obj_points,
            min_obj_points=32,
            seed=3000 + obs.scene_id * 256 + obs.frame_id,
            device=self.device,
        )
        if obj_clouds_t.shape[0] == 0:
            return self._empty_output(n, score_only=score_only)

        centered_objs = obj_clouds_t - obj_means_t.unsqueeze(1)
        kappa = self.discriminator.kappa
        scaled_pcs = (kappa * centered_objs) if kappa is not None else centered_objs
        ptv3_in = _build_ptv3_input(scaled_pcs, self.discriminator.grid_size, self.device)
        obj_embs = self.discriminator.object_encoder(ptv3_in)
        grip_emb_single = self.discriminator.gripper_encoder(self.sweep_volume_vec)

        grasps_t = graspnet_poses_to_franka_torch(
            poses_15d, tip_offset_m=self.tip_offset_m, closing_axis="x", device=self.device
        )
        grasps_t[:, :3, 3] = grasps_t[:, :3, 3] - obj_means_t[cand_obj_t]
        grasps_rt = self._matrix_to_rt(grasps_t, self.discriminator.grasp_repr, kappa=kappa)

        eff_bs = max(self.batch_size, 1024) if self.device.type == "cuda" else self.batch_size
        if self.mode == "pretrained":
            return self._score_pretrained(
                grasps_rt, obj_embs, grip_emb_single, cand_obj_t, eff_bs=eff_bs
            )
        return self._score_trainable(
            poses_15d,
            grasps_rt,
            obj_embs,
            grip_emb_single,
            cand_obj_t,
            eff_bs=eff_bs,
            score_only=score_only,
        )
