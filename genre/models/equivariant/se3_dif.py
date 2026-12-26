"""SE(3)-DiffusionFields energy-based & equivariant scorer (ICRA 2023).

Reference:
    Urain, Funk, Peters, Chalvatzaki, "SE(3)-DiffusionFields: Learning smooth cost
    functions for joint grasp and motion optimization through diffusion", ICRA 2023.
    Official repo: https://github.com/TheCamusean/grasp_diffusion (`grasp_diffusion`)
    Local official weights: `checkpoints/se3_dif/partial_grasp_dif/model.pth`

Evaluates any external 6-DoF grasp candidate in a single forward pass via negative
learned energy `-E(H_cand, t_eps)` (`0` Langevin sampling steps required).
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genre.core.paths import AssetPaths, resolve_third_party_dir
from genre.datasets.obs import FrameObservation
from genre.kernels.crops import assign_candidates_to_segmented_objects_torch
from genre.kernels.pointnet2 import graspnet_poses_to_franka_torch
from genre.kernels.vn import can_use_triton_vn, vn_leaky_relu_3c
from genre.models._compat import ensure_theseus_shim
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle

_SE3_VN_EPS: float = 1e-6


@dataclass(frozen=True)
class _SE3DifConfig:
    scale_factor: float = 8.0
    num_obj_points: int = 512
    tip_offset_m: float = 0.105
    t_eps: float = 1e-3
    dropout: float = 0.1
    batch_size: int = 256


_SE3_DIF_PARAM_KEYS = frozenset(_SE3DifConfig.__dataclass_fields__)


def _parse_se3_dif_config(params: dict[str, Any]) -> _SE3DifConfig:
    unknown = sorted(set(params) - _SE3_DIF_PARAM_KEYS)
    if unknown:
        raise TypeError(f"SE3DiffusionEnergyScorer got unexpected keyword argument(s): {unknown}")
    return _SE3DifConfig(**params)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


def _vn_act_3c(x: Tensor, actvn: nn.Module) -> Tensor:
    d = F.linear(x, actvn.map_to_dir.weight)
    if d.shape[-1] == 1 and x.shape[-1] != 1:
        d = d.expand_as(x)
    return vn_leaky_relu_3c(x, d, float(actvn.negative_slope), eps=_SE3_VN_EPS)


def _run_vnn_res_block(blk: nn.Module, x: Tensor) -> Tensor:
    h = F.linear(_vn_act_3c(x, blk.actvn_0), blk.fc_0.map_to_feat.weight)
    dx = F.linear(_vn_act_3c(h, blk.actvn_1), blk.fc_1.map_to_feat.weight)
    xs = F.linear(x, blk.shortcut.map_to_feat.weight) if blk.shortcut is not None else x
    return xs + dx


def _forward_vnn_resnet_fast(vision_encoder: nn.Module, pc: Tensor) -> Tensor:
    """Exact `VNNPointnet2.forward` in `(B, N, 3, C)` layout using Triton `vn_leaky_relu_3c`."""
    vr = getattr(vision_encoder, "vnn_resnet", None)
    if (
        vr is None
        or not can_use_triton_vn(pc)
        or getattr(vr, "meta_output", None) is not None
        or bool(getattr(vr.conv_pos, "use_batchnorm", False))
    ):
        return vision_encoder(pc)

    bsz, n_pts, _ = pc.shape
    k = int(vr.k)
    inner = -2.0 * torch.bmm(pc, pc.transpose(1, 2))
    xx = (pc * pc).sum(dim=2, keepdim=True)
    idx = (-xx.transpose(1, 2) - inner - xx).topk(k=k, dim=-1).indices

    flat_idx = idx.reshape(bsz, n_pts * k)
    nb = torch.gather(pc, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(bsz, n_pts, k, 3)
    cent = pc.unsqueeze(2).expand(-1, -1, k, -1)
    feat = torch.stack((nb - cent, cent, torch.linalg.cross(nb, cent, dim=-1)), dim=-1)

    p0 = F.linear(feat, vr.conv_pos.map_to_feat.weight)
    d0 = F.linear(feat, vr.conv_pos.map_to_dir.weight)
    if d0.shape[-1] == 1 and p0.shape[-1] != 1:
        d0 = d0.expand_as(p0)
    net = vn_leaky_relu_3c(p0, d0, float(vr.conv_pos.negative_slope), eps=_SE3_VN_EPS).mean(dim=2)
    net = F.linear(net, vr.fc_pos.map_to_feat.weight)

    for blk in (vr.block_0, vr.block_1, vr.block_2, vr.block_3):
        net = _run_vnn_res_block(blk, net)
        net = torch.cat((net, net.mean(dim=1, keepdim=True).expand_as(net)), dim=-1)

    net = _run_vnn_res_block(vr.block_4, net).mean(dim=1)
    c_3 = F.linear(_vn_act_3c(net, vr.actvn_c), vr.fc_c.map_to_feat.weight)
    return c_3.transpose(1, 2).reshape(bsz, -1)


_DEFAULT_SE3_DIF_SPECS: dict[str, Any] = {
    "NetworkArch": "PointcloudGraspDiffusion",
    "NetworkSpecs": {
        "feature_encoder": {
            "enc_dim": 132,
            "in_dim": 3,
            "out_dim": 7,
            "dims": [512, 512, 512, 512, 512, 512, 512, 512],
            "dropout": [0, 1, 2, 3, 4, 5, 6, 7],
            "dropout_prob": 0.2,
            "norm_layers": [0, 1, 2, 3, 4, 5, 6, 7],
            "latent_in": [4],
            "xyz_in_all": False,
            "use_tanh": False,
            "latent_dropout": False,
            "weight_norm": True,
        },
        "encoder": {"latent_size": 132, "hidden_dim": 512},
        "points": {"n_points": 30, "loc": [0.0, 0.0, 0.5], "scale": [0.7, 0.5, 0.7]},
        "decoder": {"hidden_dim": 512},
    },
}


def _resolve_se3_dif_specs(
    ckpt_path: Path | None,
    default_ckpt: Path,
    *,
    mode: str,
    checkpoint: str | Path | None,
) -> dict[str, Any]:
    candidates: list[Path] = []
    if ckpt_path is not None:
        candidates.append(ckpt_path.parent / "params.json")
    candidates.append(default_ckpt.parent / "params.json")
    params_path = next((p for p in candidates if p.is_file()), None)
    if params_path is not None:
        return json.loads(params_path.read_text(encoding="utf-8"))
    if mode == "trainable" and checkpoint is None:
        return copy.deepcopy(_DEFAULT_SE3_DIF_SPECS)
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"se3_dif: required params.json not found (searched: {searched})")


def _load_se3_dif_weights(scorer: SE3DiffusionEnergyScorer, ckpt_path: Path) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload and "scorer_name" in payload:
        scorer.load_scorer_checkpoint(ckpt_path)
        return
    model_sd = payload
    if scorer.mode == "trainable":
        model_sd = {k: v for k, v in model_sd.items() if not k.startswith("decoder.3.")}
    scorer.model.load_state_dict(model_sd, strict=True)


@register_scorer("se3_dif")
class SE3DiffusionEnergyScorer(TorchScorer):
    """SE(3)-DiffusionFields (ICRA 2023) single-step negative energy `-E(H, t_eps)` scorer."""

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
        cfg = _parse_se3_dif_config(params)
        self.scale_factor = float(cfg.scale_factor)
        self.num_obj_points = int(cfg.num_obj_points)
        self.tip_offset_m = float(cfg.tip_offset_m)
        self.t_eps = float(cfg.t_eps)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"se3_dif: batch_size must be >= 1, got {cfg.batch_size}")

        ensure_theseus_shim()
        _prepend_sys_path(resolve_third_party_dir("grasp_diffusion"))
        from se3dif.models.loader import load_pointcloud_grasp_diffusion

        default_ckpt = self.paths.checkpoints_dir / "se3_dif" / "partial_grasp_dif" / "model.pth"
        ckpt_path: Path | None = None
        if checkpoint is not None:
            ckpt_path = self.resolve_checkpoint_path(checkpoint, allow_dir=False)
        elif self.mode == "pretrained":
            ckpt_path = self.resolve_checkpoint_path(default_ckpt, allow_dir=False)

        specs = _resolve_se3_dif_specs(
            ckpt_path, default_ckpt, mode=self.mode, checkpoint=checkpoint
        )
        self.model = load_pointcloud_grasp_diffusion(
            {
                "device": self.device,
                "NetworkArch": specs["NetworkArch"],
                "NetworkSpecs": specs["NetworkSpecs"],
            }
        )

        n_ctrl = int(self.model.points.shape[0])
        self.psi_dim = int(specs["NetworkSpecs"]["feature_encoder"]["out_dim"]) * n_ctrl
        if self.mode == "trainable":
            dec_dim = int(self.model.decoder[-1].in_features)
            self.model.decoder[-1] = nn.Identity()
            self.geom_proj: nn.Module | None = nn.Sequential(
                nn.Linear(3, 32), nn.LayerNorm(32), nn.GELU()
            )
            self.readout_fusion: nn.Module | None = nn.Sequential(
                nn.Linear(dec_dim + 32, 256), nn.LayerNorm(256), nn.GELU()
            )
            self.heads: ScorerHeadBundle | None = ScorerHeadBundle(256, dropout=float(cfg.dropout))
        else:
            self.geom_proj = None
            self.readout_fusion = None
            self.heads = None

        if ckpt_path is not None:
            _load_se3_dif_weights(self, ckpt_path)

        self.to(self.device)
        self._internal_refs_device: torch.device | None = None
        self._move_internal_device_refs(self.device)
        if self.mode == "pretrained":
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    def _move_internal_device_refs(self, dev: torch.device) -> None:
        if getattr(self, "_internal_refs_device", None) == dev:
            return
        for mod in self.model.modules():
            if hasattr(mod, "device"):
                mod.device = dev
        self._internal_refs_device = dev

    def to_device(self, device: str | torch.device) -> SE3DiffusionEnergyScorer:
        super().to_device(device)
        self._move_internal_device_refs(self.device)
        return self

    def _empty_output(self, n: int, *, score_only: bool) -> dict[str, Tensor]:
        if self.heads is not None:
            zeros = torch.zeros((n, 256), dtype=torch.float32, device=self.device)
            return self.heads(zeros, score_only=score_only)
        return {"score": torch.zeros((n,), dtype=torch.float32, device=self.device)}

    def _score_pretrained(
        self,
        h_t: Tensor,
        z_obj: Tensor,
        cand_obj_t: Tensor,
        *,
        eff_bs: int,
    ) -> dict[str, Tensor]:
        n = int(h_t.shape[0])
        neg_energies: list[Tensor] = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            self.model.z = z_obj[cand_obj_t[st:ed]]
            t_phase = torch.full((ed - st,), self.t_eps, device=self.device, dtype=torch.float32)
            neg_energies.append(-self.model(h_t[st:ed], t_phase).squeeze(-1))
        return {"score": torch.cat(neg_energies, dim=0)}

    def _score_trainable(
        self,
        poses_15d: np.ndarray,
        h_t: Tensor,
        z_obj: Tensor,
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
        n = int(h_t.shape[0])
        geom_emb = self.geom_proj(
            torch.from_numpy(poses_15d[:, 0:3]).to(self.device, dtype=torch.float32)
        )
        dec_chunks: list[Tensor] = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            z_b = z_obj[cand_obj_t[st:ed]]
            p = self.model.geometry_encoder(h_t[st:ed], self.model.points)
            k_ext = torch.full(
                (ed - st, p.shape[1]), self.t_eps, device=self.device, dtype=torch.float32
            )
            z_ext = z_b.unsqueeze(1).expand(-1, p.shape[1], -1)
            psi = self.model.feature_encoder(p, k_ext, z_ext).reshape(ed - st, -1)
            dec_chunks.append(self.model.decoder(psi))
        dec_all = dec_chunks[0] if len(dec_chunks) == 1 else torch.cat(dec_chunks, dim=0)
        feats = self.readout_fusion(torch.cat([dec_all, geom_emb], dim=-1))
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
            seed=1000 + obs.scene_id * 256 + obs.frame_id,
            device=self.device,
        )
        if obj_clouds_t.shape[0] == 0:
            return self._empty_output(n, score_only=score_only)

        self._move_internal_device_refs(self.device)
        pcs_scaled = (obj_clouds_t - obj_means_t.unsqueeze(1)) * self.scale_factor
        z_obj = _forward_vnn_resnet_fast(self.model.vision_encoder, pcs_scaled)

        h_t = graspnet_poses_to_franka_torch(
            poses_15d, tip_offset_m=self.tip_offset_m, device=self.device
        )
        h_t[:, :3, 3] = (h_t[:, :3, 3] - obj_means_t[cand_obj_t]) * self.scale_factor

        eff_bs = max(self.batch_size, 1024) if self.device.type == "cuda" else self.batch_size
        if self.mode == "pretrained":
            return self._score_pretrained(h_t, z_obj, cand_obj_t, eff_bs=eff_bs)
        return self._score_trainable(
            poses_15d, h_t, z_obj, cand_obj_t, eff_bs=eff_bs, score_only=score_only
        )
