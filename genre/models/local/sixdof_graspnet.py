"""6-DoF GraspNet PointNet++ Evaluator (ICCV 2019) — Pretrained OTS & Trainable.

Reference:
    Mousavian, Eppner, Fox, "6-DoF GraspNet: Variational Grasp Generation for Object
    Manipulation", ICCV 2019.
    Official repos: https://github.com/NVlabs/6dof-graspnet & https://github.com/jsll/pytorch_6dof-graspnet
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from genre.core.paths import EXTERNAL_DIR, AssetPaths, resolve_third_party_dir
from genre.datasets.obs import FrameObservation
from genre.kernels._triton_pn2 import (
    bn_exact_chunk_checkpoint,
    can_use_triton_pn2,
    get_active_replay_buffer,
    run_pointnet_mlp_pairs_triton,
    run_pointnet_sa_grouped_triton,
)
from genre.kernels.crops import assign_candidates_to_segmented_objects_torch, fps_batched_torch
from genre.kernels.pointnet2 import (
    _ball_query_indices,
    _extract_1x1_mlp_spec,
    ball_query_and_group_nhwc,
    graspnet_poses_to_franka_torch,
    run_pointnet_mlp_nhwc_amax,
)
from genre.kernels.runtime import choose_training_batch_and_ckpt
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


def _try_load_fgc_pn2_cuda(pn2_pure_dir: str) -> Any | None:
    if pn2_pure_dir in sys.path:
        sys.path.remove(pn2_pure_dir)
    sys.path.insert(0, pn2_pure_dir)

    fgc_root = resolve_third_party_dir("FGC-GraspNet")
    ext_pn2_dir = EXTERNAL_DIR / "FGC-GraspNet" / "pointnet2"
    fgc_roots: list[str] = [str(fgc_root)]
    if ext_pn2_dir.is_dir():
        ext_pn2_str = str(ext_pn2_dir)
        ext_fgc_root = str(ext_pn2_dir.parent)
        if ext_fgc_root not in fgc_roots:
            fgc_roots.append(ext_fgc_root)
        if ext_pn2_str != pn2_pure_dir and ext_pn2_str not in sys.path:
            sys.path.insert(1, ext_pn2_str)

    # Isolate `pointnet2` from stale third-party imports (e.g., `L2G/pointnet2`) so
    # `import pointnet2._ext` inside `FGC-GraspNet/pointnet2/pointnet2_utils.py` resolves cleanly.
    saved_pn2_mods: dict[str, Any] = {}
    stale_pn2 = sys.modules.get("pointnet2")
    stale_file = str(getattr(stale_pn2, "__file__", "") or "")
    if stale_pn2 is not None and not any(stale_file.startswith(r) for r in fgc_roots):
        for key in [m for m in list(sys.modules) if m == "pointnet2" or m.startswith("pointnet2.")]:
            saved_pn2_mods[key] = sys.modules.pop(key)

    for root_s in reversed(fgc_roots):
        if root_s in sys.path:
            sys.path.remove(root_s)
        sys.path.insert(0, root_s)
    try:
        import pointnet2_utils as pn2_cuda
    except (ImportError, OSError):
        if saved_pn2_mods:
            sys.modules.update(saved_pn2_mods)
        return None
    return pn2_cuda


class _GroupAll(nn.Module):
    def __init__(self, use_xyz: bool = True) -> None:
        super().__init__()
        self.use_xyz = use_xyz

    def forward(
        self, xyz: Tensor, new_xyz: Tensor | None, features: Tensor | None = None
    ) -> Tensor:
        del new_xyz
        grouped_xyz = xyz.transpose(1, 2).unsqueeze(2)
        if features is None:
            return grouped_xyz
        grouped_feat = features.unsqueeze(2)
        return torch.cat([grouped_xyz, grouped_feat], dim=1) if self.use_xyz else grouped_feat


class _DeviceAwareQueryAndGroup(nn.Module):
    def __init__(
        self, radius: float, nsample: int, *, use_xyz: bool = True, pn2_cuda: Any | None = None
    ) -> None:
        super().__init__()
        self.radius = float(radius)
        self.nsample = int(nsample)
        self.use_xyz = bool(use_xyz)
        self._cuda_grouper = (
            pn2_cuda.QueryAndGroup(self.radius, self.nsample, use_xyz=self.use_xyz)
            if pn2_cuda is not None
            else None
        )

    def forward(self, xyz: Tensor, new_xyz: Tensor, features: Tensor | None = None) -> Tensor:
        if xyz.is_cuda and self._cuda_grouper is not None:
            with torch.autocast(device_type=xyz.device.type, enabled=False):
                return self._cuda_grouper(
                    xyz.float().contiguous(),
                    new_xyz.float().contiguous(),
                    None if features is None else features.float().contiguous(),
                )

        bsz, n_src, _ = xyz.shape
        m_cent = new_xyz.shape[1]
        k = min(self.nsample, n_src)
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            dists = torch.cdist(
                new_xyz.float(), xyz.float(), compute_mode="donot_use_mm_for_euclid_dist"
            )
            d_top, idx_top = torch.topk(dists, k=k, dim=-1, largest=False)
            first_idx = idx_top[:, :, :1].expand_as(idx_top)
            idx = torch.where(d_top <= self.radius, idx_top, first_idx)
            if k < self.nsample:
                idx = torch.cat([idx, idx[:, :, :1].expand(-1, -1, self.nsample - k)], dim=-1)

        flat_idx = idx.reshape(bsz, m_cent * self.nsample)
        gathered_xyz = torch.gather(xyz, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(
            bsz, m_cent, self.nsample, 3
        )
        rel_xyz = (gathered_xyz - new_xyz.unsqueeze(2)).permute(0, 3, 1, 2).contiguous()
        if features is None:
            return rel_xyz
        c_dim = features.shape[1]
        feat_t = features.transpose(1, 2).contiguous()
        gathered_f = torch.gather(feat_t, 1, flat_idx.unsqueeze(-1).expand(-1, -1, c_dim)).view(
            bsz, m_cent, self.nsample, c_dim
        )
        grouped_f = gathered_f.permute(0, 3, 1, 2).contiguous()
        return torch.cat([rel_xyz, grouped_f], dim=1) if self.use_xyz else grouped_f


def _build_replay_or_compute_index(replay_buf: Any | None, compute_fn: Any) -> Tensor:
    if replay_buf is not None and replay_buf.mode == "replay":
        return replay_buf.next_index()
    idx = compute_fn()
    if replay_buf is not None and replay_buf.mode == "record":
        replay_buf.record_index(idx)
    return idx


def _pairs_have_bn_affine(pairs: list[tuple[nn.Conv2d, nn.BatchNorm2d | None]]) -> bool:
    return all(bn is None or (bn.weight is not None and bn.bias is not None) for _, bn in pairs)


class _PointnetSAModuleBase(nn.Module):
    _pn2_cuda: Any | None = None

    def __init__(
        self,
        *,
        mlp: list[int],
        npoint: int | None = None,
        radius: float | None = None,
        nsample: int | None = None,
        bn: bool = True,
        use_xyz: bool = True,
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.use_xyz = use_xyz
        if npoint is not None:
            assert radius is not None and nsample is not None
            grouper: nn.Module = _DeviceAwareQueryAndGroup(
                radius, nsample, use_xyz=use_xyz, pn2_cuda=self._pn2_cuda
            )
        else:
            grouper = _GroupAll(use_xyz=use_xyz)
        self.groupers = nn.ModuleList([grouper])

        mlp_spec = list(mlp)
        if use_xyz:
            mlp_spec[0] += 3
        layers: list[nn.Module] = []
        for idx in range(len(mlp_spec) - 1):
            layers.append(nn.Conv2d(mlp_spec[idx], mlp_spec[idx + 1], kernel_size=1, bias=not bn))
            if bn:
                layers.append(nn.BatchNorm2d(mlp_spec[idx + 1]))
            layers.append(nn.ReLU(inplace=True))
        self.mlps = nn.ModuleList([nn.Sequential(*layers)])

    def _forward_sampled(self, xyz_c: Tensor, feat_c: Tensor | None) -> tuple[Tensor, Tensor]:
        assert self.npoint is not None
        replay_buf = get_active_replay_buffer()
        rad = float(self.groupers[0].radius)
        ns = int(self.groupers[0].nsample)
        fps_idx = _build_replay_or_compute_index(
            replay_buf, lambda: fps_batched_torch(xyz_c, self.npoint)
        )
        new_xyz = torch.gather(xyz_c, 1, fps_idx.unsqueeze(-1).expand(-1, -1, 3)).contiguous()
        pairs = _extract_1x1_mlp_spec(self.mlps[0]) if can_use_triton_pn2(xyz_c, ns) else None
        if (
            pairs is not None
            and xyz_c.shape[0] * new_xyz.shape[1] * ns > 0
            and _pairs_have_bn_affine(pairs)
        ):
            idx = _build_replay_or_compute_index(
                replay_buf, lambda: _ball_query_indices(xyz_c, new_xyz, radius=rad, nsample=ns)
            )
            out = run_pointnet_sa_grouped_triton(
                xyz_c,
                new_xyz,
                feat_c,
                idx,
                pairs,
                radius=rad,
                use_xyz=self.use_xyz,
                normalize_xyz=False,
                training=self.training,
            )
            return new_xyz, out
        grouped_nhwc = ball_query_and_group_nhwc(
            xyz_c,
            new_xyz,
            feat_c,
            radius=rad,
            nsample=ns,
            use_xyz=self.use_xyz,
            normalize_xyz=False,
        )
        return new_xyz, run_pointnet_mlp_nhwc_amax(
            grouped_nhwc, self.mlps[0], training=self.training
        )

    def _forward_group_all(self, xyz_c: Tensor, feat_c: Tensor | None) -> tuple[None, Tensor]:
        rel_nhwc = xyz_c.unsqueeze(1)
        is_ac = torch.is_autocast_enabled(xyz_c.device.type)
        ac_dt = torch.get_autocast_dtype(xyz_c.device.type) if is_ac else None
        if ac_dt is not None and rel_nhwc.dtype != ac_dt:
            rel_nhwc = rel_nhwc.to(ac_dt)
        if feat_c is not None:
            f_nhwc = feat_c.transpose(1, 2).unsqueeze(1)
            if ac_dt is not None and f_nhwc.dtype != ac_dt:
                f_nhwc = f_nhwc.to(ac_dt)
            grouped_nhwc = torch.cat([rel_nhwc, f_nhwc], dim=-1) if self.use_xyz else f_nhwc
        else:
            grouped_nhwc = rel_nhwc
        if can_use_triton_pn2(grouped_nhwc, int(grouped_nhwc.shape[2])):
            pairs_g = _extract_1x1_mlp_spec(self.mlps[0])
            if pairs_g is not None and _pairs_have_bn_affine(pairs_g):
                return None, run_pointnet_mlp_pairs_triton(
                    grouped_nhwc, pairs_g, training=self.training
                )
        return None, run_pointnet_mlp_nhwc_amax(grouped_nhwc, self.mlps[0], training=self.training)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> tuple[Tensor | None, Tensor]:
        xyz_c = xyz.contiguous()
        feat_c = features.contiguous() if features is not None else None
        if self.npoint is not None:
            return self._forward_sampled(xyz_c, feat_c)
        return self._forward_group_all(xyz_c, feat_c)


def _build_pointnet_sa_module_cls(pn2_cuda: Any | None) -> type[nn.Module]:
    class PointnetSAModule(_PointnetSAModuleBase):
        _pn2_cuda = pn2_cuda

    return PointnetSAModule


def _install_device_aware_pointnet2_ops_shim() -> None:
    """Provide `pointnet2_ops.pointnet2_modules.PointnetSAModule` supporting both CPU and CUDA."""
    pn2_pure_dir = str(resolve_third_party_dir("FGC-GraspNet/pointnet2"))
    existing = sys.modules.get("pointnet2_ops.pointnet2_modules")
    if existing is not None and getattr(existing, "_genre_device_aware", False):
        return
    pn2_cuda = _try_load_fgc_pn2_cuda(pn2_pure_dir)
    pkg = types.ModuleType("pointnet2_ops")
    mod = types.ModuleType("pointnet2_ops.pointnet2_modules")
    mod.PointnetSAModule = _build_pointnet_sa_module_cls(pn2_cuda)  # type: ignore[attr-defined]
    mod._genre_device_aware = True  # type: ignore[attr-defined]
    pkg.pointnet2_modules = mod  # type: ignore[attr-defined]
    sys.modules["pointnet2_ops"] = pkg
    sys.modules["pointnet2_ops.pointnet2_modules"] = mod


def _load_grasp_evaluator_cls() -> tuple[type[nn.Module], Path]:
    repo_dir = resolve_third_party_dir("pytorch_6dof-graspnet")
    repo_str = str(repo_dir)
    if repo_str in sys.path:
        sys.path.remove(repo_str)
    sys.path.insert(0, repo_str)
    stale_models = sys.modules.get("models")
    stale_file = str(getattr(stale_models, "__file__", "") or "")
    if stale_models is not None and not stale_file.startswith(repo_str):
        for key in [m for m in list(sys.modules) if m == "models" or m.startswith("models.")]:
            sys.modules.pop(key, None)
    from models.networks import GraspEvaluator

    return GraspEvaluator, repo_dir


@dataclass(frozen=True)
class _SixDoFGraspNetConfig:
    model_scale: int = 1
    pointnet_radius: float = 0.02
    pointnet_nclusters: int = 128
    num_obj_points: int = 1024
    tip_offset_m: float = 0.10527
    dropout: float = 0.1
    batch_size: int = 128


_SIXDOF_PARAM_KEYS: frozenset[str] = frozenset(_SixDoFGraspNetConfig.__dataclass_fields__)


@register_scorer("sixdof_graspnet")
class SixDoFGraspNetScorer(TorchScorer):
    """6-DoF GraspNet Evaluator (ICCV 2019) for `pretrained` OTS and `trainable` modes."""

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
        unknown = sorted(set(params) - _SIXDOF_PARAM_KEYS)
        if unknown:
            raise TypeError(f"SixDoFGraspNetScorer got unexpected keyword argument(s): {unknown}")
        cfg = _SixDoFGraspNetConfig(**params)
        self.num_obj_points = int(cfg.num_obj_points)
        self.tip_offset_m = float(cfg.tip_offset_m)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"sixdof_graspnet: batch_size must be >= 1, got {cfg.batch_size}")
        self.feat_dim = 1024 * int(cfg.model_scale)

        _install_device_aware_pointnet2_ops_shim()
        evaluator_cls, repo_dir = _load_grasp_evaluator_cls()
        self.evaluator = evaluator_cls(
            int(cfg.model_scale),
            float(cfg.pointnet_radius),
            int(cfg.pointnet_nclusters),
            self.device,
        )
        cp_raw = np.load(str(repo_dir / "gripper_control_points" / "panda.npy"))[:, :3]
        cp6 = np.asarray(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], cp_raw[0], cp_raw[1], cp_raw[-2], cp_raw[-1]],
            dtype=np.float32,
        )
        self.register_buffer("control_pts", torch.from_numpy(cp6), persistent=False)

        self.heads = (
            ScorerHeadBundle(self.feat_dim, dropout=float(cfg.dropout))
            if self.mode == "trainable"
            else None
        )
        if self.mode == "trainable":
            self.evaluator.predictions_logits = nn.Identity()
            self.evaluator.confidence = nn.Identity()

        self._load_initial_checkpoint(checkpoint)
        self.to(self.device)
        self.evaluator.device = self.device
        if self.mode == "pretrained":
            self.eval()
            for param in self.parameters():
                param.requires_grad_(False)

    def _load_initial_checkpoint(self, checkpoint: str | Path | None) -> None:
        default_ckpt = (
            self.paths.checkpoints_dir / "6dof_graspnet" / "evaluator_pretrained" / "latest_net.pth"
        )
        ckpt_path: Path | None = None
        if checkpoint is not None:
            ckpt_path = self.resolve_checkpoint_path(checkpoint, allow_dir=False)
        elif self.mode == "pretrained":
            ckpt_path = self.resolve_checkpoint_path(default_ckpt, allow_dir=False)
        if ckpt_path is None:
            return
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            eval_sd = payload["model_state_dict"]
            if self.mode == "trainable":
                eval_sd = {
                    k: v
                    for k, v in eval_sd.items()
                    if not k.startswith(("predictions_logits.", "confidence."))
                }
            self.evaluator.load_state_dict(eval_sd, strict=True)
        else:
            self.load_scorer_checkpoint(ckpt_path)

    def to_device(self, device: str | torch.device) -> SixDoFGraspNetScorer:
        super().to_device(device)
        self.evaluator.device = self.device
        return self

    def _empty_output(self, n: int, *, score_only: bool) -> dict[str, Tensor]:
        if self.heads is not None:
            return self.heads(
                torch.zeros((n, self.feat_dim), dtype=torch.float32, device=self.device),
                score_only=score_only,
            )
        return {"score": torch.zeros((n,), dtype=torch.float32, device=self.device)}

    def _build_control_points(
        self, poses_15d: np.ndarray, obj_means_t: Tensor, cand_obj_t: Tensor
    ) -> Tensor:
        n = len(poses_15d)
        franka_4x4 = graspnet_poses_to_franka_torch(
            poses_15d, tip_offset_m=self.tip_offset_m, device=self.device
        )
        rots_t = franka_4x4[:, :3, :3]
        trans_obj = franka_4x4[:, :3, 3] - obj_means_t[cand_obj_t]
        cp_local = self.control_pts.unsqueeze(0).expand(n, -1, -1)
        if self.mode == "trainable":
            widths_t = torch.from_numpy(poses_15d[:, 0]).to(self.device, dtype=torch.float32)
            half_finger_x = (0.5 * widths_t.clamp(0.01, 0.10) + 0.005).unsqueeze(-1)
            cp_local = cp_local.clone()
            cp_local[:, 2:, 0] = torch.sign(self.control_pts[2:, 0]).unsqueeze(0) * half_finger_x
        return torch.matmul(cp_local, rots_t.transpose(1, 2)) + trans_obj.unsqueeze(1)

    def _merge_object_and_gripper(
        self, pcs_c: Tensor, grip_c: Tensor, pt_labels_1d: Tensor
    ) -> tuple[Tensor, Tensor]:
        l0_xyz = torch.cat((pcs_c, grip_c), dim=1)
        lbl = pt_labels_1d.expand(pcs_c.shape[0], -1, -1)
        l0_points = torch.cat((l0_xyz, lbl), dim=-1).transpose(1, 2).contiguous()
        return l0_xyz, l0_points

    def _select_trainable_plan(self, n: int) -> tuple[int, bool]:
        if not self.training:
            eff_bs = max(self.batch_size, 512) if self.device.type == "cuda" else self.batch_size
            return eff_bs, False
        is_amp = bool(self.device.type == "cuda" and torch.is_autocast_enabled(self.device.type))
        est_bpc = 9_800_000 if is_amp else 42_000_000
        return choose_training_batch_and_ckpt(
            self.device,
            n,
            base_batch_size=self.batch_size,
            est_bytes_per_cand=est_bpc,
            max_batch_size=1024,
            min_direct_vram_gb=16.0,
            allow_ckpt=bool(torch.is_grad_enabled()),
        )

    def _score_pretrained(
        self,
        obj_centered_t: Tensor,
        cp_batch: Tensor,
        cand_obj_t: Tensor,
        pt_labels_1d: Tensor,
    ) -> dict[str, Tensor]:
        n = cp_batch.shape[0]
        eff_bs = max(self.batch_size, 512) if self.device.type == "cuda" else self.batch_size
        logits_parts = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            l0_xyz, l0_points = self._merge_object_and_gripper(
                obj_centered_t[cand_obj_t[st:ed]], cp_batch[st:ed], pt_labels_1d
            )
            x_feat = self.evaluator.evaluate(l0_xyz, l0_points)
            logits_parts.append(self.evaluator.predictions_logits(x_feat).squeeze(-1))
        return {"score": torch.sigmoid(torch.cat(logits_parts, dim=0))}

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
            seed=2000 + obs.scene_id * 256 + obs.frame_id,
            device=self.device,
        )
        if obj_clouds_t.shape[0] == 0:
            return self._empty_output(n, score_only=score_only)

        obj_centered_t = obj_clouds_t - obj_means_t.unsqueeze(1)
        cp_batch = self._build_control_points(poses_15d, obj_means_t, cand_obj_t)
        self.evaluator.device = self.device
        pt_labels_1d = torch.cat(
            [
                torch.ones((int(obj_centered_t.shape[1]), 1), device=self.device),
                torch.zeros((int(cp_batch.shape[1]), 1), device=self.device),
            ],
            dim=0,
        ).unsqueeze(0)

        if self.mode == "pretrained":
            return self._score_pretrained(obj_centered_t, cp_batch, cand_obj_t, pt_labels_1d)

        assert self.heads is not None
        eff_bs, use_ckpt = self._select_trainable_plan(n)
        feat_parts = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            l0_xyz, l0_points = self._merge_object_and_gripper(
                obj_centered_t[cand_obj_t[st:ed]], cp_batch[st:ed], pt_labels_1d
            )
            if use_ckpt:
                feat_parts.append(
                    bn_exact_chunk_checkpoint(
                        self.evaluator.evaluate,
                        (l0_xyz, l0_points),
                        modules=(self.evaluator.evaluator,),
                        device=self.device,
                    )
                )
            else:
                feat_parts.append(self.evaluator.evaluate(l0_xyz, l0_points))
        feats = feat_parts[0] if len(feat_parts) == 1 else torch.cat(feat_parts, dim=0)
        return self.heads(feats, score_only=score_only)
