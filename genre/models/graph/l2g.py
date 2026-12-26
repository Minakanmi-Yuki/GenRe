"""L2G (`DeCo` GraphConv / PointNet++ + `ContactAngleFeat` + `GraspClassifier`, ECCV 2022).

Reference:
    Alliegro, Rudorfer, Frattin, Leonardis, Tommasi, "End-to-End Learning to Grasp via
    Sampling from Object Point Clouds" (L2G), ECCV 2022.
    Official repo: https://github.com/antoalli/L2G (`external/L2G`)

Implements L2G's grasp quality evaluation pathway (`l2g_core/graspsamplenet.py` + `deco/Deco.py`):
  - Segments foreground objects via `label/*.png` (`assign_candidates_to_segmented_objects`)
    and encodes each object once via `DeCo` (`GLEncoder`: low-rank edge-conditioned `GConv`
    local branch + `DGCNN` global branch, `128-D` per-point features) or `PointNet++ MSG`.
  - Maps each pure `15-D` candidate pose onto L2G's canonical `(contact1, contact2, cos_angle)`
    representation (`l2g_core/utils/grasp_utils.py`).
  - Gathers `neigh_size=50` nearest point features around `contact1`, combines with
    `ContactAngleFeat`, and evaluates via `GraspClassifier`'s learned weighted-average
    `Conv2d(128, 128, kernel_size=(1, neigh_size))` + `Conv1d(128->512->256)`
    + `ScorerHeadBundle(256)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn

from genre.core import paths as genre_paths
from genre.core.paths import AssetPaths, resolve_third_party_dir
from genre.datasets.obs import FrameObservation
from genre.kernels._triton_pn2 import run_dgcnn_edge_conv_bnc_triton
from genre.kernels.crops import assign_candidates_to_segmented_objects_torch
from genre.kernels.geom import can_use_triton, knn_3d_streaming_triton
from genre.kernels.l2g import deco_gconv_contract_cuda
from genre.kernels.pointnet2 import (
    PointNetFPBlock,
    PointNetSAMSGBlock,
    make_shared_mlp_1d,
)
from genre.models.base import TorchScorer, register_scorer
from genre.models.heads import ScorerHeadBundle


def poses_to_l2g_contacts_and_cos_angle(
    poses_15d: Tensor,
    obj_means: Tensor,
    up_axis_cam: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Convert pure `15-D` GraspNet poses into object-centered `(contact1, contact2, cos_angle)`.

    Follows `L2G/l2g_core/utils/grasp_utils.py` (`getUniqueGripperX2` & `getOrientation2`),
    anchored to the tabletop vertical `+Z` direction `up_axis_cam` expressed in the camera frame
    so contact ordering and `cos_angle` are strictly viewpoint-invariant across camera poses.
    """
    widths = poses_15d[:, 0:1].clamp(0.005, 0.12)
    depths = poses_15d[:, 2:3]
    rots = poses_15d[:, 3:12].reshape(-1, 3, 3)
    trans_obj = poses_15d[:, 12:15] - obj_means

    approach_z = rots[:, :, 0]
    closing_x = rots[:, :, 1]
    pinch = trans_obj + depths * approach_z

    if up_axis_cam is None:
        up = poses_15d.new_tensor([0.0, 0.0, 1.0])
    else:
        up = up_axis_cam.to(device=poses_15d.device, dtype=poses_15d.dtype).reshape(-1)
        if up.numel() != 3:
            raise ValueError(
                f"Expected 3-element up_axis_cam, got shape {tuple(up_axis_cam.shape)}"
            )
        up = F.normalize(up, dim=0, eps=1e-6)
    up_axis = up.unsqueeze(0).expand_as(closing_x)

    dot_up = torch.sum(closing_x * up_axis, dim=1, keepdim=True)
    dot_x, dot_y, dot_z = closing_x[:, 0:1], closing_x[:, 1:2], closing_x[:, 2:3]
    tie_flip = torch.where(
        dot_x.abs() > 1e-6,
        dot_x < 0.0,
        torch.where(dot_y.abs() > 1e-6, dot_y < 0.0, dot_z < 0.0),
    )
    flip = torch.where(dot_up.abs() > 1e-6, dot_up < 0.0, tie_flip)
    canon_closing = torch.where(flip, -closing_x, closing_x)
    c1 = pinch + 0.5 * widths * canon_closing
    c2 = pinch - 0.5 * widths * canon_closing

    tangent_y = torch.linalg.cross(up_axis, canon_closing, dim=1)
    ty_norm = torch.linalg.vector_norm(tangent_y, dim=1, keepdim=True)
    alt_x = poses_15d.new_tensor([1.0, 0.0, 0.0])
    alt_y = poses_15d.new_tensor([0.0, 1.0, 0.0])
    alt_vec = torch.where(up[0].abs() < 0.9, alt_x, alt_y).unsqueeze(0).expand_as(canon_closing)
    fallback_y = torch.linalg.cross(alt_vec, canon_closing, dim=1)
    tangent_y = F.normalize(torch.where(ty_norm > 1e-5, tangent_y, fallback_y), dim=1, eps=1e-6)
    cos_angle = torch.sum(approach_z * tangent_y, dim=1, keepdim=True).clamp(-1.0, 1.0)
    return c1, c2, cos_angle


def _deco_knn_exact(x_bnc: Tensor, k: int) -> Tensor:
    """Exact match to `external/L2G/deco/deco_utils.py::knn` operating on `(B, N, C)`."""
    inner = -2.0 * torch.bmm(x_bnc, x_bnc.transpose(1, 2))
    xx = (x_bnc * x_bnc).sum(dim=2, keepdim=True)
    pairwise_dist = -xx.transpose(1, 2) - inner - xx
    return pairwise_dist.topk(k=k, dim=-1).indices


def _forward_deco_gconv_fast(g: nn.Module, h: Tensor, top_idx: Tensor) -> Tensor:
    """Exact `GConv.forward` using weight-rolling (`1 GEMM`) + fused Triton contraction."""
    f_in, f_out = int(g.in_feat), int(g.out_feat)
    r_th, k_nn = int(g.rank_theta), int(g.min_nn)
    n_s1, n_s2 = int(f_in // g.stride_th1), int(f_out // g.stride_th2)
    d1_list = [0] + [f_in - (ss + 1) * int(g.stride_th1) for ss in range(1, n_s1)]
    d2_list = [0] + [f_in - (ss + 1) * int(g.stride_th2) for ss in range(1, n_s2)]
    if any(ds < 0 or ds > f_in for ds in d1_list + d2_list):
        sq_norms = (h * h).sum(dim=2)
        d_mat = torch.abs(
            sq_norms.unsqueeze(2) + sq_norms.unsqueeze(1) - 2.0 * torch.bmm(h, h.transpose(1, 2))
        )
        return g(h, d_mat)

    bsz, n_pts, _ = h.shape
    h_c = h.contiguous()
    h_0 = torch.gather(h_c, 1, top_idx[:, :, 0:1].expand(-1, -1, f_in))
    idx_nb = top_idx[:, :, 1:].reshape(bsz, n_pts * k_nn).unsqueeze(-1).expand(-1, -1, f_in)
    x_tilde1 = torch.gather(h_c, 1, idx_nb).view(bsz, n_pts, k_nn, f_in)
    labels = (x_tilde1 - h_0.unsqueeze(2)).reshape(-1, f_in)
    x1_flat = x_tilde1.reshape(-1, f_in)
    d_labels = (labels * labels).sum(dim=1).view(-1, k_nn)

    labels = F.leaky_relu(
        torch.matmul(labels, g.W_flayer_th0) + g.b_flayer_th0, negative_slope=0.02
    )
    w1_cat = torch.cat([torch.roll(g.W_flayer_th1, shifts=ds, dims=0) for ds in d1_list], dim=1)
    w2_cat = torch.cat([torch.roll(g.W_flayer_th2, shifts=ds, dims=0) for ds in d2_list], dim=1)
    th_all = torch.matmul(labels, torch.cat([w1_cat, w2_cat, g.W_flayer_thl], dim=1))

    tri_out = deco_gconv_contract_cuda(
        th_all,
        x1_flat,
        d_labels,
        g.b_flayer_th1,
        g.b_flayer_th2,
        g.b_flayer_thl,
        bsz=bsz,
        n_pts=n_pts,
        k_nn=k_nn,
        f_in=f_in,
        f_out=f_out,
        r_th=r_th,
    )
    if tri_out is not None:
        return tri_out

    th1, th2, thl = th_all.split([int(w1_cat.shape[1]), int(w2_cat.shape[1]), r_th], dim=1)
    theta1 = th1.view(-1, r_th, f_in) + g.b_flayer_th1
    theta2 = th2.view(-1, r_th, f_out) + g.b_flayer_th2
    thetal = (thl + g.b_flayer_thl).unsqueeze(2)
    x = torch.bmm(theta1, x1_flat.unsqueeze(2)) * thetal
    x = torch.bmm(theta2.transpose(1, 2), x).squeeze(-1)
    x = x.view(-1, k_nn, f_out) * torch.exp(-d_labels * 0.1).unsqueeze(2)
    return x.sum(dim=1).reshape(bsz, f_out, n_pts)


def _forward_deco_resblock_fast(res_block: nn.Sequential, h: Tensor) -> Tensor:
    """Exact `GPDLocalFeat` residual block computing `D` and `topk` ONCE across all layers."""
    sq_norms = (h * h).sum(dim=2)
    d_mat = torch.abs(
        sq_norms.unsqueeze(2) + sq_norms.unsqueeze(1) - 2.0 * torch.bmm(h, h.transpose(1, 2))
    )
    cached_k: int | None = None
    cached_top_idx: Tensor | None = None
    cur = h
    for layer in res_block.children():
        min_nn = int(layer.gconv.min_nn)
        if cached_top_idx is None or cached_k != min_nn:
            _, cached_top_idx = torch.topk(-d_mat, k=(min_nn + 1), dim=-1)
            cached_k = min_nn
        h_nl = _forward_deco_gconv_fast(layer.gconv, cur, cached_top_idx)
        h_sl = F.linear(cur, layer.sl_W.squeeze(-1)).transpose(1, 2)
        out = (h_sl + h_nl) / float(min_nn + 1) + layer.sl_b
        cur = (
            out.transpose(1, 2)
            if getattr(layer, "last", False)
            else layer.non_lin(layer.BN_layer(out)).transpose(1, 2)
        )
    return cur


def _forward_deco_global_fast(glob_enc: nn.Module, points_bnc: Tensor) -> Tensor:
    """Exact `GlobalFeat` using zero-4D Triton `W_diff / W_self` EdgeConv split."""
    k = int(glob_enc.k)
    bsz, _, _ = points_bnc.shape
    training = bool(glob_enc.training)

    def _run_edge(x_in: Tensor, conv_seq: nn.Sequential) -> Tensor:
        idx = _deco_knn_exact(x_in, k)
        c2d, bn_mod = conv_seq[0], conv_seq[1]
        assert isinstance(c2d, nn.Conv2d)
        bn = bn_mod if isinstance(bn_mod, nn.modules.batchnorm._BatchNorm) else None
        return run_dgcnn_edge_conv_bnc_triton(
            x_in.contiguous(),
            idx,
            c2d,
            bn,
            neg_slope=0.2,
            apply_act=True,
            training=training,
        )

    x1 = _run_edge(points_bnc, glob_enc.conv1)
    x2 = _run_edge(x1, glob_enc.conv2)
    x3 = _run_edge(x2, glob_enc.conv3)
    x4 = _run_edge(x3, glob_enc.conv4)
    x_cat = torch.cat((x1, x2, x3, x4), dim=2).transpose(1, 2).contiguous()
    return glob_enc.conv5(x_cat).max(dim=2).values.view(bsz, -1)


def _forward_deco_encoder_fast(encoder: nn.Module, enc_in: Tensor) -> Tensor:
    """Exact fast `GLEncoder.forward` on CUDA with eager fallback."""
    if not can_use_triton(enc_in):
        return encoder(enc_in)

    pts_bnc = enc_in if enc_in.shape[2] == 3 else enc_in.transpose(1, 2).contiguous()
    pts_b3n = pts_bnc.transpose(1, 2).contiguous()

    loc = encoder.local_encoder
    h = loc.pre_nn_layers(pts_b3n).transpose(1, 2).contiguous()
    h = _forward_deco_resblock_fast(loc.residual_block1, h) + h
    h = _forward_deco_resblock_fast(loc.residual_block2, h) + h
    l_feat = h.transpose(1, 2).contiguous()

    g_feat = _forward_deco_global_fast(encoder.global_encoder, pts_bnc)
    l_aggr = encoder.nn_local(l_feat)
    g_aggr = encoder.nn_global(g_feat).unsqueeze(-1)
    return encoder.nn_aggr_relu(encoder.nn_aggr_bn(l_aggr + g_aggr))


class _PN2ObjectEncoder(nn.Module):
    """Lightweight PointNet++ MSG object encoder (`128-D` per-point output)."""

    def __init__(self) -> None:
        super().__init__()
        self.sa1 = PointNetSAMSGBlock(
            npoint=256,
            radii=[0.04, 0.08],
            nsamples=[16, 32],
            mlps=[[0, 16, 16, 32], [0, 32, 32, 64]],
        )
        self.sa2 = PointNetSAMSGBlock(
            npoint=64,
            radii=[0.08, 0.16],
            nsamples=[16, 32],
            mlps=[[96, 64, 64, 128], [96, 64, 96, 128]],
        )
        self.fp2 = PointNetFPBlock([256 + 96, 256, 256])
        self.fp1 = PointNetFPBlock([256, 128, 128])

    def forward(self, pc: Tensor) -> Tensor:
        """Args: `pc (B, N, 3)` -> `(B, 128, N)`."""
        l1_xyz, l1_f = self.sa1(pc, None)
        l2_xyz, l2_f = self.sa2(l1_xyz, l1_f)
        f1 = self.fp2(l1_xyz, l2_xyz, l1_f, l2_f)
        return self.fp1(pc, l1_xyz, None, f1)


def _resolve_deco_pretext(rel_ckpt: str, search_roots: tuple[Path, ...]) -> Path:
    checked = [root / rel_ckpt for root in search_roots]
    for cand in checked:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"l2g: use_deco_pretext=True but missing DeCo pretext checkpoint {rel_ckpt!r} "
        f"(checked: {', '.join(str(p) for p in checked)})"
    )


def _build_deco_encoder(paths: AssetPaths, *, use_deco_pretext: bool) -> nn.Module:
    l2g_dir = resolve_third_party_dir("L2G")
    l2g_str = str(l2g_dir)
    if l2g_str in sys.path:
        sys.path.remove(l2g_str)
    sys.path.insert(0, l2g_str)
    stale_utils = sys.modules.get("utils")
    if stale_utils is not None and not str(getattr(stale_utils, "__file__", "") or "").startswith(
        l2g_str
    ):
        sys.modules.pop("utils", None)
    from deco.Deco import GLEncoder, weights_init_normal

    deco_cfg = yaml.safe_load((l2g_dir / "deco" / "deco_config.yaml").read_text(encoding="utf-8"))
    encoder: nn.Module = GLEncoder(conf=deco_cfg, bn=True, return_global=False)
    encoder.apply(weights_init_normal)
    if use_deco_pretext:
        search_roots = (paths.checkpoints_dir / "l2g", genre_paths.EXTERNAL_DIR / "L2G", l2g_dir)
        loc_p = _resolve_deco_pretext(deco_cfg["pretrain"]["checkpoint_local_enco"], search_roots)
        glob_p = _resolve_deco_pretext(deco_cfg["pretrain"]["checkpoint_global_enco"], search_roots)
        loc_sd = torch.load(loc_p, map_location="cpu", weights_only=False)["model_state_dict"]
        loc_sd = {k: v for k, v in loc_sd.items() if not k.startswith("l_conv.")}
        encoder.local_encoder.load_state_dict(loc_sd, strict=True)
        glob_sd = torch.load(glob_p, map_location="cpu", weights_only=False)["global_encoder"]
        encoder.global_encoder.load_state_dict(glob_sd, strict=True)
    return encoder


def _build_feat_aggregator(feat_aggregator: str, point_feat_dim: int, neigh_size: int) -> nn.Module:
    agg = str(feat_aggregator).strip().lower()
    if agg == "w_avg":
        return nn.Sequential(
            nn.Conv2d(point_feat_dim, point_feat_dim, kernel_size=(1, neigh_size), padding=0),
            nn.ReLU(inplace=True),
        )
    if agg == "max":
        return nn.MaxPool2d((1, neigh_size), stride=(1, 1))
    return nn.AvgPool2d((1, neigh_size), stride=(1, 1))


def _table_up_axis_cam(obs: FrameObservation, device: torch.device) -> Tensor:
    up_np = np.asarray(obs.table_from_cam[2, :3], dtype=np.float32)
    up_norm = float(np.linalg.norm(up_np))
    up_np = (up_np / up_norm) if up_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return torch.from_numpy(up_np).to(device, dtype=torch.float32)


def _gather_contact_neighbors(
    c1_chunk: Tensor,
    ref_pc: Tensor,
    *,
    neigh_size: int,
) -> Tensor:
    k_nb = min(neigh_size, ref_pc.shape[1])
    nb_idx: Tensor | None = None
    if ref_pc.is_cuda and k_nb <= 64:
        tri_nb = knn_3d_streaming_triton(c1_chunk.unsqueeze(1), ref_pc, k_nb)
        if tri_nb is not None:
            nb_idx = tri_nb[1].squeeze(1)
    if nb_idx is None:
        d = torch.cdist(
            c1_chunk.unsqueeze(1), ref_pc, compute_mode="donot_use_mm_for_euclid_dist"
        ).squeeze(1)
        nb_idx = d.topk(k_nb, dim=1, largest=False).indices
    if k_nb < neigh_size:
        nb_idx = torch.cat([nb_idx, nb_idx[:, :1].expand(-1, neigh_size - k_nb)], dim=1)
    return nb_idx


@dataclass(frozen=True)
class _L2GConfig:
    feat_extractor: str = "deco"
    use_deco_pretext: bool = False
    num_obj_points: int = 512
    neigh_size: int = 50
    use_all_grasp_info: bool = True
    feat_aggregator: str = "w_avg"
    dropout: float = 0.1
    batch_size: int = 256


_L2G_PARAM_KEYS: frozenset[str] = frozenset(_L2GConfig.__dataclass_fields__)


@register_scorer("l2g")
class L2GScorer(TorchScorer):
    """ECCV 2022 L2G (`DeCo / PointNet++` + `ContactAngleFeat` + `GraspClassifier`) scorer."""

    def __init__(
        self,
        *,
        mode: str = "trainable",
        checkpoint: str | Path | None = None,
        device: str | torch.device | None = None,
        paths: AssetPaths | None = None,
        **params: Any,
    ) -> None:
        super().__init__(mode=mode, device=device, paths=paths)
        unknown = sorted(set(params) - _L2G_PARAM_KEYS)
        if unknown:
            raise TypeError(f"L2GScorer got unexpected keyword argument(s): {unknown}")
        cfg = _L2GConfig(**params)
        self.feat_extractor_type = str(cfg.feat_extractor).strip().lower()
        self.num_obj_points = int(cfg.num_obj_points)
        self.neigh_size = int(cfg.neigh_size)
        self.use_all_grasp_info = bool(cfg.use_all_grasp_info)
        self.batch_size = int(cfg.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"l2g: batch_size must be >= 1, got {cfg.batch_size}")
        self.point_feat_dim = 128

        if self.feat_extractor_type == "deco":
            self.encoder: nn.Module = _build_deco_encoder(
                self.paths, use_deco_pretext=bool(cfg.use_deco_pretext)
            )
        elif self.feat_extractor_type == "pointnet2":
            self.encoder = _PN2ObjectEncoder()
        else:
            raise ValueError(
                f"Unsupported L2G feat_extractor={cfg.feat_extractor!r}; "
                "expected 'deco' or 'pointnet2'."
            )

        ca_in = 7 if self.use_all_grasp_info else 4
        self.contact_angle_feat = make_shared_mlp_1d([ca_in, 64, self.point_feat_dim], bn=True)
        self.feat_aggregator = _build_feat_aggregator(
            cfg.feat_aggregator, self.point_feat_dim, self.neigh_size
        )
        self.classifier_trunk = make_shared_mlp_1d([self.point_feat_dim, 512, 256], bn=True)
        self.heads = ScorerHeadBundle(256, dropout=float(cfg.dropout))
        self._finalize_no_ots_init(checkpoint)

    def _aggregate_chunk(self, comb: Tensor) -> Tensor:
        c_sz = int(comb.shape[0])
        if (
            isinstance(self.feat_aggregator, nn.Sequential)
            and len(self.feat_aggregator) == 2
            and isinstance(self.feat_aggregator[0], nn.Conv2d)
            and isinstance(self.feat_aggregator[1], nn.ReLU)
        ):
            conv_agg = self.feat_aggregator[0]
            comb_flat = comb.transpose(1, 2).reshape(c_sz, self.point_feat_dim * self.neigh_size)
            w_agg = conv_agg.weight.reshape(
                self.point_feat_dim, self.point_feat_dim * self.neigh_size
            )
            return F.relu(F.linear(comb_flat, w_agg, conv_agg.bias)).transpose(0, 1).unsqueeze(0)
        agg_in = comb.permute(2, 0, 1).unsqueeze(0).contiguous()
        return self.feat_aggregator(agg_in).squeeze(-1)

    def _encode_unique_objects(self, centered_objs: Tensor) -> Tensor:
        if self.feat_extractor_type == "deco":
            deco_scale = centered_objs.new_tensor([0.11, 0.11, 0.22]).view(1, 1, 3)
            obj_pt_feats = _forward_deco_encoder_fast(self.encoder, centered_objs / deco_scale)
        else:
            obj_pt_feats = self.encoder(centered_objs)
        return obj_pt_feats.transpose(1, 2).contiguous()

    def forward_frame(
        self,
        poses_15d: np.ndarray,
        obs: FrameObservation,
        *,
        score_only: bool = False,
    ) -> dict[str, Tensor]:
        n = len(poses_15d)
        if n == 0:
            empty = torch.zeros((0, 256), dtype=torch.float32, device=self.device)
            return self.heads(empty, score_only=score_only)

        obj_clouds_t, obj_means_t, cand_obj_raw = assign_candidates_to_segmented_objects_torch(
            obs,
            poses_15d,
            num_obj_points=self.num_obj_points,
            min_obj_points=32,
            seed=6000 + obs.scene_id * 256 + obs.frame_id,
            device=self.device,
        )
        if obj_clouds_t.shape[0] == 0:
            return self.heads(torch.zeros((n, 256), device=self.device), score_only=score_only)

        uniq_objs_t, cand_obj_t = torch.unique(cand_obj_raw, sorted=True, return_inverse=True)
        centered_objs = obj_clouds_t[uniq_objs_t] - obj_means_t[uniq_objs_t].unsqueeze(1)
        obj_pt_feats_t = self._encode_unique_objects(centered_objs)

        poses_t = torch.from_numpy(poses_15d).to(self.device, dtype=torch.float32)
        up_axis = _table_up_axis_cam(obs, self.device)
        c1, c2, cos_ang = poses_to_l2g_contacts_and_cos_angle(
            poses_t, obj_means_t[cand_obj_raw], up_axis_cam=up_axis
        )
        ca_vec = (
            torch.cat([c1, c2, cos_ang], dim=-1)
            if self.use_all_grasp_info
            else torch.cat([c2, cos_ang], dim=-1)
        )
        ca_emb = (
            self.contact_angle_feat(ca_vec.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        )

        eff_bs = (
            max(self.batch_size, 2048)
            if (self.device.type == "cuda" and not self.training)
            else self.batch_size
        )
        trunk_chunks = []
        for st in range(0, n, eff_bs):
            ed = min(n, st + eff_bs)
            o_ids = cand_obj_t[st:ed]
            nb_idx = _gather_contact_neighbors(
                c1[st:ed], centered_objs[o_ids], neigh_size=self.neigh_size
            )
            comb = obj_pt_feats_t[o_ids.unsqueeze(1), nb_idx] + ca_emb[st:ed].unsqueeze(1)
            agg_f = self._aggregate_chunk(comb)
            trunk_chunks.append(
                self.classifier_trunk(agg_f).squeeze(0).transpose(0, 1).contiguous()
            )

        return self.heads(torch.cat(trunk_chunks, dim=0), score_only=score_only)
