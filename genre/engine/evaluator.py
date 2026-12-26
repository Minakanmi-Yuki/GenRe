"""Multi-alpha evaluation orchestrator supporting GraspNet-1B, GraspClutter6D, and fast L1."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genre.core.paths import (
    GRASPNET1B_SPLIT_SCENES,
    AssetPaths,
    format_alpha_key,
    load_paths,
    normalize_camera,
    parse_scenes,
)
from genre.core.registry import get_dataset
from genre.core.types import (
    LabelShard,
    ProtocolSpec,
    SceneShard,
    load_label_shard,
    load_scene_shard,
)
from genre.engine.run_logger import RunLogger
from genre.kernels.ap_eval._fusion import (
    EMPTY_BOOL,
    load_and_validate_scores,
    precision_curve_from_scores,
    precision_curve_from_sorted_scores,
    signatures_equal,
    winsorized_zscore_1d,
)
from genre.kernels.ap_eval.fast_kernel import (
    FRICTION_COEFS,
    njit,
    nms_grasp_indices_fast,
    warm_up,
)
from genre.kernels.ap_eval.graspnet import TOP_K, _init_worker
from genre.kernels.runtime import resolve_mp_context, resolve_num_workers

DEFAULT_SWEEP_ALPHAS: tuple[float, ...] = (
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
)


def _alpha_key(alpha: float) -> str:
    val = float(alpha)
    key = format_alpha_key(val)
    if float(key) == val:
        return key
    text = f"{val:.12f}".rstrip("0")
    return f"{text}0" if text.endswith(".") else text


@dataclass(frozen=True)
class EvalOptions:
    """Options controlling multi-alpha protocol or detector evaluation."""

    dataset: str = "graspnet1b"
    split: str = "test"
    scenes: Sequence[int] | None = None
    alphas: Sequence[float] = DEFAULT_SWEEP_ALPHAS
    workers: int | str = "auto"
    backend: str = "official"  # "official" | "l1_fast"
    paths: AssetPaths | None = None
    run_logger: RunLogger | None = None


def _log(msg: str, run_logger: RunLogger | None, stage: str = "eval") -> None:
    if run_logger is not None:
        run_logger.info(msg, stage=stage)
    else:
        print(f"[{stage}] {msg}", flush=True)


def _scene_shard_split(dataset: str, split: str, scene_id: int) -> str:
    sp = split.strip().lower()
    if dataset == "graspclutter6d":
        if sp == "train":
            return "train"
        if sp.startswith("test") or sp in ("table", "bin", "shelf"):
            return "test"
        from genre.datasets.graspclutter6d import GC6D_ENV_SPLITS

        return "train" if int(scene_id) in GC6D_ENV_SPLITS["train"] else "test"
    if dataset == "graspnet1b":
        return "train" if int(scene_id) < 100 else "test"
    return "test" if sp.startswith("test") else split


def _load_scene_xml_obj_ids(graspnet_root: Path, camera: str, scene_id: int) -> list[int] | None:
    xml_path = (
        graspnet_root
        / "scenes"
        / f"scene_{scene_id:04d}"
        / normalize_camera(camera)
        / "annotations"
        / "0000.xml"
    )
    if not xml_path.is_file():
        return None
    try:
        root = ET.parse(xml_path).getroot()
        oids = [
            int(txt) for el in root.findall("obj") if (txt := el.findtext("obj_id")) is not None
        ]
        return list(dict.fromkeys(oids)) if oids else None
    except (ET.ParseError, OSError, ValueError):
        return None


def _order_frame_obj_ids(uniq_objs: np.ndarray, scene_obj_ids: Sequence[int] | None) -> list[int]:
    if not scene_obj_ids:
        return [int(u) for u in uniq_objs.tolist()]
    present = set(uniq_objs.tolist())
    ordered = [int(u) for u in scene_obj_ids if int(u) in present]
    if len(ordered) < len(present):
        seen = set(ordered)
        ordered.extend(int(u) for u in uniq_objs.tolist() if int(u) not in seen)
    return ordered


def _l1_nms_fallback(
    gg_base: np.ndarray,
    fused: np.ndarray,
    obj_f: np.ndarray,
    mu_f: np.ndarray,
    ordered_uids: list[int],
    top_k: int,
) -> np.ndarray:
    from grasp_nms import nms_grasp

    gg_work = gg_base.copy()
    gg_work[:, 0] = fused.astype(np.float64)
    gg_work[:, 16] = np.arange(len(gg_base), dtype=np.float64)
    nms_arr = nms_grasp(gg_work, 0.03, 30.0 / 180.0 * np.pi)
    if len(nms_arr) == 0:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32)

    objs_nms = obj_f[nms_arr[:, 16].astype(np.int64)]
    pre_list: list[np.ndarray] = []
    for uid in ordered_uids:
        g_i = nms_arr[objs_nms == uid]
        if len(g_i) > 0:
            pre_list.append(g_i[np.argsort(g_i[:, 0])[::-1]][:10])
    if not pre_list:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32)

    all_pre = np.vstack(pre_list)
    remain_order = np.argsort(all_pre[:, 0])[::-1]
    min_score = all_pre[remain_order[min(top_k - 1, len(remain_order) - 1)], 0]
    surv_parts = [g[g[:, 0] >= min_score] for g in pre_list if np.any(g[:, 0] >= min_score)]
    if not surv_parts:
        return np.zeros((top_k, len(FRICTION_COEFS)), dtype=np.float32)
    all_grasps = np.concatenate(surv_parts, axis=0)
    all_scores = mu_f[all_grasps[:, 16].astype(np.int64)]
    return precision_curve_from_scores(all_grasps, all_scores, top_k=top_k)


def _prepare_l1_frame_data(
    grasps: np.ndarray,
    mu_raw: np.ndarray,
    obj_f: np.ndarray,
    pred_slice: np.ndarray | None,
    *,
    need_fusion: bool,
    max_width: float,
    scene_obj_ids: Sequence[int] | None,
    filter_negative_obj_id: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[int],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
]:
    raw_full = np.asarray(grasps[:, 0], dtype=np.float32)
    if need_fusion:
        assert pred_slice is not None
        z_det_full = winsorized_zscore_1d(raw_full)
        z_pred_full = winsorized_zscore_1d(pred_slice)
    else:
        z_det_full, z_pred_full = raw_full, raw_full

    if filter_negative_obj_id:
        keep = obj_f >= 0
        grasps = grasps[keep]
        mu_raw = mu_raw[keep]
        obj_f = obj_f[keep]
        raw_f32 = raw_full[keep]
        z_det = z_det_full[keep]
        z_pred = z_pred_full[keep]
    else:
        raw_f32, z_det, z_pred = raw_full, z_det_full, z_pred_full

    z_det_zero = bool(np.all(z_det == 0.0)) if (need_fusion and len(z_det) > 0) else False
    mu_f = np.round(mu_raw.astype(np.float64), 4)
    gg_base = np.asarray(grasps, dtype=np.float64).copy()
    gg_base[gg_base[:, 1] < 0, 1] = 0.0
    gg_base[gg_base[:, 1] > max_width, 1] = max_width
    trans_f64 = np.ascontiguousarray(gg_base[:, 13:16], dtype=np.float64)
    rots_f64 = np.ascontiguousarray(gg_base[:, 4:13], dtype=np.float64)
    uniq_objs, obj_slots_i64 = np.unique(obj_f, return_inverse=True)
    obj_slots_i32 = np.ascontiguousarray(obj_slots_i64, dtype=np.int32)
    ordered_uids = _order_frame_obj_ids(uniq_objs, scene_obj_ids)
    return (
        mu_f,
        obj_f,
        gg_base,
        trans_f64,
        rots_f64,
        uniq_objs,
        obj_slots_i32,
        ordered_uids,
        raw_f32,
        z_det,
        z_pred,
        z_det_zero,
    )


@dataclass(frozen=True)
class _L1FrameConfig:
    max_width: float = 0.1
    top_k: int = TOP_K
    scene_obj_ids: Sequence[int] | None = None
    filter_negative_obj_id: bool = False


def _eval_l1_frame_alphas(
    grasps: np.ndarray,
    mu_raw: np.ndarray,
    obj_f: np.ndarray,
    pred_slice: np.ndarray | None,
    alpha_list: list[float],
    cfg: _L1FrameConfig,
) -> np.ndarray:
    out = np.zeros((len(alpha_list), cfg.top_k, len(FRICTION_COEFS)), dtype=np.float32)
    (
        mu_f,
        obj_kept,
        gg_base,
        trans_f64,
        rots_f64,
        uniq_objs,
        obj_slots_i32,
        ordered_uids,
        raw_f32,
        z_det,
        z_pred,
        z_det_zero,
    ) = _prepare_l1_frame_data(
        grasps,
        mu_raw,
        obj_f,
        pred_slice,
        need_fusion=any(a != 0.0 for a in alpha_list),
        max_width=cfg.max_width,
        scene_obj_ids=cfg.scene_obj_ids,
        filter_negative_obj_id=cfg.filter_negative_obj_id,
    )
    n_cand = len(gg_base)
    if n_cand == 0:
        return out

    prev_sig: tuple[np.ndarray, np.ndarray] | None = None
    prev_acc: np.ndarray | None = None
    first_pos_sig: tuple[np.ndarray, np.ndarray] | None = None
    first_pos_acc: np.ndarray | None = None

    for a_idx, w in enumerate(alpha_list):
        fused = (
            raw_f32.copy()
            if w == 0.0
            else (z_pred if w == 1.0 else ((1.0 - w) * z_det + w * z_pred).astype(np.float32))
        )
        order = np.argsort(-fused, kind="stable")
        s_ord = fused[order]
        ties_arr = (s_ord[:-1] == s_ord[1:]) if n_cand > 1 else EMPTY_BOOL
        sig = (order, ties_arr)
        if signatures_equal(prev_sig, sig):
            assert prev_acc is not None
            out[a_idx] = prev_acc
            continue
        if z_det_zero and w > 0.0 and signatures_equal(first_pos_sig, sig):
            assert first_pos_acc is not None
            out[a_idx] = first_pos_acc
            prev_sig, prev_acc = sig, first_pos_acc
            continue

        fast_ids = None
        if (n_cand <= 1 or not bool(np.any(ties_arr))) and njit is not None:
            fast_ids = nms_grasp_indices_fast(
                trans_f64,
                rots_f64,
                order,
                0.03,
                30.0 / 180.0 * np.pi,
                obj_slots=obj_slots_i32,
                num_objs=len(uniq_objs),
                per_obj_k=10,
                top_k=cfg.top_k,
            )
        if fast_ids is not None:
            acc = (
                np.zeros((cfg.top_k, len(FRICTION_COEFS)), dtype=np.float32)
                if len(fast_ids) == 0
                else precision_curve_from_sorted_scores(mu_f[fast_ids], top_k=cfg.top_k)
            )
        else:
            acc = _l1_nms_fallback(gg_base, fused, obj_kept, mu_f, ordered_uids, cfg.top_k)
        out[a_idx] = acc
        prev_sig, prev_acc = sig, acc
        if z_det_zero and w > 0.0 and first_pos_sig is None:
            first_pos_sig, first_pos_acc = sig, acc
    return out


def evaluate_scene_shard_alphas_l1(  # noqa: PLR0913
    shard: SceneShard,
    labels: LabelShard,
    predicted_scores: np.ndarray | None,
    *,
    alphas: Sequence[float],
    max_width: float = 0.1,
    top_k: int = TOP_K,
    frames: Sequence[int] | None = None,
    scene_obj_ids: Sequence[int] | None = None,
    filter_negative_obj_id: bool = False,
) -> np.ndarray:
    """Evaluate a `SceneShard` across `alphas` using precomputed `LabelShard`."""
    alpha_list = [float(a) for a in alphas]
    frame_ids = list(range(shard.num_frames) if frames is None else frames)
    out = np.zeros((len(alpha_list), len(frame_ids), top_k, len(FRICTION_COEFS)), dtype=np.float32)
    if shard.num_grasps == 0 or not alpha_list:
        return out
    if labels.num_grasps != shard.num_grasps:
        raise ValueError(f"Label count mismatch: {labels.num_grasps} != {shard.num_grasps}")
    pred_all = (
        None
        if predicted_scores is None
        else np.asarray(predicted_scores, dtype=np.float32).reshape(-1)
    )
    if pred_all is not None and len(pred_all) != shard.num_grasps:
        raise ValueError(f"Predicted score length {len(pred_all)} != {shard.num_grasps}")
    if any(a != 0.0 for a in alpha_list) and pred_all is None:
        raise ValueError("`predicted_scores` is required when any alpha != 0.0.")

    frame_cfg = _L1FrameConfig(
        max_width=max_width,
        top_k=top_k,
        scene_obj_ids=scene_obj_ids,
        filter_negative_obj_id=filter_negative_obj_id,
    )
    for f_pos, fid in enumerate(frame_ids):
        sl = shard.frame_slice(fid)
        if sl.stop <= sl.start:
            continue
        p_sl = None if pred_all is None else pred_all[sl]
        out[:, f_pos] = _eval_l1_frame_alphas(
            shard.grasps[sl],
            labels.mu_min[sl],
            labels.object_id[sl],
            p_sl,
            alpha_list,
            frame_cfg,
        )
    return out


def _l1_scene_worker(
    job: tuple[str, Path, Path, Path | None, list[float], int, list[int] | None, float, bool],
) -> tuple[str, int, np.ndarray]:
    det, shard_path, label_path, score_path, alphas, scene_id, scene_obj_ids, max_w, filt_neg = job
    shard = load_scene_shard(shard_path)
    labels = load_label_shard(label_path)
    pred = (
        load_and_validate_scores(score_path, shard.offsets, shard.num_grasps)
        if score_path is not None
        else None
    )
    acc = evaluate_scene_shard_alphas_l1(
        shard,
        labels,
        pred,
        alphas=alphas,
        max_width=max_w,
        scene_obj_ids=scene_obj_ids,
        filter_negative_obj_id=filt_neg,
    )
    return det, scene_id, acc


def _summarize_gc6d_curves(
    det: str,
    cam: str,
    scene_ids: list[int],
    per_alpha: dict[float, dict[int, np.ndarray]],
) -> dict[str, Any]:
    from genre.datasets.graspclutter6d import GC6D_SCENE_ENV_MAP

    curves: dict[str, dict[str, Any]] = {}
    env_buckets = {
        e: [s for s in scene_ids if GC6D_SCENE_ENV_MAP.get(s) == e]
        for e in ("table", "bin", "shelf")
    }
    for alpha in sorted(per_alpha.keys()):
        smap = per_alpha[alpha]
        stacked = np.stack([smap[s] for s in scene_ids], axis=0)
        key = "initial" if alpha == 0.0 else _alpha_key(alpha)
        entry: dict[str, Any] = {
            "all": round(100.0 * float(np.mean(stacked)), 4),
            "ap_04": round(100.0 * float(np.mean(stacked[..., 1])), 4),
            "ap_08": round(100.0 * float(np.mean(stacked[..., 3])), 4),
            "per_scene": {f"{s:04d}": round(100.0 * float(np.mean(smap[s])), 4) for s in scene_ids},
        }
        for env_name in ("table", "bin", "shelf"):
            esids = env_buckets[env_name]
            if esids:
                estacked = np.stack([smap[s] for s in esids], axis=0)
                entry[env_name] = round(100.0 * float(np.mean(estacked)), 4)
            else:
                entry[env_name] = None
        curves[key] = entry
    return {
        "dataset": "graspclutter6d",
        "detector": det,
        "camera": cam,
        "num_scenes": len(scene_ids),
        "curves": curves,
    }


def _summarize_graspnet_curves(
    det: str,
    cam: str,
    scene_ids: list[int],
    per_alpha: dict[float, dict[int, np.ndarray]],
) -> dict[str, Any]:
    curves: dict[str, dict[str, Any]] = {}
    for alpha in sorted(per_alpha.keys()):
        smap = per_alpha[alpha]
        stacked = np.stack([smap[s] for s in scene_ids], axis=0)

        def _split_mean(target_ids: list[int], _smap: dict[int, np.ndarray] = smap) -> float | None:
            present = [_smap[s] for s in target_ids if s in _smap]
            if len(present) != len(target_ids):
                return None
            return round(100.0 * float(np.mean(np.stack(present, axis=0))), 4)

        key = "initial" if alpha == 0.0 else _alpha_key(alpha)
        curves[key] = {
            "all": round(100.0 * float(np.mean(stacked)), 4),
            "seen": _split_mean(GRASPNET1B_SPLIT_SCENES["test_seen"]),
            "similar": _split_mean(GRASPNET1B_SPLIT_SCENES["test_similar"]),
            "novel": _split_mean(GRASPNET1B_SPLIT_SCENES["test_novel"]),
            "ap_04": round(100.0 * float(np.mean(stacked[..., 1])), 4),
            "ap_08": round(100.0 * float(np.mean(stacked[..., 3])), 4),
            "per_scene": {f"{s:04d}": round(100.0 * float(np.mean(smap[s])), 4) for s in scene_ids},
        }
    return {
        "dataset": "graspnet1b",
        "detector": det,
        "camera": cam,
        "num_scenes": len(scene_ids),
        "curves": curves,
    }


def _resolve_scores_dir(
    det: str,
    cam: str,
    shard_split: str,
    *,
    scores_dirs: dict[str, str | Path | None] | None,
    scores_root: str | Path | None,
    need_scores: bool,
) -> Path | None:
    if not need_scores:
        return None
    if scores_dirs is not None and det in scores_dirs:
        val = scores_dirs[det]
        return None if val is None else Path(val)
    if scores_root is not None:
        return Path(scores_root) / det / cam / shard_split
    raise ValueError(f"Scores directory required for detector {det!r} when any alpha != 0.0.")


def _collect_l1_jobs(
    det_list: list[str],
    cam: str,
    scene_ids: list[int],
    alpha_list: list[float],
    *,
    opts: EvalOptions,
    scores_dirs: dict[str, str | Path | None] | None,
    scores_root: str | Path | None,
    paths: AssetPaths,
) -> list[tuple[str, Path, Path, Path | None, list[float], int, list[int] | None, float, bool]]:
    dataset = opts.dataset.strip().lower()
    split = opts.split
    need_scores = any(a != 0.0 for a in alpha_list)
    is_gc6d = dataset == "graspclutter6d"
    max_w = 0.14 if is_gc6d else 0.1
    obj_order = (
        {sid: None for sid in scene_ids}
        if is_gc6d
        else {sid: _load_scene_xml_obj_ids(paths.graspnet_root, cam, sid) for sid in scene_ids}
    )
    jobs: list[
        tuple[str, Path, Path, Path | None, list[float], int, list[int] | None, float, bool]
    ] = []
    for det in det_list:
        for sid in scene_ids:
            shard_split = _scene_shard_split(dataset, split, sid)
            s_root = _resolve_scores_dir(
                det,
                cam,
                shard_split,
                scores_dirs=scores_dirs,
                scores_root=scores_root,
                need_scores=need_scores,
            )
            c_path = paths.candidate_shard(det, cam, shard_split, sid, dataset=dataset)
            l_path = paths.label_shard(det, cam, sid, split=shard_split, dataset=dataset)
            if not c_path.is_file():
                raise FileNotFoundError(f"Missing candidate shard: {c_path}")
            if not l_path.is_file():
                raise FileNotFoundError(f"Missing L1 label shard: {l_path}")
            s_path = (s_root / f"scene_{sid:04d}.npz") if s_root is not None else None
            if s_path is not None and not s_path.is_file():
                raise FileNotFoundError(f"Missing score shard: {s_path}")
            jobs.append(
                (det, c_path, l_path, s_path, alpha_list, sid, obj_order[sid], max_w, is_gc6d)
            )
    jobs.sort(key=lambda j: j[1].stat().st_size, reverse=True)
    return jobs


def evaluate_l1_fast(
    detectors: Sequence[str],
    camera: str,
    *,
    scores_dirs: dict[str, str | Path | None] | None = None,
    scores_root: str | Path | None = None,
    options: EvalOptions | None = None,
) -> dict[str, dict[str, Any]]:
    """Fast L1-label-backed multi-alpha evaluation across detectors (GraspNet-1B & GC6D)."""
    opts = options or EvalOptions()
    ds_name = opts.dataset.strip().lower()
    if ds_name not in ("graspnet1b", "graspclutter6d"):
        raise ValueError(
            "`backend='l1_fast'` is only supported for 'graspnet1b' or 'graspclutter6d', "
            f"got {opts.dataset!r}."
        )
    det_list = [d.strip().lower() for d in detectors]
    if not det_list:
        return {}
    asset_paths = opts.paths or load_paths()
    cam = normalize_camera(camera)
    alpha_list = [float(a) for a in opts.alphas]
    backend = get_dataset(ds_name, paths=asset_paths)
    scene_ids = list(backend.scene_ids(opts.split) if opts.scenes is None else opts.scenes)

    jobs = _collect_l1_jobs(
        det_list,
        cam,
        scene_ids,
        alpha_list,
        opts=opts,
        scores_dirs=scores_dirs,
        scores_root=scores_root,
        paths=asset_paths,
    )
    t0 = time.monotonic()
    warm_up(include_parallel=False)
    eff_workers = resolve_num_workers(opts.workers, default_cap=16, allow_zero=False)
    n_workers = max(1, min(eff_workers, len(jobs)))
    results: dict[str, dict[float, dict[int, np.ndarray]]] = {
        det: {a: {} for a in alpha_list} for det in det_list
    }
    if n_workers == 1:
        _init_worker()
        for job in jobs:
            det, sid, arr = _l1_scene_worker(job)
            for idx, a in enumerate(alpha_list):
                results[det][a][sid] = arr[idx]
    else:
        mp_ctx = resolve_mp_context(prefer_fork=True)
        wave_size = max(n_workers, n_workers * 32)
        for st in range(0, len(jobs), wave_size):
            wave = jobs[st : st + wave_size]
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(wave)),
                mp_context=mp_ctx,
                initializer=_init_worker,
            ) as executor:
                for fut in as_completed([executor.submit(_l1_scene_worker, j) for j in wave]):
                    det, sid, arr = fut.result()
                    for idx, a in enumerate(alpha_list):
                        results[det][a][sid] = arr[idx]

    _log(
        f"[l1_fast] {ds_name} {len(det_list)} dets/{cam}: {len(scene_ids)} scenes x "
        f"{len(alpha_list)} alphas in {time.monotonic() - t0:.2f}s (workers={n_workers})",
        opts.run_logger,
    )
    summarizer = (
        _summarize_gc6d_curves if ds_name == "graspclutter6d" else _summarize_graspnet_curves
    )
    return {det: summarizer(det, cam, scene_ids, results[det]) for det in det_list}


def evaluate_detectors_alphas(
    detectors: Sequence[str],
    camera: str,
    *,
    scores_dirs: dict[str, str | Path | None] | None = None,
    scores_root: str | Path | None = None,
    options: EvalOptions | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate detectors across `alphas` on `graspnet1b` or `graspclutter6d`."""
    opts = options or EvalOptions()
    ds_name = opts.dataset.strip().lower()
    backend_name = opts.backend.strip().lower()
    if backend_name == "l1_fast":
        if ds_name not in ("graspnet1b", "graspclutter6d"):
            raise ValueError(
                "`backend='l1_fast'` is only supported for 'graspnet1b' or 'graspclutter6d'."
            )
        return evaluate_l1_fast(
            detectors, camera, scores_dirs=scores_dirs, scores_root=scores_root, options=opts
        )
    if backend_name != "official":
        raise ValueError(f"Unknown eval backend {opts.backend!r}; expected 'official' | 'l1_fast'.")

    det_list = [d.strip().lower() for d in detectors]
    if not det_list:
        return {}
    asset_paths = opts.paths or load_paths()
    cam = normalize_camera(camera)
    alpha_list = [float(a) for a in opts.alphas]
    ds_backend = get_dataset(ds_name, paths=asset_paths)
    scene_ids = list(ds_backend.scene_ids(opts.split) if opts.scenes is None else opts.scenes)
    default_sid = scene_ids[0] if scene_ids else 100
    shard_split = _scene_shard_split(ds_name, opts.split, default_sid)
    eff_workers = resolve_num_workers(opts.workers, default_cap=16, allow_zero=False)
    need_scores = any(a != 0.0 for a in alpha_list)

    out: dict[str, dict[str, Any]] = {}
    for det in det_list:
        s_dir = _resolve_scores_dir(
            det,
            cam,
            shard_split,
            scores_dirs=scores_dirs,
            scores_root=scores_root,
            need_scores=need_scores,
        )
        _log(f"Evaluating {ds_name}/{det}/{cam} across {len(alpha_list)} alphas", opts.run_logger)
        eval_kwargs: dict[str, Any] = {
            "detector": det,
            "camera": cam,
            "scores_dir": s_dir,
            "alphas": alpha_list,
            "scenes": scene_ids,
            "workers": eff_workers,
        }
        if ds_name == "graspclutter6d" and shard_split != "test":
            eval_kwargs["split"] = shard_split
        out[det] = ds_backend.evaluate_scores(**eval_kwargs)
    return out


def evaluate_protocol(
    protocol: ProtocolSpec,
    *,
    scores_root: str | Path,
    options: EvalOptions | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate all detectors declared in `protocol` against `protocol.eval_dataset`."""
    base = options or EvalOptions()
    if base.scenes is not None:
        resolved_scenes: list[int] | None = list(base.scenes)
    elif protocol.eval_scenes is None:
        resolved_scenes = None
    else:
        ds_backend = get_dataset(protocol.eval_dataset, paths=base.paths or load_paths())
        resolved_scenes = parse_scenes(
            protocol.eval_scenes,
            default_scenes=ds_backend.scene_ids(base.split),
            split=base.split,
        )
    eff_opts = EvalOptions(
        dataset=protocol.eval_dataset,
        split=base.split,
        scenes=resolved_scenes,
        alphas=base.alphas if options is not None else protocol.eval_alphas,
        workers=base.workers,
        backend=base.backend,
        paths=base.paths,
        run_logger=base.run_logger,
    )
    return evaluate_detectors_alphas(
        protocol.all_eval_detectors,
        protocol.resolved_eval_camera,
        scores_root=scores_root,
        options=eff_opts,
    )
