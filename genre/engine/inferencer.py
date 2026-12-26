"""Dataset-agnostic multi-detector frame-major rescoring exporting `.npz` shards."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from genre.core.paths import AssetPaths, load_paths, normalize_camera
from genre.core.pose import extract_pure_poses
from genre.core.registry import get_dataset
from genre.core.types import SceneShard, atomic_savez, load_scene_shard
from genre.datasets.base import BaseDatasetBackend
from genre.datasets.obs import FrameObservation
from genre.datasets.shard_store import ShardStore
from genre.engine.run_logger import RunLogger, atomic_write_json, file_size_bytes
from genre.kernels.runtime import resolve_num_workers
from genre.models.base import BaseScorer, TorchScorer


@dataclass(frozen=True)
class ScoreOptions:
    """Execution options for multi-detector frame-major rescoring."""

    split: str = "test"
    scenes: Sequence[int] | None = None
    frames: Sequence[int] | None = None
    overwrite: bool = False
    amp: str = "off"
    prefetch_workers: int | str = "auto"
    checkpoint_path: str | Path | None = None
    meta_path: str | Path | None = None
    paths: AssetPaths | None = None


def save_score_shard(
    path: str | Path,
    scores: np.ndarray,
    offsets: np.ndarray,
    *,
    scored_frames: Sequence[int] | None = None,
) -> Path:
    """Atomically write `scores: float32[M]` and `offsets: int32[F+1]` to `.npz`."""
    payload: dict[str, np.ndarray] = {
        "scores": np.ascontiguousarray(scores, dtype=np.float32).reshape(-1),
        "offsets": np.ascontiguousarray(offsets, dtype=np.int32).reshape(-1),
    }
    if scored_frames is not None:
        payload["scored_frames"] = np.asarray(
            sorted({int(f) for f in scored_frames}), dtype=np.int32
        )
    return atomic_savez(path, compressed=True, **payload)


def _resolve_infer_amp(scorer: BaseScorer, amp: str) -> tuple[bool, torch.dtype | None, str]:
    mode = amp.strip().lower()
    if mode not in ("auto", "bf16", "fp16", "off"):
        raise ValueError(f"Unknown amp mode {amp!r}; expected 'off'|'auto'|'bf16'|'fp16'.")
    if not isinstance(scorer, TorchScorer) or scorer.device.type != "cuda" or mode == "off":
        return False, None, "cpu"
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if mode == "bf16":
        if not bf16_ok:
            raise RuntimeError("amp='bf16' requested, but CUDA device lacks bfloat16 support.")
        return True, torch.bfloat16, "cuda"
    if mode == "fp16":
        return True, torch.float16, "cuda"
    return True, (torch.bfloat16 if bf16_ok else torch.float16), "cuda"


def _resolve_candidate_path(
    paths: AssetPaths,
    dataset: str,
    detector: str,
    camera: str,
    split: str,
    scene_id: int,
) -> Path:
    primary = paths.candidate_shard(detector, camera, split, scene_id, dataset=dataset)
    if primary.is_file() or dataset != "graspclutter6d":
        return primary
    alt = primary.parent / f"scene_{int(scene_id):06d}.npz"
    return alt if alt.is_file() else primary


def _is_valid_score_shard(
    path: Path,
    expected_offsets: np.ndarray,
    num_frames: int,
    required_frames: Sequence[int] | None = None,
) -> bool:
    if not (path.is_file() and path.stat().st_size > 0):
        return False
    exp_off = np.asarray(expected_offsets, dtype=np.int64).reshape(-1)
    expected_grasps = int(exp_off[-1])
    try:
        with np.load(path, allow_pickle=False) as existing:
            ok = (
                "scores" in existing.files
                and len(existing["scores"]) == expected_grasps
                and "offsets" in existing.files
                and np.array_equal(
                    np.asarray(existing["offsets"], dtype=np.int64).reshape(-1), exp_off
                )
            )
            if ok and "scored_frames" in existing.files:
                have = {int(f) for f in existing["scored_frames"].reshape(-1).tolist()}
                req = (
                    set(range(num_frames))
                    if required_frames is None
                    else {int(f) for f in required_frames}
                )
                ok = req.issubset(have)
            return ok
    except (OSError, ValueError, KeyError):
        return False


def _normalize_ckpt_path(val: Any) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    return str(Path(text).expanduser().resolve()) if text else None


def _resolve_checkpoint_meta(
    scorer: BaseScorer,
    checkpoint_path: str | Path | None,
) -> tuple[str | None, int | None]:
    cand = checkpoint_path
    if cand is None:
        for attr in ("checkpoint_path", "checkpoint"):
            val = getattr(scorer, attr, None)
            if isinstance(val, (str, Path)) and Path(val).is_file():
                cand = val
                break
    if cand is None:
        return None, None
    p = Path(cand)
    return str(p), file_size_bytes(p)


def _check_score_meta_guard(
    target_meta: Path | None,
    scorer: BaseScorer,
    dataset: str,
    ckpt_str: str | None,
    ckpt_bytes: int | None,
) -> None:
    if target_meta is None or not target_meta.is_file():
        return
    try:
        prev = json.loads(target_meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FileExistsError(
            f"Unreadable score_meta.json at {target_meta} ({exc}); pass overwrite=True."
        ) from exc
    if not isinstance(prev, dict):
        return
    cur_mode = scorer.mode if isinstance(scorer, TorchScorer) else "analytic"
    prev_id = (
        prev.get("dataset", "graspnet1b"),
        prev.get("scorer_name"),
        prev.get("mode"),
        _normalize_ckpt_path(prev.get("checkpoint_path")),
        prev.get("checkpoint_size_bytes"),
    )
    cur_id = (dataset, scorer.name, cur_mode, _normalize_ckpt_path(ckpt_str), ckpt_bytes)
    if prev_id != cur_id:
        raise FileExistsError(
            f"Score directory {target_meta.parent} contains predictions from a different "
            f"identity ({prev_id} != {cur_id}). Pass overwrite=True or use a new output dir."
        )


def _prepare_frame_obs(
    backend: BaseDatasetBackend,
    scene_id: int,
    fid: int,
    camera: str,
    poses_cache: dict[Any, Any],
    *,
    vox_spec: tuple[float, float, str] | None,
    release_raw_arrays: bool,
) -> FrameObservation:
    ob = backend.load_frame_observation(scene_id, fid, camera, scene_poses_cache=poses_cache)
    if vox_spec is not None and float(vox_spec[0]) > 0.0:
        return ob.precompute_voxels(
            voxel_size=float(vox_spec[0]),
            workspace_margin=float(vox_spec[1]),
            mode=str(vox_spec[2]),
            release_raw_arrays=release_raw_arrays,
        )
    return ob.precompute(release_raw_arrays=release_raw_arrays)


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


@dataclass(frozen=True)
class _ScoringRun:
    backend: BaseDatasetBackend
    camera: str
    split: str
    frame_ids: list[int]
    output_dirs: dict[str, Path] | None
    output_root: Path | None
    written: dict[str, list[Path]]
    subset_frames: list[int] | None
    options: ScoreOptions

    def out_path(self, det: str, scene_id: int) -> Path:
        if self.output_dirs is not None:
            return self.output_dirs[det] / f"scene_{scene_id:04d}.npz"
        assert self.output_root is not None
        s_split = _scene_shard_split(self.backend.spec.name, self.split, scene_id)
        return self.output_root / det / self.camera / s_split / f"scene_{scene_id:04d}.npz"


def _preload_scene_bundle(
    run: _ScoringRun,
    scene_id: int,
    active_dets: Sequence[str],
    *,
    vox_spec: tuple[float, float, str] | None,
    release_raw_arrays: bool,
) -> tuple[dict[str, SceneShard], dict[int, FrameObservation]]:
    backend = run.backend
    camera = run.camera
    shard_split = _scene_shard_split(backend.spec.name, run.split, scene_id)
    frame_ids = run.frame_ids
    options = run.options
    paths = backend.paths
    dataset = backend.spec.name
    nw_io = max(1, resolve_num_workers(options.prefetch_workers, default_cap=16, allow_zero=False))

    def _load_det(det: str) -> tuple[str, SceneShard]:
        c_path = _resolve_candidate_path(paths, dataset, det, camera, shard_split, scene_id)
        if c_path.is_file():
            return det, load_scene_shard(c_path)
        return det, ShardStore(paths, dataset=dataset, cache_scenes=1).load_scene(
            det, camera, shard_split, scene_id
        )

    shards = dict(
        [_load_det(det) for det in active_dets]
        if (nw_io == 1 or len(active_dets) <= 1)
        else list(
            ThreadPoolExecutor(max_workers=min(nw_io, len(active_dets))).map(_load_det, active_dets)
        )
    )
    needed_fids = [
        fid
        for fid in frame_ids
        if any(
            fid < shards[det].num_frames
            and int(shards[det].offsets[fid + 1]) > int(shards[det].offsets[fid])
            for det in active_dets
        )
    ]
    if not needed_fids:
        return shards, {}

    poses_cache: dict[Any, Any] = {}
    first = _prepare_frame_obs(
        backend,
        scene_id,
        needed_fids[0],
        camera,
        poses_cache,
        vox_spec=vox_spec,
        release_raw_arrays=release_raw_arrays,
    )
    obs_map: dict[int, FrameObservation] = {needed_fids[0]: first}
    rest = needed_fids[1:]
    if not rest:
        return shards, obs_map

    def _load_one(fid: int) -> tuple[int, FrameObservation]:
        return fid, _prepare_frame_obs(
            backend,
            scene_id,
            fid,
            camera,
            poses_cache,
            vox_spec=vox_spec,
            release_raw_arrays=release_raw_arrays,
        )

    nw = max(1, min(nw_io, len(rest)))
    if nw == 1:
        for fid in rest:
            k, ob = _load_one(fid)
            obs_map[k] = ob
    else:
        with ThreadPoolExecutor(max_workers=nw) as pool:
            for k, ob in pool.map(_load_one, rest):
                obs_map[k] = ob
    return shards, obs_map


def _plan_scenes(
    run: _ScoringRun,
    det_list: list[str],
    scene_ids: list[int],
) -> tuple[list[tuple[int, list[str]]], int, int]:
    backend = run.backend
    cam = run.camera
    overwrite = run.options.overwrite
    scene_plan: list[tuple[int, list[str]]] = []
    skipped = 0
    cached_grasps = 0
    store = ShardStore(backend.paths, dataset=backend.spec.name, cache_scenes=2)
    for sid in scene_ids:
        shard_split = _scene_shard_split(backend.spec.name, run.split, sid)
        active: list[str] = []
        for det in det_list:
            out_path = run.out_path(det, sid)
            c_path = _resolve_candidate_path(
                backend.paths, backend.spec.name, det, cam, shard_split, sid
            )
            if not overwrite and out_path.is_file() and c_path.is_file():
                with np.load(c_path, allow_pickle=False) as c_npz:
                    c_offsets = c_npz["offsets"]
                    n_expected = int(c_offsets[-1])
                if _is_valid_score_shard(
                    out_path,
                    c_offsets,
                    backend.spec.frames_per_scene,
                    required_frames=run.frame_ids,
                ):
                    run.written[det].append(out_path)
                    skipped += 1
                    cached_grasps += n_expected
                    continue
            elif not c_path.is_file() and not store.has_candidates(det, cam, shard_split, sid):
                raise FileNotFoundError(
                    f"Missing candidate shard for {backend.spec.name}/{det}/{cam}/"
                    f"{shard_split}/scene_{sid:04d}.npz"
                )
            active.append(det)
        if active:
            scene_plan.append((sid, active))
    return scene_plan, skipped, cached_grasps


def _score_scene_frames(
    scorer: BaseScorer,
    shards: dict[str, SceneShard],
    obs_map: dict[int, FrameObservation],
    active_dets: Sequence[str],
    frame_ids: Sequence[int],
    *,
    meta: dict[str, Any],
) -> tuple[dict[str, np.ndarray], int, int]:
    pred_buffers = {
        det: np.zeros((shards[det].num_grasps,), dtype=np.float32) for det in active_dets
    }
    scene_cands = 0
    frames_scored = 0
    for fid in frame_ids:
        if fid not in obs_map:
            continue
        pose_chunks: list[np.ndarray] = []
        slices: list[tuple[str, slice, int, int]] = []
        cursor = 0
        for det in active_dets:
            if fid >= shards[det].num_frames:
                continue
            sl = shards[det].frame_slice(fid)
            if sl.stop <= sl.start:
                continue
            pure = extract_pure_poses(shards[det].grasps[sl])
            pose_chunks.append(pure)
            slices.append((det, sl, cursor, cursor + len(pure)))
            cursor += len(pure)
        if not pose_chunks:
            continue
        obs = obs_map[fid]
        ctx = {**meta, "obs": obs, "frame_id": fid}
        if len(pose_chunks) == 1 or scorer.supports_cross_detector_batching(obs):
            poses_cat = (
                pose_chunks[0] if len(pose_chunks) == 1 else np.concatenate(pose_chunks, axis=0)
            )
            scores_cat = scorer.score_frame(poses_cat, ctx)
            for det, sl, c_st, c_ed in slices:
                pred_buffers[det][sl] = scores_cat[c_st:c_ed]
        else:
            for pure, (det, sl, _c_st, _c_ed) in zip(pose_chunks, slices, strict=True):
                pred_buffers[det][sl] = scorer.score_frame(pure, ctx)
        scene_cands += cursor
        frames_scored += 1
    return pred_buffers, scene_cands, frames_scored


def _run_scoring_loop(
    scorer: BaseScorer,
    run: _ScoringRun,
    scene_plan: list[tuple[int, list[str]]],
    log_fn: Any,
) -> tuple[int, int, float]:
    amp_on, amp_dtype, amp_dev = _resolve_infer_amp(scorer, run.options.amp)
    amp_ctx = torch.autocast(device_type=amp_dev, dtype=amp_dtype) if amp_on else nullcontext()
    if isinstance(scorer, TorchScorer):
        scorer.eval()
    vox_spec = scorer.obs_voxel_precompute_spec()
    release_raw = not bool(scorer.requires_raw_depth())
    t0 = time.monotonic()
    total_grasps = 0
    total_frames = 0

    with (
        ThreadPoolExecutor(max_workers=1) as prefetcher,
        ThreadPoolExecutor(max_workers=4) as writer_pool,
    ):
        pending_writes: list[Future[Path]] = []

        def _submit(idx: int) -> Future[tuple[dict[str, SceneShard], dict[int, FrameObservation]]]:
            s_id, a_dets = scene_plan[idx]
            return prefetcher.submit(
                _preload_scene_bundle,
                run,
                s_id,
                a_dets,
                vox_spec=vox_spec,
                release_raw_arrays=release_raw,
            )

        next_fut = _submit(0)
        for p_idx, (sid, active_dets) in enumerate(scene_plan):
            shards, obs_map = next_fut.result()
            if (p_idx + 1) < len(scene_plan):
                next_fut = _submit(p_idx + 1)
            meta = {
                "scene_id": sid,
                "camera": run.camera,
                "dataset": run.backend.spec.name,
                "paths": run.backend.paths,
            }
            with torch.no_grad(), amp_ctx:
                pred_buffers, s_cands, s_frames = _score_scene_frames(
                    scorer, shards, obs_map, active_dets, run.frame_ids, meta=meta
                )
            while len(pending_writes) > len(active_dets):
                pending_writes.pop(0).result()
            for det in active_dets:
                out_path = run.out_path(det, sid)
                pending_writes.append(
                    writer_pool.submit(
                        save_score_shard,
                        out_path,
                        pred_buffers[det],
                        shards[det].offsets,
                        scored_frames=run.subset_frames,
                    )
                )
                run.written[det].append(out_path)
            total_grasps += s_cands
            total_frames += s_frames
            elapsed = max(time.monotonic() - t0, 1e-6)
            log_fn(
                f"{scorer.name} ({run.backend.spec.name}/{run.camera}) "
                f"[{p_idx + 1}/{len(scene_plan)}] scene_{sid:04d} "
                f"({s_cands:,} grasps, {total_grasps / elapsed:,.0f} g/s, {elapsed:.1f}s)"
            )
        while pending_writes:
            pending_writes.pop(0).result()
    return total_grasps, total_frames, max(time.monotonic() - t0, 1e-6)


def _infer_shard_split(dataset: str, split: str, scene_ids: Sequence[int]) -> str:
    if dataset == "graspnet1b" and scene_ids and all(s < 100 for s in scene_ids):
        return "train"
    return "test" if split.startswith("test") else split


def _resolve_target_meta(
    meta_path: str | Path | None,
    out_root: Path | None,
    out_dirs: dict[str, Path] | None,
) -> Path | None:
    if meta_path is not None:
        return Path(meta_path)
    if out_root is not None:
        return out_root / "score_meta.json"
    if out_dirs is not None and len(out_dirs) == 1:
        return next(iter(out_dirs.values())) / "score_meta.json"
    return None


def score_detectors_frame_major(
    scorer: BaseScorer,
    detectors: Sequence[str],
    camera: str,
    *,
    dataset: str = "graspnet1b",
    output_dirs: dict[str, str | Path] | None = None,
    output_root: str | Path | None = None,
    options: ScoreOptions | None = None,
    run_logger: RunLogger | None = None,
) -> dict[str, list[Path]]:
    """Score one or more detectors over any registered dataset in a frame-major pass."""
    det_list = [d.strip().lower() for d in detectors]
    if not det_list:
        return {}
    if output_dirs is None and output_root is None:
        raise ValueError("Provide either `output_dirs` or `output_root`.")

    opts = options or ScoreOptions()
    asset_paths = opts.paths or load_paths()
    cam = normalize_camera(camera)
    ds_name = dataset.strip().lower()
    backend = get_dataset(ds_name, paths=asset_paths)
    scene_ids = list(backend.scene_ids(opts.split) if opts.scenes is None else opts.scenes)
    shard_split = _infer_shard_split(ds_name, opts.split, scene_ids)
    n_frames = backend.spec.frames_per_scene
    frame_ids = list(range(n_frames) if opts.frames is None else opts.frames)
    req_set = {int(f) for f in frame_ids}
    subset_frames = None if req_set >= set(range(n_frames)) else sorted(req_set)

    resolved_out_dirs = None if output_dirs is None else {d: Path(output_dirs[d]) for d in det_list}
    resolved_out_root = None if output_root is None else Path(output_root)
    target_meta = _resolve_target_meta(opts.meta_path, resolved_out_root, resolved_out_dirs)
    ckpt_str, ckpt_bytes = _resolve_checkpoint_meta(scorer, opts.checkpoint_path)
    if not opts.overwrite:
        _check_score_meta_guard(target_meta, scorer, ds_name, ckpt_str, ckpt_bytes)

    def _log(msg: str) -> None:
        if run_logger is not None:
            run_logger.info(msg, stage="score")
        else:
            print(f"[score] {msg}", flush=True)

    written: dict[str, list[Path]] = {det: [] for det in det_list}
    run = _ScoringRun(
        backend=backend,
        camera=cam,
        split=opts.split,
        frame_ids=frame_ids,
        output_dirs=resolved_out_dirs,
        output_root=resolved_out_root,
        written=written,
        subset_frames=subset_frames,
        options=opts,
    )
    scene_plan, skipped, cached_grasps = _plan_scenes(run, det_list, scene_ids)
    total_grasps, total_frames, elapsed = 0, 0, 0.0
    amp_on, amp_dtype, _ = _resolve_infer_amp(scorer, opts.amp)
    meta_base: dict[str, Any] = {
        "dataset": ds_name,
        "scorer_name": scorer.name,
        "mode": scorer.mode if isinstance(scorer, TorchScorer) else "analytic",
        "camera": cam,
        "split": opts.split,
        "shard_split": shard_split,
        "detectors": det_list,
        "scenes_requested": len(scene_ids),
        "amp": opts.amp,
        "amp_active": amp_on,
        "amp_dtype": None if amp_dtype is None else str(amp_dtype).replace("torch.", ""),
        "checkpoint_path": ckpt_str,
        "checkpoint_size_bytes": ckpt_bytes,
    }
    if scene_plan:
        if opts.overwrite and target_meta is not None and target_meta.is_file():
            atomic_write_json(target_meta, {**meta_base, "status": "in_progress"})
        total_grasps, total_frames, elapsed = _run_scoring_loop(scorer, run, scene_plan, _log)
    else:
        _log(f"{scorer.name} ({ds_name}/{cam}): all {skipped} shard(s) cached; skipping inference.")

    for det in written:
        written[det].sort()
    if target_meta is not None:
        atomic_write_json(
            target_meta,
            {
                **meta_base,
                "status": "completed",
                "scored_scenes": len(scene_plan),
                "skipped_cached_detector_scenes": skipped,
                "total_grasps": total_grasps,
                "cached_grasps": cached_grasps,
                "total_frames_scored": total_frames,
                "elapsed_sec": round(elapsed, 3),
                "grasps_per_sec": round(total_grasps / elapsed, 2) if elapsed > 0 else 0.0,
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            },
        )
    return written


def score_detector_scenes(
    scorer: BaseScorer,
    detector: str,
    camera: str,
    *,
    output_dir: str | Path,
    dataset: str = "graspnet1b",
    options: ScoreOptions | None = None,
    run_logger: RunLogger | None = None,
) -> list[Path]:
    """Score a single detector over any registered dataset and save atomic `.npz` shards."""
    det = detector.strip().lower()
    res = score_detectors_frame_major(
        scorer,
        [det],
        camera,
        dataset=dataset,
        output_dirs={det: Path(output_dir)},
        options=options,
        run_logger=run_logger,
    )
    return res.get(det, [])
