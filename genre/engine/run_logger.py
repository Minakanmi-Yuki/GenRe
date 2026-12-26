"""Atomic, portable experiment metadata and dual-write run logger for GenRe."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml

from genre.core.paths import MODELS_CONFIG_DIR, REPO_ROOT
from genre.models.base import BaseScorer, TorchScorer

_PRIOR_RUN_MARKERS: tuple[str, ...] = (
    "run_meta.json",
    "report.json",
    "latest.pt",
    "final.pt",
    "checkpoints/latest.pt",
    "checkpoints/final.pt",
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _now_log_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_duration(seconds: float | None) -> str:
    """Format a duration in seconds as a compact human-readable string."""
    if seconds is None:
        return "-"
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f}s"
    total = round(sec)
    mins, rem_s = divmod(total, 60)
    if mins < 60:
        return f"{mins}m{rem_s:02d}s"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h{rem_m:02d}m{rem_s:02d}s"


def to_plain_data(obj: Any) -> Any:
    """Recursively convert Paths, dataclasses, tuples, and scalars to JSON/YAML primitives."""
    result: Any
    if obj is None or isinstance(obj, (bool, int, float, str)):
        result = obj
    elif isinstance(obj, Path):
        result = str(obj)
    elif is_dataclass(obj) and not isinstance(obj, type):
        result = to_plain_data(asdict(obj))
    elif isinstance(obj, dict):
        result = {str(k): to_plain_data(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        result = [to_plain_data(v) for v in obj]
    elif hasattr(obj, "item") and callable(obj.item):
        try:
            result = to_plain_data(obj.item())
        except (TypeError, ValueError):
            result = str(obj)
    else:
        result = str(obj)
    return result


def atomic_write_text(path: str | Path, content: str) -> Path:
    """Atomically write UTF-8 text via a sibling `.tmp` file and `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write pretty-printed UTF-8 JSON."""
    plain = to_plain_data(payload)
    return atomic_write_text(path, json.dumps(plain, indent=2, ensure_ascii=False) + "\n")


def atomic_write_yaml(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write human-readable YAML preserving insertion order."""
    plain = to_plain_data(payload)
    text = yaml.safe_dump(plain, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return atomic_write_text(path, text)


def append_jsonl_record(path: str | Path, record: dict[str, Any]) -> Path:
    """Append one serialized JSON line to `path`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(to_plain_data(record), ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
    return target


def truncate_jsonl_by_epoch(path: str | Path, start_epoch: int) -> int:
    """Keep only valid JSONL rows with `epoch < start_epoch` via atomic rewrite."""
    target = Path(path)
    if not target.is_file():
        return 0
    kept_lines: list[str] = []
    removed = 0
    with target.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            parsed = _parse_jsonl_dict(line)
            ep = parsed.get("epoch") if parsed is not None else None
            if isinstance(ep, (int, float)) and int(ep) < int(start_epoch):
                kept_lines.append(json.dumps(parsed, ensure_ascii=False))
            else:
                removed += 1
    content = ("\n".join(kept_lines) + "\n") if kept_lines else ""
    atomic_write_text(target, content)
    return removed


def _parse_jsonl_dict(line: str) -> dict[str, Any] | None:
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return None
    return rec if isinstance(rec, dict) else None


def read_last_jsonl_record(path: str | Path) -> dict[str, Any] | None:
    """Return the last valid JSON object from a JSONL file, or `None` if absent/empty."""
    target = Path(path)
    if not target.is_file() or target.stat().st_size == 0:
        return None
    last_rec: dict[str, Any] | None = None
    try:
        with target.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                parsed = _parse_jsonl_dict(line)
                if parsed is not None:
                    last_rec = parsed
    except OSError:
        return None
    return last_rec


def file_size_bytes(path: str | Path | None) -> int | None:
    """Return byte size of an existing file, or `None` if missing."""
    if path is None:
        return None
    try:
        p = Path(path)
        return p.stat().st_size if p.is_file() else None
    except OSError:
        return None


def count_scorer_params(scorer: BaseScorer) -> tuple[int, int]:
    """Return `(total_params, trainable_params)` for any `BaseScorer`."""
    if isinstance(scorer, TorchScorer):
        total = sum(p.numel() for p in scorer.parameters())
        trainable = sum(p.numel() for p in scorer.parameters() if p.requires_grad)
        return total, trainable
    return 0, 0


def load_model_config_dict(config_or_name: str | Path) -> tuple[Path | None, dict[str, Any]]:
    """Load raw YAML dictionary for a scorer model specification without instantiating it."""
    p = Path(config_or_name)
    if not p.is_file():
        candidate = MODELS_CONFIG_DIR / f"{str(config_or_name).strip().lower()}.yaml"
        if not candidate.is_file():
            return None, {"name": str(config_or_name).strip().lower()}
        p = candidate
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return p, dict(raw)


def has_prior_run_artifacts(exp_dir: str | Path) -> bool:
    """Return True if `exp_dir` already contains completed or in-progress run artifacts."""
    root = Path(exp_dir)
    return root.is_dir() and any((root / rel).is_file() for rel in _PRIOR_RUN_MARKERS)


def _sanitize_slug(text: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in text.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "run"


def resolve_experiment_dir(
    *,
    output_dir: str | Path | None,
    runs_root: str | Path = "outputs/runs",
    run_name: str | None = None,
    scorer_name: str = "scorer",
    camera: str = "realsense",
    tag: str | None = None,
    resume: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Resolve an experiment directory with timestamping and overwrite protection."""
    if output_dir is not None:
        target = Path(output_dir)
        if has_prior_run_artifacts(target) and not overwrite and not resume:
            raise FileExistsError(
                f"Experiment directory already contains prior run artifacts: {target}. "
                "Pass --overwrite to overwrite, --resume <ckpt> to continue, "
                "or omit --output-dir to auto-create a timestamped run directory."
            )
        return target

    if resume is not None:
        rp = Path(resume)
        return rp.parent.parent if rp.parent.name == "checkpoints" else rp.parent

    cam_short = "rs" if str(camera).strip().lower() in ("realsense", "rs") else "kn"
    if run_name:
        prefix = _sanitize_slug(run_name)
    else:
        parts = [_sanitize_slug(scorer_name), cam_short]
        if tag:
            parts.append(_sanitize_slug(tag))
        prefix = "_".join(parts)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(runs_root)
    candidate = root / f"{prefix}_{ts}"
    if not candidate.exists():
        return candidate
    idx = 1
    while (alt := root / f"{prefix}_{ts}_{idx:02d}").exists():
        idx += 1
    return alt


def _safe_git_commit(repo_root: Path = REPO_ROOT) -> str | None:
    """Return HEAD git commit hash when `repo_root` is a Git checkout, else `None`."""
    if not (repo_root / ".git").exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        commit = res.stdout.strip()
        return commit if res.returncode == 0 and commit else None
    except (OSError, subprocess.SubprocessError):
        return None


def _available_cpu_cores() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return int(os.cpu_count() or 1)


def collect_environment_info(
    *,
    device: torch.device | str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Collect portable hardware, software, and git metadata safely on any node."""
    gpu_name: str | None = None
    gpu_total_vram_mb: float | None = None
    try:
        if torch.cuda.is_available():
            dev_idx = 0
            if device is not None:
                td = torch.device(device)
                if td.type == "cuda" and td.index is not None:
                    dev_idx = int(td.index)
            gpu_name = str(torch.cuda.get_device_name(dev_idx))
            props = torch.cuda.get_device_properties(dev_idx)
            gpu_total_vram_mb = round(float(props.total_memory) / (1024.0**2), 1)
    except RuntimeError:
        gpu_name = None
        gpu_total_vram_mb = None

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": gpu_total_vram_mb,
        "cpu_cores_available": _available_cpu_cores(),
        "git_commit": _safe_git_commit(repo_root),
    }


def extract_results_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Extract compact leaderboard headline metrics from a `build_rerank_report` payload."""
    summary_in = report.get("summary") or {}
    keys = (
        "count",
        "mean_raw_ap",
        "mean_pure_ap_a1",
        "mean_delta_pure",
        "mean_ap_a05",
        "mean_delta_a05",
        "mean_preset_ap",
        "mean_preset_delta",
        "mean_best_ap",
        "mean_delta_best",
        "mean_oracle_ap",
        "global_fixed_alpha",
        "mean_ap_at_global_alpha",
        "mean_delta_at_global_alpha",
        "unseen_transfer_alpha",
        "unseen_transfer_ap",
        "unseen_transfer_delta",
    )
    out: dict[str, Any] = {}
    for group_name in ("seen_detectors", "unseen_detectors", "all_detectors"):
        block = summary_in.get(group_name)
        if isinstance(block, dict) and block:
            out[group_name] = {k: block[k] for k in keys if k in block}
    return out


def _load_prior_meta(meta_path: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if not meta_path.is_file():
        return {}, None
    try:
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, None
    if not isinstance(prev, dict):
        return {}, None
    stages = dict(prev["stages"]) if isinstance(prev.get("stages"), dict) else {}
    results = (
        dict(prev["results_summary"]) if isinstance(prev.get("results_summary"), dict) else None
    )
    return stages, results


class RunLogger:
    """Experiment-level atomic metadata recorder and dual-write (`stdout` + `run.log`) logger."""

    def __init__(
        self,
        exp_dir: str | Path,
        *,
        command: str = "genre",
        cli_argv: Sequence[str] | None = None,
        repo_root: Path = REPO_ROOT,
        echo_stdout: bool = True,
        resume: bool = False,
    ) -> None:
        self.exp_dir = Path(exp_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.exp_dir / "run_meta.json"
        self.config_path = self.exp_dir / "config_resolved.yaml"
        self.steps_path = self.exp_dir / "train_steps.jsonl"
        self.log_path = self.exp_dir / "run.log"
        self._echo_stdout = bool(echo_stdout)
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._active_stage: str | None = None
        self._closed = False

        prev_stages, prev_results = _load_prior_meta(self.meta_path) if resume else ({}, None)
        env_info = collect_environment_info(repo_root=repo_root)
        argv_list = [str(a) for a in (sys.argv if cli_argv is None else cli_argv)]

        self.meta: dict[str, Any] = {
            "exp_name": self.exp_dir.name,
            "command": str(command),
            "status": "running",
            "scorer_name": None,
            "mode": None,
            "total_params": None,
            "trainable_params": None,
            "camera": None,
            "protocol": None,
            "loss_type": None,
            "mu_mode": None,
            **env_info,
            "cli_argv": argv_list,
            "started_at": _now_iso(),
            "finished_at": None,
            "total_elapsed_sec": None,
            "stages": prev_stages,
            "results_summary": prev_results,
            "error_type": None,
            "error_message": None,
        }
        self._flush_meta()

    def _flush_meta(self) -> None:
        with self._lock:
            atomic_write_json(self.meta_path, self.meta)

    def info(self, message: str, *, stage: str | None = None) -> None:
        """Write a timestamped line to both `sys.stdout` and `<exp_dir>/run.log`."""
        tag = stage or self._active_stage or "run"
        stamp = _now_log_stamp()
        text = str(message)
        formatted = "\n".join(
            f"[{stamp}] [{tag}] {ln}" if ln else f"[{stamp}] [{tag}]" for ln in text.splitlines()
        )
        line = (formatted or f"[{stamp}] [{tag}]") + "\n"
        with self._lock:
            if self._echo_stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    def log_step(self, record: dict[str, Any]) -> None:
        """Append one structured training step record to `train_steps.jsonl`."""
        with self._lock:
            append_jsonl_record(self.steps_path, record)

    def set_model_info(
        self,
        scorer: BaseScorer,
        *,
        camera: str | None = None,
        protocol: str | None = None,
        loss_type: str | None = None,
        mu_mode: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Record model identity, mode, parameter counts, and optional run descriptors."""
        total_params, trainable_params = count_scorer_params(scorer)
        mode = scorer.mode if isinstance(scorer, TorchScorer) else "analytic"
        self.meta.update(
            {
                "scorer_name": scorer.name,
                "mode": mode,
                "total_params": total_params,
                "trainable_params": trainable_params,
            }
        )
        for key, val in (
            ("camera", camera),
            ("protocol", protocol),
            ("loss_type", loss_type),
            ("mu_mode", mu_mode),
        ):
            if val is not None:
                self.meta[key] = str(val)
        if extra:
            self.meta.update(to_plain_data(extra))
        if isinstance(scorer, TorchScorer) and scorer.device.type == "cuda":
            env_gpu = collect_environment_info(device=scorer.device)
            self.meta["gpu_name"] = env_gpu["gpu_name"]
            self.meta["gpu_total_vram_mb"] = env_gpu["gpu_total_vram_mb"]
        self._flush_meta()

    def update_meta(self, **fields: Any) -> None:
        """Merge arbitrary metadata fields into `run_meta.json` atomically."""
        self.meta.update(to_plain_data(fields))
        self._flush_meta()

    def save_resolved_config(self, config: dict[str, Any]) -> Path:
        """Atomically persist the complete resolved config to `config_resolved.yaml`."""
        return atomic_write_yaml(self.config_path, config)

    def record_stage_skipped(self, name: str, *, reason: str | None = None, **extra: Any) -> None:
        """Record a pipeline stage that was intentionally skipped."""
        entry: dict[str, Any] = {"status": "skipped", "elapsed_sec": 0.0, **extra}
        if reason is not None:
            entry["reason"] = reason
        self.meta.setdefault("stages", {})[name] = entry
        self._flush_meta()

    def set_results_summary(self, results_summary: dict[str, Any]) -> None:
        """Persist final evaluation summary metrics into `run_meta.json`."""
        self.meta["results_summary"] = to_plain_data(results_summary)
        self._flush_meta()

    @contextmanager
    def stage(self, name: str, **initial_fields: Any) -> Iterator[dict[str, Any]]:
        """Context manager tracking timestamps, elapsed time, and stage status."""
        t_stage = time.monotonic()
        entry: dict[str, Any] = {
            "status": "running",
            "started_at": _now_iso(),
            "finished_at": None,
            "elapsed_sec": None,
            **initial_fields,
        }
        prev_active = self._active_stage
        self._active_stage = name
        self.meta.setdefault("stages", {})[name] = entry
        self._flush_meta()
        try:
            yield entry
        except BaseException as exc:
            entry.update(
                {
                    "status": "failed",
                    "finished_at": _now_iso(),
                    "elapsed_sec": round(time.monotonic() - t_stage, 3),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )
            self._flush_meta()
            raise
        else:
            entry.update(
                {
                    "status": "completed",
                    "finished_at": _now_iso(),
                    "elapsed_sec": round(time.monotonic() - t_stage, 3),
                }
            )
            self._flush_meta()
        finally:
            self._active_stage = prev_active

    def finish(self) -> None:
        """Mark the experiment as completed and persist final elapsed time."""
        self.meta.update(
            {
                "status": "completed",
                "finished_at": _now_iso(),
                "total_elapsed_sec": round(time.monotonic() - self._t0, 3),
                "error_type": None,
                "error_message": None,
            }
        )
        self._closed = True
        self._flush_meta()

    def fail(self, exc: BaseException) -> None:
        """Mark the experiment as failed with error diagnostics before re-raising."""
        self.meta.update(
            {
                "status": "failed",
                "finished_at": _now_iso(),
                "total_elapsed_sec": round(time.monotonic() - self._t0, 3),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
        self._closed = True
        self._flush_meta()
        self.info(
            f"Run failed with {type(exc).__name__}: {exc}", stage=self._active_stage or "error"
        )

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, exc_type: Any, exc_val: BaseException | None, exc_tb: Any) -> bool:
        if exc_val is not None:
            self.fail(exc_val)
            return False
        if not self._closed:
            self.finish()
        return False
