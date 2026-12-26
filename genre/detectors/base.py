"""Base detector adapter, conda subprocess dispatcher, and in-env scene runner."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from genre.core.paths import (
    PATCHES_DIR,
    REPO_ROOT,
    AssetPaths,
    load_paths,
    normalize_camera,
)
from genre.core.registry import get_dataset, get_detector_spec, load_detector_spec
from genre.core.types import DetectorSpec, SceneShard, check_grasps_array, save_scene_shard


def _conda_python_candidates(conda_env: str) -> list[Path]:
    candidates: list[Path] = []
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        prefix_path = Path(conda_prefix)
        if prefix_path.name == conda_env:
            candidates.append(prefix_path / "bin" / "python")
        candidates.append(prefix_path.parent / conda_env / "bin" / "python")
    home = Path.home()
    candidates.extend(
        [
            home / "miniconda3" / "envs" / conda_env / "bin" / "python",
            home / "anaconda3" / "envs" / conda_env / "bin" / "python",
        ]
    )
    return candidates


def resolve_conda_python(conda_env: str) -> list[str]:
    """Return the command prefix to invoke Python inside `conda_env`."""
    for path in _conda_python_candidates(conda_env):
        if path.is_file():
            return [str(path)]
    if os.environ.get("CONDA_DEFAULT_ENV") == conda_env:
        return [sys.executable]
    conda_bin = shutil.which("conda") or "conda"
    return [conda_bin, "run", "--no-capture-output", "-n", conda_env, "python"]


def conda_env_exists(conda_env: str) -> bool:
    """Return True if `conda_env` is active or present under standard conda roots."""
    if any(path.is_file() for path in _conda_python_candidates(conda_env)):
        return True
    return os.environ.get("CONDA_DEFAULT_ENV") == conda_env


def _resolve_dataset_frames(dataset: str, paths: AssetPaths | None = None) -> int:
    backend = get_dataset(dataset, paths=paths)
    return int(backend.spec.frames_per_scene)


def _resolve_dataset_raw_root(dataset: str, paths: AssetPaths) -> Path:
    ds = dataset.strip().lower()
    if ds == "graspclutter6d":
        return paths.graspclutter6d_root
    return paths.graspnet_root


def _copy_built_extensions(ext_dir: Path, detector_name: str) -> None:
    build_dir = ext_dir / "build"
    if not build_dir.is_dir():
        return
    for built_so in build_dir.rglob("*.so"):
        rel = built_so.relative_to(build_dir)
        inner = (
            rel.parts[1:] if len(rel.parts) > 1 and rel.parts[0].startswith("lib.") else rel.parts
        )
        if not inner:
            continue
        target_parts = inner[1:] if inner[0] == ext_dir.name and len(inner) > 1 else inner
        dst = ext_dir.joinpath(*target_parts)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_so, dst)
        print(f"[setup:{detector_name}] placed inplace extension: {dst}", flush=True)


def run_scene_shard_loop(
    runner: BaseSceneRunner,
    scenes: Sequence[int],
    output_dir: Path,
    *,
    num_frames: int | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Run `runner.predict_scene` over `scenes`, writing atomic shards and logging stats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        int(sid)
        for sid in scenes
        if overwrite or not (output_dir / f"scene_{int(sid):04d}.npz").is_file()
    ]
    if not pending:
        print(f"[runner] all {len(scenes)} scenes already dumped", flush=True)
        return []

    runner.load_model()
    written: list[Path] = []
    t0 = time.monotonic()
    for idx, sid in enumerate(pending, start=1):
        t_scene = time.monotonic()
        frames = runner.predict_scene(sid)
        shard = SceneShard.from_frames(frames, expected_frames=num_frames)
        dst = output_dir / f"scene_{sid:04d}.npz"
        save_scene_shard(dst, shard)
        written.append(dst)

        stats = check_grasps_array(shard.grasps)
        elapsed = time.monotonic() - t_scene
        eta = ((time.monotonic() - t0) / idx) * (len(pending) - idx)
        per_frame = float(stats["count"]) / max(1, shard.num_frames)
        print(
            f"[runner] {idx}/{len(pending)} scene_{sid:04d}: "
            f"grasps={stats['count']} ({per_frame:.1f}/f) "
            f"finite={stats['all_finite']} ortho_err={stats['max_ortho_err']:.1e} "
            f"bytes={dst.stat().st_size} time={elapsed:.1f}s ETA={eta:.0f}s",
            flush=True,
        )
    return written


class BaseSceneRunner(ABC):
    """Base in-environment runner subclassed by managed upstream detector adapters."""

    def __init__(self, args: Any) -> None:
        self.args = args
        root_arg = getattr(args, "graspnet_root", "") or ""
        self.graspnet_root = Path(root_arg) if root_arg else Path(".")
        ckpt_arg = getattr(args, "checkpoint", "") or ""
        self.checkpoint = Path(ckpt_arg) if ckpt_arg else None
        repo_arg = getattr(args, "repo_dir", "") or ""
        self.repo_dir = Path(repo_arg) if repo_arg else None
        cam_arg = getattr(args, "camera", "") or "realsense"
        self.camera = normalize_camera(cam_arg)
        self.dataset = str(getattr(args, "dataset", "graspnet1b") or "graspnet1b").strip().lower()
        self.split = str(getattr(args, "split", "test") or "test")
        out_arg = getattr(args, "output_dir", "") or ""
        self.output_dir = Path(out_arg) if out_arg else None
        raw_cfg = getattr(args, "config_json", "{}") or "{}"
        self.config: dict[str, Any] = (
            json.loads(raw_cfg) if isinstance(raw_cfg, str) else dict(raw_cfg)
        )
        self.overwrite = bool(getattr(args, "overwrite", False))
        explicit_frames = getattr(args, "num_frames", None)
        self.num_frames = (
            int(explicit_frames)
            if explicit_frames is not None and int(explicit_frames) > 0
            else _resolve_dataset_frames(self.dataset)
        )

    def self_check(self) -> None:
        """Raise if upstream repo, imports, or compiled extensions are missing."""
        if self.repo_dir and not self.repo_dir.is_dir():
            raise FileNotFoundError(f"Repo dir does not exist: {self.repo_dir}")

    @abstractmethod
    def load_model(self) -> None:
        """Load frozen detector weights in eval mode (no random augmentation)."""

    def predict_frame(self, scene_id: int, frame_id: int) -> np.ndarray:
        """Return canonical `float32[N_f, 17]` grasps for one `(scene_id, frame_id)`."""
        raise NotImplementedError

    def predict_scene(self, scene_id: int) -> list[np.ndarray]:
        """Return per-frame canonical `float32[N_f, 17]` grasp arrays for `scene_id`."""
        return [self.predict_frame(scene_id, fid) for fid in range(self.num_frames)]

    def run(self) -> None:
        """Execute either `--self-check` or the scene shard dumping loop."""
        if getattr(self.args, "self_check", False):
            self.self_check()
            print("SELF_CHECK_OK", flush=True)
            return
        if self.output_dir is None:
            raise ValueError("--output-dir is required when not running --self-check.")
        scenes = [int(s) for s in str(self.args.scenes).split(",") if s.strip()]
        run_scene_shard_loop(
            self,
            scenes,
            self.output_dir,
            num_frames=self.num_frames,
            overwrite=self.overwrite,
        )

    @classmethod
    def cli_main(cls) -> None:
        """Standard CLI entrypoint invoked by `BaseDetectorAdapter.dump` / `.check`."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--self-check", action="store_true")
        parser.add_argument("--graspnet-root", default="")
        parser.add_argument("--checkpoint", default="")
        parser.add_argument("--repo-dir", default="")
        parser.add_argument("--camera", default="realsense")
        parser.add_argument("--dataset", default="graspnet1b")
        parser.add_argument("--split", default="test")
        parser.add_argument("--num-frames", type=int, default=None)
        parser.add_argument("--output-dir", default="")
        parser.add_argument("--scenes", default="")
        parser.add_argument("--config-json", default="{}")
        parser.add_argument("--overwrite", action="store_true")
        cls(parser.parse_args()).run()


class BaseDetectorAdapter:
    """Orchestrates setup, health checks, dumping, and L1 labeling for one `DetectorSpec`."""

    def __init__(self, spec: DetectorSpec, paths: AssetPaths | None = None) -> None:
        self.spec = spec
        self.paths = paths or load_paths()

    def python_cmd(self) -> list[str]:
        """Return command prefix invoking Python in this detector's conda environment."""
        return resolve_conda_python(self.spec.conda_env)

    def runner_path(self) -> Path | None:
        """Return the adapter's runner script path if it exists."""
        if self.spec.runner:
            p = Path(self.spec.runner)
            resolved = p if p.is_absolute() else (REPO_ROOT / p)
            return resolved if resolved.is_file() else None
        default = Path(__file__).resolve().parent / "adapters" / f"{self.spec.name}_runner.py"
        return default if default.is_file() else None

    def setup(self, *, force: bool = False) -> None:
        """Clone upstream repo, apply patches idempotently, and build optional extensions."""
        repo_dir = self.spec.resolve_repo_dir()
        if repo_dir is not None and self.spec.repo_url:
            if not repo_dir.exists():
                repo_dir.parent.mkdir(parents=True, exist_ok=True)
                self._run(
                    ["git", "clone", "--depth", "1", self.spec.repo_url, str(repo_dir)],
                    cwd=REPO_ROOT,
                )
            else:
                print(f"[setup:{self.spec.name}] repo exists: {repo_dir}", flush=True)

        self._apply_setup_patches(repo_dir)
        self._build_inplace_extensions(repo_dir, force=force)
        self._run_setup_commands(repo_dir)

    def _apply_setup_patches(self, repo_dir: Path | None) -> None:
        if repo_dir is None:
            return
        for patch_rel in self.spec.setup.get("patches", []):
            patch_path = PATCHES_DIR / patch_rel
            if patch_path.is_file():
                self._apply_patch_idempotent(patch_path, repo_dir)

    def _build_inplace_extensions(self, repo_dir: Path | None, *, force: bool) -> None:
        if repo_dir is None:
            return
        for ext_rel in self.spec.setup.get("inplace_extensions", []):
            ext_dir = repo_dir / ext_rel
            if not ext_dir.is_dir():
                raise FileNotFoundError(f"Missing extension directory: {ext_dir}")
            inplace_sos = [
                p for p in ext_dir.rglob("*.so") if "build" not in p.relative_to(ext_dir).parts
            ]
            if inplace_sos and not force:
                print(f"[setup:{self.spec.name}] extension already built: {ext_dir}", flush=True)
                continue
            self._run(
                [*self.python_cmd(), "setup.py", "build_ext"], cwd=ext_dir, env=self._build_env()
            )
            _copy_built_extensions(ext_dir, self.spec.name)

    def _run_setup_commands(self, repo_dir: Path | None) -> None:
        cwd = repo_dir if repo_dir and repo_dir.is_dir() else REPO_ROOT
        py_cmd = shlex.join(self.python_cmd())
        for step in self.spec.setup.get("commands", []):
            cmd = str(step).replace("${PYTHON}", py_cmd).replace("${REPO_DIR}", str(cwd))
            self._run(["bash", "-lc", cmd], cwd=cwd, env=self._build_env())

    def _checkpoint_status(self, cams: Sequence[str]) -> dict[str, dict[str, Any]]:
        status: dict[str, dict[str, Any]] = {}
        if not self.spec.checkpoints:
            return status
        for cam in cams:
            ckpt = self.spec.resolve_checkpoint(cam, self.paths)
            exists = bool(
                ckpt is not None and ckpt.exists() and (ckpt.is_dir() or ckpt.stat().st_size > 0)
            )
            status[cam] = {
                "path": str(ckpt) if ckpt else None,
                "exists": exists,
                "bytes": ckpt.stat().st_size if (ckpt and ckpt.is_file()) else 0,
            }
        return status

    def _run_self_check(
        self,
        runner: Path | None,
        repo_dir: Path | None,
        *,
        env_ok: bool,
        checkpoint: Path | None,
        camera: str | None = None,
    ) -> tuple[bool, str]:
        if not env_ok:
            return False, f"conda env {self.spec.conda_env!r} not found"
        if runner is None or not runner.is_file():
            return False, f"runner script not found for {self.spec.name!r}"
        cmd = [
            *self.python_cmd(),
            str(runner),
            "--self-check",
            "--repo-dir",
            str(repo_dir or ""),
            "--graspnet-root",
            str(self.paths.graspnet_root),
            "--checkpoint",
            str(checkpoint or ""),
            "--config-json",
            json.dumps(self.spec.infer_defaults),
        ]
        if camera is not None:
            cmd.extend(["--camera", camera])
        res = subprocess.run(
            cmd, cwd=REPO_ROOT, env=self._run_env(), capture_output=True, text=True
        )
        msg = (res.stdout + "\n" + res.stderr).strip()[-600:]
        return res.returncode == 0, msg

    def check(self, camera: str | None = None) -> dict[str, Any]:
        """Verify conda env, upstream repo, checkpoints, and runner imports."""
        cams = [normalize_camera(camera)] if camera else list(self.spec.cameras)
        repo_dir = self.spec.resolve_repo_dir()
        repo_ok = True if repo_dir is None else repo_dir.is_dir()
        env_ok = conda_env_exists(self.spec.conda_env)
        ckpt_status = self._checkpoint_status(cams)
        runner = self.runner_path()
        check_ckpt = self.spec.resolve_checkpoint(cams[0], self.paths) if len(cams) == 1 else None
        check_cam = cams[0] if camera is not None or len(cams) == 1 else None
        import_ok, import_msg = self._run_self_check(
            runner, repo_dir, env_ok=env_ok, checkpoint=check_ckpt, camera=check_cam
        )
        all_ckpts = all(entry["exists"] for entry in ckpt_status.values())
        return {
            "detector": self.spec.name,
            "conda_env": self.spec.conda_env,
            "env_ok": env_ok,
            "repo_dir": str(repo_dir) if repo_dir else None,
            "repo_ok": repo_ok,
            "runner": str(runner) if runner else None,
            "checkpoints": ckpt_status,
            "all_checkpoints_ok": all_ckpts,
            "import_ok": import_ok,
            "import_msg": import_msg,
            "ok": bool(env_ok and repo_ok and all_ckpts and import_ok),
        }

    def dump(
        self,
        *,
        camera: str,
        split: str,
        scenes: Sequence[int],
        dataset: str = "graspnet1b",
        cuda_device: int = 0,
        overwrite: bool = False,
        extra_args: dict[str, Any] | None = None,
    ) -> None:
        """Run frozen detector inference and write atomic `.npz` candidate shards."""
        cam = normalize_camera(camera)
        ds = dataset.strip().lower()
        if ds != "graspnet1b":
            raise NotImplementedError(
                "Managed upstream runners target graspnet1b; for graspclutter6d use "
                "`genre fetch --dataset graspclutter6d` or "
                "`genre detector import --dataset graspclutter6d`."
            )
        runner = self.runner_path()
        if runner is None or not runner.is_file():
            raise FileNotFoundError(f"No runner script found for detector {self.spec.name!r}")

        pending_scenes = [
            int(s)
            for s in scenes
            if overwrite
            or not self.paths.candidate_shard(
                self.spec.name, cam, split, int(s), dataset=ds
            ).is_file()
        ]
        if not pending_scenes:
            print(
                f"[dump:{self.spec.name}/{ds}/{cam}/{split}] "
                f"all {len(scenes)} requested scenes already exist",
                flush=True,
            )
            return

        ckpt = self.spec.resolve_checkpoint(cam, self.paths)
        if self.spec.checkpoints and (ckpt is None or not ckpt.exists()):
            raise FileNotFoundError(f"Missing checkpoint for {self.spec.name}/{cam}: {ckpt}")

        out_dir = self.paths.dataset_candidates_dir(ds) / self.spec.name / cam / split
        out_dir.mkdir(parents=True, exist_ok=True)
        merged_cfg = dict(self.spec.infer_defaults)
        if extra_args:
            merged_cfg.update({k: v for k, v in extra_args.items() if v is not None})

        num_frames = _resolve_dataset_frames(ds, self.paths)
        cmd = [
            *self.python_cmd(),
            str(runner),
            "--graspnet-root",
            str(_resolve_dataset_raw_root(ds, self.paths)),
            "--checkpoint",
            str(ckpt or ""),
            "--repo-dir",
            str(self.spec.resolve_repo_dir() or ""),
            "--camera",
            cam,
            "--dataset",
            ds,
            "--split",
            split,
            "--num-frames",
            str(num_frames),
            "--output-dir",
            str(out_dir),
            "--scenes",
            ",".join(str(s) for s in pending_scenes),
            "--config-json",
            json.dumps(merged_cfg),
        ]
        if overwrite:
            cmd.append("--overwrite")
        self._run(cmd, cwd=REPO_ROOT, env=self._run_env(cuda_device=cuda_device))

    def label(
        self,
        *,
        camera: str,
        split: str = "train",
        scenes: Sequence[int] | None = None,
        dataset: str = "graspnet1b",
        workers: int = 4,
        device: str = "auto",
        overwrite: bool = False,
    ) -> dict[str, dict[str, int]]:
        """Generate offline L1 force-closure label shards for GraspNet-1B or GraspClutter6D."""
        ds = dataset.strip().lower()
        if ds == "graspclutter6d":
            from genre.kernels.ap_eval.gc6d import label_gc6d_detectors

            return label_gc6d_detectors(
                detectors=(self.spec.name,),
                camera=normalize_camera(camera),
                split=split,
                scenes=scenes,
                workers=workers,
                overwrite=overwrite,
                paths=self.paths,
            )
        if ds != "graspnet1b":
            raise ValueError(
                "Offline L1 label shards are only supported for 'graspnet1b' or "
                f"'graspclutter6d', not {dataset!r}."
            )
        from genre.kernels.ap_eval.labeler import label_detectors

        return label_detectors(
            detectors=(self.spec.name,),
            camera=normalize_camera(camera),
            scenes=scenes,
            splits=(split,),
            workers=workers,
            device=device,
            overwrite=overwrite,
            paths=self.paths,
        )

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        cuda_home = env.setdefault("CUDA_HOME", "/usr/local/cuda")
        env["PATH"] = f"{cuda_home}/bin:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{cuda_home}/lib64:{env.get('LD_LIBRARY_PATH', '')}"
        env.setdefault("FORCE_CUDA", "1")
        env.setdefault("MAX_JOBS", "4")
        return env

    def _run_env(self, *, cuda_device: int | None = None) -> dict[str, str]:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)
        env.setdefault("OMP_NUM_THREADS", "4")
        if cuda_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
        return env

    def _apply_patch_idempotent(self, patch_path: Path, cwd: Path) -> None:
        check_rev = subprocess.run(
            ["patch", "-p1", "-R", "--dry-run", "-s", "-i", str(patch_path)],
            cwd=cwd,
            capture_output=True,
        )
        if check_rev.returncode == 0:
            print(f"[setup:{self.spec.name}] patch already applied: {patch_path.name}", flush=True)
            return
        print(f"[setup:{self.spec.name}] applying patch: {patch_path.name}", flush=True)
        self._run(["patch", "-p1", "-i", str(patch_path)], cwd=cwd)

    @staticmethod
    def _run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
        print(f"[exec] ({cwd}) {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_detector_adapter(
    name_or_spec: str | Path | DetectorSpec,
    *,
    paths: AssetPaths | None = None,
) -> BaseDetectorAdapter:
    """Instantiate a `BaseDetectorAdapter` from a detector name, YAML path, or `DetectorSpec`."""
    if isinstance(name_or_spec, DetectorSpec):
        spec = name_or_spec
    elif isinstance(name_or_spec, Path) or (
        isinstance(name_or_spec, str) and Path(name_or_spec).is_file()
    ):
        spec = load_detector_spec(Path(name_or_spec))
    else:
        spec = get_detector_spec(str(name_or_spec))
    return BaseDetectorAdapter(spec=spec, paths=paths)
