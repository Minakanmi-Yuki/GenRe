"""CLI subcommand: `genre check` — environment, scorer smoke, detector list, and data preflight."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genre.core.paths import load_paths
from genre.core.registry import list_detector_specs, resolve_protocol_spec

_MIN_CUDA_FREE_BYTES = int(1.5 * (1024**3))
_MIN_SHM_BYTES = 4 * (1024**3)
_HEADLESS_OPEN3D_FIX = (
    "apt-get update && apt-get install -y libegl1 libgl1 libglib2.0-0 libgomp1 libx11-6"
)

REQUIRED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("cv2", "opencv (cv2)"),
    ("triton", "triton"),
    ("numba", "numba"),
    ("open3d", "open3d"),
    ("trimesh", "trimesh"),
    ("huggingface_hub", "huggingface_hub"),
    ("grasp_nms", "grasp_nms"),
    ("autolab_core", "autolab_core"),
    ("graspnetAPI", "graspnetAPI"),
)

_LIGHTWEIGHT_SMOKE_OVERRIDES: dict[str, dict[str, Any]] = {
    "edge_grasp": {"max_neighbors": 32, "batch_size": 8},
    "gehgn": {"max_inner": 32, "max_outer": 32, "batch_size": 8},
    "generalizing_grasp": {"num_obj_points": 128, "npoint_sa1": 64, "npoint_sa2": 16},
    "giga": {},
    "gpd": {"grid_size": 60, "batch_size": 8},
    "gpg_antipodal": {},
    "gpnet": {"max_scene_points": 256, "local_point_num": 16},
    "grare": {"local_points": 64, "use_object_tier": False, "point_mae_ckpt": "", "batch_size": 8},
    "graspgen": {"num_obj_points": 128, "batch_size": 8},
    "gtg2": {"ensemble_size": 1, "max_inner": 32, "max_outer": 32},
    "l2g": {"use_deco_pretext": False, "num_obj_points": 128, "neigh_size": 16, "batch_size": 8},
    "mscq_opnet": {"max_scene_points": 256, "nsample": 16},
    "neugraspnet": {"local_points": 16, "n_knn": 4, "batch_size": 8},
    "pointnetgpd": {"num_points": 64, "batch_size": 8},
    "regnet": {"max_scene_points": 256, "group_num": 32, "gripper_num": 16},
    "se3_dif": {"num_obj_points": 128, "batch_size": 8},
    "sixdof_graspnet": {"num_obj_points": 128, "pointnet_nclusters": 32, "batch_size": 8},
    "vgn": {},
    "vn_edge_grasp": {"max_neighbors": 32, "batch_size": 8},
}


@dataclass(frozen=True)
class CheckResult:
    """Single structured check row reported by `genre check`."""

    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `genre check`."""
    parser = argparse.ArgumentParser(
        prog="genre check",
        description="Verify runtime, CUDA/kernels, registered detectors, scorers, and datasets.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Device for runtime and optional scorer smoke tests (default: auto).",
    )
    parser.add_argument(
        "--smoke-scorers",
        action="store_true",
        help="Run lightweight forward+backward smoke tests across all registered scorers.",
    )
    parser.add_argument(
        "--detectors",
        action="store_true",
        help="Display all registered detectors, cameras, and default alphas (0.9).",
    )
    parser.add_argument("--protocol", default=None, help="Protocol name or YAML path to preflight.")
    parser.add_argument("--train-dataset", default=None, help="Training dataset override.")
    parser.add_argument("--eval-dataset", default=None, help="Evaluation dataset override.")
    parser.add_argument("--camera", default=None, help="Training camera override.")
    parser.add_argument("--eval-camera", default=None, help="Evaluation camera override.")
    parser.add_argument("--train-detectors", nargs="+", default=None, help="Train detectors.")
    parser.add_argument("--eval-detectors", nargs="+", default=None, help="Eval detectors.")
    parser.add_argument("--unseen-detectors", nargs="+", default=None, help="Unseen detectors.")
    parser.add_argument(
        "--train-sources",
        nargs="+",
        default=None,
        help="Multi-source training list as 'dataset:camera[=weight]' (space- or comma-separated).",
    )
    parser.add_argument("--check-train", action="store_true", help="Preflight train split assets.")
    parser.add_argument("--check-eval", action="store_true", help="Preflight eval split assets.")
    parser.add_argument("--require-sdf", action="store_true", help="Require object SDF cache.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--paths-config", default=None, help="Path to paths.yaml override.")
    return parser


def _make_synthetic_inputs(num_grasps: int = 8) -> tuple[Any, np.ndarray]:
    from genre.datasets.obs import FrameObservation

    h, w = 64, 64
    factor_depth = 1000.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    depth_m = np.full((h, w), 0.55, dtype=np.float32)
    seg_mask = np.zeros((h, w), dtype=np.uint8)
    fg = (yy >= 16) & (yy < 48) & (xx >= 16) & (xx < 48)
    r2 = ((yy - 31.5) / 16.0) ** 2 + ((xx - 31.5) / 16.0) ** 2
    depth_m[fg] = 0.46 + 0.04 * np.clip(r2[fg], 0.0, 1.0)
    seg_mask[fg] = 1
    obs = FrameObservation(
        scene_id=0,
        frame_id=0,
        camera="realsense",
        depth=np.round(depth_m * factor_depth).astype(np.uint16),
        seg_mask=seg_mask,
        intrinsic=np.array(
            [[120.0, 0.0, 32.0], [0.0, 120.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64
        ),
        factor_depth=factor_depth,
        cam_pose=np.eye(4, dtype=np.float64),
        align_mat=np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.55], [0, 0, 0, 1]],
            dtype=np.float64,
        ),
    )
    grasps = np.zeros((num_grasps, 17), dtype=np.float32)
    grasps[:, 0] = 0.5
    grasps[:, 1] = 0.08
    grasps[:, 2] = 0.02
    grasps[:, 3] = 0.02
    grasps[:, 4:13] = np.eye(3, dtype=np.float32).reshape(1, 9)
    grasps[:, 13] = np.linspace(-0.030, 0.005, num_grasps, dtype=np.float32)
    grasps[:, 14] = np.linspace(-0.025, 0.025, num_grasps, dtype=np.float32)
    grasps[:, 15] = 0.475
    return obs, grasps


def _select_device(torch: Any, device_arg: str) -> tuple[CheckResult, str | None]:
    cuda_avail = bool(torch.cuda.is_available())
    gpu_detail = "none"
    if cuda_avail:
        cc_maj, cc_min = torch.cuda.get_device_capability(0)
        gpu_detail = f"{torch.cuda.get_device_name(0)} (sm_{cc_maj}{cc_min})"
    if device_arg == "cpu":
        return CheckResult("Device", "PASS", f"cpu (requested); GPU={gpu_detail}"), "cpu"
    if device_arg == "cuda":
        if not cuda_avail:
            return CheckResult("Device", "FAIL", "CUDA requested but unavailable"), None
        return CheckResult("Device", "PASS", f"cuda:0; GPU={gpu_detail}"), "cuda:0"
    if not cuda_avail:
        return CheckResult("Device", "PASS", "cpu (auto; CUDA unavailable)"), "cpu"
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_gib, total_gib = free_b / (1024**3), total_b / (1024**3)
    if free_b >= _MIN_CUDA_FREE_BYTES:
        detail = f"cuda:0 (auto; {free_gib:.2f}/{total_gib:.2f} GiB free); {gpu_detail}"
        return CheckResult("Device", "PASS", detail), "cuda:0"
    detail = f"cpu (auto fallback: {free_gib:.2f} GiB free < 1.5 GiB); {gpu_detail}"
    return CheckResult("Device", "PASS", detail), "cpu"


def _check_cuda_and_shm(torch: Any, selected: str | None) -> list[CheckResult]:
    out: list[CheckResult] = []
    if selected and selected.startswith("cuda"):
        try:
            a = torch.randn((32, 32), device=selected, requires_grad=True)
            (a @ torch.randn((32, 32), device=selected)).sum().backward()
            torch.cuda.synchronize()
            ok = a.grad is not None and bool(torch.isfinite(a.grad).all().item())
            status = "PASS" if ok else "FAIL"
            detail = "(32, 32) matmul+backward OK" if ok else "non-finite CUDA grad"
            out.append(CheckResult("CUDA smoke", status, detail))
        except Exception as exc:
            out.append(CheckResult("CUDA smoke", "FAIL", f"{type(exc).__name__}: {exc}"))
    if sys.platform.startswith("linux") and Path("/dev/shm").exists():
        usage = shutil.disk_usage("/dev/shm")
        tot_g, free_g = usage.total / (1024**3), usage.free / (1024**3)
        status = "PASS" if usage.total >= _MIN_SHM_BYTES else "WARN"
        suffix = "" if status == "PASS" else " (< 4 GiB; raise --shm-size for preloading)"
        out.append(
            CheckResult("/dev/shm", status, f"{tot_g:.2f} GiB total, {free_g:.2f} free{suffix}")
        )
    return out


def _check_runtime(device_arg: str) -> tuple[list[CheckResult], str | None]:
    rows: list[CheckResult] = [CheckResult("OS", "PASS", platform.platform())]
    py_ver = ".".join(str(x) for x in sys.version_info[:3])
    py_ok = (3, 10) <= sys.version_info[:2] <= (3, 12)
    rows.append(CheckResult("Python", "PASS" if py_ok else "WARN", py_ver))
    try:
        import torch
    except Exception as exc:
        rows.append(CheckResult("PyTorch", "FAIL", f"{type(exc).__name__}: {exc}"))
        return rows, None
    rows.append(
        CheckResult("PyTorch", "PASS", f"torch={torch.__version__}, cuda={torch.version.cuda}")
    )
    dev_row, selected = _select_device(torch, device_arg)
    rows.append(dev_row)
    rows.extend(_check_cuda_and_shm(torch, selected))
    return rows, selected


def _check_packages() -> list[CheckResult]:
    rows: list[CheckResult] = []
    for mod_name, label in REQUIRED_IMPORTS:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "")
            rows.append(CheckResult(label, "PASS", f"v{ver}" if ver else "import OK"))
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if mod_name in {"open3d", "graspnetAPI"} and any(
                token in str(exc) for token in ("libEGL.so.1", "libGL.so.1", "libgomp")
            ):
                msg += f" (fix: {_HEADLESS_OPEN3D_FIX})"
            level = "WARN" if mod_name == "triton" else "FAIL"
            rows.append(CheckResult(label, level, msg))
    return rows


def _smoke_one_scorer(name: str, device: str, obs: Any, grasps: np.ndarray) -> CheckResult:
    import torch

    from genre.models.base import TorchScorer, build_scorer_from_yaml

    t0 = time.perf_counter()
    overrides = dict(_LIGHTWEIGHT_SMOKE_OVERRIDES.get(name, {}))
    if name == "gpg_antipodal":
        scorer = build_scorer_from_yaml(name, mode="analytic", device=device, **overrides)
        scores = scorer.score_frame(grasps, {"obs": obs})
        ok = scores.shape == (len(grasps),) and bool(np.isfinite(scores).all())
        elapsed = time.perf_counter() - t0
        return CheckResult(name, "PASS" if ok else "FAIL", f"analytic ({elapsed:.2f}s)")

    scorer = build_scorer_from_yaml(name, mode="trainable", device=device, **overrides)
    if not isinstance(scorer, TorchScorer):
        return CheckResult(name, "FAIL", f"expected TorchScorer, got {type(scorer).__name__}")
    scorer.train(True)
    scorer.zero_grad(set_to_none=True)
    out = scorer.forward_frame(grasps[:, 1:16], obs, score_only=False)
    score = out["score"]
    if tuple(score.shape) != (len(grasps),) or not bool(torch.isfinite(score).all().item()):
        return CheckResult(name, "FAIL", f"invalid score shape={tuple(score.shape)}")
    score.sum().backward()
    grads = [p.grad for p in scorer.parameters() if p.requires_grad and p.grad is not None]
    finite = bool(grads) and all(bool(torch.isfinite(g).all().item()) for g in grads)
    elapsed = time.perf_counter() - t0
    return CheckResult(name, "PASS" if finite else "FAIL", f"fwd+bwd ({elapsed:.2f}s)")


def _check_scorers(device: str) -> list[CheckResult]:
    from genre.models.base import list_scorers

    obs, grasps = _make_synthetic_inputs(num_grasps=8)
    rows: list[CheckResult] = []
    for name in list_scorers():
        try:
            rows.append(_smoke_one_scorer(name, device, obs, grasps))
        except Exception as exc:
            rows.append(CheckResult(name, "FAIL", f"{type(exc).__name__}: {exc}"))
    return rows


def _wants_preflight(args: argparse.Namespace) -> bool:
    return any(
        (
            args.protocol,
            args.check_train,
            args.check_eval,
            args.train_dataset,
            args.eval_dataset,
            args.train_detectors,
            args.eval_detectors,
            args.unseen_detectors,
            args.train_sources,
            args.require_sdf,
        )
    )


def _run_preflight(args: argparse.Namespace) -> list[dict[str, Any]]:
    from genre.datasets.preflight import check_protocol_assets

    paths = load_paths(args.paths_config)
    protocol = resolve_protocol_spec(
        args.protocol,
        train_dataset=args.train_dataset,
        eval_dataset=args.eval_dataset,
        camera=args.camera,
        eval_camera=args.eval_camera,
        train_detectors=args.train_detectors,
        eval_detectors=args.eval_detectors,
        unseen_detectors=args.unseen_detectors,
        train_sources=args.train_sources,
    )
    do_train = bool(args.check_train) or not args.check_eval
    do_eval = bool(args.check_eval) or not args.check_train
    reports = check_protocol_assets(
        protocol,
        paths,
        check_train=do_train,
        check_eval=do_eval,
        require_sdf=bool(args.require_sdf),
    )
    return [asdict(r) for r in reports]


def _format_table(title: str, rows: list[CheckResult]) -> str:
    width = max((len(r.name) for r in rows), default=12)
    body = [f"  [{r.status:4s}] {r.name:<{width}}  {r.detail}" for r in rows]
    return "\n".join([f"\n=== {title} ===", *body])


def main(argv: Sequence[str] | None = None) -> int:
    """Run `genre check`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    rt_rows, effective_dev = _check_runtime(args.device)
    pkg_rows = _check_packages()
    scorer_rows = (
        _check_scorers(effective_dev) if (args.smoke_scorers and effective_dev is not None) else []
    )
    if args.smoke_scorers and effective_dev is None:
        scorer_rows = [CheckResult("scorers", "FAIL", "Skipped due to runtime/device failure")]

    det_rows = (
        [
            {
                "name": name,
                "cameras": list(spec.cameras),
                "default_alpha": spec.default_alpha,
                "conda_env": spec.conda_env,
            }
            for name, spec in sorted(list_detector_specs().items())
        ]
        if args.detectors
        else []
    )
    preflight_reports = _run_preflight(args) if _wants_preflight(args) else []

    all_checks = rt_rows + pkg_rows + scorer_rows
    preflight_ok = all(
        not any(i["severity"] == "error" for i in rep["issues"]) for rep in preflight_reports
    )
    failed = sum(1 for r in all_checks if r.status == "FAIL")

    if args.json:
        payload = {
            "runtime": [asdict(r) for r in rt_rows],
            "packages": [asdict(r) for r in pkg_rows],
            "scorers": [asdict(r) for r in scorer_rows],
            "detectors": det_rows,
            "preflight": preflight_reports,
            "ok": failed == 0 and preflight_ok,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if payload["ok"] else 1

    print(_format_table("Runtime & Hardware", rt_rows))
    print(_format_table("Core Packages & Evaluators", pkg_rows))
    if scorer_rows:
        print(_format_table(f"Scorer Smoke ({effective_dev or 'N/A'})", scorer_rows))
    if det_rows:
        print(f"\n=== Registered Detectors ({len(det_rows)}) ===")
        for row in det_rows:
            cams = ",".join(row["cameras"])
            print(f"  {row['name']:<18} cams={cams:<17} alpha={row['default_alpha']:g}")
    if preflight_reports:
        for rep in preflight_reports:
            status = "PASS" if not any(i["severity"] == "error" for i in rep["issues"]) else "FAIL"
            print(f"\n[{status}] Preflight {rep['dataset']}/{rep['camera']}")
            for issue in rep["issues"]:
                print(f"  - ({issue['severity'].upper()}) [{issue['scope']}] {issue['message']}")
                if issue.get("suggested_command"):
                    print(f"      Fix: {issue['suggested_command']}")
    n_warn = sum(1 for r in all_checks if r.status == "WARN")
    print(f"\n[genre check] {len(all_checks) - failed - n_warn} PASS, {n_warn} WARN, {failed} FAIL")
    return 0 if (failed == 0 and preflight_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
