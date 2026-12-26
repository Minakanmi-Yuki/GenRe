"""Unified benchmark report generator (`.json`, `.md`, `.csv`) for GraspNet-1B & GC6D."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from genre.core.paths import format_alpha_key, normalize_camera
from genre.core.registry import detector_default_alphas, validate_alpha


@dataclass(frozen=True)
class ReportContext:
    """Metadata describing the evaluated benchmark slice."""

    scorer_name: str
    camera: str
    dataset: str = "graspnet1b"
    backend: str = "official"
    seen_detectors: tuple[str, ...] = ()
    unseen_detectors: tuple[str, ...] = ()
    detector_alphas: Mapping[str, float] | None = None
    oracle_results: Mapping[str, Mapping[str, Any]] | None = None


def _validate_alpha_mapping(mapping: Mapping[str, Any], *, context: str) -> dict[str, float]:
    return {
        str(k).strip().lower(): validate_alpha(v, context=f"{context}[{k!r}]")
        for k, v in mapping.items()
    }


def _load_alphas_file(path: str | Path) -> dict[str, float]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Detector alphas config not found: {target}")
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Expected mapping in {target}, got {type(loaded).__name__}.")
    raw = (
        loaded["detector_alphas"] if isinstance(loaded.get("detector_alphas"), Mapping) else loaded
    )
    return _validate_alpha_mapping(raw, context=f"detector_alphas({target})")


def parse_detector_alphas_spec(
    spec: str | Path | Sequence[str] | Mapping[str, float] | None,
    *,
    base: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Resolve per-detector preset alphas from YAML/JSON paths, `det=alpha` tokens, or dict."""
    defaults = (
        _validate_alpha_mapping(base, context="detector_alphas")
        if base is not None
        else detector_default_alphas()
    )
    if spec is None:
        return defaults
    if isinstance(spec, Mapping):
        return _validate_alpha_mapping(spec, context="detector_alphas")

    tokens = [str(x).strip() for x in ([spec] if isinstance(spec, (str, Path)) else list(spec))]
    if not tokens:
        return defaults
    if any(not t for t in tokens):
        raise ValueError("Empty token in detector_alphas specification.")

    resolved = {} if any("=" not in t for t in tokens) else dict(defaults)
    for tok in tokens:
        if "=" not in tok:
            resolved.update(_load_alphas_file(tok))
            continue
        for piece in tok.split(","):
            part = piece.strip()
            if not part or "=" not in part:
                raise ValueError(f"Invalid override {part!r}; expected 'detector=alpha'.")
            det_raw, alpha_raw = part.split("=", 1)
            det = det_raw.strip().lower()
            if not det:
                raise ValueError(f"Empty detector name in override {part!r}.")
            resolved[det] = validate_alpha(alpha_raw.strip(), context=f"detector_alphas[{det!r}]")
    return resolved


def _alpha_key(alpha: float) -> str:
    val = float(alpha)
    key = format_alpha_key(val)
    if float(key) == val:
        return key
    text = f"{val:.12f}".rstrip("0")
    return f"{text}0" if text.endswith(".") else text


def _normalize_curves(
    raw_curves: Mapping[Any, Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    initial: dict[str, Any] | None = None
    pos: dict[str, dict[str, Any]] = {}
    for raw_key, entry in raw_curves.items():
        key_text = str(raw_key).strip()
        if key_text == "oracle":
            continue
        if key_text == "initial":
            initial = dict(entry)
            continue
        if "@" in key_text:
            key_text = key_text.split("@", 1)[1].strip()
        alpha_val = float(key_text)
        if abs(alpha_val) < 1e-12:
            initial = dict(entry)
        else:
            pos[_alpha_key(alpha_val)] = dict(entry)
    return initial, pos


def _mean_present(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if len(vals) != len(rows) or not vals:
        return None
    return round(float(np.mean(vals)), 4)


def _sub_metrics(entry: Mapping[str, Any] | None, dataset: str) -> dict[str, float | None]:
    fields = (
        ("table", "bin", "shelf") if dataset == "graspclutter6d" else ("seen", "similar", "novel")
    )
    if entry is None:
        return {f: None for f in fields}
    return {f: (None if entry.get(f) is None else round(float(entry[f]), 4)) for f in fields}


def _detector_role(det_key: str, seen_set: set[str], unseen_set: set[str]) -> str:
    if det_key in seen_set:
        return "seen"
    if det_key in unseen_set or seen_set:
        return "unseen"
    return "eval"


def _build_detector_row(
    det_key: str,
    payload: Mapping[str, Any],
    ctx: ReportContext,
    preset_map: Mapping[str, float],
    roles: tuple[set[str], set[str]],
) -> dict[str, Any]:
    ds = ctx.dataset.strip().lower()
    raw_entry, pos_curves = _normalize_curves(payload.get("curves", {}))
    if not pos_curves and raw_entry is None:
        raise ValueError(f"Detector {det_key!r} has no evaluation curves.")
    raw_ap = None if raw_entry is None else round(float(raw_entry["all"]), 4)
    search_pool = pos_curves or {"0.0": raw_entry}  # type: ignore[dict-item]
    best_key = max(search_pool.keys(), key=lambda k: float(search_pool[k]["all"]))
    best_entry = search_pool[best_key]
    best_ap = round(float(best_entry["all"]), 4)

    pure_entry = pos_curves.get("1.0")
    pure_ap = None if pure_entry is None else round(float(pure_entry["all"]), 4)
    fixed05_entry = pos_curves.get("0.5")
    ap_a05 = None if fixed05_entry is None else round(float(fixed05_entry["all"]), 4)

    preset_a = preset_map.get(det_key)
    preset_key = None if preset_a is None else _alpha_key(preset_a)
    preset_entry = (
        raw_entry
        if (preset_a is not None and abs(preset_a) < 1e-12)
        else (None if preset_key is None else pos_curves.get(preset_key))
    )
    preset_ap = None if preset_entry is None else round(float(preset_entry["all"]), 4)
    oracle_info = (ctx.oracle_results or {}).get(det_key)
    oracle_ap = (
        None
        if (oracle_info is None or oracle_info.get("oracle_ap") is None)
        else round(float(oracle_info["oracle_ap"]), 4)
    )

    alpha_ap = {
        k: round(float(v["all"]), 4)
        for k, v in sorted(pos_curves.items(), key=lambda kv: float(kv[0]))
    }
    if raw_ap is not None:
        alpha_ap = {"0.0": raw_ap, **alpha_ap}

    row: dict[str, Any] = {
        "detector": det_key,
        "camera": normalize_camera(ctx.camera),
        "dataset": ds,
        "role": _detector_role(det_key, roles[0], roles[1]),
        "num_scenes": int(payload.get("num_scenes", 0)),
        "raw_ap": raw_ap,
        "pure_ap_a1": pure_ap,
        "delta_pure": None if (pure_ap is None or raw_ap is None) else round(pure_ap - raw_ap, 4),
        "ap_a05": ap_a05,
        "delta_a05": None if (ap_a05 is None or raw_ap is None) else round(ap_a05 - raw_ap, 4),
        "preset_alpha": None if preset_a is None else round(float(preset_a), 6),
        "preset_ap": preset_ap,
        "preset_delta": None
        if (preset_ap is None or raw_ap is None)
        else round(preset_ap - raw_ap, 4),
        "best_alpha": float(best_key),
        "best_ap": best_ap,
        "delta_best": None if raw_ap is None else round(best_ap - raw_ap, 4),
        "oracle_ap": oracle_ap,
        "alpha_ap": alpha_ap,
    }
    best_subs = _sub_metrics(best_entry, ds)
    preset_subs = _sub_metrics(preset_entry, ds)
    for k, v in best_subs.items():
        row[f"best_ap_{k}"] = v
    for k, v in preset_subs.items():
        row[f"preset_ap_{k}"] = v
    return row


def _summarize_subset(
    subset: list[dict[str, Any]], all_alpha_keys: list[str], ds: str
) -> dict[str, Any]:
    if not subset:
        return {}
    out: dict[str, Any] = {"count": len(subset)}
    for src, dst in (
        ("raw_ap", "mean_raw_ap"),
        ("pure_ap_a1", "mean_pure_ap_a1"),
        ("delta_pure", "mean_delta_pure"),
        ("ap_a05", "mean_ap_a05"),
        ("delta_a05", "mean_delta_a05"),
        ("preset_ap", "mean_preset_ap"),
        ("preset_delta", "mean_preset_delta"),
        ("best_ap", "mean_best_ap"),
        ("delta_best", "mean_delta_best"),
        ("oracle_ap", "mean_oracle_ap"),
    ):
        val = _mean_present(subset, src)
        if val is not None:
            out[dst] = val
    sub_fields = (
        ("table", "bin", "shelf") if ds == "graspclutter6d" else ("seen", "similar", "novel")
    )
    for field in sub_fields:
        val = _mean_present(subset, f"preset_ap_{field}")
        if val is not None:
            out[f"mean_preset_ap_{field}"] = val

    shared = [ak for ak in all_alpha_keys if all(ak in r["alpha_ap"] for r in subset)]
    if shared:
        curve_means = {
            ak: round(float(np.mean([r["alpha_ap"][ak] for r in subset])), 4) for ak in shared
        }
        best_ak = max(shared, key=lambda ak: curve_means[ak])
        out["alpha_mean_curve"] = curve_means
        out["global_fixed_alpha"] = float(best_ak)
        out["mean_ap_at_global_alpha"] = curve_means[best_ak]
        if "mean_raw_ap" in out:
            out["mean_delta_at_global_alpha"] = round(curve_means[best_ak] - out["mean_raw_ap"], 4)
    return out


def _apply_unseen_transfer(
    rows: list[dict[str, Any]], summary: dict[str, Any], unseen_rows: list[dict[str, Any]]
) -> None:
    seen_alpha = summary.get("seen_detectors", {}).get("global_fixed_alpha")
    if seen_alpha is None:
        return
    a_key = _alpha_key(float(seen_alpha))
    for row in rows:
        if a_key in row["alpha_ap"]:
            t_ap = round(float(row["alpha_ap"][a_key]), 4)
            row["transfer_alpha"] = float(seen_alpha)
            row["transfer_ap"] = t_ap
            row["transfer_delta"] = (
                None if row["raw_ap"] is None else round(t_ap - float(row["raw_ap"]), 4)
            )
    if unseen_rows and all(a_key in r["alpha_ap"] for r in unseen_rows):
        t_mean = round(float(np.mean([r["alpha_ap"][a_key] for r in unseen_rows])), 4)
        u_raw = summary["unseen_detectors"].get("mean_raw_ap")
        summary["unseen_detectors"]["unseen_transfer_alpha"] = float(seen_alpha)
        summary["unseen_detectors"]["unseen_transfer_ap"] = t_mean
        summary["unseen_detectors"]["unseen_transfer_delta"] = (
            None if u_raw is None else round(t_mean - float(u_raw), 4)
        )


def build_rerank_report(
    detector_results: Mapping[str, Mapping[str, Any]],
    ctx: ReportContext,
) -> dict[str, Any]:
    """Compile a structured benchmark report for GraspNet-1B or GraspClutter6D."""
    ds = ctx.dataset.strip().lower()
    cam = normalize_camera(ctx.camera)
    seen_set = {d.strip().lower() for d in ctx.seen_detectors if d.strip()}
    unseen_set = {d.strip().lower() for d in ctx.unseen_detectors if d.strip()}
    overlap = sorted(seen_set & unseen_set)
    if overlap:
        raise ValueError(f"Seen/unseen detector overlap (leakage): {overlap}")

    preset_map = (
        detector_default_alphas()
        if ctx.detector_alphas is None
        else _validate_alpha_mapping(ctx.detector_alphas, context="detector_alphas")
    )
    rows = [
        _build_detector_row(det.strip().lower(), payload, ctx, preset_map, (seen_set, unseen_set))
        for det, payload in detector_results.items()
    ]
    all_alpha_keys = sorted({k for r in rows for k in r["alpha_ap"] if float(k) > 0.0}, key=float)
    seen_rows = [r for r in rows if r["role"] == "seen"]
    unseen_rows = [r for r in rows if r["role"] == "unseen"]
    summary: dict[str, Any] = {"all_detectors": _summarize_subset(rows, all_alpha_keys, ds)}
    if seen_rows:
        summary["seen_detectors"] = _summarize_subset(seen_rows, all_alpha_keys, ds)
    if unseen_rows:
        summary["unseen_detectors"] = _summarize_subset(unseen_rows, all_alpha_keys, ds)
    _apply_unseen_transfer(rows, summary, unseen_rows)

    return {
        "scorer": ctx.scorer_name,
        "dataset": ds,
        "camera": cam,
        "backend": ctx.backend,
        "alphas": [float(k) for k in all_alpha_keys],
        "detector_alphas": {
            r["detector"]: r["preset_alpha"] for r in rows if r["preset_alpha"] is not None
        },
        "summary": summary,
        "detectors": rows,
    }


def _fmt(val: Any, signed: bool = False) -> str:
    if val is None:
        return "-"
    return f"{float(val):+.2f}" if signed else f"{float(val):.2f}"


def _fmt_alpha(val: Any) -> str:
    return "-" if val is None else f"`{float(val):g}`"


def _format_summary_lines(report: Mapping[str, Any], sub_fields: tuple[str, ...]) -> list[str]:
    lines = ["", "## Aggregate Summary", ""]
    summary = report.get("summary", {})
    unseen = summary.get("unseen_detectors") or {}
    if isinstance(unseen, Mapping) and unseen.get("count"):
        t_a = unseen.get("unseen_transfer_alpha")
        t_label = f"`a_seen*={float(t_a):g}`" if t_a is not None else "`a_seen*=-`"
        p_ap, p_d = _fmt(unseen.get("mean_pure_ap_a1")), _fmt(unseen.get("mean_delta_pure"), True)
        t_ap = _fmt(unseen.get("unseen_transfer_ap"))
        t_d = _fmt(unseen.get("unseen_transfer_delta"), True)
        pr_ap = _fmt(unseen.get("mean_preset_ap"))
        pr_d = _fmt(unseen.get("mean_preset_delta"), True)
        lines.extend(
            [
                f"### Zero-Shot Unseen Detectors (`n={unseen['count']}`)",
                "",
                "| Protocol | Mean AP | Delta vs Raw |",
                "| :--- | ---: | ---: |",
                f"| Pure Reranking (`a=1.0`) | `{p_ap}` | `{p_d}` |",
                f"| Zero-Leakage Transfer ({t_label}) | `{t_ap}` | `{t_d}` |",
                f"| Preset Per-Detector `a` | `{pr_ap}` | `{pr_d}` |",
                "",
            ]
        )
    for group_key, block in summary.items():
        if not isinstance(block, Mapping) or "count" not in block:
            continue
        subs = ", ".join(
            f"{f.title()}={_fmt(block.get(f'mean_preset_ap_{f}'))}"
            for f in sub_fields
            if block.get(f"mean_preset_ap_{f}") is not None
        )
        sub_txt = f" ({subs})" if subs else ""
        p_str = (
            f"`{_fmt(block.get('mean_pure_ap_a1'))}` (`{_fmt(block.get('mean_delta_pure'), True)}`)"
        )
        pr_str = (
            f"`{_fmt(block.get('mean_preset_ap'))}` "
            f"(`{_fmt(block.get('mean_preset_delta'), True)}`){sub_txt}"
        )
        fx_a = block.get("global_fixed_alpha")
        fx_ap = _fmt(block.get("mean_ap_at_global_alpha"))
        lines.append(
            f"- **`{group_key}`** (`n={block['count']}`): "
            f"Raw=`{_fmt(block.get('mean_raw_ap'))}`, Pure(1.0)={p_str}, "
            f"Preset={pr_str}, Fixed(`a={fx_a}`)=`{fx_ap}`, "
            f"Best=`{_fmt(block.get('mean_best_ap'))}`, "
            f"Oracle=`{_fmt(block.get('mean_oracle_ap'))}`"
        )
    return lines


def format_rerank_markdown(report: Mapping[str, Any]) -> str:
    """Render a GFM Markdown table covering GraspNet-1B or GraspClutter6D metrics."""
    ds = str(report.get("dataset", "graspnet1b"))
    sub_fields = (
        ("table", "bin", "shelf") if ds == "graspclutter6d" else ("seen", "similar", "novel")
    )
    sub_headers = " | ".join(f.title() for f in sub_fields)
    sub_align = " | ".join("---:" for _ in sub_fields)
    header_cols = (
        "| Detector | Role | Scenes | Raw AP | Pure (`1.0`) | Preset `a` | Preset AP | "
        f"Fixed (`0.5`) | Best `a*` | Best AP | Oracle | {sub_headers} |"
    )
    sep_cols = (
        "| :--- | :---: | :---: | ---: | ---: | :---: | ---: | "
        f"---: | :---: | ---: | ---: | {sub_align} |"
    )
    lines = [
        f"# GenRe Benchmark Report — `{report['scorer']}` "
        f"(`{ds}` / `{report['camera']}`, backend=`{report['backend']}`)",
        "",
        header_cols,
        sep_cols,
    ]
    for r in report["detectors"]:
        sub_vals = " | ".join(_fmt(r.get(f"best_ap_{f}")) for f in sub_fields)
        lines.append(
            f"| `{r['detector']}` | {r['role']} | {r['num_scenes']} | {_fmt(r['raw_ap'])} | "
            f"{_fmt(r['pure_ap_a1'])} | {_fmt_alpha(r['preset_alpha'])} | {_fmt(r['preset_ap'])} | "
            f"{_fmt(r['ap_a05'])} | `{r['best_alpha']:g}` | {_fmt(r['best_ap'])} | "
            f"{_fmt(r['oracle_ap'])} | {sub_vals} |"
        )
    lines.extend(_format_summary_lines(report, sub_fields))
    return "\n".join(lines) + "\n"


def save_rerank_report(report: Mapping[str, Any], output_prefix: str | Path) -> dict[str, Path]:
    """Write `<prefix>.json`, `<prefix>.md`, and `<prefix>.csv` report artifacts."""
    p = Path(output_prefix)
    base = p.with_suffix("") if p.suffix in (".json", ".md", ".csv") else p
    base.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{base}.json")
    md_path = Path(f"{base}.md")
    csv_path = Path(f"{base}.csv")

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(format_rerank_markdown(report), encoding="utf-8")

    ds = str(report.get("dataset", "graspnet1b"))
    sub_fields = (
        ("table", "bin", "shelf") if ds == "graspclutter6d" else ("seen", "similar", "novel")
    )
    alpha_keys = [_alpha_key(float(a)) for a in report.get("alphas", [])]
    dynamic_cols = {f"ap_a{ak}" for ak in alpha_keys}
    fieldnames = [
        "detector",
        "dataset",
        "camera",
        "role",
        "num_scenes",
        "raw_ap",
        "pure_ap_a1",
        "delta_pure",
        "ap_a05",
        "delta_a05",
        "preset_alpha",
        "preset_ap",
        "preset_delta",
        "transfer_alpha",
        "transfer_ap",
        "transfer_delta",
        "best_alpha",
        "best_ap",
        "delta_best",
        "oracle_ap",
        *[f"preset_ap_{f}" for f in sub_fields],
        *[f"best_ap_{f}" for f in sub_fields],
        *[f"ap_a{ak}" for ak in alpha_keys],
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in report.get("detectors", []):
            flat = {k: r.get(k) for k in fieldnames if k not in dynamic_cols}
            for ak in alpha_keys:
                flat[f"ap_a{ak}"] = r.get("alpha_ap", {}).get(ak)
            writer.writerow(flat)
    return {"json": json_path, "md": md_path, "csv": csv_path}
