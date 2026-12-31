"""Hugging Face Dataset Card and Model Card generators for GenRe Hub releases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .schema import (
    DEFAULT_HF_DATASET_REPO,
    DEFAULT_HF_MODEL_REPO,
    LICENSE_ID,
    LICENSE_SPDX,
    ModelEntry,
    format_bytes,
    format_gb_decimal,
    manifest_relpath,
    release_model_entries,
    sdf_archive_relpath,
)

_PAPER_CITATION_LINES: tuple[str, ...] = (
    "## Paper & Citation",
    "",
    "Paper: [arXiv:2612.38039](https://arxiv.org/abs/2612.38039)",
    "",
    "```bibtex",
    "@article{yuan2026genre,",
    "  title   = {Towards Generalist 6-DoF Grasp Quality Estimation via Equivariant "
    "Heterogeneous Graph Networks},",
    "  author  = {Yuan, Jibao and Zhao, Zixiang and Xu, Wensong and Xu, Chao "
    "and Chen, Xieyuanli and Chen, Longwen and Cheng, Chuang and Chen, Shaofei},",
    "  journal = {arXiv preprint arXiv:2612.38039},",
    "  year    = {2026},",
    "  url     = {https://arxiv.org/abs/2612.38039}",
    "}",
    "```",
    "",
)


def _card_frontmatter(
    *,
    pretty_name: str,
    tags: Sequence[str],
    extra_lines: Sequence[str] = (),
) -> list[str]:
    return [
        "---",
        "license: other",
        f"license_name: {LICENSE_ID.lower()}",
        "license_link: LICENSE",
        f"spdx_license_identifier: {LICENSE_SPDX}",
        f'pretty_name: "{pretty_name}"',
        "language:",
        "- en",
        *extra_lines,
        "tags:",
        *(f"- {tag}" for tag in tags),
        "---",
        "",
    ]


def _render_dataset_stats_table(manifests: Mapping[str, Mapping[str, Any]]) -> list[str]:
    rows = [
        "## Packaged Archive Summary",
        "",
        "| Dataset | Archives | Files | Tar Size | Unpacked Size |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for ds_name in sorted(manifests):
        totals = dict(manifests[ds_name].get("totals") or {})
        rows.append(
            f"| `{ds_name}` | {int(totals.get('num_archives', 0))} | "
            f"{int(totals.get('total_files', 0)):,} | "
            f"{format_gb_decimal(totals.get('total_tar_bytes', 0))} | "
            f"{format_gb_decimal(totals.get('total_unpacked_bytes', 0))} |"
        )
    rows.append("")
    return rows


def render_dataset_card(
    manifests: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    repo_id: str = DEFAULT_HF_DATASET_REPO,
) -> str:
    """Render the unified dual-dataset Hugging Face Dataset Card (`README.md`)."""
    lines = _card_frontmatter(
        pretty_name="GenRe-Datasets: GraspNet-1B & GraspClutter6D Candidate and L1 Label Benchmark",
        tags=(
            "robotics",
            "6dof-grasp",
            "grasp-detection",
            "grasp-reranking",
            "graspnet-1billion",
            "graspclutter6d",
            "point-cloud",
            "force-closure",
            "arxiv:2612.38039",
        ),
        extra_lines=("task_categories:", "- robotics"),
    )
    lines.extend(
        [
            "# GenRe-Datasets",
            "",
            (
                f"**`{repo_id}`** is the official Hugging Face dataset repository for **GenRe**, "
                "hosting ready-to-use uncompressed `.tar` archives for two benchmarks under one "
                "repository: **`graspnet1b/`** and **`graspclutter6d/`**."
            ),
            "",
            "## Repository Layout",
            "",
            "```text",
            f"{repo_id}/",
            "├── README.md",
            "├── graspnet1b/",
            f"│   ├── {manifest_relpath('graspnet1b').removeprefix('graspnet1b/')}",
            f"│   ├── {sdf_archive_relpath('graspnet1b').removeprefix('graspnet1b/')}"
            "          # 88 object SDF caches (.pkl)",
            "│   ├── candidates/<det>_<cam>_<split>.tar"
            "  # train: 100 scenes, test: 90 scenes (256 frames/scene)",
            "│   └── labels/<det>_<cam>_<split>.tar"
            "      # train: 100 scenes, test: 90 scenes (L1 force-closure)",
            "└── graspclutter6d/",
            f"    ├── {manifest_relpath('graspclutter6d').removeprefix('graspclutter6d/')}",
            f"    ├── {sdf_archive_relpath('graspclutter6d').removeprefix('graspclutter6d/')}"
            "      # 200 object SDF caches (.pkl)",
            "    ├── candidates/<det>_<cam>_<split>.tar"
            "  # train: 413 scenes, test: 235 scenes (80 Table / 79 Bin / 76 Shelf)",
            "    └── labels/<det>_<cam>_<split>.tar"
            "      # train: 413 scenes, test: 235 scenes (L1 force-closure)",
            "```",
            "",
        ]
    )
    if manifests:
        lines.extend(_render_dataset_stats_table(manifests))
    lines.extend(
        [
            "## Quick Start",
            "",
            "```bash",
            "# GraspNet-1B (preview offline, then fetch)",
            "genre fetch --dataset graspnet1b --protocol realsense_generalist "
            "--include-unseen --dry-run",
            "genre fetch --dataset graspnet1b --protocol realsense_generalist "
            "--include-unseen --clean-cache",
            "",
            "# GraspClutter6D Cross-Object evaluation shards, L1 labels, + 200-object SDF cache",
            "genre fetch --dataset graspclutter6d --camera realsense "
            "--components sdf,candidates,labels",
            "",
            "# Lightweight non-RGB GraspNet-1B raw scene observations",
            "genre fetch --dataset graspnet1b --camera realsense --components raw",
            "",
            "# Official raw GraspClutter6D scenes (all 4 cameras: realsense/kinect/d415/zivid)",
            "genre fetch --dataset graspclutter6d --components raw --split test --clean-cache",
            "",
            "# Optional Hugging Face mirror endpoint",
            "HF_ENDPOINT=https://hf-mirror.com genre fetch --dataset graspnet1b --components sdf",
            "```",
            "",
            "## Data Schema & Integrity Verification",
            "",
            "- **Candidate Shards (`*.npz`)**: `grasps` (`float32[M, 17]`) and `offsets` "
            "(`int32[F + 1]`, `F=256` for GraspNet-1B, `F=13` for GraspClutter6D). Scorers use "
            "pure 15-D geometry `grasps[:, 1:16]`, stripping detector score and object ID.",
            "- **Label Shards (`*.npz`, GraspNet-1B & GraspClutter6D)**: `mu_min`, `collision`, "
            "`empty`, `object_id`, plus L1 fields `mu_exact`, `collision_type`, `collision_pts`, "
            "and `closed_width` (for GraspClutter6D, `object_id` stores per-frame instance index "
            "`0..num_models-1` and `-1` for background-filtered grasps).",
            "- **Integrity Verification**: Every archive is verified using exact archive member "
            "lists, expected shard counts, exact byte sizes (`tar_size_bytes`, `unpacked_bytes`, "
            "per-file `size_bytes`), `tarfile` readability, and `.npz`/`.pkl` structural checks.",
            "",
            *_PAPER_CITATION_LINES,
            "## License",
            "",
            f"Released under **`{LICENSE_ID}`** (`{LICENSE_SPDX}`). Upstream GraspNet-1Billion, "
            "GraspClutter6D, and detector repositories remain governed by their original terms.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_model_table(
    entries: Sequence[ModelEntry],
    meta_by_rel: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    rows = [
        "| Protocol | Model | Camera | Repository Path | Source Run / File | "
        "Size | State Keys | Notes |",
        "| :--- | :--- | :---: | :--- | :--- | ---: | ---: | :--- |",
    ]
    for entry in entries:
        info = meta_by_rel.get(entry.relpath, {})
        size_str = format_bytes(int(info["size_bytes"])) if "size_bytes" in info else "-"
        keys_str = str(int(info["strict_keys_count"])) if "strict_keys_count" in info else "-"
        note = entry.note or "-"
        rows.append(
            f"| `{entry.protocol}` | `{entry.model}` | `{entry.camera}` | "
            f"`{entry.relpath}` | `{entry.source_relpath}` | {size_str} | {keys_str} | {note} |"
        )
    return rows


def render_model_card(
    entries: Sequence[ModelEntry] | None = None,
    *,
    manifest: Mapping[str, Any] | None = None,
    repo_id: str = DEFAULT_HF_MODEL_REPO,
) -> str:
    """Render the 46-checkpoint Hugging Face Model Card (`README.md`)."""
    catalog = list(entries) if entries is not None else release_model_entries()
    meta_by_rel: dict[str, Mapping[str, Any]] = {}
    if manifest is not None:
        for item in manifest.get("entries") or []:
            if isinstance(item, Mapping) and "relpath" in item:
                meta_by_rel[str(item["relpath"])] = item

    n_gen = sum(1 for e in catalog if e.protocol == "generalist")
    n_zs = sum(1 for e in catalog if e.protocol == "zeroshot")
    total_bytes = sum(int(m.get("size_bytes", 0)) for m in meta_by_rel.values())
    size_clause = f" ({format_bytes(total_bytes)} total)" if total_bytes > 0 else ""

    lines = _card_frontmatter(
        pretty_name="GenRe-Models: 46 Pretrained 6-DoF Grasp Quality Scorers",
        tags=(
            "robotics",
            "6dof-grasp",
            "grasp-reranking",
            "gehgn",
            "graspnet-1billion",
            "pytorch",
            "arxiv:2612.38039",
        ),
        extra_lines=("library_name: pytorch",),
    )
    lines.extend(
        [
            "# GenRe-Models",
            "",
            (
                f"**`{repo_id}`** distributes all **{len(catalog)} pretrained GenRe scorer "
                f"checkpoints**{size_clause}: **{n_gen} `generalist`** checkpoints "
                f"(18 neural scorers × RealSense & Kinect) and **{n_zs} `zeroshot`** checkpoints "
                "(5 scorers × RealSense & Kinect)."
            ),
            "",
            "> **Note on `pointnetgpd_kinect_generalist.pt`:** "
            "This checkpoint uses the BatchNorm-recalibrated weights sourced from "
            "`pointnetgpd_kn_80ep/checkpoints/final_bn_recal.pt`. All other 45 checkpoints are "
            "sourced from `final.pt`.",
            "",
            "## Quick Start",
            "",
            "```bash",
            "# Fetch GE-HGN generalist weights for both cameras",
            "genre fetch --models gehgn --camera both --model-protocol generalist",
            "",
            "# Fetch all zero-shot checkpoints for RealSense",
            "genre fetch --camera realsense --model-protocol zeroshot",
            "",
            "# Preview all 46 checkpoints without network calls",
            "genre fetch --camera both --model-protocol all --dry-run",
            "```",
            "",
            f"## Complete Checkpoint Table ({len(catalog)} Checkpoints)",
            "",
        ]
    )
    lines.extend(_render_model_table(catalog, meta_by_rel))
    lines.extend(
        [
            "",
            "## Integrity Verification",
            "",
            "Every released checkpoint is verified structurally (`torch.load` state-dict mapping "
            "check, `strict_keys_count`, tensor element counts) and by exact file byte sizes in "
            "`metadata/models_manifest.json`.",
            "",
            *_PAPER_CITATION_LINES,
            "## License",
            "",
            f"Released under **`{LICENSE_ID}`** (`{LICENSE_SPDX}`).",
            "",
        ]
    )
    return "\n".join(lines)
