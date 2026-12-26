"""Path B onboarding scaffold generating a detector YAML spec and `BaseSceneRunner` template."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from genre.core.paths import REPO_ROOT, normalize_camera
from genre.core.registry import validate_alpha

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _class_name(detector_name: str) -> str:
    return "".join(part.capitalize() for part in detector_name.split("_")) + "Runner"


def _render_yaml(
    *,
    name: str,
    display_name: str,
    cameras: tuple[str, ...],
    conda_env: str,
    default_alpha: float,
) -> str:
    cam_list = ", ".join(cameras)
    safe_display = display_name.replace('"', '\\"')
    return (
        f"name: {name}\n"
        f'display_name: "{safe_display}"\n'
        "tier: 2\n"
        f"cameras: [{cam_list}]\n"
        "datasets: [graspnet1b, graspclutter6d]\n"
        f"default_alpha: {default_alpha}\n"
        f"conda_env: {conda_env}\n"
        f"runner: genre/detectors/adapters/{name}_runner.py\n"
        'repo_url: ""\n'
        'repo_dir: ""\n'
        "setup: {}\n"
        "checkpoints: {}\n"
        "infer_defaults:\n"
        "  max_grasps: 256\n"
        'status_note: "Custom detector scaffold"\n'
    )


def _render_runner(name: str) -> str:
    cls_name = _class_name(name)
    return (
        f'"""GenRe managed scene runner for `{name}`."""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import numpy as np\n"
        "\n"
        "from genre.core.pose import build_grasp_array\n"
        "from genre.detectors.base import BaseSceneRunner\n"
        "\n"
        "\n"
        f"class {cls_name}(BaseSceneRunner):\n"
        f'    """Template in-env runner for `{name}`; replace stubs with detector inference."""\n'
        "\n"
        "    def self_check(self) -> None:\n"
        "        super().self_check()\n"
        "\n"
        "    def load_model(self) -> None:\n"
        f'        raise NotImplementedError("Load frozen `{name}` model in eval mode.")\n'
        "\n"
        "    def predict_frame(self, scene_id: int, frame_id: int) -> np.ndarray:\n"
        "        del scene_id, frame_id\n"
        "        return build_grasp_array(\n"
        "            scores=np.zeros((0,), dtype=np.float32),\n"
        "            widths=np.zeros((0,), dtype=np.float32),\n"
        "            rotations=np.zeros((0, 3, 3), dtype=np.float32),\n"
        "            translations=np.zeros((0, 3), dtype=np.float32),\n"
        "        )\n"
        "\n"
        "\n"
        'if __name__ == "__main__":\n'
        f"    {cls_name}.cli_main()\n"
    )


def scaffold_detector(
    name: str,
    *,
    display_name: str | None = None,
    cameras: Sequence[str] = ("realsense", "kinect"),
    conda_env: str = "genre",
    default_alpha: float = 0.9,
    output_root: str | Path | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Create `configs/detectors/<name>.yaml` and `genre/detectors/adapters/<name>_runner.py`."""
    det = name.strip().lower()
    if not _NAME_RE.match(det):
        raise ValueError(
            f"Invalid detector name {name!r}; use lowercase letters, digits, and underscores."
        )
    cams = tuple(dict.fromkeys(normalize_camera(c) for c in cameras))
    if not cams:
        raise ValueError("At least one camera must be specified.")
    alpha = validate_alpha(default_alpha, context=f"{det}.default_alpha")
    label = display_name.strip() if display_name and display_name.strip() else det

    root = Path(output_root) if output_root is not None else REPO_ROOT
    yaml_path = root / "configs" / "detectors" / f"{det}.yaml"
    runner_path = root / "genre" / "detectors" / "adapters" / f"{det}_runner.py"

    existing = [p for p in (yaml_path, runner_path) if p.exists()]
    if existing and not force:
        joined = ", ".join(str(p) for p in existing)
        raise FileExistsError(
            f"Refusing to overwrite existing file(s) without force=True: {joined}"
        )

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    runner_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        _render_yaml(
            name=det, display_name=label, cameras=cams, conda_env=conda_env, default_alpha=alpha
        ),
        encoding="utf-8",
    )
    runner_path.write_text(_render_runner(det), encoding="utf-8")
    return {"config": yaml_path, "runner": runner_path}
