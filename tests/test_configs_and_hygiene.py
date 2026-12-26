"""Check the exact release inventory and scan source files for excluded content."""

import os
import re
import shutil
import subprocess
from pathlib import PurePosixPath
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from genre.core import paths
from genre.core.paths import CONFIGS_DIR, REPO_ROOT, THIRD_PARTY_DIR
from genre.hub import packager

MODEL_NAMES = {
    "edge_grasp",
    "gehgn",
    "generalizing_grasp",
    "giga",
    "gpd",
    "gpg_antipodal",
    "gpnet",
    "grare",
    "graspgen",
    "gtg2",
    "l2g",
    "mscq_opnet",
    "neugraspnet",
    "pointnetgpd",
    "regnet",
    "se3_dif",
    "sixdof_graspnet",
    "vgn",
    "vn_edge_grasp",
}
DETECTOR_NAMES = {
    "6dof_graspnet",
    "contact_graspnet",
    "edge_grasp",
    "eg",
    "fgc",
    "finegrasp",
    "giga",
    "gn",
    "gpg",
    "graspgen",
    "gsnet",
    "hggd",
    "rgb_matters",
    "rngnet",
    "sbg",
    "se3_dif",
    "vgn",
    "vn_edge_grasp",
    "zerograsp",
}


def _exact_yaml_set(section: str, names: set[str]):
    directory = CONFIGS_DIR / section
    paths = sorted(
        path for path in directory.rglob("*") if path.is_file() and path.suffix in {".yaml", ".yml"}
    )
    assert {path.relative_to(directory).as_posix() for path in paths} == {
        f"{name}.yaml" for name in names
    }
    return {path.stem: yaml.safe_load(path.read_text(encoding="utf-8")) for path in paths}


def test_model_configs_are_exactly_the_release_scorers():
    for name, config in _exact_yaml_set("models", MODEL_NAMES).items():
        assert config["name"] == config["scorer"] == name


def test_detector_configs_are_exactly_the_verified_set_with_inline_alphas():
    for name, config in _exact_yaml_set("detectors", DETECTOR_NAMES).items():
        assert config["name"] == name
        alpha = config["default_alpha"]
        assert type(alpha) in (int, float) and alpha == 0.9, name
        assert config["conda_env"] and config["conda_env"].strip().lower() != "grare", name
        status = f"{config.get('status', '')} {config.get('status_note', '')}"
        assert "deferred" not in status.lower(), name


def test_protocol_configs_are_the_four_80_epoch_presets():
    names = {
        f"{cam}_{mode}" for cam in ("realsense", "kinect") for mode in ("generalist", "zeroshot")
    }
    for name, config in _exact_yaml_set("protocols", names).items():
        assert config["name"] == name and config["camera"] == name.split("_")[0]
        assert config["training"]["epochs"] == 80, name


def test_resolve_configs_dir_skips_repo_directory_without_paths_yaml(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    prefix = tmp_path / "env"
    installed_configs = prefix / "share/genre/configs"
    installed_configs.mkdir(parents=True)
    (installed_configs / "paths.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.setattr(paths, "sys", SimpleNamespace(prefix=str(prefix)))

    assert paths._resolve_configs_dir() == installed_configs


def test_resolve_license_file_checks_repo_and_wheel_share(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    prefix = tmp_path / "env"
    installed_license = prefix / "share/genre/LICENSE"
    installed_license.parent.mkdir(parents=True)
    installed_license.write_text("Wheel license\n", encoding="utf-8")
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.setattr(paths, "sys", SimpleNamespace(prefix=str(prefix)))

    assert paths.resolve_license_file() == installed_license

    repo_license = repo / "LICENSE"
    repo_license.write_text("Repository license\n", encoding="utf-8")
    assert paths.resolve_license_file() == repo_license


def test_packager_copy_license_rejects_missing_license(tmp_path, monkeypatch):
    monkeypatch.setattr(packager, "resolve_license_file", lambda: None)
    with pytest.raises(FileNotFoundError, match="LICENSE"):
        packager._copy_license(tmp_path)
    assert not (tmp_path / "LICENSE").exists()


def test_release_license_is_mitnc():
    license_lines = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()
    assert license_lines[0].endswith("(MITNC-1.0)")
    assert "SPDX-License-Identifier: LicenseRef-MITNC-1.0" in license_lines
    assert "Copyright (c) 2026 GenRe contributors" in license_lines


@pytest.mark.parametrize(
    "asset",
    [
        "grasp_diffusion/se3dif/models/points/UniformPts.npy",
        "pytorch_6dof-graspnet/gripper_control_points/panda.npy",
    ],
)
def test_vendored_numpy_assets_are_loadable(asset):
    points = np.load(THIRD_PARTY_DIR / asset, allow_pickle=False)
    assert points.size > 0 and np.isfinite(points).all()


def test_vendored_tree_has_no_bytecode_cache():
    if shutil.which("git") is None:
        pytest.skip("Git is required to inspect tracked files")
    result = subprocess.run(
        ["git", "ls-files", "-z", "--", THIRD_PARTY_DIR.relative_to(REPO_ROOT).as_posix()],
        cwd=REPO_ROOT,
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        check=False,
    )
    if result.returncode and b"not a git repository" in result.stderr:
        pytest.skip("The source tree is not a Git checkout")
    result.check_returncode()
    paths = map(PurePosixPath, map(os.fsdecode, filter(None, result.stdout.split(b"\0"))))
    offenders = [
        path.as_posix()
        for path in paths
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}
    ]
    assert not offenders, f"Tracked vendored bytecode: {offenders}"


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param(rb"/(?:home/[\w.-]+|root/gpufree-data)(?=/|\b)", id="personal-paths"),
        pytest.param(rb"-p[\s'\",]+no:launch[\w.*-]*", id="ros2-pytest-flags"),
        pytest.param(rb"sha[-_ ]?" + str(256).encode("ascii"), id="disallowed-digest"),
    ],
)
def test_release_text_is_clean(pattern):
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
    )
    offenders = []
    for name in filter(None, names.split(b"\0")):
        path = REPO_ROOT / os.fsdecode(name)
        if path.is_symlink():
            contents = os.fsencode(os.readlink(path))
        elif path.is_file():
            contents = path.read_bytes()
        else:
            continue
        if b"\0" in contents:
            continue
        for line_no, line in enumerate(contents.splitlines(), 1):
            if re.search(pattern, line, flags=re.IGNORECASE):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_no}")
    assert not offenders, "\n".join(offenders)


def test_no_genre_python_files_ignored_by_git():
    if shutil.which("git") is None:
        pytest.skip("Git is required to inspect ignored files")
    result = subprocess.run(
        ["git", "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", "genre"],
        cwd=REPO_ROOT,
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        check=False,
    )
    if result.returncode and b"not a git repository" in result.stderr:
        pytest.skip("The source tree is not a Git checkout")
    result.check_returncode()
    ignored_py = [
        os.fsdecode(item)
        for item in filter(None, result.stdout.split(b"\0"))
        if os.fsdecode(item).endswith(".py")
    ]
    assert not ignored_py, f"Python source files under genre/ ignored by .gitignore: {ignored_py}"
