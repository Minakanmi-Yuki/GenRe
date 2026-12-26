"""GraspClutter6D backend (413 train + 235 Cross-Object test: 80 table / 79 bin / 76 shelf)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from genre.core.paths import GRASPCLUTTER6D_CAMERAS, normalize_camera
from genre.core.registry import register_dataset
from genre.core.types import DataCheckIssue, DataCheckReport, DatasetSpec

from .base import BaseDatasetBackend
from .graspnet1b import _CANDIDATE_NPZ_KEYS, _LABEL_NPZ_KEYS, _is_valid_npz
from .obs import FrameObservation, load_frame_observation

_GC6D_FRAMES_PER_SCENE = 13
_GC6D_NUM_OBJECTS = 200

_GC6D_TABLE_SCENES: tuple[int, ...] = (
    199,
    200,
    203,
    204,
    205,
    207,
    208,
    211,
    212,
    215,
    216,
    217,
    219,
    220,
    223,
    224,
    225,
    227,
    228,
    231,
    232,
    235,
    236,
    237,
    239,
    240,
    243,
    244,
    247,
    248,
    251,
    252,
    255,
    256,
    259,
    260,
    263,
    264,
    267,
    268,
    271,
    272,
    275,
    276,
    279,
    280,
    281,
    283,
    284,
    287,
    288,
    291,
    292,
    295,
    296,
    354,
    356,
    358,
    359,
    360,
    361,
    362,
    364,
    365,
    366,
    367,
    368,
    369,
    370,
    371,
    373,
    374,
    375,
    376,
    377,
    378,
    379,
    380,
    381,
    382,
)
_GC6D_BIN_SCENES: tuple[int, ...] = (
    2,
    3,
    6,
    7,
    8,
    10,
    11,
    14,
    15,
    16,
    18,
    19,
    22,
    23,
    24,
    26,
    27,
    30,
    31,
    34,
    35,
    38,
    39,
    42,
    43,
    46,
    47,
    48,
    50,
    51,
    54,
    55,
    58,
    59,
    62,
    63,
    64,
    66,
    67,
    70,
    71,
    74,
    75,
    78,
    79,
    82,
    83,
    86,
    87,
    90,
    91,
    94,
    95,
    98,
    99,
    298,
    299,
    300,
    301,
    302,
    303,
    304,
    305,
    306,
    307,
    308,
    309,
    311,
    312,
    313,
    315,
    316,
    317,
    319,
    320,
    321,
    322,
    324,
    325,
)
_GC6D_SHELF_SCENES: tuple[int, ...] = (
    102,
    103,
    104,
    106,
    107,
    108,
    110,
    111,
    114,
    115,
    118,
    119,
    122,
    123,
    126,
    127,
    128,
    130,
    131,
    134,
    135,
    136,
    138,
    139,
    140,
    142,
    143,
    144,
    146,
    147,
    149,
    150,
    153,
    154,
    157,
    158,
    161,
    162,
    165,
    166,
    169,
    170,
    173,
    174,
    177,
    178,
    181,
    182,
    185,
    186,
    189,
    190,
    193,
    194,
    330,
    331,
    333,
    334,
    335,
    336,
    337,
    338,
    339,
    340,
    341,
    342,
    343,
    344,
    345,
    346,
    347,
    348,
    349,
    350,
    351,
    352,
)

_GC6D_TRAIN_SCENES: tuple[int, ...] = (
    5,
    9,
    13,
    17,
    21,
    25,
    29,
    33,
    41,
    45,
    49,
    57,
    61,
    65,
    73,
    77,
    81,
    89,
    93,
    97,
    105,
    109,
    113,
    117,
    125,
    129,
    133,
    137,
    145,
    148,
    152,
    156,
    164,
    168,
    172,
    176,
    184,
    188,
    192,
    196,
    214,
    218,
    222,
    226,
    230,
    238,
    242,
    246,
    250,
    254,
    258,
    262,
    266,
    270,
    274,
    278,
    282,
    286,
    290,
    294,
    297,
    310,
    314,
    318,
    323,
    326,
    327,
    328,
    329,
    332,
    353,
    355,
    357,
    363,
    372,
    383,
    384,
    385,
    386,
    387,
    388,
    389,
    390,
    391,
    392,
    393,
    394,
    395,
    396,
    397,
    398,
    399,
    400,
    401,
    402,
    403,
    404,
    405,
    406,
    407,
    408,
    409,
    410,
    411,
    412,
    413,
    414,
    415,
    416,
    417,
    418,
    419,
    420,
    421,
    422,
    423,
    424,
    425,
    426,
    427,
    428,
    429,
    430,
    431,
    432,
    433,
    434,
    435,
    436,
    437,
    438,
    439,
    440,
    441,
    442,
    443,
    444,
    445,
    446,
    447,
    448,
    449,
    450,
    451,
    452,
    453,
    454,
    455,
    456,
    457,
    458,
    459,
    460,
    461,
    462,
    463,
    464,
    465,
    466,
    467,
    468,
    469,
    470,
    471,
    472,
    473,
    474,
    475,
    476,
    477,
    478,
    479,
    480,
    481,
    482,
    483,
    484,
    485,
    486,
    487,
    488,
    490,
    494,
    498,
    502,
    506,
    512,
    514,
    515,
    517,
    519,
    525,
    531,
    535,
    537,
    538,
    540,
    544,
    551,
    553,
    555,
    558,
    560,
    562,
    574,
    576,
    577,
    579,
    581,
    583,
    585,
    595,
    597,
    602,
    604,
    614,
    616,
    618,
    623,
    625,
    636,
    637,
    638,
    640,
    652,
    675,
    676,
    677,
    678,
    679,
    680,
    681,
    682,
    683,
    684,
    685,
    686,
    687,
    688,
    689,
    690,
    691,
    692,
    693,
    694,
    695,
    696,
    697,
    698,
    699,
    700,
    701,
    702,
    703,
    704,
    705,
    706,
    707,
    708,
    709,
    710,
    711,
    712,
    713,
    714,
    715,
    764,
    765,
    766,
    767,
    768,
    769,
    770,
    771,
    772,
    773,
    774,
    775,
    776,
    777,
    778,
    779,
    780,
    781,
    782,
    783,
    784,
    785,
    786,
    787,
    788,
    789,
    790,
    791,
    792,
    793,
    794,
    795,
    796,
    797,
    798,
    799,
    800,
    801,
    802,
    803,
    804,
    805,
    806,
    807,
    808,
    809,
    810,
    811,
    812,
    813,
    814,
    815,
    816,
    817,
    818,
    819,
    820,
    821,
    822,
    823,
    824,
    825,
    826,
    827,
    828,
    829,
    830,
    831,
    832,
    833,
    834,
    835,
    836,
    837,
    838,
    839,
    840,
    841,
    842,
    843,
    844,
    845,
    846,
    847,
    848,
    849,
    850,
    851,
    852,
    853,
    854,
    855,
    856,
    857,
    858,
    859,
    860,
    861,
    862,
    863,
    864,
    865,
    866,
    867,
    868,
    869,
    870,
    871,
    872,
    873,
    874,
    875,
    876,
    877,
    878,
    879,
    880,
    881,
    882,
    883,
    884,
    885,
    886,
    887,
    888,
    889,
    890,
    891,
    892,
    893,
    894,
    895,
    896,
    897,
    898,
    899,
    900,
    901,
    902,
    903,
    904,
    905,
    906,
    907,
    908,
    909,
    910,
)

GC6D_ENV_SPLITS: dict[str, tuple[int, ...]] = {
    "train": _GC6D_TRAIN_SCENES,
    "table": _GC6D_TABLE_SCENES,
    "bin": _GC6D_BIN_SCENES,
    "shelf": _GC6D_SHELF_SCENES,
    "test": tuple(sorted((*_GC6D_TABLE_SCENES, *_GC6D_BIN_SCENES, *_GC6D_SHELF_SCENES))),
}
GC6D_SCENE_ENV_MAP: dict[int, str] = {
    **{sid: "table" for sid in _GC6D_TABLE_SCENES},
    **{sid: "bin" for sid in _GC6D_BIN_SCENES},
    **{sid: "shelf" for sid in _GC6D_SHELF_SCENES},
}


def _format_missing_sample(ids: list[int], limit: int = 5) -> str:
    head = ", ".join(f"{sid:06d}" for sid in ids[:limit])
    return f"{head}, ..." if len(ids) > limit else head


def _resolve_gc6d_candidate_path(
    cand_dir: Path,
    scene_id: int,
) -> Path:
    p4 = cand_dir / f"scene_{scene_id:04d}.npz"
    if p4.is_file():
        return p4
    return cand_dir / f"scene_{scene_id:06d}.npz"


@register_dataset("graspclutter6d")
class GraspClutter6DBackend(BaseDatasetBackend):
    """Registered backend for GraspClutter6D (413 train + 235 Cross-Object test)."""

    spec = DatasetSpec(
        name="graspclutter6d",
        display_name="GraspClutter6D (Cross-Object)",
        cameras=GRASPCLUTTER6D_CAMERAS,
        splits=("train", "test", "table", "bin", "shelf"),
        frames_per_scene=_GC6D_FRAMES_PER_SCENE,
        supports_training=True,
        supports_oracle=True,
    )

    def scene_ids(self, split: str = "test") -> list[int]:
        key = split.strip().lower()
        if key not in GC6D_ENV_SPLITS:
            raise ValueError(
                f"Unknown GraspClutter6D split {split!r}; expected one of {list(self.spec.splits)}."
            )
        return list(GC6D_ENV_SPLITS[key])

    def load_frame_observation(
        self,
        scene_id: int,
        frame_id: int,
        camera: str,
        *,
        scene_poses_cache: dict[Any, Any] | None = None,
    ) -> FrameObservation:
        """Load a native GC6D frame with zero instance mask for full-scene evaluation."""
        return load_frame_observation(
            scene_id,
            frame_id,
            camera,
            dataset="graspclutter6d",
            paths=self.paths,
            scene_poses_cache=scene_poses_cache,
            load_seg=False,
        )

    def _check_raw_scenes(
        self,
        cam: str,
        target_scenes: list[int],
        issues: list[DataCheckIssue],
        *,
        split: str = "test",
    ) -> int:
        from genre.kernels.ap_eval.gc6d import camera_to_img_offset

        scenes_root = self.paths.graspclutter6d_root / "scenes"
        if not scenes_root.is_dir():
            issues.append(
                DataCheckIssue(
                    severity="error",
                    scope="raw",
                    message=f"Missing GraspClutter6D scenes directory: {scenes_root}",
                    suggested_command=(
                        f"genre fetch --dataset graspclutter6d --split {split} --components raw"
                    ),
                )
            )
            return 0
        img_offset = camera_to_img_offset(cam)
        missing: list[int] = []
        present = 0
        for sid in target_scenes:
            sdir = scenes_root / f"{sid:06d}"
            depth_dir = sdir / "depth"
            has_core = (
                (sdir / "scene_gt.json").is_file()
                and (sdir / "scene_camera.json").is_file()
                and depth_dir.is_dir()
                and all(
                    (depth_dir / f"{fid * 4 + img_offset:06d}.png").is_file()
                    for fid in range(_GC6D_FRAMES_PER_SCENE)
                )
            )
            if has_core:
                present += 1
            else:
                missing.append(sid)
        if missing:
            issues.append(
                DataCheckIssue(
                    severity="error",
                    scope="raw",
                    message=(
                        f"Missing or incomplete {len(missing)}/{len(target_scenes)} "
                        f"GraspClutter6D {cam} raw scenes "
                        f"(e.g. {_format_missing_sample(missing)})."
                    ),
                    suggested_command=(
                        f"genre fetch --dataset graspclutter6d --camera {cam} "
                        f"--split {split} --components raw"
                    ),
                )
            )
        return present

    def check_assets(
        self,
        *,
        camera: str,
        detectors: Sequence[str],
        split: str = "test",
        require_labels: bool = False,
        require_sdf: bool = False,
        scenes: Sequence[int] | None = None,
    ) -> DataCheckReport:
        """Zero-hash structural preflight for GraspClutter6D scenes, shards, and SDF cache."""
        cam = normalize_camera(camera)
        target_scenes = (
            self.scene_ids(split) if scenes is None else sorted(set(int(s) for s in scenes))
        )
        issues: list[DataCheckIssue] = []

        shard_split = "train" if split.strip().lower() == "train" else "test"
        raw_present = self._check_raw_scenes(cam, target_scenes, issues, split=shard_split)
        cand_root = self.paths.dataset_candidates_dir("graspclutter6d")
        lbl_root = self.paths.dataset_labels_dir("graspclutter6d")
        det_summary: dict[str, dict[str, int]] = {}
        for det in detectors:
            det_dir = cand_root / det / cam / shard_split
            miss_cand = [
                sid
                for sid in target_scenes
                if not _is_valid_npz(
                    _resolve_gc6d_candidate_path(det_dir, sid), _CANDIDATE_NPZ_KEYS
                )
            ]
            if miss_cand:
                issues.append(
                    DataCheckIssue(
                        severity="error",
                        scope=f"candidates:{det}",
                        message=(
                            f"Missing or corrupt {len(miss_cand)}/{len(target_scenes)} GC6D "
                            f"candidate shards for {det}/{cam} "
                            f"(e.g. {_format_missing_sample(miss_cand)})."
                        ),
                        suggested_command=(
                            f"genre fetch --dataset graspclutter6d --camera {cam} "
                            f"--detectors {det} --split {shard_split}"
                        ),
                    )
                )
            det_info = {
                "candidates_present": len(target_scenes) - len(miss_cand),
                "candidates_missing": len(miss_cand),
            }
            if require_labels:
                lbl_dir = lbl_root / det / cam / shard_split
                miss_lbl = [
                    sid
                    for sid in target_scenes
                    if not _is_valid_npz(
                        _resolve_gc6d_candidate_path(lbl_dir, sid), _LABEL_NPZ_KEYS
                    )
                ]
                if miss_lbl:
                    issues.append(
                        DataCheckIssue(
                            severity="error",
                            scope=f"labels:{det}",
                            message=(
                                f"Missing or corrupt {len(miss_lbl)}/{len(target_scenes)} GC6D "
                                f"L1 label shards for {det}/{cam} "
                                f"(e.g. {_format_missing_sample(miss_lbl)})."
                            ),
                            suggested_command=(
                                f"genre fetch --dataset graspclutter6d --camera {cam} "
                                f"--detectors {det} --split {shard_split} --with-labels"
                            ),
                        )
                    )
                det_info["labels_present"] = len(target_scenes) - len(miss_lbl)
                det_info["labels_missing"] = len(miss_lbl)
            det_summary[det] = det_info

        sdf_present = False
        if require_sdf:
            sdf_dir = self.paths.dataset_sdf_cache_dir("graspclutter6d")
            sdf_present = sdf_dir.is_dir() and all(
                (p := sdf_dir / f"obj_{obj_id:06d}.pkl").is_file() and p.stat().st_size > 0
                for obj_id in range(1, _GC6D_NUM_OBJECTS + 1)
            )
            if not sdf_present:
                issues.append(
                    DataCheckIssue(
                        severity="error",
                        scope="sdf_cache",
                        message=f"Incomplete or missing GraspClutter6D SDF cache at {sdf_dir}",
                        suggested_command="genre fetch --dataset graspclutter6d --components sdf",
                    )
                )
        return DataCheckReport(
            dataset="graspclutter6d",
            camera=cam,
            issues=tuple(issues),
            summary={
                "split": split,
                "scene_count": len(target_scenes),
                "raw_scenes_present": raw_present,
                "detectors": det_summary,
                "sdf_cache_present": sdf_present,
            },
        )

    def evaluate_scores(
        self,
        *,
        detector: str,
        camera: str,
        scores_dir: Path | None,
        alphas: Sequence[float],
        scenes: Sequence[int] | None = None,
        workers: int = 8,
        split: str = "test",
    ) -> dict[str, Any]:
        """Evaluate GraspClutter6D AP across `alphas` via `genre.kernels.ap_eval.gc6d`."""
        from genre.kernels.ap_eval import gc6d as gc6d_eval

        cam = normalize_camera(camera)
        shard_split = "train" if split.strip().lower() == "train" else "test"
        target_scenes = self.scene_ids(split) if scenes is None else list(scenes)
        cand_dir = (
            self.paths.dataset_candidates_dir("graspclutter6d") / detector / cam / shard_split
        )
        scores_map = {} if scores_dir is None else {"scorer": Path(scores_dir)}
        raw_curves = gc6d_eval.evaluate_gc6d_suite(
            gc6d_root=self.paths.graspclutter6d_root,
            sdf_cache_dir=self.paths.dataset_sdf_cache_dir("graspclutter6d"),
            camera=cam,
            scene_ids=target_scenes,
            cand_dir=cand_dir,
            scores_root_by_est=scores_map,
            alphas=[float(a) for a in alphas],
            compute_oracle=False,
            workers=workers,
        )
        summary = gc6d_eval.summarize_gc6d_results(
            raw_curves, target_scenes, env_map=GC6D_SCENE_ENV_MAP
        )
        curves: dict[str, dict[str, Any]] = {
            curve_key: {
                "all": entry["ap_all"],
                "table": entry["ap_table"],
                "bin": entry["ap_bin"],
                "shelf": entry["ap_shelf"],
                "ap_04": entry["ap_04"],
                "ap_08": entry["ap_08"],
                "per_scene": entry["per_scene"],
            }
            for curve_key, entry in summary.items()
        }
        return {
            "dataset": "graspclutter6d",
            "detector": detector,
            "camera": cam,
            "num_scenes": len(target_scenes),
            "curves": curves,
        }
