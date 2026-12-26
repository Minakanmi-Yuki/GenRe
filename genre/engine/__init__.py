"""Training, sampling, fusion, inference, evaluation, oracle, and reporting engine."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .evaluator import (
        DEFAULT_SWEEP_ALPHAS,
        EvalOptions,
        evaluate_detectors_alphas,
        evaluate_l1_fast,
        evaluate_protocol,
        evaluate_scene_shard_alphas_l1,
    )
    from .fusion import (
        fuse_frame_scores,
        load_and_validate_scores,
        rerank_scene_shard,
        winsorized_zscore_1d,
    )
    from .inferencer import (
        ScoreOptions,
        save_score_shard,
        score_detector_scenes,
        score_detectors_frame_major,
    )
    from .losses import (
        CriterionConfig,
        FrameLabels,
        ScorerCriterion,
        SupervisionTargets,
        build_supervision_targets,
        build_supervision_targets_with_rank,
        group_balanced_mean,
        listmle_loss,
        ndcg_at_k,
        ndcg_at_k_tensor,
        quantize_mu_torch,
        ranknet_level_loss,
        resolve_mu_tensor,
    )
    from .oracle import (
        build_graspnet_oracle_scores,
        build_oracle_scores_for_scene,
        evaluate_oracle,
        oracle_frame_order,
    )
    from .report import (
        ReportContext,
        build_rerank_report,
        format_rerank_markdown,
        parse_detector_alphas_spec,
        save_rerank_report,
    )
    from .run_logger import (
        RunLogger,
        atomic_write_json,
        atomic_write_text,
        atomic_write_yaml,
        resolve_experiment_dir,
    )
    from .sampler import (
        FrameTrainingSample,
        MultiSourceScorerDataset,
        PhysicalFrameKey,
        PreloadedShardBank,
        SamplerConfig,
        SceneWindowBatchSampler,
        SynchronizedScorerDataset,
        WeightedMultiSourceBatchSampler,
        collate_frame_samples,
    )
    from .trainer import ScorerTrainer, TrainConfig, configure_obj_head_grad

_LAZY_EXPORTS: dict[str, str] = {
    "DEFAULT_SWEEP_ALPHAS": ".evaluator",
    "EvalOptions": ".evaluator",
    "evaluate_detectors_alphas": ".evaluator",
    "evaluate_l1_fast": ".evaluator",
    "evaluate_protocol": ".evaluator",
    "evaluate_scene_shard_alphas_l1": ".evaluator",
    "fuse_frame_scores": ".fusion",
    "load_and_validate_scores": ".fusion",
    "rerank_scene_shard": ".fusion",
    "winsorized_zscore_1d": ".fusion",
    "ScoreOptions": ".inferencer",
    "save_score_shard": ".inferencer",
    "score_detector_scenes": ".inferencer",
    "score_detectors_frame_major": ".inferencer",
    "CriterionConfig": ".losses",
    "FrameLabels": ".losses",
    "ScorerCriterion": ".losses",
    "SupervisionTargets": ".losses",
    "build_supervision_targets": ".losses",
    "build_supervision_targets_with_rank": ".losses",
    "group_balanced_mean": ".losses",
    "listmle_loss": ".losses",
    "ndcg_at_k": ".losses",
    "ndcg_at_k_tensor": ".losses",
    "quantize_mu_torch": ".losses",
    "ranknet_level_loss": ".losses",
    "resolve_mu_tensor": ".losses",
    "build_graspnet_oracle_scores": ".oracle",
    "build_oracle_scores_for_scene": ".oracle",
    "evaluate_oracle": ".oracle",
    "oracle_frame_order": ".oracle",
    "ReportContext": ".report",
    "build_rerank_report": ".report",
    "format_rerank_markdown": ".report",
    "parse_detector_alphas_spec": ".report",
    "save_rerank_report": ".report",
    "RunLogger": ".run_logger",
    "atomic_write_json": ".run_logger",
    "atomic_write_text": ".run_logger",
    "atomic_write_yaml": ".run_logger",
    "resolve_experiment_dir": ".run_logger",
    "FrameTrainingSample": ".sampler",
    "MultiSourceScorerDataset": ".sampler",
    "PhysicalFrameKey": ".sampler",
    "PreloadedShardBank": ".sampler",
    "SamplerConfig": ".sampler",
    "SceneWindowBatchSampler": ".sampler",
    "SynchronizedScorerDataset": ".sampler",
    "WeightedMultiSourceBatchSampler": ".sampler",
    "collate_frame_samples": ".sampler",
    "ScorerTrainer": ".trainer",
    "TrainConfig": ".trainer",
    "configure_obj_head_grad": ".trainer",
}

__all__ = [
    "CriterionConfig",
    "DEFAULT_SWEEP_ALPHAS",
    "EvalOptions",
    "FrameLabels",
    "FrameTrainingSample",
    "MultiSourceScorerDataset",
    "PhysicalFrameKey",
    "PreloadedShardBank",
    "ReportContext",
    "RunLogger",
    "SamplerConfig",
    "SceneWindowBatchSampler",
    "ScoreOptions",
    "ScorerCriterion",
    "ScorerTrainer",
    "SupervisionTargets",
    "SynchronizedScorerDataset",
    "TrainConfig",
    "WeightedMultiSourceBatchSampler",
    "atomic_write_json",
    "atomic_write_text",
    "atomic_write_yaml",
    "build_graspnet_oracle_scores",
    "build_oracle_scores_for_scene",
    "build_rerank_report",
    "build_supervision_targets",
    "build_supervision_targets_with_rank",
    "collate_frame_samples",
    "configure_obj_head_grad",
    "evaluate_detectors_alphas",
    "evaluate_l1_fast",
    "evaluate_oracle",
    "evaluate_protocol",
    "evaluate_scene_shard_alphas_l1",
    "format_rerank_markdown",
    "fuse_frame_scores",
    "group_balanced_mean",
    "listmle_loss",
    "load_and_validate_scores",
    "ndcg_at_k",
    "ndcg_at_k_tensor",
    "oracle_frame_order",
    "parse_detector_alphas_spec",
    "quantize_mu_torch",
    "ranknet_level_loss",
    "rerank_scene_shard",
    "resolve_experiment_dir",
    "resolve_mu_tensor",
    "save_rerank_report",
    "save_score_shard",
    "score_detector_scenes",
    "score_detectors_frame_major",
    "winsorized_zscore_1d",
]


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
