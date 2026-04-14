from __future__ import annotations

from copy import deepcopy

from preprocess_agent.config import PipelineConfig
from preprocess_agent.schemas import OutputArtifacts, PreprocessRequest, PreprocessResponse
from preprocess_agent.tools import (
    apply_correlation_filter,
    apply_invalid_value_rules,
    coerce_column_types,
    filter_outlier_rows,
    handle_missing_values,
    load_dataset,
    profile_dataset,
    remove_duplicates_and_redundancy,
)
from preprocess_agent.tools.report import save_artifacts


def _resolve_config(request: PreprocessRequest) -> PipelineConfig:
    config = deepcopy(request.config)
    if request.output_dir:
        config.artifacts.output_dir = request.output_dir
    config.policy.protected_columns = sorted(
        set(config.policy.protected_columns + request.protected_columns)
    )
    config.policy.force = request.force
    return config


def run_preprocessing_pipeline(request: PreprocessRequest) -> PreprocessResponse:
    config = _resolve_config(request)
    frame = load_dataset(request.dataset_path)
    if request.target_column not in frame.columns:
        raise ValueError(f"Target column not found in dataset: {request.target_column}")

    stage_summaries = []
    transformations = []

    initial_profile = profile_dataset(frame)

    frame, records, summary = coerce_column_types(frame)
    transformations.extend(records)
    stage_summaries.append(summary)

    frame, records, summary = apply_invalid_value_rules(frame, request.invalid_value_rules)
    transformations.extend(records)
    stage_summaries.append(summary)

    frame, records, summary = handle_missing_values(frame, config.missing, config.policy)
    transformations.extend(records)
    stage_summaries.append(summary)

    frame, records, summary = remove_duplicates_and_redundancy(frame, config.dedupe, config.policy)
    transformations.extend(records)
    stage_summaries.append(summary)

    frame, records, summary = filter_outlier_rows(frame, config.outlier, config.policy)
    transformations.extend(records)
    stage_summaries.append(summary)

    frame, records, correlation_results, summary = apply_correlation_filter(
        frame,
        request.target_column,
        config.correlation,
        config.policy,
    )
    transformations.extend(records)
    stage_summaries.append(summary)

    final_profile = profile_dataset(frame)
    response = PreprocessResponse(
        dataset_path=request.dataset_path,
        target_column=request.target_column,
        initial_profile=initial_profile,
        final_profile=final_profile,
        stage_summaries=stage_summaries,
        transformations=transformations,
        correlation_results=correlation_results,
        artifacts=OutputArtifacts(
            cleaned_dataset_path="",
            audit_json_path="",
            audit_markdown_path="",
        ),
    )
    artifacts = save_artifacts(frame, response, config.artifacts)
    return response.model_copy(update={"artifacts": artifacts})
