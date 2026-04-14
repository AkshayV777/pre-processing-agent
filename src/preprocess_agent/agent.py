from __future__ import annotations

from copy import deepcopy
import os
from typing import Any, Dict, Union, TypedDict

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from langsmith.run_helpers import tracing_context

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


class PreprocessingState(TypedDict, total=False):
    request: PreprocessRequest
    config: PipelineConfig
    frame: Any
    initial_profile: Any
    final_profile: Any
    stage_summaries: list[Any]
    transformations: list[Any]
    correlation_results: list[Any]
    artifacts: OutputArtifacts
    response: PreprocessResponse


def _resolve_config(request: PreprocessRequest) -> PipelineConfig:
    config = deepcopy(request.config)
    if request.output_dir:
        config.artifacts.output_dir = request.output_dir
    config.policy.protected_columns = sorted(
        set(config.policy.protected_columns + request.protected_columns)
    )
    config.policy.force = request.force
    return config


def _load_and_profile(state: PreprocessingState) -> PreprocessingState:
    request = state["request"]
    frame = load_dataset(request.dataset_path)
    if request.target_column not in frame.columns:
        raise ValueError(f"Target column not found in dataset: {request.target_column}")
    return {
        "frame": frame,
        "config": _resolve_config(request),
        "initial_profile": profile_dataset(frame),
        "stage_summaries": [],
        "transformations": [],
        "correlation_results": [],
    }


def _coerce_types(state: PreprocessingState) -> PreprocessingState:
    frame, records, summary = coerce_column_types(state["frame"])
    return {
        "frame": frame,
        "transformations": state["transformations"] + records,
        "stage_summaries": state["stage_summaries"] + [summary],
    }


def _apply_invalid_rules(state: PreprocessingState) -> PreprocessingState:
    frame, records, summary = apply_invalid_value_rules(
        state["frame"],
        state["request"].invalid_value_rules,
    )
    return {
        "frame": frame,
        "transformations": state["transformations"] + records,
        "stage_summaries": state["stage_summaries"] + [summary],
    }


def _handle_missing(state: PreprocessingState) -> PreprocessingState:
    frame, records, summary = handle_missing_values(
        state["frame"],
        state["config"].missing,
        state["config"].policy,
    )
    return {
        "frame": frame,
        "transformations": state["transformations"] + records,
        "stage_summaries": state["stage_summaries"] + [summary],
    }


def _remove_duplicates(state: PreprocessingState) -> PreprocessingState:
    frame, records, summary = remove_duplicates_and_redundancy(
        state["frame"],
        state["config"].dedupe,
        state["config"].policy,
    )
    return {
        "frame": frame,
        "transformations": state["transformations"] + records,
        "stage_summaries": state["stage_summaries"] + [summary],
    }


def _filter_outliers(state: PreprocessingState) -> PreprocessingState:
    frame, records, summary = filter_outlier_rows(
        state["frame"],
        state["config"].outlier,
        state["config"].policy,
    )
    return {
        "frame": frame,
        "transformations": state["transformations"] + records,
        "stage_summaries": state["stage_summaries"] + [summary],
    }


def _apply_correlation(state: PreprocessingState) -> PreprocessingState:
    frame, records, correlation_results, summary = apply_correlation_filter(
        state["frame"],
        state["request"].target_column,
        state["config"].correlation,
        state["config"].policy,
    )
    return {
        "frame": frame,
        "transformations": state["transformations"] + records,
        "correlation_results": correlation_results,
        "stage_summaries": state["stage_summaries"] + [summary],
    }


def _finalize(state: PreprocessingState) -> PreprocessingState:
    final_profile = profile_dataset(state["frame"])
    response = PreprocessResponse(
        dataset_path=state["request"].dataset_path,
        target_column=state["request"].target_column,
        initial_profile=state["initial_profile"],
        final_profile=final_profile,
        stage_summaries=state["stage_summaries"],
        transformations=state["transformations"],
        correlation_results=state["correlation_results"],
        artifacts=OutputArtifacts(
            cleaned_dataset_path="",
            audit_json_path="",
            audit_markdown_path="",
        ),
    )
    artifacts = save_artifacts(state["frame"], response, state["config"].artifacts)
    response = response.model_copy(update={"artifacts": artifacts})
    return {
        "final_profile": final_profile,
        "artifacts": artifacts,
        "response": response,
    }


def create_preprocessing_agent():
    graph = StateGraph(PreprocessingState)
    graph.add_node("load_profile", _load_and_profile)
    graph.add_node("coerce_types", _coerce_types)
    graph.add_node("invalid_rules", _apply_invalid_rules)
    graph.add_node("missing", _handle_missing)
    graph.add_node("dedupe", _remove_duplicates)
    graph.add_node("outliers", _filter_outliers)
    graph.add_node("correlation", _apply_correlation)
    graph.add_node("finalize", _finalize)

    graph.add_edge(START, "load_profile")
    graph.add_edge("load_profile", "coerce_types")
    graph.add_edge("coerce_types", "invalid_rules")
    graph.add_edge("invalid_rules", "missing")
    graph.add_edge("missing", "dedupe")
    graph.add_edge("dedupe", "outliers")
    graph.add_edge("outliers", "correlation")
    graph.add_edge("correlation", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def build_agent_runnable():
    graph = create_preprocessing_agent()

    @traceable(name="dataset_preprocessing_agent")
    def _invoke(payload: Union[Dict[str, Any], PreprocessRequest]) -> Dict[str, Any]:
        request = payload if isinstance(payload, PreprocessRequest) else PreprocessRequest.model_validate(payload)
        project_name = (
            os.getenv("LANGSMITH_PROJECT")
            or os.getenv("LANGCHAIN_PROJECT")
            or "default"
        )
        with tracing_context(enabled=True, project_name=project_name):
            state = graph.invoke(
                {"request": request},
                config={
                    "run_name": "dataset_preprocessing_agent",
                    "tags": [
                        f"dataset:{request.dataset_path}",
                        f"target:{request.target_column}",
                        f"mode:{request.config.policy.mode}",
                    ],
                    "metadata": {
                        "dataset_path": request.dataset_path,
                        "target_column": request.target_column,
                    },
                },
            )
        response: PreprocessResponse = state["response"]
        return response.model_dump()

    return RunnableLambda(_invoke).with_types(
        input_type=PreprocessRequest,
        output_type=PreprocessResponse,
    )
