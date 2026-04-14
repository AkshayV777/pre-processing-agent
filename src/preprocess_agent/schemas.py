from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from pydantic import BaseModel, Field, field_validator

from .config import PipelineConfig


class TransformRecord(BaseModel):
    stage: str
    action: str
    target: str
    reason: str
    metric: Optional[Union[float, int, str]] = None
    threshold: Optional[Union[float, int, str]] = None
    affected_count: int = 0


class StageSummary(BaseModel):
    stage: str
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    notes: list[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    rows: int
    columns: int
    duplicate_rows: int
    missing_by_column: dict[str, float]
    dtypes: dict[str, str]


class CorrelationResult(BaseModel):
    feature: str
    method: str
    score: float
    abs_score: float
    kept: bool
    reason: str


class PreprocessRequest(BaseModel):
    dataset_path: str
    target_column: str
    output_dir: Optional[str] = None
    protected_columns: list[str] = Field(default_factory=list)
    invalid_value_rules: dict[str, dict[str, Any]] = Field(default_factory=dict)
    force: bool = False
    config: PipelineConfig = Field(default_factory=PipelineConfig)

    @field_validator("dataset_path")
    @classmethod
    def dataset_path_must_exist(cls, value: str) -> str:
        if not Path(value).exists():
            raise ValueError(f"Dataset path does not exist: {value}")
        return value


class OutputArtifacts(BaseModel):
    cleaned_dataset_path: str
    audit_json_path: str
    audit_markdown_path: str


class PreprocessResponse(BaseModel):
    dataset_path: str
    target_column: str
    initial_profile: DatasetProfile
    final_profile: DatasetProfile
    stage_summaries: list[StageSummary]
    transformations: list[TransformRecord]
    correlation_results: list[CorrelationResult]
    artifacts: OutputArtifacts
