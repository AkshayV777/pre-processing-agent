from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class MissingValueConfig(BaseModel):
    column_drop_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    row_drop_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class DedupeConfig(BaseModel):
    near_constant_threshold: float = Field(default=0.98, ge=0.0, le=1.0)


class OutlierConfig(BaseModel):
    zscore_threshold: float = Field(default=3.5, gt=0.0)
    iqr_multiplier: float = Field(default=1.5, gt=0.0)
    min_numeric_columns: int = Field(default=2, ge=1)
    row_outlier_fraction_threshold: float = Field(default=0.30, ge=0.0, le=1.0)


class CorrelationConfig(BaseModel):
    numeric_method: Literal["pearson", "spearman"] = "spearman"
    numeric_feature_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    categorical_feature_threshold: float = Field(default=0.005, ge=0.0)
    max_low_signal_row_fraction: float = Field(default=0.10, ge=0.0, le=1.0)


class PreprocessingPolicy(BaseModel):
    mode: Literal["conservative", "balanced", "aggressive"] = "conservative"
    max_row_drop_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    protected_columns: list[str] = Field(default_factory=list)
    force: bool = False


class ArtifactConfig(BaseModel):
    output_dir: Path = Path("artifacts/latest")
    cleaned_filename: str = "cleaned_dataset.csv"
    audit_json_filename: str = "audit_report.json"
    audit_markdown_filename: str = "audit_report.md"


class PipelineConfig(BaseModel):
    missing: MissingValueConfig = Field(default_factory=MissingValueConfig)
    dedupe: DedupeConfig = Field(default_factory=DedupeConfig)
    outlier: OutlierConfig = Field(default_factory=OutlierConfig)
    correlation: CorrelationConfig = Field(default_factory=CorrelationConfig)
    policy: PreprocessingPolicy = Field(default_factory=PreprocessingPolicy)
    artifacts: ArtifactConfig = Field(default_factory=ArtifactConfig)
