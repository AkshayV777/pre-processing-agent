from __future__ import annotations

import pandas as pd

from preprocess_agent.config import MissingValueConfig, PreprocessingPolicy
from preprocess_agent.schemas import StageSummary, TransformRecord


def handle_missing_values(
    frame: pd.DataFrame,
    config: MissingValueConfig,
    policy: PreprocessingPolicy,
) -> tuple[pd.DataFrame, list[TransformRecord], StageSummary]:
    rows_before, cols_before = frame.shape
    working = frame.copy()
    records: list[TransformRecord] = []

    missing_ratio = working.isna().mean()
    protected = set(policy.protected_columns)
    drop_columns = [
        column
        for column, ratio in missing_ratio.items()
        if ratio > config.column_drop_threshold and column not in protected
    ]
    if drop_columns:
        working = working.drop(columns=drop_columns)
        for column in drop_columns:
            records.append(
                TransformRecord(
                    stage="missing",
                    action="drop_column",
                    target=column,
                    reason="column missingness above threshold",
                    metric=float(missing_ratio[column]),
                    threshold=config.column_drop_threshold,
                    affected_count=rows_before,
                )
            )

    row_missing_ratio = working.isna().mean(axis=1)
    candidate_drop_mask = row_missing_ratio > config.row_drop_threshold
    candidate_drop_count = int(candidate_drop_mask.sum())
    max_drop_rows = int(rows_before * policy.max_row_drop_fraction)
    if candidate_drop_count and (policy.force or candidate_drop_count <= max_drop_rows):
        working = working.loc[~candidate_drop_mask].reset_index(drop=True)
        records.append(
            TransformRecord(
                stage="missing",
                action="drop_rows",
                target="rows",
                reason="row missingness above threshold",
                metric=candidate_drop_count,
                threshold=config.row_drop_threshold,
                affected_count=candidate_drop_count,
            )
        )

    numeric_columns = working.select_dtypes(include=["number", "bool"]).columns
    categorical_columns = [column for column in working.columns if column not in numeric_columns]

    for column in numeric_columns:
        if working[column].isna().any():
            missing_count = int(working[column].isna().sum())
            fill_value = working[column].median()
            working[column] = working[column].fillna(fill_value)
            records.append(
                TransformRecord(
                    stage="missing",
                    action="impute_numeric",
                    target=column,
                    reason="median imputation for numeric nulls",
                    metric=missing_count,
                    threshold=None,
                    affected_count=missing_count,
                )
            )

    for column in categorical_columns:
        if working[column].isna().any():
            mode = working[column].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            missing_count = int(working[column].isna().sum())
            working[column] = working[column].fillna(fill_value)
            records.append(
                TransformRecord(
                    stage="missing",
                    action="impute_categorical",
                    target=column,
                    reason="mode imputation for categorical nulls",
                    metric=missing_count,
                    threshold=None,
                    affected_count=missing_count,
                )
            )

    summary = StageSummary(
        stage="missing",
        rows_before=rows_before,
        rows_after=int(working.shape[0]),
        columns_before=cols_before,
        columns_after=int(working.shape[1]),
        notes=[
            f"dropped_columns={len(drop_columns)}",
            f"candidate_row_drops={candidate_drop_count}",
        ],
    )
    return working, records, summary
