from __future__ import annotations

import pandas as pd

from preprocess_agent.config import DedupeConfig, PreprocessingPolicy
from preprocess_agent.schemas import StageSummary, TransformRecord


def remove_duplicates_and_redundancy(
    frame: pd.DataFrame,
    config: DedupeConfig,
    policy: PreprocessingPolicy,
) -> tuple[pd.DataFrame, list[TransformRecord], StageSummary]:
    rows_before, cols_before = frame.shape
    working = frame.copy()
    records: list[TransformRecord] = []
    protected = set(policy.protected_columns)

    duplicate_rows = int(working.duplicated().sum())
    if duplicate_rows:
        working = working.drop_duplicates().reset_index(drop=True)
        records.append(
            TransformRecord(
                stage="dedupe",
                action="drop_duplicate_rows",
                target="rows",
                reason="exact duplicate rows",
                metric=duplicate_rows,
                threshold=0,
                affected_count=duplicate_rows,
            )
        )

    exact_duplicate_columns: list[str] = []
    columns = list(working.columns)
    for index, column in enumerate(columns):
        if column in protected or column in exact_duplicate_columns:
            continue
        for other in columns[index + 1 :]:
            if other in protected or other in exact_duplicate_columns:
                continue
            if working[column].equals(working[other]):
                exact_duplicate_columns.append(other)

    if exact_duplicate_columns:
        working = working.drop(columns=exact_duplicate_columns)
        for column in exact_duplicate_columns:
            records.append(
                TransformRecord(
                    stage="dedupe",
                    action="drop_duplicate_column",
                    target=column,
                    reason="column duplicates another feature exactly",
                    metric=1.0,
                    threshold=1.0,
                    affected_count=rows_before,
                )
            )

    near_constant_columns: list[str] = []
    for column in working.columns:
        if column in protected:
            continue
        top_frequency = float(working[column].value_counts(normalize=True, dropna=False).head(1).sum())
        if top_frequency >= config.near_constant_threshold:
            near_constant_columns.append(column)

    if near_constant_columns:
        working = working.drop(columns=near_constant_columns)
        for column in near_constant_columns:
            records.append(
                TransformRecord(
                    stage="dedupe",
                    action="drop_near_constant_column",
                    target=column,
                    reason="column is near-constant and low-information",
                    metric=round(
                        float(
                            frame[column].value_counts(normalize=True, dropna=False).head(1).sum()
                        ),
                        4,
                    ),
                    threshold=config.near_constant_threshold,
                    affected_count=rows_before,
                )
            )

    summary = StageSummary(
        stage="dedupe",
        rows_before=rows_before,
        rows_after=int(working.shape[0]),
        columns_before=cols_before,
        columns_after=int(working.shape[1]),
        notes=[
            f"duplicate_rows_removed={duplicate_rows}",
            f"duplicate_columns_removed={len(exact_duplicate_columns)}",
            f"near_constant_columns_removed={len(near_constant_columns)}",
        ],
    )
    return working, records, summary
