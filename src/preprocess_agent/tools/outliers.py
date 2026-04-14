from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import zscore

from preprocess_agent.config import OutlierConfig, PreprocessingPolicy
from preprocess_agent.schemas import StageSummary, TransformRecord


def filter_outlier_rows(
    frame: pd.DataFrame,
    config: OutlierConfig,
    policy: PreprocessingPolicy,
) -> tuple[pd.DataFrame, list[TransformRecord], StageSummary]:
    rows_before, cols_before = frame.shape
    working = frame.copy()
    records: list[TransformRecord] = []

    numeric = working.select_dtypes(include=["number"])
    if numeric.shape[1] < config.min_numeric_columns or numeric.empty:
        summary = StageSummary(
            stage="outliers",
            rows_before=rows_before,
            rows_after=rows_before,
            columns_before=cols_before,
            columns_after=cols_before,
            notes=["skipped_insufficient_numeric_columns"],
        )
        return working, records, summary

    zscores = pd.DataFrame(
        zscore(numeric, nan_policy="omit"),
        columns=numeric.columns,
        index=numeric.index,
    ).abs()

    iqr_mask = pd.DataFrame(False, index=numeric.index, columns=numeric.columns)
    for column in numeric.columns:
        q1 = numeric[column].quantile(0.25)
        q3 = numeric[column].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or np.isnan(iqr):
            continue
        lower = q1 - config.iqr_multiplier * iqr
        upper = q3 + config.iqr_multiplier * iqr
        iqr_mask[column] = (numeric[column] < lower) | (numeric[column] > upper)

    combined_mask = (zscores > config.zscore_threshold) & iqr_mask
    row_outlier_fraction = combined_mask.mean(axis=1)
    candidate_drop_mask = row_outlier_fraction > config.row_outlier_fraction_threshold
    candidate_drop_count = int(candidate_drop_mask.sum())
    max_drop_rows = int(rows_before * policy.max_row_drop_fraction)

    if candidate_drop_count and (policy.force or candidate_drop_count <= max_drop_rows):
        working = working.loc[~candidate_drop_mask].reset_index(drop=True)
        records.append(
            TransformRecord(
                stage="outliers",
                action="drop_rows",
                target="rows",
                reason="rows exceeded combined z-score and IQR anomaly threshold",
                metric=candidate_drop_count,
                threshold=config.row_outlier_fraction_threshold,
                affected_count=candidate_drop_count,
            )
        )

    summary = StageSummary(
        stage="outliers",
        rows_before=rows_before,
        rows_after=int(working.shape[0]),
        columns_before=cols_before,
        columns_after=cols_before,
        notes=[f"candidate_row_drops={candidate_drop_count}"],
    )
    return working, records, summary
