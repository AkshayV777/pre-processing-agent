from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from preprocess_agent.config import CorrelationConfig, PreprocessingPolicy
from preprocess_agent.schemas import CorrelationResult, StageSummary, TransformRecord


def _safe_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _target_is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def apply_correlation_filter(
    frame: pd.DataFrame,
    target_column: str,
    config: CorrelationConfig,
    policy: PreprocessingPolicy,
) -> tuple[pd.DataFrame, list[TransformRecord], list[CorrelationResult], StageSummary]:
    if target_column not in frame.columns:
        raise ValueError(f"Target column not found: {target_column}")

    rows_before, cols_before = frame.shape
    working = frame.copy()
    records: list[TransformRecord] = []
    correlation_results: list[CorrelationResult] = []
    protected = set(policy.protected_columns) | {target_column}

    target = working[target_column]
    numeric_target = _target_is_numeric(target)

    numeric_candidates = [
        column
        for column in working.select_dtypes(include=["number", "bool"]).columns
        if column != target_column
    ]
    columns_to_drop: list[str] = []

    for column in numeric_candidates:
        series = _safe_numeric_series(working[column])
        aligned = pd.concat([series, _safe_numeric_series(target)], axis=1).dropna()
        score = 0.0
        method = config.numeric_method
        if len(aligned) >= 3:
            score = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method=method))
            if np.isnan(score):
                score = 0.0
        kept = abs(score) >= config.numeric_feature_threshold or column in protected
        reason = "kept_by_threshold" if kept else "below_numeric_correlation_threshold"
        if not kept:
            columns_to_drop.append(column)
            records.append(
                TransformRecord(
                    stage="correlation",
                    action="drop_low_signal_feature",
                    target=column,
                    reason=reason,
                    metric=round(abs(score), 6),
                    threshold=config.numeric_feature_threshold,
                    affected_count=rows_before,
                )
            )
        correlation_results.append(
            CorrelationResult(
                feature=column,
                method=method,
                score=round(score, 6),
                abs_score=round(abs(score), 6),
                kept=kept,
                reason=reason,
            )
        )

    categorical_candidates = [
        column
        for column in working.columns
        if column not in numeric_candidates and column != target_column
    ]
    if categorical_candidates:
        target_series = (
            target.astype("category")
            if not numeric_target
            else _safe_numeric_series(target)
        )
        for column in categorical_candidates:
            feature_series = (
                working[column]
                .fillna("__missing__")
                .astype("category")
                .cat.codes
            )
            aligned = pd.concat([feature_series, target_series], axis=1).dropna()
            if aligned.empty:
                score = 0.0
            else:
                x_values = aligned.iloc[:, 0].to_numpy().reshape(-1, 1)
                y_values = (
                    aligned.iloc[:, 1].cat.codes.to_numpy()
                    if not numeric_target
                    else aligned.iloc[:, 1].to_numpy()
                )
                try:
                    if numeric_target:
                        score = float(
                            mutual_info_regression(
                                x_values,
                                y_values,
                                discrete_features=True,
                            )[0]
                        )
                    else:
                        score = float(
                            mutual_info_classif(
                                x_values,
                                y_values,
                                discrete_features=True,
                            )[0]
                        )
                except ValueError:
                    score = 0.0

            kept = score >= config.categorical_feature_threshold or column in protected
            reason = "kept_by_threshold" if kept else "below_mutual_information_threshold"
            if not kept:
                columns_to_drop.append(column)
                records.append(
                    TransformRecord(
                        stage="correlation",
                        action="drop_low_signal_feature",
                        target=column,
                        reason=reason,
                        metric=round(score, 6),
                        threshold=config.categorical_feature_threshold,
                        affected_count=rows_before,
                    )
                )
            correlation_results.append(
                CorrelationResult(
                    feature=column,
                    method="mutual_info",
                    score=round(score, 6),
                    abs_score=round(abs(score), 6),
                    kept=kept,
                    reason=reason,
                )
            )

    drop_unique = [column for column in dict.fromkeys(columns_to_drop) if column not in protected]
    if drop_unique:
        working = working.drop(columns=drop_unique)

    summary = StageSummary(
        stage="correlation",
        rows_before=rows_before,
        rows_after=rows_before,
        columns_before=cols_before,
        columns_after=int(working.shape[1]),
        notes=[f"low_signal_features_removed={len(drop_unique)}"],
    )
    return working, records, correlation_results, summary
