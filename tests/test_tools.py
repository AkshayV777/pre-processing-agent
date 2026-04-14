from __future__ import annotations

import pandas as pd

from preprocess_agent.config import CorrelationConfig, DedupeConfig, MissingValueConfig, PreprocessingPolicy
from preprocess_agent.tools.correlation import apply_correlation_filter
from preprocess_agent.tools.dedupe import remove_duplicates_and_redundancy
from preprocess_agent.tools.missing import handle_missing_values


def test_handle_missing_values_drops_sparse_columns_and_imputes_remaining():
    frame = pd.DataFrame(
        {
            "target": [1, 2, 3, 4],
            "mostly_null": [None, None, None, "x"],
            "numeric_with_null": [1.0, None, 3.0, 4.0],
            "category_with_null": ["a", None, "a", "b"],
        }
    )

    cleaned, records, summary = handle_missing_values(
        frame,
        MissingValueConfig(column_drop_threshold=0.60, row_drop_threshold=0.95),
        PreprocessingPolicy(),
    )

    assert "mostly_null" not in cleaned.columns
    assert cleaned["numeric_with_null"].isna().sum() == 0
    assert cleaned["category_with_null"].isna().sum() == 0
    assert any(record.action == "drop_column" for record in records)
    assert summary.columns_after == 3


def test_remove_duplicates_and_redundancy_removes_duplicate_rows_and_columns():
    frame = pd.DataFrame(
        {
            "target": [1, 2, 2],
            "signal": [10, 20, 20],
            "signal_copy": [10, 20, 20],
            "constantish": ["x", "x", "x"],
        }
    )

    cleaned, records, summary = remove_duplicates_and_redundancy(
        frame,
        DedupeConfig(near_constant_threshold=0.95),
        PreprocessingPolicy(),
    )

    assert cleaned.shape[0] == 2
    assert "signal_copy" not in cleaned.columns
    assert "constantish" not in cleaned.columns
    assert any(record.action == "drop_duplicate_rows" for record in records)
    assert summary.rows_after == 2


def test_apply_correlation_filter_keeps_signal_and_drops_noise():
    frame = pd.DataFrame(
        {
            "target": [0, 1, 2, 3, 4, 5],
            "strong_signal": [0, 1, 2, 3, 4, 5],
            "noise": [3, 3, 3, 3, 3, 3],
            "category": ["a", "a", "b", "b", "c", "c"],
        }
    )

    cleaned, records, correlation_results, summary = apply_correlation_filter(
        frame,
        "target",
        CorrelationConfig(numeric_feature_threshold=0.20, categorical_feature_threshold=0.001),
        PreprocessingPolicy(),
    )

    assert "strong_signal" in cleaned.columns
    assert "noise" not in cleaned.columns
    assert any(result.feature == "strong_signal" and result.kept for result in correlation_results)
    assert any(record.target == "noise" for record in records)
    assert summary.columns_after < summary.columns_before
