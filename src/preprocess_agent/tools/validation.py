from __future__ import annotations

from typing import Any

import pandas as pd

from preprocess_agent.schemas import StageSummary, TransformRecord


def coerce_column_types(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, list[TransformRecord], StageSummary]:
    rows_before, cols_before = frame.shape
    working = frame.copy()
    records: list[TransformRecord] = []

    for column in working.columns:
        if working[column].dtype != "object":
            continue
        converted = pd.to_numeric(working[column], errors="coerce")
        convertible_ratio = float(converted.notna().mean())
        if convertible_ratio >= 0.90:
            failed_count = int(converted.isna().sum() - working[column].isna().sum())
            working[column] = converted
            records.append(
                TransformRecord(
                    stage="validation",
                    action="coerce_numeric",
                    target=column,
                    reason="object column mostly numeric",
                    metric=round(convertible_ratio, 4),
                    threshold=0.90,
                    affected_count=max(failed_count, 0),
                )
            )
            continue

        bool_map = {
            "true": True,
            "false": False,
            "yes": True,
            "no": False,
            "1": True,
            "0": False,
        }
        normalized = working[column].astype(str).str.strip().str.lower()
        bool_ratio = float(normalized.isin(bool_map).mean())
        if bool_ratio >= 0.95:
            working[column] = normalized.map(bool_map)
            records.append(
                TransformRecord(
                    stage="validation",
                    action="coerce_boolean",
                    target=column,
                    reason="object column matches boolean vocabulary",
                    metric=round(bool_ratio, 4),
                    threshold=0.95,
                    affected_count=int(working.shape[0]),
                )
            )

    summary = StageSummary(
        stage="validation",
        rows_before=rows_before,
        rows_after=int(working.shape[0]),
        columns_before=cols_before,
        columns_after=int(working.shape[1]),
        notes=[f"type_coercions={len(records)}"],
    )
    return working, records, summary


def apply_invalid_value_rules(
    frame: pd.DataFrame,
    rules: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, list[TransformRecord], StageSummary]:
    rows_before, cols_before = frame.shape
    working = frame.copy()
    records: list[TransformRecord] = []

    for column, rule in rules.items():
        if column not in working.columns:
            continue

        if "min" in rule:
            mask = working[column] < rule["min"]
            count = int(mask.fillna(False).sum())
            if count:
                working.loc[mask, column] = pd.NA
                records.append(
                    TransformRecord(
                        stage="validation",
                        action="invalidate_below_min",
                        target=column,
                        reason="value below allowed minimum",
                        metric=rule["min"],
                        threshold=rule["min"],
                        affected_count=count,
                    )
                )

        if "max" in rule:
            mask = working[column] > rule["max"]
            count = int(mask.fillna(False).sum())
            if count:
                working.loc[mask, column] = pd.NA
                records.append(
                    TransformRecord(
                        stage="validation",
                        action="invalidate_above_max",
                        target=column,
                        reason="value above allowed maximum",
                        metric=rule["max"],
                        threshold=rule["max"],
                        affected_count=count,
                    )
                )

        if "allowed_values" in rule:
            allowed_values = set(rule["allowed_values"])
            mask = ~working[column].isin(allowed_values)
            count = int(mask.fillna(False).sum())
            if count:
                working.loc[mask, column] = pd.NA
                records.append(
                    TransformRecord(
                        stage="validation",
                        action="invalidate_not_allowed",
                        target=column,
                        reason="value not present in allowed vocabulary",
                        metric=len(allowed_values),
                        threshold="allowed_values",
                        affected_count=count,
                    )
                )

    summary = StageSummary(
        stage="invalid_rules",
        rows_before=rows_before,
        rows_after=int(working.shape[0]),
        columns_before=cols_before,
        columns_after=int(working.shape[1]),
        notes=[f"invalidations={len(records)}"],
    )
    return working, records, summary
