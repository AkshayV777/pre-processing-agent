from __future__ import annotations

from pathlib import Path

import pandas as pd

from preprocess_agent.schemas import DatasetProfile


def load_dataset(dataset_path: str) -> pd.DataFrame:
    path = Path(dataset_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {suffix}")


def profile_dataset(frame: pd.DataFrame) -> DatasetProfile:
    missing_by_column = (
        frame.isna().mean().sort_values(ascending=False).round(4).to_dict()
        if not frame.empty
        else {}
    )
    dtypes = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    duplicate_rows = int(frame.duplicated().sum()) if not frame.empty else 0
    return DatasetProfile(
        rows=int(frame.shape[0]),
        columns=int(frame.shape[1]),
        duplicate_rows=duplicate_rows,
        missing_by_column=missing_by_column,
        dtypes=dtypes,
    )
