from __future__ import annotations

import json

import pandas as pd

from preprocess_agent.agent import build_agent_runnable
from preprocess_agent.schemas import PreprocessRequest


def test_agent_pipeline_creates_artifacts_and_preserves_target(tmp_path):
    dataset_path = tmp_path / "sample.csv"
    output_dir = tmp_path / "artifacts"

    frame = pd.DataFrame(
        {
            "target": [10, 20, 30, 40, 50, 60],
            "num_signal": [1, 2, 3, 4, 5, 6],
            "num_noise": [5, 5, 5, 5, 5, 5],
            "category": ["low", "low", "med", "med", "high", "high"],
            "dup_col": [1, 2, 3, 4, 5, 6],
        }
    )
    frame.to_csv(dataset_path, index=False)

    runnable = build_agent_runnable()
    response = runnable.invoke(
        PreprocessRequest(
            dataset_path=str(dataset_path),
            target_column="target",
            output_dir=str(output_dir),
            protected_columns=["target"],
        )
    )

    cleaned_path = output_dir / "cleaned_dataset.csv"
    audit_json_path = output_dir / "audit_report.json"
    audit_markdown_path = output_dir / "audit_report.md"

    assert cleaned_path.exists()
    assert audit_json_path.exists()
    assert audit_markdown_path.exists()

    cleaned = pd.read_csv(cleaned_path)
    assert "target" in cleaned.columns
    assert "dup_col" not in cleaned.columns
    assert "num_signal" in cleaned.columns

    payload = json.loads(audit_json_path.read_text())
    assert payload["target_column"] == "target"
    assert payload["artifacts"]["cleaned_dataset_path"] == str(cleaned_path)
