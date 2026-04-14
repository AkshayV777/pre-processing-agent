from __future__ import annotations

from pathlib import Path

import pandas as pd

from preprocess_agent.config import ArtifactConfig
from preprocess_agent.schemas import OutputArtifacts, PreprocessResponse


def save_artifacts(
    frame: pd.DataFrame,
    response: PreprocessResponse,
    artifact_config: ArtifactConfig,
) -> OutputArtifacts:
    output_dir = Path(artifact_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned_dataset_path = output_dir / artifact_config.cleaned_filename
    audit_json_path = output_dir / artifact_config.audit_json_filename
    audit_markdown_path = output_dir / artifact_config.audit_markdown_filename

    if cleaned_dataset_path.suffix.lower() == ".parquet":
        frame.to_parquet(cleaned_dataset_path, index=False)
    else:
        frame.to_csv(cleaned_dataset_path, index=False)

    artifacts = OutputArtifacts(
        cleaned_dataset_path=str(cleaned_dataset_path),
        audit_json_path=str(audit_json_path),
        audit_markdown_path=str(audit_markdown_path),
    )
    finalized_response = response.model_copy(update={"artifacts": artifacts})
    audit_json_path.write_text(finalized_response.model_dump_json(indent=2), encoding="utf-8")
    audit_markdown_path.write_text(_build_markdown_report(finalized_response), encoding="utf-8")
    return artifacts


def _build_markdown_report(response: PreprocessResponse) -> str:
    lines = [
        "# Dataset Preprocessing Audit",
        "",
        f"- Dataset: `{response.dataset_path}`",
        f"- Target column: `{response.target_column}`",
        f"- Rows: {response.initial_profile.rows} -> {response.final_profile.rows}",
        f"- Columns: {response.initial_profile.columns} -> {response.final_profile.columns}",
        "",
        "## Stage summaries",
    ]
    for summary in response.stage_summaries:
        lines.extend(
            [
                f"- `{summary.stage}`: rows {summary.rows_before} -> {summary.rows_after}, "
                f"columns {summary.columns_before} -> {summary.columns_after}",
            ]
        )

    lines.extend(["", "## Transformations"])
    if response.transformations:
        for record in response.transformations:
            lines.append(
                f"- `{record.stage}` / `{record.action}` / `{record.target}`: "
                f"{record.reason} (metric={record.metric}, threshold={record.threshold}, "
                f"affected={record.affected_count})"
            )
    else:
        lines.append("- No transformations applied.")

    lines.extend(["", "## Correlation results"])
    if response.correlation_results:
        for result in sorted(
            response.correlation_results,
            key=lambda item: item.abs_score,
            reverse=True,
        ):
            lines.append(
                f"- `{result.feature}`: {result.method} score={result.score} "
                f"(kept={result.kept}, reason={result.reason})"
            )
    else:
        lines.append("- No correlation results generated.")

    return "\n".join(lines) + "\n"
