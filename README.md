# Dataset Preprocessing Agent

A Python LangGraph agent that preprocesses tabular datasets, saves cleaned artifacts, and emits LangSmith-traceable execution spans.

## Features

- CSV and Parquet ingestion
- Missing-value profiling and imputation
- Invalid value cleanup with type coercion
- Duplicate row and redundant-column removal
- Conservative outlier filtering
- Target-aware correlation scoring and low-signal feature pruning
- JSON and Markdown audit artifacts
- FastAPI and LangServe deployment entrypoints

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
cp .env.example .env
uvicorn preprocess_agent.service:app --reload
```

## Example request

```bash
curl -X POST http://127.0.0.1:8000/preprocess \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_path": "datasets/dataset.csv",
    "target_column": "popularity",
    "output_dir": "artifacts/spotify_run"
  }'
```

## LangSmith

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` before running the service. Each pipeline stage is emitted as a named trace span with dataset and target tags.
