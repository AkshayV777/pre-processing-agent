# Pre-Processing Agent — Boss Update

**Purpose:** Summarize what we built, how it is architected, what systems it connects to, and a concrete **Netflix dataset** example with **before vs after** evidence.

**Audience:** Non-coding stakeholders who want architecture + a tangible input/output story.

---

## 1. Executive summary

We shipped a **tabular data pre-processing agent** that:

- Ingests **CSV / Parquet** datasets (local paths).
- Runs a **fixed, auditable pipeline** (type checks, missing values, dedupe, conservative outliers, target-aware correlation pruning).
- Writes **cleaned data** plus **machine + human audit reports**.
- Optionally emits **LangSmith traces** so each run is visible in the LangSmith UI (project, run name, tags).

The agent is **not** an open-ended chatbot for this release: orchestration is **LangGraph** (deterministic graph of steps), with room to add LLM-guided steps later.

---

## 2. High-level architecture

```mermaid
flowchart LR
  subgraph clients [Clients]
    UI[Notebook_or_Script]
    API[HTTP_Client_curl_Postman]
  end

  subgraph runtime [Application_runtime]
    SVC[FastAPI_service]
    LS[LangServe_/agent]
    AG[LangGraph_agent]
    PL[Preprocessing_pipeline_steps]
  end

  subgraph data [Data_and_artifacts]
    DS[(Local_CSV_Parquet)]
    ART[(artifacts_folder)]
  end

  subgraph observability [Observability]
    SM[LangSmith_cloud]
  end

  subgraph secrets [Secrets_dotenv]
    ENV[".env_LANGSMITH_OPENAI"]
  end

  UI --> SVC
  API --> SVC
  API --> LS
  SVC --> PL
  LS --> AG
  AG --> PL
  PL --> DS
  PL --> ART
  AG --> SM
  ENV --> SVC
  ENV --> AG
```

### 2.1 What each box does

| Component | Role |
|-----------|------|
| **FastAPI service** (`preprocess_agent.service`) | HTTP API: health check, direct preprocess endpoint, mounts LangServe routes. |
| **LangServe `/agent`** | Exposes the LangGraph runnable as an **invoke**-style HTTP API (same preprocessing, LangChain-compatible). |
| **LangGraph agent** (`preprocess_agent.agent`) | Executes stages in order: load → coerce types → invalid rules → missing → dedupe → outliers → correlation → write artifacts. |
| **Pipeline tools** (`preprocess_agent.tools/*`) | Pure Python + pandas + scikit-learn logic; each stage returns structured “what changed” records. |
| **Artifacts** | `cleaned_dataset.csv`, `audit_report.json`, `audit_report.md` under a chosen output directory. |
| **LangSmith** | Tracing / run history for debugging and demos (when `LANGSMITH_*` env vars are set). |
| **`.env`** | Stores API keys and tracing flags (not committed to git). |

---

## 3. How a run works (step-by-step)

1. **Request** includes `dataset_path`, `target_column`, optional `output_dir`, optional `protected_columns`, optional `invalid_value_rules`, and policy knobs.
2. **Load & profile** — row/column counts, duplicate count, missingness per column, dtypes.
3. **Coerce types** — safe numeric/boolean coercion where obvious.
4. **Invalid value rules** — optional per-column min/max/allowed lists (if configured).
5. **Missing values** — drop sparse columns only above threshold; impute numerics (median) and categoricals (mode); conservative row drops.
6. **Dedupe** — duplicate rows; duplicate columns; near-constant columns (unless protected).
7. **Outliers** — conservative combined z-score + IQR logic with caps on how many rows may be removed.
8. **Correlation / relevance** — numeric vs target (Spearman/Pearson config); categorical vs target (mutual information). Low-signal columns may be dropped (unless protected).
9. **Artifacts** — write cleaned CSV + JSON audit + Markdown summary.
10. **LangSmith** — top-level run is traced into the configured project (good for demos; very large payloads may need sampled runs for clean UI).

---

## 4. What it connects to

| Connection | Required? | Notes |
|------------|-------------|------|
| **Local filesystem** | Yes | Reads datasets; writes `artifacts/`. |
| **LangSmith (`LANGSMITH_*`)** | No | Enables run visibility, tags, debugging. |
| **OpenAI (`OPENAI_API_KEY`)** | No | Reserved for future LLM-assisted steps; current pipeline is mostly deterministic. |

**Deployment shape today:** run **Uvicorn** on the FastAPI app on a machine or container with dataset access and env vars set.

---

## 5. Example scenario — Netflix titles (real run)

### 5.1 Business intent

- **Dataset:** Netflix titles (Kaggle-style export).
- **Target for analysis:** `release_year` (regression-style target in our pipeline).
- **Goal:** Clean messy text fields, keep identifiers for traceability.

### 5.2 Example API input (JSON)

This mirrors what we send to the agent service (field names match `PreprocessRequest`):

```json
{
  "dataset_path": "datasets/netflix_titles.csv",
  "target_column": "release_year",
  "output_dir": "artifacts/netflix_run_20260413_213417",
  "protected_columns": ["show_id", "title", "release_year"]
}
```

### 5.3 Example output (summary)

From that run:

| Metric | Before | After |
|--------|--------|-------|
| Rows | 8,807 | 8,807 |
| Columns | 12 | **12** (identifiers protected) |
| Missing `director` | ~30% of rows | **0%** (mode imputation) |
| Missing `country` / `cast` | material gaps | **0%** (filled) |

**Written files:**

- `artifacts/netflix_run_20260413_213417/cleaned_dataset.csv`
- `artifacts/netflix_run_20260413_213417/audit_report.json`
- `artifacts/netflix_run_20260413_213417/audit_report.md`

### 5.4 “Excel view” — same rows, what changed (excerpt)

The tables below are the same content you would see if you opened the CSVs in Excel; a few long text fields are truncated for readability.

**Before — first rows (raw `datasets/netflix_titles.csv`):**

| show_id | type | title | director | country | release_year |
|---------|------|-------|----------|---------|----------------|
| s1 | Movie | Dick Johnson Is Dead | Kirsten Johnson | United States | 2020 |
| s2 | TV Show | Blood & Water | *(empty)* | *(empty)* | 2021 |
| s3 | TV Show | Ganglands | Julien Leclercq | *(empty)* | 2021 |
| s4 | TV Show | Jailbirds New Orleans | *(empty)* | *(empty)* | 2021 |

**After — same `show_id` keys (`artifacts/netflix_run_20260413_213417/cleaned_dataset.csv`):**

| show_id | type | title | director | country | release_year |
|---------|------|-------|----------|---------|----------------|
| s1 | Movie | Dick Johnson Is Dead | Kirsten Johnson | United States | 2020 |
| s2 | TV Show | Blood & Water | **Rajiv Chilaka** | **South Africa** | 2021 |
| s3 | TV Show | Ganglands | Julien Leclercq | **United States** | 2021 |
| s4 | TV Show | Jailbirds New Orleans | **Rajiv Chilaka** | **United States** | 2021 |

**What changed (plain English):**

- **Missing categorical cells were imputed** using the pipeline’s conservative default (mode / similar fill behavior for sparse text columns). This removes blank cells so downstream models and BI tools do not break on nulls.
- **`show_id`, `title`, `release_year` stayed** because we marked them **protected** for this demo run.

---

## 6. Where to look in LangSmith (optional demo)

When tracing is enabled, look for:

- **Project:** value of `LANGSMITH_PROJECT` in `.env`
- **Run name:** `dataset_preprocessing_agent` (top-level runnable)
- **Tags:** include dataset path and target column

---

## 7. Quick commands (for appendix / engineering)

```bash
# From project root, with venv active
uvicorn preprocess_agent.service:app --reload
```

```bash
curl -s -X POST http://127.0.0.1:8000/preprocess \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_path": "datasets/netflix_titles.csv",
    "target_column": "release_year",
    "output_dir": "artifacts/netflix_demo",
    "protected_columns": ["show_id", "title", "release_year"]
  }' | python -m json.tool
```

---
