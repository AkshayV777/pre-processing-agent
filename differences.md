# Dataset vs cleaned output — differences

This document compares each CSV under `datasets/` to a **concrete cleaned output** produced by the preprocessing agent. Paths below are relative to the project root.

**Cleaned artifacts used (full runs, not sampled):**

| Original | Cleaned output used |
|----------|---------------------|
| `datasets/gender_submission.csv` | `artifacts/titanic-like_20260409_202352/cleaned_dataset.csv` |
| `datasets/netflix_titles.csv` | `artifacts/netflix_verify_trace/cleaned_dataset.csv` |
| `datasets/dataset.csv` | `artifacts/spotify_verify_trace/cleaned_dataset.csv` |
| `datasets/netflix_titles_sample_3k.csv` | `artifacts/netflix_sample_trace/cleaned_dataset.csv` |
| `datasets/dataset_sample_5k.csv` | `artifacts/spotify_sample_trace/cleaned_dataset.csv` |

> **Not in `datasets/`:** Titanic training CSV, House Prices, and Credit Card Fraud were not present in this folder, so they are not compared here.

---

## 1. `datasets/gender_submission.csv` (Titanic-style: `PassengerId`, `Survived`)

**Compared to:** `artifacts/titanic-like_20260409_202352/cleaned_dataset.csv`

| Aspect | Original | Cleaned |
|--------|----------|---------|
| Rows | 418 | 418 |
| Columns | 2 (`PassengerId`, `Survived`) | Same 2 columns |
| Duplicate rows | 0 | 0 |
| Missing values | None | None |
| Columns removed | — | None |
| Dtypes | `int64` for both | Unchanged |

**Interpretation:** This file is only IDs and labels. There is almost nothing for the pipeline to clean; the audit shows **no recorded transformations**. Correlation against `Survived` only scores `PassengerId` (expected to be uninformative). For meaningful Titanic feature analysis you would use the **training** CSV (`train.csv`) with columns like `Age`, `Pclass`, `Sex`, `Fare`, etc.

---

## 2. `datasets/netflix_titles.csv`

**Compared to:** `artifacts/netflix_verify_trace/cleaned_dataset.csv`

| Aspect | Original | Cleaned |
|--------|----------|---------|
| Rows | 8,807 | 8,807 |
| Columns | 12 | **10** |
| Columns **removed** | — | `show_id`, `title` |
| Columns **retained** | — | `type`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, `description` |
| Duplicate rows (exact) | 0 | **10** (some rows became identical after imputation; pipeline did not drop them under conservative row caps) |
| Missing values | Present e.g. ~29.9% `director`, ~9.4% `country`/`cast`, tiny gaps elsewhere | **0% missing** on all remaining columns (categorical **mode** imputation filled gaps) |

**Interpretation:** Identifiers `show_id` and `title` were dropped (this run did not keep them in `protected_columns`). Text fields were filled so every cell is non-null. If you need stable row identity or titles in the cleaned file, add `show_id` and `title` to `protected_columns` on the next run.

**Detail audit:** `artifacts/netflix_verify_trace/audit_report.json` and `audit_report.md`.

---

## 3. `datasets/dataset.csv` (Spotify-style tracks)

**Compared to:** `artifacts/spotify_verify_trace/cleaned_dataset.csv`

| Aspect | Original | Cleaned |
|--------|----------|---------|
| Rows | 114,000 | 114,000 |
| Columns | 21 | **8** |
| Columns **retained** | — | `track_id`, `artists`, `album_name`, `track_name`, `popularity`, `speechiness`, `instrumentalness`, `track_genre` |
| Columns **removed** | — | `Unnamed: 0`, `duration_ms`, `explicit`, `danceability`, `energy`, `key`, `loudness`, `mode`, `acousticness`, `liveness`, `valence`, `tempo`, `time_signature` |
| Duplicate rows (exact) | 0 | **450** (same note as Netflix: duplicates can appear after imputation; not auto-dropped beyond dedupe stage behavior) |
| Missing values | Essentially none in source | Still none on retained columns; audit shows **categorical imputation** on `track_name`, `album_name`, `artists` (1 cell each in the raw read used for the run) |

**Interpretation:** Most audio features were removed by the **correlation / low-signal feature** step relative to target `popularity` (under current thresholds). Only `speechiness` and `instrumentalness` survived among the numeric audio metrics. To keep features like `danceability`, `energy`, `tempo`, etc., either lower the correlation threshold in config, add those columns to `protected_columns`, or disable that pruning step for exploratory runs.

**Detail audit:** `artifacts/spotify_verify_trace/audit_report.json` and `audit_report.md`.

---

## 4. `datasets/netflix_titles_sample_3k.csv` (local sample)

This file is a **random 3,000-row subset** of `netflix_titles.csv` (created for smaller LangSmith-friendly runs).

**Compared to:** `artifacts/netflix_sample_trace/cleaned_dataset.csv`

Expect the **same kind of changes** as section 2 (column drops, imputation, possible duplicate rows after fill), but only on 3,000 rows. Open `artifacts/netflix_sample_trace/audit_report.md` for the exact counts for that run.

---

## 5. `datasets/dataset_sample_5k.csv` (local sample)

This file is a **random 5,000-row subset** of `dataset.csv`.

**Compared to:** `artifacts/spotify_sample_trace/cleaned_dataset.csv`

Expect the **same kind of changes** as section 3 (heavy column pruning vs `popularity`, imputation as needed). Open `artifacts/spotify_sample_trace/audit_report.md` for that run’s specifics.

---

## Quick reference — column inventory

**Netflix original (12):**  
`show_id`, `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, `description`

**Netflix cleaned (10):**  
`type`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, `description`

**Spotify original (21):**  
Includes index column `Unnamed: 0`, ids/text, `popularity`, `duration_ms`, `explicit`, audio features, `track_genre`.

**Spotify cleaned (8):**  
`track_id`, `artists`, `album_name`, `track_name`, `popularity`, `speechiness`, `instrumentalness`, `track_genre`
