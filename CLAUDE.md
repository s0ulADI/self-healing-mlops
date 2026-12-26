# CLAUDE.md

## Project Overview
A production-grade, self-healing MLOps pipeline for tabular fraud detection. Serves predictions via FastAPI, logs live payloads, detects covariate shift with Evidently AI, and triggers an MLflow-tracked retraining and champion/challenger promotion loop when drift crosses a threshold.

## Directory Conventions
- `src/config.py`: Single source of truth for paths, thresholds, seeds, and `MLFLOW_TRACKING_URI`. Never hardcode paths or magic numbers elsewhere.
- `src/data/`: Data loading, validation, and preprocessing only.
- `src/models/`: Training, evaluation, and MLflow Model Registry promotion.
- `src/api/`: FastAPI app and Pydantic schemas; loads production model from MLflow Registry (`models:/fraud-detector@champion`).
- `src/ui/`: Streamlit dashboard; `client.py` holds the logic, `app.py` only renders.
- `src/monitoring/`: Evidently drift checks and synthetic traffic simulation.
- `tests/`: Mirror `src/` structure. Every new module requires unit tests.

## Coding Standards
- Python 3.11+ with strict type hints on all function signatures.
- Use `pathlib.Path` for filesystem operations; auto-create output directories safely.
- Use Python `logging` instead of `print()` inside `src/`.
- Evaluate imbalanced fraud classification using F1-score, Precision, Recall, and PR-AUC (never raw accuracy).

## Commands
- Lint: `ruff check .`
- Format: `ruff format .`
- Test: `pytest -v`

## Workflow Rules for Claude
1. **Plan first:** Outline the files and approach before editing code, then wait for confirmation.
2. **One milestone at a time:** Read `PROGRESS.md` and implement ONLY the next unchecked milestone. Update `PROGRESS.md` when finished.
3. **Protect context:** Never read raw CSVs in `data/`, `mlruns/`, `mlflow.db`, or generated files in `reports/`.
4. **Stay concise:** Do not run long exploratory shell loops—let the user run `pytest` and `ruff` unless debugging a specific error.