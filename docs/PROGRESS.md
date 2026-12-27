# Progress

## Current State
- Phase: kidney track modeled, calibrated and explainable; ready for the web app (Phase 3).
- Branch: `feat/kidney-xai-calibration`.
- Status: verified on 2026-12-27, not yet committed.
- Last verified commands (repo root, `.venv`, Python 3.12):
  - `python -m src.kidney.train`: comparison tables, models, backgrounds, schema, SHAP PNGs.
  - `pytest -v`: 68 passed.
- Train and tests also passed on a scratch copy with Python 3.11 (floor and latest versions).

## Completed Milestones
- Kidney EDA, preparation ablation and 8-model benchmark (`src/kidney_modeling.ipynb`).
- Step 1A: importable `src/kidney/` package, reproducible export, smoke tests.
- Step 1B: calibrated model selection, SHAP (`xai.py`), validated inference (`service.py`).

## Active Decisions & Gotchas

### Served models (selected on repeated 5x3 CV only)
| Service | Model | CV F1 | CV log-loss | Test acc | Test log-loss |
|---|---|---|---|---|---|
| `ckd_service` (D12) | Stacking RF+XGB+GB+LR | 0.9934 | 0.0297 | 1.0000 | 0.0187 |
| `kidney_stone_service` (D14) | Sigmoid-calibrated AdaBoost | 0.8368 | 0.4321 | 0.7222 | 0.5434 |

- Rule: meet the CV F1 floor (D12: 0.99), stay within 0.01 of the best CV log-loss, then
  highest CV F1. D14 XGBoost ties on log-loss (0.4318) but has lower F1.
- Calibration wraps the whole pipeline, so it is never fitted on SMOTE samples.
- D12 test patients: 29/30 healthy score < 0.05 (worst 0.181), 49/50 CKD > 0.95 (lowest 0.736).
- D14 has n = 90: one healthy test patient scores 0.88. Present it as low confidence.
- Probabilities reflect the datasets' class balance, not population prevalence.

### Validation (`service.py`, rules stored in the schema)
- D14: all 6 fields. D12: at least 5 fields, 2 of them among hemo, sc, sg, al, pcv, bu, htn.
- Categoricals are stripped and lowercased; blank, "?" and "nan" mean missing.
- Unknown field names, negative or non-numeric numbers raise `ValueError`.
- Schema `min`/`max` are form hints and are not enforced.
- Risk bands: low < 0.30 <= moderate < 0.70 <= high.
- Sparse CKD input is weaker: on random 5-field subsets of healthy test patients, 14% were
  "moderate" and 8% "high". The UI should ask for as many fields as possible.

### SHAP
- Raw form fields, probability space, 50-row background; missing fields are not explained.
- Warm local explanation: about 0.3 s (CKD), 0.06 s (stone).
- SHAP describes the model, not causality: e.g. higher osmolality and urea lower the D14 risk.

### Environment
- Committed `.joblib` files come from Python 3.12 and scikit-learn 1.10. On other versions
  (including any 3.11 install), run `python -m src.kidney.train` first; do not commit that export.
- macOS + Python 3.11 resolves to an xgboost that needs `brew install libomp`.
- scikit-learn is capped below 1.14, which removes `LogisticRegression(C=...)`.

### Data and notebook
- D12 and D13 are the same 400 patients: never concatenate them. D13 is not served.
- **Do not run notebook cell 15**: it overwrites the served models and schema with the
  uncalibrated versions. Recover with `python -m src.kidney.train`.
- `data/processed/d12_ckd_cleaned.csv` duplicates `d12_ckd_raw_cleaned.csv`.

## Blockers / Deferred Items
- Waiting on teammates' disease models and schemas for the unified app.

## Next Session Entry Point
Phase 3: a pluggable FastAPI + HTML/Tailwind/HTMX scaffold, ready for teammates' models.
Read, in order:
1. `CLAUDE.md`
2. `src/kidney/service.py` (the contract a disease track exposes)
3. `models/kidney_web_schema.json` (fields, labels, units, rules, presets)
4. `src/kidney/xai.py` (explanation output format)

Design notes:
- Give each track the same shape: schema + `predict(payload, include_explanation)`, registered
  in one place, with forms rendered from the schema.
- Call `load_service(name)` for every service at start-up (cold load is slow the first time).
- Map `ValueError` to a 422 form message. Pass only clinical fields in the payload.
- Predictions are CPU-bound: use plain `def` routes so FastAPI runs them in its threadpool.
- Show a "not a medical diagnosis" notice.
