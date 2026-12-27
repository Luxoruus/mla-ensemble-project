# Progress

## Current State
- Phase: CRISP-DM data preparation and modeling done for the kidney track; packaged for serving.
- Branch: `feat/kidney-pipeline-package`.
- Status: verified on 2026-12-27, not yet committed.
- Last verified commands (repo root, `.venv`, Python 3.12):
  - `python -m src.kidney.train`: metrics match the notebook for both exported models.
  - `pytest -v`: 15 passed.
  - `joblib.load` of both artifacts from a plain `python -c`: OK.

## Completed Milestones
- Kidney EDA, preparation ablation and 8-model benchmark on D12, D13, D14 (`src/kidney_modeling.ipynb`).
- Cleaning, feature engineering and pipeline builders moved to `src/kidney/preprocessing.py`.
- Reproducible export in `src/kidney/train.py`; CKD and kidney stone artifacts and schema re-exported.
- Smoke tests from raw JSON to probability in `tests/test_kidney_pipelines.py`.

## Active Decisions & Gotchas
- Served models: D12 AdaBoost (FE + selection + SMOTE), D14 AdaBoost (clean baseline).
- D12 AdaBoost wins CV F1 (0.9958) but is poorly calibrated: CV log-loss 0.3139, against
  0.0297 for Stacking and about 0.02 for Gradient Boosting. A clearly healthy test patient
  scores 0.35. Do not show raw probabilities as a risk percentage before Step 1B decides
  between Stacking and calibrated AdaBoost.
- A CKD input with every field null still returns 0.489 (classed "not CKD"). The API must
  require a minimum set of fields.
- Unknown category strings (e.g. "Yes", "maybe") are silently encoded as all zeros.
  The API must validate against `allowed_values` in the schema.
- Inputs must contain every schema column (null allowed). Extra and index columns are ignored.
- D12 and D13 are the same 400 patients: never concatenate them. D13 was globally imputed
  before release, so it is a comparison only and is not served.
- D14 has n = 90 (18 test rows): CV F1 0.84, test accuracy 0.72. Present it as low confidence.
- `train.py` re-tunes only the winning model. Model and config selection stay in the notebook,
  so update `SERVICES` in `train.py` if the notebook's winners change.
- Notebook cell 15 also writes the artifacts and schema; `train.py` is the reference export.
- Saved notebook outputs are from the original Windows / Python 3.11 run. On the pinned
  versions, winners are unchanged but some non-served models differ slightly.
- `data/processed/d12_ckd_cleaned.csv` duplicates `d12_ckd_raw_cleaned.csv`; the notebook
  writes only the latter.
- Pinned `numpy` needs Python 3.12 or newer.

## Blockers / Deferred Items
- Waiting on teammates' disease models and schemas for the unified app.
- Next: Step 1B, SHAP explanations plus CKD calibration.
- Later: Phase 3, FastAPI backend with Tailwind / HTMX front end.

## Next Session Entry Point
Read, in order:
1. `CLAUDE.md`
2. `src/kidney/preprocessing.py` (feature names, `KidneyFeatureEngineer`, `build_pipeline`)
3. `src/kidney/train.py` (`SERVICES`, split, export)
4. `models/kidney_web_schema.json`
5. `src/kidney_modeling.ipynb`, sections 3 and 4 (benchmark, calibration discussion 4.2)

For SHAP: explain the output of `pipeline[:-1]` minus the SMOTE step (samplers only act in
`fit`), and map engineered and one-hot columns back to the raw form fields.
