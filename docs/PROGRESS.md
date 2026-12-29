# Progress

## Current State
- Phase: Run 3 complete (web app in `src/web/`); next is the defense demo. Diabetes is live (9/9 ready).
- Branch: `feat/diabetes-live`. The Diabetes activation is not yet committed.
- Tests: 230 passed on 2026-12-29, Python 3.12.
- Start the app (repo root, `.venv`): `uvicorn src.web.main:app --reload`, then http://127.0.0.1:8000.
- Re-export if library versions change: `python -m src.{kidney,liver,heart,skin}.train`,
  `python -m src.diseases.kidney_ranges`,
  `python -m src.diabetes.export <Hamdi's diabetes_best_pipeline.joblib>` (needs `handoff/`).

## Completed Milestones
- Kidney EDA, benchmarks, importable package, calibration, SHAP and validated inference.
- Run 2: `catboost` added; raw data copied to `data/raw/{liver,heart,skin}/`.
- Run 2: `src/{liver,heart,skin}/` export 6 pipelines; `src/diabetes/` holds the v3 feature engineering.
- Run 2: `src/diseases/` intake, contract, adapters, registry (`assess`) and one raw-input SHAP.
- Run 3: offline FastAPI + HTMX app with patient intake, SHAP result cards and 7 presets.

## Active Decisions & Gotchas

### Exported models (held-out test, at the served threshold)
| Service | Model | Threshold | AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| `liver_ilpd` (D6) | CatBoost | 0.754 | 0.824 | 0.667 | 0.947 | 0.783 |
| `liver_bupa` (D5) | Extra Trees | 0.537 | 0.818 | 0.825 | 0.733 | 0.777 |
| `liver_covid` (D7) | Random Subspace | > 0.5 | 0.963 | 0.919 | 0.934 | 0.927 |
| `heart` | CatBoost | 0.50 | 0.930 | 0.931 | 0.905 | 0.918 |
| `skin_lesion` (D15) | Logistic regression C=1 | 0.10 | 0.828 | 0.863 | 0.298 | 0.443 |
| `diabetes` (Hamdi) | XGBoost | 0.50 | 0.897 | 0.384 | 0.728 | 0.503 |
| `skin_dermatology` (D16) | Extra Trees | argmax | acc 0.960 | | | macro 0.955 |

- CatBoost fits and reloads on scikit-learn 1.10 for D6 and Heart: no fallback was used.
- Kidney models and metrics are unchanged (CKD stacking, calibrated AdaBoost for stones).
- **D6 trade-off:** the Youden threshold misses 27/81 diseased test patients (5/81 at 0.5) and cuts
  false alarms from 29/33 to 3/33. "low" reaches 0.754. Approved, but say so at the defense.
- Bands (moderate / high): D6 0.754 / 0.825, D5 0.537 / 0.753, Heart 0.33 / 0.66, D15 0.10 / 0.40.
- Only kidney is `calibrated`; the others are `model` probabilities.

### Web app (`src/web/`)
- Offline: `static/htmx.min.js` is htmx 2.0.4 from npm; `static/styles.css` is hand-written (no
  Tailwind build). `/docs` and `/redoc` are off because they load from a CDN.
- Presets: `healthy_multi_organ`, `high_risk_multi_disease`, `kidney`, `heart`, `liver`,
  `skin_lesion`, `dermatology`. Kidney rows are copied into `presets.py` from the held-out splits
  (the schema's `sample_presets` are hand-written); a test checks they are in the splits.
- Shared fields hold one value, so composite presets show out-of-range warnings: high risk and
  kidney (CKD specific gravity 1.027), high risk and liver (BUPA ALP), healthy (ILPD ALP 67).
- Errors: impossible values give a 422 banner and mark the fields; htmx is configured to swap it.
- **Diabetes:** Hamdi's XGBoost, re-saved (not refitted) against `src.diabetes.preprocessing` by
  `src/diabetes/export.py`. At 0.5 it misses about 62% of diabetic test patients (15% base rate):
  say so at the defense. Bands 0.3 / 0.7 are placeholders. Preset BMI values are hand-chosen.

### Registry and intake (`src/diseases/`)
- `assess(patient, selected=None, explain=True)`; `ValueError` for impossible values or unknown keys.
- `liver_covid` is opt-in. `sex="other"` skips D6, D7 and Heart.
- Form keys are canonical (`alt`, `blood_urea`...): see `intake.canonical_fields()`.
- D16 and D7 SHAP direction means toward the predicted class (D16) or HCC (D7), not "risk".
- D7 asks for survival time and vital status: it describes recorded cases, not new patients.
- Diabetes requires age, sex and BMI (our choice).
- All 8 other services with SHAP take about 0.8 s once warm.

### Kidney and environment
- D12 and D13 are the same 400 patients: never concatenate them. D14 has n = 90: low confidence.
- **Do not run notebook cell 15** of `kidney_modeling.ipynb`: it overwrites the served kidney models.
- `.joblib` files need Python 3.12 and these library versions; otherwise re-run the training modules.
  Python 3.11 has not been tested with the Run 2 modules.
- `handoff/` is gitignored; only the Diabetes export needs it.

## Blockers / Deferred Items
- None.

## Next Session Entry Point
Run the defense demo (start the app, then walk the presets).
