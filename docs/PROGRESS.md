# Progress

## Current State
- Phase: Run 2 complete (all disease models exported and unified in `src/diseases/`); next is the web app.
- Branch: `feat/unified-web-app`.
- Status: verified on 2026-12-28, not yet committed.
- Tests: 175 passed (68 kidney, 107 new).
- Last verified commands (repo root, `.venv`, Python 3.12, scikit-learn 1.10):
  - `python -m src.{kidney,liver,heart,skin}.train`: models, backgrounds, web schemas.
  - `python -m src.diseases.kidney_ranges` and `python -m src.diabetes.schema`.
  - `pytest -q`: 175 passed.

## Completed Milestones
- Kidney EDA, benchmarks, importable package, calibration, SHAP and validated inference.
- Run 2: `catboost` added; raw data copied to `data/raw/{liver,heart,skin}/`.
- Run 2: `src/{liver,heart,skin}/` export 6 pipelines; `src/diabetes/` holds the v3 feature engineering.
- Run 2: `src/diseases/` intake, contract, adapters, registry (`assess`) and one raw-input SHAP.

## Active Decisions & Gotchas

### Exported models (held-out test, at the served threshold)
| Service | Model | Threshold | AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| `liver_ilpd` (D6) | CatBoost | 0.754 | 0.824 | 0.667 | 0.947 | 0.783 |
| `liver_bupa` (D5) | Extra Trees | 0.537 | 0.818 | 0.825 | 0.733 | 0.777 |
| `liver_covid` (D7) | Random Subspace | > 0.5 | 0.963 | 0.919 | 0.934 | 0.927 |
| `heart` | CatBoost | 0.50 | 0.930 | 0.931 | 0.905 | 0.918 |
| `skin_lesion` (D15) | Logistic regression C=1 | 0.10 | 0.828 | 0.863 | 0.298 | 0.443 |
| `skin_dermatology` (D16) | Extra Trees | argmax | acc 0.960 | | | macro 0.955 |

- CatBoost fits and reloads on scikit-learn 1.10 for D6 and Heart: no fallback was used.
- Kidney models and metrics are unchanged (CKD stacking, calibrated AdaBoost for stones).
- **D6 trade-off:** the Youden threshold misses 27/81 diseased test patients (5/81 at 0.5) and cuts
  false alarms from 29/33 to 3/33. "low" reaches 0.754. Approved, but say so at the defense.
- Bands (moderate / high): D6 0.754 / 0.825, D5 0.537 / 0.753, Heart 0.33 / 0.66, D15 0.10 / 0.40.
- Only kidney is `calibrated`; the others are `model` probabilities.

### Registry (`src/diseases/registry.py`)
- `assess(patient, selected=None, explain=True)`; `ValueError` for impossible values or unknown keys.
- `liver_covid` is opt-in: it runs only when listed in `selected`.
- Warm latency, all 8 active services with SHAP: about 0.81 s. Call `warm_up()` at start-up.
- Diabetes is `pending_model`. To plug it in, fit `src.diabetes.preprocessing.build_pipeline(clf)` and
  save `models/diabetes_service_best_pipeline.joblib` plus a 50-row `diabetes_xai_background.joblib`
  (without it there are predictions but no SHAP). Hamdi's notebook pipeline cannot be dropped in as is.
- Diabetes requires age, sex and BMI (our choice); its 0.3 / 0.7 bands are placeholders.

### For the UI
- Form keys are canonical (`alt`, `serum_albumin`, `blood_urea`...): see `intake.canonical_fields()`.
- Explanation `feature` names are model-native; label them via `intake.model_features(service_id)`.
- `probability`: class 1 (D7: HCC); for D16 the predicted class. D16 `prediction` is 1 to 6.
- D16 and D7 `direction` means toward the predicted class (D16) or HCC (D7), not "risk".
- Optional D16 `age` and other missing fields are listed in `missing_fields` on ready results too.
- `sex="other"` skips D6, D7 and Heart.
- Presets: `reference_rows[].patient` in each new schema. Heart's `fasting_glucose` there is a
  stand-in (100 or 140) listed in `derived_fields`: the data only has the above-120 flag.
- Merging rows from different services gives conflicting `alt`/`ast`/`alp` (D5 and D6 ranges differ
  a lot), so a composite preset can raise out-of-range warnings.
- D7 asks for survival time and vital status: it describes recorded cases, not new patients.

### Kidney and environment
- D12 and D13 are the same 400 patients: never concatenate them. D14 has n = 90: low confidence.
- **Do not run notebook cell 15** of `kidney_modeling.ipynb`: it overwrites the served kidney models.
- `.joblib` files need Python 3.12 and these library versions; otherwise re-run the training modules.
  Python 3.11 has not been tested with the Run 2 modules.
- `handoff/` is gitignored; training no longer needs it.

## Blockers / Deferred Items
- Waiting on Hamdi: diabetes notebook has not been run and there is no model.

## Next Session Entry Point
Run 3: `src/web/`, a FastAPI + Tailwind/HTMX app with presets and offline assets.
Read, in order:
1. `CLAUDE.md`
2. `src/diseases/registry.py` and `contract.py` (entry point and result shape)
3. `src/diseases/intake.py` (form fields)
4. `models/*_web_schema.json` (ranges, thresholds, preset rows)

Map `ValueError` to a 422 form message, use plain `def` routes (CPU-bound), and show a
"not a medical diagnosis" notice.
