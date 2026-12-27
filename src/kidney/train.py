"""Train, compare and export the two kidney web services.

Run from the repository root:  python -m src.kidney.train

The preparation config of each service is the winner of the ablation in
src/kidney_modeling.ipynb. The served model is chosen here, among the candidates
below, for trustworthy probabilities: among the candidates that reach the CV F1
floor, keep those within LOG_LOSS_TOLERANCE of the best CV log-loss and take the
highest CV F1. Selection uses cross-validation only; the test set is reported.
"""

import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from xgboost import XGBClassifier

from src.kidney.preprocessing import CLEANERS, RANDOM_STATE, build_pipeline
from src.kidney.xai import plot_global, to_frame

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

LOG_LOSS_TOLERANCE = 0.01
BACKGROUND_ROWS = 50
GLOBAL_SHAP_ROWS = 100
RISK_BANDS = {"moderate": 0.30, "high": 0.70}  # lower bounds; below "moderate" is low

# Base classifiers and grids, identical to the notebook benchmark.
BASE_MODELS = {
    "ada": (
        AdaBoostClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [50, 100, 150], "learning_rate": [0.1, 0.5, 1.0]},
    ),
    "rf": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [100, 200], "max_depth": [4, 8, None], "min_samples_leaf": [1, 3]},
    ),
    "xgb": (
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0, n_jobs=1),
        {"n_estimators": [80, 150], "learning_rate": [0.05, 0.1], "max_depth": [2, 4], "subsample": [0.8, 1.0]},
    ),
    "gb": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [80, 150], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
    ),
    "lr": (
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {"C": [0.1, 1.0, 10.0]},
    ),
}

# name: (label, unit, form minimum, form maximum). The bounds are hints for the
# web form, not clinical reference ranges.
CKD_FIELDS = {
    "age": ("Age", "years", 0, 120),
    "bp": ("Diastolic blood pressure", "mm Hg", 40, 200),
    "sg": ("Urine specific gravity", "", 1.000, 1.040),
    "al": ("Urine albumin grade", "0-5", 0, 5),
    "su": ("Urine sugar grade", "0-5", 0, 5),
    "rbc": ("Urine red blood cells", "", None, None),
    "pc": ("Pus cells", "", None, None),
    "pcc": ("Pus cell clumps", "", None, None),
    "ba": ("Bacteria", "", None, None),
    "bgr": ("Random blood glucose", "mg/dL", 20, 600),
    "bu": ("Blood urea", "mg/dL", 1, 400),
    "sc": ("Serum creatinine", "mg/dL", 0.1, 80),
    "sod": ("Sodium", "mEq/L", 100, 180),
    "pot": ("Potassium", "mEq/L", 1.5, 10),
    "hemo": ("Hemoglobin", "g/dL", 3, 20),
    "pcv": ("Packed cell volume", "%", 9, 60),
    "wc": ("White blood cell count", "cells/µL", 2000, 30000),
    "rc": ("Red blood cell count", "millions/µL", 2, 9),
    "htn": ("Hypertension", "", None, None),
    "dm": ("Diabetes mellitus", "", None, None),
    "cad": ("Coronary artery disease", "", None, None),
    "appet": ("Appetite", "", None, None),
    "pe": ("Pedal edema", "", None, None),
    "ane": ("Anemia", "", None, None),
}

STONE_FIELDS = {
    "gravity": ("Urine specific gravity", "", 1.000, 1.040),
    "ph": ("Urine pH", "", 4.0, 9.0),
    "osmo": ("Osmolality", "mOsm/kg", 50, 1400),
    "cond": ("Conductivity", "mS/cm", 1, 45),
    "urea": ("Urine urea", "mmol/L", 5, 700),
    "calc": ("Urine calcium", "mmol/L", 0, 15),
}

SERVICES = {
    "ckd_service": {
        "dataset": "D12_CKD_Raw",
        "raw_file": "kidney_disease.csv",
        "prep_config": {"label": "S4: + Augmentation (smote)", "use_fe": True, "use_fs": True, "aug": "smote"},
        "candidates": ["AdaBoost", "Calibrated AdaBoost", "Stacking"],
        "min_cv_f1": 0.99,
        "notebook_adaboost": {"cv_f1": 0.9958, "cv_logloss": 0.3139, "test_f1": 1.0, "test_logloss": 0.3064},
        "fields": CKD_FIELDS,
        "required_fields": [],
        "validation": {
            "min_fields": 5,
            "core_markers": ["hemo", "sc", "sg", "al", "pcv", "bu", "htn"],
            "min_core_markers": 2,
        },
        "outcome": "CKD",
        "figure": "shap_global_d12_ckd.png",
        "figure_title": "D12 Chronic Kidney Disease: what drives the predicted risk",
        "sample_presets": {
            "healthy": {
                "age": 35, "bp": 70, "sg": 1.025, "al": 0, "su": 0, "rbc": "normal", "pc": "normal",
                "pcc": "notpresent", "ba": "notpresent", "bgr": 100, "bu": 25, "sc": 0.9, "sod": 141,
                "pot": 4.2, "hemo": 15.5, "pcv": 46, "wc": 7500, "rc": 5.2, "htn": "no", "dm": "no",
                "cad": "no", "appet": "good", "pe": "no", "ane": "no",
            },
            "high_risk": {
                "age": 62, "bp": 90, "sg": 1.01, "al": 3, "su": 1, "rbc": "abnormal", "pc": "abnormal",
                "pcc": "present", "ba": "notpresent", "bgr": 210, "bu": 90, "sc": 4.5, "sod": 130,
                "pot": 5.2, "hemo": 9.2, "pcv": 28, "wc": 9800, "rc": 3.4, "htn": "yes", "dm": "yes",
                "cad": "no", "appet": "poor", "pe": "yes", "ane": "yes",
            },
        },
    },
    "kidney_stone_service": {
        "dataset": "D14_Kidney_Stone",
        "raw_file": "kidney-stone-dataset.csv",
        "prep_config": {"label": "S1: Clean Baseline", "use_fe": False, "use_fs": False, "aug": "none"},
        "candidates": ["AdaBoost", "Calibrated AdaBoost", "XGBoost"],
        "min_cv_f1": 0.0,
        "notebook_adaboost": {"cv_f1": 0.8387, "test_acc": 0.7222, "test_recall": 0.8889},
        "fields": STONE_FIELDS,
        "required_fields": list(STONE_FIELDS),
        "validation": {"min_fields": 6, "core_markers": [], "min_core_markers": 0},
        "outcome": "kidney stone",
        "figure": "shap_global_d14_stone.png",
        "figure_title": "D14 Kidney Stone: what drives the predicted risk",
        "sample_presets": {
            "healthy": {"gravity": 1.010, "ph": 6.5, "osmo": 400, "cond": 17.0, "urea": 170, "calc": 1.5},
            "high_risk": {"gravity": 1.028, "ph": 5.3, "osmo": 900, "cond": 24.0, "urea": 400, "calc": 9.0},
        },
    },
}


def load_split(service: dict):
    """Stage A cleaning followed by the stratified 80/20 split."""
    df = CLEANERS[service["dataset"]](pd.read_csv(RAW_DIR / service["raw_file"]))
    X, y = df.drop(columns=["target"]), df["target"]
    return X, train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def build_candidates(service: dict, X_tr, y_tr):
    """{name: (unfitted estimator, tuned params)} with hyperparameters searched on X_tr."""
    def pipeline(clf):
        return build_pipeline(service["dataset"], clf, service["prep_config"])

    tuned, params = {}, {}

    def tune(key):
        if key not in tuned:
            clf, grid = BASE_MODELS[key]
            search = GridSearchCV(
                pipeline(clf), {f"clf__{k}": v for k, v in grid.items()}, scoring="f1", n_jobs=1,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            )
            search.fit(X_tr, y_tr)
            params[key] = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
            tuned[key] = search.best_estimator_.named_steps["clf"]
        return tuned[key]

    candidates = {}
    for name in service["candidates"]:
        if name == "AdaBoost":
            candidates[name] = (pipeline(tune("ada")), params["ada"])
        elif name == "Calibrated AdaBoost":
            # The whole pipeline is wrapped, so the sigmoid is fitted on real held-out
            # patients and never on SMOTE samples.
            estimator = CalibratedClassifierCV(pipeline(tune("ada")), method="sigmoid", cv=5)
            candidates[name] = (estimator, params["ada"])
        elif name == "XGBoost":
            candidates[name] = (pipeline(tune("xgb")), params["xgb"])
        elif name == "Stacking":
            stacking = StackingClassifier(
                estimators=[(key, tune(key)) for key in ("rf", "xgb", "gb", "lr")],
                final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
                cv=5, stack_method="predict_proba", n_jobs=1,
            )
            candidates[name] = (pipeline(stacking), {key: params[key] for key in ("rf", "xgb", "gb", "lr")})
        else:
            raise ValueError(f"Unknown candidate: {name}")
    return candidates


def evaluate(estimator, X_tr, X_te, y_tr, y_te):
    """Repeated 5x3 CV on the training split, then a refit scored on the hold-out."""
    cv = cross_validate(
        estimator, X_tr, y_tr,
        cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE),
        scoring={"f1": "f1", "roc_auc": "roc_auc", "neg_log_loss": "neg_log_loss"},
    )
    model = estimator.fit(X_tr, y_tr)
    pred, prob = model.predict(X_te), model.predict_proba(X_te)[:, 1]
    return model, {
        "cv_f1": cv["test_f1"].mean(),
        "cv_auc": cv["test_roc_auc"].mean(),
        "cv_logloss": -cv["test_neg_log_loss"].mean(),
        "test_acc": accuracy_score(y_te, pred),
        "test_recall": recall_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        "test_auc": roc_auc_score(y_te, prob),
        "test_logloss": log_loss(y_te, prob),
    }


def select_model(table: pd.DataFrame, min_cv_f1: float) -> str:
    """See the module docstring; `table` has one row per candidate."""
    eligible = table[table["cv_f1"] >= min_cv_f1]
    if eligible.empty:
        raise RuntimeError(f"No candidate reaches CV F1 >= {min_cv_f1}:\n{table}")
    calibrated = eligible[eligible["cv_logloss"] <= eligible["cv_logloss"].min() + LOG_LOSS_TOLERANCE]
    return calibrated["cv_f1"].idxmax()


def serve_single_threaded(model):
    """Thread pools cost more than they save on the small batches scored at inference."""
    pipelines = [c.estimator for c in model.calibrated_classifiers_] if hasattr(
        model, "calibrated_classifiers_") else [model]
    for pipe in pipelines:
        if "fs" in pipe.named_steps:
            pipe.named_steps["fs"].estimator_.n_jobs = 1


def schema_entry(dataset: str, best_model: str, prep_config: dict, model_path: Path, X: pd.DataFrame) -> dict:
    """Basic description of one service's raw inputs.

    Cell 15 of src/kidney_modeling.ipynb imports this, so keep the signature.
    """
    features = []
    for col in X.columns:
        numeric = pd.api.types.is_numeric_dtype(X[col])
        features.append({
            "name": col,
            "type": "numeric" if numeric else "categorical",
            "allowed_values": None if numeric else sorted(X[col].dropna().unique().tolist()),
        })
    return {
        "dataset": dataset,
        "best_model": best_model,
        "prep_config": prep_config,
        "artifact_path": model_path.relative_to(ROOT).as_posix(),
        "raw_input_features": features,
    }


def web_schema_entry(service: dict, best_model: str, model_path: Path, background_path: Path,
                     X: pd.DataFrame) -> dict:
    """schema_entry plus everything the web form and service.py need."""
    entry = schema_entry(service["dataset"], best_model, service["prep_config"], model_path, X)
    for feature in entry["raw_input_features"]:
        label, unit, low, high = service["fields"][feature["name"]]
        feature.update({
            "label": label,
            "unit": unit,
            "required": feature["name"] in service["required_fields"],
            "min": low,
            "max": high,
        })
    return {
        **entry,
        "background_path": background_path.relative_to(ROOT).as_posix(),
        "validation": service["validation"],
        "risk_bands": RISK_BANDS,
        "sample_presets": service["sample_presets"],
    }


def train_service(name: str, service: dict):
    X, (X_tr, X_te, y_tr, y_te) = load_split(service)
    fitted, rows, params = {}, {}, {}
    for candidate, (estimator, tuned) in build_candidates(service, X_tr, y_tr).items():
        fitted[candidate], rows[candidate] = evaluate(estimator, X_tr, X_te, y_tr, y_te)
        params[candidate] = tuned
    table = pd.DataFrame(rows).T
    chosen = select_model(table, service["min_cv_f1"])
    model = fitted[chosen]
    serve_single_threaded(model)

    background, _ = train_test_split(
        X_tr, train_size=BACKGROUND_ROWS, stratify=y_tr, random_state=RANDOM_STATE
    )
    background = background.reset_index(drop=True)
    model_path = MODELS_DIR / f"{name}_best_pipeline.joblib"
    background_path = MODELS_DIR / f"{name.removesuffix('_service')}_xai_background.joblib"
    joblib.dump(model, model_path)
    joblib.dump(background, background_path)

    entry = web_schema_entry(service, chosen, model_path, background_path, X)
    entry["tuned_params"] = params[chosen]
    entry["metrics"] = {k: round(float(v), 4) for k, v in table.loc[chosen].items()}

    presets = {
        key: float(model.predict_proba(to_frame(values, entry["raw_input_features"]))[0, 1])
        for key, values in service["sample_presets"].items()
    }
    test_prob = model.predict_proba(X_te)[:, 1]

    print(f"\n=== {name} ({service['dataset']}) ===")
    print(table.to_string(float_format="{:.4f}".format))
    print(f"Selected: {chosen}   tuned params: {params[chosen]}")
    print("Preset probabilities: " + ", ".join(f"{k} {v:.4f}" for k, v in presets.items()))
    print(
        f"Test patients: highest healthy {test_prob[y_te == 0].max():.3f} "
        f"(median {pd.Series(test_prob[y_te == 0]).median():.3f}), "
        f"lowest diseased {test_prob[y_te == 1].min():.3f} "
        f"(median {pd.Series(test_prob[y_te == 1]).median():.3f})"
    )
    for key, expected in service["notebook_adaboost"].items():
        actual = table.loc["AdaBoost", key]
        if abs(actual - expected) > 5e-4:
            print(f"AdaBoost DIFFERS from notebook on {key}: {actual:.4f} vs {expected:.4f}")

    rows_to_plot = X
    if len(X) > GLOBAL_SHAP_ROWS:
        rows_to_plot, _ = train_test_split(
            X, train_size=GLOBAL_SHAP_ROWS, stratify=pd.concat([y_tr, y_te]).loc[X.index],
            random_state=RANDOM_STATE,
        )
    plot_global(
        model, background, rows_to_plot, entry["raw_input_features"], FIGURES_DIR / service["figure"],
        f"{service['figure_title']}\n{chosen}, {len(rows_to_plot)} patients", service["outcome"],
    )
    print(f"Global SHAP plot: {(FIGURES_DIR / service['figure']).relative_to(ROOT)}")
    return entry


def main():
    # scikit-learn 1.10 deprecates LogisticRegression(C=...), but older supported versions need it.
    warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
    MODELS_DIR.mkdir(exist_ok=True)
    schema = {name: train_service(name, service) for name, service in SERVICES.items()}
    (MODELS_DIR / "kidney_web_schema.json").write_text(
        json.dumps(schema, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nArtifacts and schema written to {MODELS_DIR}")


if __name__ == "__main__":
    main()
