"""Train and export the two kidney web services.

Run from the repository root:  python -m src.kidney.train

The model family and preparation config of each service are the winners of the
ablation and benchmark in src/kidney_modeling.ipynb. Only the hyperparameter
search of the winning model is repeated here.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)

from src.kidney.preprocessing import CLEANERS, RANDOM_STATE, build_pipeline

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"

ADABOOST_GRID = {"clf__n_estimators": [50, 100, 150], "clf__learning_rate": [0.1, 0.5, 1.0]}

SERVICES = {
    "ckd_service": {
        "dataset": "D12_CKD_Raw",
        "raw_file": "kidney_disease.csv",
        "best_model": "AdaBoost",
        "prep_config": {"label": "S4: + Augmentation (smote)", "use_fe": True, "use_fs": True, "aug": "smote"},
        "notebook": {"cv_f1": 0.9958, "cv_logloss": 0.3139, "test_f1": 1.0, "test_logloss": 0.3064},
    },
    "kidney_stone_service": {
        "dataset": "D14_Kidney_Stone",
        "raw_file": "kidney-stone-dataset.csv",
        "best_model": "AdaBoost",
        "prep_config": {"label": "S1: Clean Baseline", "use_fe": False, "use_fs": False, "aug": "none"},
        "notebook": {"cv_f1": 0.8387, "test_acc": 0.7222, "test_recall": 0.8889},
    },
}


def load_split(service: dict):
    """Stage A cleaning followed by the stratified 80/20 split."""
    df = CLEANERS[service["dataset"]](pd.read_csv(RAW_DIR / service["raw_file"]))
    X, y = df.drop(columns=["target"]), df["target"]
    return X, train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def train_service(service: dict):
    X, (X_tr, X_te, y_tr, y_te) = load_split(service)

    def pipeline(**params):
        clf = AdaBoostClassifier(random_state=RANDOM_STATE, **params)
        return build_pipeline(service["dataset"], clf, service["prep_config"])

    search = GridSearchCV(
        pipeline(), ADABOOST_GRID, scoring="f1", n_jobs=1,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    )
    search.fit(X_tr, y_tr)
    params = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}

    cv = cross_validate(
        pipeline(**params), X_tr, y_tr,
        cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE),
        scoring={"f1": "f1", "roc_auc": "roc_auc", "neg_log_loss": "neg_log_loss"},
    )
    model = pipeline(**params).fit(X_tr, y_tr)
    pred, prob = model.predict(X_te), model.predict_proba(X_te)[:, 1]
    metrics = {
        "cv_f1": cv["test_f1"].mean(),
        "cv_auc": cv["test_roc_auc"].mean(),
        "cv_logloss": -cv["test_neg_log_loss"].mean(),
        "test_acc": accuracy_score(y_te, pred),
        "test_recall": recall_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        "test_auc": roc_auc_score(y_te, prob),
        "test_logloss": log_loss(y_te, prob),
    }
    return model, X, params, metrics


def schema_entry(dataset: str, best_model: str, prep_config: dict, model_path: Path, X: pd.DataFrame) -> dict:
    """Web-form description of one service's raw inputs."""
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


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    schema, rows, notes = {}, [], []

    for name, service in SERVICES.items():
        model, X, params, metrics = train_service(service)
        path = MODELS_DIR / f"{name}_best_pipeline.joblib"
        joblib.dump(model, path)
        schema[name] = schema_entry(
            service["dataset"], service["best_model"], service["prep_config"], path, X
        )
        rows.append({"service": name, "model": service["best_model"], **metrics})
        notes.append(f"{name}: tuned params {params}")
        for key, expected in service["notebook"].items():
            if abs(metrics[key] - expected) > 5e-4:
                notes.append(f"{name}: DIFFERS from notebook on {key}: {metrics[key]:.4f} vs {expected:.4f}")

    (MODELS_DIR / "kidney_web_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")

    print(pd.DataFrame(rows).set_index("service").T.to_string(float_format="{:.4f}".format))
    print("\n" + "\n".join(notes))
    print(f"\nArtifacts and schema written to {MODELS_DIR}")


if __name__ == "__main__":
    main()
