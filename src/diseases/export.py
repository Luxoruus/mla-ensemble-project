"""Shared export step of the liver, heart and skin training scripts.

Writes a pipeline, its 50-row SHAP background and the entry of the web schema,
after checking that the pipeline reloads in a fresh process.
"""

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.diseases.intake import to_canonical

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42
BACKGROUND_ROWS = 50
TARGET_SPECIFICITY = 0.90

_RELOAD = """
import joblib, json, sys
model, rows = joblib.load(sys.argv[1]), joblib.load(sys.argv[2])
print(json.dumps(model.predict_proba(rows).tolist()))
"""


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def oof_thresholds(model, X_train, y_train) -> dict:
    """Youden threshold and the 90 %-specificity threshold, from out-of-fold train predictions."""
    folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    p = cross_val_predict(clone(model), X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    y = np.asarray(y_train)
    cuts = np.unique(p)
    sensitivity = np.array([(p[y == 1] >= t).mean() for t in cuts])
    specificity = np.array([(p[y == 0] < t).mean() for t in cuts])
    best = int(np.argmax(sensitivity + specificity))
    strict = cuts[specificity >= TARGET_SPECIFICITY]
    high = float(strict[0]) if len(strict) else 1.0
    return {
        "threshold": float(cuts[best]),
        "risk_bands": {"moderate": float(cuts[best]), "high": max(high, float(cuts[best]))},
        "oof_sensitivity": round(float(sensitivity[best]), 4),
        "oof_specificity": round(float(specificity[best]), 4),
    }


def evaluate(model, X_test, y_test, threshold) -> dict:
    p = model.predict_proba(X_test)
    if p.shape[1] > 2:
        predicted = p.argmax(axis=1)
        metrics = {"test_acc": accuracy_score(y_test, predicted),
                   "test_f1_macro": f1_score(y_test, predicted, average="macro")}
    else:
        predicted = (p[:, 1] >= threshold).astype(int)
        metrics = {"test_auc": roc_auc_score(y_test, p[:, 1]),
                   "test_acc": accuracy_score(y_test, predicted),
                   "test_recall": recall_score(y_test, predicted),
                   "test_precision": precision_score(y_test, predicted, zero_division=0),
                   "test_f1": f1_score(y_test, predicted)}
    return {name: round(float(value), 4) for name, value in metrics.items()}


def _plain(value):
    if pd.isna(value):
        return None
    if isinstance(value, str):
        return value
    number = float(value)
    return int(number) if number.is_integer() else number


def reference_rows(service_id, model, X_test, y_test, threshold, features) -> list:
    """One typical correctly classified held-out patient per class (median confidence).

    Only complete rows inside the training ranges qualify, so presets raise no warning.
    `features` are the described ones, with their `train_range`.
    """
    p = model.predict_proba(X_test)
    y = np.asarray(y_test)
    predicted = p.argmax(axis=1) if p.shape[1] > 2 else (p[:, 1] >= threshold).astype(int)
    complete = X_test[[f["name"] for f in features]].notna().all(axis=1).to_numpy().copy()
    for f in features:
        if "train_range" in f:
            complete &= X_test[f["name"]].between(*f["train_range"]).to_numpy()
    rows = []
    for label in np.unique(y):
        candidates = np.flatnonzero((y == label) & (predicted == label) & complete)
        if not len(candidates):
            continue
        score = p[candidates, label] if p.shape[1] > 2 else p[candidates, 1]
        chosen = candidates[np.argsort(score, kind="stable")[len(candidates) // 2]]
        row = {f["name"]: _plain(X_test.iloc[chosen][f["name"]]) for f in features}
        patient, derived = to_canonical(service_id, row)
        rows.append({
            "true_class": int(label),
            "probability": float(p[chosen, label] if p.shape[1] > 2 else p[chosen, 1]),
            "inputs": row,
            "patient": patient,
            "derived_fields": derived,
        })
    return rows


def export_service(service_id, *, dataset, model_name, model, features, splits,
                   threshold=0.5, risk_bands=None, extra=None) -> dict:
    """Save the fitted `model` and return its schema entry."""
    X_train, X_test, y_train, y_test = splits
    background, _ = train_test_split(
        X_train, train_size=BACKGROUND_ROWS, stratify=y_train, random_state=RANDOM_STATE
    )
    background = background.reset_index(drop=True)
    model_path = MODELS_DIR / f"{service_id}_service_best_pipeline.joblib"
    background_path = MODELS_DIR / f"{service_id}_xai_background.joblib"
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    joblib.dump(background, background_path)

    reloaded = subprocess.run(
        [sys.executable, "-c", _RELOAD, str(model_path), str(background_path)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if reloaded.returncode:
        raise RuntimeError(f"{service_id} does not reload in a fresh process:\n{reloaded.stderr}")
    if not np.allclose(json.loads(reloaded.stdout), model.predict_proba(background)):
        raise RuntimeError(f"{service_id} predicts differently after reloading")

    described = []
    for f in features:
        item = dict(f)
        if f["type"] == "numeric":
            item["train_range"] = [_plain(X_train[f["name"]].min()), _plain(X_train[f["name"]].max())]
        described.append(item)

    metrics = evaluate(model, X_test, y_test, threshold)
    print(f"{service_id:18s} {model_name:20s} threshold {threshold:.4f}  {metrics}")
    return {
        "dataset": dataset,
        "best_model": model_name,
        "probability_type": "model",
        "artifact_path": model_path.relative_to(ROOT).as_posix(),
        "background_path": background_path.relative_to(ROOT).as_posix(),
        "raw_input_features": described,
        "threshold": threshold,
        "risk_bands": risk_bands,
        "metrics": metrics,
        "reference_rows": reference_rows(service_id, model, X_test, y_test, threshold, described),
        **(extra or {}),
    }


def write_schema(filename: str, schema: dict):
    (MODELS_DIR / filename).write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(f"Schema written to models/{filename}")
