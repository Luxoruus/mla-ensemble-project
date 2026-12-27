"""Inference and input validation for the two kidney services.

    from src.kidney.service import predict_ckd, predict_kidney_stone
    predict_ckd(payload, include_explanation=True)

`payload` is the decoded JSON or form data. Invalid input raises ValueError.
The fields, allowed values and minimum-input rules come from
models/kidney_web_schema.json, written by `python -m src.kidney.train`.
"""

import json
import math
import numbers
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import joblib

from src.kidney.preprocessing import _is_leakage_column
from src.kidney.xai import explain_patient, to_frame

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "models" / "kidney_web_schema.json"

# Blank form fields and the dataset's own unknown markers.
MISSING_TOKENS = {"", "?", "nan"}

LABELS = {
    "ckd_service": ("Chronic kidney disease unlikely", "Chronic kidney disease likely"),
    "kidney_stone_service": ("Kidney stone unlikely", "Kidney stone likely"),
}


@lru_cache(maxsize=1)
def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_service(name: str):
    """(model, SHAP background, schema entry); call at app start-up to warm the cache."""
    entry = load_schema()[name]
    return joblib.load(ROOT / entry["artifact_path"]), joblib.load(ROOT / entry["background_path"]), entry


def _parse_numeric(value):
    """Float or None; raises ValueError for anything else."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in MISSING_TOKENS:
            return None
    elif isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError
    number = float(value)
    if math.isnan(number):
        return None
    if math.isinf(number) or number < 0:
        raise ValueError
    return number


def validate(name: str, payload: Mapping) -> dict:
    """Normalized {field: value or None} for every schema field.

    All problems are reported together so a form can show them at once.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Payload must be an object mapping field names to values.")
    entry = load_schema()[name]
    features = entry["raw_input_features"]
    values, errors = {}, []

    unknown = sorted(
        str(k) for k in payload
        if not _is_leakage_column(k) and k not in {f["name"] for f in features}
    )
    if unknown:
        errors.append(f"Unknown fields: {unknown}")

    for feature in features:
        field, raw = feature["name"], payload.get(feature["name"])
        values[field] = None
        if feature["type"] == "numeric":
            try:
                values[field] = _parse_numeric(raw)
            except (ValueError, OverflowError):
                errors.append(f"'{field}' must be a non-negative number, got {raw!r}")
        elif raw is not None and not (isinstance(raw, float) and math.isnan(raw)):
            text = raw.strip().lower() if isinstance(raw, str) else raw
            if text in feature["allowed_values"]:
                values[field] = text
            elif not (isinstance(text, str) and text in MISSING_TOKENS):
                errors.append(f"'{field}' must be one of {feature['allowed_values']}, got {raw!r}")

    if not errors:
        errors = _minimum_input_errors(entry, values)
    if errors:
        raise ValueError(f"Invalid {name} input: " + "; ".join(errors))
    return values


def _minimum_input_errors(entry: dict, values: dict) -> list:
    rules = entry["validation"]
    provided = [f for f, v in values.items() if v is not None]
    errors = []
    missing = [f["name"] for f in entry["raw_input_features"] if f["required"] and values[f["name"]] is None]
    if missing:
        errors.append(f"Missing required fields: {missing}")
    if len(provided) < rules["min_fields"]:
        errors.append(f"At least {rules['min_fields']} fields are required, got {len(provided)}")
    core = [f for f in provided if f in rules["core_markers"]]
    if len(core) < rules["min_core_markers"]:
        errors.append(
            f"At least {rules['min_core_markers']} core markers out of {rules['core_markers']} "
            f"are required, got {core}"
        )
    return errors


def risk_band(probability: float, bands: dict) -> str:
    if probability < bands["moderate"]:
        return "low"
    return "moderate" if probability < bands["high"] else "high"


def _predict(name: str, payload: Mapping, include_explanation: bool, top_k: int) -> dict:
    values = validate(name, payload)
    model, background, entry = load_service(name)
    features = entry["raw_input_features"]
    probability = float(model.predict_proba(to_frame(values, features))[0, 1])
    prediction = int(probability >= 0.5)
    return {
        "service": name,
        "prediction": prediction,
        "label": LABELS[name][prediction],
        "probability": probability,
        "risk_band": risk_band(probability, entry["risk_bands"]),
        "missing_fields_count": sum(v is None for v in values.values()),
        "explanations": (
            explain_patient(model, background, values, features, top_k) if include_explanation else None
        ),
    }


def predict_ckd(payload: Mapping, include_explanation: bool = False, top_k: int = 5) -> dict:
    return _predict("ckd_service", payload, include_explanation, top_k)


def predict_kidney_stone(payload: Mapping, include_explanation: bool = False, top_k: int = 5) -> dict:
    return _predict("kidney_stone_service", payload, include_explanation, top_k)
