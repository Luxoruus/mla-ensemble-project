"""Smoke tests for the exported kidney artifacts: raw JSON in, probability out."""

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SCHEMA = json.loads((MODELS / "kidney_web_schema.json").read_text(encoding="utf-8"))

CKD_SICK = {
    "age": 62, "bp": 90, "sg": 1.01, "al": 3, "su": 1, "rbc": "abnormal", "pc": "abnormal",
    "pcc": "present", "ba": "notpresent", "bgr": 210, "bu": 90, "sc": 4.5, "sod": 130, "pot": 5.2,
    "hemo": 9.2, "pcv": 28, "wc": 9800, "rc": 3.4, "htn": "yes", "dm": "yes", "cad": "no",
    "appet": "poor", "pe": "yes", "ane": "yes",
}
CKD_HEALTHY = {
    "age": 35, "bp": 70, "sg": 1.025, "al": 0, "su": 0, "rbc": "normal", "pc": "normal",
    "pcc": "notpresent", "ba": "notpresent", "bgr": 100, "bu": 25, "sc": 0.9, "sod": 141, "pot": 4.2,
    "hemo": 15.5, "pcv": 46, "wc": 7500, "rc": 5.2, "htn": "no", "dm": "no", "cad": "no",
    "appet": "good", "pe": "no", "ane": "no",
}
STONE = {"gravity": 1.021, "ph": 5.6, "osmo": 850, "cond": 25.0, "urea": 340, "calc": 7.5}

OPTIONAL_LABS = ["rbc", "pc", "sod", "pot", "wc", "rc"]
SAMPLES = {"ckd_service": CKD_SICK, "kidney_stone_service": STONE}


@pytest.fixture(scope="module")
def models():
    return {name: joblib.load(ROOT / entry["artifact_path"]) for name, entry in SCHEMA.items()}


def probability(model, patient: dict) -> float:
    proba = model.predict_proba(pd.DataFrame([patient]))
    assert proba.shape == (1, 2)
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    assert proba.sum() == pytest.approx(1.0)
    assert model.predict(pd.DataFrame([patient]))[0] in (0, 1)
    return float(proba[0, 1])


def test_fresh_process_loads_and_predicts_from_raw_json():
    code = """
import json, sys, joblib, pandas as pd
for path, patient in json.load(sys.stdin):
    model = joblib.load(path)
    print(model.predict_proba(pd.DataFrame([patient]))[0, 1])
"""
    payload = [[SCHEMA[n]["artifact_path"], SAMPLES[n]] for n in SCHEMA]
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, input=json.dumps(payload),
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert all(0 <= float(p) <= 1 for p in result.stdout.split())
    assert len(result.stdout.split()) == 2


@pytest.mark.parametrize("name", list(SAMPLES))
def test_schema_matches_model_inputs(name, models):
    features = SCHEMA[name]["raw_input_features"]
    names = [f["name"] for f in features]
    assert names == list(models[name].named_steps["fe"].feature_names_in_)
    assert set(names) == set(SAMPLES[name])
    assert not any(n == "id" or n.startswith("Unnamed") for n in names)
    for feature in features:
        if feature["type"] == "categorical":
            assert SAMPLES[name][feature["name"]] in feature["allowed_values"]


def test_ckd_separates_clear_cases(models):
    model = models["ckd_service"]
    assert probability(model, CKD_SICK) > 0.5 > probability(model, CKD_HEALTHY)


def test_stone_prediction(models):
    probability(models["kidney_stone_service"], STONE)


@pytest.mark.parametrize("base", [CKD_SICK, CKD_HEALTHY], ids=["sick", "healthy"])
@pytest.mark.parametrize("missing", [OPTIONAL_LABS, list(CKD_SICK)[1:]], ids=["labs", "all_but_age"])
def test_ckd_accepts_null_values(base, missing, models):
    probability(models["ckd_service"], {**base, **dict.fromkeys(missing)})


def test_string_noise_matches_clean_input(models):
    model = models["ckd_service"]
    noisy = {**CKD_SICK, "dm": "\tyes", "cad": " no", "pcv": "\t28", "wc": "9800", "rc": "\t?"}
    assert probability(model, noisy) == probability(model, {**CKD_SICK, "rc": None})


def test_unparseable_numeric_is_rejected(models):
    with pytest.raises(ValueError):
        models["ckd_service"].predict_proba(pd.DataFrame([{**CKD_SICK, "sc": "high"}]))


@pytest.mark.parametrize("name", list(SAMPLES))
def test_missing_column_is_rejected(name, models):
    patient = dict(SAMPLES[name])
    patient.popitem()
    with pytest.raises(ValueError, match="Missing input columns"):
        models[name].predict_proba(pd.DataFrame([patient]))


@pytest.mark.parametrize("name", list(SAMPLES))
def test_index_columns_are_ignored(name, models):
    expected = probability(models[name], SAMPLES[name])
    for index_value in (0, 399):
        leaked = {"id": index_value, "Unnamed: 0": index_value, **SAMPLES[name]}
        assert probability(models[name], leaked) == expected
