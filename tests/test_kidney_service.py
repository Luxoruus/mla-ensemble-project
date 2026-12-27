"""Service layer: calibration sanity, input validation and SHAP output integrity."""

import json
import math
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from src.kidney.service import (
    ROOT,
    load_schema,
    load_service,
    predict_ckd,
    predict_kidney_stone,
    validate,
)
from src.kidney.train import SERVICES, load_split, select_model
from src.kidney.xai import shap_matrix, to_frame

SCHEMA = load_schema()
CKD = SCHEMA["ckd_service"]["sample_presets"]
STONE = SCHEMA["kidney_stone_service"]["sample_presets"]
PREDICT = {"ckd_service": predict_ckd, "kidney_stone_service": predict_kidney_stone}
CASES = [(name, preset) for name in PREDICT for preset in ("healthy", "high_risk")]
MINIMAL_CKD = {"age": 50, "bp": 80, "bgr": 110, "sc": 1.0, "hemo": 14.0}


# ---------------------------------------------------------------- calibration

def test_ckd_presets_are_clearly_separated():
    healthy, sick = predict_ckd(CKD["healthy"]), predict_ckd(CKD["high_risk"])
    assert healthy["probability"] < 0.10 and sick["probability"] > 0.90
    assert (healthy["prediction"], healthy["risk_band"]) == (0, "low")
    assert (sick["prediction"], sick["risk_band"]) == (1, "high")


def test_stone_presets_are_separated():
    assert predict_kidney_stone(STONE["healthy"])["risk_band"] == "low"
    assert predict_kidney_stone(STONE["high_risk"])["risk_band"] == "high"


@pytest.mark.parametrize("name, max_log_loss", [("ckd_service", 0.03), ("kidney_stone_service", 0.60)])
def test_exported_model_log_loss(name, max_log_loss):
    assert SCHEMA[name]["metrics"]["cv_logloss"] <= (0.03 if name == "ckd_service" else 0.45)
    _, (_, X_te, _, y_te) = load_split(SERVICES[name])
    probability = load_service(name)[0].predict_proba(X_te)[:, 1]
    assert log_loss(y_te, probability) <= max_log_loss
    if name == "ckd_service":
        assert np.median(probability[y_te == 0]) < 0.05
        assert np.median(probability[y_te == 1]) > 0.95


def test_selection_prefers_log_loss_then_f1():
    table = pd.DataFrame(
        {"cv_f1": [0.999, 0.993, 0.995, 0.980], "cv_logloss": [0.300, 0.030, 0.035, 0.010]},
        index=["overconfident", "a", "b", "below_floor"],
    )
    assert select_model(table, min_cv_f1=0.99) == "b"
    with pytest.raises(RuntimeError):
        select_model(table, min_cv_f1=1.0)


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize(
    "payload",
    [
        {},
        dict.fromkeys(CKD["healthy"]),
        dict.fromkeys(CKD["healthy"], ""),
        {"id": 1, "Unnamed: 0": 1},
        {k: MINIMAL_CKD[k] for k in list(MINIMAL_CKD)[1:]},  # four fields
        {"age": 50, "bp": 80, "bgr": 110, "sod": 140, "sc": 1.0},  # one core marker
    ],
    ids=["empty", "all_null", "all_blank", "index_only", "four_fields", "one_core_marker"],
)
def test_ckd_rejects_insufficient_input(payload):
    with pytest.raises(ValueError, match="required"):
        predict_ckd(payload)


def test_ckd_accepts_minimal_input():
    result = predict_ckd(MINIMAL_CKD)
    assert result["missing_fields_count"] == len(CKD["healthy"]) - len(MINIMAL_CKD)


@pytest.mark.parametrize("field", list(STONE["healthy"]))
def test_stone_requires_every_field(field):
    for payload in (
        {**STONE["healthy"], field: None},
        {k: v for k, v in STONE["healthy"].items() if k != field},
    ):
        with pytest.raises(ValueError, match=field):
            predict_kidney_stone(payload)


@pytest.mark.parametrize("value", ["maybe", "y", 1, True])
def test_invalid_category_is_rejected_with_allowed_values(value):
    with pytest.raises(ValueError, match=r"'htn' must be one of \['no', 'yes'\]"):
        predict_ckd({**CKD["healthy"], "htn": value})


@pytest.mark.parametrize("value", ["high", "1,5", -1, "inf", True, [1.0]])
def test_invalid_number_is_rejected(value):
    with pytest.raises(ValueError, match="'sc' must be a non-negative number"):
        predict_ckd({**CKD["healthy"], "sc": value})


def test_unknown_field_is_rejected():
    with pytest.raises(ValueError, match="hemoglobin"):
        predict_ckd({**CKD["healthy"], "hemoglobin": 15})


def test_all_errors_are_reported_together():
    with pytest.raises(ValueError) as error:
        predict_ckd({**CKD["healthy"], "htn": "maybe", "sc": "high"})
    assert "'htn'" in str(error.value) and "'sc'" in str(error.value)


def test_non_mapping_payload_is_rejected():
    with pytest.raises(ValueError):
        predict_ckd([CKD["healthy"]])


def test_case_and_whitespace_are_normalized():
    noisy = {**CKD["high_risk"], "htn": " Yes ", "appet": "POOR\t", "sc": " 4.5 "}
    assert validate("ckd_service", noisy) == validate("ckd_service", CKD["high_risk"])
    assert predict_ckd(noisy) == predict_ckd(CKD["high_risk"])


def test_blank_and_null_markers_are_missing():
    result = predict_ckd({**CKD["healthy"], "rbc": "", "pc": "?", "sod": "nan", "wc": float("nan")})
    assert result["missing_fields_count"] == 4


@pytest.mark.parametrize("name", list(PREDICT))
def test_index_keys_are_ignored(name):
    patient = SCHEMA[name]["sample_presets"]["healthy"]
    assert PREDICT[name]({"id": 7, "Unnamed: 0": 7, **patient}) == PREDICT[name](patient)


# ---------------------------------------------------------------- SHAP

@pytest.mark.parametrize("name, preset", CASES)
def test_local_explanations(name, preset):
    patient = SCHEMA[name]["sample_presets"][preset]
    result = PREDICT[name](patient, include_explanation=True)
    explanations = result["explanations"]

    assert set(result) == {
        "service", "prediction", "label", "probability", "risk_band",
        "missing_fields_count", "explanations",
    }
    assert 1 <= len(explanations) <= 5
    for item in explanations:
        assert set(item) == {"feature", "raw_value", "shap_value", "direction"}
        assert item["raw_value"] == patient[item["feature"]]
        assert isinstance(item["shap_value"], float) and math.isfinite(item["shap_value"])
        expected = "increases_risk" if item["shap_value"] > 0 else "decreases_risk"
        assert item["direction"] == expected
    sizes = [abs(item["shap_value"]) for item in explanations]
    assert sizes == sorted(sizes, reverse=True)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("name", list(PREDICT))
def test_explanations_are_deterministic_and_keep_global_rng(name):
    patient = SCHEMA[name]["sample_presets"]["high_risk"]
    np.random.seed(0)
    first = PREDICT[name](patient, include_explanation=True)
    after = np.random.random()
    np.random.seed(0)
    assert after == np.random.random()
    assert PREDICT[name](patient, include_explanation=True) == first


@pytest.mark.parametrize(
    "name, patient",
    [(n, SCHEMA[n]["sample_presets"][p]) for n, p in CASES] + [("ckd_service", MINIMAL_CKD)],
)
def test_shap_values_add_up_to_the_prediction(name, patient):
    """prediction - average prediction over the background = sum of SHAP values."""
    model, background, entry = load_service(name)
    features = entry["raw_input_features"]
    values = validate(name, patient)
    row = to_frame(values, features)
    contributions = shap_matrix(model, background, row, features)[0]

    missing = [f for f, v in values.items() if v is None]
    reference = background.copy()
    reference[missing] = np.nan
    base = model.predict_proba(reference)[:, 1].mean()

    assert model.predict_proba(row)[0, 1] - base == pytest.approx(contributions.sum(), abs=1e-6)
    assert all(contributions[i] == 0 for i, f in enumerate(features) if f["name"] in missing)


def test_missing_fields_are_not_explained():
    result = predict_ckd(MINIMAL_CKD, include_explanation=True, top_k=24)
    assert {item["feature"] for item in result["explanations"]} <= set(MINIMAL_CKD)


@pytest.mark.parametrize("name", list(PREDICT))
def test_explanation_latency(name):
    patient = SCHEMA[name]["sample_presets"]["high_risk"]
    load_service(name)
    start = time.perf_counter()
    PREDICT[name](patient, include_explanation=True)
    assert time.perf_counter() - start < 1.5


@pytest.mark.parametrize("name", list(PREDICT))
def test_background_sample(name):
    _, background, entry = load_service(name)
    assert 0 < len(background) <= 50
    assert list(background.columns) == [f["name"] for f in entry["raw_input_features"]]


@pytest.mark.parametrize("figure", ["shap_global_d12_ckd.png", "shap_global_d14_stone.png"])
def test_global_shap_plots_exist(figure):
    data = (ROOT / "reports" / "figures" / figure).read_bytes()
    assert data.startswith(b"\x89PNG") and len(data) > 10_000
