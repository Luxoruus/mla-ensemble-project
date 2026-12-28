"""Registry: statuses, contract, SHAP and latency across all services."""

import json
import math
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.diabetes.preprocessing import FEATURES, DiabetesFeatureEngineer, build_pipeline
from src.diseases.contract import Result
from src.diseases.intake import canonical_names, service_payload, parse_patient
from src.diseases.registry import DEFAULT_SERVICES, SERVICES, assess, warm_up
from src.diseases.xai import shap_values, to_frame
from src.kidney.service import load_schema, load_service, predict_ckd, predict_kidney_stone

ACTIVE = [s for s in SERVICES if s != "diabetes"]
ML_SERVICES = [s for s in ACTIVE if s not in ("ckd", "kidney_stone")]


def reference(service_id, index=-1) -> dict:
    return SERVICES[service_id].entry["reference_rows"][index]["patient"]


def composite() -> dict:
    """One form that satisfies every active service."""
    patient = {"sex": "male"}
    for service_id in ("ckd", "kidney_stone"):
        names = canonical_names(service_id)
        preset = load_schema()[f"{service_id}_service"]["sample_presets"]["high_risk"]
        for field, value in preset.items():
            patient.setdefault(names[field], value)
    for service_id in ML_SERVICES:
        for field, value in reference(service_id).items():
            patient.setdefault(field, value)
    return patient


@pytest.fixture(scope="module")
def results():
    warm_up()
    return {r["service_id"]: r for r in assess(composite(), list(SERVICES))}


def test_statuses(results):
    assert {s: r["status"] for s, r in results.items()} == {
        **{s: "ready" for s in ACTIVE}, "diabetes": "pending_model"}


def test_every_result_follows_the_contract(results):
    for result in [*results.values(), *assess({})]:
        assert set(result) == set(Result.__annotations__)
        json.dumps(result, allow_nan=False)


def test_tumour_subtype_is_opt_in():
    assert [r["service_id"] for r in assess({})] == list(DEFAULT_SERVICES)
    assert "liver_covid" not in DEFAULT_SERVICES


def test_kinds_bands_and_probability_types(results):
    for name, r in results.items():
        assert r["kind"] == ("subtype" if name in ("liver_covid", "skin_dermatology") else "risk")
        assert r["probability_type"] == ("calibrated" if name in ("ckd", "kidney_stone") else "model")
        if r["kind"] == "subtype":
            assert r["risk_band"] is None
        elif r["status"] == "ready":
            assert r["risk_band"] in ("low", "moderate", "high")


def test_empty_form_is_skipped_or_pending():
    for r in assess({}, list(SERVICES), explain=False):
        expected = "pending_model" if r["service_id"] == "diabetes" else "skipped_insufficient_fields"
        assert r["status"] == expected, r["service_id"]
        assert r["prediction"] is r["probability"] is r["explanations"] is None


@pytest.mark.parametrize("name", ["liver_ilpd", "liver_covid", "heart"])
def test_sex_other_is_skipped(name):
    [r] = assess({**reference(name), "sex": "other"}, [name])
    assert r["status"] == "skipped_insufficient_fields" and r["missing_fields"] == ["sex"]
    assert "female and male" in r["confidence_note"]


def test_sex_other_still_scores_a_lesion():
    [r] = assess({**reference("skin_lesion"), "sex": "other"}, ["skin_lesion"], explain=False)
    assert r["status"] == "ready"


@pytest.mark.parametrize("name, optional", [
    ("liver_ilpd", ["albumin_globulin_ratio"]),
    ("liver_covid", ["tumour_size", "treatment", "performance_status", "known_cirrhosis"]),
    ("heart", ["total_cholesterol"]),
    ("skin_dermatology", ["age"]),
])
def test_optional_fields_may_be_left_out(name, optional):
    patient = {k: v for k, v in reference(name).items() if k not in optional}
    [r] = assess(patient, [name])
    assert r["status"] == "ready" and sorted(r["missing_fields"]) == sorted(optional)
    assert not {e["feature"] for e in r["explanations"]} & set(optional)


@pytest.mark.parametrize("name", ML_SERVICES)
def test_every_other_field_is_required(name):
    for field in [k for k in reference(name)]:
        patient = {k: v for k, v in reference(name).items() if k != field}
        [r] = assess(patient, [name], explain=False)
        optional = {"albumin_globulin_ratio", "tumour_size", "treatment", "performance_status",
                    "known_cirrhosis", "total_cholesterol"}
        if name == "skin_dermatology":
            optional = {"age"}
        assert (r["status"] == "ready") == (field in optional), field


@pytest.mark.parametrize("name", ML_SERVICES)
def test_reference_rows_are_classified_correctly(name):
    for row in SERVICES[name].entry["reference_rows"]:
        [r] = assess(row["patient"], [name], explain=False)
        expected = row["true_class"] + (1 if name == "skin_dermatology" else 0)
        assert r["prediction"] == expected
        assert "outside the training range" not in (r["confidence_note"] or "")


def test_kidney_results_match_the_kidney_service(results):
    for name, predict in (("ckd", predict_ckd), ("kidney_stone", predict_kidney_stone)):
        payload = service_payload(name, parse_patient(composite()))
        own = predict(payload, include_explanation=True)
        assert results[name]["probability"] == own["probability"]
        assert results[name]["risk_band"] == own["risk_band"]
        assert results[name]["explanations"] == own["explanations"]


def test_shap_values_are_finite(results):
    for name in ACTIVE:
        explanations = results[name]["explanations"]
        assert explanations, name
        for e in explanations:
            assert set(e) == {"feature", "raw_value", "shap_value", "direction"}
            assert math.isfinite(e["shap_value"])
            assert e["direction"] == ("increases_risk" if e["shap_value"] > 0 else "decreases_risk")
        sizes = [abs(e["shap_value"]) for e in explanations]
        assert sizes == sorted(sizes, reverse=True)


@pytest.mark.parametrize("index", range(6))
def test_dermatology_explains_the_predicted_class(index):
    patient = reference("skin_dermatology", index)
    [r] = assess(patient, ["skin_dermatology"])
    model, background = SERVICES["skin_dermatology"].load()
    features = SERVICES["skin_dermatology"].entry["raw_input_features"]
    payload = service_payload("skin_dermatology", parse_patient(patient))
    probabilities = model.predict_proba(to_frame(payload, features))[0]
    assert r["prediction"] == probabilities.argmax() + 1
    assert r["probability"] == pytest.approx(probabilities.max())
    # SHAP is additive: baseline + contributions = the predicted class's probability.
    contributions = shap_values(model, background, payload, features, int(probabilities.argmax()))
    baseline = model.predict_proba(background)[:, probabilities.argmax()].mean()
    assert baseline + contributions.sum() == pytest.approx(r["probability"], abs=1e-6)


def test_selection_errors():
    with pytest.raises(ValueError, match="Unknown services"):
        assess({}, ["lungs"])


def test_warm_latency_across_all_active_services():
    warm_up()
    patient = composite()
    assess(patient, ACTIVE)
    start = time.perf_counter()
    out = assess(patient, ACTIVE, explain=True)
    elapsed = time.perf_counter() - start
    assert all(r["status"] == "ready" for r in out)
    assert elapsed < 2.0, f"{elapsed:.2f}s"


# ---------------------------------------------------------------- diabetes

def diabetes_rows(n=60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = pd.DataFrame({f["name"]: rng.uniform(1, 200, n) for f in FEATURES if f["type"] == "numeric"})
    for f in FEATURES:
        if f["type"] == "categorical":
            rows[f["name"]] = rng.choice(np.array(f["allowed_values"], dtype=object), n)
    return rows[[f["name"] for f in FEATURES]]


def test_diabetes_feature_engineering_follows_v3():
    row = {f["name"]: None for f in FEATURES}
    row.update(age=50, sex="Male", bmi=36, glucose=130, hypertension=1, phys_activity=0)
    out = DiabetesFeatureEngineer().transform(pd.DataFrame([row])).iloc[0]
    assert (out.bmi_obese, out.bmi_severely_obese, out.is_older_adult) == (1, 1, 1)
    assert out.glycemic_flag_noleak == 2
    assert out.cardiometabolic_burden == 4  # hypertension, inactivity, obesity, age
    assert out.diabetes_severity_score_noleak == 6
    assert out.care_triage_tier_noleak == "High_Priority"


def test_diabetes_runs_once_a_model_file_appears(tmp_path, monkeypatch):
    """Stand-in model on random rows: checks the plumbing only."""
    rows = diabetes_rows()
    model = build_pipeline(LogisticRegression()).fit(rows, np.arange(len(rows)) % 2)
    adapter = SERVICES["diabetes"]
    entry = {**adapter.entry, "artifact_path": str(tmp_path / "model.joblib"),
             "background_path": str(tmp_path / "background.joblib")}
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"diabetes": entry}))
    monkeypatch.setattr(adapter, "schema_path", schema)
    patient = {"age": 50, "sex": "other", "bmi": 31}

    assert assess(patient, ["diabetes"])[0]["status"] == "pending_model"
    joblib.dump(model, entry["artifact_path"])
    [without_background] = assess(patient, ["diabetes"])
    assert without_background["status"] == "ready" and without_background["explanations"] is None
    joblib.dump(rows.head(50), entry["background_path"])
    [r] = assess(patient, ["diabetes"])
    assert r["status"] == "ready" and r["explanations"]
    assert assess({"age": 50}, ["diabetes"])[0]["status"] == "skipped_insufficient_fields"
