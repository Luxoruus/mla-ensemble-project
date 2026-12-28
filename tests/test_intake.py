"""One patient form -> each model's fields, codes and units."""

import math

import pytest

from src.diseases.intake import canonical_fields, parse_patient, service_payload
from src.diseases.registry import assess

SERVICES = ["ckd", "kidney_stone", "liver_ilpd", "liver_bupa", "liver_covid", "heart",
            "skin_lesion", "skin_dermatology", "diabetes"]


def payloads(**patient):
    values = parse_patient(patient)
    return {name: service_payload(name, values) for name in SERVICES}


def test_age():
    p = payloads(age="54")
    assert p["ckd"]["age"] == p["heart"]["age"] == p["skin_lesion"]["age"] == 54
    assert p["skin_dermatology"]["age"] == p["diabetes"]["age"] == 54
    assert p["liver_ilpd"]["Age"] == p["liver_covid"]["Age"] == 54
    assert "age" not in p["kidney_stone"] and "Age" not in p["liver_bupa"]


@pytest.mark.parametrize("sex, ilpd, covid, heart, lesion, diabetes", [
    ("female", "Female", "F", 0, "female", "Female"),
    ("Male", "Male", "M", 1, "male", "Male"),
    ("other", None, None, None, "unknown", "Other"),
])
def test_sex(sex, ilpd, covid, heart, lesion, diabetes):
    p = payloads(sex=sex)
    assert p["liver_ilpd"]["Gender"] == ilpd
    assert p["liver_covid"]["Gender"] == covid
    assert p["heart"]["sex"] == heart
    assert p["skin_lesion"]["sex"] == lesion
    assert p["diabetes"]["sex"] == diabetes


def test_blood_pressure():
    p = payloads(systolic_bp=140, diastolic_bp=85)
    assert p["heart"]["resting_bp"] == p["diabetes"]["systolic_bp"] == 140
    assert p["ckd"]["bp"] == p["diabetes"]["diastolic_bp"] == 85


@pytest.mark.parametrize("glucose, flag", [(119, 0), (120, 0), (120.5, 1)])
def test_fasting_glucose_sets_the_heart_flag(glucose, flag):
    p = payloads(fasting_glucose=glucose)
    assert p["heart"]["fasting_bs"] == flag
    assert p["diabetes"]["glucose"] == glucose
    assert p["ckd"]["bgr"] is None


def test_random_glucose_is_separate_from_fasting():
    p = payloads(random_glucose=200)
    assert p["ckd"]["bgr"] == p["diabetes"]["glucose"] == 200
    assert p["heart"]["fasting_bs"] is None
    both = payloads(random_glucose=200, fasting_glucose=90)
    assert both["diabetes"]["glucose"] == 200 and both["heart"]["fasting_bs"] == 0


@pytest.mark.parametrize("blank", [0, "0", "", None, "?"])
def test_blank_or_zero_cholesterol_is_missing(blank):
    p = payloads(total_cholesterol=blank)
    assert p["heart"]["cholesterol"] is None and p["diabetes"]["total_chol"] is None


def test_cholesterol():
    p = payloads(total_cholesterol=230)
    assert p["heart"]["cholesterol"] == p["diabetes"]["total_chol"] == 230


def test_urine_specific_gravity():
    p = payloads(urine_specific_gravity=1.02)
    assert p["ckd"]["sg"] == p["kidney_stone"]["gravity"] == 1.02


def test_liver_enzymes():
    p = payloads(alt=30, ast=40, alp=100)
    ilpd, bupa = p["liver_ilpd"], p["liver_bupa"]
    assert (ilpd["Alamine_Aminotransferase"], ilpd["Aspartate_Aminotransferase"],
            ilpd["Alkaline_Phosphotase"]) == (30, 40, 100)
    assert (bupa["sgpt"], bupa["sgot"], bupa["alkphos"]) == (30, 40, 100)


@pytest.mark.parametrize("answer, code", [("yes", 1), ("No", 0)])
def test_hypertension_and_coronary_disease(answer, code):
    p = payloads(hypertension=answer, coronary_artery_disease=answer)
    assert p["ckd"]["htn"] == p["ckd"]["cad"] == answer.lower()
    assert p["diabetes"]["hypertension"] == p["diabetes"]["heart_disease"] == code


def test_similar_urine_and_blood_fields_stay_separate():
    p = payloads(urine_albumin_grade=3, serum_albumin=4.1, blood_urea=40, urine_urea=300)
    assert p["ckd"]["al"] == 3 and p["liver_ilpd"]["Albumin"] == 4.1
    assert p["ckd"]["bu"] == 40 and p["kidney_stone"]["urea"] == 300


def test_every_model_field_is_reachable_from_the_form():
    patient = {name: (f["allowed_values"][0] if f["allowed_values"] else 1)
               for name, f in canonical_fields().items()}
    patient["sex"] = "male"
    for name, payload in payloads(**patient).items():
        assert not [k for k, v in payload.items() if v is None], name


@pytest.mark.parametrize("patient", [
    {"age": -1}, {"age": 400}, {"alt": -5}, {"alt": "high"}, {"alt": math.inf}, {"age": True},
    {"sex": "robot"}, {"chest_pain": 5}, {"diagnosis_month": 13}, {"diagnosis_month": 0},
    {"performance_status": 9}, {"erythema": 4},
    {"hypertension": "maybe"}, {"not_a_field": 1},
])
def test_impossible_values_raise(patient):
    with pytest.raises(ValueError):
        parse_patient(patient)


def test_all_problems_are_reported_together():
    with pytest.raises(ValueError, match="'age'.*'sex'"):
        parse_patient({"age": -1, "sex": "x"})


def test_st_depression_may_be_negative():
    assert parse_patient({"oldpeak": -1.5}) == {"oldpeak": -1.5}


def test_out_of_range_value_still_predicts_with_a_warning():
    patient = {"mcv": 90, "alp": 600, "alt": 30, "ast": 25, "gammagt": 40, "drinks": 2}
    [result] = assess(patient, ["liver_bupa"], explain=False)
    assert result["status"] == "ready" and result["probability"] is not None
    assert "Alkaline phosphatase 600 is outside the training range" in result["confidence_note"]


def test_kidney_out_of_range_warning():
    patient = {"age": 1, "diastolic_bp": 80, "hemoglobin": 14, "serum_creatinine": 1,
               "random_glucose": 100}
    [result] = assess(patient, ["ckd"], explain=False)
    assert "Age 1 is outside the training range" in result["confidence_note"]
