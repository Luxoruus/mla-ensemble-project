"""One flat patient form -> each model's own field names, units and codes.

`parse_patient` validates the canonical fields, `service_payload` converts them
for one service. Impossible values raise ValueError; blank means missing.
Urine albumin grade and serum albumin, like blood urea and urine urea, are
separate fields on purpose.
"""

import math
import numbers
from collections.abc import Mapping
from functools import lru_cache

from src.diabetes.preprocessing import FEATURES as DIABETES_FEATURES
from src.heart.preprocessing import FEATURES as HEART_FEATURES
from src.kidney.service import load_schema as load_kidney_schema
from src.liver.preprocessing import D5_FEATURES, D6_FEATURES, D7_FEATURES
from src.skin.preprocessing import CLINICAL, D15_FEATURES, D16_FEATURES, HISTOLOGY

MISSING_TOKENS = {"", "?", "nan"}
ZERO_MEANS_MISSING = {"total_cholesterol", "systolic_bp", "diastolic_bp"}
MAY_BE_NEGATIVE = {"oldpeak"}
MINIMUM = {"diagnosis_month": 1}
MAXIMUM = {"age": 130, "diagnosis_month": 12, "performance_status": 5,
           "urine_albumin_grade": 5, "urine_sugar_grade": 5}
YES_NO = ["no", "yes"]

# Fields that several models use. canonical: (label, unit, allowed, {service: model field})
SHARED = {
    "age": ("Age", "years", None, {
        "ckd": "age", "liver_ilpd": "Age", "liver_covid": "Age", "heart": "age",
        "skin_lesion": "age", "skin_dermatology": "age", "diabetes": "age"}),
    "sex": ("Sex", "", ["female", "male", "other"], {
        "liver_ilpd": "Gender", "liver_covid": "Gender", "heart": "sex",
        "skin_lesion": "sex", "diabetes": "sex"}),
    "systolic_bp": ("Systolic blood pressure", "mm Hg", None,
                    {"heart": "resting_bp", "diabetes": "systolic_bp"}),
    "diastolic_bp": ("Diastolic blood pressure", "mm Hg", None,
                     {"ckd": "bp", "diabetes": "diastolic_bp"}),
    "fasting_glucose": ("Fasting blood glucose", "mg/dL", None,
                        {"heart": "fasting_bs", "diabetes": "glucose"}),
    "random_glucose": ("Random blood glucose", "mg/dL", None, {"ckd": "bgr", "diabetes": "glucose"}),
    "total_cholesterol": ("Total cholesterol", "mg/dL", None,
                          {"heart": "cholesterol", "diabetes": "total_chol"}),
    "urine_specific_gravity": ("Urine specific gravity", "", None,
                               {"ckd": "sg", "kidney_stone": "gravity"}),
    "alt": ("ALT (SGPT)", "IU/L", None,
            {"liver_ilpd": "Alamine_Aminotransferase", "liver_bupa": "sgpt"}),
    "ast": ("AST (SGOT)", "IU/L", None,
            {"liver_ilpd": "Aspartate_Aminotransferase", "liver_bupa": "sgot"}),
    "alp": ("Alkaline phosphatase", "IU/L", None,
            {"liver_ilpd": "Alkaline_Phosphotase", "liver_bupa": "alkphos"}),
    "hypertension": ("Hypertension", "", YES_NO, {"ckd": "htn", "diabetes": "hypertension"}),
    "coronary_artery_disease": ("Coronary artery / heart disease", "", YES_NO,
                                {"ckd": "cad", "diabetes": "heart_disease"}),
}

# Fields used by one model. service: {canonical: model field}
SPECIFIC = {
    "ckd": {
        "urine_albumin_grade": "al", "urine_sugar_grade": "su", "urine_rbc": "rbc", "pus_cells": "pc",
        "pus_cell_clumps": "pcc", "bacteria": "ba", "blood_urea": "bu", "serum_creatinine": "sc",
        "sodium": "sod", "potassium": "pot", "hemoglobin": "hemo", "packed_cell_volume": "pcv",
        "white_cell_count": "wc", "red_cell_count": "rc", "diabetes_mellitus": "dm",
        "appetite": "appet", "pedal_edema": "pe", "anemia": "ane",
    },
    "kidney_stone": {
        "urine_ph": "ph", "osmolality": "osmo", "conductivity": "cond",
        "urine_urea": "urea", "urine_calcium": "calc",
    },
    "liver_bupa": {"mcv": "mcv", "gammagt": "gammagt", "drinks": "drinks"},
    "liver_ilpd": {
        "total_bilirubin": "Total_Bilirubin", "direct_bilirubin": "Direct_Bilirubin",
        "total_protein": "Total_Protiens", "serum_albumin": "Albumin",
        "albumin_globulin_ratio": "Albumin_and_Globulin_Ratio",
    },
    "liver_covid": {
        "diagnosis_period": "Year", "diagnosis_month": "Month",
        "mode_presentation": "Mode_Presentation", "tumour_size": "Size",
        "treatment": "Treatment_grps", "survival_from_mdm": "Survival_fromMDM",
        "vital_status": "Alive_Dead", "performance_status": "PS",
        "known_cirrhosis": "Prev_known_cirrhosis",
    },
    "heart": {name: name for name in
              ["chest_pain", "resting_ecg", "max_hr", "exercise_angina", "oldpeak", "st_slope"]},
    "skin_lesion": {"localization": "localization"},
    "skin_dermatology": {name: name for name in CLINICAL + HISTOLOGY},
    "diabetes": {name: name for name in [
        "smoking_history", "bmi", "waist_hip_ratio", "stroke", "phys_activity", "diff_walk",
        "gen_hlth", "pregnancies", "diabetes_pedigree", "insulin", "skin_thickness", "hdl",
        "chol_hdl_ratio"]},
}

SEX_CODES = {
    "liver_ilpd": {"female": "Female", "male": "Male"},
    "liver_covid": {"female": "F", "male": "M"},
    "heart": {"female": 0, "male": 1},
    "skin_lesion": {"female": "female", "male": "male", "other": "unknown"},
    "diabetes": {"female": "Female", "male": "Male", "other": "Other"},
}


@lru_cache(maxsize=None)
def model_features(service_id: str) -> tuple:
    """The model's own raw input fields, in model order."""
    if service_id in ("ckd", "kidney_stone"):
        return tuple(load_kidney_schema()[f"{service_id}_service"]["raw_input_features"])
    return tuple({
        "liver_bupa": D5_FEATURES, "liver_ilpd": D6_FEATURES, "liver_covid": D7_FEATURES,
        "heart": HEART_FEATURES, "skin_lesion": D15_FEATURES, "skin_dermatology": D16_FEATURES,
        "diabetes": DIABETES_FEATURES,
    }[service_id])


@lru_cache(maxsize=None)
def canonical_names(service_id: str) -> dict:
    """{model field: canonical field}. A field fed by two canonical ones keeps the preferred one."""
    names = {native: canonical for canonical, native in SPECIFIC.get(service_id, {}).items()}
    for canonical, (_, _, _, targets) in SHARED.items():
        if service_id in targets:
            names[targets[service_id]] = canonical
    if service_id == "diabetes":
        names["glucose"] = "random_glucose"
    return names


@lru_cache(maxsize=1)
def canonical_fields() -> dict:
    """Every accepted form field: {name: {label, unit, allowed_values, services}}."""
    fields = {
        name: {"label": label, "unit": unit, "allowed_values": allowed, "services": sorted(targets)}
        for name, (label, unit, allowed, targets) in SHARED.items()
    }
    for service_id, mapping in SPECIFIC.items():
        by_name = {f["name"]: f for f in model_features(service_id)}
        for canonical, native in mapping.items():
            feature = by_name[native]
            fields[canonical] = {
                "label": feature["label"], "unit": feature["unit"],
                "allowed_values": feature["allowed_values"], "services": [service_id],
            }
    return fields


def _is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in MISSING_TOKENS
    return isinstance(value, float) and math.isnan(value)


def _number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, numbers.Real)):
        raise ValueError
    number = float(value)
    if not math.isfinite(number) or (number < 0 and name not in MAY_BE_NEGATIVE):
        raise ValueError
    if not MINIMUM.get(name, -math.inf) <= number <= MAXIMUM.get(name, math.inf):
        raise ValueError
    return number


def _category(value, allowed: list):
    if isinstance(allowed[0], str):
        if not isinstance(value, str):
            raise ValueError
        matches = [a for a in allowed if a.lower() == value.strip().lower()]
    else:
        number = float(value) if not isinstance(value, bool) else int(value)
        matches = [a for a in allowed if a == number]
    if not matches:
        raise ValueError
    return matches[0]


def parse_patient(patient: Mapping) -> dict:
    """{canonical field: value} for the fields provided. All problems are reported at once."""
    if not isinstance(patient, Mapping):
        raise ValueError("Patient must be an object mapping field names to values.")
    fields = canonical_fields()
    errors, values = [], {}
    unknown = sorted(str(k) for k in patient if k not in fields)
    if unknown:
        errors.append(f"Unknown fields: {unknown}")
    for name, raw in patient.items():
        if name not in fields or _is_blank(raw):
            continue
        allowed = fields[name]["allowed_values"]
        try:
            value = _number(name, raw) if allowed is None else _category(raw, allowed)
        except (ValueError, TypeError, OverflowError):
            expected = f"one of {allowed}" if allowed else "a valid number"
            errors.append(f"'{name}' must be {expected}, got {raw!r}")
            continue
        if not (value == 0 and name in ZERO_MEANS_MISSING):
            values[name] = value
    if errors:
        raise ValueError("Invalid patient input: " + "; ".join(errors))
    return values


def _convert(canonical: str, value, service_id: str):
    if value is None:
        return None
    if canonical == "sex":
        return SEX_CODES[service_id].get(value)
    if canonical == "fasting_glucose" and service_id == "heart":
        return int(value > 120)
    if canonical in ("hypertension", "coronary_artery_disease") and service_id == "diabetes":
        return int(value == "yes")
    return value


def service_payload(service_id: str, values: dict) -> dict:
    """{model field: value or None} for one service, from parsed canonical values."""
    names = canonical_names(service_id)
    payload = {}
    for feature in model_features(service_id):
        native = feature["name"]
        canonical = names[native]
        payload[native] = _convert(canonical, values.get(canonical), service_id)
    if service_id == "diabetes" and payload["glucose"] is None:
        payload["glucose"] = values.get("fasting_glucose")
    return payload


def to_canonical(service_id: str, row: dict) -> tuple:
    """A model-space row back to form fields: (patient, names of representative values).

    Heart only stores whether fasting glucose exceeds 120 mg/dL, so a stand-in
    value is returned for it and flagged.
    """
    names = canonical_names(service_id)
    patient, derived = {}, []
    for native, value in row.items():
        if _is_blank(value):
            continue
        canonical = names[native]
        if canonical == "sex":
            value = {code: name for name, code in SEX_CODES[service_id].items()}[value]
        elif canonical == "fasting_glucose" and service_id == "heart":
            value = 140 if value == 1 else 100
            derived.append(canonical)
        patient[canonical] = value
    return patient, derived
