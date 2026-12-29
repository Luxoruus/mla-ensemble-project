"""The seven one-click demo patients, composed from held-out test rows.

Liver, heart and skin rows are `reference_rows` of the web schemas. The kidney
schema has none (its `sample_presets` are hand-written), so one correctly
classified row of each held-out kidney split is copied below; tests/test_web.py
checks that the rows really are in those splits.

Rows come from different people and datasets. Where two rows fill the same form
field, the first one passed to `_merge` wins, and the preset's notes say which.
"""

from dataclasses import dataclass
from functools import lru_cache

from src.diseases.intake import canonical_names
from src.diseases.registry import DEFAULT_SERVICES, SERVICES

NOTICE = "Composite example (held-out dataset rows)"

# {model field: value}, keyed by (kidney service, true class).
HELD_OUT_KIDNEY = {
    ("ckd", 0): {
        "age": 23, "bp": 80, "sg": 1.025, "al": 0, "su": 0, "rbc": "normal", "pc": "normal",
        "pcc": "notpresent", "ba": "notpresent", "bgr": 111, "bu": 34, "sc": 1.1, "sod": 145,
        "pot": 4.0, "hemo": 14.3, "pcv": 41, "wc": 7200, "rc": 5.0, "htn": "no", "dm": "no",
        "cad": "no", "appet": "good", "pe": "no", "ane": "no",
    },
    ("ckd", 1): {
        "age": 69, "bp": 70, "sg": 1.01, "al": 3, "su": 4, "rbc": "normal", "pc": "abnormal",
        "pcc": "notpresent", "ba": "notpresent", "bgr": 264, "bu": 87, "sc": 2.7, "sod": 130,
        "pot": 4.0, "hemo": 12.5, "pcv": 37, "wc": 9600, "rc": 4.1, "htn": "yes", "dm": "yes",
        "cad": "yes", "appet": "good", "pe": "yes", "ane": "no",
    },
    ("kidney_stone", 0): {
        "gravity": 1.02, "ph": 5.68, "osmo": 876, "cond": 35.8, "urea": 308, "calc": 4.49,
    },
    ("kidney_stone", 1): {
        "gravity": 1.027, "ph": 5.4, "osmo": 840, "cond": 24.5, "urea": 395, "calc": 7.64,
    },
}


@dataclass(frozen=True)
class Preset:
    slug: str
    title: str
    summary: str
    services: tuple
    patient: dict
    notes: tuple


def _row(service_id: str, true_class: int) -> tuple:
    """(form values, names of stand-in values) of one held-out row."""
    if (service_id, true_class) in HELD_OUT_KIDNEY:
        names = canonical_names(service_id)
        row = HELD_OUT_KIDNEY[service_id, true_class]
        return {names[field]: value for field, value in row.items()}, []
    for row in SERVICES[service_id].entry["reference_rows"]:
        if row["true_class"] == true_class:
            return dict(row["patient"]), list(row["derived_fields"])
    raise LookupError(f"No reference row of class {true_class} for {service_id}")


def _merge(*rows) -> tuple:
    """(patient, stand-in fields that survived). Earlier rows win on shared fields."""
    patient, derived = {}, []
    for values, stand_ins in rows:
        for field, value in values.items():
            if field not in patient:
                patient[field] = value
                if field in stand_ins:
                    derived.append(field)
    return patient, derived


def _preset(slug, title, summary, services, rows, *notes) -> Preset:
    patient, derived = _merge(*rows)
    if "fasting_glucose" in derived:
        notes += (f"Fasting glucose {patient['fasting_glucose']} mg/dL is a stand-in: the heart "
                  "data only records whether it is above 120.",)
    return Preset(slug, title, summary, tuple(services), patient, notes)


@lru_cache(maxsize=1)
def presets() -> dict:
    healthy_services = [s for s in DEFAULT_SERVICES if s != "skin_dermatology"]
    age = ({"age": _row("ckd", 1)[0]["age"]}, [])
    # Diabetes has no complete held-out row, so only BMI is added, by hand.
    healthy_bmi, high_bmi = ({"bmi": 22.4}, []), ({"bmi": 34.6}, [])
    bmi_note = "BMI is an illustrative value, not taken from a dataset row."
    return {p.slug: p for p in [
        _preset(
            "healthy_multi_organ", "Healthy, multi-organ",
            "Low-risk rows for kidney, stone, liver, heart, skin lesion and diabetes.",
            healthy_services,
            [_row("heart", 0), _row("liver_bupa", 0), _row("kidney_stone", 0), _row("ckd", 0),
             _row("liver_ilpd", 0), _row("skin_lesion", 0), healthy_bmi],
            "Age and sex come from the heart row, liver enzymes from the BUPA row, urine specific "
            "gravity from the stone row.",
            "Tumour subtype and dermatology differential are left out: neither dataset has "
            "healthy patients.",
            bmi_note,
        ),
        _preset(
            "high_risk_multi_disease", "High risk, multi-disease",
            "Disease-positive rows across kidney, stone, liver, heart, skin lesion and diabetes.",
            healthy_services,
            [age, _row("heart", 1), _row("liver_ilpd", 1), _row("kidney_stone", 1),
             _row("ckd", 1), _row("liver_bupa", 1), _row("skin_lesion", 1), high_bmi],
            "Age comes from the CKD row, sex from the heart row, liver enzymes from the ILPD row, "
            "urine specific gravity from the stone row.",
            bmi_note,
        ),
        _preset(
            "kidney", "Kidney",
            "CKD and kidney stone, both positive rows.",
            ["ckd", "kidney_stone"],
            [_row("kidney_stone", 1), _row("ckd", 1)],
            "Urine specific gravity comes from the stone row.",
        ),
        _preset(
            "heart", "Heart", "One positive heart row.", ["heart"], [_row("heart", 1)],
        ),
        _preset(
            "liver", "Liver + tumour subtype",
            "ILPD and BUPA positive rows, plus a recorded HCC case.",
            ["liver_ilpd", "liver_bupa", "liver_covid"],
            [_row("liver_ilpd", 1), _row("liver_bupa", 1), _row("liver_covid", 1)],
            "Age, sex and liver enzymes come from the ILPD row; the tumour fields from the HCC row.",
        ),
        _preset(
            "skin_lesion", "Skin lesion", "One lesion that deserves review.",
            ["skin_lesion"], [_row("skin_lesion", 1)],
        ),
        _preset(
            "dermatology", "Dermatology", "Six-class differential: a lichen planus row.",
            ["skin_dermatology"], [_row("skin_dermatology", 2)],
        ),
    ]}
