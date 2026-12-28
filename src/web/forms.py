"""Form layout, submitted-form checks and result cards: everything the templates show."""

from src.diseases import intake
from src.diseases.contract import PENDING, READY, SKIPPED
from src.diseases.intake import canonical_fields, canonical_names, model_features, parse_patient
from src.diseases.registry import OPT_IN, SERVICES
from src.kidney.service import load_schema as load_kidney_schema
from src.skin.preprocessing import CLINICAL, HISTOLOGY

KIDNEY_THRESHOLD = 0.5  # src.kidney.service predicts at 0.5

GROUPS = [("kidney", "Kidney"), ("heart", "Heart"), ("liver", "Liver"), ("skin", "Skin"),
          ("diabetes", "Diabetes")]

TITLES = {
    "ckd": "Chronic Kidney Disease",
    "kidney_stone": "Kidney Stone (urine analysis)",
    "heart": "Heart Disease",
    "liver_ilpd": "Liver Disease (ILPD panel)",
    "liver_bupa": "Liver Disorder (BUPA enzymes)",
    "liver_covid": "Recorded Liver Cancer Case Analysis (HCC vs. ICC — Not Screening)",
    "skin_lesion": "Skin Lesion Triage",
    "skin_dermatology": "Dermatology Differential (6 diseases)",
    "diabetes": "Diabetes",
}

# Shorter than the schema labels, which spell the codes out; the options carry them instead.
LABELS = {
    "chest_pain": "Chest pain type",
    "resting_ecg": "Resting ECG",
    "st_slope": "ST segment slope",
    "gen_hlth": "General health",
    "inflammatory_monoluclear_inflitrate": "Inflammatory mononuclear infiltrate",
}

_NO_YES = {0: "No", 1: "Yes"}
OPTION_LABELS = {
    "sex": {"female": "Female", "male": "Male", "other": "Other"},
    "chest_pain": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal", 4: "Asymptomatic"},
    "resting_ecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exercise_angina": _NO_YES,
    "st_slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "known_cirrhosis": {"Y": "Yes", "N": "No"},
    "family_history": _NO_YES,
    "stroke": _NO_YES,
    "phys_activity": _NO_YES,
    "diff_walk": _NO_YES,
    "gen_hlth": {1: "1 · Excellent", 2: "2 · Very good", 3: "3 · Good", 4: "4 · Fair", 5: "5 · Poor"},
    "urine_rbc": {"abnormal": "Abnormal", "normal": "Normal"},
    "pus_cells": {"abnormal": "Abnormal", "normal": "Normal"},
    "pus_cell_clumps": {"notpresent": "Not present", "present": "Present"},
    "bacteria": {"notpresent": "Not present", "present": "Present"},
    "appetite": {"good": "Good", "poor": "Poor"},
}

# Legend of the SHAP bars: (raises the explained probability, lowers it).
DIRECTIONS = {
    "liver_covid": ("Pushes toward HCC", "Pushes toward ICC"),
    "skin_dermatology": ("Supports predicted class", "Pushes away from predicted class"),
}
RISK_DIRECTIONS = ("Increases risk", "Decreases risk")


# ---------------------------------------------------------------- fields

def label_of(name: str) -> str:
    return LABELS.get(name) or canonical_fields()[name]["label"]


def _key(value):
    """Compare a preset or posted value with an option: 1, 1.0 and "1" are the same."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value).strip().lower()


def options_of(name: str):
    """[(value, text)] for a categorical field, None for a numeric one."""
    allowed = canonical_fields()[name]["allowed_values"]
    if allowed is None:
        return None
    texts = OPTION_LABELS.get(name, {})
    return [(str(v), texts.get(v, v.capitalize() if isinstance(v, str) else str(v)))
            for v in allowed]


def display_value(name: str, value) -> str:
    """A submitted value as the form showed it, with its unit."""
    options = options_of(name)
    if options:
        return next((text for v, text in options if _key(v) == _key(value)), str(value))
    unit = canonical_fields()[name]["unit"]
    text = f"{value:.6g}" if isinstance(value, float) else str(value)
    return f"{text} {unit}" if unit and unit not in ("0-5", "1-12") else text


def field_view(name: str, values: dict) -> dict:
    meta = canonical_fields()[name]
    raw = values.get(name)
    raw = "" if raw is None else str(raw)
    options = options_of(name)
    if options and raw:
        raw = next((v for v, _ in options if _key(v) == _key(raw)), raw)
    return {"name": name, "label": label_of(name), "unit": meta["unit"], "options": options,
            "value": raw}


def pending(service_id: str) -> bool:
    """True while the service has no exported model (only diabetes can be)."""
    adapter = SERVICES[service_id]
    return service_id == "diabetes" and adapter.load()[0] is None


def _service_view(service_id: str, values: dict, selected) -> dict:
    names = canonical_names(service_id)
    features = model_features(service_id)
    used = [names[f["name"]] for f in features]
    if service_id == "diabetes":
        used = [n for n in used if n != "random_glucose"] + ["random_glucose"]
    own = [n for n in used if n not in intake.SHARED]
    required = [names[f["name"]] for f in features if f["required"]]
    rules = {"min_fields": 0, "core": [], "min_core": 0}
    if service_id == "ckd":
        validation = load_kidney_schema()["ckd_service"]["validation"]
        rules = {"min_fields": validation["min_fields"],
                 "core": [names[m] for m in validation["core_markers"]],
                 "min_core": validation["min_core_markers"]}
        required = []

    if service_id == "skin_dermatology":
        sections = [(f"Clinical Signs ({len(CLINICAL)})", CLINICAL),
                    (f"Biopsy Findings ({len(HISTOLOGY)})", HISTOLOGY)]
    else:
        sections = [("", own)]

    return {
        "id": service_id,
        "title": TITLES[service_id],
        "checked": service_id in selected,
        "pending": pending(service_id),
        "opt_in": service_id in OPT_IN,
        "compact": service_id == "skin_dermatology",
        "open": service_id in selected and any(values.get(n) not in (None, "") for n in own),
        "shared": [label_of(n) for n in used if n in intake.SHARED],
        "count": len(features),
        "own_count": len(own),
        "sections": [{"title": title, "fields": [field_view(n, values) for n in names_]}
                     for title, names_ in sections],
        "fields_attr": ",".join(used),
        "required_attr": ",".join(required),
        "core_attr": ",".join(rules["core"]),
        "min_fields": rules["min_fields"],
        "min_core": rules["min_core"],
        "binary_sex": service_id in ("liver_ilpd", "liver_covid", "heart"),
    }


def form_view(values: dict, selected) -> dict:
    """The whole intake form, filled with `values` and with `selected` services ticked."""
    groups = []
    for group, title in GROUPS:
        services = [_service_view(s, values, selected)
                    for s, adapter in SERVICES.items() if adapter.disease_group == group]
        groups.append({"id": group, "title": title, "services": services})
    return {"shared": [field_view(n, values) for n in intake.SHARED], "groups": groups,
            "zero_missing": ",".join(sorted(intake.ZERO_MEANS_MISSING))}


# ---------------------------------------------------------------- submitted form

def parse_form(form) -> tuple:
    """(patient, selected services) from a submitted form. Blank inputs become None."""
    patient = {}
    for name in form.keys():
        if name == "services":
            continue
        value = form.get(name)
        if not isinstance(value, str):
            value = "(uploaded file)"
        patient[name] = value.strip() or None
    return patient, [s for s in form.getlist("services") if isinstance(s, str)]


def _expected(name: str) -> str:
    options = options_of(name)
    if options:
        return "must be one of: " + ", ".join(text for _, text in options)
    low = intake.MINIMUM.get(name, None if name in intake.MAY_BE_NEGATIVE else 0)
    high = intake.MAXIMUM.get(name)
    if low is not None and high is not None:
        return f"must be a number from {low:g} to {high:g}"
    return "must be a number" if low is None else f"must be a number, {low:g} or more"


def field_errors(patient: dict) -> list:
    """One entry per impossible value, checked by the intake itself."""
    errors = []
    for name, raw in patient.items():
        if raw is None:
            continue
        try:
            parse_patient({name: raw})
        except ValueError:
            known = name in canonical_fields()
            errors.append({
                "field": name,
                "label": label_of(name) if known else name,
                "message": f"{_expected(name)} (got “{raw}”)" if known else "is not a known field",
            })
    return errors


# ---------------------------------------------------------------- results

def _settings(service_id: str) -> tuple:
    """(decision threshold, risk bands) the service is served at."""
    if service_id in ("ckd", "kidney_stone"):
        return KIDNEY_THRESHOLD, load_kidney_schema()[f"{service_id}_service"]["risk_bands"]
    entry = SERVICES[service_id].entry
    return entry["threshold"], entry["risk_bands"]


def _badges(service_id: str, note: str) -> list:
    badges = []
    if service_id == "kidney_stone":
        badges.append("Low confidence · n=90")
    elif service_id == "liver_bupa":
        badges.append("Low confidence · UCI ‘selector’ target")
    elif service_id == "skin_lesion":
        precision = SERVICES[service_id].entry["metrics"]["test_precision"]
        badges.append(f"Low confidence · precision {precision:.2f}")
    if "outside the training range" in note:
        badges.append("Out of training range")
    return badges


def _bars(service_id: str, explanations: list, values: dict) -> list:
    names = canonical_names(service_id)
    raises, lowers = DIRECTIONS.get(service_id, RISK_DIRECTIONS)
    largest = max((abs(e["shap_value"]) for e in explanations), default=0)
    bars = []
    for item in explanations:
        name = names[item["feature"]]
        if values.get(name) is None and name == "random_glucose":
            name = "fasting_glucose"  # diabetes takes either
        shap_value = item["shap_value"]
        bars.append({
            "label": label_of(name),
            "value": display_value(name, values[name]),
            "points": f"{shap_value * 100:+.1f}",
            "positive": shap_value > 0,
            "direction": raises if shap_value > 0 else lowers,
            "width": round(50 * abs(shap_value) / largest, 1),
        })
    return bars


def card_view(result: dict, values: dict) -> dict:
    service_id, status = result["service_id"], result["status"]
    note = result["confidence_note"] or ""
    card = {
        "id": service_id,
        "title": TITLES[service_id],
        "status": status,
        "kind": result["kind"],
        "note": note,
        "missing": [label_of(n) for n in result["missing_fields"]],
    }
    if status != READY:
        return card
    probability = result["probability"]
    threshold, bands = _settings(service_id)
    card.update(
        label=result["label"],
        positive=result["kind"] == "risk" and result["prediction"] == 1,
        percent=f"{probability * 100:.1f}",
        band=result["risk_band"],
        badges=_badges(service_id, note),
        explanations=_bars(service_id, result["explanations"] or [], values),
        legend=DIRECTIONS.get(service_id, RISK_DIRECTIONS),
        threshold_percent=None,
        threshold_text=None,
        band_text=None,
    )
    calibrated = result["probability_type"] == "calibrated"
    card["caption"] = "Calibrated probability" if calibrated else "Model probability"
    if service_id == "liver_covid":
        card["caption"] += " of HCC"
    elif service_id == "skin_dermatology":
        card["caption"] += " of the predicted class"
    if service_id != "skin_dermatology":
        text = f"{threshold:.3f}" if abs(threshold * 100 - round(threshold * 100)) > 1e-6 else f"{threshold:.2f}"
        card["threshold_text"] = f"Threshold: {text}"
        card["threshold_percent"] = round(threshold * 100, 1)
    if bands:
        card["band_text"] = (f"Bands: low < {bands['moderate']:.3f} ≤ moderate < "
                             f"{bands['high']:.3f} ≤ high")
    return card


def results_view(results: list, values: dict, elapsed_ms: float) -> dict:
    statuses = [r["status"] for r in results]
    return {
        "cards": [card_view(r, values) for r in results],
        "ready": statuses.count(READY),
        "skipped": statuses.count(SKIPPED),
        "pending": statuses.count(PENDING),
        "elapsed_ms": round(elapsed_ms),
    }
