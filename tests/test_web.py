"""Web app: routes, presets, validation, HTMX fragments, offline assets, diabetes slot."""

import json
import math
import re
from html import unescape
from html.parser import HTMLParser

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.diabetes.preprocessing import build_pipeline
from src.diseases.intake import parse_patient
from src.diseases.registry import SERVICES
from src.kidney.train import SERVICES as KIDNEY_TRAINING, load_split
from src.web import main
from src.web.presets import HELD_OUT_KIDNEY, NOTICE, presets
from tests.test_registry import diabetes_rows

HTMX = {"HX-Request": "true"}
SLUGS = ["healthy_multi_organ", "high_risk_multi_disease", "kidney", "heart", "liver",
         "skin_lesion", "dermatology"]
SUBTYPES = {"liver_covid", "skin_dermatology"}


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as test_client:
        yield test_client


class Page(HTMLParser):
    """What a browser would submit from the page's form, and the assets the page loads."""

    def __init__(self, text):
        super().__init__()
        self.fields, self.services, self.assets = {}, [], []
        self._select = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "link", "img"):
            self.assets += [a[k] for k in ("src", "href") if k in a]
        if tag == "input" and a.get("type") == "checkbox" and "checked" in a:
            self.services.append(a["value"])
        elif tag == "input" and a.get("type") == "text":
            self.fields[a["name"]] = a["value"]
        elif tag == "select":
            self._select = a["name"]
            self.fields[self._select] = ""
        elif tag == "option" and "selected" in a:
            self.fields[self._select] = a["value"]

    @property
    def data(self):
        return {**self.fields, "services": self.services}


def cards(text) -> dict:
    """{service_id: (status, card html)}"""
    return {m.group(1): (m.group(2), m.group(0)) for m in re.finditer(
        r'<article[^>]*data-card="(\w+)" data-status="(\w+)".*?</article>', text, re.S)}


def submit(client, data):
    return client.post("/assess", data=data, headers=HTMX)


def run_preset(client, slug) -> dict:
    form = client.get(f"/preset/{slug}", headers=HTMX)
    response = submit(client, Page(form.text).data)
    assert response.status_code == 200
    return cards(response.text)


# ---------------------------------------------------------------- pages and assets

def test_index_and_health(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "Academic CRISP-DM + XAI Decision-Support Prototype — Not a Medical Diagnosis" in page.text
    assert "No assessment yet" in page.text
    assert sorted(Page(page.text).services) == sorted(s for s in SERVICES if s != "liver_covid")

    health = client.get("/health").json()
    assert health["services"] == {
        s: "pending_model" if s == "diabetes" else "ready" for s in SERVICES}
    assert health["counts"] == {"ready": 8, "pending_model": 1, "total": 9}


def test_every_input_of_every_service_is_on_the_form(client):
    from src.diseases.intake import canonical_fields

    assert set(Page(client.get("/").text).fields) == set(canonical_fields())


def test_panel_defaults(client):
    text = client.get("/").text
    assert "Recorded Liver Cancer Case Analysis (HCC vs. ICC — Not Screening)" in text
    assert "Clinical Signs (11)" in text and "Biopsy Findings (22)" in text
    assert "Pending Model (Schema Ready)" in text
    assert "liver_covid" not in Page(text).services
    assert not re.search(r"<details[^>]* open", text)  # everything starts collapsed


@pytest.mark.parametrize("path", ["/", *[f"/preset/{s}" for s in SLUGS]])
def test_no_external_assets(client, path):
    text = client.get(path).text
    assets = Page(text).assets
    assert assets and all(a.startswith("/static/") or a == "data:," for a in assets), assets
    assert "http://" not in text and "https://" not in text


def test_static_assets_are_local(client):
    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert not re.search(r"@import|url\(|https?://", css.text)
    script = client.get("/static/htmx.min.js")
    assert script.status_code == 200 and 'version:"2.0.4"' in script.text
    assert client.get("/docs").status_code == client.get("/redoc").status_code == 404


# ---------------------------------------------------------------- presets

def test_preset_names(client):
    assert list(presets()) == SLUGS
    assert client.get("/preset/lungs").status_code == 404


@pytest.mark.parametrize("slug", SLUGS)
def test_preset_form(client, slug):
    preset = presets()[slug]
    fragment = client.get(f"/preset/{slug}", headers=HTMX)
    assert fragment.status_code == 200
    assert "<html" not in fragment.text and 'hx-swap-oob="innerHTML"' in fragment.text
    assert NOTICE in fragment.text
    form = Page(fragment.text)
    assert sorted(form.services) == sorted(preset.services)
    # The browser posts exactly the preset's values.
    assert parse_patient(form.fields) == parse_patient(preset.patient)

    full = client.get(f"/preset/{slug}")  # without JavaScript
    assert full.status_code == 200 and "<html" in full.text
    assert Page(full.text).data == form.data


@pytest.mark.parametrize("slug", SLUGS)
def test_preset_assessment(client, slug):
    shown = run_preset(client, slug)
    assert sorted(shown) == sorted(presets()[slug].services)
    for service_id, (status, card) in shown.items():
        if service_id == "diabetes":
            assert status == "pending_model"
            continue
        assert status == "ready", service_id
        assert card.count('class="shap-row') >= 1
        assert ("card-subtype" in card) == (service_id in SUBTYPES)


def test_healthy_preset_is_low_and_omits_subtypes(client):
    shown = run_preset(client, "healthy_multi_organ")
    assert not SUBTYPES & set(shown)
    for service_id, (status, card) in shown.items():
        if status == "ready":
            assert "pill-low" in card, service_id


def test_high_risk_preset_flags_every_service(client):
    shown = run_preset(client, "high_risk_multi_disease")
    for service_id, (status, card) in shown.items():
        if status == "ready":
            assert "pill-high" in card or "pill-moderate" in card, service_id


@pytest.mark.parametrize("slug, service_id, towards, away", [
    ("liver", "liver_covid", "Pushes toward HCC", "Pushes toward ICC"),
    ("dermatology", "skin_dermatology", "Supports predicted class",
     "Pushes away from predicted class"),
])
def test_subtype_cards_never_speak_of_risk(client, slug, service_id, towards, away):
    _, card = run_preset(client, slug)[service_id]
    assert towards in card and away in card
    assert "risk" not in card.lower()
    assert not re.search(r"pill-(low|moderate|high)|band-|Threshold: 0\.(10|754)", card)
    assert "Model probability" in card


def test_captions_thresholds_and_caveats(client):
    shown = {s: unescape(card) for s, (_, card) in run_preset(client, "high_risk_multi_disease").items()}
    for name in ("ckd", "kidney_stone"):
        assert "Calibrated probability" in shown[name]
    for name in ("liver_ilpd", "liver_bupa", "heart", "skin_lesion"):
        assert "Model probability" in shown[name] and "Calibrated" not in shown[name]
    assert "Threshold: 0.754" in shown["liver_ilpd"]
    assert "Threshold: 0.10" in shown["skin_lesion"]
    assert "n=90" in shown["kidney_stone"]
    assert "selector" in shown["liver_bupa"]
    assert "precision 0.30" in shown["skin_lesion"]
    assert "Out of training range" in shown["liver_bupa"]
    assert "Increases risk" in shown["heart"] and "Decreases risk" in shown["heart"]


def test_derived_values_are_disclosed(client):
    for slug in ("healthy_multi_organ", "high_risk_multi_disease", "heart"):
        text = client.get(f"/preset/{slug}", headers=HTMX).text
        assert "Fasting glucose 100 mg/dL is a stand-in" in text


def test_preset_kidney_rows_are_held_out_rows():
    for (service_id, label), row in HELD_OUT_KIDNEY.items():
        _, (_, x_test, _, y_test) = load_split(KIDNEY_TRAINING[f"{service_id}_service"])
        matches = [i for i, (_, held) in enumerate(x_test.iterrows())
                   if all(math.isclose(held[k], v) if isinstance(v, (int, float)) else held[k] == v
                          for k, v in row.items())]
        assert matches and y_test.iloc[matches[0]] == label, (service_id, label)


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("data, expected", [
    ({}, "No patient data entered"),
    ({"age": "", "sex": "", "services": ["heart"]}, "No patient data entered"),
    ({"age": "50"}, "No service selected"),
    ({"age": "-5", "services": ["heart"]}, "from 0 to 130"),
    ({"age": "200", "services": ["heart"]}, "from 0 to 130"),
    ({"alt": "abc", "services": ["liver_ilpd"]}, "a number, 0 or more"),
    ({"alt": "inf", "services": ["liver_ilpd"]}, "a number, 0 or more"),
    ({"sex": "robot", "services": ["heart"]}, "must be one of: Female, Male, Other"),
    ({"erythema": "7", "services": ["skin_dermatology"]}, "must be one of: 0, 1, 2, 3"),
    ({"shoe_size": "42", "services": ["heart"]}, "is not a known field"),
    ({"age": "50", "services": ["lungs"]}, "Unknown services"),
])
def test_bad_submissions_get_a_banner(client, data, expected):
    response = submit(client, data)
    assert response.status_code == 422
    text = unescape(response.text)
    assert 'role="alert"' in text and expected in text and "<html" not in text


def test_all_bad_fields_are_reported_and_marked(client):
    response = submit(client, {"age": "200", "potassium": "-1", "services": ["ckd"]})
    assert 'data-invalid="age,potassium"' in response.text


def test_blank_form_as_served_gets_a_banner(client):
    response = submit(client, Page(client.get("/").text).data)
    assert response.status_code == 422 and "No patient data entered" in response.text


def test_uploaded_file_is_rejected_cleanly(client):
    response = client.post("/assess", data={"services": "heart"},
                           files={"age": ("a.txt", b"1")}, headers=HTMX)
    assert response.status_code == 422 and "role=\"alert\"" in response.text


def test_without_htmx_the_full_page_keeps_the_input(client):
    response = client.post("/assess", data={"age": "200", "services": ["heart"]})
    assert response.status_code == 422 and "<html" in response.text
    form = Page(response.text)
    assert form.fields["age"] == "200" and form.services == ["heart"]

    good = client.post("/assess", data=Page(client.get("/preset/heart").text).data)
    assert good.status_code == 200 and "<html" in good.text and "heart" in cards(good.text)


def test_unexpected_errors_are_not_a_bare_500(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "assess", broken)
    response = submit(client, {"age": "50", "services": ["heart"]})
    assert response.status_code == 500
    assert "The assessment failed" in response.text and "boom" not in response.text


def test_skipped_card_lists_the_missing_fields(client):
    response = submit(client, {"age": "50", "sex": "male", "services": ["heart"]})
    status, card = cards(response.text)["heart"]
    assert response.status_code == 200 and status == "skipped_insufficient_fields"
    for label in ("Chest pain type", "Maximum heart rate", "ST segment slope"):
        assert label in card
    assert "shap" not in card


# ---------------------------------------------------------------- diabetes

def test_diabetes_card_is_pending_by_default(client):
    response = submit(client, {"age": "50", "services": ["diabetes"]})
    status, card = cards(response.text)["diabetes"]
    assert status == "pending_model" and "src/diabetes/preprocessing.py" in card


def test_diabetes_card_activates_when_a_model_appears(client, tmp_path, monkeypatch):
    """Stand-in model on random rows; no template, route or form change."""
    rows = diabetes_rows()
    adapter = SERVICES["diabetes"]
    entry = {**adapter.entry, "artifact_path": str(tmp_path / "model.joblib"),
             "background_path": str(tmp_path / "background.joblib")}
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"diabetes": entry}))
    monkeypatch.setattr(adapter, "schema_path", schema)
    model = build_pipeline(LogisticRegression()).fit(rows, np.arange(len(rows)) % 2)
    joblib.dump(model, entry["artifact_path"])
    joblib.dump(rows.head(50), entry["background_path"])

    assert client.get("/health").json()["services"]["diabetes"] == "ready"
    assert "Pending Model (Schema Ready)" not in client.get("/").text

    response = submit(client, {
        "age": "50", "sex": "female", "bmi": "31", "fasting_glucose": "150", "hypertension": "yes",
        "services": ["diabetes"]})
    status, card = cards(response.text)["diabetes"]
    assert response.status_code == 200 and status == "ready"
    assert 'class="shap-row' in card and "Model probability" in card
