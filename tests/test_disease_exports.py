"""Exported liver, heart and skin pipelines: fresh-process loading and held-out metrics."""

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pytest

from src.diseases.export import evaluate
from src.heart import train as heart
from src.liver import train as liver
from src.skin import train as skin

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {
    name: entry
    for track in ("liver", "heart", "skin")
    for name, entry in json.loads((ROOT / "models" / f"{track}_web_schema.json").read_text()).items()
}
SPLITS = {
    **{name: (lambda name=name: liver.load_split(name)) for name in liver.SERVICES},
    "heart": heart.load_split,
    **{name: (lambda name=name: skin.load_split(name)) for name in skin.LOADERS},
}

# Held-out metrics reported by each team, at the threshold the team used.
BENCHMARKS = {
    "liver_bupa": (0.5, {"test_auc": 0.8181, "test_f1": 0.75, "test_recall": 0.825, "test_acc": 0.6812}),
    "liver_ilpd": (0.5, {"test_auc": 0.8242, "test_f1": 0.8172, "test_recall": 0.9383, "test_acc": 0.7018}),
    "liver_covid": (None, {"test_auc": 0.9628, "test_f1": 0.9268, "test_recall": 0.9194, "test_acc": 0.90}),
    "heart": (0.5, {"test_auc": 0.929, "test_recall": 0.922, "test_precision": 0.913, "test_f1": 0.917}),
    "skin_lesion": (0.10, {"test_auc": 0.828, "test_recall": 0.863}),
    "skin_dermatology": (None, {"test_acc": 0.959, "test_f1_macro": 0.954}),
}


def test_all_six_services_are_exported():
    assert set(SCHEMA) == set(BENCHMARKS)


@pytest.mark.parametrize("path", sorted(p.name for p in (ROOT / "models").glob("*.joblib")))
def test_artifact_loads_in_a_fresh_process(path):
    code = "import joblib, sys; joblib.load(sys.argv[1])"
    run = subprocess.run([sys.executable, "-c", code, str(ROOT / "models" / path)],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("name", BENCHMARKS)
def test_held_out_metrics_match_the_team_benchmark(name):
    threshold, expected = BENCHMARKS[name]
    model = joblib.load(ROOT / SCHEMA[name]["artifact_path"])
    _, X_test, _, y_test = SPLITS[name]()
    actual = evaluate(model, X_test, y_test, threshold or SCHEMA[name]["threshold"])
    for metric, value in expected.items():
        assert actual[metric] == pytest.approx(value, abs=0.02), metric


@pytest.mark.parametrize("name", BENCHMARKS)
def test_background_has_50_raw_rows(name):
    background = joblib.load(ROOT / SCHEMA[name]["background_path"])
    assert list(background.columns) == [f["name"] for f in SCHEMA[name]["raw_input_features"]]
    assert len(background) == 50


@pytest.mark.parametrize("name", ["liver_bupa", "liver_ilpd"])
def test_out_of_fold_thresholds(name):
    entry = SCHEMA[name]
    bands = entry["risk_bands"]
    assert bands["moderate"] == entry["threshold"] <= bands["high"]
    assert 0 < entry["oof_sensitivity"] <= 1 and 0 < entry["oof_specificity"] <= 1
