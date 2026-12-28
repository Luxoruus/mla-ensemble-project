"""One adapter per service: parsed form values in, a contract Result out."""

import json
from functools import lru_cache
from pathlib import Path

import joblib

from src.diseases.contract import PENDING, READY, SKIPPED, make_result
from src.diseases.intake import canonical_names, model_features, service_payload
from src.diseases.xai import explain, to_frame
from src.kidney import service as kidney
from src.skin.preprocessing import D16_CLASSES

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
KIDNEY_RANGES_PATH = MODELS_DIR / "kidney_training_ranges.json"


@lru_cache(maxsize=None)
def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _band(probability: float, bands) -> str:
    return None if bands is None else kidney.risk_band(probability, bands)


class Adapter:
    probability_type = "model"  # uncalibrated model output

    def __init__(self, service_id, disease_group, *, kind="risk", labels=None, note=None):
        self.service_id = service_id
        self.disease_group = disease_group
        self.kind = kind
        self.labels = labels
        self.note = note

    def result(self, status, **values):
        return make_result(self.service_id, self.disease_group, self.kind, self.probability_type,
                           status, **values)

    def missing(self, payload, only_required=False) -> list:
        names = canonical_names(self.service_id)
        return [names[f["name"]] for f in model_features(self.service_id)
                if payload[f["name"]] is None and (f["required"] or not only_required)]

    def range_notes(self, payload, ranges) -> list:
        notes = []
        for f in model_features(self.service_id):
            value, limits = payload[f["name"]], ranges.get(f["name"])
            if value is not None and limits and not limits[0] <= value <= limits[1]:
                notes.append(f"{f['label']} {value:g} is outside the training range "
                             f"{limits[0]:g} to {limits[1]:g}; treat this result with caution.")
        return notes

    def join(self, *notes):
        return " ".join(n for n in (self.note, *notes) if n) or None

    def skipped(self, payload, *notes):
        return self.result(SKIPPED, missing_fields=self.missing(payload, only_required=True),
                           confidence_note=" ".join(notes) or None)


class KidneyAdapter(Adapter):
    """Wraps src/kidney/service.py: its validation, models and risk bands."""

    probability_type = "calibrated"

    def __init__(self, service_id, disease_group, **options):
        super().__init__(service_id, disease_group, **options)
        self.name = f"{service_id}_service"
        self.predict = {"ckd": kidney.predict_ckd, "kidney_stone": kidney.predict_kidney_stone}[service_id]

    def load(self):
        kidney.load_service(self.name)

    def run(self, values, explain_result=True):
        payload = service_payload(self.service_id, values)
        try:
            kidney.validate(self.name, payload)
        except ValueError:
            # The intake has already checked every value, so only the minimum-input rule is left.
            return self._insufficient(payload)
        response = self.predict(payload)
        explanations = None
        if explain_result:
            model, background, entry = kidney.load_service(self.name)
            explanations = explain(model, background, kidney.validate(self.name, payload),
                                   entry["raw_input_features"])
        ranges = _json(KIDNEY_RANGES_PATH)[self.service_id]
        return self.result(
            READY, prediction=response["prediction"], label=response["label"],
            probability=response["probability"], risk_band=response["risk_band"],
            confidence_note=self.join(*self.range_notes(payload, ranges)),
            missing_fields=self.missing(payload), explanations=explanations)

    def _insufficient(self, payload):
        rules = kidney.load_schema()[self.name]["validation"]
        if not rules["core_markers"]:
            return self.skipped(payload, "All urine measurements are required.")
        names = canonical_names(self.service_id)
        core = ", ".join(names[m] for m in rules["core_markers"])
        note = (f"Needs at least {rules['min_fields']} fields, including "
                f"{rules['min_core_markers']} of: {core}.")
        missing = [names[k] for k, v in payload.items() if v is None]
        return self.result(SKIPPED, missing_fields=missing, confidence_note=note)


class ModelAdapter(Adapter):
    """A pipeline exported by a track's train.py, described by its web schema."""

    def __init__(self, service_id, disease_group, schema_file, **options):
        super().__init__(service_id, disease_group, **options)
        self.schema_path = MODELS_DIR / schema_file

    @property
    def entry(self) -> dict:
        return _json(self.schema_path)[self.service_id]

    def load(self):
        return _load(ROOT / self.entry["artifact_path"]), _load(ROOT / self.entry["background_path"])

    def run(self, values, explain_result=True):
        entry = self.entry
        features = list(model_features(self.service_id))
        payload = service_payload(self.service_id, values)
        if self.missing(payload, only_required=True):
            return self.skipped(payload, *self.skip_notes(values))
        model, background = self.load()
        probabilities = model.predict_proba(to_frame(payload, features))[0]
        if len(probabilities) > 2:
            class_index = int(probabilities.argmax())
            prediction = class_index + 1  # the dataset's own class codes, 1 to 6
            label = D16_CLASSES[class_index]
            probability = float(probabilities[class_index])
        else:
            class_index = 1
            probability = float(probabilities[1])
            prediction = int(probability >= entry["threshold"])
            label = self.labels[prediction]
        ranges = {f["name"]: f.get("train_range") for f in entry["raw_input_features"]}
        explanations = None
        if explain_result and background is not None:
            explanations = explain(model, background, payload, features, class_index)
        return self.result(
            READY, prediction=prediction, label=label, probability=probability,
            risk_band=_band(probability, entry["risk_bands"]),
            confidence_note=self.join(*self.range_notes(payload, ranges)),
            missing_fields=self.missing(payload), explanations=explanations)

    def skip_notes(self, values) -> list:
        needs_sex = "sex" in canonical_names(self.service_id).values()
        if needs_sex and values.get("sex") == "other":
            return ["This model was trained on female and male patients only."]
        return []


class PendingModelAdapter(ModelAdapter):
    """Diabetes: runs as soon as its pipeline file appears, with no other change."""

    def run(self, values, explain_result=True):
        if not (ROOT / self.entry["artifact_path"]).exists():
            return self.result(PENDING, confidence_note="No diabetes model has been exported yet.")
        return super().run(values, explain_result)

    def load(self):
        artifact = ROOT / self.entry["artifact_path"]
        if not artifact.exists():
            return None, None
        background = ROOT / self.entry["background_path"]
        return _load(artifact), _load(background) if background.exists() else None


@lru_cache(maxsize=None)
def _load_version(path: Path, modified: int):
    return joblib.load(path)


def _load(path: Path):
    """Cached until the file changes, so a re-export is picked up without a restart."""
    return _load_version(path, path.stat().st_mtime_ns)
