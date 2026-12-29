"""Placeholder schema without a model. src/diabetes/export.py writes the schema of the real one."""

from src.diabetes.preprocessing import FEATURES
from src.diseases.export import write_schema

ENTRY = {
    "dataset": "DB1-DB4 (v3 harmonization)",
    "best_model": None,
    "probability_type": "model",
    "artifact_path": "models/diabetes_service_best_pipeline.joblib",
    "background_path": "models/diabetes_xai_background.joblib",
    "raw_input_features": FEATURES,
    "threshold": 0.5,
    "risk_bands": {"moderate": 0.3, "high": 0.7},
    "metrics": None,
    "reference_rows": [],
}


def main():
    write_schema("diabetes_web_schema.json", {"diabetes": ENTRY})


if __name__ == "__main__":
    main()
