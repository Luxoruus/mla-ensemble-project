"""Adopt Hamdi's trained pipeline: python -m src.diabetes.export <diabetes_best_pipeline.joblib>

The file was pickled against a module named `diabetes_transformers`, whose feature
engineering is the one in preprocessing.py. It is loaded with that name aliased and
re-saved against `src.diabetes.preprocessing`, without refitting. The training split
of the v3 notebook is rebuilt for the SHAP background, training ranges and metrics.
Load only a file you got from your own team: a .joblib is a pickle.
"""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.diabetes import preprocessing
from src.diabetes.schema import ENTRY
from src.diseases.export import ROOT, export_service, split, write_schema

HANDOFF = ROOT / "handoff" / "04_diabetes_hamdi"
CSV_FILES = [
    "diabetes.csv", "diabetes_prediction_dataset.csv", "Training.csv", "Testing.csv",
    "diabetes_binary_5050split_health_indicators_BRFSS2015.csv",
    "diabetes_binary_health_indicators_BRFSS2015.csv",
    "diabetes_012_health_indicators_BRFSS2015.csv",
]


def harmonized() -> pd.DataFrame:
    """The combined table, built by the notebook's own harmonization cell."""
    notebook = json.loads((HANDOFF / "Combined_Diabetes_Data_Prep-v3.ipynb").read_text("utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    namespace = {"np": np, "pd": pd, "os": os, "display": lambda *a: None, "csv_files": CSV_FILES}
    previous = os.getcwd()
    os.chdir(HANDOFF)
    try:
        exec(cells[1], namespace)
    finally:
        os.chdir(previous)
    return namespace["df"]


def main(source: str):
    sys.modules["diabetes_transformers"] = preprocessing
    model = joblib.load(Path(source).expanduser())
    del sys.modules["diabetes_transformers"]

    df = harmonized()
    splits = split(df[preprocessing.RAW_COLUMNS], df["target_diabetes"].astype(int))
    entry = export_service(
        "diabetes", dataset=ENTRY["dataset"], model_name="XGBoost", model=model,
        features=preprocessing.FEATURES, splits=splits,
        threshold=ENTRY["threshold"], risk_bands=ENTRY["risk_bands"])
    write_schema("diabetes_web_schema.json", {"diabetes": entry})


if __name__ == "__main__":
    main(sys.argv[1])
