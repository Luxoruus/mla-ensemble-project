"""Heart cleaning, feature engineering and preprocessing (D1-D3).

Ported from the heart team's handoff (heart_model.py, entrainer.py).
Serialized pipelines reference these classes by import path.
"""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.diseases.features import conform, feature

RANDOM_STATE = 42
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "heart"

FEATURES = [
    feature("age", "Age", "years"),
    feature("sex", "Sex (0 female, 1 male)", allowed=[0, 1]),
    feature("chest_pain", "Chest pain type (1 typical, 2 atypical, 3 non-anginal, 4 none)",
            allowed=[1, 2, 3, 4]),
    feature("resting_bp", "Resting systolic blood pressure", "mm Hg"),
    feature("cholesterol", "Serum cholesterol", "mg/dL", required=False),
    feature("fasting_bs", "Fasting blood sugar above 120 mg/dL", allowed=[0, 1]),
    feature("resting_ecg", "Resting ECG (0 normal, 1 ST-T abnormality, 2 LV hypertrophy)",
            allowed=[0, 1, 2]),
    feature("max_hr", "Maximum heart rate", "bpm"),
    feature("exercise_angina", "Exercise-induced angina", allowed=[0, 1]),
    feature("oldpeak", "ST depression induced by exercise", "mm"),
    feature("st_slope", "Peak exercise ST slope (1 up, 2 flat, 3 down)", allowed=[1, 2, 3]),
]
VARIABLES = [f["name"] for f in FEATURES]
CATEGORIES = ["chest_pain", "resting_ecg", "st_slope"]
ZERO_MEANS_MISSING = ["cholesterol", "resting_bp", "st_slope"]


# ---------------------------------------------------------------- Stage A

def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["?", "", "NA"], skipinitialspace=True, encoding="utf-8-sig")


def _cleveland(path: Path) -> pd.DataFrame:
    """D2 and D3 use other category codes and an inverted target."""
    d = _read(path).rename(columns=str.lower).rename(columns={
        "cp": "chest_pain", "trestbps": "resting_bp", "trtbps": "resting_bp", "chol": "cholesterol",
        "fbs": "fasting_bs", "restecg": "resting_ecg", "thalach": "max_hr", "thalachh": "max_hr",
        "exang": "exercise_angina", "exng": "exercise_angina", "slope": "st_slope",
        "slp": "st_slope", "output": "target",
    })
    d["chest_pain"] = d["chest_pain"].map({0: 4, 1: 2, 2: 3, 3: 1})
    d["st_slope"] = d["st_slope"].map({0: 3, 1: 2, 2: 1})
    d["resting_ecg"] = d["resting_ecg"].map({0: 2, 1: 0, 2: 1})
    d["target"] = 1 - d["target"]
    return d[VARIABLES + ["target"]]


def load_heart(data_dir: Path = DATA_DIR):
    d1 = _read(data_dir / "D1.csv").rename(columns={
        "chest pain type": "chest_pain", "resting bp s": "resting_bp",
        "fasting blood sugar": "fasting_bs", "resting ecg": "resting_ecg",
        "max heart rate": "max_hr", "exercise angina": "exercise_angina", "ST slope": "st_slope",
    })[VARIABLES + ["target"]]
    d = pd.concat([d1, _cleveland(data_dir / "D2.csv"), _cleveland(data_dir / "D3.csv")],
                  ignore_index=True)
    d = d.drop_duplicates().reset_index(drop=True)
    for column in ZERO_MEANS_MISSING:
        d[column] = d[column].mask(d[column] == 0)
    return d[VARIABLES], d["target"]


# ---------------------------------------------------------------- Stage B

class HeartPreparer(TransformerMixin, BaseEstimator):
    """The 11 raw fields -> model columns (adds fc_ratio and oldpeak_positif)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = conform(X, numeric=VARIABLES)[VARIABLES]
        for column in ZERO_MEANS_MISSING:
            d[column] = d[column].mask(d[column] == 0)
        d["fc_ratio"] = d["max_hr"] / (220 - d["age"])
        d["oldpeak_positif"] = (d["oldpeak"] > 0).astype(int)
        for column in CATEGORIES:
            d[column] = d[column].map(lambda v: str(int(v)) if pd.notna(v) else np.nan).astype(object)
        return d


class DropCorrelated(TransformerMixin, BaseEstimator):
    """Drops columns correlated above `threshold` with an earlier one."""

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        c = pd.DataFrame(X).corr().abs()
        upper = c.where(np.triu(np.ones(c.shape), 1).astype(bool))
        self.keep_ = [i for i, col in enumerate(upper) if not (upper[col] > self.threshold).any()]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


class SkewLog(TransformerMixin, BaseEstimator):
    """log1p on strongly right-skewed, non-negative columns."""

    def fit(self, X, y=None):
        d = pd.DataFrame(X)
        self.cols_ = ((d.skew() > 1) & (d.min() >= 0)).to_numpy()
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)
        X[:, self.cols_] = np.log1p(np.clip(X[:, self.cols_], 0, None))
        return X


def build_pipeline(clf) -> Pipeline:
    numeric = [c for c in VARIABLES if c not in CATEGORIES] + ["fc_ratio", "oldpeak_positif"]
    numeric_steps = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)), ("log", SkewLog()),
        ("var", VarianceThreshold()), ("corr", DropCorrelated()), ("sc", StandardScaler()),
    ])
    category_steps = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ("var", VarianceThreshold()),
    ])
    prep = Pipeline([
        ("cols", ColumnTransformer([("num", numeric_steps, numeric), ("cat", category_steps, CATEGORIES)])),
        ("select", SelectKBest(partial(mutual_info_classif, random_state=RANDOM_STATE), k="all")),
    ])
    return Pipeline([("prepare", HeartPreparer()), ("prep", prep), ("model", clf)])
