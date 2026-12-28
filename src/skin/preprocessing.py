"""Skin cleaning, feature engineering and preprocessing (D15, D16).

Ported from the skin team's notebook (Projet2_Skin_CRISP_DM.ipynb, cells 6, 8, 14).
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
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "skin"

# ---------------------------------------------------------------- D15

RISK_DIAGNOSES = ["mel", "bcc", "akiec"]
EXPOSED_SITES = ["face", "scalp", "ear", "neck"]
SITES = ["abdomen", "acral", "back", "chest", "ear", "face", "foot", "genital", "hand",
         "lower extremity", "neck", "scalp", "trunk", "unknown", "upper extremity"]

D15_FEATURES = [
    feature("age", "Age", "years"),
    feature("sex", "Sex", allowed=["female", "male", "unknown"]),
    feature("localization", "Lesion site", allowed=SITES),
]

# ---------------------------------------------------------------- D16

CLINICAL = [
    "erythema", "scaling", "definite_borders", "itching", "koebner_phenomenon",
    "polygonal_papules", "follicular_papules", "oral_mucosal_involvement",
    "knee_and_elbow_involvement", "scalp_involvement", "family_history",
]
# Spelling as in the UCI file.
HISTOLOGY = [
    "melanin_incontinence", "eosinophils_in_the_infiltrate", "PNL_infiltrate",
    "fibrosis_of_the_papillary_dermis", "exocytosis", "acanthosis", "hyperkeratosis",
    "parakeratosis", "clubbing_of_the_rete_ridges", "elongation_of_the_rete_ridges",
    "thinning_of_the_suprapapillary_epidermis", "spongiform_pustule", "munro_microabcess",
    "focal_hypergranulosis", "disappearance_of_the_granular_layer",
    "vacuolisation_and_damage_of_basal_layer", "spongiosis", "saw-tooth_appearance_of_retes",
    "follicular_horn_plug", "perifollicular_parakeratosis", "inflammatory_monoluclear_inflitrate",
    "band-like_infiltrate",
]
D16_CLASSES = ["Psoriasis", "Seborrheic dermatitis", "Lichen planus", "Pityriasis rosea",
               "Chronic dermatitis", "Pityriasis rubra pilaris"]


def _grades(name: str) -> list:
    if name == "family_history":
        return [0, 1]
    return [0, 1, 2] if name == "eosinophils_in_the_infiltrate" else [0, 1, 2, 3]


D16_FEATURES = [
    feature(name, name.replace("_", " ").capitalize(), "grade", allowed=_grades(name))
    for name in CLINICAL + HISTOLOGY
] + [feature("age", "Age", "years", required=False)]


# ---------------------------------------------------------------- Stage A

def load_d15(data_dir: Path = DATA_DIR):
    """One row per lesion; dx_type and the identifiers are leakage and are not returned."""
    d = pd.read_csv(data_dir / "D15_HAM10000_metadata.csv")
    d = d.drop_duplicates("lesion_id").reset_index(drop=True)
    d.loc[d.age == 0, "age"] = np.nan
    return d[["age", "sex", "localization"]], d["dx"].isin(RISK_DIAGNOSES).astype(int)


def _read_arff(path: Path) -> pd.DataFrame:
    names, rows, in_data = [], [], False
    for line in path.read_text(encoding="latin-1").splitlines():
        line = line.strip()
        if line.lower().startswith("@attribute"):
            names.append(line.split()[1].strip("'\""))
        elif line.lower().startswith("@data"):
            in_data = True
        elif in_data and line and not line.startswith("%"):
            rows.append(line.split(","))
    return pd.DataFrame(rows, columns=names).replace("?", np.nan).astype(float)


def load_d16(data_dir: Path = DATA_DIR):
    """Target is 0..5, in the order of D16_CLASSES."""
    d = _read_arff(data_dir / "D16_dermatology.arff").rename(columns={"Age": "age"})
    d = d.drop_duplicates().reset_index(drop=True)
    return d.drop(columns="class"), d["class"].astype(int) - 1


# ---------------------------------------------------------------- Stage B

class LesionFeatures(TransformerMixin, BaseEstimator):
    """D15 (the notebook's fe15): adds age_60plus and site_expose."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = conform(X, numeric=["age"], text=["sex", "localization"])[["age", "sex", "localization"]]
        d["age"] = d["age"].mask(d["age"] == 0)
        d["age_60plus"] = (d.age >= 60).astype(float).where(d.age.notna())
        d["site_expose"] = d.localization.isin(EXPOSED_SITES).astype(int)
        return d


class DermatologyFeatures(TransformerMixin, BaseEstimator):
    """D16 (the notebook's fe16): adds the clinical and histology totals."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        columns = CLINICAL + HISTOLOGY + ["age"]
        d = conform(X, numeric=columns)[columns]
        d["somme_clinique"] = d[CLINICAL].sum(axis=1)
        d["somme_histo"] = d[HISTOLOGY].sum(axis=1)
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

    def get_feature_names_out(self, names=None):
        return np.asarray(names)[self.keep_]


def build_prep(numeric: list, text: list, k="all") -> Pipeline:
    blocks = [("num", Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
    ]), numeric)]
    if text:
        blocks.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), text))
    return Pipeline([
        ("cols", ColumnTransformer(blocks, verbose_feature_names_out=False)),
        ("var", VarianceThreshold()),
        ("corr", DropCorrelated()),
        ("select", SelectKBest(partial(mutual_info_classif, random_state=RANDOM_STATE), k=k)),
    ])


def build_d15_pipeline(clf) -> Pipeline:
    prep = build_prep(["age", "age_60plus", "site_expose"], ["sex", "localization"])
    return Pipeline([("fe", LesionFeatures()), ("prep", prep), ("model", clf)])


def build_d16_pipeline(clf) -> Pipeline:
    prep = build_prep(CLINICAL + HISTOLOGY + ["age", "somme_clinique", "somme_histo"], [])
    return Pipeline([("fe", DermatologyFeatures()), ("prep", prep), ("model", clf)])
