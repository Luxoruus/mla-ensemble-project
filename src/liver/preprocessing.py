"""Liver cleaning, feature engineering and pipeline construction (D5, D6, D7).

Ported from the liver team's handoff (liver_data.py, liver_transformers.py).
Serialized pipelines reference these classes by import path.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.diseases.features import conform, feature

RANDOM_STATE = 42
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "liver"

D5_FEATURES = [
    feature("mcv", "Mean corpuscular volume", "fL"),
    feature("alkphos", "Alkaline phosphatase", "IU/L"),
    feature("sgpt", "ALT (SGPT)", "IU/L"),
    feature("sgot", "AST (SGOT)", "IU/L"),
    feature("gammagt", "Gamma-GT", "IU/L"),
    feature("drinks", "Alcohol per day", "half-pints"),
]

D6_FEATURES = [
    feature("Age", "Age", "years"),
    feature("Gender", "Sex", allowed=["Female", "Male"]),
    feature("Total_Bilirubin", "Total bilirubin", "mg/dL"),
    feature("Direct_Bilirubin", "Direct bilirubin", "mg/dL"),
    feature("Alkaline_Phosphotase", "Alkaline phosphatase", "IU/L"),
    feature("Alamine_Aminotransferase", "ALT", "IU/L"),
    feature("Aspartate_Aminotransferase", "AST", "IU/L"),
    feature("Total_Protiens", "Total protein", "g/dL"),
    feature("Albumin", "Serum albumin", "g/dL"),
    feature("Albumin_and_Globulin_Ratio", "Albumin/globulin ratio", required=False),
]

D7_FEATURES = [
    feature("Year", "Diagnosis period", allowed=["Prepandemic", "Pandemic"]),
    feature("Month", "Diagnosis month", "1-12"),
    feature("Mode_Presentation", "Mode of presentation",
            allowed=["Incidental", "Surveillance", "Symptomatic"]),
    feature("Age", "Age", "years"),
    feature("Gender", "Sex", allowed=["F", "M"]),
    feature("Size", "Tumour size", "mm", required=False),
    feature("Treatment_grps", "Treatment", required=False,
            allowed=["Ablation", "Medical", "OLTx", "Resection", "SIRT", "Supportive care", "TACE"]),
    feature("Survival_fromMDM", "Survival since multidisciplinary meeting", "months"),
    feature("Alive_Dead", "Vital status", allowed=["Alive", "Dead"]),
    feature("PS", "ECOG performance status", "0-4", required=False),
    feature("Prev_known_cirrhosis", "Previously known cirrhosis", allowed=["N", "Y"], required=False),
]

# Columns dropped before the split: mostly missing, or filled only for one tumour type.
D7_DROPPED = [
    "Date_incident_surveillance_scan", "Mode_of_surveillance_detection",
    "Time_decisiontotreat_1st_treatment", "Months_from_last_surveillance",
    "Surveillance_effectiveness", "Type_of_incidental_finding", "ICC_TNM_Stage",
    "Time_diagnosis_1st_Tx", "Time_MDM_1st_treatment",
    "Bleed", "HCC_TNM_Stage", "HCC_BCLC_Stage", "Surveillance_programme", "Cirrhosis", "Etiology",
]


# ---------------------------------------------------------------- Stage A

def load_d5(data_dir: Path = DATA_DIR):
    columns = [f["name"] for f in D5_FEATURES] + ["selector"]
    d = pd.read_csv(data_dir / "bupa.data", header=None, names=columns)
    d = d.drop_duplicates().reset_index(drop=True)
    return d.drop(columns="selector"), d["selector"].map({1: 0, 2: 1})


def load_d6(data_dir: Path = DATA_DIR):
    d = pd.read_csv(data_dir / "indian_liver_patient.csv")
    d = d.drop_duplicates().reset_index(drop=True)
    return d.drop(columns="Dataset"), d["Dataset"].map({1: 1, 2: 0})


def load_d7(data_dir: Path = DATA_DIR):
    d = pd.read_csv(data_dir / "covid_liver_cancer.csv", encoding="cp1252")
    d = d.drop(columns=D7_DROPPED)
    return d.drop(columns="Cancer"), d["Cancer"].map({"Y": 1, "N": 0})


# ---------------------------------------------------------------- Stage B

def _split_types(features):
    return (
        [f["name"] for f in features if f["type"] == "numeric"],
        [f["name"] for f in features if f["type"] == "categorical"],
    )


class BupaFeatureEngineer(TransformerMixin, BaseEstimator):
    """Ratios, heavy-drinker flag and log transforms for D5."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = conform(X, *_split_types(D5_FEATURES))
        df["sgot_sgpt_ratio"] = df["sgot"] / (df["sgpt"] + 1e-5)
        df["gammagt_alkphos_ratio"] = df["gammagt"] / (df["alkphos"] + 1e-5)
        df["heavy_drinker"] = (df["drinks"] >= 5.0).astype(float)
        for column in ["sgpt", "sgot", "gammagt", "drinks"]:
            df[f"{column}_log"] = np.log1p(np.clip(df[column], 0, None))
        return df


class IlpdFeatureEngineer(TransformerMixin, BaseEstimator):
    """Bilirubin fractions, AST/ALT ratio, globulin and log transforms for D6."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = conform(X, *_split_types(D6_FEATURES))
        df["Gender"] = df["Gender"].map({"Male": 1.0, "Female": 0.0}).astype(float)
        df["Indirect_Bilirubin"] = np.clip(df["Total_Bilirubin"] - df["Direct_Bilirubin"], 0, None)
        df["Direct_Total_Bili_Ratio"] = df["Direct_Bilirubin"] / (df["Total_Bilirubin"] + 1e-5)
        df["AST_ALT_Ratio"] = df["Aspartate_Aminotransferase"] / (df["Alamine_Aminotransferase"] + 1e-5)
        df["Globulin"] = np.clip(df["Total_Protiens"] - df["Albumin"], 0, None)
        for column in [
            "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase",
            "Alamine_Aminotransferase", "Aspartate_Aminotransferase",
        ]:
            df[f"{column}_log"] = np.log1p(np.clip(df[column], 0, None))
        return df


class CovidLiverFeatureEngineer(TransformerMixin, BaseEstimator):
    """Cyclical month, age x performance status and log tumour size for D7."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = conform(X, *_split_types(D7_FEATURES))
        df["Survival_fromMDM"] = np.clip(df["Survival_fromMDM"], 0, None)
        df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
        df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
        df = df.drop(columns="Month")
        df["Age_PS_Interaction"] = df["Age"] * (df["PS"] + 1.0)
        df["Size_log"] = np.log1p(np.clip(df["Size"], 0, None))
        return df


class SklearnCatBoost(ClassifierMixin, BaseEstimator):
    """scikit-learn wrapper around CatBoostClassifier, as used by the liver team."""

    def __init__(self, iterations=150, depth=4, learning_rate=0.05, random_state=RANDOM_STATE):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, depth=self.depth, learning_rate=self.learning_rate,
            random_seed=self.random_state, verbose=0, allow_writing_files=False, thread_count=1,
        )
        self.model_.fit(np.asarray(X), y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _preprocessor(sample: pd.DataFrame) -> ColumnTransformer:
    """Columns are chosen by dtype only; nothing is learned from `sample`."""
    numeric = sample.select_dtypes(include=[np.number]).columns.tolist()
    text = sample.select_dtypes(exclude=[np.number]).columns.tolist()
    transformers = [("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ]), numeric)]
    if text:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), text))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_pipeline(engineer, clf, X_train: pd.DataFrame, smote: bool = False):
    steps = [("fe", engineer), ("prep", _preprocessor(engineer.transform(X_train.head())))]
    if not smote:
        return Pipeline(steps + [("clf", clf)])
    return ImbPipeline(steps + [("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", clf)])
