"""Diabetes v3 feature engineering for the 21 raw harmonized fields.

Ported from Combined_Diabetes_Data_Prep-v3.ipynb, cells 5 and 7. No model is
trained here. To plug one in, fit `build_pipeline(clf)` on the 21 raw columns,
save it to models/diabetes_service_best_pipeline.joblib and, for SHAP, save a
50-row raw training sample to models/diabetes_xai_background.joblib.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.diseases.features import conform, feature

RANDOM_STATE = 42
TRIAGE_TIERS = ["Low_Priority", "Moderate_Priority", "High_Priority"]
NOMINAL = ["sex", "smoking_history"]


def _optional(name, label, unit="", allowed=None):
    return feature(name, label, unit, allowed, required=False)


# Required: age, sex and BMI. The cohorts behind v3 lack most other fields.
FEATURES = [
    feature("age", "Age", "years"),
    feature("sex", "Sex", allowed=["Female", "Male", "Other"]),
    _optional("smoking_history", "Smoking history",
              allowed=["Never", "Former", "Current", "Ever", "Unknown"]),
    feature("bmi", "Body mass index", "kg/m2"),
    _optional("waist_hip_ratio", "Waist/hip ratio"),
    _optional("hypertension", "Hypertension", allowed=[0, 1]),
    _optional("heart_disease", "Heart disease", allowed=[0, 1]),
    _optional("stroke", "Previous stroke", allowed=[0, 1]),
    _optional("phys_activity", "Physically active", allowed=[0, 1]),
    _optional("diff_walk", "Difficulty walking", allowed=[0, 1]),
    _optional("gen_hlth", "General health (1 excellent, 5 poor)", allowed=[1, 2, 3, 4, 5]),
    _optional("pregnancies", "Pregnancies"),
    _optional("diabetes_pedigree", "Diabetes pedigree score"),
    _optional("systolic_bp", "Systolic blood pressure", "mm Hg"),
    _optional("diastolic_bp", "Diastolic blood pressure", "mm Hg"),
    _optional("glucose", "Blood glucose", "mg/dL"),
    _optional("insulin", "Insulin", "µU/mL"),
    _optional("skin_thickness", "Triceps skin fold", "mm"),
    _optional("total_chol", "Total cholesterol", "mg/dL"),
    _optional("hdl", "HDL cholesterol", "mg/dL"),
    _optional("chol_hdl_ratio", "Cholesterol/HDL ratio"),
]
RAW_COLUMNS = [f["name"] for f in FEATURES]


class DiabetesFeatureEngineer(TransformerMixin, BaseEstimator):
    """The v3 engineered columns; never uses HbA1c."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        numeric = [c for c in RAW_COLUMNS if c not in NOMINAL]
        df = conform(X, numeric=numeric, text=NOMINAL)[RAW_COLUMNS]
        df["bmi_obese"] = (df["bmi"] >= 30.0).astype(int)
        df["bmi_severely_obese"] = (df["bmi"] >= 35.0).astype(int)
        df["is_older_adult"] = (df["age"] >= 45.0).astype(int)
        df["log_bmi"] = np.log1p(df["bmi"])
        df["log_glucose"] = np.log1p(df["glucose"])
        df["age_x_bmi"] = df["age"] * df["bmi"]
        df["glycemic_flag_noleak"] = (
            (df["glucose"] >= 126.0).astype(int) * 2
            + ((df["glucose"] >= 100.0) & (df["glucose"] < 126.0)).astype(int)
        )
        df["cardiometabolic_burden"] = (
            df["hypertension"].fillna(0) + df["heart_disease"].fillna(0)
            + df["stroke"].fillna(0) + df["diff_walk"].fillna(0)
            + (1.0 - df["phys_activity"].fillna(1)) + df["bmi_obese"] + df["is_older_adult"]
        )
        score = df["glycemic_flag_noleak"] + df["cardiometabolic_burden"]
        df["diabetes_severity_score_noleak"] = score
        df["care_triage_tier_noleak"] = np.select(
            [score <= 1, score <= 3], TRIAGE_TIERS[:2], TRIAGE_TIERS[2]
        ).astype(object)
        return df


def make_preprocessor() -> ColumnTransformer:
    engineered = ["bmi_obese", "bmi_severely_obese", "is_older_adult", "log_bmi", "log_glucose",
                  "age_x_bmi", "glycemic_flag_noleak", "cardiometabolic_burden",
                  "diabetes_severity_score_noleak"]
    numeric = [c for c in RAW_COLUMNS if c not in NOMINAL] + engineered
    return ColumnTransformer([
        ("ord", OrdinalEncoder(categories=[TRIAGE_TIERS], handle_unknown="use_encoded_value",
                               unknown_value=-1), ["care_triage_tier_noleak"]),
        ("nom", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]), NOMINAL),
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
        ]), numeric),
    ], remainder="drop")


def build_pipeline(clf) -> Pipeline:
    return Pipeline([("fe", DiabetesFeatureEngineer()), ("prep", make_preprocessor()), ("model", clf)])
