"""Kidney cleaning, feature engineering, preprocessing and pipeline construction.

Serialized pipelines reference the classes and functions in this module by
import path, so renaming or moving them requires re-exporting the artifacts.
"""

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler

RANDOM_STATE = 42


# ---------------------------------------------------------------- Stage A

def _is_leakage_column(name) -> bool:
    return str(name) == "id" or str(name).startswith("Unnamed")


def _drop_leakage(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in df.columns if _is_leakage_column(c)])


def _strip_tokens(col: pd.Series) -> pd.Series:
    """Strip whitespace/tabs and turn '?', 'nan', '' and None into NaN."""
    text = col.astype(object).where(col.notna(), np.nan)
    text = text.map(lambda v: v.strip() if isinstance(v, str) else v)
    return text.mask(text.isin(["?", "nan", ""]), np.nan)


def clean_d12(df: pd.DataFrame) -> pd.DataFrame:
    d = _drop_leakage(df.copy())
    for col in [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])]:
        d[col] = _strip_tokens(d[col])
    for col in ["pcv", "wc", "rc"]:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    d["target"] = d["classification"].map({"ckd": 1, "notckd": 0})
    d = d.drop(columns=["classification"]).dropna(subset=["target"]).drop_duplicates().reset_index(drop=True)
    d["target"] = d["target"].astype(int)
    return d


def clean_d13(df: pd.DataFrame) -> pd.DataFrame:
    d = _drop_leakage(df.copy())
    d = d.rename(columns={"Class": "target"}).drop_duplicates().reset_index(drop=True)
    d["target"] = d["target"].astype(int)
    return d


def clean_d14(df: pd.DataFrame) -> pd.DataFrame:
    d = _drop_leakage(df.copy())
    d = d.drop_duplicates().reset_index(drop=True)
    d["target"] = d["target"].astype(int)
    return d


CLEANERS = {
    "D12_CKD_Raw": clean_d12,
    "D13_CKD_Subset": clean_d13,
    "D14_Kidney_Stone": clean_d14,
}


# ---------------------------------------------------------------- Stage B

def safe_ratio(num: pd.Series, denom: pd.Series) -> pd.Series:
    n = pd.to_numeric(num, errors="coerce")
    d = pd.to_numeric(denom, errors="coerce")
    return pd.Series(np.where(d.notna() & (d != 0), n / d, np.nan), index=num.index, dtype=float)


class KidneyFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific renal feature engineering (row-independent, zero leakage).

    Also enforces the raw input contract learned at fit time, so that a one-row
    frame built from a JSON payload behaves like the training data: index
    columns are dropped, extra columns ignored, and dtypes restored.
    """

    def __init__(self, dataset_key: str, enabled: bool = True):
        self.dataset_key = dataset_key
        self.enabled = enabled

    def fit(self, X, y=None):
        df = _drop_leakage(pd.DataFrame(X))
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.numeric_features_ = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        return self

    def _conform(self, X) -> pd.DataFrame:
        df = pd.DataFrame(X)
        missing = [c for c in self.feature_names_in_ if c not in df.columns]
        if missing:
            raise ValueError(f"Missing input columns (send null for unknown values): {missing}")
        df = df[list(self.feature_names_in_)].copy()
        for col in df.columns:
            if col not in self.numeric_features_:
                df[col] = _strip_tokens(df[col])
            elif not pd.api.types.is_numeric_dtype(df[col]):
                # Unparseable text raises instead of being silently imputed.
                df[col] = pd.to_numeric(_strip_tokens(df[col])).astype(float)
        return df

    def transform(self, X):
        df = self._conform(X)
        if not self.enabled:
            return df

        if self.dataset_key == "D12_CKD_Raw":
            df["bun_creatinine_ratio"] = safe_ratio(df["bu"], df["sc"])
            df["electrolyte_ratio"] = safe_ratio(df["sod"], df["pot"])
            df["hb_pcv_ratio"] = safe_ratio(df["hemo"], df["pcv"])

            # Count known clinical comorbidities
            comorb_cols = ["htn", "dm", "cad", "ane", "pe"]
            df["comorbidity_count"] = sum(
                (df[c].astype(str).str.lower() == "yes").astype(float) for c in comorb_cols if c in df.columns
            )
            # Composite urinalysis abnormality indicator
            df["urine_abnormality_score"] = (
                (pd.to_numeric(df["al"], errors="coerce").fillna(0) > 0).astype(float)
                + (pd.to_numeric(df["su"], errors="coerce").fillna(0) > 0).astype(float)
                + (df["rbc"].astype(str).str.lower() == "abnormal").astype(float)
                + (df["pc"].astype(str).str.lower() == "abnormal").astype(float)
                + (df["pcc"].astype(str).str.lower() == "present").astype(float)
                + (df["ba"].astype(str).str.lower() == "present").astype(float)
            )

        elif self.dataset_key == "D13_CKD_Subset":
            df["bun_creatinine_ratio"] = safe_ratio(df["Bu"], df["Sc"])
            df["electrolyte_ratio"] = safe_ratio(df["Sod"], df["Pot"])
            # Mean Corpuscular Hemoglobin proxy (Hemo / RBC count)
            df["mch_proxy"] = safe_ratio(df["Hemo"], df["Rbcc"])
            df["urine_protein_sugar_flag"] = (
                (pd.to_numeric(df["Al"], errors="coerce").fillna(0) > 0).astype(float)
                + (pd.to_numeric(df["Su"], errors="coerce").fillna(0) > 0).astype(float)
            )

        elif self.dataset_key == "D14_Kidney_Stone":
            # Urinary stone supersaturation & ionic balance ratios
            df["calcium_urea_ratio"] = safe_ratio(df["calc"], df["urea"])
            df["osmo_cond_ratio"] = safe_ratio(df["osmo"], df["cond"])
            df["acidic_calcium_risk"] = safe_ratio(df["calc"], df["ph"])
            df["calc_concentration_idx"] = pd.to_numeric(df["calc"], errors="coerce") * (
                pd.to_numeric(df["gravity"], errors="coerce") - 1.0
            )

        return df


def make_preprocessor() -> ColumnTransformer:
    """Dynamic ColumnTransformer that picks up both original and engineered features cleanly."""
    num_pipe = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    cat_pipe = ImbPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, make_column_selector(dtype_include=np.number)),
            ("cat", cat_pipe, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )


def gaussian_jitter_augment(X, y, noise_scale=0.05, random_state=RANDOM_STATE):
    """In-fold small-sample data augmentation for balanced datasets (doubles training fold)."""
    rng = np.random.default_rng(random_state)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    col_std = np.std(X_arr, axis=0)
    col_std = np.where(col_std == 0, 1.0, col_std)
    X_noisy = X_arr + rng.normal(0.0, noise_scale * col_std, size=X_arr.shape)
    return np.vstack([X_arr, X_noisy]), np.concatenate([y_arr, y_arr])


def make_augmenter(strategy: str):
    if strategy == "none":
        return "passthrough"
    if strategy == "smote":
        return SMOTE(k_neighbors=3, random_state=RANDOM_STATE)
    if strategy == "borderline_smote":
        return BorderlineSMOTE(k_neighbors=3, random_state=RANDOM_STATE)
    if strategy == "gaussian_jitter":
        return FunctionSampler(
            func=gaussian_jitter_augment,
            kw_args={"noise_scale": 0.05, "random_state": RANDOM_STATE},
            validate=False,
        )
    raise ValueError(f"Unknown augmentation strategy: {strategy}")


def build_pipeline(dataset_key: str, clf, prep_cfg: dict) -> ImbPipeline:
    steps = [
        ("fe", KidneyFeatureEngineer(dataset_key, enabled=prep_cfg["use_fe"])),
        ("prep", make_preprocessor()),
    ]
    if prep_cfg["use_fs"]:
        steps.append((
            "fs",
            SelectFromModel(
                RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
                threshold="median",
            ),
        ))
    if prep_cfg["aug"] != "none":
        steps.append(("aug", make_augmenter(prep_cfg["aug"])))
    steps.append(("clf", clf))
    return ImbPipeline(steps)
