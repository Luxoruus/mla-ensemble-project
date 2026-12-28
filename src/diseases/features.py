"""Shared description of a model's raw input fields, and row-independent type coercion.

Serialized pipelines call `conform`, so renaming this module requires re-exporting them.
"""

import numpy as np
import pandas as pd


def feature(name, label, unit="", allowed=None, required=True) -> dict:
    """One raw input field. `allowed` makes it categorical."""
    return {
        "name": name,
        "type": "numeric" if allowed is None else "categorical",
        "allowed_values": None if allowed is None else list(allowed),
        "label": label,
        "unit": unit,
        "required": required,
    }


def conform(X, numeric=(), text=()) -> pd.DataFrame:
    """A copy of X holding exactly these columns, with stable dtypes.

    A one-row frame built from a web form has object columns and None for
    missing values; the fitted imputers expect floats and NaN.
    """
    df = pd.DataFrame(X)
    missing = [c for c in (*numeric, *text) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input columns (send null for unknown values): {missing}")
    df = df[[c for c in df.columns if c in numeric or c in text]].copy()
    for column in numeric:
        df[column] = pd.to_numeric(df[column]).astype(float)
    for column in text:
        values = df[column].astype(object)
        df[column] = values.where(values.notna(), np.nan)
    return df
