"""SHAP explanations for the kidney services, in the raw web-form feature space.

The whole pipeline is treated as a black box, predict_proba(raw inputs)[:, 1], so
every SHAP value belongs to exactly one field of the form, whatever feature
engineering, selection, stacking or calibration happens inside the model.

`features` is the `raw_input_features` list of models/kidney_web_schema.json.
SHAP works on a float matrix: categoricals are encoded as their position in
`allowed_values`, unknown values as NaN.
"""

import threading

import numpy as np
import pandas as pd
import shap

from src.kidney.preprocessing import RANDOM_STATE

EXACT_MAX_FEATURES = 8  # 2**8 coalitions is still cheap; above this, sample permutations
PERMUTATIONS = 10

# PermutationExplainer draws from NumPy's global RNG.
_RNG_LOCK = threading.Lock()


def encode(rows: pd.DataFrame, features: list) -> np.ndarray:
    out = np.full((len(rows), len(features)), np.nan)
    for j, feature in enumerate(features):
        column = rows[feature["name"]]
        if feature["type"] == "categorical":
            codes = {value: i for i, value in enumerate(feature["allowed_values"])}
            out[:, j] = column.map(codes).astype(float)
        else:
            out[:, j] = pd.to_numeric(column).astype(float)
    return out


def decode(matrix: np.ndarray, features: list) -> pd.DataFrame:
    columns = {}
    for j, feature in enumerate(features):
        values = matrix[:, j]
        if feature["type"] == "categorical":
            lookup = np.array(feature["allowed_values"] + [None], dtype=object)
            codes = np.where(np.isnan(values), len(lookup) - 1, values).astype(int)
            columns[feature["name"]] = pd.Series(lookup[codes], dtype=object)
        else:
            columns[feature["name"]] = values.astype(float)
    return pd.DataFrame(columns)


def to_frame(values: dict, features: list) -> pd.DataFrame:
    """One validated patient as the single-row frame the pipelines expect."""
    row = pd.DataFrame([{f["name"]: values.get(f["name"]) for f in features}], dtype=object)
    return decode(encode(row, features), features)


def shap_matrix(model, background: pd.DataFrame, rows: pd.DataFrame, features: list) -> np.ndarray:
    """SHAP values (n_rows, n_features) for the probability of the positive class.

    Only the fields a row actually has are explained. A missing field stays
    missing in every evaluation and gets a SHAP value of exactly 0.
    """
    x = encode(rows, features)
    reference = encode(background, features)
    out = np.zeros_like(x)

    for i, row in enumerate(x):
        known = np.flatnonzero(~np.isnan(row))
        if not len(known):
            continue

        def predict(z, known=known):
            full = np.full((len(z), len(features)), np.nan)
            full[:, known] = z
            return model.predict_proba(decode(full, features))[:, 1]

        masker = shap.maskers.Independent(reference[:, known], max_samples=len(reference))
        with _RNG_LOCK:
            state = np.random.get_state()
            try:
                if len(known) <= EXACT_MAX_FEATURES:
                    explainer = shap.ExactExplainer(predict, masker)
                    result = explainer(row[known][None, :], silent=True)
                else:
                    explainer = shap.PermutationExplainer(predict, masker, seed=RANDOM_STATE)
                    result = explainer(
                        row[known][None, :],
                        max_evals=PERMUTATIONS * (2 * len(known) + 1),
                        batch_size=64,
                        silent=True,
                    )
            finally:
                np.random.set_state(state)
        out[i, known] = result.values[0]
    return out


def explain_patient(model, background: pd.DataFrame, values: dict, features: list, top_k: int = 5) -> list:
    """The patient's top_k contributing fields, largest absolute effect first (JSON-serializable)."""
    contributions = shap_matrix(model, background, to_frame(values, features), features)[0]
    order = np.argsort(-np.abs(contributions), kind="stable")
    return [
        {
            "feature": features[j]["name"],
            "raw_value": values[features[j]["name"]],
            "shap_value": float(contributions[j]),
            "direction": "increases_risk" if contributions[j] > 0 else "decreases_risk",
        }
        for j in order
        if values.get(features[j]["name"]) is not None and abs(contributions[j]) > 1e-9
    ][:top_k]


def plot_global(model, background, rows: pd.DataFrame, features: list, path, title: str, outcome: str):
    """Save a SHAP beeswarm summary of `rows` as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = shap_matrix(model, background, rows, features)
    labels = [f"{f['label']} ({f['unit']})" if f["unit"] else f["label"] for f in features]
    # Colour must mean the same on every row: high = abnormal, present, yes or poor.
    shades = encode(rows, features)
    for j, feature in enumerate(features):
        if feature["type"] == "categorical" and feature["allowed_values"][0] == "abnormal":
            shades[:, j] = 1 - shades[:, j]
    shap.summary_plot(
        values,
        features=shades,
        feature_names=labels,
        max_display=15,
        show=False,
        plot_size=(9, 7),
        rng=np.random.default_rng(RANDOM_STATE),
    )
    plt.title(title, fontsize=13, fontweight="bold", pad=14)
    plt.xlabel(f"SHAP value (change in predicted probability of {outcome})", fontsize=11)
    note = "Colour is the field's value"
    if any(f["type"] == "categorical" for f in features):
        note += " (high = abnormal, present, yes or poor appetite)"
    if np.isnan(shades).any():
        note += ". Grey: not recorded, contributes 0"
    plt.figtext(0.5, -0.01, note + ".", ha="center", fontsize=9, color="#555555")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close("all")
