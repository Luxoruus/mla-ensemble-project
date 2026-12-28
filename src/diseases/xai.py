"""SHAP for every live model, in its raw input space.

Generalizes src/kidney/xai.py: the same black-box probability explainer, for
any class of any pipeline, against a saved 50-row background.
"""

import numpy as np
import shap

from src.kidney.xai import (
    _RNG_LOCK,  # shared, so that both explainers never swap NumPy's global RNG at once
    EXACT_MAX_FEATURES,
    PERMUTATIONS,
    decode,
    encode,
    to_frame,
)

RANDOM_STATE = 42
TOP_K = 5


def shap_values(model, background, values: dict, features: list, class_index: int = 1) -> np.ndarray:
    """One value per feature for P(class_index). Missing fields get exactly 0."""
    row = encode(to_frame(values, features), features)[0]
    reference = encode(background, features)
    out = np.zeros(len(features))
    known = np.flatnonzero(~np.isnan(row))
    if not len(known):
        return out

    def predict(z):
        full = np.full((len(z), len(features)), np.nan)
        full[:, known] = z
        return model.predict_proba(decode(full, features))[:, class_index]

    masker = shap.maskers.Independent(reference[:, known], max_samples=len(reference))
    with _RNG_LOCK:
        state = np.random.get_state()
        try:
            if len(known) <= EXACT_MAX_FEATURES:
                result = shap.ExactExplainer(predict, masker)(row[known][None, :], silent=True)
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
    out[known] = result.values[0]
    return out


def explain(model, background, values: dict, features: list, class_index: int = 1,
            top_k: int = TOP_K) -> list:
    """The top_k contributing fields, largest absolute effect first (JSON-serializable).

    "increases_risk" means the field raises P(class_index).
    """
    contributions = shap_values(model, background, values, features, class_index)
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
