"""Refit and export the heart model: python -m src.heart.train"""

from catboost import CatBoostClassifier

from src.diseases.export import export_service, split, write_schema
from src.heart import preprocessing as prep

THRESHOLD = 0.50
RISK_BANDS = {"moderate": 0.33, "high": 0.66}


def load_split():
    return split(*prep.load_heart())


def main():
    splits = load_split()
    X_train, _, y_train, _ = splits
    model = prep.build_pipeline(CatBoostClassifier(
        iterations=300, depth=3, random_seed=prep.RANDOM_STATE, verbose=0,
        allow_writing_files=False, thread_count=1))
    model.fit(X_train, y_train)
    entry = export_service(
        "heart", dataset="D1-D3", model_name="CatBoost", model=model, features=prep.FEATURES,
        splits=splits, threshold=THRESHOLD, risk_bands=RISK_BANDS)
    write_schema("heart_web_schema.json", {"heart": entry})


if __name__ == "__main__":
    main()
