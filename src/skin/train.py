"""Refit and export the two skin models: python -m src.skin.train"""

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from src.diseases.export import export_service, split, write_schema
from src.skin import preprocessing as prep

# Threshold and band chosen by the skin team for high recall on risk lesions.
THRESHOLD = 0.10
RISK_BANDS = {"moderate": 0.10, "high": 0.40}
LOADERS = {"skin_lesion": prep.load_d15, "skin_dermatology": prep.load_d16}


def load_split(service_id: str):
    return split(*LOADERS[service_id]())


def main():
    schema = {}

    splits = load_split("skin_lesion")
    model = prep.build_d15_pipeline(LogisticRegression(max_iter=3000))  # C=1, the default
    model.fit(splits[0], splits[2])
    schema["skin_lesion"] = export_service(
        "skin_lesion", dataset="D15_HAM10000", model_name="Logistic Regression", model=model,
        features=prep.D15_FEATURES, splits=splits, threshold=THRESHOLD, risk_bands=RISK_BANDS)

    splits = load_split("skin_dermatology")
    model = prep.build_d16_pipeline(ExtraTreesClassifier(
        n_estimators=100, min_samples_leaf=3, random_state=prep.RANDOM_STATE, n_jobs=1))
    model.fit(splits[0], splits[2])
    schema["skin_dermatology"] = export_service(
        "skin_dermatology", dataset="D16_Dermatology", model_name="Extra Trees", model=model,
        features=prep.D16_FEATURES, splits=splits, extra={"classes": prep.D16_CLASSES})

    write_schema("skin_web_schema.json", schema)


if __name__ == "__main__":
    main()
