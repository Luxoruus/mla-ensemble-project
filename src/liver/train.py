"""Refit and export the three liver champions: python -m src.liver.train"""

import numpy as np
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier

from src.diseases.export import export_service, oof_thresholds, split, write_schema
from src.liver import preprocessing as prep

RANDOM_STATE = prep.RANDOM_STATE

# Algorithms and best parameters from the liver team's manifest.json.
SERVICES = {
    "liver_ilpd": {
        "dataset": "D6_ILPD", "model_name": "CatBoost", "loader": prep.load_d6,
        "engineer": prep.IlpdFeatureEngineer, "features": prep.D6_FEATURES, "smote": False,
        "model": lambda: prep.SklearnCatBoost(iterations=100, depth=3, learning_rate=0.1),
        "youden": True,
    },
    "liver_bupa": {
        "dataset": "D5_BUPA", "model_name": "Extra Trees", "loader": prep.load_d5,
        "engineer": prep.BupaFeatureEngineer, "features": prep.D5_FEATURES, "smote": False,
        "model": lambda: ExtraTreesClassifier(
            n_estimators=100, max_depth=8, random_state=RANDOM_STATE, n_jobs=1),
        "youden": True,
    },
    "liver_covid": {
        "dataset": "D7_COVID", "model_name": "Random Subspace", "loader": prep.load_d7,
        "engineer": prep.CovidLiverFeatureEngineer, "features": prep.D7_FEATURES, "smote": True,
        "model": lambda: BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE), bootstrap=False,
            bootstrap_features=True, max_features=0.5, n_estimators=50,
            random_state=RANDOM_STATE, n_jobs=1),
        "youden": False,
        # Just above 0.5: a tie goes to class 0, as in the model's own predict().
        "threshold": float(np.nextafter(0.5, 1.0)),
    },
}


def load_split(service_id: str):
    return split(*SERVICES[service_id]["loader"]())


def main():
    schema = {}
    for service_id, service in SERVICES.items():
        splits = load_split(service_id)
        X_train, _, y_train, _ = splits
        model = prep.build_pipeline(
            service["engineer"](), service["model"](), X_train, smote=service["smote"])
        cut = oof_thresholds(model, X_train, y_train) if service["youden"] else {}
        model.fit(X_train, y_train)
        schema[service_id] = export_service(
            service_id, dataset=service["dataset"], model_name=service["model_name"], model=model,
            features=service["features"], splits=splits, threshold=cut.pop("threshold", service.get("threshold")),
            risk_bands=cut.pop("risk_bands", None), extra=cut)
    write_schema("liver_web_schema.json", schema)


if __name__ == "__main__":
    main()
