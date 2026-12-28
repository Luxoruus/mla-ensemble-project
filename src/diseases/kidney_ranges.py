"""Training ranges of the kidney models, for the out-of-range warning.

python -m src.diseases.kidney_ranges   (after re-exporting the kidney models)
"""

import json

from src.diseases.adapters import KIDNEY_RANGES_PATH
from src.kidney.train import SERVICES, load_split


def training_ranges() -> dict:
    ranges = {}
    for name, service in SERVICES.items():
        _, (X_train, *_) = load_split(service)
        ranges[name.removesuffix("_service")] = {
            column: [float(X_train[column].min()), float(X_train[column].max())]
            for column in X_train.select_dtypes("number").columns
            if column != "id"
        }
    return ranges


def main():
    KIDNEY_RANGES_PATH.write_text(json.dumps(training_ranges(), indent=2) + "\n", encoding="utf-8")
    print(f"Written {KIDNEY_RANGES_PATH}")


if __name__ == "__main__":
    main()
