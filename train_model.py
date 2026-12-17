import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Maternal Health Risk Data Set.csv"
MODEL_DIR = BASE_DIR / "models"


def train_model() -> None:
    data = pd.read_csv(DATA_PATH)
    rows_raw = len(data)
    deduplicated = data.drop_duplicates()
    rows_after_dedup = len(deduplicated)
    cleaned = deduplicated.loc[deduplicated["HeartRate"] >= 30]

    features = cleaned.drop(columns="RiskLevel")
    target = cleaned["RiskLevel"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=42,
    )

    scoring = {
        "macro_f1": make_scorer(
            f1_score, average="macro", zero_division=0
        ),
        "macro_recall": make_scorer(
            recall_score, average="macro", zero_division=0
        ),
        "high_risk_recall": make_scorer(
            recall_score,
            labels=["high risk"],
            average="macro",
            zero_division=0,
        ),
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid={
            "n_estimators": [200, 400],
            "max_depth": [None, 8],
            "min_samples_leaf": [1, 3],
            "class_weight": [None, "balanced"],
        },
        scoring=scoring,
        refit="high_risk_recall",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    search.fit(x_train, y_train)

    model = search.best_estimator_
    predictions = model.predict(x_test)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    feature_names = list(x_train.columns)
    class_labels = list(model.classes_)
    best_index = search.best_index_

    metadata = {
        "model_name": "RandomForestClassifier (tuned with GridSearchCV)",
        "task": "3-class maternal health risk classification",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "feature_names": feature_names,
        "class_labels": class_labels,
        "units": {
            "Age": "years",
            "SystolicBP": "mmHg",
            "DiastolicBP": "mmHg",
            "BS": "mmol/L",
            "BodyTemp": "degrees Fahrenheit",
            "HeartRate": "bpm",
        },
        "feature_ranges": {
            column: {
                "min": float(x_train[column].min()),
                "max": float(x_train[column].max()),
            }
            for column in feature_names
        },
        "best_params": search.best_params_,
        "selection_metric": "high_risk_recall (5-fold stratified cross-validation)",
        "data": {
            "raw_rows": int(rows_raw),
            "duplicates_removed": int(rows_raw - rows_after_dedup),
            "implausible_heart_rates_removed": int(
                rows_after_dedup - len(cleaned)
            ),
            "rows_after_cleaning": int(len(cleaned)),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "test_size": 0.2,
            "random_state": 42,
        },
        "cross_validation_metrics": {
            metric: {
                "mean": float(search.cv_results_[f"mean_test_{metric}"][best_index]),
                "std": float(search.cv_results_[f"std_test_{metric}"][best_index]),
            }
            for metric in scoring
        },
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "macro_recall": float(report["macro avg"]["recall"]),
            "per_class": {
                label: {
                    key: float(value)
                    for key, value in report[label].items()
                }
                for label in class_labels
            },
        },
        "intended_use": (
            "Educational / portfolio project. Not a medical device. "
            "Not for clinical decisions."
        ),
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "maternal_risk_model.joblib")
    with (MODEL_DIR / "model_metadata.json").open(
        "w", encoding="utf-8"
    ) as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
    print(f"Trained model saved to {MODEL_DIR}")


if __name__ == "__main__":
    train_model()
