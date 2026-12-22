"""
Malaria Detection Project
Mariam's part: data split, cross-validation, and data leakage check.

Run from the project root:
    python src/split.py

Required input:
    features_raw.npz
        - X: raw extracted features
        - y: labels

This script recreates the same stratified 80/20 split used in features.py.
The 20% test set is kept separate and is NOT used during cross-validation.
StandardScaler is fitted inside each CV fold to prevent data leakage.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB


# ============================================================
# 1. SETTINGS
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

# Find the project root whether this file is run from the root
# (python src/split.py) or directly from the src folder.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR

RAW_FEATURES_PATH = PROJECT_ROOT / "features_raw.npz"
OUTPUT_DIR = PROJECT_ROOT / "split_outputs"


# ============================================================
# 2. LOAD RAW DATA AND RECREATE THE TEAM'S HOLDOUT SPLIT
# ============================================================

def load_raw_training_data(file_path=RAW_FEATURES_PATH):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find {file_path}.\n"
            "Run features.py first; it must create features_raw.npz "
            "containing arrays named X and y."
        )

    with np.load(file_path, allow_pickle=False) as data:
        required = {"X", "y"}
        missing = required.difference(data.files)
        if missing:
            raise KeyError(
                f"{file_path} is missing required arrays: {sorted(missing)}"
            )
        X = data["X"]
        y = data["y"]

    if X.ndim != 2:
        raise ValueError(f"Expected X to be 2D, but got shape {X.shape}.")
    if len(X) != len(y):
        raise ValueError("X and y contain different numbers of samples.")
    if len(np.unique(y)) < 2:
        raise ValueError("Cross-validation requires at least two classes.")

    # Keep exactly the same split settings as features.py.
    train_indices, test_indices = train_test_split(
        np.arange(len(y)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train_raw = X[train_indices]
    y_train = y[train_indices]

    # The holdout test data is deliberately kept separate.
    X_test_raw = X[test_indices]
    y_test = y[test_indices]

    # Check that the train/test indices do not overlap.
    if np.intersect1d(train_indices, test_indices).size != 0:
        raise RuntimeError("Data leakage check failed: train/test overlap found.")

    return X_train_raw, y_train, X_test_raw, y_test


# ============================================================
# 3. DEFINE THE SAME CLASSIFICATION MODELS USED BY THE TEAM
# ============================================================

def get_models():
    return {
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="minkowski",
            p=2,
            n_jobs=-1
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=10,
            random_state=RANDOM_STATE
        ),

        "Naive Bayes": GaussianNB()
    }


# ============================================================
# 4. RUN STRATIFIED K-FOLD CROSS-VALIDATION
# ============================================================

def run_cross_validation(X_train, y_train, n_splits=N_SPLITS):
    class_labels, class_counts = np.unique(y_train, return_counts=True)

    if len(class_labels) < 2 or class_counts.min() < n_splits:
        raise ValueError(
            f"Cannot run {n_splits}-fold Stratified CV. "
            f"The smallest class has only {class_counts.min()} samples. "
            "Reduce N_SPLITS."
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
    }

    results = {}

    for model_name, model in get_models().items():
        print(f"\nRunning {n_splits}-Fold CV for {model_name}...")

        # IMPORTANT:
        # A new scaler is fitted only on each fold's training data.
        # The validation fold is transformed but never used to fit the scaler.
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", clone(model))
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        results[model_name] = {
            "Accuracy": float(scores["test_accuracy"].mean()),
            "Precision": float(scores["test_precision"].mean()),
            "Recall": float(scores["test_recall"].mean()),
            "F1-Score": float(scores["test_f1"].mean())
        }

        print(
            f"Accuracy:  {results[model_name]['Accuracy']:.4f}\n"
            f"Precision: {results[model_name]['Precision']:.4f}\n"
            f"Recall:    {results[model_name]['Recall']:.4f}\n"
            f"F1-Score:  {results[model_name]['F1-Score']:.4f}"
        )

    return results


# ============================================================
# 5. SAVE RESULTS
# ============================================================

def save_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame.from_dict(results, orient="index")
    results_df.index.name = "Model"

    csv_path = OUTPUT_DIR / "cross_validation_results.csv"
    json_path = OUTPUT_DIR / "cross_validation_results.json"

    results_df.to_csv(csv_path)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nResults saved:")
    print(f"- {csv_path}")
    print(f"- {json_path}")

    return results_df


# ============================================================
# 6. MAIN
# ============================================================

def main():
    print("=" * 60)
    print("MALARIA DETECTION - DATA SPLIT & CROSS-VALIDATION")
    print("=" * 60)

    X_train, y_train, X_test, y_test = load_raw_training_data()

    print("\nData split recreated successfully.")
    print(f"Training samples: {len(X_train)}")
    print(f"Holdout test samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Cross-validation folds: {N_SPLITS}")

    print("\nData leakage checks:")
    print("1. Train and holdout test indices do not overlap: PASSED")
    print("2. Holdout test set is not used in cross-validation: PASSED")
    print("3. Scaler is fitted separately inside every CV fold: PASSED")

    results = run_cross_validation(X_train, y_train)
    results_df = save_results(results)

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)
    print(results_df.round(4).to_string())

    print(
        "\nNote: The holdout test set was reserved and was not evaluated "
        "by this script. Final test evaluation remains in Evaluation.py."
    )


if __name__ == "__main__":
    main()
