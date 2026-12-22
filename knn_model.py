"""
KNN model for the Malaria Detection project.

Input:
    features_scaled.npz created by features.py

Expected keys:
    X_train, X_test, y_train, y_test

Run from the project root:
    python src/knn_model.py
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.neighbors import KNeighborsClassifier


RANDOM_STATE = 42
N_NEIGHBORS = 5
MODEL_PATH = Path("knn_model.joblib")
FEATURES_PATH = Path("features_scaled.npz")


def load_features(file_path=FEATURES_PATH):
    """Load the already-scaled train/test feature arrays."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"{file_path} not found. Run features.py first to create it."
        )

    data = np.load(file_path)
    required_keys = {"X_train", "X_test", "y_train", "y_test"}
    missing = required_keys.difference(data.files)

    if missing:
        raise KeyError(f"Missing keys in {file_path}: {sorted(missing)}")

    return (
        data["X_train"],
        data["X_test"],
        data["y_train"],
        data["y_test"],
    )


def train_knn(X_train, y_train, n_neighbors=N_NEIGHBORS):
    """Train a KNN classifier using the scaled training features."""
    model = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights="distance",
        metric="minkowski",
        p=2,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_knn(model, X_test, y_test):
    """Evaluate the trained model and print standard classification metrics."""
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    print("\nKNN Evaluation")
    print("------------------------------")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nConfusion Matrix:")
    print(matrix)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Uninfected", "Parasitized"],
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy,
        "confusion_matrix": matrix,
        "predictions": predictions,
    }


def main():
    X_train, X_test, y_train, y_test = load_features()

    print("Training KNN model...")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")

    model = train_knn(X_train, y_train)
    results = evaluate_knn(model, X_test, y_test)

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    return model, results


if __name__ == "__main__":
    main()
