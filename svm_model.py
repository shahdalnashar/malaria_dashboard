"""
SVM model for the Malaria Detection project.
"""

from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.svm import SVC

# Import لملفات التيم
import preprocessing
import features
import knn_model


RANDOM_STATE = 42
MODEL_PATH = Path("svm_model.joblib")
FEATURES_PATH = Path("features_scaled.npz")


def get_data(file_path=FEATURES_PATH):
    """لو ملف features_scaled.npz مش موجود، بيشغل features.py أوتوماتيك، وبعدين يحمل الداتا"""
    if not Path(file_path).exists():
        print("features_scaled.npz not found. Running features.py first...")
        features.main()

    return knn_model.load_features(file_path)


def train_svm(X_train, y_train, kernel="rbf", C=1.0, gamma="scale"):
    """Train an SVM classifier using the scaled training features."""
    model = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        probability=True,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_svm(model, X_test, y_test):
    """Evaluate the trained model and print standard classification metrics."""
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    print("\nSVM Evaluation")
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
    X_train, X_test, y_train, y_test = get_data()

    print("Training SVM model...")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")

    model = train_svm(X_train, y_train)
    results = evaluate_svm(model, X_test, y_test)

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    return model, results


if __name__ == "__main__":
    main()