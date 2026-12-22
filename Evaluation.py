
"""
Evaluation & Comparison - Malaria Detection Project
Menna's Part
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import features
import knn_model
from svm_model import train_svm
from extra_models import train_extra_models
import kmeans_clustering


# ==============================
# 1. PATHS
# ==============================

OUTPUT_DIR = Path("evaluation_outputs")
FEATURES_FILE = Path("features_scaled.npz")
KMEANS_RESULTS = Path("kmeans_outputs/results.npz")
KMEANS_METRICS = Path("kmeans_outputs/metrics.json")

RANDOM_STATE = 42


# ==============================
# 2. LOAD DATA
# ==============================

def load_data():

    if not FEATURES_FILE.exists():
        print("Features file not found. Extracting features...")
        features.main()

    X_train, X_test, y_train, y_test = knn_model.load_features()

    print("\nData loaded successfully!")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Number of features:", X_train.shape[1])

    return X_train, X_test, y_train, y_test


# ==============================
# 3. TRAIN CLASSIFICATION MODELS
# ==============================

def train_models(X_train, y_train):

    models = {}

    # KNN
    models["KNN"] = KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        metric="minkowski",
        p=2,
        n_jobs=-1
    )

    models["KNN"].fit(X_train, y_train)

    # SVM
    models["SVM"] = train_svm(X_train, y_train)

    # Decision Tree and Naive Bayes
    extra_models = train_extra_models(X_train, y_train)
    models.update(extra_models)

    print("\nAll classification models trained successfully!")

    return models


# ==============================
# 4. EVALUATE CLASSIFICATION MODELS
# ==============================

def evaluate_model(y_test, predictions):

    return {
        "Accuracy": accuracy_score(y_test, predictions),

        "Precision": precision_score(
            y_test, predictions,
            pos_label=1,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test, predictions,
            pos_label=1,
            zero_division=0
        ),

        "F1-Score": f1_score(
            y_test, predictions,
            pos_label=1,
            zero_division=0
        )
    }


# ==============================
# 5. TRAIN VS TEST ACCURACY
# ==============================

def compare_train_test(models, X_train, y_train, X_test, y_test):

    comparison = {}

    print("\n========== TRAIN vs TEST ACCURACY ==========")

    for model_name, model in models.items():

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        train_accuracy = accuracy_score(
            y_train, train_predictions
        )

        test_accuracy = accuracy_score(
            y_test, test_predictions
        )

        comparison[model_name] = {
            "Train Accuracy": train_accuracy,
            "Test Accuracy": test_accuracy,
            "Difference": train_accuracy - test_accuracy
        }

        print(f"\n{model_name}")
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy:  {test_accuracy:.4f}")
        print(
            f"Difference:     "
            f"{train_accuracy - test_accuracy:.4f}"
        )

    return comparison


# ==============================
# 6. EVALUATE K-MEANS
# ==============================

def evaluate_kmeans(y_test):

    if not KMEANS_RESULTS.exists() or not KMEANS_METRICS.exists():

        print("\nK-means results not found. Running K-means...")

        kmeans_clustering.main(k=2, run_elbow=False)

    results = np.load(KMEANS_RESULTS)

    kmeans_y_test = results["y_test"]
    predictions = results["test_pred"]
    clusters = results["test_clusters"]

    if not np.array_equal(y_test, kmeans_y_test):

        raise ValueError(
            "K-means test labels do not match the current test dataset. "
            "Please regenerate K-means results."
        )

    with open(KMEANS_METRICS, "r") as file:
        kmeans_metrics = json.load(file)

    metrics = evaluate_model(y_test, predictions)

    metrics["ARI"] = kmeans_metrics["test"]["adjusted_rand_index"]
    metrics["NMI"] = kmeans_metrics["test"]["normalized_mutual_info"]
    metrics["Silhouette"] = kmeans_metrics["test"]["silhouette"]

    return predictions, clusters, metrics


# ==============================
# 7. CONFUSION MATRIX
# ==============================

def save_confusion_matrix(y_test, predictions, model_name):

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(5, 4))

    image = ax.imshow(cm, cmap="Blues")

    ax.set(
        title=f"{model_name} Confusion Matrix",
        xlabel="Predicted Label",
        ylabel="True Label",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Uninfected", "Parasitized"],
        yticklabels=["Uninfected", "Parasitized"]
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center"
            )

    fig.colorbar(image)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.png"
    )

    plt.close(fig)


# ==============================
# 8. COMPARE MODELS
# ==============================

def plot_comparison(results_df):

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    results_df[metrics].plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("Classification Models Comparison")
    plt.xlabel("Models")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "models_comparison.png"
    )

    plt.close()


# ==============================
# 9. MAIN
# ==============================

def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load data
    X_train, X_test, y_train, y_test = load_data()

    # Train classification models
    models = train_models(X_train, y_train)

    # Compare training and testing accuracy
    train_test_results = compare_train_test(
        models,
        X_train,
        y_train,
        X_test,
        y_test
    )

    all_results = {}
    all_predictions = {}

    # Evaluate classification models
    for model_name, model in models.items():

        predictions = model.predict(X_test)

        all_predictions[model_name] = predictions

        all_results[model_name] = evaluate_model(
            y_test,
            predictions
        )

        joblib.dump(
            model,
            OUTPUT_DIR /
            f"{model_name.lower().replace(' ', '_')}_model.joblib"
        )

        save_confusion_matrix(
            y_test,
            predictions,
            model_name
        )

    # Evaluate K-means
    kmeans_predictions, clusters, kmeans_result = evaluate_kmeans(
        y_test
    )

    all_predictions["K-means"] = kmeans_predictions
    all_results["K-means"] = kmeans_result

    save_confusion_matrix(
        y_test,
        kmeans_predictions,
        "K-means"
    )

    # Create comparison table
    results_df = pd.DataFrame.from_dict(
        all_results,
        orient="index"
    )

    print("\n========== MODELS COMPARISON ==========")
    print(results_df.round(4))

    # Save comparison results
    results_df.to_csv(
        OUTPUT_DIR / "comparison_results.csv"
    )

    with open(
        OUTPUT_DIR / "comparison_results.json",
        "w"
    ) as file:

        json.dump(
            {
                name: {
                    key: (
                        float(value) if value is not None else None
                    )
                    for key, value in metrics.items()
                }
                for name, metrics in all_results.items()
            },
            file,
            indent=4
        )

    # Save train/test accuracy comparison
    with open(
        OUTPUT_DIR / "train_test_comparison.json",
        "w"
    ) as file:

        json.dump(
            {
                name: {
                    key: float(value)
                    for key, value in metrics.items()
                }
                for name, metrics in train_test_results.items()
            },
            file,
            indent=4
        )

    # Save predictions for dashboard
    np.savez(
        OUTPUT_DIR / "predictions.npz",
        y_test=y_test,
        **{
            f"pred_{name.replace(' ', '_')}": pred
            for name, pred in all_predictions.items()
        },
        kmeans_clusters=clusters
    )

    # Plot comparison
    plot_comparison(results_df)

    print("\nEvaluation completed successfully!")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
