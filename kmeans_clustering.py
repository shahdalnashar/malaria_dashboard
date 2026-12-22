"""
K-means Clustering for Malaria Cell Detection  (Aya's part)

Input  : features_scaled.npz  (produced by Giovanni's feature_extraction.py)
         keys: X_train, X_test, y_train, y_test, feature_names
Output : kmeans_outputs/  -> metrics.json, results.npz, kmeans_model.joblib, plots (*.png)

Rules followed (so Mariam's leakage check passes):
  - K-means is FIT on X_train only (labels are never used for training).
  - X_test is only passed through .predict().
  - Labels are used ONLY for evaluation and for naming clusters (majority vote from TRAIN).
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # works without a display (Colab / servers)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             f1_score, normalized_mutual_info_score,
                             precision_score, recall_score, silhouette_score)

RANDOM_STATE = 42
FEATURES_FILE = "features_scaled.npz"
OUT_DIR = "kmeans_outputs"
K_RANGE = range(2, 9)       # for Elbow / Silhouette analysis
SIL_SAMPLE = 5000           # silhouette is O(n^2), so we sample


# ----------------------------------------------------------------- data
def load_data(path=FEATURES_FILE):
    d = np.load(path, allow_pickle=True)
    return d["X_train"], d["X_test"], d["y_train"], d["y_test"], d["feature_names"]


# ----------------------------------------------------------------- model
def fit_kmeans(X_train, k=2, random_state=RANDOM_STATE):
    """Unsupervised fit on training features only."""
    model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    model.fit(X_train)
    return model


def map_clusters_to_labels(clusters, y):
    """Majority vote: each cluster gets the most frequent true label inside it.
    Must be computed on TRAIN and reused on TEST."""
    mapping = {}
    for c in np.unique(clusters):
        vals, counts = np.unique(y[clusters == c], return_counts=True)
        mapping[int(c)] = int(vals[np.argmax(counts)])
    return mapping


def apply_mapping(clusters, mapping):
    return np.array([mapping[int(c)] for c in clusters])


# ----------------------------------------------------------------- k selection
def elbow_analysis(X_train, k_range=K_RANGE):
    inertias, sils = [], []
    for k in k_range:
        m = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_train)
        inertias.append(float(m.inertia_))
        sils.append(float(silhouette_score(
            X_train, m.labels_,
            sample_size=min(SIL_SAMPLE, len(X_train)), random_state=RANDOM_STATE)))
        print(f"  K={k}: inertia={inertias[-1]:.0f}  silhouette={sils[-1]:.4f}")
    return list(k_range), inertias, sils


# ----------------------------------------------------------------- evaluation
def evaluate(X, y_true, clusters, y_pred):
    """Returns a dict of metrics. y_pred = clusters mapped to class labels."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "adjusted_rand_index": float(adjusted_rand_score(y_true, clusters)),
        "normalized_mutual_info": float(normalized_mutual_info_score(y_true, clusters)),
        "silhouette": float(silhouette_score(
            X, clusters, sample_size=min(SIL_SAMPLE, len(X)),
            random_state=RANDOM_STATE)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# ----------------------------------------------------------------- plots
def plot_elbow(ks, inertias, sils, out_dir):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ks, inertias, "o-")
    ax[0].set(title="Elbow Method", xlabel="K", ylabel="Inertia")
    ax[1].plot(ks, sils, "o-", color="tab:orange")
    ax[1].set(title="Silhouette Score vs K", xlabel="K", ylabel="Silhouette")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "elbow_silhouette.png"), dpi=150)
    plt.close(fig)


def plot_confusion(cm, out_dir, title="K-means Confusion Matrix (Test)"):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    names = ["Uninfected/0", "Parasitized/1"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="True", title=title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def plot_pca(X, y_true, clusters, out_dir, n=3000):
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    Z = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X[idx])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(Z[:, 0], Z[:, 1], c=clusters[idx], cmap="coolwarm", s=6, alpha=0.6)
    ax[0].set_title("K-means clusters (PCA 2D)")
    ax[1].scatter(Z[:, 0], Z[:, 1], c=y_true[idx], cmap="coolwarm", s=6, alpha=0.6)
    ax[1].set_title("True labels (PCA 2D)")
    for a in ax:
        a.set(xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pca_clusters_vs_labels.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- main
def main(k=2, run_elbow=True):
    os.makedirs(OUT_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test, names = load_data()
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    # 1) Choose K (Elbow + Silhouette) -- on TRAIN only
    if run_elbow:
        print("Elbow / Silhouette analysis:")
        ks, inertias, sils = elbow_analysis(X_train)
        plot_elbow(ks, inertias, sils, OUT_DIR)

    # 2) Fit final model on TRAIN only
    model = fit_kmeans(X_train, k=k)
    train_clusters = model.labels_
    test_clusters = model.predict(X_test)

    # 3) Cluster -> class mapping learned from TRAIN, applied to both
    mapping = map_clusters_to_labels(train_clusters, y_train)
    print("Cluster -> label mapping (from train):", mapping)
    train_pred = apply_mapping(train_clusters, mapping)
    test_pred = apply_mapping(test_clusters, mapping)

    # 4) Evaluate
    metrics = {
        "k": k,
        "cluster_to_label": mapping,
        "train": evaluate(X_train, y_train, train_clusters, train_pred),
        "test": evaluate(X_test, y_test, test_clusters, test_pred),
    }
    for split in ("train", "test"):
        m = metrics[split]
        print(f"\n[{split.upper()}] acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
              f"rec={m['recall']:.4f} f1={m['f1']:.4f} ARI={m['adjusted_rand_index']:.4f} "
              f"NMI={m['normalized_mutual_info']:.4f} sil={m['silhouette']:.4f}")
        print("Confusion matrix:\n", np.array(m["confusion_matrix"]))

    # 5) Plots
    plot_confusion(metrics["test"]["confusion_matrix"], OUT_DIR)
    plot_pca(X_test, y_test, test_clusters, OUT_DIR)

    # 6) Save everything for Mena (evaluation) and Martin (dashboard)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.savez(os.path.join(OUT_DIR, "results.npz"),
             train_clusters=train_clusters, test_clusters=test_clusters,
             train_pred=train_pred, test_pred=test_pred,
             y_train=y_train, y_test=y_test)
    joblib.dump({"model": model, "mapping": mapping},
                os.path.join(OUT_DIR, "kmeans_model.joblib"))
    print(f"\nSaved everything in ./{OUT_DIR}/")
    return metrics


if __name__ == "__main__":
    main(k=2, run_elbow=True)
