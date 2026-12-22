"""
Shared helpers for the dashboard (Martin's part).

Everything here only READS the files the team already produces:
    scaler.joblib                          -> features.py   (Giovanni)
    features_raw.npz / features_scaled.npz -> features.py   (Giovanni)
    evaluation_outputs/*                   -> Evaluation.py (Menna)
    kmeans_outputs/*                       -> kmeans_clustering.py (Aya)
    split_outputs/*                        -> split.py      (Mariam)

The prediction pipeline for a new image uses the team's own code
(preprocessing + features.extract_features), so a new image goes through
exactly the same steps as the training images.
"""

from pathlib import Path
import json
import sys
import time

import cv2
import joblib
import numpy as np
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

# Project root = the folder that contains app.py and the team's files
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import features  # Giovanni's file  # noqa: E402

CLASS_NAMES = {0: "Uninfected", 1: "Parasitized"}
IMAGE_SIZE = (128, 128)  # same size used in preprocessing.py
RANDOM_STATE = 42

# Where Menna's Evaluation.py saves each model (falls back to the single-model files)
MODEL_FILES = {
    "KNN": ["evaluation_outputs/knn_model.joblib", "knn_model.joblib"],
    "SVM": ["evaluation_outputs/svm_model.joblib", "svm_model.joblib"],
    "Decision Tree": ["evaluation_outputs/decision_tree_model.joblib"],
    "Naive Bayes": ["evaluation_outputs/naive_bayes_model.joblib"],
}

# Files the dashboard needs, and which script creates them
REQUIRED_FILES = {
    "scaler.joblib": "features.py",
    "features_raw.npz": "features.py",
    "features_scaled.npz": "features.py",
    "evaluation_outputs/comparison_results.json": "Evaluation.py",
    "evaluation_outputs/predictions.npz": "Evaluation.py",
    "kmeans_outputs/kmeans_model.joblib": "kmeans_clustering.py",
    "kmeans_outputs/metrics.json": "kmeans_clustering.py",
}


# ============================================================
# 1. LOADING THE TEAM'S OUTPUTS
# ============================================================

def missing_files():
    """Return {file: script that creates it} for every required file not found."""
    return {f: s for f, s in REQUIRED_FILES.items() if not (ROOT / f).exists()}


@st.cache_resource
def load_models():
    models = {}
    for name, candidates in MODEL_FILES.items():
        for rel in candidates:
            if (ROOT / rel).exists():
                models[name] = joblib.load(ROOT / rel)
                break
    return models


@st.cache_resource
def load_scaler():
    return joblib.load(ROOT / "scaler.joblib")


@st.cache_resource
def load_kmeans():
    """Aya's file: {'model': KMeans, 'mapping': {cluster: label}}"""
    return joblib.load(ROOT / "kmeans_outputs/kmeans_model.joblib")


@st.cache_data
def load_json(rel):
    p = ROOT / rel
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_npz(rel):
    p = ROOT / rel
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def best_model(comparison):
    """Automatic model recommendation: classifier with the highest F1-score."""
    candidates = {m: v for m, v in comparison.items() if m != "K-means"}
    name = max(candidates, key=lambda m: candidates[m]["F1-Score"])
    return name, candidates[name]


# ============================================================
# 2. FEATURE GROUPS (built from Giovanni's feature_names)
# ============================================================

def group_of(feature_name):
    if feature_name.startswith("lbp_"):
        return "LBP texture"
    if feature_name.startswith("glcm_"):
        return "GLCM texture"
    if "_hist_" in feature_name:
        return "Color histograms"
    if feature_name in ("dark_pixel_ratio", "stained_pixel_ratio"):
        return "Stain ratios"
    return "Color statistics"


def feature_groups(names):
    """{group name: [column indices]} in a fixed order."""
    order = ["Color statistics", "Color histograms", "LBP texture",
             "GLCM texture", "Stain ratios"]
    groups = {g: [] for g in order}
    for i, n in enumerate(names):
        groups[group_of(str(n))].append(i)
    return {g: idx for g, idx in groups.items() if idx}


# ============================================================
# 3. PREDICTING A NEW IMAGE
# ============================================================

def read_uploaded_image(uploaded_file):
    """Read an uploaded file with OpenCV -> BGR, the same color order as cv2.imread
    in preprocessing.py. (Reading it with PIL would give RGB and wrong features.)"""
    data = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def prepare_image(img_bgr):
    """Same steps as preprocessing.py: resize to 128x128 and scale to [0, 1].
    If Mohamed adds preprocess_image() to his file, it is used automatically."""
    try:
        import preprocessing
        if hasattr(preprocessing, "preprocess_image"):
            return preprocessing.preprocess_image(img_bgr)
    except ImportError:
        pass
    img = cv2.resize(img_bgr, IMAGE_SIZE)
    return img.astype("float32") / 255.0


def image_features(img_bgr):
    """Raw (unscaled) feature vector of one image, shape (1, n_features)."""
    img = prepare_image(img_bgr)
    x = features.extract_features(img)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)  # same as features.extract_all
    return x.reshape(1, -1)


def parasitized_probability(model, X):
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    return float(proba[classes.index(1)]) if 1 in classes else 0.0


def predict_image(img_bgr):
    """Run every model on one image. Returns raw/scaled features, per-model results
    and the K-means cluster."""
    raw = image_features(img_bgr)
    scaled = load_scaler().transform(raw)

    results = {}
    for name, model in load_models().items():
        p = parasitized_probability(model, scaled)
        results[name] = {"label": int(p >= 0.5), "p_parasitized": p}

    km = load_kmeans()
    cluster = int(km["model"].predict(scaled)[0])
    cluster_label = int(km["mapping"][cluster])

    return {"raw": raw, "scaled": scaled, "models": results,
            "cluster": cluster, "cluster_label": cluster_label}


# ============================================================
# 4. PCA MAP (for the clustering page and "where is my cell")
# ============================================================

@st.cache_resource
def pca_map(n_points=2500):
    """PCA fitted on TRAIN features only, then applied to a sample of TEST cells."""
    data = load_npz("features_scaled.npz")
    km_res = load_npz("kmeans_outputs/results.npz")
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(data["X_train"])

    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(data["X_test"]), size=min(n_points, len(data["X_test"])),
                     replace=False)
    Z = pca.transform(data["X_test"][idx])
    y = data["y_test"][idx]
    clusters = km_res["test_clusters"][idx] if km_res is not None else None
    return pca, Z, y, clusters


# ============================================================
# 5. EXPERIMENT LAB (re-trains the team's models on a chosen setup)
# ============================================================

def _train(model_name, X, y, k, C, kernel):
    """Uses each teammate's own training function."""
    if model_name == "KNN":
        import knn_model
        return knn_model.train_knn(X, y, n_neighbors=k)
    if model_name == "SVM":
        import svm_model
        return svm_model.train_svm(X, y, kernel=kernel, C=C)
    import extra_models
    if model_name == "Decision Tree":
        return extra_models.train_decision_tree(X, y)
    return extra_models.train_naive_bayes(X, y)


@st.cache_data(show_spinner=False)
def run_experiment(groups, model_name, n_train, k=5, C=1.0, kernel="rbf"):
    """groups: tuple of feature-group names. Trains on a sample of the TRAIN set
    and evaluates on the full TEST set (the scaler was already fitted on train only)."""
    data = load_npz("features_scaled.npz")
    gmap = feature_groups(data["feature_names"])
    cols = sorted(i for g in groups for i in gmap[g])

    rng = np.random.RandomState(RANDOM_STATE)
    n_train = min(n_train, len(data["y_train"]))
    idx = rng.choice(len(data["y_train"]), size=n_train, replace=False)
    X_train = data["X_train"][idx][:, cols]
    y_train = data["y_train"][idx]
    X_test = data["X_test"][:, cols]
    y_test = data["y_test"]

    start = time.time()
    model = _train(model_name, X_train, y_train, k, C, kernel)
    pred = model.predict(X_test)
    seconds = time.time() - start

    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-Score": f1_score(y_test, pred, zero_division=0),
        "cm": confusion_matrix(y_test, pred, labels=[0, 1]),
        "n_features": len(cols),
        "seconds": seconds,
    }
 