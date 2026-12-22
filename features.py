
import cv2
import joblib
import numpy as np
from scipy.stats import skew
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocessing import main as run_preprocessing   # Mohamed's file (not modified)

RANDOM_STATE = 42
LBP_POINTS, LBP_RADIUS = 8, 1
LBP_BINS = LBP_POINTS + 2          
HIST_BINS = 8
GLCM_LEVELS = 32


def feature_names():
    names = []
    for c in ["B", "G", "R"]:
        names += [f"{c}_mean", f"{c}_std", f"{c}_skew"]
    for c in ["H", "S", "V"]:
        names += [f"{c}_mean", f"{c}_std"]
    for c in ["B", "G", "R"]:
        names += [f"{c}_hist_{i}" for i in range(HIST_BINS)]
    names += [f"lbp_{i}" for i in range(LBP_BINS)]
    names += ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]
    names += ["dark_pixel_ratio", "stained_pixel_ratio"]
    return names


def extract_features(img):
    """img: float32 BGR image in [0,1]. Returns 1-D feature vector."""
    feats = []

    # 1) Color statistics per channel (BGR)
    for c in range(3):
        ch = img[:, :, c].ravel()
        feats += [ch.mean(), ch.std(), float(skew(ch))]

    # 2) HSV statistics (cv2 float HSV: H in [0,360], S,V in [0,1])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0] / 360.0
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    for ch in (h, s, v):
        feats += [ch.mean(), ch.std()]

    # 3) Color histograms (normalized)
    for c in range(3):
        hist, _ = np.histogram(img[:, :, c], bins=HIST_BINS, range=(0, 1))
        feats += list(hist / hist.sum())

    # 4) Texture: LBP histogram
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_u8 = (gray * 255).astype("uint8")
    lbp = local_binary_pattern(gray_u8, LBP_POINTS, LBP_RADIUS, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=LBP_BINS, range=(0, LBP_BINS))
    feats += list(lbp_hist / lbp_hist.sum())

    # 5) Texture: GLCM properties
    quant = (gray_u8 // (256 // GLCM_LEVELS)).astype("uint8")
    glcm = graycomatrix(quant, distances=[1], angles=[0, np.pi / 2],
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        feats.append(float(graycoprops(glcm, prop).mean()))

    # 6) Stain-related ratios (parasites show up as dark / strongly stained spots)
    cell_mask = gray > 0.05                      # ignore black background
    n_cell = max(int(cell_mask.sum()), 1)
    feats.append(float(((gray < 0.35) & cell_mask).sum()) / n_cell)
    feats.append(float(((s > 0.5) & cell_mask).sum()) / n_cell)

    return np.array(feats, dtype="float32")


def extract_all(images):
    X = np.stack([extract_features(img) for img in images])
    # safety: replace NaN/inf (e.g. skew of a constant channel)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    # Data comes from Mohamed's preprocessing.py (download + clean + resize + /255)
    images, labels = run_preprocessing()
    y = np.asarray(labels)
    print("Loaded:", len(images), "images,", y.shape, "labels")

    print("Extracting features...")
    X = extract_all(images)
    names = feature_names()
    assert X.shape[1] == len(names), (X.shape, len(names))
    print("Feature matrix:", X.shape)

    np.savez("features_raw.npz", X=X, y=y, feature_names=np.array(names))

    # Split FIRST, then fit the scaler on train only -> no data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    np.savez("features_scaled.npz",
             X_train=X_train_s, X_test=X_test_s,
             y_train=y_train, y_test=y_test,
             feature_names=np.array(names))
    joblib.dump(scaler, "scaler.joblib")

    print("Train:", X_train_s.shape, "| Test:", X_test_s.shape)
    print("Train mean ~0:", np.abs(X_train_s.mean(axis=0)).max().round(4),
          "| std ~1:", X_train_s.std(axis=0).mean().round(4))
    print("Saved: features_raw.npz, features_scaled.npz, scaler.joblib")


if __name__ == "__main__":
    main()
