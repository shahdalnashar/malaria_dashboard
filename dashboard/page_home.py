"""Home page: what the project does, key numbers and who did what."""

import streamlit as st

from dashboard import style, utils

# Edit names here if needed
PIPELINE = [
    ("Preprocessing", "", "Remove corrupted images, resize to 128×128, scale to [0, 1]"),
    ("Features", "", "Color, LBP and GLCM texture, stain ratios + Standardization"),
    ("Models", "", "KNN, SVM, K-means, Decision Tree, Naive Bayes"),
    ("Evaluation", "", "Metrics, confusion matrix, cross-validation, leakage check"),
    ("Dashboard", "", "This app + code organization and GitHub"),
]


def show():
    st.markdown(
        '<div class="hero"><h1>🔬 Malaria Cell Detector</h1>'
        '<p>Upload a microscope image of a blood cell and the system tells you whether '
        'it is infected with the malaria parasite, using classic pattern recognition '
        'algorithms.</p></div>',
        unsafe_allow_html=True)

    raw = utils.load_npz("features_raw.npz")
    scaled = utils.load_npz("features_scaled.npz")
    comparison = utils.load_json("evaluation_outputs/comparison_results.json")
    best_name, best = utils.best_model(comparison)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        style.card("Cell images", f"{len(raw['y']):,}", "NIH malaria dataset")
    with c2:
        style.card("Features per image", f"{raw['X'].shape[1]}", "color + texture")
    with c3:
        style.card("Test images", f"{len(scaled['y_test']):,}", "20% kept aside")
    with c4:
        style.card("Best model", best_name, f"Accuracy {best['Accuracy']:.1%}")

    st.write("")
    st.subheader("How it works")
    cols = st.columns(len(PIPELINE))
    for i, (col, (title, who, desc)) in enumerate(zip(cols, PIPELINE), start=1):
        with col:
            st.markdown(
                f'<div class="step"><span class="num">{i}</span>'
                f'<div class="t">{title}</div><div class="who">{who}</div>'
                f'<div class="d">{desc}</div></div>',
                unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Classes")
        st.markdown(f"{style.pill('Parasitized')} the cell contains the *Plasmodium* "
                    "parasite (purple stained spots).", unsafe_allow_html=True)
        st.markdown(f"{style.pill('Uninfected')} a healthy red blood cell.",
                    unsafe_allow_html=True)
    with right:
        st.subheader("Pages")
        st.markdown(
            "- **Predict** — upload one or more cell images\n"
            "- **Model comparison** — all metrics, confusion matrices, cross-validation\n"
            "- **Clustering** — what K-means found without using labels\n"
            "- **Experiment lab** — change features and settings, see the effect")

    st.write("")
    style.disclaimer()
