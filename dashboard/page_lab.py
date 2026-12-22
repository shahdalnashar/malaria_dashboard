"""Experiment lab: pick features and settings, retrain the team's models, see the effect."""

import plotly.express as px
import streamlit as st

from dashboard import style, utils

MODELS = ["KNN", "SVM", "Decision Tree", "Naive Bayes"]


def show():
    style.page_header("🧪 Experiment lab",
                      "Choose which features and which model to use, then run. "
                      "The numbers show how each choice changes the result.")

    data = utils.load_npz("features_scaled.npz")
    groups = utils.feature_groups(data["feature_names"])
    n_train_max = len(data["y_train"])

    left, right = st.columns([1, 2.2], gap="large")

    with left:
        with st.form("lab"):
            st.markdown("**1. Features**")
            chosen = [g for g in groups
                      if st.checkbox(f"{g} ({len(groups[g])})", value=True, key=f"g_{g}")]

            st.markdown("**2. Model**")
            model_name = st.selectbox("Model", MODELS, label_visibility="collapsed")
            k = st.slider("K neighbours (KNN only)", 1, 25, 5, step=2)
            C = st.select_slider("C (SVM only)", [0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
            kernel = st.selectbox("Kernel (SVM only)", ["rbf", "linear", "poly"])

            st.markdown("**3. Training size**")
            n_train = st.slider("Training images", 1000, min(10000, n_train_max),
                                min(3000, n_train_max), step=1000,
                                help="A sample of the training set, so each run is fast.")
            run = st.form_submit_button("▶ Run experiment", type="primary")

    with right:
        if not run and "lab_last" not in st.session_state:
            st.info("Choose your settings on the left and press **Run experiment**.")
            return
        if run:
            if not chosen:
                st.error("Choose at least one feature group.")
                return
            with st.spinner(f"Training {model_name}…"):
                res = utils.run_experiment(tuple(chosen), model_name, n_train,
                                           k=k, C=C, kernel=kernel)
            st.session_state["lab_prev"] = st.session_state.get("lab_last")
            st.session_state["lab_last"] = {"res": res, "model": model_name,
                                            "groups": chosen}
        show_result(st.session_state["lab_last"], st.session_state.get("lab_prev"))


def show_result(last, prev):
    res = last["res"]
    st.markdown(f"**{last['model']}** · {res['n_features']} features · "
                f"trained in {res['seconds']:.1f}s")

    cols = st.columns(4)
    for col, m in zip(cols, ["Accuracy", "Precision", "Recall", "F1-Score"]):
        delta = None
        if prev is not None:
            delta = f"{(res[m] - prev['res'][m]) * 100:+.1f} pts vs last run"
        col.metric(m, f"{res[m]:.1%}", delta)

    labels = ["Uninfected", "Parasitized"]
    fig = px.imshow(res["cm"], x=labels, y=labels, text_auto=True,
                    color_continuous_scale="Purples",
                    labels=dict(x="Predicted", y="Actual", color="Cells"))
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10),
                      title="Confusion matrix (full test set)")
    st.plotly_chart(fig)

    st.caption("Ideas to try: use only 'Color statistics', then add 'Stain ratios' "
               "and watch Recall · change K in KNN · compare SVM kernels.")
