"""Model comparison page: Menna's evaluation + Mariam's cross-validation."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

from dashboard import style, utils

METRICS = ["Accuracy", "Precision", "Recall", "F1-Score"]


def show():
    style.page_header("📊 Model comparison",
                      "Results of every algorithm on the same 20% test set.")

    comparison = utils.load_json("evaluation_outputs/comparison_results.json")
    df = pd.DataFrame(comparison).T[METRICS].astype(float)
    best_name, best = utils.best_model(comparison)

    # ---- recommended model + headline numbers
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    with c1:
        style.card("⭐ Recommended model", best_name, "highest F1-score")
    with c2:
        style.card("Accuracy", f"{best['Accuracy']:.1%}")
    with c3:
        style.card("Recall", f"{best['Recall']:.1%}", "infected cells found")
    with c4:
        style.card("Precision", f"{best['Precision']:.1%}", "correct infected alarms")

    st.write("")
    tabs = st.tabs(["Overview", "Confusion matrix", "Train vs test", "Cross-validation"])

    # ---- 1. all metrics
    with tabs[0]:
        long = df.reset_index(names="Model").melt(id_vars="Model", var_name="Metric",
                                                  value_name="Score")
        fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group",
                     text=long["Score"].map("{:.0%}".format),
                     color_discrete_sequence=["#6D28D9", "#A78BFA", "#DB2777", "#F9A8D4"])
        fig.update_layout(height=420, yaxis_range=[0, 1.05], yaxis_tickformat=".0%",
                          margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
        st.plotly_chart(fig)
        st.dataframe(df.style.format("{:.2%}").highlight_max(color="#DDD6FE", axis=0))
        st.caption("K-means is unsupervised: its clusters are turned into labels "
                   "using the majority class of each cluster in the training set.")

    # ---- 2. confusion matrix from Menna's saved predictions
    with tabs[1]:
        preds = utils.load_npz("evaluation_outputs/predictions.npz")
        options = [k[len("pred_"):] for k in preds if k.startswith("pred_")]
        default = best_name.replace(" ", "_")
        choice = st.radio("Model", options, horizontal=True,
                          index=options.index(default) if default in options else 0)
        cm = confusion_matrix(preds["y_test"], preds[f"pred_{choice}"], labels=[0, 1])
        labels = ["Uninfected", "Parasitized"]

        left, right = st.columns([1.3, 1])
        with left:
            fig = px.imshow(cm, x=labels, y=labels, text_auto=True,
                            color_continuous_scale="Purples",
                            labels=dict(x="Predicted", y="Actual", color="Cells"))
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig)
        with right:
            tn, fp, fn, tp = cm.ravel()
            st.markdown(f"✅ **{tp:,}** infected cells correctly detected")
            st.markdown(f"✅ **{tn:,}** healthy cells correctly cleared")
            st.markdown(f"⚠️ **{fp:,}** healthy cells flagged as infected (false alarm)")
            st.markdown(f"🚨 **{fn:,}** infected cells missed")
            st.caption("In medicine a missed infection (bottom-left) is the most "
                       "dangerous mistake, so Recall matters a lot.")

    # ---- 3. overfitting check
    with tabs[2]:
        tt = utils.load_json("evaluation_outputs/train_test_comparison.json")
        if tt is None:
            st.info("Run Evaluation.py to create train_test_comparison.json.")
        else:
            tdf = pd.DataFrame(tt).T.reset_index(names="Model")
            long = tdf.melt(id_vars="Model", value_vars=["Train Accuracy", "Test Accuracy"],
                            var_name="Set", value_name="Accuracy")
            fig = px.bar(long, x="Model", y="Accuracy", color="Set", barmode="group",
                         text=long["Accuracy"].map("{:.1%}".format),
                         color_discrete_map={"Train Accuracy": "#A78BFA",
                                             "Test Accuracy": "#6D28D9"})
            fig.update_layout(height=400, yaxis_range=[0, 1.05], yaxis_tickformat=".0%",
                              margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
            st.plotly_chart(fig)
            st.caption("A big gap between train and test means overfitting. "
                       "Note: KNN with weights='distance' always scores 100% on the "
                       "training set, because each training cell is its own nearest "
                       "neighbour at distance 0.")

    # ---- 4. Mariam's cross-validation
    with tabs[3]:
        cv = utils.load_json("split_outputs/cross_validation_results.json")
        if cv is None:
            st.info("Run split.py to create cross_validation_results.json.")
        else:
            rows = []
            for m, v in cv.items():
                rows.append({"Model": m, "Source": "5-fold CV (train set)",
                             "F1-Score": v["F1-Score"]})
                if m in comparison:
                    rows.append({"Model": m, "Source": "Test set",
                                 "F1-Score": comparison[m]["F1-Score"]})
            cdf = pd.DataFrame(rows)
            fig = px.bar(cdf, x="Model", y="F1-Score", color="Source", barmode="group",
                         text=cdf["F1-Score"].map("{:.1%}".format),
                         color_discrete_sequence=["#F9A8D4", "#6D28D9"])
            fig.update_layout(height=400, yaxis_range=[0, 1.05], yaxis_tickformat=".0%",
                              margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
            st.plotly_chart(fig)
            st.caption("Cross-validation and test results are close → the models are "
                       "stable. The scaler is refitted inside every fold, so there is "
                       "no data leakage.")
            st.dataframe(pd.DataFrame(cv).T.style.format("{:.2%}"))
