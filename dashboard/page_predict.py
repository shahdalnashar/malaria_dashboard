"""Predict page: upload cell images and get classification + clustering results."""

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import style, utils


def display_image(img_bgr, size=280):
    """Enlarge small cell images so they are easy to see."""
    big = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_NEAREST)
    st.image(big, channels="BGR")


def show():
    style.page_header("🩸 Predict",
                      "Upload a single-cell microscope image (PNG / JPG). "
                      "Upload several at once for a batch report.")

    comparison = utils.load_json("evaluation_outputs/comparison_results.json")
    models = utils.load_models()
    recommended, _ = utils.best_model(comparison)
    names = list(models)

    c1, c2 = st.columns([2, 1])
    with c1:
        files = st.file_uploader("Cell images", type=["png", "jpg", "jpeg"],
                                 accept_multiple_files=True,
                                 label_visibility="collapsed")
    with c2:
        main_model = st.selectbox(
            "Main model", names,
            index=names.index(recommended) if recommended in names else 0,
            help=f"{recommended} is recommended because it has the best F1-score.")

    if not files:
        st.info("👆 Upload an image to start.")
        return

    if len(files) == 1:
        single(files[0], main_model)
    else:
        batch(files, main_model)


# ------------------------------------------------------------------ one image
def single(file, main_model):
    img = utils.read_uploaded_image(file)
    if img is None:
        st.error("This file couldn't be read as an image.")
        return
    res = utils.predict_image(img)
    main = res["models"][main_model]
    label = utils.CLASS_NAMES[main["label"]]
    confidence = main["p_parasitized"] if main["label"] == 1 else 1 - main["p_parasitized"]

    left, right = st.columns([1, 1.4])
    with left:
        display_image(img)
        st.caption(file.name)
    with right:
        style.verdict(label, confidence, main_model)
        st.write("")
        votes = sum(r["label"] for r in res["models"].values())
        total = len(res["models"])
        a, b = st.columns(2)
        with a:
            style.card("Models saying Parasitized", f"{votes} / {total}",
                       "agreement between models")
        with b:
            km_label = utils.CLASS_NAMES[res["cluster_label"]]
            style.card("K-means cluster", f"Cluster {res['cluster']}",
                       f"this cluster is mostly {km_label}")

    st.write("")
    tab1, tab2, tab3 = st.tabs(["All models", "Where is this cell?", "What the model saw"])

    with tab1:
        df = pd.DataFrame([
            {"Model": m, "P(Parasitized)": r["p_parasitized"],
             "Prediction": utils.CLASS_NAMES[r["label"]]}
            for m, r in res["models"].items()])
        fig = px.bar(df, x="P(Parasitized)", y="Model", orientation="h", color="Prediction",
                     color_discrete_map=style.LABEL_COLORS, range_x=[0, 1],
                     text=df["P(Parasitized)"].map("{:.0%}".format))
        fig.add_vline(x=0.5, line_dash="dash", line_color="gray",
                      annotation_text="decision line")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig)
        st.caption("Above 50% → Parasitized, below 50% → Uninfected.")

    with tab2:
        pca, Z, y, _ = utils.pca_map()
        point = pca.transform(res["scaled"])[0]
        fig = go.Figure()
        for lbl, name in utils.CLASS_NAMES.items():
            m = y == lbl
            fig.add_trace(go.Scattergl(x=Z[m, 0], y=Z[m, 1], mode="markers", name=name,
                                       marker=dict(size=5, opacity=.45,
                                                   color=style.LABEL_COLORS[name])))
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers+text",
                                 name="Your cell", text=["Your cell"],
                                 textposition="top center",
                                 marker=dict(size=22, symbol="star", color="#FACC15",
                                             line=dict(width=2, color="black"))))
        fig.update_layout(height=430, xaxis_title="PC1", yaxis_title="PC2",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig)
        st.caption("Each dot is a test cell, reduced from all features to 2 numbers "
                   "with PCA. Cells near the star look similar to your cell.")

    with tab3:
        a, b = st.columns([1, 1.6])
        with a:
            prepared = (utils.prepare_image(img) * 255).astype("uint8")
            display_image(prepared, 220)
            st.caption("After preprocessing (128×128)")
        with b:
            key_features_chart(res["raw"][0])


def key_features_chart(x_raw):
    """Compare the stain ratios of this cell with the average healthy / infected cell."""
    data = utils.load_npz("features_raw.npz")
    names = [str(n) for n in data["feature_names"]]
    rows = []
    for f, title in [("stained_pixel_ratio", "Strongly stained area"),
                     ("dark_pixel_ratio", "Dark area")]:
        if f not in names:
            continue
        i = names.index(f)
        rows += [
            {"Feature": title, "Who": "Average uninfected",
             "Value": data["X"][data["y"] == 0, i].mean()},
            {"Feature": title, "Who": "Average parasitized",
             "Value": data["X"][data["y"] == 1, i].mean()},
            {"Feature": title, "Who": "This cell", "Value": x_raw[i]},
        ]
    if not rows:
        return
    fig = px.bar(pd.DataFrame(rows), x="Feature", y="Value", color="Who", barmode="group",
                 color_discrete_map={"Average uninfected": style.HEALTHY,
                                     "Average parasitized": style.INFECTED,
                                     "This cell": "#FACC15"})
    fig.update_layout(height=320, yaxis_tickformat=".0%",
                      margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
    st.plotly_chart(fig)
    st.caption("Parasites appear as dark purple spots, so infected cells usually "
               "have a larger stained area.")


# ------------------------------------------------------------------ many images
def batch(files, main_model):
    rows, images = [], []
    progress = st.progress(0.0, text="Analyzing images…")
    for i, f in enumerate(files):
        img = utils.read_uploaded_image(f)
        if img is None:
            rows.append({"File": f.name, "Prediction": "Unreadable"})
        else:
            r = utils.predict_image(img)
            m = r["models"][main_model]
            rows.append({"File": f.name,
                         "Prediction": utils.CLASS_NAMES[m["label"]],
                         "P(Parasitized)": round(m["p_parasitized"], 3),
                         "K-means cluster": r["cluster"]})
            images.append((f.name, img, utils.CLASS_NAMES[m["label"]]))
        progress.progress((i + 1) / len(files), text="Analyzing images…")
    progress.empty()

    df = pd.DataFrame(rows)
    n_inf = int((df["Prediction"] == "Parasitized").sum())
    n_ok = int((df["Prediction"] == "Uninfected").sum())

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.3])
    with c1:
        style.card("Images", f"{len(df)}")
    with c2:
        style.card("Parasitized", f"{n_inf}")
    with c3:
        style.card("Uninfected", f"{n_ok}")
    with c4:
        fig = px.pie(names=["Parasitized", "Uninfected"], values=[n_inf, n_ok], hole=.6,
                     color=["Parasitized", "Uninfected"],
                     color_discrete_map=style.LABEL_COLORS)
        fig.update_layout(height=150, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
        st.plotly_chart(fig)

    st.write("")
    grid = st.columns(6)
    for i, (name, img, lbl) in enumerate(images[:24]):
        with grid[i % 6]:
            st.image(cv2.resize(img, (120, 120)), channels="BGR")
            st.markdown(style.pill(lbl), unsafe_allow_html=True)
    if len(images) > 24:
        st.caption(f"Showing 24 of {len(images)} images. All results are in the table.")

    st.write("")
    st.dataframe(df, hide_index=True)
    st.download_button("⬇️ Download results (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="malaria_predictions.csv", mime="text/csv")
