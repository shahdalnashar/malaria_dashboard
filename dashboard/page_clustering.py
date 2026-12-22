"""Clustering page: Aya's K-means results."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard import style, utils

CLUSTER_COLORS = ["#6D28D9", "#F59E0B", "#0EA5E9", "#DB2777",
                  "#10B981", "#64748B", "#EF4444", "#84CC16"]


def show():
    style.page_header("🧩 Clustering (K-means)",
                      "K-means groups the cells by similarity without ever seeing the labels.")

    metrics = utils.load_json("kmeans_outputs/metrics.json")
    test = metrics["test"]
    mapping = metrics["cluster_to_label"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        style.card("Number of clusters (K)", f"{metrics['k']}")
    with c2:
        style.card("Accuracy after mapping", f"{test['accuracy']:.1%}",
                   "cluster → majority label")
    with c3:
        style.card("Adjusted Rand Index", f"{test['adjusted_rand_index']:.2f}",
                   "1 = clusters match labels")
    with c4:
        style.card("Silhouette", f"{test['silhouette']:.2f}",
                   "how well separated, −1 to 1")

    st.write("")
    st.markdown("**Cluster → label mapping (learned from the training set):** " +
                "  ".join(f"Cluster {c} → {style.pill(utils.CLASS_NAMES[int(l)])}"
                          for c, l in mapping.items()),
                unsafe_allow_html=True)

    st.write("")
    tab1, tab2 = st.tabs(["Clusters vs real labels", "Choosing K"])

    with tab1:
        _, Z, y, clusters = utils.pca_map()
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                            subplot_titles=("What K-means found", "Real labels"))
        for c in sorted(set(clusters.tolist())):
            m = clusters == c
            fig.add_trace(go.Scattergl(
                x=Z[m, 0], y=Z[m, 1], mode="markers", name=f"Cluster {c}",
                marker=dict(size=5, opacity=.5,
                            color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)])), 1, 1)
        for lbl, name in utils.CLASS_NAMES.items():
            m = y == lbl
            fig.add_trace(go.Scattergl(
                x=Z[m, 0], y=Z[m, 1], mode="markers", name=name,
                marker=dict(size=5, opacity=.5, color=style.LABEL_COLORS[name])), 1, 2)
        fig.update_layout(height=460, margin=dict(l=10, r=10, t=40, b=10))
        fig.update_xaxes(title_text="PC1")
        fig.update_yaxes(title_text="PC2", col=1)
        st.plotly_chart(fig)
        st.caption("Both plots show the same test cells (PCA, 2D). The more the two "
                   "plots look alike, the better K-means discovered the real groups.")

    with tab2:
        elbow = metrics.get("elbow")
        png = utils.ROOT / "kmeans_outputs" / "elbow_silhouette.png"
        if elbow:
            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=("Elbow method (inertia)", "Silhouette score"))
            fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["inertia"], mode="lines+markers",
                                     line_color="#6D28D9", name="Inertia"), 1, 1)
            fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["silhouette"],
                                     mode="lines+markers", line_color="#DB2777",
                                     name="Silhouette"), 1, 2)
            fig.update_xaxes(title_text="K")
            fig.update_layout(height=380, showlegend=False,
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig)
        elif png.exists():
            st.image(str(png))
        else:
            st.info("Run kmeans_clustering.py with run_elbow=True to see the elbow plot.")
        st.caption("We look for the 'elbow' where adding more clusters stops helping much. "
                   "K = 2 also matches our two classes.")
