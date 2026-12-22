"""
Malaria Cell Detector - Interactive Dashboard (Martin's part)

Run from the project folder (the same folder as features.py, knn_model.py, ...):
    streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Malaria Cell Detector", page_icon="🔬", layout="wide")

from dashboard import style, utils  # noqa: E402
from dashboard import (page_clustering, page_compare, page_home,  # noqa: E402
                       page_lab, page_predict)

PAGES = {
    "🏠 Home": page_home,
    "🩸 Predict": page_predict,
    "📊 Model comparison": page_compare,
    "🧩 Clustering": page_clustering,
    "🧪 Experiment lab": page_lab,
}


def setup_message(missing):
    st.title("🔬 Malaria Cell Detector")
    st.warning("Some result files are missing. Run the team's scripts first, "
               "in this order, from this folder:")
    st.code("python features.py\npython kmeans_clustering.py\n"
            "python Evaluation.py\npython split.py", language="bash")
    st.markdown("**Missing files:**")
    for f, script in missing.items():
        st.markdown(f"- `{f}` ← created by `{script}`")


def main():
    style.apply()

    with st.sidebar:
        st.markdown("## 🔬 Malaria Detector")
        st.caption("Pattern Recognition · PR-2026")
        page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
        st.divider()
        models = utils.load_models() if not utils.missing_files() else {}
        if models:
            st.caption("Loaded models: " + ", ".join(models) + ", K-means")
        st.caption("⚠️ Educational use only — not a medical diagnosis tool.")

    missing = utils.missing_files()
    if missing:
        setup_message(missing)
        return

    PAGES[page].show()


main()
