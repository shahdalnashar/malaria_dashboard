# Interactive Dashboard (Martin)

## Run
Put `app.py`, the `dashboard/` folder and the `.streamlit/` folder in the **same folder** as the team's files
(`features.py`, `knn_model.py`, `Evaluation.py`, ...). Then, from that folder:

```bash
pip install streamlit plotly
python features.py            # creates features + scaler
python kmeans_clustering.py   # K-means + elbow
python Evaluation.py          # trains/evaluates all models
python split.py               # cross-validation
streamlit run app.py
```

If a result file is missing, the app shows which script to run.

## Pages
| Page | Uses |
|---|---|
| Home | project summary, pipeline, team |
| Predict | upload 1 image → result from every model + K-means cluster; upload many → batch report + CSV |
| Model comparison | Evaluation.py results, confusion matrices, train vs test, split.py cross-validation |
| Clustering | kmeans_clustering.py results, PCA plot clusters vs real labels, elbow |
| Experiment lab | choose feature groups / model / K / C / kernel → retrains with the team's functions |

## Files
- `app.py` — entry point and navigation
- `dashboard/utils.py` — loads the team's outputs and runs the prediction pipeline
- `dashboard/style.py` — colors and CSS
- `dashboard/page_*.py` — one file per page
