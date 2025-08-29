# NAVI — Community Segmentation via Clustering

Unsupervised segmentation of U.S. geographies to surface look‑alike communities and prioritize outreach. This repo contains the dataset (Excel), a working notebook, a presentation deck, and environment requirements.

> See the deck for framing, takeaways, and next steps: [`reports/Navi Presentation.pdf`](reports/Navi%20Presentation.pdf).

## Overview
- **Goal:** Group similar geographies into actionable segments for targeting, messaging, and resource allocation.
- **Approach:** EDA → feature selection/cleaning → scaling → clustering (K‑Means as baseline; compare Agglomerative and DBSCAN) → silhouette/CH scores → PCA projection for 2D plots → profile each cluster.
- **Outputs:** Cluster assignments per geography, descriptive profiles, and visualizations.

## Data
- **File:** `data/Clustering_Data.xlsx` (Excel)
- **Sheet:** `updated_with_county_state`
- **Observed shape:** `848` rows × 55 columns
- **Key ID columns:** `Geography`, `County`, `State` (do not cluster on these).
- **Notes on features:** Many columns are estimates with paired *MOE* (margin of error) columns (e.g., `MOE One or more under 18`). For stable clustering, exclude the MOE columns and use the estimate columns; optionally keep percentages rather than raw counts where both exist.

> If your local path uses a colon (e.g., `data:Clustering_Data.xlsx`), rename it in the repo to `data/Clustering_Data.xlsx`.

## Environment
Create and activate a virtual environment, then install the requirements:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```
Typical packages used here: pandas, numpy, scikit-learn, matplotlib, seaborn, scipy, jupyter.

## Project structure
```
.
├─ data/
│  └─ Clustering_Data.xlsx
├─ notebooks/
│  └─ navi_clustering.ipynb
├─ reports/
│  └─ Navi Presentation.pdf
├─ src/
│  ├─ features.py
│  ├─ cluster.py
│  └─ visualize.py
└─ README.md
```

## Quickstart

### 1) Feature prep
```python
# src/features.py
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ID_COLS = ["Geography", "County", "State"]

def load_features(path="data/Clustering_Data.xlsx", sheet_name="updated_with_county_state"):
    df = pd.read_excel(path, sheet_name=sheet_name)
    id_df = df[ID_COLS].copy()
    # Drop MOE columns and any obvious identifiers
    feature_cols = [c for c in df.columns if c not in ID_COLS and not c.startswith("MOE ")]
    X = df[feature_cols].copy()
    # Basic cleaning
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputer.fit_transform(X))
    return id_df, X, X_scaled, feature_cols
```

### 2) Model selection (K choice)
```python
# src/cluster.py
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from features import load_features

id_df, X, X_scaled, feature_cols = load_features()

best_k, best_score = None, -1
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print("k=%d: silhouette=%.3f" % (k, score))
    if score > best_score:
        best_k, best_score = k, score

print("Best k:", best_k, "silhouette:", round(best_score, 3))
```

### 3) Train final model & export
```python
# continue in src/cluster.py
from sklearn.cluster import KMeans
import pandas as pd

k = best_k or 5
km = KMeans(n_clusters=k, n_init=50, random_state=42)
labels = km.fit_predict(X_scaled)

out = id_df.copy()
out["cluster"] = labels
out.to_csv("clusters.csv", index=False)

# Simple cluster profiles (means)
profiles = pd.DataFrame(X, columns=feature_cols)
profiles["cluster"] = labels
profiles = profiles.groupby("cluster").mean().reset_index()
profiles.to_csv("cluster_profiles.csv", index=False)

print("Wrote clusters.csv and cluster_profiles.csv")
```

### 4) Visualize in 2D (PCA)
```python
# src/visualize.py
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from features import load_features
from sklearn.cluster import KMeans

id_df, X, X_scaled, feature_cols = load_features()
km = KMeans(n_clusters=5, n_init=50, random_state=42).fit(X_scaled)
labels = km.labels_

pca = PCA(n_components=2, random_state=42)
Z = pca.fit_transform(X_scaled)
plt.figure(figsize=(8,6))
plt.scatter(Z[:,0], Z[:,1], s=12, alpha=0.8, c=labels)
plt.title("Communities — PCA(2) colored by K=5 clusters")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.tight_layout(); plt.savefig("pca_scatter.png", dpi=150)
```
