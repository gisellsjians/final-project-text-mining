"""
build_projection.py -- Pra-hitung koordinat 2D (PCA & UMAP) untuk scatter plot di dashboard.

Kenapa dipra-hitung? UMAP butuh beberapa detik-menit; Streamlit dijalankan ulang setiap interaksi,
jadi koordinat disimpan sekali ke app/assets/data/ lalu cukup dibaca.

Ruang fitur: W2V_TFIDF (vectorizer yang tersimpan di models/kmeans.joblib), sama dengan ruang
yang dipakai K-Means dan AHC. Ini BERBEDA dari proyeksi t-SNE di notebook 05 (TF-IDF acuan),
sehingga gambar di dashboard adalah ilustrasi tambahan, bukan pengganti gambar di notebook.

Jalankan dari root repo:
    python app/scripts/build_projection.py
Butuh: umap-learn (hanya untuk skrip ini; tidak diperlukan saat aplikasi berjalan).
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))

N_SAMPLE = 4000
SEED = 42
OUT = ROOT / "app" / "assets" / "data"
OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(ROOT / "data/processed/bca_prepro_final.csv")
lab = pd.read_csv(ROOT / "data/results/label_model.csv")
d = d[d["doc_id"].isin(lab["doc_id"])].reset_index(drop=True)

rng = np.random.RandomState(SEED)
samp = d.iloc[np.sort(rng.choice(len(d), size=min(N_SAMPLE, len(d)), replace=False))].reset_index(drop=True)

km = joblib.load(ROOT / "models/kmeans.joblib")
X = km["vectorizer"].transform(samp["text_clean"].tolist())

pca = PCA(n_components=2, random_state=SEED).fit(X)
P = pca.transform(X)

try:
    import umap
    U = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.15, metric="cosine", random_state=SEED).fit_transform(X)
except ImportError:
    print("umap-learn belum terpasang -> kolom UMAP diisi NaN (pip install umap-learn)")
    U = np.full((len(samp), 2), np.nan)

out = pd.DataFrame({"doc_id": samp["doc_id"], "pca_x": P[:, 0], "pca_y": P[:, 1], "umap_x": U[:, 0], "umap_y": U[:, 1]})
out.round(5).to_csv(OUT / "proyeksi_2d.csv", index=False)
joblib.dump({"pca": pca, "explained": pca.explained_variance_ratio_.tolist(), "ruang": "W2V_TFIDF"}, OUT / "pca_w2v.joblib")
print("Tersimpan:", OUT / "proyeksi_2d.csv", "| varians PCA:", np.round(pca.explained_variance_ratio_, 3))
