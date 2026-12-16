"""Prediksi ulasan baru memakai model yang SUDAH DILATIH di notebook 04 (models/*.joblib).

Alur sama persis dengan notebook: preprocessing V5 (src/preprocessing.py) -> vectorizer tersimpan
-> model tersimpan. Tidak ada pelatihan ulang di aplikasi.

Skor yang ditampilkan adalah keluaran asli tiap model:
- K-Means : jarak Euclidean ke tiap pusat cluster (lebih kecil = lebih dekat)
- AHC     : kemiripan kosinus ke centroid cluster (AHC tidak punya predict; notebook 04 menyimpan centroid)
- NMF     : bobot topik (W) dinormalisasi menjadi proporsi
- LDA     : distribusi topik dokumen (theta)
"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from core import config as C
from core import data as D

if str(C.SRC_DIR) not in sys.path:          # agar modul bersama (preprocessing, features) bisa diimpor
    sys.path.append(str(C.SRC_DIR))


@st.cache_resource(show_spinner="Memuat model & kamus preprocessing…")
def engine() -> dict:
    """Muat sekali per server: cache stemming, semua model, dan PCA untuk proyeksi."""
    from preprocessing import VARIANTS, load_stem_cache, preprocess, step_by_step

    load_stem_cache()
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # InconsistentVersionWarning bila versi scikit-learn sedikit beda
        for name, meta in C.MODEL_META.items():
            p = C.MODELS / meta["file"]
            if p.exists():
                try:
                    models[name] = joblib.load(p)
                except Exception as e:   # mis. gensim belum terpasang
                    models[name] = {"error": f"{type(e).__name__}: {e}"}
        pca_p = C.APP_DATA / "pca_w2v.joblib"
        pca = joblib.load(pca_p) if pca_p.exists() else None
    return {"preprocess": preprocess, "cfg": VARIANTS[C.PREPRO_VARIANT], "steps": step_by_step,
            "models": models, "pca": pca}


def clean(texts):
    e = engine()
    return [e["preprocess"](str(t), e["cfg"]) for t in texts]


def preprocessing_steps(text: str) -> pd.DataFrame:
    steps = engine()["steps"](text)
    return pd.DataFrame([{"Variasi": k.split(" - ")[0], "Tahap": k.split(" - ", 1)[1], "Hasil": v}
                         for k, v in steps.items()])


def model_status(model: str) -> str | None:
    m = engine()["models"].get(model)
    if m is None:
        return "File model tidak ditemukan di folder models/."
    return m.get("error")


def _vectorize(model: str, cleaned: list[str]):
    m = engine()["models"][model]
    return m["vectorizer"].transform(cleaned)


def predict(texts: list[str], model: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Kembalikan (tabel hasil, matriks skor [n_dok x n_cluster])."""
    k = D.final_k(model)
    names = D.cluster_names(model, k)
    cleaned = clean(texts)
    X = _vectorize(model, cleaned)
    m = engine()["models"][model]
    vocab = set(m["vectorizer"].get_feature_names_out())
    n_tok = [len(c.split()) for c in cleaned]
    n_known = [sum(w in vocab for w in c.split()) for c in cleaned]

    if model == "K-Means":
        scores = m["model"].transform(X)                       # jarak
        labels = scores.argmin(1)
    elif model == "AHC":
        scores = np.asarray(X @ m["centroids"].T)               # kosinus (X & centroid ter-normalisasi L2)
        labels = scores.argmax(1)
    else:
        W = m["model"].transform(X)
        s = W.sum(1, keepdims=True)
        scores = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
        labels = scores.argmax(1)

    status = []
    for nt, nk in zip(n_tok, n_known):
        if nk == 0:
            status.append("Tidak dikenali")
        elif nt < C.MIN_TOKENS:
            status.append("Terlalu pendek")
        else:
            status.append("OK")
    lab = [int(l) if s != "Tidak dikenali" else -1 for l, s in zip(labels, status)]
    out = pd.DataFrame({
        "ulasan": texts, "teks_bersih": cleaned, "jumlah_token": n_tok, "token_dikenal": n_known,
        "label": lab, "nama": [names.get(l, "—") if l >= 0 else "—" for l in lab], "status": status,
    })
    return out, scores


@st.cache_resource(show_spinner=False)
def vocabulary(model: str) -> frozenset:
    """Kosakata vectorizer model (kata yang 'dikenal'); dipakai untuk menyaring ulasan seperti notebook 02/04."""
    m = engine()["models"][model]
    return frozenset(m["vectorizer"].get_feature_names_out())


def labels_all(cleaned: list[str]) -> dict:
    """Label dari keempat model untuk teks yang SUDAH dipraproses (satu kali praproses, empat model)."""
    out = {}
    for model in C.MODEL_META:
        m = engine()["models"].get(model)
        if not m or "error" in m:
            continue
        X = m["vectorizer"].transform(cleaned)
        if model == "K-Means":
            out[model] = m["model"].predict(X)
        elif model == "AHC":
            out[model] = np.asarray(X @ m["centroids"].T).argmax(1)
        else:
            out[model] = m["model"].transform(X).argmax(1)
    return out


def project_pca(texts_clean: list[str]):
    """Koordinat PCA (ruang W2V_TFIDF) untuk menandai ulasan baru di scatter plot."""
    e = engine()
    if e["pca"] is None or "K-Means" not in e["models"] or "error" in e["models"]["K-Means"]:
        return None
    X = e["models"]["K-Means"]["vectorizer"].transform(texts_clean)
    return e["pca"]["pca"].transform(X)


def score_label(model: str) -> str:
    return {"K-Means": "Jarak ke pusat klaster (lebih kecil = lebih dekat)",
            "AHC": "Kemiripan kosinus ke centroid (lebih besar = lebih mirip)",
            "NMF": "Proporsi bobot topik", "LDA": "Probabilitas topik (θ)"}[model]