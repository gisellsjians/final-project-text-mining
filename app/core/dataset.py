"""Dataset aktif untuk Dashboard Overview.

Dashboard Overview baru terisi setelah pengguna memilih data:
- "penelitian": dataset notebook (15.149 ulasan) dengan label yang sudah tersimpan di data/results/.
- "unggahan"  : file CSV/XLSX atau sampel acak dari data mentah, diproses dengan alur yang SAMA dengan notebook:
                praproses V5 -> buang duplikat teks bersih (notebook 01) -> >= 3 token & ada kata di kosakata
                (notebook 02/04) -> label dari keempat model tersimpan (tanpa pelatihan ulang).
Hasil uji: data mentah 26.261 baris -> 15.149 ulasan, label K-Means identik dengan label_model.csv.
"""
import uuid

import numpy as np
import pandas as pd
import streamlit as st

from core import config as C
from core import data as D
from core import predictor as P

SESSION_KEY = "dataset"
SENTIMENT_OF = {1: "negatif", 2: "negatif", 3: "netral", 4: "positif", 5: "positif"}   # sama dengan notebook 01
MAX_PROJECTION = 4000


def get() -> dict | None:
    return st.session_state.get(SESSION_KEY)


def clear():
    st.session_state.pop(SESSION_KEY, None)
    st.session_state.pop("result", None)
    _reset_filters(None)


def load_research():
    """Pakai dataset notebook beserta label tersimpan (instan, semua skenario K tersedia)."""
    df = D.reviews()
    st.session_state[SESSION_KEY] = {
        "kind": "penelitian", "name": "Dataset penelitian (notebook 01–05)", "df": df, "token": "penelitian",
        "funnel": {"diunggah": D.raw_count(), "dianalisis": len(df)}, "has_rating": True, "has_date": True,
    }
    st.session_state["_ds_fresh"] = True
    st.session_state["_pending_src"] = "Ulasan Teks"
    _reset_filters(df)


def _reset_filters(df: pd.DataFrame | None):
    """Widget filter mungkin sudah tampil di run ini, jadi nilai baru dititipkan dan diterapkan oleh
    control_panel.init_state() di awal run berikutnya (sebelum widget dibuat). Pemanggil lalu st.rerun()."""
    ss = st.session_state
    ss["_pending_dates"] = date_bounds(df)
    ss["_pending_ratings"] = [1, 2, 3, 4, 5]


def date_bounds(df: pd.DataFrame | None = None):
    """Rentang tanggal dataset aktif; jatuh ke rentang data penelitian bila tidak ada kolom tanggal."""
    if df is not None and "at" in df and df["at"].notna().any():
        return df["at"].min().date(), df["at"].max().date()
    return D.date_bounds()


def build(texts: list[str], name: str, ratings=None, dates=None, n_uploaded: int | None = None,
          notebook_filter: bool = True) -> dict:
    """Jalankan alur notebook pada teks mentah lalu label dengan keempat model."""
    texts = [str(t) for t in texts]
    cleaned = P.clean(texts)
    vocab = P.vocabulary("K-Means")
    n_tok = np.array([len(c.split()) for c in cleaned])
    n_known = np.array([sum(w in vocab for w in c.split()) for c in cleaned])

    base = pd.DataFrame({"doc_id": np.arange(len(texts)), "content": texts, "text_clean": cleaned, "n_tokens": n_tok})
    if ratings is not None:
        base["score"] = pd.to_numeric(pd.Series(list(ratings)), errors="coerce").round().astype("Int64")
        base["sentiment"] = base["score"].map(lambda s: SENTIMENT_OF.get(int(s)) if pd.notna(s) else None)
    if dates is not None:
        base["at"] = pd.to_datetime(pd.Series(list(dates)), errors="coerce")
        base["bulan"] = base["at"].dt.to_period("M").dt.to_timestamp()

    short = n_tok < C.MIN_TOKENS
    dup = base["text_clean"].duplicated(keep="first").values & ~short
    unknown = (n_known == 0) & ~short & ~dup
    keep = ~(short | dup | unknown) if notebook_filter else (n_known > 0)
    n_up = n_uploaded if n_uploaded is not None else len(texts)
    funnel = {"diunggah": n_up, "kosong": n_up - len(texts), "pendek": int(short.sum()) if notebook_filter else 0,
              "duplikat": int(dup.sum()) if notebook_filter else 0,
              "tidak_dikenal": int(unknown.sum()) if notebook_filter else int((n_known == 0).sum()),
              "dianalisis": int(keep.sum())}

    df = base[keep].reset_index(drop=True)
    if len(df):
        for model, labels in P.labels_all(df["text_clean"].tolist()).items():
            df[f"label_{model}"] = labels
        # koordinat PCA (ruang W2V_TFIDF, sama dengan proyeksi dataset penelitian) untuk sebagian ulasan
        idx = np.arange(len(df))
        if len(idx) > MAX_PROJECTION:
            idx = np.sort(np.random.RandomState(42).choice(idx, MAX_PROJECTION, replace=False))
        xy = P.project_pca(df["text_clean"].iloc[idx].tolist())
        df["pca_x"], df["pca_y"] = np.nan, np.nan
        if xy is not None:
            df.loc[idx, "pca_x"], df.loc[idx, "pca_y"] = xy[:, 0], xy[:, 1]

    ds = {"kind": "unggahan", "name": name, "df": df, "funnel": funnel, "token": uuid.uuid4().hex,
          "has_rating": "score" in df and df["score"].notna().any(),
          "has_date": "at" in df and df["at"].notna().any(), "notebook_filter": notebook_filter}
    st.session_state[SESSION_KEY] = ds
    st.session_state["_ds_fresh"] = True
    st.session_state["_pending_src"] = "Ulasan Teks"
    _reset_filters(df)
    return ds


def k_options(model: str) -> list[int]:
    """Skenario variasi K hanya ada untuk dataset penelitian; data unggahan memakai K model final."""
    ds = get()
    if ds and ds["kind"] == "penelitian":
        return D.k_options(model)
    return [D.final_k(model)]

def active_df() -> pd.DataFrame:
    """DataFrame dataset aktif; bila belum ada, data penelitian (dipakai fitur yang tidak butuh dataset, mis. prediksi 1 ulasan)."""
    ds = get()
    return ds["df"] if ds else D.reviews()