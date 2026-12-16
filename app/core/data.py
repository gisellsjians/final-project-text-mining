"""Pemuat data hasil analisis (semua di-cache).

Aplikasi TIDAK menghitung ulang analisis: semua angka dibaca dari keluaran notebook di
data/results/. Bila notebook dijalankan ulang, dashboard otomatis memakai hasil terbaru
(cukup tekan "Clear cache" / restart Streamlit).
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

from core import config as C


# ------------------------------------------------------------------ util
@st.cache_data(show_spinner=False)
def read_result(name: str, **kw) -> pd.DataFrame:
    """Baca data/results/<name>.csv; kembalikan DataFrame kosong bila file tidak ada."""
    p = C.RESULTS / f"{name}.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, **kw)


@st.cache_data(show_spinner=False)
def best_config() -> dict:
    p = C.RESULTS / "konfigurasi_terbaik.json"
    return json.loads(p.read_text()) if p.exists() else {}


def final_k(model: str) -> int:
    cfg = best_config()
    return int(cfg.get("K", {}).get(model) or cfg.get("N_TOPICS", {}).get(model) or 0)


@st.cache_data(show_spinner=False)
def raw_count() -> int:
    if not C.DATA_RAW.exists():
        return 0
    with open(C.DATA_RAW, encoding="utf-8", errors="ignore") as f:
        return int(pd.read_csv(f, usecols=[0]).shape[0])


@st.cache_data(show_spinner=False)
def final_count() -> int:
    return int(pd.read_csv(C.DATA_FINAL, usecols=["doc_id"]).shape[0]) if C.DATA_FINAL.exists() else 0


# ------------------------------------------------------------------ ulasan + label
@st.cache_data(show_spinner="Memuat ulasan…")
def reviews() -> pd.DataFrame:
    """Ulasan yang dianalisis (V5, n_tokens >= 3) + label final tiap model + label variasi K."""
    d = pd.read_csv(C.DATA_FINAL)
    lab = read_result("label_model")
    d = d.merge(lab, on="doc_id", how="inner")
    for extra in ("variasi_cluster_label", "variasi_topik_label"):
        v = read_result(extra)
        if not v.empty:
            v = v.rename(columns={c: f"var|{c}" for c in v.columns if c != "doc_id"})
            d = d.merge(v, on="doc_id", how="left")
    d["at"] = pd.to_datetime(d["at"])
    d["bulan"] = d["at"].dt.to_period("M").dt.to_timestamp()
    return d


def label_column(model: str, k: int) -> str:
    """Nama kolom label: model final -> label_<model>, variasi K lain -> var|<model>|K=<k>."""
    if k == final_k(model):
        return f"label_{model}"
    return f"var|{model}|K={k}"


def k_options(model: str) -> list[int]:
    cols = [c for c in reviews().columns if c.startswith(f"var|{model}|K=")]
    ks = sorted({int(c.split("K=")[1]) for c in cols} | {final_k(model)})
    return [k for k in ks if k > 0]


def filter_reviews(df: pd.DataFrame, date_range=None, ratings=None) -> pd.DataFrame:
    out = df
    if date_range and len(date_range) == 2 and all(date_range) and "at" in out and out["at"].notna().any():
        a, b = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        out = out[(out["at"] >= a) & (out["at"] < b)]
    if ratings and "score" in out and out["score"].notna().any():
        out = out[out["score"].isin(ratings)]
    return out


# ------------------------------------------------------------------ nama & kata teratas
@st.cache_data(show_spinner=False)
def cluster_names(model: str, k: int) -> dict:
    """Nama cluster dari notebook 05 untuk model final; K lain diberi nama generik."""
    if k == final_k(model):
        n = read_result("evaluasi_nama_cluster")
        if not n.empty:
            sub = n[n["model"] == model]
            if len(sub):
                return {int(r.cluster): r.nama for r in sub.itertuples()}
    unit = C.MODEL_META.get(model, {}).get("unit", "Klaster")
    return {i: f"{unit} {i}" for i in range(k)}


@st.cache_data(show_spinner=False)
def top_words(model: str, k: int) -> pd.DataFrame:
    """Kolom: cluster, n_dokumen, npmi, kata (list)."""
    if k == final_k(model):
        t = read_result("kata_teratas")
        t = t[t["model"] == model]
    else:
        src = "variasi_cluster_kata_teratas" if model in ("K-Means", "AHC") else "variasi_topik_kata_teratas"
        t = read_result(src)
        t = t[(t["model"] == model) & (t["K"] == k)]
    t = t[["cluster", "n_dokumen", "npmi", "kata_teratas"]].copy()
    t["kata"] = t["kata_teratas"].str.split(", ")
    return t.reset_index(drop=True)


# ------------------------------------------------------------------ warna konsisten
def color_map(model: str, k: int) -> dict:
    names = cluster_names(model, k)
    used, out, fb = {}, {}, 0
    for c in sorted(names):
        nm = names[c].lower()
        col = next((v for key, v in C.THEME_COLORS if key in nm), None) if k == final_k(model) else None
        if col is None:
            col = C.FALLBACK_PALETTE[fb % len(C.FALLBACK_PALETTE)]
            fb += 1
        if col in used:                      # tema sama muncul dua kali (mis. LDA): pakai versi lebih muda
            used[col] += 1
            col = _tint(col, 0.32 * used[col])
        else:
            used[col] = 0
        out[c] = col
    return out


def _tint(hex_color: str, amt: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    amt = min(amt, 0.7)
    r, g, b = (int(v + (255 - v) * amt) for v in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_alpha(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


# ------------------------------------------------------------------ profil cluster dinamis
def cluster_summary(df: pd.DataFrame, model: str, k: int) -> pd.DataFrame:
    """Ringkasan per cluster pada data TERFILTER: n, %, % sentimen, rating rata-rata, NPMI, kata."""
    col = label_column(model, k)
    names = cluster_names(model, k)
    tw = top_words(model, k).set_index("cluster")
    if col not in df or df.empty:
        return pd.DataFrame()
    g = df.dropna(subset=[col]).copy()
    g[col] = g[col].astype(int)
    total = len(g)
    rows = []
    for c, sub in g.groupby(col):
        has_sent = "sentiment" in sub and sub["sentiment"].notna().any()
        sent = sub["sentiment"].value_counts(normalize=True) if has_sent else {}
        pct = (lambda key: 100 * sent.get(key, 0)) if has_sent else (lambda key: np.nan)
        rows.append({
            "cluster": int(c), "nama": names.get(int(c), f"{c}"), "n": len(sub),
            "pct": 100 * len(sub) / total if total else 0,
            "neg": pct("negatif"), "net": pct("netral"), "pos": pct("positif"),
            "rating": float(sub["score"].astype(float).mean()) if "score" in sub and sub["score"].notna().any() else np.nan,
            "npmi": float(tw.loc[c, "npmi"]) if c in tw.index else np.nan,
            "kata": tw.loc[c, "kata"] if c in tw.index else [],
        })
    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


# ------------------------------------------------------------------ metrik model
def model_metrics(model: str, k: int) -> dict:
    """Metrik dari tabel variasi (notebook 03) atau perbandingan algoritma (notebook 04, model final)."""
    if k == final_k(model):
        p = read_result("perbandingan_algoritma")
        r = p[p["model"] == model]
        if len(r):
            return r.iloc[0].to_dict()
    src = "variasi_cluster" if model in ("K-Means", "AHC") else "variasi_topik"
    v = read_result(src)
    r = v[(v["model"] == model) & (v["K"] == k)]
    return r.iloc[0].to_dict() if len(r) else {}


@st.cache_data(show_spinner=False)
def projection() -> pd.DataFrame:
    p = C.APP_DATA / "proyeksi_2d.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def date_bounds():
    d = reviews()
    return d["at"].min().date(), d["at"].max().date()


def figure_path(name: str):
    p = C.FIGURES / name
    return p if p.exists() else None