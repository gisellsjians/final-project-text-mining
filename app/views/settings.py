"""Pengaturan tampilan + status aset/model (berguna untuk mengecek kesiapan sebelum presentasi)."""
import importlib

import pandas as pd
import streamlit as st

from components import header
from components.ui import card, card_header, note
from core import config as C
from core import predictor as P


def render():
    header.render("Pengaturan", "Dashboard", "Sesuaikan tampilan dan periksa kesiapan model sebelum presentasi.",
                  eyebrow="PENGATURAN", crumb="Pengaturan", compact=True)
    c1, c2 = st.columns([1, 1.2], gap="medium")
    with c1:
        with card("set_view"):
            card_header("Tampilan Grafik", "Berlaku untuk semua halaman.", icon="sliders")
            st.slider("Jumlah titik pada scatter plot", 500, 4000, step=500, key="set_sample")
            st.slider("Ukuran titik", 3, 9, key="set_marker")
            st.segmented_control("Proyeksi bawaan", ["PCA", "UMAP"], key="set_proj", required=True)
            st.toggle("Tampilkan tahapan praproses pada hasil input", key="inp_show_steps")
        with card("set_cache"):
            card_header("Data & Cache", "Muat ulang bila notebook dijalankan ulang.", icon="database", color=C.COLORS["teal"])
            if st.button("Bersihkan cache data", type="secondary"):
                st.cache_data.clear()
                st.success("Cache data dibersihkan. Hasil terbaru dari data/results/ akan dimuat.")
            if st.button("Muat ulang model", type="secondary"):
                st.cache_resource.clear()
                st.success("Model akan dimuat ulang pada interaksi berikutnya.")
    with c2:
        with card("set_status"):
            card_header("Status Model & Pustaka", "Semua harus berstatus OK sebelum demo.", icon="shield", color=C.COLORS["green"])
            rows = []
            for m, meta in C.MODEL_META.items():
                err = P.model_status(m)
                rows.append({"Komponen": f"Model {m}", "Berkas": f"models/{meta['file']}", "Status": "OK" if not err else err[:60]})
            for f in ("proyeksi_2d.csv", "pca_w2v.joblib"):
                rows.append({"Komponen": "Proyeksi 2D", "Berkas": f"app/assets/data/{f}",
                             "Status": "OK" if (C.APP_DATA / f).exists() else "Belum ada (jalankan build_projection.py)"})
            for lib in ("gensim", "Sastrawi", "wordcloud", "plotly", "openpyxl"):
                try:
                    mod = importlib.import_module(lib)
                    rows.append({"Komponen": "Pustaka", "Berkas": lib, "Status": f"OK · {getattr(mod, '__version__', '')}"})
                except ImportError:
                    rows.append({"Komponen": "Pustaka", "Berkas": lib, "Status": "Belum terpasang"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            note("Model dilatih dengan scikit-learn 1.9.x. Versi yang sedikit berbeda masih bisa memuat model "
                 "(peringatan versi disembunyikan), tetapi sebaiknya samakan versi untuk hasil yang identik.")
