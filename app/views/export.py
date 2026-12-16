"""Export Laporan: unduh tabel ringkasan (CSV) dan laporan ringkas HTML siap cetak."""
import datetime as dt

import pandas as pd
import streamlit as st

from components import header
from components.ui import card, card_header, note
from core import config as C
from core import data as D


def _profile_all() -> pd.DataFrame:
    p = D.read_result("evaluasi_profil_cluster")
    return p if len(p) else pd.DataFrame()


def html_report() -> str:
    cmp_ = D.read_result("perbandingan_algoritma")
    prof = _profile_all()
    km = prof[prof["model"] == "K-Means"].drop(columns=["model", "saran_otomatis"], errors="ignore") if len(prof) else prof
    rep = D.read_result("evaluasi_ulasan_representatif")
    css = ("body{font-family:Segoe UI,Arial,sans-serif;color:#19324D;max-width:960px;margin:32px auto;padding:0 16px}"
           "h1{color:#0B315B;margin-bottom:0}h2{color:#0066B3;border-bottom:2px solid #EAF4FF;padding-bottom:4px;margin-top:28px}"
           "table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th{background:#EAF4FF;text-align:left}"
           "th,td{padding:6px 8px;border-bottom:1px solid #E3ECF6}.muted{color:#75869A;font-size:13px}")
    parts = [f"<html><head><meta charset='utf-8'><title>Laporan BCA Mobile Analytics</title><style>{css}</style></head><body>",
             "<h1>Clustering & Topic Modeling Ulasan BCA Mobile</h1>",
             f"<p class='muted'>Dibuat {dt.datetime.now():%d/%m/%Y %H:%M} · Data: {D.raw_count():,} ulasan mentah, "
             f"{len(D.reviews()):,} ulasan dianalisis (Jun 2023 – Mei 2024)</p>".replace(",", "."),
             "<h2>Perbandingan algoritma</h2>", cmp_.round(4).to_html(index=False, border=0),
             "<h2>Profil klaster K-Means (model terbaik)</h2>", km.to_html(index=False, border=0),
             "<h2>Ulasan representatif</h2>", rep.to_html(index=False, border=0),
             "<p class='muted'>Sumber: keluaran notebook 03–05 di data/results/. Sentimen diturunkan dari rating dan "
             "tidak dipakai saat pemodelan.</p></body></html>"]
    return "".join(parts)


def render():
    header.render("Export", "Laporan", "Unduh ringkasan hasil untuk lampiran laporan atau bahan presentasi.",
                  eyebrow="EXPORT LAPORAN", crumb="Export Laporan", compact=True)
    items = [
        ("Perbandingan algoritma", "perbandingan_algoritma", "Metrik inti dan peringkat keempat model."),
        ("Profil semua klaster/topik", "evaluasi_profil_cluster", "Ukuran, % sentimen, rating, NPMI, kata teratas."),
        ("Kata teratas", "kata_teratas", "10 kata teratas tiap klaster/topik."),
        ("Skenario variasi cluster", "variasi_cluster", "Metrik K-Means & AHC untuk K = 4 … 15."),
        ("Skenario variasi topik", "variasi_topik", "Metrik NMF, LDA, BERTopic untuk K = 4 … 15."),
        ("Tema lintas model", "evaluasi_tema_lintas_model", "% data & % negatif per tema di tiap model."),
    ]
    c1, c2 = st.columns([1.4, 1], gap="medium")
    with c1:
        with card("exp_csv"):
            card_header("Tabel Hasil (CSV)", "Diambil langsung dari data/results/.", icon="file")
            for title, name, desc in items:
                df = D.read_result(name)
                a, b = st.columns([2.2, 1], vertical_alignment="center")
                a.markdown(f"**{title}**  \n<span style='color:{C.COLORS['muted']};font-size:.8rem'>{desc}</span>",
                           unsafe_allow_html=True)
                b.download_button("Unduh CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"{name}.csv",
                                  mime="text/csv", key=f"dl_{name}", disabled=df.empty, width="stretch")
    with c2:
        with card("exp_html"):
            card_header("Laporan Ringkas (HTML)", "Buka di browser lalu Cetak → Simpan sebagai PDF.", icon="download",
                        color=C.COLORS["teal"])
            st.download_button("Unduh laporan HTML", html_report().encode("utf-8"), file_name="laporan_bca_mobile_analytics.html",
                               mime="text/html", key="dl_report", type="primary", width="stretch")
        with card("exp_pred"):
            card_header("Hasil Analisis Terakhir", "Dataset aktif dan prediksi dari kartu Input & Sumber Data.", icon="target", color=C.COLORS["orange"])
            from components.results import dataset_export
            from core import dataset as DS
            ds, res = DS.get(), st.session_state.get("result")
            if ds:
                st.download_button(f"Unduh dataset aktif ({len(ds['df']):,} ulasan)".replace(",", "."),
                                   dataset_export(ds).to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_dataset_bca_mobile.csv", mime="text/csv", key="dl_ds", width="stretch")
            if res and "df" in res:
                st.download_button("Unduh prediksi ulasan tunggal", res["df"].to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_prediksi.csv", mime="text/csv", key="dl_last", width="stretch")
            if not ds and not (res and "df" in res):
                note("Belum ada analisis. Jalankan dari Dashboard Overview terlebih dahulu.")