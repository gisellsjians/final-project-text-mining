"""Evaluasi & Skenario: alur pipeline + seluruh skenario pengujian kelompok dalam satu tempat (untuk presentasi)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts, header
from components.ui import card, card_header, esc, fmt_int, fmt_num, html, html_table, note
from core import config as C
from core import data as D
from core import dataset as DS
from views import common

MODEL_COLORS = {"K-Means": C.COLORS["blue"], "AHC": C.COLORS["orange"], "NMF": C.COLORS["purple"], "LDA": C.COLORS["teal"]}


def pipeline():
    cfg = D.best_config()
    rank = D.read_result("perbandingan_algoritma").sort_values("rata_rata_peringkat")
    best = rank.iloc[0]["model"] if len(rank) else "—"
    steps = [
        ("01", "Data mentah", fmt_int(D.raw_count()), "ulasan Play Store Jun 2023 – Mei 2024"),
        ("02", "Praproses V5", fmt_int(D.final_count()), "cleaning, slang, stopword, stemming; bebas duplikat"),
        ("03", "Data model", fmt_int(len(D.reviews())), f"≥ {cfg.get('MIN_TOKENS', 3)} token & ada di kosakata"),
        ("04", "Representasi", "W2V_TFIDF", "clustering; NMF = TF-IDF, LDA = BoW"),
        ("05", "Pemodelan", "4 model", "K-Means, AHC, NMF, LDA + tuning"),
        ("06", "Model terbaik", f"{best}", f"K = {D.final_k(best)} · peringkat NPMI, diversitas, stabilitas"),
    ]
    html('<div class="pipeline">' + "".join(
        f'<div class="pl-step{" best" if i == len(steps) - 1 else ""}"><div class="pl-n">LANGKAH {n}</div>'
        f'<div class="pl-t">{t}</div><div class="pl-v">{v}</div><div class="pl-d">{d}</div></div>'
        for i, (n, t, v, d) in enumerate(steps)) + "</div>")


def tab_comparison():
    p = D.read_result("perbandingan_algoritma").sort_values("rata_rata_peringkat")
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        charts.show(charts.grouped_bars(p, "model", [("NPMI", "NPMI"), ("diversitas", "Diversitas"),
                                                     ("stabilitas_subsampel", "Stabilitas subsampel")],
                                        [C.COLORS["teal"], C.COLORS["royal"], C.COLORS["orange"]], height=330), key="cmp_bars")
    with c2:
        rows = [{"m": f"<b>{r['model']}</b>", "k": str(int(r["n_topik"])), "npmi": fmt_num(r["NPMI"]), "_npmi_raw": r["NPMI"],
                 "div": fmt_num(r["diversitas"]), "_div_raw": r["diversitas"], "st": fmt_num(r["stabilitas_subsampel"]),
                 "_st_raw": r["stabilitas_subsampel"], "big": f"{fmt_num(r['cluster_terbesar_%'], 1)}%",
                 "rk": fmt_num(r["rata_rata_peringkat"], 2), "_rk_raw": r["rata_rata_peringkat"]} for r in p.to_dict("records")]
        html(html_table(rows, [("m", "Model"), ("npmi", "NPMI"), ("div", "Divers."), ("st", "Stabil."), ("rk", "Peringkat")],
                        highlight={"npmi": p["NPMI"].max(), "div": p["diversitas"].max(),
                                   "st": p["stabilitas_subsampel"].max(), "rk": p["rata_rata_peringkat"].min()},
                        align={c: "right" for c in ("k", "npmi", "div", "st", "big", "rk")}))
        note("Peringkat = rata-rata urutan tiga metrik inti (1 = terbaik). Selisih NPMI K-Means, AHC, dan NMF "
             "kurang dari 0,02, sehingga stabilitas dan kemudahan tafsir ikut menentukan.")
    with st.expander("Konfigurasi terpilih (konfigurasi_terbaik.json)"):
        st.dataframe(p[["model", "konfigurasi", "n_topik", "cluster_terbesar_%", "waktu_fit_s", "silhouette", "perplexity_uji"]], hide_index=True, width="stretch")


def tab_sentiment():
    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        model = st.segmented_control("Model", list(MODEL_COLORS), key="ev_sent_model", required=True, default="K-Means")
        k = D.final_k(model)
        ds = DS.get()
        use_active = ds is not None and ds["has_rating"]
        s = D.cluster_summary(ds["df"] if use_active else D.reviews(), model, k)
        if ds is not None and not use_active:
            note("Dataset aktif tidak punya kolom rating; matriks ini memakai dataset penelitian.", "info")
        mat = s.set_index(s.apply(lambda r: f"{r.cluster} · {r.nama[:30]}", axis=1))[["neg", "net", "pos"]]
        mat.columns = ["Negatif", "Netral", "Positif"]
        charts.show(charts.heatmap(mat, colorscale=[[0, "#F7FAFE"], [.5, "#9CC9EE"], [1, "#0B315B"]], fmt=".0f",
                                   suffix="%", height=max(280, 40 * len(mat) + 60), zmin=0, zmax=100), key="ev_sent_hm")
        st.caption("Matriks kontingensi klaster × sentimen (persen per baris). Ini padanan confusion matrix untuk "
                   "model tanpa label: label sentimen dari rating dipakai hanya untuk menafsirkan klaster.")
    with c2:
        dg = D.read_result("evaluasi_diagnostik_sentimen")
        if len(dg):
            rows = [{"m": f"<b>{r['model']}</b>", "n": str(int(r["n_cluster"])), "ari": fmt_num(r["ARI vs sentimen"]),
                     "nmi": fmt_num(r["NMI vs sentimen"]), "pur": fmt_num(r["purity"])} for r in dg.to_dict("records")]
            html('<div class="mini-label">Diagnostik terhadap sentimen</div>' +
                 html_table(rows, [("m", "Model"), ("n", "K"), ("ari", "ARI"), ("nmi", "NMI"), ("pur", "Purity")],
                            align={c: "right" for c in ("n", "ari", "nmi", "pur")}))
        note("ARI dan NMI terhadap sentimen rendah (≈ 0,05–0,15): klaster <b>tidak</b> sekadar memisahkan ulasan "
             "positif dan negatif. Hampir semua klaster keluhan 70–87% negatif, sedangkan klaster pujian dominan positif.")


def tab_agreement():
    a = D.read_result("evaluasi_kesepakatan_model")
    if a.empty:
        return
    a.columns = ["ukuran", "model"] + list(a.columns[2:])
    c1, c2 = st.columns(2, gap="large")
    for col, metric in zip((c1, c2), ("NMI", "ARI")):
        with col:
            m = a[a["ukuran"] == metric].set_index("model").drop(columns="ukuran").astype(float)
            html(f'<div class="mini-label">{metric} antar-model</div>')
            charts.show(charts.heatmap(m, fmt=".2f", height=300, zmin=0, zmax=1), key=f"agree_{metric}")
    note("Nilai 1 = pengelompokan identik. K-Means paling sejalan dengan NMF (NMI 0,43), artinya tema yang sama "
         "muncul dari dua pendekatan berbeda (clustering vs topic modeling).")


def tab_representation():
    r = D.read_result("representasi_perbandingan_K8")
    if r.empty:
        return
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        charts.show(charts.grouped_bars(r, "representasi", [("silhouette", "Silhouette"), ("NPMI", "NPMI"),
                                                            ("stabilitas_ARI", "Stabilitas"), ("CI", "Clustering Index")],
                                        [C.COLORS["purple"], C.COLORS["teal"], C.COLORS["orange"], C.COLORS["royal"]], height=330),
                    key="rep_bars")
    with c2:
        rows = [{"r": f"<b>{x['representasi']}</b>", "big": f"{fmt_num(x['cluster_terbesar_%'], 1)}%",
                 "_big_raw": x["cluster_terbesar_%"], "pur": fmt_num(x["purity_sentimen"]), "st": fmt_num(x["stabilitas_ARI"]),
                 "_st_raw": x["stabilitas_ARI"]} for x in r.to_dict("records")]
        html('<div class="mini-label">Uji K-Means K = 8 (notebook 02, Lampiran A)</div>' +
             html_table(rows, [("r", "Representasi"), ("st", "Stabilitas"), ("big", "Klaster terbesar"), ("pur", "Purity")],
                        highlight={"st": r["stabilitas_ARI"].max(), "big": r["cluster_terbesar_%"].min()},
                        align={"st": "right", "big": "right", "pur": "right"}))
        note("W2V_TFIDF menghasilkan klaster paling seimbang dan stabil, sehingga dipakai untuk K-Means dan AHC.")


def tab_preprocessing():
    v = D.read_result("variasi_preprocessing_silhouette", header=[0, 1], index_col=0)
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        if len(v):
            v = v.dropna(how="all")
            v.index.name = "variasi"
            fig = go.Figure()
            for kk, col in (("5", C.COLORS["sky"]), ("8", C.COLORS["blue"])):
                fig.add_trace(go.Scatter(x=v.index, y=v[("silhouette_rata2", kk)].astype(float), mode="lines+markers",
                                         name=f"K = {kk}", line=dict(color=col, width=2.4),
                                         marker=dict(size=8, color="white", line=dict(color=col, width=2))))
            fig.add_trace(go.Bar(x=v.index, y=v[("fitur", "5")].astype(float), name="Jumlah fitur", yaxis="y2",
                                 marker=dict(color="rgba(121,188,235,.22)", cornerradius=4)))
            charts.style(fig, 330, legend_bottom=True, margin=dict(l=8, r=8, t=30, b=8))
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="fitur"),
                              title=dict(text="<b>Silhouette rata-rata per variasi praproses</b>", x=0, font=dict(size=13)))
            fig.update_yaxes(title_text="silhouette", selector=dict(anchor="x"))
            charts.show(fig, key="prep_fig")
    with c2:
        steps = ["V0 lowercase (baseline)", "V1 + cleaning", "V2 + normalisasi slang", "V3 + stopword (negasi dipertahankan)",
                 "V4 + stemming Sastrawi", "V5 + stopword domain ← dipakai", "V6 V5 + emoji polaritas", "V7 V5 + gabung negasi"]
        html('<div class="mini-label">Variasi tahapan praproses</div><div class="legend-list">' +
             "".join(f'<div class="lg-row"><span class="dot" style="background:{C.COLORS["blue"] if "←" in s else "#C9D8EA"}"></span>'
                     f'<span class="lg-name">{esc(s)}</span></div>' for s in steps) + "</div>")
        note("Tiap tahap memangkas jumlah fitur; V5 dipilih sebagai default dan V7 sebagai pembanding (README).")
    e = D.read_result("eda_rating_per_panjang")
    if len(e):
        fig = go.Figure()
        for col, c in (("Rating 1-2 (%)", C.SENTIMENT_COLORS["negatif"]), ("Rating 3 (%)", C.SENTIMENT_COLORS["netral"]),
                       ("Rating 4 (%)", "#9CD3B8"), ("Rating 5 (%)", C.SENTIMENT_COLORS["positif"])):
            fig.add_trace(go.Bar(x=e["n_kata_raw"], y=e[col], name=col.replace(" (%)", ""), marker=dict(color=c)))
        fig.update_layout(barmode="stack", title=dict(text="<b>Rating menurut panjang ulasan</b> <span style='font-size:11px;color:#75869A'>(ulasan pendek didominasi bintang 5)</span>",
                                                      x=0, font=dict(size=13)))
        charts.style(fig, 300, legend_bottom=True, margin=dict(l=8, r=8, t=34, b=8))
        fig.update_yaxes(ticksuffix="%")
        charts.show(fig, key="eda_fig")


def tab_tuning():
    files = {"K-Means": "tuning_kmeans", "AHC": "tuning_ahc", "NMF": "tuning_nmf", "LDA": "tuning_lda"}
    m = st.segmented_control("Algoritma", list(files), key="ev_tune", required=True, default="K-Means")
    t = D.read_result(files[m])
    if t.empty:
        return
    best = t["rata_rata_peringkat"].idxmin()
    st.dataframe(t.style.apply(lambda r: ["background-color:#EAF4FF;font-weight:700" if r.name == best else "" for _ in r], axis=1)
                 .format(precision=4), hide_index=True, width="stretch")
    msg = {"K-Means": "n_init paling berpengaruh: n_init=20 menaikkan stabilitas dari ±0,68 menjadi 0,965, kualitas topik sama.",
           "AHC": "Hanya linkage ward yang layak; average dan single menumpuk hampir semua ulasan di satu klaster.",
           "NMF": "beta_loss frobenius jauh lebih stabil; regularisasi alpha_W membuat model kolaps.",
           "LDA": "doc_topic_prior (α) 0,5 lebih stabil, lebih beragam, dan perplexity lebih rendah; NPMI hampir datar."}[m]
    note(f"Baris biru = konfigurasi terpilih. {msg} (ringkasan notebook 04)")


def tab_stability():
    a = D.read_result("ari_subsampel")
    a = a[a["kelompok"] == "Model akhir"]
    if a.empty:
        return
    fig = go.Figure()
    for m, col in MODEL_COLORS.items():
        sub = a[a["konfigurasi"] == m]
        fig.add_trace(go.Box(y=sub["ARI"], name=m, marker=dict(color=col), line=dict(color=col), boxpoints="all",
                             jitter=.35, pointpos=0, fillcolor=D.hex_alpha(col, .15)))
    charts.style(fig, 330, margin=dict(l=8, r=8, t=30, b=8))
    fig.update_layout(showlegend=False, title=dict(text="<b>ARI 10 pasangan subsampel 80% — model akhir</b>", x=0, font=dict(size=13)))
    fig.update_yaxes(range=[0, 1.03], title="ARI")
    charts.show(fig, key="stab_box")
    note("Kotak sempit dan tinggi = hasil pengelompokan tetap sama walaupun datanya diganti sebagian. K-Means dan NMF "
         "paling stabil; AHC dan LDA lebih bergantung pada subsampel.")


def render():
    header.render("Evaluasi Model &", "Skenario Pengujian",
                  "Ringkasan seluruh skenario: praproses, representasi teks, tuning, variasi K, dan perbandingan algoritma.",
                  eyebrow="EVALUASI & SKENARIO", crumb="Evaluasi & Skenario", compact=True)
    if not common.require_dataset("ev", "Evaluasi model dan skenario pengujian"):
        return
    pipeline()
    st.write("")
    with card("ev_tabs"):
        tabs = st.tabs(["Perbandingan Algoritma", "Klaster × Sentimen", "Kesepakatan Model", "Stabilitas",
                        "Representasi Teks", "Praproses", "Tuning Parameter"])
        fns = [tab_comparison, tab_sentiment, tab_agreement, tab_stability, tab_representation, tab_preprocessing, tab_tuning]
        for t, fn in zip(tabs, fns):
            with t:
                fn()
    note("Skenario variasi jumlah cluster/topik ditampilkan lengkap di halaman <b>Clustering Analysis</b> dan "
         "<b>Topic Modeling Analysis</b>.")