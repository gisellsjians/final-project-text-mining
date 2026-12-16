"""Topic Modeling Analysis: NMF & LDA — distribusi topik, bobot kata, tren bulanan, campuran topik, tema lintas model."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts, header, kpi
from components.control_panel import get_state
from components.ui import card, card_header, fmt_int, fmt_num, note, section_title
from core import config as C
from core import data as D
from core import dataset as DS
from core import predictor as P
from views import common
from views.clustering import profile_cards, toolbar, variation_section


@st.cache_data(show_spinner=False)
def native_top_words(model: str, n: int = 12) -> dict:
    """Kata teratas menurut bobot model sendiri (components_), hanya untuk model final."""
    m = P.engine()["models"].get(model)
    if not m or "error" in m:
        return {}
    vocab = np.asarray(m["vectorizer"].get_feature_names_out())
    comp = m["model"].components_
    comp = comp / comp.sum(1, keepdims=True)
    return {i: (vocab[np.argsort(-row)[:n]].tolist(), np.sort(row)[::-1][:n].tolist()) for i, row in enumerate(comp)}


def word_weight_chart(words, weights, color):
    fig = go.Figure(go.Bar(x=weights[::-1], y=words[::-1], orientation="h",
                           marker=dict(color=color, cornerradius=4), hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    charts.style(fig, 30 * len(words) + 20, margin=dict(l=8, r=8, t=4, b=4))
    fig.update_xaxes(showticklabels=False, showgrid=False)
    return fig


def doc_topic_matrix(model: str) -> np.ndarray | None:
    """Proporsi topik per ulasan: file notebook untuk dataset penelitian, hitung dari model untuk data unggahan."""
    ds = DS.get()
    if ds is None:
        return None
    if ds["kind"] == "penelitian":
        dt = D.read_result(f"doc_topic_{model.lower()}")
        W = dt.drop(columns=["doc_id"]).values if len(dt) else None
    else:
        key = f"_W_{model}"
        if key not in ds:
            m = P.engine()["models"][model]
            ds[key] = m["model"].transform(m["vectorizer"].transform(ds["df"]["text_clean"].tolist()))
        W = ds[key]
    if W is None:
        return None
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W, dtype=float), where=s > 0)


def mixing_chart(model: str, k: int, colors: dict, names: dict):
    W = doc_topic_matrix(model)
    if W is None:
        return None
    avg = W.mean(0) * 100
    dom = np.bincount(W.argmax(1), minlength=W.shape[1]) / len(W) * 100
    purity = np.sort(W, 1)[:, -1]
    lab = [f"Topik {i}" for i in range(W.shape[1])]
    hov = [names.get(i, str(i)) for i in range(W.shape[1])]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=lab, y=dom, name="% ulasan dengan topik ini dominan", customdata=hov,
                         marker=dict(color=[colors[i] for i in range(W.shape[1])], cornerradius=4),
                         hovertemplate="%{x} · %{customdata}<br>dominan pada %{y:.1f}% ulasan<extra></extra>"))
    fig.add_trace(go.Scatter(x=lab, y=avg, name="Rata-rata proporsi topik", mode="markers+lines",
                             line=dict(color=C.COLORS["navy"], width=1.6, dash="dot"),
                             marker=dict(size=8, color="white", line=dict(color=C.COLORS["navy"], width=2)),
                             customdata=hov, hovertemplate="%{x} · %{customdata}<br>rata-rata proporsi %{y:.1f}%<extra></extra>"))
    charts.style(fig, 320, legend_bottom=True)
    fig.update_yaxes(ticksuffix="%")
    return fig, float(np.median(purity))


def render():
    header.render("Pemodelan Topik", "NMF & LDA",
                  "Topik apa yang paling sering dibicarakan pengguna, dan bagaimana porsinya berubah dari bulan ke bulan.",
                  eyebrow="TOPIC MODELING ANALYSIS", crumb="Topic Modeling Analysis", compact=True)
    if not common.require_dataset("tm", "Distribusi topik, bobot kata, tren bulanan, dan campuran topik"):
        return
    state = get_state()
    model, k = toolbar(C.MODELS_BY_TYPE["Topic Modeling"], "tm", state)
    unit = C.MODEL_META[model]["unit"]
    names, colors = D.cluster_names(model, k), D.color_map(model, k)
    df = D.filter_reviews(DS.active_df(), state["dates"], state["ratings"])
    summ = D.cluster_summary(df, model, k)
    met = D.model_metrics(model, k)
    is_final = k == D.final_k(model)

    perp = met.get("perplexity_uji")
    kpi.render([
        {"icon": "layers", "label": "Jumlah Topik", "value": str(k), "color": C.COLORS["purple"], "decor": "dots",
         "desc": f"{model} · representasi {C.MODEL_META[model]['representasi']}"},
        {"icon": "star", "label": "NPMI (koherensi)", "value": fmt_num(met.get("NPMI")), "color": C.COLORS["teal"],
         "decor": "bars", "desc": "koherensi 10 kata teratas"},
        {"icon": "sparkle", "label": "Diversitas", "value": fmt_num(met.get("diversitas")), "color": C.COLORS["royal"],
         "decor": "wave", "desc": "porsi kata teratas yang unik antar-topik"},
        {"icon": "target", "label": "Stabilitas Subsampel", "value": fmt_num(met.get("stabilitas_subsampel")),
         "color": C.COLORS["orange"], "decor": "ring",
         "desc": f"perplexity uji {fmt_num(perp, 1)}" if perp == perp and perp is not None else "rata-rata ARI antar-subsampel"},
    ])
    if summ.empty:
        note("Tidak ada ulasan pada filter ini.", "warn")
        return

    c1, c2 = st.columns([1, 1], gap="medium")
    with c1:
        with card("tm_dist"):
            card_header("Distribusi Topik", "Topik dominan (argmax) tiap ulasan.", icon="pie", color=C.COLORS["purple"])
            charts.show(charts.hbar_distribution(summ, colors), key="tm_dist_fig")
    with c2:
        with card("tm_words"):
            card_header("Bobot Kata per Topik", "Kata teratas menurut bobot model (components_).", icon="tag",
                        color=C.COLORS["teal"])
            if is_final:
                nt = native_top_words(model)
                t = st.selectbox("Topik", sorted(names), key="tm_word_sel", label_visibility="collapsed",
                                 format_func=lambda i: f"Topik {i} · {names[i]}")
                if t in nt:
                    charts.show(word_weight_chart(nt[t][0], nt[t][1], colors[t]), key="tm_word_fig")
            else:
                note("Bobot kata hanya tersedia untuk model final (model variasi K tidak disimpan). "
                     "Kata teratas acuan tetap ditampilkan pada kartu profil di bawah.")

    section_title("Profil Topik", "Ukuran, rating, koherensi, dan komposisi sentimen tiap topik.", icon="grid")
    profile_cards(summ, model, k)

    with card("tm_trend"):
        h1, h2 = st.columns([2, 1], vertical_alignment="center")
        with h1:
            card_header("Tren Topik Bulanan", "Porsi tiap topik per bulan pada dataset aktif.", icon="trend")
        with h2:
            mode = st.segmented_control("Skala", ["Porsi (%)", "Jumlah"], key="tm_trend_mode", required=True,
                                        default="Porsi (%)", label_visibility="collapsed", width="stretch")
        if "bulan" in df and df["bulan"].notna().any():
            charts.show(charts.monthly_trend(df.dropna(subset=["bulan"]), D.label_column(model, k), names, colors, "Topik",
                                             share=mode == "Porsi (%)"), key="tm_trend_fig")
        else:
            note("Dataset aktif tidak punya kolom tanggal, jadi tren bulanan tidak bisa ditampilkan. "
                 "Pilih kolom tanggal saat mengunggah file.", "warn")

    c1, c2 = st.columns([1.15, 1], gap="medium")
    with c1:
        with card("tm_mix"):
            card_header("Campuran Topik dalam Ulasan",
                        "Batang = porsi ulasan dengan topik dominan; garis = rata-rata proporsi topik.", icon="layers",
                        color=C.COLORS["orange"])
            res = mixing_chart(model, k, colors, names) if is_final else None
            if res:
                fig, med = res
                charts.show(fig, key="tm_mix_fig")
                st.caption(f"Median proporsi topik dominan per ulasan: {fmt_num(med * 100, 1)}%. Makin rendah, makin "
                           f"banyak ulasan yang memuat beberapa topik sekaligus.")
            else:
                note("Distribusi dokumen-topik hanya tersedia untuk model final.")
    with c2:
        with card("tm_theme"):
            card_header("Tema Lintas Model", "% data per tema pada keempat model (notebook 05).", icon="grid",
                        color=C.COLORS["royal"])
            t = D.read_result("evaluasi_tema_lintas_model")
            if len(t):
                mat = t.set_index("tema")[[c for c in t.columns if c.endswith("% data")]]
                mat.columns = [c.replace(" % data", "") for c in mat.columns]
                charts.show(charts.heatmap(mat, fmt=".1f", suffix="%", height=360), key="tm_theme_fig")
                st.caption("Sel kosong = tema tidak muncul sebagai kelompok tersendiri di model itu.")

    common.wordcloud_card(model, k, "tm")
    variation_section("topik")
    note("BERTopic hanya diuji pada skenario variasi jumlah topik sebagai pembanding; kelompok memutuskan tidak "
         "memakainya sebagai model akhir.")