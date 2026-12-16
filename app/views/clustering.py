"""Clustering Analysis: K-Means & AHC — profil klaster, visualisasi, sentimen, word cloud, skenario variasi K."""
import streamlit as st

from components import charts, header, kpi
from components.control_panel import get_state
from components.ui import card, card_header, chip, esc, fmt_int, fmt_num, html, html_table, note, section_title
from core import config as C
from core import data as D
from core import dataset as DS
from views import common

MODEL_COLORS = {"K-Means": C.COLORS["blue"], "AHC": C.COLORS["orange"]}


def toolbar(models: list[str], key: str, state: dict) -> tuple[str, int]:
    """Pemilih model + K khusus halaman (default mengikuti Control States bila jenisnya cocok)."""
    default = state["model"] if state["model"] in models else models[0]
    with card(f"toolbar_{key}"):
        c1, c2, c3 = st.columns([1.3, 1, 1.6], vertical_alignment="bottom")
        with c1:
            model = st.segmented_control("Metode", models, key=f"{key}_model", required=True, default=default,
                                         width="stretch")
        unit = C.MODEL_META[model]["unit"]
        fk = D.final_k(model)
        opts = DS.k_options(model)
        kkey = f"{key}_k_{model}"
        with c2:
            k = st.selectbox(f"Jumlah {unit}", opts, index=opts.index(fk), key=kkey,
                             format_func=lambda v: f"{v} {unit}" + (" · final" if v == fk else ""))
        with c3:
            ftxt = common.active_filter_text(state)
            html(f'<div class="ctl-foot" style="border:none;padding:0 0 .55rem">Representasi <b>{C.MODEL_META[model]["representasi"]}</b>'
                 f' · {"K final hasil tuning (notebook 04)" if k == fk else "K dari skenario variasi (notebook 03), hiperparameter default"}'
                 f'{" · filter: " + ftxt if ftxt else ""}</div>')
    return model, int(k)


def profile_cards(summary, model, k):
    colors, unit = D.color_map(model, k), C.MODEL_META[model]["unit"]
    cards = []
    for r in summary.itertuples():
        c = colors[r.cluster]
        bar = "" if r.neg != r.neg else (f'<div class="pf-bar" title="Negatif {r.neg:.0f}% · Netral {r.net:.0f}% · Positif {r.pos:.0f}%">'
               f'<i style="width:{r.neg}%;background:{C.SENTIMENT_COLORS["negatif"]}"></i>'
               f'<i style="width:{r.net}%;background:{C.SENTIMENT_COLORS["netral"]}"></i>'
               f'<i style="width:{r.pos}%;background:{C.SENTIMENT_COLORS["positif"]}"></i></div>')
        chips = "".join(chip(w, c) for w in (r.kata[:6] if isinstance(r.kata, list) else []))
        cards.append(f'<div class="pf" style="--c:{c}"><div class="pf-k"><span class="dot" style="background:{c};width:9px;height:9px"></span>{unit} {r.cluster} · {fmt_num(r.pct, 1)}% data</div>'
                     f'<div class="pf-name">{esc(r.nama)}</div><div class="pf-stats">'
                     f'<div><span>Ulasan</span><b>{fmt_int(r.n)}</b></div>'
                     f'<div><span>Rating</span><b>{fmt_num(r.rating, 2)}</b></div>'
                     f'<div><span>NPMI</span><b>{fmt_num(r.npmi, 2)}</b></div></div>{bar}'
                     f'<div class="chips">{chips}</div></div>')
    html(f'<div class="profile-grid">{"".join(cards)}</div>')


def variation_section(kind: str):
    """kind = 'cluster' (K-Means, AHC) atau 'topik' (NMF, LDA, BERTopic)."""
    if kind == "cluster":
        v, stab, best = D.read_result("variasi_cluster"), D.read_result("variasi_cluster_stabilitas_ARI"), D.read_result("variasi_cluster_terbaik")
        mcol = MODEL_COLORS
        metrics = [("NPMI", "NPMI (koherensi)", False), ("diversitas", "Diversitas kata teratas", False),
                   ("stabilitas_subsampel", "Stabilitas subsampel (ARI)", False), ("silhouette", "Silhouette", False)]
    else:
        v, stab, best = D.read_result("variasi_topik"), D.read_result("variasi_topik_stabilitas_ARI"), D.read_result("variasi_topik_terbaik")
        mcol = {"NMF": C.COLORS["purple"], "LDA": C.COLORS["teal"], "BERTopic": C.COLORS["gray"]}
        metrics = [("NPMI", "NPMI (koherensi)", False), ("diversitas", "Diversitas kata teratas", False),
                   ("stabilitas_subsampel", "Stabilitas subsampel (ARI)", False), ("perplexity_uji", "Perplexity uji (LDA)", True)]
    if v.empty:
        note("Hasil skenario variasi belum tersedia.", "warn")
        return
    bk = {r.model: int(r.K_terbaik) for r in best.itertuples()} if len(best) else {}
    section_title(f"Skenario Variasi Jumlah {'Cluster' if kind == 'cluster' else 'Topik'}",
                  "K ∈ {4, 6, 8, 10, 12, 15} · hiperparameter default library · titik besar = K terbaik (notebook 03)",
                  icon="trend")
    with card(f"var_{kind}"):
        cols = st.columns(2, gap="large")
        for i, (m, title, lower) in enumerate(metrics):
            with cols[i % 2]:
                charts.show(charts.metric_vs_k(v, m, title, mcol, best=bk, lower_better=lower), key=f"var_{kind}_{m}")
        c1, c2 = st.columns([1.35, 1], gap="large")
        with c1:
            if len(stab):
                charts.show(charts.ari_range(stab, mcol), key=f"var_{kind}_ari")
        with c2:
            html('<div class="mini-label" style="margin-top:.4rem">K terbaik per model</div>')
            if len(best):
                rows = [{"m": r.model, "k": str(int(r.K_terbaik)), "r": fmt_num(r.peringkat, 2),
                         "k2": str(int(r.K_terbaik_tanpa_diversitas))} for r in best.itertuples()]
                html(html_table(rows, [("m", "Model"), ("k", "K terbaik"), ("r", "Rata-rata peringkat"),
                                       ("k2", "Tanpa diversitas")], align={"k": "center", "r": "right", "k2": "center"}))
            note("Peringkat = rata-rata urutan pada tiga metrik inti (NPMI, diversitas, stabilitas) di dalam tiap "
                 "model. Diversitas cenderung turun otomatis saat K naik, jadi kolom <b>Tanpa diversitas</b> menguji "
                 "kepekaan pilihan K.")
        with st.expander("Tabel lengkap skenario variasi"):
            st.dataframe(v.drop(columns=[c for c in ("outlier_awal_%",) if c in v and v[c].fillna(0).eq(0).all()]),
                         hide_index=True, width="stretch")


def render():
    header.render("Pengelompokan Ulasan", "K-Means & AHC",
                  "Profil setiap klaster: ukuran, kata kunci, sentimen, dan contoh ulasan.",
                  eyebrow="CLUSTERING ANALYSIS", crumb="Clustering Analysis", compact=True)
    if not common.require_dataset("cl", "Profil klaster, visualisasi, sentimen, dan word cloud"):
        return
    state = get_state()
    model, k = toolbar(C.MODELS_BY_TYPE["Clustering"], "cl", state)
    unit = C.MODEL_META[model]["unit"]
    df = D.filter_reviews(DS.active_df(), state["dates"], state["ratings"])
    summ = D.cluster_summary(df, model, k)
    met = D.model_metrics(model, k)

    kpi.render([
        {"icon": "scatter", "label": f"Jumlah {unit}", "value": str(k), "color": C.COLORS["royal"], "decor": "dots",
         "desc": f"{fmt_int(len(df))} ulasan pada filter aktif"},
        {"icon": "star", "label": "NPMI (koherensi)", "value": fmt_num(met.get("NPMI")), "color": C.COLORS["teal"],
         "decor": "bars", "desc": "koherensi 10 kata teratas"},
        {"icon": "target", "label": "Stabilitas Subsampel", "value": fmt_num(met.get("stabilitas_subsampel")),
         "color": C.COLORS["orange"], "decor": "ring", "desc": "rata-rata ARI antar-subsampel"},
        {"icon": "activity", "label": "Silhouette", "value": fmt_num(met.get("silhouette")), "color": C.COLORS["purple"],
         "decor": "wave", "desc": f"klaster terbesar {fmt_num(met.get('cluster_terbesar_%'), 1)}% data"},
    ])
    if summ.empty:
        note("Tidak ada ulasan pada filter ini.", "warn")
        return

    section_title(f"Profil {unit}", "Batang warna = komposisi sentimen (merah negatif · abu netral · hijau positif).", icon="grid")
    profile_cards(summ, model, k)

    c1, c2 = st.columns([1.25, 1], gap="medium")
    with c1:
        common.scatter_card(df, model, k, "cl", height=440)
    with c2:
        with card("sent_cl"):
            card_header(f"Sentimen per {unit}", "Persentase ulasan negatif / netral / positif (dari rating).",
                        icon="bar", color=C.COLORS["green"])
            if summ["neg"].isna().all():
                note("Dataset aktif tidak punya kolom rating, jadi komposisi sentimen tidak bisa dihitung. "
                     "Pilih kolom rating saat mengunggah file untuk menampilkan grafik ini.", "warn")
            else:
                charts.show(charts.sentiment_stacked(summ), key="sent_cl_fig")
            note("Sentimen <b>tidak dipakai</b> saat clustering. Grafik ini menunjukkan apakah klaster terbentuk "
                 "berdasarkan topik (semua klaster keluhan sama-sama negatif) atau hanya memisahkan positif–negatif.")

    common.wordcloud_card(model, k, "cl")

    if model == "AHC":
        p = D.figure_path("dendrogram_ahc.png")
        if p:
            with st.expander("Dendrogram AHC (notebook 04)"):
                st.image(str(p), width="stretch")

    variation_section("cluster")