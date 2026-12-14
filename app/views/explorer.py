"""Eksplorasi Ulasan: cari & saring ulasan asli berdasarkan kata, klaster/topik, rating, dan periode."""
import plotly.graph_objects as go
import streamlit as st

from components import charts, header
from components.control_panel import get_state
from components.ui import card, card_header, fmt_int, fmt_num, html, note
from core import config as C
from core import data as D


def render():
    header.render("Eksplorasi", "Ulasan Pengguna",
                  "Cari ulasan asli untuk membuktikan isi setiap klaster atau topik saat presentasi.",
                  eyebrow="EKSPLORASI ULASAN", crumb="Eksplorasi Ulasan", compact=True)
    state = get_state()
    d = D.reviews()
    with card("ex_filter"):
        card_header("Filter Ulasan", "Semua filter bisa dikombinasikan.", icon="search")
        c1, c2, c3 = st.columns([1.6, 1, 1.6], vertical_alignment="bottom")
        q = c1.text_input("Cari kata (teks asli)", key="ex_q", placeholder="mis. otp, saldo, wajah, indikator…")
        model = c2.selectbox("Kelompokkan dengan", list(C.MODEL_META), key="ex_model")
        k = D.final_k(model)
        names = D.cluster_names(model, k)
        unit = C.MODEL_META[model]["unit"]
        sel = c3.multiselect(unit, sorted(names), key=f"ex_cl_{model}", format_func=lambda i: f"{i} · {names[i]}",
                             placeholder=f"Semua {unit.lower()}")
        c4, c5 = st.columns([1.6, 2.6])
        lo, hi = D.date_bounds()
        dates = c4.date_input("Periode", value=state["dates"], min_value=lo, max_value=hi, key="ex_dates", format="DD/MM/YYYY")
        ratings = c5.segmented_control("Rating", [1, 2, 3, 4, 5], selection_mode="multi", default=state["ratings"],
                                       key="ex_ratings", format_func=lambda r: f"{r} ★")

    f = D.filter_reviews(d, dates, ratings)
    col = D.label_column(model, k)
    if sel:
        f = f[f[col].isin(sel)]
    if q:
        f = f[f["content"].str.contains(q, case=False, na=False, regex=False)]

    neg = (f["sentiment"] == "negatif").mean() * 100 if len(f) else 0
    html('<div class="mini-stats">'
         f'<div><span>Ulasan cocok</span><b>{fmt_int(len(f))}</b></div>'
         f'<div><span>Rating rata-rata</span><b>{fmt_num(f["score"].mean(), 2) if len(f) else "—"}</b></div>'
         f'<div><span>Ulasan negatif</span><b>{fmt_num(neg, 1)}%</b></div>'
         f'<div><span>{unit} terbanyak</span><b>{names.get(int(f[col].mode()[0]), "—") if len(f) else "—"}</b></div></div>')
    st.write("")
    if f.empty:
        note("Tidak ada ulasan yang cocok dengan filter.", "warn")
        return

    c1, c2 = st.columns([1, 1.6], gap="medium")
    with c1:
        with card("ex_month"):
            card_header("Volume per Bulan", "Jumlah ulasan cocok, per sentimen.", icon="calendar", color=C.COLORS["purple"])
            g = f.groupby(["bulan", "sentiment"]).size().unstack(fill_value=0)
            fig = go.Figure()
            for s in ("negatif", "netral", "positif"):
                if s in g:
                    fig.add_trace(go.Bar(x=g.index, y=g[s], name=s.capitalize(), marker=dict(color=C.SENTIMENT_COLORS[s])))
            fig.update_layout(barmode="stack")
            charts.style(fig, 330, legend_bottom=True)
            fig.update_xaxes(dtick="M2", tickformat="%b %y")
            charts.show(fig, key="ex_month_fig")
    with c2:
        with card("ex_table"):
            card_header("Daftar Ulasan", f"Menampilkan maksimal 1.000 dari {fmt_int(len(f))} ulasan.", icon="message",
                        color=C.COLORS["teal"])
            view = f[["at", "score", "content", col]].copy().head(1000)
            view[col] = view[col].map(lambda c: f"{int(c)} · {names.get(int(c), '')}")
            view.columns = ["Tanggal", "Rating", "Ulasan", unit]
            st.dataframe(view, hide_index=True, width="stretch", height=330,
                         column_config={"Tanggal": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
                                        "Rating": st.column_config.NumberColumn(format="%d ★"),
                                        "Ulasan": st.column_config.TextColumn(width="large")})
            st.download_button("Unduh hasil filter (CSV)",
                               f[["doc_id", "at", "score", "sentiment", "content", "text_clean", col]].to_csv(index=False).encode("utf-8"),
                               file_name="eksplorasi_ulasan.csv", mime="text/csv", key="ex_dl")
