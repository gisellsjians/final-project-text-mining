"""Dashboard Overview: hero, input + control states, hasil input, KPI, visualisasi, kata kunci, evaluasi, insight."""
import streamlit as st

from components import control_panel, header, input_panel, insight, kpi, results
from components.ui import fmt_int, fmt_num, pill, section_title
from core import config as C
from core import data as D
from views import common


def render():
    header.render("Clustering & Topic Modeling", "Ulasan BCA Mobile",
                  "Temukan pola, topik utama, dan insight dari ulasan pengguna BCA Mobile.",
                  crumb="Dashboard Overview")

    c1, c2 = st.columns([2.5, 1], gap="medium")
    with c1:
        input_panel.render()
    with c2:
        control_panel.render()

    res = st.session_state.get("result")
    results.render(res)

    state = control_panel.get_state()
    model, k = state["model"], state["k"]
    unit = C.MODEL_META[model]["unit"]
    df = D.filter_reviews(D.reviews(), state["dates"], state["ratings"])
    summ = D.cluster_summary(df, model, k)
    met = D.model_metrics(model, k)
    ftxt = common.active_filter_text(state)

    section_title("Ringkasan Hasil Analisis", f"Gambaran umum hasil {state['type'].lower()} dengan {model}.",
                  icon="bar", right=pill(f"Filter: {ftxt}", "calendar") if ftxt else "")

    raw, final = D.raw_count(), len(D.reviews())
    is_final = k == D.final_k(model)
    kpi.render([
        {"icon": "users", "label": "Total Ulasan Dianalisis", "value": fmt_int(len(df)), "color": C.COLORS["royal"],
         "decor": "wave",
         "desc": (f"dari {fmt_int(raw)} ulasan mentah ({fmt_num(100 * final / raw, 1)}% lolos praproses)"
                  if not ftxt and raw else f"dari {fmt_int(final)} ulasan · sesuai filter")},
        {"icon": "scatter", "label": f"Jumlah {unit}", "value": str(k), "color": C.COLORS["purple"], "decor": "dots",
         "desc": f"{model} · {'model final hasil tuning' if is_final else 'skenario variasi K (notebook 03)'}"},
        {"icon": "star", "label": "Koherensi Topik (NPMI)", "value": fmt_num(met.get("NPMI")), "color": C.COLORS["teal"],
         "decor": "bars", "desc": "rata-rata koherensi 10 kata teratas · makin tinggi makin baik"},
        {"icon": "target", "label": "Stabilitas Subsampel", "value": fmt_num(met.get("stabilitas_subsampel")),
         "color": C.COLORS["orange"], "decor": "ring",
         "desc": "rata-rata ARI 10 pasangan subsampel 80% · maks. 1"},
    ])
    st.write("")

    new_pts = res.get("pca") if res and res.get("mode") == "single" and "error" not in res else None
    left, mid, right = st.columns([1.22, 1.05, .82], gap="medium")
    with left:
        common.scatter_card(df, model, k, "ov", new_points=new_pts)
        common.keywords_card(summ, model, k, "ov")
    with mid:
        common.distribution_card(summ, model, k, "ov")
        common.evaluation_card(summ, model, k, "ov")
    with right:
        rank = D.read_result("perbandingan_algoritma")
        foot = ""
        if len(rank):
            b = rank.sort_values("rata_rata_peringkat").iloc[0]
            foot = (f"Model terbaik keseluruhan: <b>{b['model']}</b> (rata-rata peringkat "
                    f"{fmt_num(b['rata_rata_peringkat'], 2)} dari NPMI, diversitas, dan stabilitas).")
        insight.render(summ, unit, footnote=foot)
