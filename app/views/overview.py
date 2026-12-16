"""Dashboard Overview: hero, input + control states, hasil input, dataset aktif, KPI, visualisasi, insight.

Dashboard kosong sampai pengguna memilih data (unggah file, sampel acak, atau dataset penelitian).
"""
import streamlit as st

from components import control_panel, header, input_panel, insight, kpi, results
from components.icons import svg
from components.ui import card, fmt_int, fmt_num, html, pill, section_title
from core import config as C
from core import data as D
from core import dataset as DS
from views import common


def _waiting_notice():
    """Sebelum ada data: hanya peringatan + tombol cepat, tanpa kartu grafik."""
    with card("empty_cta"):
        c1, c2 = st.columns([3, 1.1], vertical_alignment="center")
        with c1:
            html(f'<div class="cta"><span class="cta-ico">{svg("alert", 22)}</span><div>'
                 f'<b>Masukkan data terlebih dahulu</b><span>Hasil analisis (ringkasan, visualisasi klaster, distribusi, '
                 f'kata kunci, evaluasi, dan insight) akan muncul di sini setelah kamu mengunggah file ulasan, '
                 f'mengambil sampel acak, atau memuat dataset penelitian, lalu menekan <i>Analisis Sekarang</i>.'
                 f'</span></div></div>')
        with c2:
            if st.button("Muat dataset penelitian", type="primary", width="stretch", key="btn_cta_research"):
                DS.load_research()
                st.session_state.pop("result", None)
                st.rerun()


def _pop_in_once():
    """Animasi muncul hanya pada run pertama setelah dataset dianalisis (bukan setiap klik)."""
    if st.session_state.pop("_ds_fresh", False):
        html('<style>'
             '.st-key-card_dataset, .section-title, .kpi, .insight-panel, '
             '[class*="st-key-card_scatter"], [class*="st-key-card_kw"], [class*="st-key-card_dist"], '
             '[class*="st-key-card_eval"] { animation: popIn .55s cubic-bezier(.2,.7,.2,1) both; }'
             '.kpi:nth-child(2) { animation-delay: .06s; } .kpi:nth-child(3) { animation-delay: .12s; } '
             '.kpi:nth-child(4) { animation-delay: .18s; }'
             '[class*="st-key-card_dist"], [class*="st-key-card_eval"] { animation-delay: .12s; }'
             '.insight-panel { animation-delay: .2s; }'
             '</style>')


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
    model = state["model"]
    unit = C.MODEL_META[model]["unit"]
    ds = DS.get()
    k = state["k"] if ds and ds["kind"] == "penelitian" else D.final_k(model)

    if not ds:
        _waiting_notice()
        return

    _pop_in_once()
    results.dataset_card(ds, model)

    df = D.filter_reviews(ds["df"], state["dates"], state["ratings"])
    summ = D.cluster_summary(df, model, k)
    met = D.model_metrics(model, k)
    ftxt = common.active_filter_text(state) if ds["has_date"] or ds["has_rating"] else ""

    section_title("Ringkasan Hasil Analisis", f"Hasil {state['type'].lower()} dengan {model} pada {ds['name'].lower()}.",
                  icon="bar", right=pill(f"Filter: {ftxt}", "calendar") if ftxt else "")

    f = ds["funnel"]
    is_final = k == D.final_k(model)
    kpi.render([
        {"icon": "users", "label": "Total Ulasan Dianalisis", "value": fmt_int(len(df)), "color": C.COLORS["royal"],
         "decor": "wave",
         "desc": (f"dari {fmt_int(f['diunggah'])} baris ({fmt_num(100 * f['dianalisis'] / max(f['diunggah'], 1), 1)}% "
                  f"lolos praproses)" if not ftxt else f"dari {fmt_int(f['dianalisis'])} ulasan · sesuai filter")},
        {"icon": "scatter", "label": f"Jumlah {unit}", "value": str(k), "color": C.COLORS["purple"], "decor": "dots",
         "desc": f"{model} · {'model final hasil tuning' if is_final else 'skenario variasi K (notebook 03)'}"},
        {"icon": "star", "label": "Koherensi Topik (NPMI)", "value": fmt_num(met.get("NPMI")), "color": C.COLORS["teal"],
         "decor": "bars", "desc": "metrik model (notebook 04) · makin tinggi makin baik"},
        {"icon": "target", "label": "Stabilitas Subsampel", "value": fmt_num(met.get("stabilitas_subsampel")),
         "color": C.COLORS["orange"], "decor": "ring",
         "desc": "metrik model: rata-rata ARI 10 pasangan subsampel 80%"},
    ])
    st.write("")

    if summ.empty:
        common.note("Tidak ada ulasan pada filter ini. Ubah atau reset filter di Control States.", "warn")
        return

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