"""Panel "Control States": jenis analisis, metode, jumlah cluster/topik, filter periode & rating.

Semua nilai disimpan di st.session_state (kunci ctl_*), jadi halaman lain bisa membacanya lewat get_state().
"""
import streamlit as st

from components.ui import card, card_header, html
from core import config as C
from core import data as D

TYPES = ["Clustering", "Topic Modeling"]


def init_state():
    ss = st.session_state
    ss.setdefault("ctl_type", "Clustering")
    ss.setdefault("ctl_model", "K-Means")
    ss.setdefault("ctl_k", D.final_k(ss["ctl_model"]))
    ss.setdefault("ctl_dates", D.date_bounds())
    ss.setdefault("ctl_ratings", [1, 2, 3, 4, 5])


def _on_type():
    ss = st.session_state
    ss["ctl_model"] = C.MODELS_BY_TYPE[ss["ctl_type"]][0]
    ss["ctl_k"] = D.final_k(ss["ctl_model"])


def _on_model():
    st.session_state["ctl_k"] = D.final_k(st.session_state["ctl_model"])


def get_state() -> dict:
    init_state()
    ss = st.session_state
    return {"type": ss["ctl_type"], "model": ss["ctl_model"], "k": int(ss["ctl_k"]),
            "dates": ss["ctl_dates"], "ratings": ss["ctl_ratings"]}


def reset_filters():
    st.session_state["ctl_dates"] = D.date_bounds()
    st.session_state["ctl_ratings"] = [1, 2, 3, 4, 5]


def render():
    init_state()
    with card("control"):
        card_header("Control States", "Atur parameter tampilan analisis.", icon="sliders")
        st.segmented_control("Jenis Analisis", TYPES, key="ctl_type", required=True, on_change=_on_type, width="stretch")
        model = st.selectbox("Metode", C.MODELS_BY_TYPE[st.session_state["ctl_type"]], key="ctl_model",
                             on_change=_on_model)
        unit = C.MODEL_META[model]["unit"]
        fk = D.final_k(model)
        st.selectbox(f"Jumlah {unit}", D.k_options(model), key="ctl_k",
                     format_func=lambda k: f"{k} {unit}" + ("  ·  model final" if k == fk else "  ·  skenario variasi"),
                     help="K final = hasil tuning notebook 04 (dipakai untuk prediksi). K lain diambil dari "
                          "skenario variasi jumlah cluster/topik (notebook 03) dan hanya untuk ditampilkan.")
        with st.expander("Filter data", expanded=False, icon=None):
            lo, hi = D.date_bounds()
            st.date_input("Periode ulasan", key="ctl_dates", min_value=lo, max_value=hi, format="DD/MM/YYYY")
            st.multiselect("Rating bintang", [1, 2, 3, 4, 5], key="ctl_ratings",
                           format_func=lambda r: "★" * r)
            st.button("Reset filter", on_click=reset_filters, type="tertiary")
        html(f'<div class="ctl-foot">Representasi: <b>{C.MODEL_META[model]["representasi"]}</b> · '
             f'Preprocessing: <b>{C.PREPRO_VARIANT}</b> · min. {C.MIN_TOKENS} token</div>')
