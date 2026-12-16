"""Panel "Control States": jenis analisis, metode, jumlah cluster/topik, filter periode & rating.

Semua nilai disimpan di st.session_state (kunci ctl_*), jadi halaman lain bisa membacanya lewat get_state().
"""
import streamlit as st

from components.ui import card, card_header, html
from core import config as C
from core import data as D
from core import dataset as DS

TYPES = ["Clustering", "Topic Modeling"]


PERSIST_KEYS = ["ctl_type", "ctl_model", "ctl_k", "ctl_dates", "ctl_ratings"]


def init_state():
    """Isi nilai awal + pulihkan nilai yang tidak valid (mis. None setelah pindah halaman)."""
    ss = st.session_state
    if "_pending_dates" in ss:                       # dititipkan oleh core.dataset saat dataset berganti
        ss["ctl_dates"] = ss.pop("_pending_dates")
        ss["ctl_ratings"] = ss.pop("_pending_ratings", [1, 2, 3, 4, 5])
    if ss.get("ctl_type") not in C.MODELS_BY_TYPE:
        ss["ctl_type"] = "Clustering"
    if ss.get("ctl_model") not in C.MODELS_BY_TYPE[ss["ctl_type"]]:
        ss["ctl_model"] = C.MODELS_BY_TYPE[ss["ctl_type"]][0]
    if ss.get("ctl_k") not in DS.k_options(ss["ctl_model"]):
        ss["ctl_k"] = D.final_k(ss["ctl_model"])
    if not ss.get("ctl_dates"):
        ss["ctl_dates"] = _bounds()
    if ss.get("ctl_ratings") is None:
        ss["ctl_ratings"] = [1, 2, 3, 4, 5]


def _bounds():
    ds = DS.get()
    return DS.date_bounds(ds["df"] if ds else None)


def persist_widget_state(keys=PERSIST_KEYS):
    """Streamlit menghapus state widget yang tidak tampil di halaman aktif.
    Menulis ulang nilainya di awal setiap run membuat nilai itu bertahan saat pindah halaman."""
    ss = st.session_state
    for k in keys:
        if k in ss:
            ss[k] = ss[k]


def _on_type():
    ss = st.session_state
    if ss.get("ctl_type") not in C.MODELS_BY_TYPE:
        ss["ctl_type"] = "Clustering"
    ss["ctl_model"] = C.MODELS_BY_TYPE[ss["ctl_type"]][0]
    ss["ctl_k"] = D.final_k(ss["ctl_model"])


def _on_model():
    ss = st.session_state
    if ss.get("ctl_model") not in C.MODEL_META:
        ss["ctl_model"] = C.MODELS_BY_TYPE[ss.get("ctl_type", "Clustering")][0]
    ss["ctl_k"] = D.final_k(ss["ctl_model"])


def get_state() -> dict:
    init_state()
    ss = st.session_state
    return {"type": ss["ctl_type"], "model": ss["ctl_model"], "k": int(ss["ctl_k"]),
            "dates": ss["ctl_dates"], "ratings": ss["ctl_ratings"]}


def reset_filters():
    st.session_state["ctl_dates"] = _bounds()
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
        st.selectbox(f"Jumlah {unit}", DS.k_options(model), key="ctl_k",
                     format_func=lambda k: f"{k} {unit}" + ("  ·  model final" if k == fk else "  ·  skenario variasi"),
                     help="K final = hasil tuning notebook 04 (dipakai untuk prediksi). K lain diambil dari "
                          "skenario variasi jumlah cluster/topik (notebook 03) dan hanya untuk ditampilkan.")
        ds = DS.get()
        with st.expander("Filter data", expanded=False, icon=None):
            lo, hi = _bounds()
            st.date_input("Periode ulasan", key="ctl_dates", min_value=lo, max_value=hi, format="DD/MM/YYYY",
                          disabled=bool(ds) and not ds["has_date"],
                          help="Tidak aktif bila data unggahan tidak punya kolom tanggal.")
            st.multiselect("Rating bintang", [1, 2, 3, 4, 5], key="ctl_ratings",
                           format_func=lambda r: "★" * r, disabled=bool(ds) and not ds["has_rating"],
                           help="Tidak aktif bila data unggahan tidak punya kolom rating.")
            st.button("Reset filter", on_click=reset_filters, type="tertiary")
        html(f'<div class="ctl-foot">Representasi: <b>{C.MODEL_META[model]["representasi"]}</b> · '
             f'Preprocessing: <b>{C.PREPRO_VARIANT}</b> · min. {C.MIN_TOKENS} token</div>')