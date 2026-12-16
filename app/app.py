"""BCA Mobile Analytics — prototipe Streamlit Final Project Text Mining.

Jalankan dari root repo:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import config as C  # noqa: E402

st.set_page_config(
    page_title="BCA Mobile Analytics",
    page_icon=str(C.IMG / "app_icon_bca_mobile.png") if (C.IMG / "app_icon_bca_mobile.png").exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

from components import footer, sidebar  # noqa: E402
from components.control_panel import init_state, persist_widget_state  # noqa: E402
from views import clustering, evaluation, explorer, export, overview, settings, topic_modeling  # noqa: E402

PAGES = {
    "overview": overview.render,
    "clustering": clustering.render,
    "topic": topic_modeling.render,
    "evaluasi": evaluation.render,
    "eksplorasi": explorer.render,
    "pengaturan": settings.render,
    "export": export.render,
}


def load_css():
    st.markdown(f"<style>{C.CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main():
    load_css()
    st.session_state.setdefault("set_sample", 4000)
    st.session_state.setdefault("set_marker", 5)
    st.session_state.setdefault("set_proj", "PCA")
    st.session_state.setdefault("inp_show_steps", True)
    persist_widget_state(["ctl_type", "ctl_model", "ctl_k", "ctl_dates", "ctl_ratings",
                          "set_sample", "set_marker", "set_proj", "inp_show_steps", "inp_text", "inp_src", "inp_nb_filter",
                          "inp_n", "inp_seed"])
    init_state()
    sidebar.render()
    PAGES.get(st.session_state.get("page", "overview"), overview.render)()
    footer.render()


main()