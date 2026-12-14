"""Sidebar navy: logo, nama produk, navigasi (session_state), pengaturan, export, ilustrasi, footer."""
import streamlit as st

from components.icons import mask_url
from components.ui import html, img_b64
from core import config as C

NAV_ANALISIS = [
    ("overview", "Dashboard Overview", "dashboard"),
    ("clustering", "Clustering Analysis", "scatter"),
    ("topic", "Topic Modeling Analysis", "layers"),
    ("evaluasi", "Evaluasi & Skenario", "check"),
    ("eksplorasi", "Eksplorasi Ulasan", "search"),
]
NAV_LAINNYA = [
    ("pengaturan", "Pengaturan", "sliders"),
    ("export", "Export Laporan", "download"),
]
ALL_PAGES = {k: (label, ic) for k, label, ic in NAV_ANALISIS + NAV_LAINNYA}


def _go(page: str):
    st.session_state["page"] = page


def _icon_css() -> str:
    rules = [f'.st-key-nav_{k} button::before{{-webkit-mask-image:{mask_url(ic)};mask-image:{mask_url(ic)};}}'
             for k, _, ic in NAV_ANALISIS + NAV_LAINNYA]
    return "<style>" + "".join(rules) + "</style>"


def _nav_button(key: str, label: str):
    active = st.session_state.get("page", "overview") == key
    st.button(label, key=f"nav_{key}", on_click=_go, args=(key,), width="stretch",
              type="primary" if active else "secondary")


def render():
    st.session_state.setdefault("page", "overview")
    with st.sidebar:
        st.markdown(_icon_css(), unsafe_allow_html=True)
        logo = C.IMG / "logo_bca_white.png"
        logo_html = f'<img src="{img_b64(str(logo))}" alt="BCA" class="sb-logo"/>' if logo.exists() else ""
        html(f'<div class="sb-brand">{logo_html}<div class="sb-product">BCA Mobile<br/>Analytics</div></div>')

        html('<div class="sb-label">ANALISIS</div>')
        for key, label, _ in NAV_ANALISIS:
            _nav_button(key, label)

        html('<div class="sb-label">PENGATURAN</div>')
        _nav_button("pengaturan", "Pengaturan")

        phone = C.IMG / "bca_mobile_phones.jpg"
        if phone.exists():
            html(f'<div class="sb-promo"><img src="{img_b64(str(phone))}" alt="Tampilan aplikasi BCA mobile"/>'
                 f'<div class="sb-promo-text"><b>BCA mobile</b><span>Suara pengguna, dirangkum dari '
                 f'ribuan ulasan.</span></div></div>')
        _nav_button("export", "Export Laporan")
        html('<div class="sb-footer">BCA Analytics · Final Project Text Mining<br/>Prodi Sains Data ITS</div>')
