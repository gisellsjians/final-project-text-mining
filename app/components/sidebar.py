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
    rules = []
    for key, icon in (("export", "download"), ("pengaturan", "sliders")):
        m = mask_url(icon)
        rules.append(f"section[data-testid='stSidebar'] .st-key-nav_{key} button::before"
                     f"{{-webkit-mask-image:{m};mask-image:{m};}}")
    return "<style>" + "".join(rules) + "</style>"


def _deco_card() -> str:
    """Elemen dekoratif murni: ikon aplikasi di atas pola lingkaran & titik (tanpa data).
    Kartu dikunci ke rasio 240:150 (sama dengan viewBox), jadi posisi ikon dalam persen selalu tepat di pusat lingkaran."""
    icon = C.IMG / "app_icon_bca_mobile.png"
    icon_html = f'<img src="{img_b64(str(icon))}" alt="" class="sb-deco-icon"/>' if icon.exists() else ""
    dots = "".join(f'<circle cx="{18 + (i % 6) * 14}" cy="{20 + (i // 6) * 14}" r="1.6"/>' for i in range(24))
    return (
        '<div class="sb-deco"><svg class="sb-deco-bg" viewBox="0 0 240 150">'
        '<circle cx="180" cy="78" r="70" fill="none" stroke="rgba(121,188,235,.22)" stroke-width="1"/>'
        '<circle cx="180" cy="78" r="50" fill="none" stroke="rgba(121,188,235,.28)" stroke-width="1"/>'
        '<circle cx="180" cy="78" r="36" fill="rgba(22,119,210,.22)"/>'
        '<path d="M0 128 C60 108 110 140 170 118 C205 105 225 110 240 104 L240 150 L0 150 Z" fill="rgba(121,188,235,.10)"/>'
        f'<g fill="rgba(201,216,234,.35)">{dots}</g></svg>'
        f'{icon_html}<div class="sb-deco-text">BCA mobile</div></div>'
    )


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

        html('<div class="sb-label-row"><span class="sb-label">PENGATURAN</span></div>')
        _nav_button("pengaturan", "Pengaturan")

        html('<div class="sb-label-row"><span class="sb-label">ANALISIS</span>'
             '<span class="sb-help" title="Pilih halaman analisis yang ingin ditampilkan">?</span></div>')
        for key, label, _ in NAV_ANALISIS:
            _nav_button(key, label)

        html(_deco_card())
        _nav_button("export", "Export Laporan")
        html('<div class="sb-footer">BCA Analytics · Final Project Text Mining<br/>Prodi Sains Data ITS</div>')