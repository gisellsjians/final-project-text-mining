"""Kartu KPI: ikon kecil, label, nilai besar, deskripsi, dan dekorasi aksen halus per kartu."""
from components.icons import svg
from components.ui import esc, html
from core.data import hex_alpha

_DECOR = {
    "wave": '<path d="M0 46 C30 30 50 52 80 34 C105 20 125 30 150 14 L150 60 L0 60 Z" fill="{c}" fill-opacity=".14"/>'
            '<path d="M0 46 C30 30 50 52 80 34 C105 20 125 30 150 14" fill="none" stroke="{c}" stroke-opacity=".55" stroke-width="2"/>',
    "bars": ''.join(f'<rect x="{18 + i * 24}" y="{56 - h}" width="14" height="{h}" rx="4" fill="{{c}}" fill-opacity="{.12 + i * .05}"/>'
                    for i, h in enumerate([16, 26, 20, 36, 46])),
    "ring": '<circle cx="118" cy="40" r="30" fill="none" stroke="{c}" stroke-opacity=".14" stroke-width="10"/>'
            '<path d="M118 10 A30 30 0 0 1 146 50" fill="none" stroke="{c}" stroke-opacity=".55" stroke-width="10" stroke-linecap="round"/>',
    "dots": ''.join(f'<circle cx="{30 + (i % 5) * 24}" cy="{14 + (i // 5) * 16}" r="3.2" fill="{{c}}" fill-opacity="{.10 + (i % 5) * .06}"/>'
                    for i, _ in enumerate(range(15))),
}


def kpi_card(icon: str, label: str, value: str, desc: str = "", color: str = "#0066B3", decor: str = "wave") -> str:
    deco = _DECOR.get(decor, "").replace("{c}", color)
    return (f'<div class="kpi" style="--acc:{color};--acc-soft:{hex_alpha(color, .09)}">'
            f'<div class="kpi-top"><span class="kpi-ico" style="color:{color};background:{hex_alpha(color, .12)}">'
            f'{svg(icon, 18)}</span><span class="kpi-label">{esc(label)}</span></div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-desc">{desc}</div>'
            f'<svg class="kpi-deco" viewBox="0 0 150 60" preserveAspectRatio="none">{deco}</svg></div>')


def render(cards: list[dict]):
    html(f'<div class="kpi-grid">{"".join(kpi_card(**c) for c in cards)}</div>')
