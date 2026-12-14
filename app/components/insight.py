"""Kartu insight. Isinya DIHITUNG dari hasil (data terfilter) — tidak ada kesimpulan yang ditulis manual."""
import pandas as pd

from components.icons import svg
from components.ui import esc, fmt_int, fmt_num, html, img_b64
from core import config as C
from core.data import hex_alpha


def insight_item(icon: str, title: str, body: str, color: str) -> str:
    return (f'<div class="ins-item" style="--c:{color};background:{hex_alpha(color, .07)}">'
            f'<span class="ins-ico" style="color:{color};background:{hex_alpha(color, .14)}">{svg(icon, 18)}</span>'
            f'<div><div class="ins-title">{title}</div><div class="ins-body">{body}</div></div></div>')


def build_insights(summary: pd.DataFrame, unit: str) -> list[str]:
    """Tiga insight berbasis data: tema terbesar, tema paling negatif, tema paling positif."""
    if summary is None or summary.empty:
        return [insight_item("info", "Belum ada data", "Tidak ada ulasan pada filter yang dipilih.", C.COLORS["muted"])]
    s = summary[summary["n"] >= 30] if (summary["n"] >= 30).any() else summary
    big = s.loc[s["pct"].idxmax()]
    neg = s.loc[s["neg"].idxmax()]
    pos = s.loc[s["pos"].idxmax()]
    items = [
        insight_item("bar", f"{unit} terbesar",
                     f"<b>{esc(big['nama'])}</b> mencakup <b>{fmt_num(big['pct'], 1)}%</b> ulasan "
                     f"({fmt_int(big['n'])} ulasan).", C.COLORS["royal"]),
        insight_item("alert", "Isu paling perlu perhatian",
                     f"<b>{esc(neg['nama'])}</b> memiliki porsi ulasan negatif tertinggi: "
                     f"<b>{neg['neg']:.0f}%</b> (rating rata-rata {fmt_num(neg['rating'], 2)}).",
                     C.COLORS["orange"]),
        insight_item("star", "Kekuatan aplikasi",
                     f"<b>{esc(pos['nama'])}</b> didominasi ulasan positif "
                     f"(<b>{pos['pos']:.0f}%</b> positif, rating {fmt_num(pos['rating'], 2)}).", C.COLORS["purple"]),
    ]
    return items


def render(summary: pd.DataFrame, unit: str, footnote: str = ""):
    items = "".join(build_insights(summary, unit))
    icon = C.IMG / "app_icon_bca_mobile.png"
    promo = (f'<div class="ins-promo"><img src="{img_b64(str(icon))}" alt=""/><div><b>BCA mobile</b>'
             f'<span>Insight dihitung otomatis dari data terfilter</span></div></div>') if icon.exists() else ""
    foot = f'<div class="ins-foot">{footnote}</div>' if footnote else ""
    html(f'<div class="insight-panel"><div class="ins-head"><span class="ins-bulb">{svg("bulb", 22)}</span>'
         f'<span>Insight Utama</span></div>{items}{foot}{promo}</div>')
