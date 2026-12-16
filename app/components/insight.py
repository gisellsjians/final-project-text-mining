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
    if s["neg"].isna().all():
        # data tanpa rating: insight berbasis ukuran & koherensi saja
        small = s.loc[s["pct"].idxmin()]
        coh = s.loc[s["npmi"].idxmax()] if s["npmi"].notna().any() else big
        return [
            insight_item("bar", f"{unit} terbesar", f"<b>{esc(big['nama'])}</b> mencakup <b>{fmt_num(big['pct'], 1)}%</b> "
                         f"ulasan ({fmt_int(big['n'])} ulasan).", C.COLORS["royal"]),
            insight_item("layers", f"{unit} terkecil", f"<b>{esc(small['nama'])}</b> hanya <b>{fmt_num(small['pct'], 1)}%</b> "
                         f"ulasan ({fmt_int(small['n'])} ulasan).", C.COLORS["teal"]),
            insight_item("star", "Kata kunci paling koheren", f"<b>{esc(coh['nama'])}</b> memiliki NPMI tertinggi "
                         f"(<b>{fmt_num(coh['npmi'])}</b>).", C.COLORS["purple"]),
            insight_item("info", "Sentimen tidak tersedia", "Pilih kolom rating saat mengunggah untuk melihat "
                         "isu paling negatif dan kekuatan aplikasi.", C.COLORS["muted"]),
        ]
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


def render_empty():
    html(f'<div class="insight-panel"><div class="ins-head"><span class="ins-bulb">{svg("bulb", 22)}</span>'
         f'<span>Insight Utama</span></div>'
         + insight_item("info", "Menunggu data", "Insight dihitung otomatis setelah dataset dianalisis: klaster "
                        "terbesar, isu paling negatif, dan kekuatan aplikasi.", C.COLORS["muted"])
         + '<div class="ins-skel"><i></i><i></i><i></i></div></div>')


def render(summary: pd.DataFrame, unit: str, footnote: str = ""):
    items = "".join(build_insights(summary, unit))
    icon = C.IMG / "app_icon_bca_mobile.png"
    promo = (f'<div class="ins-promo"><img src="{img_b64(str(icon))}" alt=""/><div><b>BCA mobile</b>'
             f'<span>Insight dihitung otomatis dari dataset aktif</span></div></div>') if icon.exists() else ""
    foot = f'<div class="ins-foot">{footnote}</div>' if footnote else ""
    html(f'<div class="insight-panel"><div class="ins-head"><span class="ins-bulb">{svg("bulb", 22)}</span>'
         f'<span>Insight Utama</span></div>{items}{foot}{promo}</div>')