"""Hero header (arah visual referensi 2): eyebrow, judul besar, subjudul, ikon aplikasi, gelombang halus."""
from components.icons import svg
from components.ui import html, img_b64
from core import config as C
from core import data as D

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

_WAVES = """
<svg class="hero-waves" viewBox="0 0 900 300" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="hw1" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#79BCEB" stop-opacity=".30"/>
<stop offset="1" stop-color="#1677D2" stop-opacity=".10"/></linearGradient>
<linearGradient id="hw2" x1="0" x2="1"><stop offset="0" stop-color="#EAF4FF" stop-opacity="0"/>
<stop offset="1" stop-color="#79BCEB" stop-opacity=".35"/></linearGradient></defs>
<path d="M260 0 C420 40 470 150 620 170 C760 190 820 120 900 90 L900 0 Z" fill="url(#hw1)"/>
<path d="M380 300 C520 210 640 250 760 190 C830 155 870 160 900 150 L900 300 Z" fill="url(#hw2)"/>
<path d="M300 40 C470 90 520 190 690 205 C790 214 850 170 900 150" fill="none" stroke="#79BCEB" stroke-opacity=".45" stroke-width="1.4"/>
</svg>"""


def _fmt_range(a, b) -> str:
    return f"{BULAN[a.month - 1]} {a.year} – {BULAN[b.month - 1]} {b.year}"


def render(title_main: str, title_accent: str = "", subtitle: str = "", eyebrow: str = "ANALITIK ULASAN",
           crumb: str = "Dashboard", compact: bool = False):
    a, b = D.date_bounds()
    date_pill = (f'<span class="pill hero-pill">{svg("calendar", 15)}<span>Periode data: {_fmt_range(a, b)}</span></span>')
    icon = C.IMG / "app_icon_bca_mobile.png"
    icon_html = (f'<div class="hero-art"><span class="hero-spark s1"></span><span class="hero-spark s2"></span>'
                 f'<span class="hero-spark s3"></span><img src="{img_b64(str(icon))}" alt="Ikon BCA mobile" '
                 f'class="hero-icon"/></div>') if icon.exists() else ""
    accent = f'<span class="accent">{title_accent}</span>' if title_accent else ""
    html(f"""
    <div class="hero {'hero-compact' if compact else ''}">
      {_WAVES}
      <div class="hero-dots"></div>
      <div class="hero-top">
        <div class="crumb">BCA Mobile Analytics {svg('chevron', 13)} <b>{crumb}</b></div>
        {date_pill}
      </div>
      <div class="hero-body">
        <div class="hero-text">
          <div class="eyebrow"><span>{eyebrow}</span><i></i></div>
          <h1>{title_main}<br/>{accent}</h1>
          <p>{subtitle}</p>
        </div>
        {icon_html}
      </div>
    </div>""")
