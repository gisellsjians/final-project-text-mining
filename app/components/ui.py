"""Helper UI kecil yang dipakai ulang oleh semua komponen dan halaman."""
import base64
import html as _html
from functools import lru_cache
from pathlib import Path

import streamlit as st

from components.icons import svg
from core import config as C


def html(markup: str) -> None:
    """Render HTML. Baris di-strip agar Markdown tidak menafsirkan indentasi sebagai blok kode."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def esc(s) -> str:
    return _html.escape(str(s))


@lru_cache(maxsize=32)
def img_b64(path: str) -> str:
    p = Path(path)
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
            ".webp": "image/webp"}.get(p.suffix.lower(), "image/png")
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"


def card(key: str):
    """Kartu putih membulat. Gaya diatur di style.css lewat kelas .st-key-card_<key>."""
    return st.container(key=f"card_{key}")


def icon_badge(name: str, color: str = C.COLORS["blue"], size: int = 18, box: int = 38) -> str:
    from core.data import hex_alpha
    return (f'<span class="icon-badge" style="width:{box}px;height:{box}px;background:{hex_alpha(color, .12)};'
            f'color:{color}">{svg(name, size)}</span>')


def card_header(title: str, subtitle: str = "", icon: str | None = None, color: str = C.COLORS["blue"],
                right: str = "") -> None:
    ic = icon_badge(icon, color) if icon else ""
    sub = f'<div class="ch-sub">{subtitle}</div>' if subtitle else ""
    html(f'<div class="card-head">{ic}<div class="ch-text"><div class="ch-title">{title}</div>{sub}</div>'
         f'<div class="ch-right">{right}</div></div>')


def section_title(title: str, subtitle: str = "", icon: str = "bar", right: str = "") -> None:
    html(f'<div class="section-title"><span class="st-ico">{svg(icon, 20)}</span><div>'
         f'<div class="st-t">{title}</div><div class="st-s">{subtitle}</div></div>'
         f'<div class="st-right">{right}</div></div>')


def chip(text: str, color: str | None = None) -> str:
    from core.data import hex_alpha
    if color:
        return (f'<span class="chip" style="background:{hex_alpha(color, .12)};color:{color};'
                f'border-color:{hex_alpha(color, .22)}">{esc(text)}</span>')
    return f'<span class="chip">{esc(text)}</span>'


def dot(color: str, size: int = 10) -> str:
    return f'<span class="dot" style="background:{color};width:{size}px;height:{size}px"></span>'


def pill(text: str, icon: str | None = None) -> str:
    ic = svg(icon, 15) if icon else ""
    return f'<span class="pill">{ic}<span>{text}</span></span>'


def note(text: str, kind: str = "info") -> None:
    icon = {"info": "info", "warn": "alert", "ok": "shield"}[kind]
    html(f'<div class="note note-{kind}">{svg(icon, 16)}<div>{text}</div></div>')


def fmt_int(x) -> str:
    try:
        return f"{int(round(float(x))):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "—"


def fmt_num(x, d: int = 3) -> str:
    try:
        if x is None or x != x:
            return "—"
        return f"{float(x):.{d}f}".replace(".", ",")
    except (TypeError, ValueError):
        return "—"


def html_table(rows: list[dict], columns: list[tuple[str, str]], highlight: dict | None = None,
               align: dict | None = None, row_dot: dict | None = None) -> str:
    """Tabel ringkas bergaya kustom.
    columns   : [(key, judul)]
    highlight : {key: nilai_yang_disorot}  -> sel dengan nilai itu ditebalkan & diberi latar biru muda
    row_dot   : {index_baris: warna} -> titik warna di kolom pertama
    """
    highlight, align, row_dot = highlight or {}, align or {}, row_dot or {}
    th = "".join(f'<th style="text-align:{align.get(k, "left")}">{esc(t)}</th>' for k, t in columns)
    body = []
    for i, r in enumerate(rows):
        tds = []
        for j, (k, _) in enumerate(columns):
            v = r.get(k, "")
            cls = ' class="hl"' if k in highlight and r.get(f"_{k}_raw", v) == highlight[k] else ""
            pre = dot(row_dot[i], 9) + " " if j == 0 and i in row_dot else ""
            tds.append(f'<td{cls} style="text-align:{align.get(k, "left")}">{pre}{v}</td>')
        body.append(f"<tr>{''.join(tds)}</tr>")
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
