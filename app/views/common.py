"""Blok tampilan yang dipakai lebih dari satu halaman (scatter, kata kunci, tabel evaluasi, word cloud)."""
import io

import numpy as np
import pandas as pd
import streamlit as st

from components import charts
from components.ui import card, card_header, chip, esc, fmt_int, fmt_num, html, html_table, note
from core import config as C
from core import data as D
from core import dataset as DS

PROJ = ["PCA", "UMAP"]


def _load_research_cb():
    DS.load_research()
    st.session_state.pop("result", None)


def _go_overview_cb():
    st.session_state["page"] = "overview"


def waiting_notice(key: str, what: str = "Hasil analisis", show_overview_button: bool = True) -> None:
    """Satu kartu peringatan pengganti seluruh isi halaman sebelum dataset dipilih."""
    from components.icons import svg
    with card(f"empty_cta_{key}" if key else "empty_cta"):
        c1, c2 = st.columns([3, 1.15], vertical_alignment="center")
        with c1:
            html(f'<div class="cta"><span class="cta-ico">{svg("alert", 22)}</span><div>'
                 f'<b>Masukkan data terlebih dahulu</b><span>{what} akan muncul di sini setelah kamu mengunggah file '
                 f'ulasan, mengambil sampel acak, atau memuat dataset penelitian'
                 f'{" di <i>Dashboard Overview</i>" if show_overview_button else " di kartu atas"}, lalu '
                 f'menekan <i>Analisis Sekarang</i>.</span></div></div>')
        with c2:
            st.button("Muat dataset penelitian", type="primary", width="stretch", key=f"btn_cta_research_{key}",
                      on_click=_load_research_cb)
            if show_overview_button:
                st.button("Ke Dashboard Overview", width="stretch", key=f"btn_cta_overview_{key}", on_click=_go_overview_cb)


def require_dataset(key: str, what: str) -> bool:
    """True bila dataset sudah ada. Bila belum, tampilkan peringatan dan kembalikan False."""
    if DS.get():
        return True
    waiting_notice(key, what)
    return False


def active_filter_text(state: dict) -> str:
    lo, hi = D.date_bounds()
    parts = []
    d = state.get("dates")
    if d and len(d) == 2 and (d[0] != lo or d[1] != hi):
        parts.append(f"{d[0]:%d/%m/%Y}–{d[1]:%d/%m/%Y}")
    if state.get("ratings") and len(state["ratings"]) < 5:
        parts.append("rating " + ", ".join(map(str, sorted(state["ratings"]))))
    return " · ".join(parts)


# ------------------------------------------------------------------ scatter
def scatter_card(df: pd.DataFrame, model: str, k: int, key: str, new_points=None, height: int = 410):
    names, colors, unit = D.cluster_names(model, k), D.color_map(model, k), C.MODEL_META[model]["unit"]
    with card(f"scatter_{key}"):
        h1, h2 = st.columns([1.55, 1], vertical_alignment="center")
        with h1:
            card_header("Visualisasi Klaster", "Pola kemiripan antar-ulasan pada ruang fitur W2V_TFIDF.", icon="scatter")
        with h2:
            method = st.segmented_control("Proyeksi", PROJ, key=f"proj_{key}", required=True,
                                          default=st.session_state.get("set_proj", "PCA"),
                                          label_visibility="collapsed", width="content")
        col = D.label_column(model, k)
        if "pca_x" in df:
            # data unggahan: koordinat PCA dihitung saat dataset dibuat (UMAP hanya dipra-hitung untuk data penelitian)
            if method == "UMAP":
                note("UMAP hanya tersedia untuk dataset penelitian (dipra-hitung). Data unggahan ditampilkan "
                     "dengan PCA.", "info")
                method = "PCA"
            pts = df.loc[df["pca_x"].notna(), ["doc_id", col, "content", "pca_x", "pca_y"]].copy()
            pts["umap_x"] = pts["umap_y"] = np.nan
        else:
            proj = D.projection()
            if proj.empty:
                note("File proyeksi belum ada. Jalankan <code>python app/scripts/build_projection.py</code>.", "warn")
                return
            pts = proj.merge(df[["doc_id", col, "content"]], on="doc_id", how="inner")
        pts = pts.dropna(subset=[col])
        if pts.empty:
            note("Tidak ada ulasan untuk digambar pada filter ini.")
            return
        n_max = int(st.session_state.get("set_sample", 4000))
        if len(pts) > n_max:
            pts = pts.sample(n_max, random_state=42)
        pts[col] = pts[col].astype(int)
        x, y = ("pca_x", "pca_y") if method == "PCA" else ("umap_x", "umap_y")
        if pts[x].isna().all():
            note("Koordinat UMAP belum dihitung (umap-learn tidak terpasang saat skrip proyeksi dijalankan).", "warn")
            return
        np_ = new_points if method == "PCA" and C.MODEL_META[model]["ruang_2d"] else None
        fig = charts.cluster_scatter(pts, x, y, col, names, colors, unit=unit,
                                     marker_size=int(st.session_state.get("set_marker", 5)), new_points=np_,
                                     axis_names=(f"{method} 1", f"{method} 2"), height=height)
        charts.show(fig, key=f"scatter_fig_{key}")
        extra = "" if C.MODEL_META[model]["ruang_2d"] else f" Warna = topik dominan {model}; posisi tetap di ruang W2V_TFIDF."
        st.caption(f"Sampel {fmt_int(len(pts))} ulasan. Proyeksi 2D hanya ilustrasi: jarak di bidang 2D tidak "
                   f"mewakili jarak sebenarnya di 100 dimensi.{extra}")


# ------------------------------------------------------------------ distribusi + legenda
def distribution_card(summary: pd.DataFrame, model: str, k: int, key: str):
    colors, unit = D.color_map(model, k), C.MODEL_META[model]["unit"]
    with card(f"dist_{key}"):
        card_header(f"Distribusi {unit}", f"Proporsi ulasan per {unit.lower()} ({model}).", icon="pie",
                    color=C.COLORS["purple"])
        if summary.empty:
            note("Tidak ada data pada filter ini.")
            return
        items = "".join(
            f'<div class="lg-row"><span class="dot" style="background:{colors[r.cluster]}"></span>'
            f'<span class="lg-name" title="{esc(r.nama)}">{esc(r.nama)}</span>'
            f'<b>{fmt_num(r.pct, 1)}%</b></div>' for r in summary.sort_values("pct", ascending=False).itertuples())
        html(f'<div class="donut-wrap">{charts.donut_svg(summary, colors, str(k), unit)}'
             f'<div class="legend-list">{items}</div></div>')


# ------------------------------------------------------------------ kata kunci
def keywords_card(summary: pd.DataFrame, model: str, k: int, key: str, n_words: int = 5):
    colors, unit = D.color_map(model, k), C.MODEL_META[model]["unit"]
    with card(f"kw_{key}"):
        card_header("Kata Kunci Dominan", f"Kata paling khas di setiap {unit.lower()} (10 kata teratas, acuan notebook 04).",
                    icon="search", color=C.COLORS["teal"])
        if summary.empty:
            return
        rows = []
        for r in summary.sort_values("n", ascending=False).itertuples():
            c = colors[r.cluster]
            words = r.kata[:n_words] if isinstance(r.kata, list) else []
            chips = "".join(f'<span class="kw-chip{" main" if i == 0 else ""}">{esc(w)}</span>' for i, w in enumerate(words))
            rows.append(f'<div class="kw-row" style="--c:{c};--c-soft:{D.hex_alpha(c, .10)};--c-line:{D.hex_alpha(c, .30)}">'
                        f'<div class="kw-line"><span class="kw-badge">{unit} {r.cluster}</span><b>{esc(r.nama)}</b></div>'
                        f'<div class="kw-chips">{chips}<span class="kw-n">{fmt_int(r.n)} <small>ulasan · {fmt_num(r.pct, 1)}%</small></span></div></div>')
        big = summary.loc[summary["n"].idxmax()]
        coh = summary.loc[summary["npmi"].idxmax()] if summary["npmi"].notna().any() else big
        html(f'<div class="kw-list">{"".join(rows)}</div>'
             f'<div class="kw-foot"><div><span>{unit} terbesar</span><b>{unit} {big.cluster} – {fmt_int(big.n)} ulasan</b></div>'
             f'<div><span>Paling koheren (NPMI)</span><b>{esc(coh.nama)} · {fmt_num(coh.npmi)}</b></div></div>')


# ------------------------------------------------------------------ tabel evaluasi
def evaluation_card(summary: pd.DataFrame, model: str, k: int, key: str):
    colors, unit = D.color_map(model, k), C.MODEL_META[model]["unit"]
    with card(f"eval_{key}"):
        card_header("Ringkasan Evaluasi", "Ukuran, sentimen, dan koherensi tiap kelompok.", icon="award",
                    color=C.COLORS["orange"])
        if summary.empty:
            return
        rows = [{"k": f'<b>{r.cluster}</b> <span class="tbl-name">{esc(r.nama)}</span>',
                 "n": fmt_int(r.n), "_n_raw": r.n, "neg": "—" if pd.isna(r.neg) else f"{r.neg:.0f}%",
                 "_neg_raw": None if pd.isna(r.neg) else round(r.neg, 6),
                 "npmi": fmt_num(r.npmi, 2), "_npmi_raw": r.npmi} for r in summary.itertuples()]
        hl = {"n": summary["n"].max(), "npmi": summary["npmi"].max()}
        if summary["neg"].notna().any():
            hl["neg"] = round(summary["neg"].max(), 6)
        html(html_table(rows, [("k", unit), ("n", "Ukuran"), ("neg", "% Neg"), ("npmi", "NPMI")],
                        highlight=hl, align={"n": "right", "neg": "right", "npmi": "right"},
                        row_dot={i: colors[r.cluster] for i, r in enumerate(summary.itertuples())}))
        st.caption("Sorotan biru = nilai tertinggi di kolomnya. % Neg memakai label sentimen dari rating "
                   "(1–2 negatif), tidak dipakai saat pemodelan.")


# ------------------------------------------------------------------ word cloud
@st.cache_resource(show_spinner=False)
def _tfidf_vectorizer():
    import joblib, sys, warnings
    if str(C.SRC_DIR) not in sys.path:
        sys.path.append(str(C.SRC_DIR))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vec = joblib.load(C.MODELS / "vectorizers" / "TFIDF.joblib")
    return vec, np.asarray(vec.get_feature_names_out())


def _tfidf_matrix():
    """Matriks TF-IDF acuan untuk dataset aktif (disimpan di objek dataset agar dihitung sekali)."""
    ds = DS.get()
    vec, vocab = _tfidf_vectorizer()
    if ds is None:
        return vec.transform(D.reviews()["text_clean"].tolist()), vocab
    if "_tfidf" not in ds:
        ds["_tfidf"] = vec.transform(ds["df"]["text_clean"].tolist())
    return ds["_tfidf"], vocab


def _font_path():
    """Font sans-serif tebal untuk word cloud (bawaan matplotlib); None = font bawaan wordcloud."""
    try:
        from matplotlib import font_manager
        return font_manager.findfont("DejaVu Sans:bold", fallback_to_default=True)
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=64)
def wordcloud_png(model: str, k: int, cluster: int, color: str, token: str = "") -> bytes | None:
    """Ukuran kata = selisih rata-rata TF-IDF cluster vs rata-rata global (bobot sama dengan notebook 05)."""
    try:
        from wordcloud import WordCloud
    except ImportError:
        return None
    R, vocab = _tfidf_matrix()
    lab = DS.active_df()[D.label_column(model, k)].values
    mask = lab == cluster
    if mask.sum() == 0:
        return None
    m = np.asarray(R[mask].mean(0)).ravel() - np.asarray(R.mean(0)).ravel()
    idx = np.argsort(-m)[:45]
    freqs = {vocab[i]: float(m[i]) for i in idx if m[i] > 0}
    h = color.lstrip("#")
    base = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

    def col_func(word, font_size, position, orientation, random_state=None, **kw):
        t = max(0.0, min(0.5, (80 - font_size) / 140))        # kata kecil -> warna lebih muda
        r, g, b = (int(v + (255 - v) * t) for v in base)
        return f"rgb({r},{g},{b})"

    wc = WordCloud(width=760, height=380, background_color="white", prefer_horizontal=1.0, random_state=42,
                   margin=4, max_font_size=86, color_func=col_func, font_path=_font_path()).generate_from_frequencies(freqs)
    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG")
    return buf.getvalue()


def wordcloud_card(model: str, k: int, key: str):
    names, colors, unit = D.cluster_names(model, k), D.color_map(model, k), C.MODEL_META[model]["unit"]
    from components.results import _representative, review_quote
    with card(f"wc_{key}"):
        h1, h2 = st.columns([1.6, 1], vertical_alignment="center")
        with h1:
            card_header("Word Cloud & Ulasan Representatif",
                        "Ukuran kata = seberapa khas kata itu untuk kelompok terpilih.", icon="message",
                        color=C.COLORS["green"])
        with h2:
            c = st.selectbox(unit, sorted(names), key=f"wc_sel_{key}", label_visibility="collapsed",
                             format_func=lambda i: f"{unit} {i} · {names[i]}")
        c1, c2 = st.columns([1.45, 1], gap="large")
        with c1:
            ds = DS.get()
            png = wordcloud_png(model, k, int(c), colors[c], ds["token"] if ds else "penelitian")
            if png:
                st.image(png, width="stretch")
            else:
                note("Paket <code>wordcloud</code> belum terpasang (pip install wordcloud).", "warn")
        with c2:
            ds = DS.get()
            src = ("ulasan representatif (notebook 05)" if model == "K-Means" and k == D.final_k(model)
                   and (not ds or ds["kind"] == "penelitian") else "contoh acak")
            html(f'<div class="mini-label">Contoh ulasan · {src}</div>' +
                 "".join(review_quote(r, t) for r, t in _representative(model, k, int(c), 3)))