"""Tampilan hasil analisis input (satu ulasan atau batch)."""
import pandas as pd
import streamlit as st

from components import charts
from components.icons import svg
from components.ui import card, card_header, chip, esc, fmt_int, html, note
from core import config as C
from core import data as D
from core import predictor as P


def _representative(model: str, k: int, cluster: int, n: int = 3) -> list[tuple[int, str]]:
    """Ulasan representatif dari notebook 05 (K-Means final); model lain: contoh acak dari cluster itu."""
    if model == "K-Means" and k == D.final_k(model):
        r = D.read_result("evaluasi_ulasan_representatif")
        r = r[r["cluster"] == cluster]
        if len(r):
            return [(int(x.rating), x.ulasan) for x in r.head(n).itertuples()]
    d = D.reviews()
    sub = d[d[D.label_column(model, k)] == cluster]
    if sub.empty:
        return []
    s = sub.sample(min(n, len(sub)), random_state=1)
    return [(int(x.score), x.content) for x in s.itertuples()]


def review_quote(rating: int, text: str) -> str:
    stars = f'<span class="stars">{"★" * rating}<i>{"★" * (5 - rating)}</i></span>'
    return f'<div class="quote">{stars}<div>{esc(text)}</div></div>'


def render(result: dict | None):
    if not result:
        return
    if "error" in result:
        st.error(result["error"])
        return
    model, k, df = result["model"], result["k"], result["df"]
    meta = C.MODEL_META[model]
    names, colors, unit = D.cluster_names(model, k), D.color_map(model, k), meta["unit"]
    with card("result"):
        right = f'<span class="pill">{svg("sparkle", 14)}<span>{model} · {k} {unit.lower()} · {esc(result["source"])}</span></span>'
        card_header("Hasil Analisis Input", "Prediksi memakai model tersimpan (notebook 04), tanpa pelatihan ulang.",
                    icon="target", color=C.COLORS["teal"], right=right)
        if result["mode"] == "single":
            _single(result, df.iloc[0], names, colors, unit, model, k)
        else:
            _batch(df, names, colors, unit, model)
        if st.button("Hapus hasil", type="tertiary", key="btn_clear_result"):
            st.session_state.pop("result", None)
            st.rerun()


def _single(result, row, names, colors, unit, model, k):
    lab, status = int(row["label"]), row["status"]
    if status == "Tidak dikenali":
        note("Tidak ada kata dalam ulasan ini yang dikenal kosakata model (setelah praproses), sehingga ulasan "
             "tidak dapat dikelompokkan. Coba tulis ulasan yang lebih spesifik.", "warn")
    col = colors.get(lab, C.COLORS["gray"])
    c1, c2, c3 = st.columns([1.05, 1.1, 1.15], gap="large")
    with c1:
        status_html = {"OK": chip("Valid", C.COLORS["green"]),
                       "Terlalu pendek": chip(f"< {C.MIN_TOKENS} token · kurang andal", C.COLORS["orange"]),
                       "Tidak dikenali": chip("Tidak dikenali", C.COLORS["red"])}[status]
        if lab >= 0:
            html(f'<div class="res-badge" style="--c:{col}"><div class="rb-k">{unit} {lab}</div>'
                 f'<div class="rb-name">{esc(names.get(lab, "—"))}</div></div>')
        html(f'<div class="res-meta">{status_html}{chip(f"{row.jumlah_token} token")}'
             f'{chip(f"{row.token_dikenal} dikenal model")}</div>'
             f'<div class="mini-label">Teks setelah praproses ({C.PREPRO_VARIANT})</div>'
             f'<div class="clean-text">{esc(row.teks_bersih) or "<i>(kosong)</i>"}</div>')
    with c2:
        html(f'<div class="mini-label">{P.score_label(model)}</div>')
        if lab >= 0:
            charts.show(charts.score_bars(result["scores"][0], names, colors, model, unit), key="score_bars")
    with c3:
        if lab >= 0:
            tw = D.top_words(model, k)
            words = tw[tw["cluster"] == lab]["kata"]
            html('<div class="mini-label">Kata kunci klaster ini</div><div class="chips">' +
                 "".join(chip(w, col) for w in (words.iloc[0][:8] if len(words) else [])) + "</div>")
            html('<div class="mini-label" style="margin-top:12px">Contoh ulasan serupa</div>' +
                 "".join(review_quote(r, t) for r, t in _representative(model, k, lab, 2)))
    if st.session_state.get("inp_show_steps", True):
        with st.expander("Lihat tahapan praproses (V0 → V7)"):
            st.dataframe(P.preprocessing_steps(row["ulasan"]), hide_index=True, width="stretch",
                         column_config={"Hasil": st.column_config.TextColumn(width="large")})
            st.caption(f"Model memakai variasi {C.PREPRO_VARIANT} (sama dengan data latih).")


def _batch(df, names, colors, unit, model):
    ok = df[df["label"] >= 0]
    summ = (ok.groupby("label").size().rename("n").reset_index().rename(columns={"label": "cluster"}))
    summ["nama"] = summ["cluster"].map(names)
    summ["pct"] = 100 * summ["n"] / max(len(ok), 1)
    top = summ.sort_values("n", ascending=False).iloc[0] if len(summ) else None
    html('<div class="mini-stats">' +
         f'<div><span>Ulasan dianalisis</span><b>{fmt_int(len(df))}</b></div>'
         f'<div><span>Berhasil dikelompokkan</span><b>{fmt_int(len(ok))}</b></div>'
         f'<div><span>Kurang dari {C.MIN_TOKENS} token</span><b>{fmt_int((df["status"] == "Terlalu pendek").sum())}</b></div>'
         f'<div><span>{unit} terbanyak</span><b>{esc(top["nama"]) if top is not None else "—"}</b></div></div>')
    c1, c2 = st.columns([1, 1.5], gap="large")
    with c1:
        if len(summ):
            charts.show(charts.hbar_distribution(summ, colors), key="batch_dist")
    with c2:
        view = df.copy()
        st.dataframe(view, hide_index=True, width="stretch", height=330,
                     column_config={"ulasan": st.column_config.TextColumn("Ulasan", width="large"),
                                    "teks_bersih": st.column_config.TextColumn("Teks bersih", width="medium"),
                                    "label": st.column_config.NumberColumn(unit, format="%d"),
                                    "nama": st.column_config.TextColumn(f"Nama {unit.lower()}")})
    st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"hasil_prediksi_{model.replace('-', '').lower()}.csv", mime="text/csv",
                       key="dl_batch", icon=None)
