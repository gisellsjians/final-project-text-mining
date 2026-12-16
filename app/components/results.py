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
    from core import dataset as DS
    ds = DS.get()
    if model == "K-Means" and k == D.final_k(model) and (not ds or ds["kind"] == "penelitian"):
        r = D.read_result("evaluasi_ulasan_representatif")
        r = r[r["cluster"] == cluster]
        if len(r):
            return [(int(x.rating), x.ulasan) for x in r.head(n).itertuples()]
    d = DS.active_df()
    col = D.label_column(model, k)
    if col not in d:
        return []
    sub = d[d[col] == cluster]
    if sub.empty:
        return []
    s = sub.sample(min(n, len(sub)), random_state=1)
    rating = s["score"] if "score" in s else [None] * len(s)
    return [(None if pd.isna(r) else int(r), t) for r, t in zip(rating, s["content"])]


def review_quote(rating, text: str) -> str:
    stars = f'<span class="stars">{"★" * rating}<i>{"★" * (5 - rating)}</i></span>' if rating else ""
    return f'<div class="quote">{stars}<div>{esc(text)}</div></div>'


def render(result: dict | None):
    if not result:
        return
    if "error" in result:
        st.error(result["error"])
        return
    if result.get("mode") != "single":
        return
    model, k, df = result["model"], result["k"], result["df"]
    meta = C.MODEL_META[model]
    names, colors, unit = D.cluster_names(model, k), D.color_map(model, k), meta["unit"]
    with card("result"):
        right = f'<span class="pill">{svg("sparkle", 14)}<span>{model} · {k} {unit.lower()} · {esc(result["source"])}</span></span>'
        card_header("Hasil Analisis Input", "Prediksi memakai model tersimpan (notebook 04), tanpa pelatihan ulang.",
                    icon="target", color=C.COLORS["teal"], right=right)
        _single(result, df.iloc[0], names, colors, unit, model, k)
        if st.button("Hapus hasil", type="tertiary", key="btn_clear_result"):
            st.session_state.pop("result", None)
            st.rerun()


def _single(result, row, names, colors, unit, model, k):
    lab, status = int(row["label"]), row["status"]
    if status == "Tidak dikenali":
        note("Tidak ada kata dalam ulasan ini yang dikenal kosakata model (setelah praproses), sehingga ulasan "
             "tidak dapat dikelompokkan. Coba tulis ulasan yang lebih spesifik.", "warn")
    elif status == "Tidak cocok":
        reason = row.get("alasan", "")
        note(f"<b>Ulasan tidak cocok dengan {unit.lower()} mana pun.</b> Kecocokannya lebih lemah daripada 95% "
             f"ulasan BCA Mobile di data penelitian ({esc(reason)}), jadi ulasan ini tidak diberi label. "
             f"Coba tulis ulasan tentang pengalaman memakai aplikasi BCA Mobile.", "warn")
    col = colors.get(lab, C.COLORS["gray"])
    c1, c2, c3 = st.columns([1.05, 1.1, 1.15], gap="large")
    with c1:
        status_html = {"OK": chip("Valid", C.COLORS["green"]),
                       "Terlalu pendek": chip(f"< {C.MIN_TOKENS} token · kurang andal", C.COLORS["orange"]),
                       "Tidak dikenali": chip("Tidak dikenali", C.COLORS["red"]),
                       "Tidak cocok": chip("Tidak cocok", C.COLORS["red"])}[status]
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
        elif status == "Tidak cocok":
            with st.expander(f"Lihat kandidat terdekat (tidak dipakai sebagai label)"):
                st.caption(f"Kandidat terdekat: {row.get('kandidat_terdekat', '—')}")
                charts.show(charts.score_bars(result["scores"][0], names, colors, model, unit), key="score_bars_weak")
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


def dataset_export(ds: dict) -> pd.DataFrame:
    """Tabel unduhan dataset aktif: teks, kolom opsional, dan label + nama dari keempat model."""
    df = ds["df"]
    cols = [c for c in ("content", "text_clean", "n_tokens", "score", "sentiment", "at") if c in df]
    out = df[cols].copy()
    for m in C.MODEL_META:
        col = f"label_{m}"
        if col in df:
            names = D.cluster_names(m, D.final_k(m))
            out[col] = df[col].astype(int)
            out[f"nama_{m}"] = out[col].map(names)
    return out


def dataset_card(ds: dict | None, model: str):
    """Kartu dataset aktif: sumber, alur penyaringan, tabel, unduh, hapus."""
    if not ds:
        return
    from core import dataset as DS
    f, df = ds["funnel"], ds["df"]
    unit = C.MODEL_META[model]["unit"]
    with card("dataset"):
        right = f'<span class="pill">{svg("database", 14)}<span>{esc(ds["name"])}</span></span>'
        card_header("Dataset Aktif", "Seluruh dashboard di bawah dihitung dari data ini.", icon="database",
                    color=C.COLORS["teal"], right=right)
        if ds["kind"] == "penelitian":
            note(f"<b>{fmt_int(f['diunggah'])}</b> ulasan mentah → <b>{fmt_int(f['dianalisis'])}</b> ulasan dianalisis "
                 f"(notebook 01–02). Label diambil dari hasil notebook 04 yang tersimpan.", "ok")
        else:
            dibuang = []
            if ds.get("notebook_filter", True):
                dibuang += [f"{fmt_int(f['duplikat'])} duplikat", f"{fmt_int(f['pendek'])} kurang dari {C.MIN_TOKENS} token"]
            dibuang.append(f"{fmt_int(f['tidak_dikenal'])} tanpa kata dikenal")
            if f.get("kosong"):
                dibuang.append(f"{fmt_int(f['kosong'])} kosong")
            alur = "alur notebook" if ds.get("notebook_filter", True) else "tanpa penyaringan notebook"
            note(f"<b>{fmt_int(f['diunggah'])}</b> baris → <b>{fmt_int(f['dianalisis'])}</b> ulasan dianalisis ({alur}). "
                 f"Dibuang: {', '.join(dibuang)}."
                 + ("" if ds["has_rating"] else " Tidak ada kolom rating, jadi analisis sentimen tidak ditampilkan."),
                 "ok")
            with st.expander(f"Lihat tabel hasil ({fmt_int(len(df))} ulasan)"):
                view = df[[c for c in ("content", "text_clean", "score", "at") if c in df] + [f"label_{model}"]].copy()
                view[f"label_{model}"] = view[f"label_{model}"].map(D.cluster_names(model, D.final_k(model)))
                st.dataframe(view.head(2000), hide_index=True, width="stretch", height=300,
                             column_config={"content": st.column_config.TextColumn("Ulasan", width="large"),
                                            "text_clean": st.column_config.TextColumn("Teks bersih"),
                                            f"label_{model}": st.column_config.TextColumn(f"{unit} ({model})")})
        c1, c2, _ = st.columns([1.2, 1, 2.2])
        c1.download_button("Unduh hasil (CSV)", dataset_export(ds).to_csv(index=False).encode("utf-8"),
                           file_name="hasil_dataset_bca_mobile.csv", mime="text/csv", key="dl_dataset", width="stretch")
        if c2.button("Hapus dataset", type="tertiary", key="btn_clear_dataset"):
            DS.clear()
            st.rerun()