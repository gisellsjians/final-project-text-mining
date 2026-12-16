"""Kartu "Input & Sumber Data": ulasan teks, unggah CSV/XLSX, atau dataset sampel -> prediksi model tersimpan."""
import io

import pandas as pd
import streamlit as st

from components.ui import card, card_header, html, note
from core import config as C
from core import data as D
from core import dataset as DS
from core import predictor as P

SOURCES = ["Ulasan Teks", "Unggah CSV/XLSX", "Dataset Sampel"]
EXAMPLES = [
    "Verifikasi wajah gagal terus padahal sudah sesuai KTP, ribet banget",
    "Saldo kepotong tapi transfer tidak masuk ke rekening tujuan",
    "Aplikasinya mudah dan cepat, sangat membantu transaksi. Terima kasih BCA",
    "Lampu indikator merah terus, tidak bisa transaksi sama sekali",
    "Kirim SMS OTP berkali-kali sampai pulsa habis tetap tidak bisa login",
]
MAX_ROWS = 50000


def _set_example(t: str):
    st.session_state["inp_text"] = t


def _guess_text_col(df: pd.DataFrame) -> int:
    """Hanya MENYARANKAN kolom teks (pengguna tetap memilih); tidak mengandalkan nama kolom tertentu."""
    # pandas 3 memakai dtype "str", pandas lama "object": terima keduanya
    obj = [c for c in df.columns if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]
    if not obj:
        return 0
    lens = {c: df[c].astype(str).str.len().mean() for c in obj}
    return list(df.columns).index(max(lens, key=lens.get))


NONE = "(tidak ada)"


def _guess_rating_col(df: pd.DataFrame) -> str:
    """Sarankan kolom angka 1–5 (tanpa mengandalkan nama kolom)."""
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().mean() > .95 and v.dropna().between(1, 5).all() and v.dropna().nunique() <= 5:
            return c
    return NONE


def _guess_date_col(df: pd.DataFrame) -> str:
    """Sarankan kolom yang sebagian besar nilainya bisa dibaca sebagai tanggal."""
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        sample = df[c].dropna().astype(str).head(200)
        if len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() > .9:
            return c
    return NONE


def _read_upload(f) -> pd.DataFrame:
    if f.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(f)
    raw = f.getvalue()
    # 1) deteksi pemisah otomatis (koma/titik koma/tab); 2) cadangan: pemisah koma biasa
    #    (deteksi otomatis gagal untuk CSV satu kolom karena tidak ada pemisah yang bisa ditebak)
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        for kw in ({"sep": None, "engine": "python"}, {}):
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc, **kw)
                if len(df.columns):
                    return df
            except Exception:
                continue
    raise ValueError("File tidak dapat dibaca sebagai CSV.")


def _active_model() -> str:
    """Prediksi selalu memakai model final dari metode terpilih (K variasi tidak punya model tersimpan)."""
    return st.session_state.get("ctl_model", "K-Means")


def _run_single(text: str):
    """Satu ulasan -> prediksi model terpilih (kartu Hasil Analisis Input)."""
    model = _active_model()
    err = P.model_status(model)
    if err:
        st.session_state["result"] = {"error": f"Model {model} tidak bisa dimuat: {err}"}
        return
    out, scores = P.predict([text], model)
    st.session_state["result"] = {"model": model, "k": D.final_k(model), "df": out, "scores": scores,
                                  "pca": P.project_pca(out["teks_bersih"].tolist()), "source": "teks", "mode": "single"}


def _run_dataset(texts, name, ratings=None, dates=None, n_uploaded=None, notebook_filter=True):
    """Banyak ulasan -> dataset aktif dashboard (keempat model sekaligus)."""
    bad = [m for m in C.MODEL_META if P.model_status(m)]
    if bad:
        st.error(f"Model berikut tidak bisa dimuat: {', '.join(bad)}. Pastikan folder models/ dan paket di requirements.txt lengkap.")
        return
    with st.spinner(f"Memproses {len(texts):,} ulasan (praproses + 4 model)…".replace(",", ".")):
        DS.build(texts, name, ratings=ratings, dates=dates, n_uploaded=n_uploaded, notebook_filter=notebook_filter)
    st.session_state.pop("result", None)
    st.rerun()


SRC_ICONS = {"Ulasan Teks": "message", "Unggah CSV/XLSX": "upload", "Dataset Sampel": "database"}


def _src_icon_css(options: list[str]) -> str:
    from components.icons import mask_url
    rules = "".join(f'.st-key-inp_src button:nth-of-type({i})::before{{-webkit-mask-image:{mask_url(SRC_ICONS[o])};'
                    f'mask-image:{mask_url(SRC_ICONS[o])}}}' for i, o in enumerate(options, start=1))
    return f"<style>{rules}</style>"


def source_options() -> list[str]:
    """Tab 'Ulasan Teks' (uji satu ulasan) baru muncul setelah ada dataset aktif."""
    return SOURCES if DS.get() else [s for s in SOURCES if s != "Ulasan Teks"]


def render():
    ss = st.session_state
    options = source_options()
    if "_pending_src" in ss:                         # dititipkan core.dataset saat dataset baru dimuat
        ss["inp_src"] = ss.pop("_pending_src")
    if ss.get("inp_src") not in options:
        ss["inp_src"] = options[0]
    st.markdown(_src_icon_css(options), unsafe_allow_html=True)
    with card("input"):
        sub = ("Uji satu ulasan baru atau ganti sumber data." if DS.get()
               else "Mulai dengan mengunggah file ulasan atau memilih dataset sampel.")
        card_header("Input & Sumber Data", sub, icon="database")
        src = st.segmented_control("Sumber data", options, key="inp_src", required=True,
                                   label_visibility="collapsed")
        model = _active_model()
        ss = st.session_state
        k_note = ""
        if ss.get("ctl_k") and int(ss["ctl_k"]) != D.final_k(model):
            k_note = (f"Prediksi memakai model final {model} ({D.final_k(model)} "
                      f"{C.MODEL_META[model]['unit'].lower()}); K variasi tidak memiliki model tersimpan.")

        if src == "Ulasan Teks":
            left, right = st.columns([3.2, 1.15], vertical_alignment="bottom", gap="medium")
            with left:
                st.text_area("Teks ulasan", key="inp_text", max_chars=C.TEXT_MAX_CHARS, height=118,
                             placeholder="Contoh: Aplikasi mudah digunakan, tetapi sering gagal login setelah pembaruan…")
            with right:
                st.toggle("Tampilkan praproses", key="inp_show_steps")
                go = st.button("Analisis Sekarang", type="primary", width="stretch", key="btn_analyze_text")
            st.caption("Coba contoh ulasan:")
            cols = st.columns(len(EXAMPLES), gap="small")
            labels = ["Verifikasi", "Saldo", "Pujian", "Indikator", "OTP"]
            for c, lab, ex in zip(cols, labels, EXAMPLES):
                c.button(lab, key=f"ex_{lab}", on_click=_set_example, args=(ex,), width="stretch", help=ex)
            if go:
                t = (ss.get("inp_text") or "").strip()
                if not t:
                    st.warning("Tulis ulasan terlebih dahulu.")
                else:
                    _run_single(t)

        elif src == "Unggah CSV/XLSX":
            f = st.file_uploader("Unggah file ulasan", type=["csv", "xlsx"], key="inp_file",
                                 help=f"Maksimal {MAX_ROWS:,} baris yang dianalisis.".replace(",", "."))
            if f is not None:
                try:
                    df = _read_upload(f)
                except Exception as e:
                    st.error(f"Gagal membaca file: {e}")
                    df = None
                if df is not None and len(df):
                    cols = list(df.columns)
                    c1, c2, c3 = st.columns([1.4, 1, 1])
                    col = c1.selectbox("Kolom teks ulasan", cols, index=_guess_text_col(df), key="inp_col")
                    opts = [NONE] + [c for c in cols if c != col]
                    g_r, g_d = _guess_rating_col(df), _guess_date_col(df)
                    rcol = c2.selectbox("Kolom rating (opsional)", opts, index=opts.index(g_r) if g_r in opts else 0,
                                        key="inp_rcol", help="Angka 1–5. Dipakai untuk sentimen (1–2 negatif, 3 netral, 4–5 positif).")
                    dcol = c3.selectbox("Kolom tanggal (opsional)", opts, index=opts.index(g_d) if g_d in opts else 0,
                                        key="inp_dcol", help="Dipakai untuk filter periode.")
                    t1, t2 = st.columns([2.2, 1], vertical_alignment="center")
                    ss.setdefault("inp_nb_filter", True)
                    t1.toggle("Samakan dengan alur notebook (buang duplikat, < 3 token, tanpa kata dikenal)",
                              key="inp_nb_filter",
                              help="Aktif: hasilnya sama dengan data notebook (dataset BCA mentah 26.261 baris → "
                                   "15.149 ulasan). Nonaktif: semua baris yang punya kata dikenal ikut dianalisis.")
                    go = t2.button("Analisis Sekarang", type="primary", width="stretch", key="btn_analyze_file")
                    st.caption(f"{len(df):,} baris · {len(df.columns)} kolom terbaca.".replace(",", ".")
                               + (f" Hanya {MAX_ROWS:,} baris pertama yang dianalisis.".replace(",", ".") if len(df) > MAX_ROWS else ""))
                    with st.expander("Pratinjau data"):
                        st.dataframe(df.head(8), hide_index=True)
                    if go:
                        n_up = min(len(df), MAX_ROWS)
                        sub = df.head(MAX_ROWS)
                        sub = sub[sub[col].notna() & sub[col].astype(str).str.strip().ne("")]
                        _run_dataset(sub[col].astype(str).tolist(), f.name,
                                     ratings=sub[rcol] if rcol != NONE else None,
                                     dates=sub[dcol] if dcol != NONE else None,
                                     n_uploaded=n_up, notebook_filter=ss.get("inp_nb_filter", True))

        else:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                html('<div class="src-opt"><b>Dataset penelitian</b><span>15.149 ulasan dengan label hasil notebook. '
                     'Semua skenario jumlah K tersedia.</span></div>')
                if st.button("Muat dataset penelitian", type="primary", width="stretch", key="btn_load_research"):
                    DS.load_research()
                    ss.pop("result", None)
                    st.rerun()
            with c2:
                html('<div class="src-opt"><b>Sampel acak data mentah</b><span>Diproses ulang dari awal seperti '
                     'data baru (praproses → 4 model).</span></div>')
                a1, a2 = st.columns([1.6, 1], vertical_alignment="bottom")
                ss.setdefault("inp_n", 2000)
                ss.setdefault("inp_seed", 42)
                n = a1.select_slider("Jumlah baris mentah", [500, 1000, 2000, 5000, 10000, 26261], key="inp_n",
                                     format_func=lambda v: "semua" if v == 26261 else f"{v:,}".replace(",", "."))
                seed = a2.number_input("Seed", 0, 9999, key="inp_seed")
                if st.button("Ambil & analisis sampel", width="stretch", key="btn_analyze_sample"):
                    raw = pd.read_csv(C.DATA_RAW)
                    s = raw.sample(n=min(n, len(raw)), random_state=int(seed)) if n < len(raw) else raw
                    _run_dataset(s["content"].astype(str).tolist(), f"Sampel acak {len(s):,} baris mentah".replace(",", "."),
                                 ratings=s["score"], dates=s["at"], n_uploaded=len(s))
        if k_note:
            note(k_note)