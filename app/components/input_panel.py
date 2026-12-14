"""Kartu "Input & Sumber Data": ulasan teks, unggah CSV/XLSX, atau dataset sampel -> prediksi model tersimpan."""
import io

import pandas as pd
import streamlit as st

from components.ui import card, card_header, note
from core import config as C
from core import data as D
from core import predictor as P

SOURCES = ["Ulasan Teks", "Unggah CSV/XLSX", "Dataset Sampel"]
EXAMPLES = [
    "Verifikasi wajah gagal terus padahal sudah sesuai KTP, ribet banget",
    "Saldo kepotong tapi transfer tidak masuk ke rekening tujuan",
    "Aplikasinya mudah dan cepat, sangat membantu transaksi. Terima kasih BCA",
    "Lampu indikator merah terus, tidak bisa transaksi sama sekali",
    "Kirim SMS OTP berkali-kali sampai pulsa habis tetap tidak bisa login",
]
MAX_ROWS = 5000


def _set_example(t: str):
    st.session_state["inp_text"] = t


def _guess_text_col(df: pd.DataFrame) -> int:
    """Hanya MENYARANKAN kolom teks (pengguna tetap memilih); tidak mengandalkan nama kolom tertentu."""
    obj = [c for c in df.columns if df[c].dtype == object]
    if not obj:
        return 0
    lens = {c: df[c].astype(str).str.len().mean() for c in obj}
    return list(df.columns).index(max(lens, key=lens.get))


def _read_upload(f) -> pd.DataFrame:
    if f.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(f)
    raw = f.getvalue()
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except Exception:
            continue
    raise ValueError("File tidak dapat dibaca sebagai CSV.")


def _active_model() -> str:
    """Prediksi selalu memakai model final dari metode terpilih (K variasi tidak punya model tersimpan)."""
    return st.session_state.get("ctl_model", "K-Means")


def _run(texts: list[str], source: str, extra: pd.DataFrame | None = None):
    model = _active_model()
    err = P.model_status(model)
    if err:
        st.session_state["result"] = {"error": f"Model {model} tidak bisa dimuat: {err}"}
        return
    with st.spinner(f"Menganalisis {len(texts):,} ulasan dengan {model}…".replace(",", ".")):
        out, scores = P.predict(texts, model)
        if extra is not None:
            out = pd.concat([out[["ulasan"]], extra.reset_index(drop=True), out.drop(columns=["ulasan"])], axis=1)
        pca = P.project_pca(out["teks_bersih"].tolist()) if len(texts) <= 50 else None
    st.session_state["result"] = {"model": model, "k": D.final_k(model), "df": out, "scores": scores,
                                  "pca": pca, "source": source, "mode": "single" if len(texts) == 1 else "batch"}


def _src_icon_css() -> str:
    from components.icons import mask_url
    rules = "".join(f'.st-key-inp_src button:nth-of-type({i})::before{{-webkit-mask-image:{mask_url(ic)};mask-image:{mask_url(ic)}}}'
                    for i, ic in enumerate(["message", "upload", "database"], start=1))
    return f"<style>{rules}</style>"


def render():
    st.markdown(_src_icon_css(), unsafe_allow_html=True)
    with card("input"):
        card_header("Input & Sumber Data", "Pilih sumber data dan lakukan analisis.", icon="database")
        st.session_state.setdefault("inp_src", SOURCES[0])
        src = st.segmented_control("Sumber data", SOURCES, key="inp_src", required=True,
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
                    _run([t], "teks")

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
                    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
                    col = c1.selectbox("Kolom berisi teks ulasan", list(df.columns), index=_guess_text_col(df),
                                       key="inp_col")
                    go = c2.button("Analisis Sekarang", type="primary", width="stretch", key="btn_analyze_file")
                    st.caption(f"{len(df):,} baris · {len(df.columns)} kolom terbaca.".replace(",", "."))
                    with st.expander("Pratinjau data"):
                        st.dataframe(df.head(8), hide_index=True)
                    if go:
                        sub = df.dropna(subset=[col]).head(MAX_ROWS)
                        others = sub.drop(columns=[col]).iloc[:, :6].add_prefix("file_")
                        _run(sub[col].astype(str).tolist(), f"file: {f.name}", extra=others if len(others.columns) else None)

        else:
            c1, c2, c3 = st.columns([1.6, 1, 1.2], vertical_alignment="bottom")
            n = c1.slider("Jumlah ulasan sampel", 10, 500, 100, step=10, key="inp_n")
            seed = c2.number_input("Seed", 0, 9999, 42, key="inp_seed")
            go = c3.button("Analisis Sekarang", type="primary", width="stretch", key="btn_analyze_sample")
            st.caption("Sampel acak diambil dari teks asli (kolom content) dataset final, lalu diproses ulang "
                       "dari awal seperti ulasan baru.")
            if go:
                d = D.reviews()
                s = d.sample(n=min(n, len(d)), random_state=int(seed))
                _run(s["content"].astype(str).tolist(), "dataset sampel",
                     extra=s[["doc_id", "at", "score"]].rename(columns={"at": "tanggal", "score": "rating"}))
        if k_note:
            note(k_note)