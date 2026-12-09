# Text Clustering & Topic Modeling Ulasan BCA Mobile

Proyek Text Mining (Prodi Sains Data, ITS).

**Sumber data:** ulasan BCA Mobile (Juni 2023 – Mei 2024), Martinus Juan Prasetyo (2024), Mendeley Data, V1,
[https://data.mendeley.com/datasets/kgr7x9vs9v/1](https://data.mendeley.com/datasets/kgr7x9vs9v/1).

Lisensi: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 

Data di `data/raw/` adalah data asli tanpa perubahan;
data di `data/processed/` adalah hasil pengolahan (preprocessing) oleh kelompok kami.

**Python:** dikembangkan dengan Python 3.12 (Python 3.14 belum disarankan karena sebagian library belum kompatibel).

## Pembagian tugas & status

| Anggota | Tugas | Skenario pengujian | Status |
|---|---|---|---|
| Ines | Data collection, preprocessing | Variasi tahapan preprocessing | Selesai (`notebooks/01_preprocessing.ipynb`) |
| Elena | Representasi teks, evaluasi & analisis | Perbandingan metode ekstraksi fitur | Representasi teks selesai (`notebooks/02_representasi_teks.ipynb`, `src/features.py`); evaluasi hasil pemodelan menyusul |
| Indy | Pemodelan | Tuning parameter, perbandingan algoritma | Belum |
| Ghisele | Streamlit | Variasi rasio data latih/uji, variasi jumlah K | Belum |

> Update kolom Status masing-masing setelah selesai.

## Mulai cepat (tanpa menjalankan preprocessing)

```bash
git clone https://github.com/gisellsjians/final-project-text-mining.git
cd final-project-text-mining
pip install -r requirements.txt
```
```python
import pandas as pd
d = pd.read_csv("data/processed/bca_prepro_final.csv")   # kolom teks: text_clean
d = d[d["n_tokens"] >= 3]          # opsional: buang ulasan terlalu pendek
```
Notebook 01 **tidak perlu dijalankan ulang**. Kalaupun dijalankan, selesai dalam hitungan detik karena stemming memakai `src/stem_cache.json`.

## Struktur folder

```
data/raw/         dataset asli (jangan diubah)
data/processed/   hasil preprocessing
src/              kode bersama: preprocessing.py + stem_cache.json
notebooks/        satu notebook per anggota
app/              aplikasi Streamlit
```
Jalankan notebook dari folder `notebooks/` (path data bersifat relatif).

## Data hasil preprocessing

| File | Isi | Dipakai untuk |
|---|---|---|
| `bca_prepro_final.csv` | variasi V5, hanya ulasan dengan `n_tokens >= 2`, **sudah bebas duplikat** (16.761 dokumen) | K-Means, AHC, LDA, NMF (kolom teks: `text_clean`) |
| `bca_prepro_bertopic.csv` | variasi V2: hanya cleaning + normalisasi slang, tanpa stopword/stemming, `n_tokens >= 2`, **sudah bebas duplikat** (18.784 dokumen) | BERTopic |
| `bca_prepro_all_variants.csv` | semua variasi (kolom `txt_V0` … `txt_V7`), data lengkap 26.261 ulasan tanpa filter dan tanpa dedup | perbandingan variasi preprocessing |
| `audit_stemming.csv` | kata yang berubah akibat stemming Sastrawi (hasil mentah) | dokumentasi evaluasi stemming |

Kolom penting: `doc_id`, `at` (tanggal), `score` (rating), `sentiment` (dari rating; hanya untuk evaluasi, **tidak dipakai saat clustering**),
`content` (teks asli), `text_clean`, `n_tokens`.

**Jumlah data per tahap**

| Tahap | Jumlah |
|---|---|
| Data mentah | 26.261 |
| Final (≥2 token, sebelum buang duplikat) | 18.371 |
| **`bca_prepro_final.csv`** (setelah buang duplikat) | **16.761** |
| Final setelah buang duplikat, ≥3 token (opsional) | 15.184 |
| BERTopic (≥2 token, sebelum buang duplikat) | 21.089 |
| **`bca_prepro_bertopic.csv`** (setelah buang duplikat) | **18.784** |

Kedua file final sudah bebas duplikat, jadi tidak perlu difilter lagi. Angka inilah yang dilaporkan sebagai jumlah data final di laporan (syarat minimal 5.000 dokumen).

## Variasi preprocessing

| Variasi | Tahapan |
|---|---|
| V0 | lowercase saja (baseline) |
| V1 | + cleaning (simbol, angka, emoji, huruf berulang) |
| V2 | + normalisasi slang |
| V3 | + stopword (negasi dipertahankan) |
| V4 | + stemming (Sastrawi) |
| V5 | + stopword domain (bca, aplikasi, mobile, ...) |
| V6 | V5 + emoji sebagai token polaritas |
| V7 | V5 + gabung negasi (`tidak_bisa`) |

Rekomendasi: **V5** sebagai default, **V7** sebagai pembanding, **V2** untuk BERTopic.

## Keputusan preprocessing
- Batas minimal 2 token. Kolom `n_tokens` tersedia, jadi filter `>= 3` cukup dilakukan di pandas tanpa menjalankan ulang preprocessing.
- Duplikat (berdasarkan `text_clean`) dibuang di `bca_prepro_final.csv` dan `bca_prepro_bertopic.csv`; kemunculan pertama dipertahankan (data mentah diurutkan dari ulasan terbaru, jadi yang dipertahankan adalah ulasan terbaru). `bca_prepro_all_variants.csv` tetap berisi data lengkap.
- Kata negasi (`tidak`, `belum`, `bukan`, `jangan`, `kurang`, `tanpa`) sengaja dipertahankan.
- "terima kasih" digabung menjadi satu token `terimakasih`.
- "no" dinormalisasi menjadi `nomor` (no hp, no rek), kecuali pada frasa Inggris bermakna negasi (no good, no problem) yang menjadi `tidak`.
- Label `sentiment` diturunkan dari rating: 1–2 negatif, 3 netral, 4–5 positif.

## Catatan kualitas stemming
Sastrawi kadang mengubah makna kata (mis. `jaringan → jaring`, `perbaiki → baik`, `berikan → ikan`, `belom → bom`). Hal ini sudah diaudit
dan dikoreksi lewat `STEM_OVERRIDES`, kamus `SLANG`, dan stopword tambahan. Kata yang dikoreksi lewat override tidak masuk ke `audit_stemming.csv`.

**Jika menemukan kata lain yang rusak:** kabari Ines, atau tambahkan langsung di sel `%%writefile ../src/preprocessing.py` pada notebook 01
(kamus `SLANG` atau `STEM_OVERRIDES`), lalu jalankan ulang notebook (beberapa detik).
**Jangan mengedit `src/preprocessing.py` langsung**, karena file itu ditulis ulang oleh notebook 01 setiap kali dijalankan.

## Memakai preprocessing di kode lain

```python
import sys; sys.path.append("src")        # dari folder notebooks/ atau app/: sys.path.append("../src")
from preprocessing import preprocess, VARIANTS, load_stem_cache

load_stem_cache()                          # muat cache stemming sekali di awal (agar cepat)
preprocess("Gak bisa login, verivikasi muka gagal terus", VARIANTS["V5"])
```
Gunakan variasi yang sama dengan data latih agar hasilnya konsisten. Kata yang belum ada di cache di-stem oleh Sastrawi
(cepat per kata) dan disimpan di memori selama program berjalan.

**Untuk Streamlit:** panggil `load_stem_cache()` di dalam fungsi ber-decorator `@st.cache_resource` supaya tidak diulang pada setiap interaksi.

## Representasi teks & ekstraksi fitur

Notebook `notebooks/02_representasi_teks.ipynb` membangun representasi teks dari `bca_prepro_final.csv` (V5, `n_tokens >= 3`, 15.149 dokumen setelah 35 ulasan tanpa kata di kosakata dibuang; sama dengan notebook pemodelan, `doc_id` cocok dengan `label_model.csv`)
lewat `src/features.py` (dipakai bersama notebook pemodelan; tidak diubah):

```python
import sys; sys.path.append("../src")
from features import build_features
X, vec = build_features(df["text_clean"], "W2V_TFIDF")   # tersedia: BoW, TFIDF, TFIDF_maxdf, TFIDF_bigram, LSA, LSA_maxdf, W2V_TFIDF
```

| Representasi | Sumber | Catatan |
|---|---|---|
| `BoW` | tambahan | frekuensi **mentah** (masukan LDA); L2 hanya dipakai di Lampiran A untuk perbandingan K-Means |
| `TFIDF` | materi | `sublinear_tf=True` (setelan `features.py`, dipakai NMF); `TFIDF_bigram`, `TFIDF_maxdf` adalah variasinya |
| `LSA` | materi | TF-IDF + SVD 100 dimensi (variasi 50/200 di notebook 02); `LSA_maxdf` variasinya |
| `W2V_TFIDF` | tambahan (di luar materi) | Word2Vec dilatih di korpus ini, rata-rata berbobot TF-IDF; butuh `gensim` |

**Isi notebook 02:** pembangunan representasi, dimensi/jumlah fitur/contoh/sparse-dense, perbandingan karakteristik dan waktu, kelebihan-keterbatasan, penyimpanan hasil, kesimpulan, dan **Lampiran A** (uji K-Means K=8: silhouette, Clustering Index, NPMI, stabilitas, ARI/purity vs sentimen, kata teratas).
**Keluaran:** `data/results/representasi_*.csv` dan gambar; vectorizer terlatih di `models/vectorizers/` (muat dengan `joblib.load` setelah `src/` masuk `sys.path`, lalu `vec.transform([...])` untuk data baru/Streamlit); matriks fitur di `data/features/` (**tidak di-commit**, dibangun ulang dengan menjalankan notebook; hanya butuh beberapa detik). Penjelasan konsep metode: `docs/penjelasan_representasi_evaluasi.md`.
Ringkasan Lampiran A: **W2V_TFIDF** terbaik (cluster paling seimbang); BoW+L2, TF-IDF, dan LSA tidak ada yang jelas unggul satu sama lain; `max_df` tidak memperbaiki cluster pada K-Means K=8.

## Keterbatasan
- Kamus slang, override stemming, dan stopword disusun manual dari kosakata dataset ini; kata berfrekuensi sangat rendah mungkin belum tercakup.
- Bahasa daerah dan typo unik tidak semuanya dinormalisasi.
- Sentimen dari rating tidak selalu sama dengan isi teks.
- Pada uji cepat, K-Means K=5 menghasilkan satu kluster dominan berisi keluhan dan kluster lain berisi pujian generik; hasil ARI/NMI antar variasi tidak stabil sehingga tidak dipakai untuk memeringkat variasi.
- Kata `tidak` muncul di ±46% dokumen dan `bisa` di ±29%, sehingga TF-IDF cenderung memisahkan keluhan vs pujian, bukan topik. Pada uji cepat, `max_df=0.15` atau memakai ulasan negatif saja (rating 1–2) menghasilkan kluster yang lebih berbasis topik (OTP/pulsa, saldo terpotong, indikator merah, verifikasi wajah).

## Hasil & kesimpulan
_Diisi di akhir proyek oleh seluruh anggota (ringkasan hasil tiap skenario, model terbaik, temuan topik)._