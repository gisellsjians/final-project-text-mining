# Text Clustering & Topic Modeling Ulasan BCA Mobile

Proyek akhir mata kuliah Text Mining, Program Studi S1 Sains Data, Departemen Statistika, Institut Teknologi Sepuluh Nopember (2026).

Proyek ini mengelompokkan ulasan Google Play aplikasi BCA Mobile ke dalam tema keluhan dan pujian menggunakan
**clustering** (K-Means, AHC) dan **topic modeling** (NMF, LDA), lalu menyajikan hasilnya dalam prototipe
dashboard **Streamlit**.

**Sumber data:** ulasan BCA Mobile (Juni 2023 – Mei 2024), Martinus Juan Prasetyo (2024), Mendeley Data, V1,
DOI [10.17632/kgr7x9vs9v.1](https://doi.org/10.17632/kgr7x9vs9v.1).
Lisensi: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Data di `data/raw/` adalah data asli tanpa perubahan; data di `data/processed/` adalah hasil preprocessing oleh kelompok kami.

**🔗 Aplikasi web:** https://bca-mobile-analytics.streamlit.app/

**📁 Repositori:** https://github.com/gisellsjians/final-project-text-mining

**Python:** dikembangkan dengan Python 3.12 (Python 3.14 belum disarankan karena sebagian library belum kompatibel).

---

## Daftar isi
1. [Tim & pembagian tugas](#tim--pembagian-tugas)
2. [Ringkasan hasil](#ringkasan-hasil)
3. [Mulai cepat](#mulai-cepat)
4. [Alur pengerjaan & notebook](#alur-pengerjaan--notebook)
5. [Struktur folder](#struktur-folder)
6. [Preprocessing](#preprocessing)
7. [Representasi teks & ekstraksi fitur](#representasi-teks--ekstraksi-fitur)
8. [Skenario variasi, pemodelan & evaluasi](#skenario-variasi-pemodelan--evaluasi)
9. [Prototipe Streamlit](#prototipe-streamlit)
10. [Keterbatasan](#keterbatasan)

---

## Tim & pembagian tugas

| Nama | NRP | Tahapan | Skenario pengujian | Berkas utama |
|---|---|---|---|---|
| Ghisele Valerin Sharent Milano | 5052241005 | Pengembangan prototipe Streamlit | Skenario 3: variasi jumlah cluster (K); Skenario 4: variasi jumlah topik | `app/`, `notebooks/03_skenario_variasi.ipynb` |
| Kiranna Indy | 5052241014 | Pemodelan | Skenario 5: tuning parameter; Skenario 6: perbandingan algoritma | `notebooks/04_pemodelan.ipynb`, `models/` |
| Elena Miska Faradisa | 5052241022 | Representasi teks / ekstraksi fitur; evaluasi dan analisis hasil | Skenario 2: perbandingan metode ekstraksi fitur | `notebooks/02_representasi_teks.ipynb`, `src/features.py`, `notebooks/05_evaluasi_analisis.ipynb` |
| Inessa Regina Angelica Munda | 5052241037 | Pengumpulan data; text preprocessing | Skenario 1: variasi tahapan preprocessing | `notebooks/01_preprocessing.ipynb`, `src/preprocessing.py` |

---

## Ringkasan hasil

| Model | Representasi | Jumlah cluster/topik | NPMI | Diversitas | Stabilitas subsampel | Cluster terbesar | Peringkat rata-rata |
|---|---|---|---|---|---|---|---|
| **K-Means** | `W2V_TFIDF` | 6 | **0,201** | 0,950 | **0,965** | 21,9% | **1,33** |
| AHC | `W2V_TFIDF` | 4 | 0,1885 | **1,000** | 0,468 | 41,9% | 2,33 |
| NMF | `TFIDF` | 6 | 0,1876 | 0,933 | 0,930 | 20,5% | 3,00 |
| LDA | `BoW` | 12 | 0,110 | 0,942 | 0,538 | 14,7% | 3,33 |

Sumber: `data/results/perbandingan_algoritma.csv` dan `data/results/konfigurasi_terbaik.json`.

- **Model terbaik: K-Means** (`W2V_TFIDF`, k-means++, `n_init=20`, K=6). NPMI dan stabilitasnya paling tinggi, dan ukuran clusternya paling seimbang. Selisih NPMI dengan AHC dan NMF kurang dari 0,02, jadi pembeda utamanya adalah stabilitas.
- **NMF adalah alternatif yang hampir setara.** Temanya hampir sama dengan K-Means dan modelnya paling cepat dilatih. NMF juga memberi proporsi topik per ulasan.
- **AHC kurang cocok sebagai model utama.** Stabilitasnya rendah dan dua clusternya sangat besar serta berisi campuran tema.
- **LDA berguna untuk eksplorasi.** Topiknya paling rinci, tetapi koherensinya paling rendah.

**Enam cluster K-Means** (15.149 ulasan):

| Cluster | Tema | Jumlah ulasan | % negatif |
|---|---|---|---|
| C0 | Verifikasi wajah/KTP | 2.022 (13,3%) | 86,5% |
| C1 | Aplikasi error, update & gangguan (generik) | 3.324 (21,9%) | 72,6% |
| C2 | Saldo & transaksi | 2.807 (18,5%) | 70,2% |
| C3 | Pujian & kemudahan | 2.773 (18,3%) | 10,6% |
| C4 | Indikator merah & jaringan | 1.101 (7,3%) | 75,2% |
| C5 | OTP, SMS & pulsa | 3.122 (20,6%) | 79,0% |

Ulasan negatif mendominasi data. Lima dari enam cluster berisi keluhan, dan hanya C3 yang berisi pujian. Keluhan utama berkisar pada **akses ke akun** (verifikasi wajah/KTP, OTP/SMS/pulsa, login/update) dan **keandalan transaksi** (saldo terpotong, mutasi). Lima tema utama (verifikasi, OTP/SMS/pulsa, saldo, indikator merah, pujian) juga muncul sebagai topik tersendiri pada NMF dan LDA. Pembahasan lengkapnya ada di bagian 10 notebook `05_evaluasi_analisis.ipynb`.

---

## Mulai cepat

```bash
git clone https://github.com/gisellsjians/final-project-text-mining.git
cd final-project-text-mining
pip install -r requirements.txt          # untuk notebook
pip install -r app/requirements.txt      # untuk aplikasi Streamlit
```

Membaca data siap pakai tanpa menjalankan preprocessing:

```python
import pandas as pd
d = pd.read_csv("data/processed/bca_prepro_final.csv")   # kolom teks: text_clean
d = d[d["n_tokens"] >= 3]          # filter yang dipakai di pemodelan
```

Menjalankan aplikasi (dari **root repo**):

```bash
streamlit run app/app.py
```

Aplikasi berjalan di http://localhost:8501.

Notebook 01 **tidak perlu dijalankan ulang**. Kalaupun dijalankan, notebook ini selesai dalam hitungan detik karena stemming memakai `src/stem_cache.json`.

---

## Alur pengerjaan & notebook

Semua notebook dijalankan dari folder `notebooks/` karena path data di dalamnya bersifat relatif. Urutan menjalankan: 01 → 02 → 03 → 04 → 05.

| No | Notebook | Isi | Skenario | Keluaran utama |
|---|---|---|---|---|
| 01 | `01_preprocessing.ipynb` | EDA, cleaning, normalisasi slang, stopword, stemming, 8 variasi preprocessing (V0–V7) | Skenario 1 | `data/processed/*.csv`, `src/preprocessing.py`, `src/stem_cache.json` |
| 02 | `02_representasi_teks.ipynb` | BoW, TF-IDF, LSA, Word2Vec+TF-IDF dan perbandingannya | Skenario 2 | `data/results/representasi_*`, `models/vectorizers/` |
| 03 | `03_skenario_variasi.ipynb` | Variasi jumlah cluster (K-Means, AHC) dan jumlah topik (NMF, LDA) | Skenario 3 dan 4 | `data/results/variasi_cluster_*`, `variasi_topik_*` |
| 04 | `04_pemodelan.ipynb` | Tuning parameter dan perbandingan algoritma | Skenario 5 dan 6 | `models/*.joblib`, `label_model.csv`, `perbandingan_algoritma.csv`, `konfigurasi_terbaik.json` |
| 05 | `05_evaluasi_analisis.ipynb` | Penentuan model terbaik, profil dan penamaan cluster, kontingensi sentimen, visualisasi, perbandingan antar-model | – | `data/results/evaluasi_*`, `data/results/figures/` |

Jumlah data dari awal sampai akhir: **26.261** ulasan mentah → **16.761** di file final (≥2 token, tanpa duplikat) → **15.149** ulasan yang dipakai pemodelan (≥3 token, minimal satu kata dikenal kosakata).

---

## Struktur folder

```
final-project-text-mining/
├── data/
│   ├── raw/                 dataset asli (tidak diubah)
│   ├── processed/           hasil preprocessing
│   ├── features/            matriks fitur (tidak di-commit, dibangun ulang oleh notebook 02)
│   └── results/             tabel hasil tiap notebook + figures/
├── notebooks/               satu notebook per tahapan (01–05)
├── src/
│   ├── preprocessing.py     modul preprocessing bersama (ditulis oleh notebook 01)
│   ├── stem_cache.json      cache stemming Sastrawi
│   └── features.py          pembangun representasi teks
├── models/                  model akhir (K-Means, centroid AHC, NMF, LDA) + vectorizers/
├── app/                     prototipe Streamlit (lihat bagian Prototipe Streamlit)
├── .streamlit/config.toml   tema aplikasi
├── requirements.txt         dependensi notebook
└── README.md
```

---

## Preprocessing

### Tahapan

| Tahap | Yang dilakukan |
|---|---|
| Cleaning & case folding | Normalisasi Unicode NFKC, huruf kecil, hapus URL, mention, emoji, angka, tanda baca, dan token satu huruf; huruf berulang disederhanakan (`bagusssss` → `bagus`) |
| Normalisasi kata tidak baku | Kamus `SLANG` yang disusun dari kosakata dataset (`gak` → `tidak`, `tf` → `transfer`, `verivikasi` → `verifikasi`, `good`/`nice` → `bagus`) |
| Stopword | Stopword bahasa Indonesia (termasuk partikel informal seperti `sih`, `dong`, `nih`) dan bahasa Inggris sederhana; kata negasi dipertahankan |
| Stemming | Sastrawi dengan cache per kata unik, dikoreksi dengan `STEM_OVERRIDES` |
| Stopword domain | `bca`, `mobile`, `mbanking`, `banking`, `aplikasi`, `apk`, `app`, `klikbca`, `min`, `kak`, `halo`, `hallo`, `admin` |

### Variasi preprocessing (Skenario 1)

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

Setiap variasi diuji dengan TF-IDF → LSA 100 dimensi → K-Means (K=5 dan K=8, masing-masing lima seed), lalu dibandingkan dengan silhouette. **V5 dipakai untuk seluruh pemodelan.** Kualitas pengelompokan V5 sebanding dengan V6 dan V7, tetapi kosakatanya lebih kecil (1.919 fitur, berbanding 2.127 pada V7). V6 dan V7 hanya dipakai sebagai pembanding pada Skenario 1. Hasilnya ada di `data/results/variasi_preprocessing_silhouette.csv`.

### Data hasil preprocessing

| File | Isi | Dipakai untuk |
|---|---|---|
| `bca_prepro_final.csv` | variasi V5, hanya ulasan dengan `n_tokens >= 2`, **sudah bebas duplikat** (16.761 dokumen) | K-Means, AHC, LDA, NMF (kolom teks: `text_clean`) |
| `bca_prepro_all_variants.csv` | semua variasi (kolom `txt_V0` … `txt_V7`), data lengkap 26.261 ulasan tanpa filter dan tanpa dedup | perbandingan variasi preprocessing |
| `audit_stemming.csv` | kata yang berubah akibat stemming Sastrawi (hasil mentah) | dokumentasi evaluasi stemming |

Kolom penting: `doc_id`, `at` (tanggal), `score` (rating), `sentiment` (diturunkan dari rating, hanya untuk evaluasi dan **tidak dipakai saat clustering**), `content` (teks asli), `text_clean`, `n_tokens`.

**Jumlah data per tahap**

| Tahap | Jumlah |
|---|---|
| Data mentah | 26.261 |
| Final (≥2 token, sebelum buang duplikat) | 18.371 |
| **`bca_prepro_final.csv`** (setelah buang duplikat) | **16.761** |
| Final setelah buang duplikat, ≥3 token | 15.184 |
| Dipakai pemodelan (≥3 token, ada kata yang dikenal kosakata) | 15.149 |

Jumlah ini memenuhi syarat minimal 5.000 dokumen.

### Keputusan preprocessing
- Batas minimal 2 token di file final, dan minimal 3 token pada pemodelan, karena ulasan yang sangat pendek umumnya berupa pujian generik yang miskin informasi topik. Kolom `n_tokens` tersedia, jadi filter `>= 3` cukup dilakukan di pandas.
- Duplikat (berdasarkan `text_clean`) dibuang di `bca_prepro_final.csv` dan kemunculan pertama dipertahankan. Data mentah diurutkan dari ulasan terbaru, jadi yang dipertahankan adalah ulasan terbaru. `bca_prepro_all_variants.csv` tetap berisi data lengkap.
- Kata negasi (`tidak`, `belum`, `bukan`, `jangan`, `kurang`, `tanpa`) sengaja dipertahankan karena membawa makna keluhan (`tidak bisa login`).
- "terima kasih" digabung menjadi satu token `terimakasih`.
- "no" dinormalisasi menjadi `nomor` (no hp, no rek), kecuali pada frasa Inggris bermakna negasi (no good, no problem) yang menjadi `tidak`.
- Label `sentiment` diturunkan dari rating: 1–2 negatif, 3 netral, 4–5 positif.

### Kualitas stemming
Sastrawi kadang mengubah makna kata (mis. `jaringan → jaring`, `perbaiki → baik`, `berikan → ikan`, `belom → bom`). Hal ini sudah diaudit dan dikoreksi lewat `STEM_OVERRIDES`, kamus `SLANG`, dan stopword tambahan. Kata yang dikoreksi lewat override tidak masuk ke `audit_stemming.csv`.

`src/preprocessing.py` dihasilkan oleh sel `%%writefile ../src/preprocessing.py` di notebook 01, sehingga isi kamus (`SLANG`, `STEM_OVERRIDES`, stopword) dikelola di notebook tersebut.

### Memakai preprocessing di kode lain

```python
import sys; sys.path.append("src")        # dari folder notebooks/ atau app/: sys.path.append("../src")
from preprocessing import preprocess, VARIANTS, load_stem_cache

load_stem_cache()                          # muat cache stemming sekali di awal (agar cepat)
preprocess("Gak bisa login, verivikasi muka gagal terus", VARIANTS["V5"])
```

Gunakan variasi yang sama dengan data latih agar hasilnya konsisten. Kata yang belum ada di cache di-stem oleh Sastrawi (cepat per kata) dan disimpan di memori selama program berjalan. Di Streamlit, `load_stem_cache()` dipanggil di dalam fungsi ber-decorator `@st.cache_resource` supaya tidak diulang pada setiap interaksi.

---

## Representasi teks & ekstraksi fitur

Notebook `02_representasi_teks.ipynb` membangun representasi teks dari `bca_prepro_final.csv` (V5, `n_tokens >= 3`, 15.149 dokumen setelah 35 ulasan tanpa kata di kosakata dibuang). Data ini sama dengan yang dipakai notebook pemodelan, dan `doc_id`-nya cocok dengan `label_model.csv`. Representasi dibangun lewat `src/features.py`, yang juga dipakai notebook pemodelan:

```python
import sys; sys.path.append("../src")
from features import build_features
X, vec = build_features(df["text_clean"], "W2V_TFIDF")
# tersedia: BoW, TFIDF, TFIDF_maxdf, TFIDF_bigram, LSA, LSA_maxdf, W2V_TFIDF
```

Semua representasi memakai `min_df=5` (kata yang muncul di kurang dari 5 ulasan dibuang).

| Representasi | Pembentukan | Dipakai oleh |
|---|---|---|
| `BoW` | frekuensi kata **mentah**, unigram | LDA (normalisasi L2 hanya dipakai di Lampiran A untuk perbandingan K-Means) |
| `TFIDF` | TF-IDF `sublinear_tf=True`, unigram; `TFIDF_bigram` dan `TFIDF_maxdf` adalah variasinya | NMF, dan sebagai korpus acuan evaluasi |
| `LSA` | TF-IDF → Truncated SVD 100 dimensi → normalisasi L2 (variasi 50/200 dimensi di notebook 02); `LSA_maxdf` adalah variasinya | pembanding di Skenario 2 |
| `W2V_TFIDF` | Word2Vec skip-gram dilatih di korpus ini (100 dimensi, jendela 5, `min_count=5`, 20 epoch), rata-rata berbobot TF-IDF → normalisasi L2; butuh `gensim` | K-Means dan AHC |

NMF dan LDA mensyaratkan matriks non-negatif, sehingga memakai TF-IDF dan BoW. K-Means dan AHC berbasis jarak, sehingga representasinya dipilih lewat perbandingan di Skenario 2.

**Isi notebook 02:** pembangunan representasi; dimensi, jumlah fitur, dan sifat sparse/dense; perbandingan karakteristik dan waktu; kelebihan dan keterbatasan; penyimpanan hasil; kesimpulan; serta **Lampiran A** (uji K-Means K=8: silhouette, Clustering Index, NPMI, stabilitas antar-seed, ARI/purity terhadap sentimen, kata teratas).

**Keluaran:**
- Tabel dan gambar di `data/results/representasi_*`.
- Vectorizer terlatih di `models/vectorizers/`. Muat dengan `joblib.load` setelah `src/` masuk `sys.path`, lalu pakai `vec.transform([...])` untuk data baru atau Streamlit.
- Matriks fitur di `data/features/` (**tidak di-commit**; dibangun ulang dalam beberapa detik dengan menjalankan notebook).

Ringkasan Lampiran A: **W2V_TFIDF** terbaik untuk clustering berbasis jarak (silhouette 0,132, CI 0,554, stabilitas 0,872, cluster terbesar hanya 16,0%). BoW+L2, TF-IDF, dan LSA tidak ada yang jelas unggul satu sama lain, dan `max_df` maupun bigram tidak memperbaiki cluster pada K-Means K=8.

---

## Skenario variasi, pemodelan & evaluasi

### Metode evaluasi (Skenario 3–6)
Data tidak berlabel topik, sehingga evaluasi memakai ukuran internal. Setiap cluster diperlakukan sebagai topik yang diwakili 10 kata teratasnya, dan pada NMF/LDA setiap ulasan ditempatkan pada topik dominannya (ulasan dengan bobot nol di semua topik dicatat sebagai tidak terkelompok).

- **Kata teratas:** kata dengan selisih terbesar antara rata-rata TF-IDF di dalam cluster dan rata-rata TF-IDF seluruh korpus. Korpus acuannya sama untuk semua model (TF-IDF `min_df=5`, sublinear).
- **Metrik peringkat:**
  - **NPMI**: koherensi 10 kata teratas dari ko-kemunculan tingkat dokumen. Pasangan kata yang tidak pernah muncul bersama diberi nilai −1.
  - **Diversitas**: proporsi kata unik pada seluruh daftar kata teratas.
  - **Stabilitas subsampel**: model dilatih ulang pada 5 subsampel acak 80% data dengan seed model tetap, lalu ARI dihitung pada dokumen irisan untuk 10 pasangan subsampel dan dirata-ratakan.
- **Peringkat gabungan:** rata-rata peringkat ketiga metrik (bobot sama, lebih kecil lebih baik). Jika seri, dipilih NPMI tertinggi.
- **Ukuran tambahan (tidak dipakai untuk peringkat):** silhouette cosine (K-Means dan AHC), perplexity pada 20% data uji (LDA), persentase cluster terbesar, dan waktu pelatihan.
- **Diagnostik sentimen:** tabel kontingensi cluster × sentimen, ARI, NMI, dan purity terhadap label sentimen dari rating, dengan baseline purity 0,642 (proporsi kelas terbesar).

Seluruh model memakai seed 42.

### Variasi jumlah cluster dan topik (notebook 03, Skenario 3 dan 4)
Model diuji pada K ∈ {4, 6, 8, 10, 12, 15} dengan hiperparameter default bawaan library, supaya perubahan hasil hanya berasal dari jumlah cluster/topik. Pada AHC, dendrogram (SciPy, Ward) dibentuk satu kali untuk seluruh data dan tiap subsampel, lalu dipotong pada setiap K.

| Model | K terbaik | Catatan |
|---|---|---|
| K-Means | 6 | seri dengan K=8, diputus oleh NPMI |
| AHC | 4 | menjadi 6 bila `diversitas` dikeluarkan |
| NMF | 6 | NPMI dan stabilitas tertinggi |
| LDA | 12 | seri dengan K=8, diputus oleh NPMI |

### Tuning parameter dan perbandingan algoritma (notebook 04, Skenario 5 dan 6)
Dengan jumlah cluster/topik dari notebook 03, setiap model dituning:

| Model | Parameter yang diuji | Konfigurasi terbaik | Temuan utama |
|---|---|---|---|
| K-Means (`W2V_TFIDF`) | `init` × `n_init` | k-means++, `n_init=20` | `n_init=20` menaikkan stabilitas dari ±0,68 menjadi 0,965 |
| AHC (`W2V_TFIDF`) | linkage × metrik jarak | ward, euclidean | average dan single degenerate (±99,9% ulasan dalam satu cluster) |
| NMF (`TFIDF`) | `init` × `beta_loss` × `alpha_W` | nndsvda, frobenius, `alpha_W=0` | Frobenius jauh lebih stabil; regularisasi membuat ulasan tidak terkelompok |
| LDA (`BoW`) | `doc_topic_prior` × `topic_word_prior` | α=0,5, η=0,1 | α besar lebih stabil dan beragam; NPMI hampir tidak berubah |

Keempat model akhir lalu dibandingkan (lihat [Ringkasan hasil](#ringkasan-hasil)). Model tersimpan di `models/`.

### Evaluasi dan analisis (notebook 05)
Notebook 05 menentukan model terbaik dari peringkat notebook 04, memberi nama cluster, menampilkan ulasan representatif, membuat tabel kontingensi cluster × sentimen (ARI, NMI, purity), visualisasi (word cloud, proyeksi t-SNE), dan membandingkan kesepakatan tema antar-model (NMI/ARI antar-model dan tabel tema lintas model).

---

## Prototipe Streamlit

Dashboard untuk menampilkan hasil clustering dan topic modeling serta memprediksi ulasan baru dengan model yang sudah dilatih di notebook 04. Aplikasi **tidak melatih ulang** model apa pun: semua angka dibaca dari `data/results/` dan model dari `models/`.

### Panduan penggunaan

Aplikasi dapat dibuka langsung di https://bca-mobile-analytics.streamlit.app/ tanpa instalasi.
Bila aplikasi sedang "tertidur" (tidak diakses beberapa lama), klik tombol untuk membangunkannya dan tunggu ±1 menit.

**1. Masukkan data (halaman Dashboard Overview)**
Halaman analisis masih kosong sampai data dimasukkan. Pilih salah satu sumber data:
- **Unggah CSV/XLSX** (maksimal 50.000 baris). Pilih kolom teks ulasan. Kolom rating dan tanggal bersifat opsional; bila kolom rating dipilih, label sentimen dibuat otomatis (1–2 negatif, 3 netral, 4–5 positif).
- **Sampel acak data mentah** (500–26.261 baris, seed bisa diatur).
- **Dataset penelitian** (15.149 ulasan yang dipakai di laporan).

Data akan diproses otomatis: preprocessing V5 → hapus duplikat → buang ulasan < 3 token atau tanpa kata yang dikenal model → diberi label oleh keempat model sekaligus.

**2. Atur tampilan (panel Control States)**
Pilih jenis analisis (clustering atau topic modeling), metode (K-Means, AHC, NMF, LDA), serta filter periode dan rating. Model bisa diganti tanpa memproses ulang data.

**3. Uji satu ulasan baru (tab Ulasan Teks)**
Ketik sebuah ulasan. Aplikasi menampilkan cluster atau topiknya beserta skor model. Ulasan yang terlalu jauh dari pola data penelitian diberi status "Tidak cocok" (lihat Catatan teknis).

**4. Halaman lain**
- **Clustering Analysis / Topic Modeling Analysis:** profil, kata kunci, word cloud, dan ulasan representatif tiap cluster/topik.
- **Evaluasi & Skenario:** hasil skenario pengujian, perbandingan algoritma, dan matriks cluster × sentimen.
- **Eksplorasi Ulasan:** cari ulasan asli berdasarkan kata, cluster, rating, atau periode.
- **Export Laporan:** unduh tabel hasil (CSV), laporan ringkas (HTML), dan hasil prediksi terakhir.

**Contoh cepat:** pilih *Dataset penelitian* → buka tab *Ulasan Teks* → ketik "Verifikasi wajah gagal terus, tidak bisa login" → hasilnya masuk cluster *Verifikasi wajah/KTP*.

### Cara menjalankan

```bash
# dari root repo
pip install -r app/requirements.txt
streamlit run app/app.py
```

Buka http://localhost:8501. Jalankan dari **root repo** supaya `.streamlit/config.toml` (tema) ikut terbaca.

Proyeksi 2D untuk scatter plot sudah tersedia di `app/assets/data/`. Bila notebook pemodelan dijalankan ulang, buat ulang proyeksinya dengan `pip install umap-learn` lalu `python app/scripts/build_projection.py` (±1 menit).

**Deploy ke Streamlit Community Cloud:** pilih repo ini dengan *main file path* `app/app.py`. Cloud otomatis memakai `app/requirements.txt` dan `.streamlit/config.toml` di root.

### Halaman aplikasi

| Halaman | Isi | Memenuhi luaran |
|---|---|---|
| **Dashboard Overview** | Input teks / unggah CSV-XLSX / dataset sampel → prediksi cluster atau topik; kontrol jenis analisis, metode, jumlah K, filter periode & rating; KPI; scatter PCA/UMAP; distribusi; kata kunci; tabel evaluasi; insight otomatis | Input teks/file → hasil clustering; visualisasi cluster |
| **Clustering Analysis** | K-Means & AHC: profil cluster, sentimen per cluster, **word cloud**, ulasan representatif, **skenario variasi jumlah cluster** (NPMI, diversitas, stabilitas, silhouette, sebaran ARI), dendrogram | Word cloud, visualisasi cluster |
| **Topic Modeling Analysis** | NMF & LDA: distribusi topik, bobot kata model, tren topik bulanan, campuran topik per ulasan, tema lintas model, **skenario variasi jumlah topik** | Ringkasan evaluasi |
| **Evaluasi & Skenario** | Alur pipeline (26.261 → 15.149 ulasan), perbandingan algoritma, **matriks cluster × sentimen** (padanan confusion matrix untuk model tanpa label), kesepakatan antar-model, stabilitas, representasi teks, preprocessing, tuning | Ringkasan evaluasi, "confusion matrix" |
| **Eksplorasi Ulasan** | Cari dan saring ulasan asli per kata, cluster, rating, periode; volume bulanan; unduh CSV | Bukti isi tiap cluster/topik |
| **Export Laporan** | Unduh tabel hasil (CSV), laporan ringkas HTML (cetak → PDF), hasil prediksi terakhir | Lampiran hasil |

### Struktur folder `app/`

```
app/
├── app.py                  # titik masuk: set_page_config, CSS, sidebar, routing halaman
├── requirements.txt
├── core/                   # logika data (tanpa UI)
│   ├── config.py           # path, palet warna, metadata model
│   ├── data.py             # pemuat hasil (cache), ringkasan cluster dinamis, warna konsisten per tema
│   ├── dataset.py          # pemuat dataset ulasan
│   └── predictor.py        # preprocessing V5 + model tersimpan → prediksi ulasan baru
├── components/             # komponen UI yang dipakai ulang
│   ├── sidebar.py  header.py  kpi.py  input_panel.py  control_panel.py
│   ├── results.py  insight.py  charts.py  footer.py
│   ├── ui.py               # helper HTML: kartu, chip, tabel, catatan
│   └── icons.py            # ikon bergaya Lucide (SVG)
├── views/                  # satu file per halaman
│   ├── overview.py  clustering.py  topic_modeling.py  evaluation.py
│   ├── explorer.py  export.py
│   └── common.py           # blok yang dipakai beberapa halaman (scatter, word cloud, dll.)
├── assets/
│   ├── style.css           # seluruh gaya kustom
│   ├── img/                # logo, ikon aplikasi, ilustrasi
│   └── data/               # proyeksi 2D hasil scripts/build_projection.py
└── scripts/
    └── build_projection.py # pra-hitung koordinat PCA & UMAP
```

### Catatan teknis
- Prediksi memakai preprocessing **V5** dari `src/preprocessing.py` dan vectorizer/model di `models/`, sama dengan notebook. Ulasan dengan kurang dari 3 token tetap diprediksi tetapi ditandai "kurang andal". Ulasan tanpa kata yang dikenal kosakata tidak dikelompokkan.
- Prediksi satu ulasan diberi status **"Tidak cocok"** (tanpa label) bila kecocokannya lebih lemah daripada 95% ulasan penelitian: jarak ke pusat cluster K-Means terdekat di atas persentil 95, kurang dari separuh kata dikenal, atau skor bawaan model di bawah persentil 1. Ambang dihitung otomatis dari data penelitian (`core/predictor.py`). Unggahan dataset tidak memakai penyaring ini agar hasilnya tetap sama dengan notebook.
- **Konsistensi dengan notebook:** saat dataset mentah 26.261 ulasan diunggah, aplikasi menghasilkan 15.149 ulasan yang sama dengan data pemodelan. Label K-Means dan LDA 100% sama dengan `label_model.csv`, NMF 99,99%, dan AHC 79,88% (AHC diprediksi lewat centroid terdekat; untuk dataset penelitian dipakai label AHC tersimpan).
- **Jumlah K selain K final** (dari notebook 03) hanya untuk tampilan karena model variasinya tidak disimpan. Prediksi selalu memakai model final.
- Skor yang ditampilkan adalah keluaran asli model: jarak ke centroid (K-Means), kemiripan kosinus ke centroid (AHC), proporsi bobot topik (NMF), dan θ (LDA).
- Proyeksi 2D dihitung di ruang W2V_TFIDF (ruang K-Means/AHC). Proyeksi ini berbeda dari t-SNE di notebook 05 (ruang TF-IDF) dan hanya berfungsi sebagai ilustrasi.
- Angka ditampilkan dengan pembulatan baku, sehingga nilai yang tepat berakhir di angka 5 dibulatkan ke atas (mis. NPMI AHC 0,1885 tampil sebagai 0,189).
- Warna tema konsisten lintas model (mis. "Verifikasi wajah" selalu ungu di K-Means, NMF, dan LDA).
- Logo dan ikon BCA dipakai untuk keperluan akademik. Aplikasi ini tidak berafiliasi dengan BCA.

---

## Keterbatasan
- Evaluasi bersifat internal karena data tidak memiliki label topik. NPMI dihitung dari korpus yang sama dengan data latih.
- Kamus slang, override stemming, dan stopword disusun manual dari kosakata dataset ini, sehingga kata berfrekuensi sangat rendah, bahasa daerah, dan typo unik tidak semuanya dinormalisasi. Sebagian besar kata tersebut tersaring oleh `min_df=5`.
- Sentimen dari rating tidak selalu sama dengan isi teks (mis. bintang 5 tetapi isinya keluhan).
- Penyaringan ulasan pendek dan duplikat menaikkan proporsi ulasan negatif dari 42,0% (data mentah) menjadi 64,2% (data pemodelan), sehingga hasil lebih menggambarkan ulasan yang lebih panjang dan cenderung berisi keluhan.
- Kata `tidak` muncul di ±46% dokumen dan `bisa` di ±29%, sehingga representasi berbasis kata cenderung memisahkan keluhan dari pujian, bukan topik. Hal ini terlihat pada cluster C1 K-Means yang menampung keluhan generik (NPMI paling rendah, 0,05).
- Jumlah cluster/topik berbeda per model (4, 6, 6, 12), sehingga diversitas dan ukuran cluster terbesar tidak sepenuhnya sebanding. Ketiga metrik peringkat diberi bobot sama.
- Selisih NPMI antara K-Means, AHC, dan NMF kurang dari 0,02, sehingga tidak dibaca sebagai perbedaan nyata.
- Model akhir dilatih dengan satu seed (42). Stabilitas hanya mengukur perubahan subsampel, bukan perubahan seed.
- Word2Vec dilatih pada korpus yang relatif kecil (bukan embedding pralatih).
- AHC membutuhkan memori O(n²) dan tidak bisa memprediksi data baru secara langsung, sehingga prototipe memakai centroid.
