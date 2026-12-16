# Prototipe Streamlit — BCA Mobile Analytics

Dashboard untuk menampilkan hasil **clustering & topic modeling** ulasan BCA Mobile dan memprediksi ulasan baru
dengan model yang sudah dilatih di `notebooks/04_pemodelan.ipynb`. Aplikasi **tidak melatih ulang** model apa pun:
semua angka dibaca dari `data/results/` dan model dari `models/`.

## Cara menjalankan (lokal)

```bash
# dari root repo
pip install -r app/requirements.txt
streamlit run app/app.py
```
Buka http://localhost:8501. Jalankan dari **root repo** supaya `.streamlit/config.toml` (tema) ikut terbaca.

> Proyeksi 2D untuk scatter plot sudah tersedia di `app/assets/data/`. Bila notebook pemodelan dijalankan ulang,
> buat ulang dengan `pip install umap-learn` lalu `python app/scripts/build_projection.py` (±1 menit).

**Deploy ke Streamlit Community Cloud:** pilih repo ini, *main file path* `app/app.py`. Cloud otomatis memakai
`app/requirements.txt` dan `.streamlit/config.toml` di root.

## Isi aplikasi

| Halaman | Isi | Memenuhi luaran |
|---|---|---|
| **Dashboard Overview** | Input teks / unggah CSV-XLSX / dataset sampel → prediksi klaster atau topik; Control States (jenis analisis, metode, jumlah K, filter periode & rating); KPI; scatter PCA/UMAP; distribusi; kata kunci; tabel evaluasi; insight otomatis | Input teks/file → hasil clustering; visualisasi cluster |
| **Clustering Analysis** | K-Means & AHC: profil klaster, sentimen per klaster, **word cloud**, ulasan representatif, **skenario variasi jumlah cluster** (NPMI, diversitas, stabilitas, silhouette, sebaran ARI), dendrogram | Word cloud, visualisasi cluster |
| **Topic Modeling Analysis** | NMF & LDA: distribusi topik, bobot kata model, tren topik bulanan, campuran topik per ulasan, tema lintas model, **skenario variasi jumlah topik** | Ringkasan evaluasi |
| **Evaluasi & Skenario** | Alur pipeline (26.261 → 15.149 ulasan), perbandingan algoritma, **matriks klaster × sentimen** (padanan confusion matrix untuk model tanpa label), kesepakatan antar-model, stabilitas, representasi teks, praproses, tuning | Ringkasan evaluasi, "confusion matrix" |
| **Eksplorasi Ulasan** | Cari & saring ulasan asli per kata, klaster, rating, periode; volume bulanan; unduh CSV | Bahan tanya-jawab saat presentasi |
| **Export Laporan** | Unduh tabel hasil (CSV), laporan ringkas HTML (cetak → PDF), hasil prediksi terakhir | |

## Struktur folder

```
app/
├── app.py                  # titik masuk: set_page_config, CSS, sidebar, routing halaman
├── requirements.txt
├── core/                   # logika data (tanpa UI)
│   ├── config.py           # path, palet warna, metadata model
│   ├── data.py             # pemuat hasil (cache), ringkasan klaster dinamis, warna konsisten per tema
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

## Catatan teknis
- Prediksi memakai preprocessing **V5** dari `src/preprocessing.py` dan vectorizer/model di `models/` (sama dengan notebook).
  Ulasan dengan < 3 token tetap diprediksi tetapi ditandai "kurang andal"; ulasan tanpa kata yang dikenal kosakata tidak dikelompokkan.
- Prediksi satu ulasan diberi status **"Tidak cocok"** (tanpa label) bila kecocokannya lebih lemah daripada 95% ulasan
  penelitian: jarak ke pusat klaster K-Means terdekat > persentil 95, kurang dari separuh kata dikenal, atau skor bawaan
  model di bawah persentil 1. Ambang dihitung otomatis dari data penelitian (`core/predictor.py`). Unggahan dataset
  tidak memakai penyaring ini agar hasilnya tetap sama dengan notebook.
- **Jumlah K selain K final** (dari notebook 03) hanya untuk tampilan karena model variasi tidak disimpan; prediksi selalu memakai model final.
- Skor yang ditampilkan adalah keluaran asli model: jarak ke centroid (K-Means), kemiripan kosinus ke centroid (AHC), proporsi bobot topik (NMF), θ (LDA).
- Proyeksi 2D dihitung di ruang W2V_TFIDF (ruang K-Means/AHC); berbeda dari t-SNE di notebook 05 (TF-IDF acuan) dan hanya ilustrasi.
- Warna tema konsisten lintas model (mis. "Verifikasi wajah" selalu ungu di K-Means, NMF, dan LDA).
- Logo dan ikon BCA dipakai untuk keperluan akademik; aplikasi ini tidak berafiliasi dengan BCA.