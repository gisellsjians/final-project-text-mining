# 02 – Representasi Teks & Evaluasi Clustering
**Proyek:** Text Clustering ulasan BCA Mobile (Juni 2023 – Mei 2024)
**Tahapan:** Representasi teks / ekstraksi fitur · Evaluasi dan analisis hasil
**Skenario pengujian:** Perbandingan metode ekstraksi fitur

## Alur notebook

| Bagian | Isi | Termasuk |
|---|---|---|
| 1–2 | Konfigurasi dan data | Persiapan |
| 3 | Penjelasan + pembangunan 4 representasi teks | **Jobdesc: representasi / ekstraksi fitur** |
| 4 | Penjelasan + fungsi 6 metrik evaluasi (diverifikasi pada contoh di slide) | **Jobdesc: evaluasi** |
| 5–7 | Perbandingan 4 representasi, kata teratas, penamaan cluster, tabel kontingensi | **Skenario: perbandingan metode ekstraksi** |
| 8–9 | Variasi dimensi LSA; catatan setelan (L2 pada BoW, `max_df` pada TF-IDF) | Skenario (pendukung) |
| 10 | Lampiran: variasi tambahan di `features.py` (TF-IDF bigram, LSA+`max_df`) | Lampiran |
| 11–12 | Menyimpan hasil, analisis dan kesimpulan | Hasil |

## Clustering itu apa, dan kenapa representasi menentukan?
Text clustering adalah pengelompokan dokumen yang isinya mirip **tanpa label** (unsupervised: tidak ada data latih/uji, tidak ada "jawaban benar"). Hasilnya **sangat bergantung pada ukuran kemiripan**, yaitu bagaimana teks diubah menjadi angka. Karena itu skenario kita menguji **4 cara representasi dengan algoritma dan parameter dikunci sama** (K-Means, K=8), sehingga perbedaan hasil hanya berasal dari representasinya.

Alur kerja text clustering (materi): **dokumen → praproses → representasi (TF-IDF) → reduksi dimensi (LSA, opsional) → clustering (K-Means / AHC) → evaluasi & penamaan cluster.** Praproses sudah selesai (notebook 01). Notebook ini mengerjakan tahap representasi dan evaluasi; algoritma/tuning dikerjakan di notebook pemodelan (03).

> **Hubungan dengan notebook 03 (pemodelan).** Representasi di sini dibangun dengan `src/features.py` yang **sama dan tidak diubah**, sehingga `BoW` (frekuensi mentah, dipakai LDA), `TFIDF` (dipakai NMF), dan `W2V_TFIDF` (dipakai K-Means dan AHC) identik dengan yang dipakai pemodelan. Data juga sama (15.149 ulasan: V5, `n_tokens ≥ 3`, setelah 35 ulasan tanpa kata di kosakata dibuang), sehingga `doc_id` cocok dengan `label_model.csv`. Normalisasi L2 untuk BoW **hanya dilakukan di notebook ini** untuk perbandingan K-Means; matriks BoW milik `features.py` tetap mentah.

> **Label sentimen** berasal dari rating, **bukan** dari isi teks. Ia **tidak dipakai saat clustering**, hanya untuk menafsirkan cluster (seperti label aspek pada studi kasus di materi).

---

## 3. Representasi teks / ekstraksi fitur (jobdesc)

Setiap representasi dijelaskan dengan urutan **pengertian → alur kerja → penerapan di project ini**. Urutannya mengikuti alur ide: *frekuensi → pembobotan → reduksi dimensi → makna kata*; tiap langkah memperbaiki kelemahan langkah sebelumnya.

### 3.1 Bag of Words (BoW) *(baseline, tambahan)*
**Pengertian.** Dokumen dinyatakan sebagai vektor yang berisi jumlah kemunculan tiap kata di kosakata. Urutan kata diabaikan, dan semua kata dianggap sama penting.
**Alur kerja.** (1) bangun kosakata dari seluruh ulasan, hanya kata yang muncul di ≥ 5 dokumen (`min_df=5`); (2) hitung frekuensi tiap kata di tiap ulasan.
**BoW mentah vs BoW + L2.** `features.py` menyimpan BoW sebagai **frekuensi mentah** karena itulah masukan yang dibutuhkan LDA (model hitungan kata) di notebook pemodelan. Untuk perbandingan dengan K-Means, matriks mentah itu **dinormalisasi L2 di notebook ini** (`normalize(X)`), jadi alurnya: *BoW mentah → disimpan untuk LDA → dinormalisasi L2 hanya untuk perbandingan clustering*. Alasannya: menurut materi, pada vektor satuan jarak Euclidean berhubungan langsung dengan cosine (‖a−b‖² = 2(1−cos(a,b))), sehingga K-Means setara dengan clustering berbasis cosine. Tanpa L2, ulasan panjang menjauh dari ulasan pendek hanya karena panjangnya. TF-IDF, LSA, dan Word2Vec sudah ternormalisasi, jadi BoW disamakan agar adil (dibuktikan di bagian 9).
**Penerapan di project ini.** BoW dijadikan *baseline*: representasi paling sederhana, pembanding untuk melihat apa yang ditambahkan oleh pembobotan dan reduksi dimensi.
**Kelemahan yang diantisipasi.** Kata sangat umum (`tidak`, `bisa`, muncul di ±46% dan ±29% ulasan) ikut mendominasi.

### 3.2 TF-IDF *(materi)*
**Pengertian.** Pembobotan kata: kata yang sering muncul di sebuah dokumen tetapi jarang di dokumen lain mendapat bobot besar; kata yang ada di hampir semua dokumen mendapat bobot kecil. Rumus materi: **w(t,d) = tf(t,d) · log(N / df(t))**.
**Alur kerja.** (1) hitung tf tiap kata per dokumen; (2) hitung df (jumlah dokumen yang memuat kata) dan kalikan dengan log(N/df); (3) normalisasi L2; (4) kemiripan antar dokumen diukur dengan cosine.
**Penerapan di project ini.** `TfidfVectorizer(min_df=5, sublinear_tf=True)` (setelan di `features.py`, dipakai juga oleh NMF di notebook pemodelan). Dua hal berbeda dari rumus slide dan perlu disebut: scikit-learn memakai versi *smooth* dari idf, dan `sublinear_tf` memakai 1+log(tf) sebagai pengganti tf mentah; konsep pembobotannya sama. TF-IDF menurunkan bobot `tidak`/`bisa`, tetapi tiap kata masih diperlakukan terpisah (`otp` dan `kode` dianggap tidak berhubungan) dan dimensinya besar (±1,8 ribu).

### 3.3 LSA = TF-IDF + reduksi dimensi SVD *(materi)*
**Pengertian.** Latent Semantic Analysis menguraikan matriks dokumen–term A ≈ U·Σ·Vᵀ dengan SVD, lalu hanya menyimpan *r* nilai singular terbesar. Ribuan kata diringkas menjadi *r* "topik laten"; kata yang sering muncul bersama berkontribusi ke dimensi yang sama. Menurut materi, reduksi dimensi sering memperbaiki hasil K-Means pada teks pendek.
**Alur kerja.** (1) bentuk TF-IDF; (2) `TruncatedSVD` ke *r* dimensi; (3) normalisasi L2 hasilnya (agar K-Means ≈ cosine).
**Penerapan di project ini.** *r* = 100 sebagai nilai utama (dosen memakai 50 dan 100; tugas di materi meminta rentang 50–200). Variasi 50/100/200 diuji di bagian 9.

### 3.4 Word2Vec + TF-IDF *(tambahan, di luar materi)*
**Pengertian.** Word2Vec memberi tiap kata sebuah vektor padat (di sini 100 dimensi) yang dipelajari dari konteks sekitarnya: kata yang dipakai dalam konteks serupa (`otp` dan `kode`) berdekatan. Dokumen dinyatakan sebagai rata-rata vektor katanya.
**Alur kerja.** (1) latih Word2Vec skip-gram (20 epoch) pada seluruh ulasan; (2) tiap dokumen = rata-rata vektor kata, **dibobot TF-IDF** supaya kata penting lebih berpengaruh; (3) normalisasi L2.
**Penerapan di project ini.** Dipilih untuk menjawab kelemahan TF-IDF/LSA yang hanya melihat kata, bukan kedekatan makna, khususnya pada ulasan pendek dengan banyak variasi tulisan (`otp`, `kode`, `otpnya`). **Catatan:** Word2Vec tidak diajarkan di materi (materi hanya menyebut embedding pada BERTopic), dan dilatih pada korpus kecil (±15 ribu ulasan), bukan embedding pra-latih. Posisinya sebagai *metode tambahan*.

### Mengapa 4 representasi utama?
`features.py` menyediakan 7 representasi. Empat dipilih sebagai perbandingan utama agar tiap baris mewakili satu ide yang jelas. Tiga lainnya (TF-IDF `max_df`, TF-IDF bigram, LSA+`max_df`) adalah variasi dari induknya atau gabungan dua variasi sekaligus, sehingga diuji terpisah: `max_df` di bagian 9, bigram dan LSA+`max_df` di lampiran (bagian 10).

---

## 4. Metrik evaluasi (jobdesc)

Karena clustering tidak punya label jawaban, tidak ada satu angka tunggal seperti akurasi. Dipakai **6 metrik dengan peran berbeda**, ditentukan *sebelum* melihat hasil agar tidak memilih metrik yang menguntungkan:

| Peran | Metrik | Sumber |
|---|---|---|
| **Utama** | Silhouette (cosine) | Materi |
| **Utama** | Clustering Index (intra/inter similarity) | Materi |
| **Pendukung** | Topic coherence (NPMI) | Materi (konsep); NPMI = salah satu jenisnya |
| **Pendukung** | Stabilitas (ARI antar seed) | Tambahan |
| **Diagnostik** | ARI dan purity terhadap sentimen + tabel kontingensi | Materi |
| **Info** | Ukuran cluster terbesar (%) | Tambahan (kolom informasi) |
| **Kualitatif** | Kata teratas dan penamaan cluster | Materi |

### 4.1 Silhouette
**Pengertian.** Untuk tiap dokumen *i*: s(i) = (b(i) − a(i)) / max{a(i), b(i)}, dengan a = rata-rata jarak ke anggota cluster sendiri dan b = rata-rata jarak ke cluster tetangga terdekat. Rentang −1 sampai 1; makin besar makin baik.
**Alur.** hitung a dan b tiap dokumen (jarak cosine) → s(i) → rata-ratakan seluruh dokumen.
**Penerapan.** Dihitung pada **seluruh** dokumen. Di materi, silhouette ulasan hotel 0,080 dan mobil 0,111, jadi nilai rendah (<0,15) wajar untuk teks. **Keterbatasan:** dihitung di ruang fitur masing-masing (±1,8 ribu dimensi vs 100), sehingga perbandingan antar-representasi hanya indikatif.

### 4.2 Intra/inter-cluster similarity dan Clustering Index (CI)
**Pengertian.** *Intra* = rata-rata kemiripan cosine pasangan dokumen **dalam** cluster (dimaksimalkan); *inter* = rata-rata kemiripan pasangan **lintas** cluster (diminimalkan). CI = rata-rata harmonik keduanya: **CI = 2·intra·(1−inter) / (intra + 1 − inter)**; makin tinggi makin baik.
**Alur.** untuk tiap cluster hitung rata-rata kemiripan pasangan dokumen → rata-ratakan antar-cluster (intra) → rata-rata kemiripan semua pasangan lintas cluster (inter) → CI.
**Penerapan.** Fungsi dihitung secara efisien lewat jumlah vektor tiap cluster (tanpa membentuk matriks N×N) dan **diverifikasi pada contoh enam dokumen di slide** (bagian 4.6). Keterbatasan sama dengan silhouette (bergantung pada ruang fitur).

### 4.3 Topic coherence (NPMI)
**Pengertian.** Mengukur apakah kata-kata teratas sebuah cluster memang saling berkaitan (sering muncul bersama), sebagai ukuran kemasukakalan topik. NPMI untuk pasangan kata (i,j): log(P(i,j) / (P(i)·P(j))) / (−log P(i,j)), rentang −1 sampai 1; makin tinggi makin koheren.
**Alur.** ambil 10 kata teratas tiap cluster → hitung NPMI untuk semua 45 pasangan berdasar ko-kemunculan di dokumen → rata-ratakan per cluster dan antar-cluster.
**Penerapan.** Agar adil antar-representasi, **kata teratas dipilih dengan cara yang sama** (rata-rata TF-IDF dokumen di cluster dikurangi rata-rata seluruh korpus) dan ko-kemunculan dihitung dari seluruh korpus. *Catatan:* untuk Word2Vec, korpus ini juga tempat ia dilatih, sehingga ada kemungkinan sedikit keuntungan.

### 4.4 Stabilitas (ARI antar seed)
**Pengertian.** K-Means bergantung pada pusat awal acak dan hanya mencapai optimum lokal (materi). Hasil yang berubah tiap dijalankan sulit dipercaya.
**Alur.** jalankan K-Means 5 kali dengan seed berbeda (`n_init=1`) → hitung Adjusted Rand Index untuk tiap pasangan hasil → rata-ratakan (1 = identik, ≈0 = acak).
**Penerapan.** Menunjukkan seberapa kuat struktur cluster pada tiap representasi. Stabil belum tentu bermakna, jadi ini metrik pendukung.

### 4.5 ARI, purity, dan tabel kontingensi terhadap sentimen *(diagnostik)*
**Pengertian.** *Purity* = proporsi anggota yang berlabel mayoritas di tiap cluster. *ARI* = kesepakatan pasangan dokumen antara cluster dan label, dikoreksi kebetulan (1 = sama persis, ≈0 = acak). *Tabel kontingensi* = cluster × label.
**Alur.** silangkan cluster dengan sentimen → purity dan ARI → baca tabel.
**Penerapan.** Sentimen **bukan topik**, jadi ini **bukan skor kualitas**. Fungsinya diagnostik: nilai tinggi berarti cluster hanya memisahkan keluhan vs pujian. **Purity harus dibaca bersama baseline** (jika semua dokumen dimasukkan ke satu cluster purity sudah = proporsi kelas mayoritas, di sini ±64% negatif), dan purity naik sendiri bila jumlah cluster diperbesar (materi).

### 4.6 Kata teratas dan penamaan cluster *(kualitatif)*
**Pengertian & alur.** Nama cluster diberikan dari kata teratasnya (materi). Angka bisa menipu, jadi isi cluster selalu dibaca.
**Penerapan.** Penamaan dibantu kamus topik domain (OTP, saldo, indikator, dst.): cluster diberi nama topik yang paling banyak beririsan dengan 10 kata teratasnya. Cluster yang lebih besar dari 25% data diberi nama "Campuran (cluster besar)" (materi: cluster besar campuran layak di-cluster ulang), dan bila tidak ada topik yang cukup cocok diberi "Campuran/umum". Kata teratas selalu ditampilkan di samping nama untuk dicek manual.

---

## 12. Analisis dan kesimpulan

**Setelan:** K-Means (k-means++, n_init=10, K=8, seed 42) untuk semua representasi, V5 dengan `n_tokens ≥ 3` dan 35 ulasan tanpa kata di kosakata dibuang: **15.149 ulasan**, sama dengan notebook pemodelan (03). Baseline purity sentimen (semua ulasan di satu cluster) = 0,642. Setelan K-Means ini disamakan untuk semua representasi dan **bukan** konfigurasi terbaik hasil tuning di notebook 03.

| Representasi | Silhouette | CI | NPMI | Stabilitas (ARI) | ARI sentimen | Purity | Cluster terbesar |
|---|---|---|---|---|---|---|---|
| BoW + L2 | 0,074 | 0,388 | 0,121 | 0,613 | 0,025 | 0,713 | 30,8% |
| TF-IDF | 0,036 | 0,261 | 0,173 | 0,546 | 0,004 | 0,695 | 42,5% |
| LSA (100) | 0,095 | 0,394 | 0,166 | 0,506 | 0,026 | 0,713 | 32,3% |
| **Word2Vec + TF-IDF** | **0,132** | **0,554** | **0,187** | **0,872** | 0,077 | 0,760 | **16,0%** |

### Temuan
1. **Word2Vec + TF-IDF terbaik pada semua metrik utama dan pendukung** (silhouette, CI, NPMI, stabilitas) dan cluster-nya paling seimbang (terbesar 16,0% vs 31–43%). Ia memisahkan *Gangguan & maintenance* dan *Layanan bank & CS* yang pada tiga representasi lain tidak muncul sebagai cluster sendiri (tercampur di cluster besar), di samping topik yang muncul di semua representasi (saldo, OTP/pulsa, indikator, verifikasi wajah, login/update, pujian).
2. **Keunggulan angka Word2Vec perlu dibaca hati-hati.** Silhouette dan CI dihitung di ruang fitur masing-masing. Rata-rata vektor Word2Vec padat dan semua dokumen cenderung saling mirip (inter-similarity 0,517 vs 0,03–0,06 pada tiga representasi lain), sehingga nilai-nilai itu ikut terdorong naik oleh bentuk ruangnya. NPMI dihitung pada korpus yang sama dengan tempat Word2Vec dilatih. Penguat yang lebih independen adalah kata teratas dan tabel kontingensi (bagian 6–7).
3. **BoW + L2, TF-IDF, dan LSA tidak ada yang jelas unggul atas yang lain.** LSA terbaik di silhouette dan CI (0,095 / 0,394) tetapi NPMI-nya di bawah TF-IDF (0,166 vs 0,173); BoW + L2 paling stabil (0,613) tetapi NPMI terendah (0,121); TF-IDF NPMI tertinggi tetapi silhouette dan CI terendah serta cluster campuran terbesar (42,5%). Ketiganya menyisakan satu cluster campuran besar (31–43% data). Selisihnya kecil dibanding sensitivitas K-Means terhadap inisialisasi dan data, sehingga tidak ditafsirkan sebagai perbedaan nyata.
4. **Normalisasi L2 pada BoW memperbaiki sebagian metrik saja** (bagian 9): silhouette naik dari −0,020 menjadi 0,074, cluster terbesar turun dari 39,8% menjadi 30,8%, stabilitas naik dari 0,546 menjadi 0,613. Namun CI (0,401 → 0,388) dan NPMI (0,136 → 0,121) sedikit turun. Jadi L2 penting agar perbandingan K-Means adil, tetapi tidak membuat BoW unggul.
5. **Dimensi LSA tidak terbukti mengubah kualitas topik** (bagian 8). Silhouette dan CI turun saat dimensi naik (50: 0,136 / 0,475; 100: 0,095 / 0,394; 200: 0,068 / 0,322), kemungkinan karena ruang yang makin renggang. NPMI hampir datar (0,172; 0,166; 0,165) dan stabilitas tidak menunjukkan pola (0,510; 0,506; 0,580). LSA-50 memberi cluster terbesar paling kecil (25,4% vs 32–34%), tetapi nilai silhouette dan CI tidak sebanding antar-dimensi. LSA-100 dipertahankan sebagai nilai utama (sejalan dengan studi kasus di materi).
6. **`max_df` tidak memperbaiki cluster pada K-Means K=8** (bagian 9). NPMI justru turun (0,173 tanpa `max_df` → 0,159 untuk 0,4 → 0,143 untuk 0,15) dan silhouette hampir tidak berubah (0,036–0,039). `max_df=0,15` membuat cluster terbesar membengkak menjadi 50,0%; `max_df=0,4` memberi stabilitas lebih tinggi (0,667) dan cluster terbesar sedikit lebih kecil (39,4%), tetapi dengan NPMI dan CI lebih rendah. Dugaan di catatan tim bahwa `max_df=0,15` menghasilkan cluster lebih berbasis topik tidak terbukti pada setelan ini.
7. **Dua variasi tambahan di `features.py` tidak lebih baik** (lampiran, bagian 10): TF-IDF bigram lebih rendah daripada TF-IDF di silhouette, CI, dan NPMI (0,025 / 0,172 / 0,160), dan LSA+`max_df` memiliki cluster terbesar 44,3% (LSA-100: 32,3%) dengan NPMI 0,160 (LSA-100: 0,166). Ini mendukung keputusan tidak memasukkannya ke perbandingan utama.
8. **Cluster tidak sekadar memisahkan keluhan dan pujian.** ARI terhadap sentimen sangat rendah (0,004 sampai 0,077) dan purity (0,695–0,760) hanya sedikit di atas baseline 0,642. Tabel kontingensi menunjukkan cluster pujian 93–95% positif, cluster topik masalah (OTP/pulsa, saldo, indikator, verifikasi wajah, login/update, gangguan) 63–87% negatif (63% hanya pada satu cluster kecil berisi 172 ulasan), cluster besar campuran 54–57% negatif, dan *Layanan bank & CS* pada Word2Vec bercampur (50% negatif, 40% positif). Purity dan ARI di sini adalah diagnostik, bukan skor kualitas.

### Kesimpulan untuk skenario perbandingan metode ekstraksi
**Word2Vec + TF-IDF direkomendasikan sebagai representasi utama.** LSA-100 dipertahankan sebagai pembanding karena sesuai materi, bukan karena jelas unggul atas TF-IDF dan BoW. Pilihan ini sejalan dengan notebook pemodelan (K-Means dan AHC memakai `W2V_TFIDF`). TF-IDF dan BoW tetap relevan sebagai baseline dan sebagai masukan model yang membutuhkan nilai non-negatif (NMF memakai TF-IDF; LDA memakai BoW mentah).

### Keterbatasan
- Semua hasil berasal dari **K-Means dengan K=8 dan satu setelan**. Peringkat dapat berubah pada algoritma atau K lain.
- **Stabilitas dihitung dari lima seed pada satu data dan cukup sensitif**; selisih stabilitas antar-representasi (kecuali pola umum) tidak ditafsirkan. K-Means sendiri sensitif terhadap inisialisasi, sehingga peringkat di antara BoW + L2, TF-IDF, dan LSA bisa bergeser bila data atau seed berubah.
- Tidak ada label topik, sehingga evaluasi memakai metrik proksi; sentimen dari rating bukan topik.
- Silhouette dan CI tidak sepenuhnya sebanding antar-representasi (poin 2), dan NPMI mungkin menguntungkan Word2Vec.
- Word2Vec dilatih pada korpus kecil (±15 ribu ulasan), bukan embedding pra-latih, dan tidak diajarkan di materi.
- Kamus penamaan cluster disusun manual dari kosakata dataset ini.
- Hasil dapat berbeda tipis antar-mesin (versi library, BLAS, dan `PYTHONHASHSEED` pada gensim).
