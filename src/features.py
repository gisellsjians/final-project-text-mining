"""
features.py  --  Representasi teks / ekstraksi fitur (bagian Elena)

Satu tempat untuk semua konfigurasi ekstraksi fitur supaya Indy (pemodelan)
dan Ghisele (Streamlit) memakai konfigurasi yang PERSIS sama dengan notebook
02_fitur_elena.ipynb.

Pemakaian:
    import sys; sys.path.append("../src")
    from features import build_features, REPRESENTATIONS
    X, tf = build_features(texts, "TFIDF_maxdf")   # fit di data latih
    X_new = tf.transform(new_texts)                 # untuk data baru (Streamlit)
"""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

SEED = 42

# nama -> deskripsi singkat (dipakai di tabel laporan)
REPRESENTATIONS = {
    "BoW":          "Bag of Words (frekuensi mentah), unigram, min_df=5",
    "TFIDF":        "TF-IDF sublinear, unigram, min_df=5",
    "TFIDF_maxdf":  "TF-IDF sublinear, unigram, min_df=5, max_df=0.15",
    "TFIDF_bigram": "TF-IDF sublinear, unigram+bigram, min_df=5",
    "LSA":          "TF-IDF (unigram) -> TruncatedSVD 100 komponen -> L2 normalisasi",
    "LSA_maxdf":    "TF-IDF (max_df=0.15) -> TruncatedSVD 100 komponen -> L2 normalisasi",
    "W2V_TFIDF":    "Word2Vec skip-gram (dilatih di korpus ini), rata-rata berbobot TF-IDF",
}


class LSAVectorizer:
    """TF-IDF + TruncatedSVD + L2 normalisasi, dengan API fit_transform/transform."""

    def __init__(self, n_components=100, **tfidf_kw):
        self.tfidf = TfidfVectorizer(**tfidf_kw)
        self.svd = TruncatedSVD(n_components, random_state=SEED)

    def fit_transform(self, texts):
        return normalize(self.svd.fit_transform(self.tfidf.fit_transform(texts)))

    def transform(self, texts):
        return normalize(self.svd.transform(self.tfidf.transform(texts)))

    def get_feature_names_out(self):
        return self.tfidf.get_feature_names_out()


class W2VTfidfVectorizer:
    """Rata-rata vektor Word2Vec tiap dokumen, dibobot TF-IDF, lalu L2 normalisasi."""

    def __init__(self, vector_size=100, window=5, min_count=5, epochs=20, **tfidf_kw):
        self.tfidf = TfidfVectorizer(**tfidf_kw)
        self.kw = dict(vector_size=vector_size, window=window, min_count=min_count,
                       sg=1, epochs=epochs, workers=1, seed=SEED)

    def fit_transform(self, texts):
        from gensim.models import Word2Vec          # impor di sini: gensim hanya perlu bila dipakai
        self.w2v = Word2Vec([t.split() for t in texts], **self.kw)
        X = self.tfidf.fit_transform(texts)
        vocab = self.tfidf.get_feature_names_out()
        dim = self.kw["vector_size"]
        self.E = np.zeros((len(vocab), dim))
        for i, w in enumerate(vocab):
            if w in self.w2v.wv.key_to_index:
                self.E[i] = self.w2v.wv[w]
        return normalize(X @ self.E)

    def transform(self, texts):
        return normalize(self.tfidf.transform(texts) @ self.E)

    def get_feature_names_out(self):
        return self.tfidf.get_feature_names_out()


def make_vectorizer(name):
    """Buat objek vectorizer (belum di-fit) sesuai nama di REPRESENTATIONS."""
    if name == "BoW":
        return CountVectorizer(min_df=5)
    if name == "TFIDF":
        return TfidfVectorizer(min_df=5, sublinear_tf=True)
    if name == "TFIDF_maxdf":
        return TfidfVectorizer(min_df=5, max_df=0.15, sublinear_tf=True)
    if name == "TFIDF_bigram":
        return TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True)
    if name == "LSA":
        return LSAVectorizer(100, min_df=5, sublinear_tf=True)
    if name == "LSA_maxdf":
        return LSAVectorizer(100, min_df=5, max_df=0.15, sublinear_tf=True)
    if name == "W2V_TFIDF":
        return W2VTfidfVectorizer(min_df=5, sublinear_tf=True)
    raise ValueError(f"Representasi tidak dikenal: {name}. Pilihan: {list(REPRESENTATIONS)}")


def build_features(texts, name):
    """Fit vectorizer pada `texts` lalu kembalikan (matriks fitur, vectorizer)."""
    vec = make_vectorizer(name)
    return vec.fit_transform(list(texts)), vec
