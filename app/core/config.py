"""Konfigurasi pusat: path, palet warna, dan metadata model.

Semua path dihitung relatif terhadap root repo, jadi aplikasi bisa dijalankan dari folder mana pun
(`streamlit run app/app.py` dari root, atau `cd app && streamlit run app.py`).
"""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent

SRC_DIR = ROOT / "src"
DATA_RAW = ROOT / "data" / "raw" / "dataset_review_bca_mobile_june_2023-may_2024.csv"
DATA_FINAL = ROOT / "data" / "processed" / "bca_prepro_final.csv"
RESULTS = ROOT / "data" / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

ASSETS = APP_DIR / "assets"
IMG = ASSETS / "img"
APP_DATA = ASSETS / "data"
CSS_FILE = ASSETS / "style.css"

# ---------------------------------------------------------------- palet
COLORS = {
    "navy": "#0B315B",
    "blue": "#0066B3",
    "royal": "#1677D2",
    "sky": "#79BCEB",
    "light": "#EAF4FF",
    "bg": "#F5F8FC",
    "teal": "#20A99A",
    "purple": "#8975D5",
    "orange": "#F2A65A",
    "green": "#43A67B",
    "text": "#19324D",
    "muted": "#75869A",
    "border": "#E3ECF6",
    "slate": "#4F6B8A",
    "gray": "#A9B6C6",
    "red": "#D9625B",
}

SENTIMENT_COLORS = {"negatif": "#D9625B", "netral": "#A9B6C6", "positif": "#43A67B"}

# Warna tema dibuat KONSISTEN lintas model: tema yang sama (mis. "Verifikasi wajah") selalu
# berwarna sama di K-Means, AHC, NMF, dan LDA. Kunci dicocokkan ke nama cluster (huruf kecil).
THEME_COLORS = [
    ("verifikasi", COLORS["purple"]),
    ("otp", COLORS["orange"]),
    ("saldo", COLORS["royal"]),
    ("pujian", COLORS["green"]),
    ("indikator", COLORS["teal"]),
    ("layanan bank", COLORS["sky"]),
    ("layanan &", "#B48ED8"),
    ("autentikasi", "#6F86A3"),
    ("gangguan", "#5B7FA6"),
    ("akses", COLORS["slate"]),
    ("error", COLORS["slate"]),
    ("campuran", COLORS["gray"]),
]
FALLBACK_PALETTE = [COLORS[c] for c in ("royal", "teal", "purple", "orange", "green", "sky", "slate", "navy")] + [
    "#B48ED8", "#E3B04B", "#5FB6C9", "#8FA9C4", "#7BC4A4", "#C9A27E", "#6E8FD8"]

# ---------------------------------------------------------------- model
# Metadata deskriptif saja; parameter yang sebenarnya dibaca dari data/results/konfigurasi_terbaik.json.
MODEL_META = {
    "K-Means": {"jenis": "Clustering", "file": "kmeans.joblib", "representasi": "W2V_TFIDF",
                 "unit": "Klaster", "ruang_2d": True},
    "AHC": {"jenis": "Clustering", "file": "ahc_centroids.joblib", "representasi": "W2V_TFIDF",
            "unit": "Klaster", "ruang_2d": True},
    "NMF": {"jenis": "Topic Modeling", "file": "nmf.joblib", "representasi": "TF-IDF",
            "unit": "Topik", "ruang_2d": False},
    "LDA": {"jenis": "Topic Modeling", "file": "lda.joblib", "representasi": "BoW",
            "unit": "Topik", "ruang_2d": False},
}
MODELS_BY_TYPE = {"Clustering": ["K-Means", "AHC"], "Topic Modeling": ["NMF", "LDA"]}

PREPRO_VARIANT = "V5"      # sama dengan data latih (README: bca_prepro_final.csv = V5)
MIN_TOKENS = 3             # sama dengan notebook 02-05
TEXT_MAX_CHARS = 1000
