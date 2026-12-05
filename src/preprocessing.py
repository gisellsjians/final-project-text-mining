"""
preprocessing.py - Modul preprocessing ulasan BCA Mobile (Bahasa Indonesia)
Dipakai bersama oleh notebook (Ines), pemodelan (Indy), evaluasi (Elena), dan Streamlit (Ghisele).

Cache stemming: src/stem_cache.json (dibuat oleh notebook 01, di-commit ke GitHub).

Pemakaian cepat:
    from preprocessing import preprocess, VARIANTS
    preprocess("Gak bisa login!! verivikasi muka gagal terus 😡", VARIANTS["V5"])
"""
import json
import os
import re
import unicodedata
from dataclasses import dataclass, replace

# ----------------------------------------------------------------------------
# 1. Kamus slang / singkatan / typo (disusun dari kosakata dataset BCA Mobile)
# ----------------------------------------------------------------------------
SLANG = {
    # negasi
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "ngak": "tidak", "ngk": "tidak", "tdk": "tidak", "tak": "tidak", "kaga": "tidak",
    "g": "tidak", "gabisa": "tidak bisa", "gajelas": "tidak jelas", "gada": "tidak ada",
    "enggak": "tidak", "engga": "tidak", "nggk": "tidak",
    # kata hubung / fungsi
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "krn": "karena", "karna": "karena", "tp": "tapi", "tpi": "tapi", "jg": "juga",
    "dr": "dari", "dri": "dari", "dlm": "dalam", "sm": "sama", "sma": "sama",
    "klo": "kalau", "kalo": "kalau", "kl": "kalau", "pd": "pada", "sbg": "sebagai",
    "dll": "dan lain lain", "dsb": "dan sebagainya", "tsb": "tersebut",
    # pronomina
    "sy": "saya", "sya": "saya", "gw": "saya", "gua": "saya", "gue": "saya",
    "aku": "saya", "ku": "saya", "lu": "kamu", "km": "kamu",
    # waktu / aspek
    "udh": "sudah", "udah": "sudah", "uda": "sudah", "sdh": "sudah", "dah": "sudah",
    "blm": "belum", "lg": "lagi", "lgi": "lagi", "skrg": "sekarang", "skrng": "sekarang",
    "dlu": "dulu", "tgl": "tanggal", "kmrn": "kemarin", "jd": "jadi", "jdi": "jadi",
    "trs": "terus", "trus": "terus", "mulu": "terus", "terusan": "terus",
    "sampe": "sampai", "smpe": "sampai", "tetep": "tetap", "ttp": "tetap",
    # penguat
    "bgt": "sangat", "bngt": "sangat", "banget": "sangat", "bgtt": "sangat",
    "bener": "benar", "emang": "memang", "doang": "hanya", "cuma": "hanya", "cuman": "hanya",
    "dikit": "sedikit", "abis": "habis", "kayak": "seperti", "kaya": "seperti", "kek": "seperti",
    # tanya
    "knp": "kenapa", "knpa": "kenapa", "knapa": "kenapa", "kenapa": "kenapa",
    "gmn": "bagaimana", "gmna": "bagaimana", "gimana": "bagaimana", "gimna": "bagaimana",
    "apaan": "apa",
    # verba / adjektiva umum
    "bs": "bisa", "bsa": "bisa", "hrs": "harus", "pdhl": "padahal", "pdhal": "padahal",
    "pdahal": "padahal", "pake": "pakai", "pke": "pakai", "dipake": "dipakai",
    "cepet": "cepat", "ilang": "hilang", "males": "malas", "ngirim": "kirim",
    "nunggu": "tunggu", "ngabisin": "habiskan", "nyusahin": "menyusahkan",
    "masukin": "masukkan", "bgus": "bagus", "bagu": "bagus", "mantab": "mantap",
    "mantul": "mantap", "ok": "oke", "okey": "oke", "okeh": "oke", "siip": "oke",
    "ijo": "hijau", "duit": "uang", "rb": "ribu", "org": "orang", "bsk": "besok",
    "makasih": "terimakasih", "terimakasih": "terimakasih", "trimakasih": "terimakasih",
    "thanks": "terimakasih", "thank": "terimakasih", "tks": "terimakasih", "makasi": "terimakasih",
    "terimakasi": "terimakasih", "mksh": "terimakasih", "thx": "terimakasih", "tq": "terimakasih",
    "jobn": "job", "jobs": "job", "trima": "terima", "terimah": "terima",
    # --- patch akhir: slang/typo berfrekuensi tinggi sisa audit data final ---
    "ko": "kok", "koq": "kok", "ni": "ini", "ny": "nya", "tau": "tahu", "dpt": "dapat", "dapet": "dapat",
    "lbh": "lebih", "jgn": "jangan", "ampe": "sampai", "hape": "handphone", "make": "pakai",
    "ngecek": "cek", "nyoba": "coba", "benerin": "perbaiki", "tambahin": "tambah",
    "mbengking": "mbanking", "mbangkin": "mbanking", "best": "terbaik", "fast": "cepat", "simple": "simpel",
    "full": "penuh", "slalu": "selalu", "sllu": "selalu", "kesel": "kesal", "malem": "malam",
    "donk": "dong", "cape": "lelah", "capek": "lelah", "gaada": "tidak ada", "bgs": "bagus",
    "daptar": "daftar", "lgsung": "langsung",
    # istilah domain perbankan / aplikasi
    "mbanking": "mbanking", "mbangking": "mbanking", "mbaking": "mbanking", "bangking": "mbanking",
    "mbca": "mbanking", "apk": "aplikasi", "apl": "aplikasi", "app": "aplikasi",
    "eror": "error", "erorr": "error", "verivikasi": "verifikasi", "verif": "verifikasi",
    "verifkasi": "verifikasi", "vermuk": "verifikasi muka", "permuk": "verifikasi muka",
    "tf": "transfer", "tranfer": "transfer", "trf": "transfer", "rek": "rekening",
    "norek": "nomor rekening", "nomer": "nomor", "no": "nomor", "hp": "handphone",
    "wa": "whatsapp", "tlp": "telepon", "telpon": "telepon", "notif": "notifikasi",
    "instal": "install", "uninstal": "uninstall", "updeat": "update", "diupdate": "update",
    "ngelag": "lag", "lemot": "lambat", "lelet": "lambat", "topup": "top up",
    "log": "login", "relogin": "login", "cs": "customer service",
    "nasaba": "nasabah", "nasabh": "nasabah",
    "dengsn": "dengan", "dengn": "dengan", "dngn": "dengan", "dngan": "dengan", "denga": "dengan",
    # hasil audit stemming: typo/slang yang dirusak stemmer
    "belom": "belum", "blom": "belum", "blum": "belum", "belon": "belum",
    "masi": "masih", "teros": "terus", "pengen": "ingin", "pengin": "ingin", "pingin": "ingin",
    "lainya": "lainnya", "kasian": "kasihan", "seneng": "senang", "kenak": "kena",
    "makai": "pakai", "gemana": "bagaimana", "setalah": "setelah", "setlah": "setelah",
    "lemotnya": "lambat",
    "bnyak": "banyak", "banyk": "banyak", "aja": "saja", "ajah": "saja", "aj": "saja",
    "ndak": "tidak", "nda": "tidak", "kagak": "tidak", "tdak": "tidak", "gausah": "tidak usah",
    "gaperlu": "tidak perlu", "gbs": "tidak bisa",
    "good": "bagus", "gud": "bagus", "great": "bagus", "nice": "bagus", "excellent": "bagus",
}

# ----------------------------------------------------------------------------
# 2. Stopword. Kata NEGASI sengaja TIDAK dimasukkan (tidak, bukan, belum, jangan,
#    kurang, tanpa) karena penting pada ulasan keluhan ("tidak bisa login").
# ----------------------------------------------------------------------------
STOPWORDS_ID = set("""
yang dan di ke dari untuk dengan pada dalam adalah ialah itu ini atau juga karena sebab agar
supaya jika kalau bila apabila maka sehingga tetapi tapi namun sedangkan sementara ketika saat
waktu sebelum setelah sesudah sampai hingga oleh bagi akan telah sudah sedang lagi masih pernah
hanya saja pun lah kah dong deh sih kok kan nih tuh ya yah yaa iya eh oh ah wah loh nah si sang
para saya kami kita anda kamu kalian dia ia mereka beliau ada adanya mau ingin hendak dapat
sangat sekali amat terlalu paling lebih agak cukup semakin makin sering selalu kadang biasanya
semua setiap tiap beberapa banyak sedikit seluruh lain lainnya antara terhadap tentang seperti
sebagai menjadi jadi melalui lewat via apa apakah siapa mana kapan bagaimana kenapa mengapa
berapa dimana sini situ sana begitu begini gitu gini nya sama bersama yaitu yakni buat bikin
kali lalu terus tadi nanti dulu sekarang kemarin hari bulan tahun dll dsb
punya dah toh kok mah lho kek padahal malah
selama sebelumnya ternyata apapun semoga moga melakukan dilakukan lakukan
silahkan silakan pokoknya pokonya sekedar sekadar segini segitu berbagai sebagainya secara
sebenarnya sebenernya setidaknya sebaiknya menurut tersebut terutama terlebih apalah sangatlah
malahan ataupun sebuah sebagian berikut berikutnya seakan
memang job
""".split())

STOPWORDS_EN = set("""the is in to your it very you and of for a an are be this that on with at by my
 so not but can will just have has was were as if""".split()) - {"not"}

# Stopword spesifik domain: kata yang ada di hampir semua ulasan sehingga tidak membedakan topik
STOPWORDS_DOMAIN = {"bca", "mobile", "mbanking", "banking", "aplikasi", "apk", "app", "klikbca",
                    "min", "kak", "halo", "hallo", "admin"}

NEGATIONS = {"tidak", "bukan", "belum", "jangan", "kurang", "tanpa"}

# ----------------------------------------------------------------------------
# 3. Emoji
# ----------------------------------------------------------------------------
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200d\u2190-\u21FF\u2300-\u23FF]+")
POS_EMOJI = set("👍❤😍🙏👌😘🥰👏💙😊😁😀😄🤩💯🔥😃😆🤗💕💖✨⭐🌟")
NEG_EMOJI = set("👎😡😭😤😠🤬😑😞😢😫😩😒🙄😔😖😣💔🤦🤮😱😐😕🥲")

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
MBANKING_RE = re.compile(r"\bm[\s\-\.]?(?:banking|bangking|baking|bankin)\b")
# "no" = nomor (no hp, no rek, no kartu), KECUALI pada frasa Inggris bermakna negasi (no good, no problem, no komen)
NO_NEG_RE = re.compile(r"\bno\b\.?\s+(?=(?:good|bad|problem|comment|komen|koment|komentar|ribet|worry|doubt|way|help|more)\b)")
REDUP_RE = re.compile(r"\b([a-z]{2,})2\b")          # sangat2 -> sangat sangat
TERIMA_KASIH_RE = re.compile(r"\b(?:terima|trima|terimah|trimah|berterima) kasih\b")
REPEAT_RE = re.compile(r"(.)\1{2,}")                  # bagusssss -> bagus


# ----------------------------------------------------------------------------
# 4. Konfigurasi variasi preprocessing
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    name: str = "V0"
    clean: bool = False          # NFKC, URL/mention, simbol, angka, huruf berulang, hapus token 1 huruf
    slang: bool = False          # normalisasi slang/singkatan/typo
    stopword: bool = False       # stopword umum (ID + EN), negasi dipertahankan
    stem: bool = False           # stemming Sastrawi
    domain_stop: bool = False    # stopword domain (bca, aplikasi, mobile, ...)
    emoji_mode: str = "remove"   # "remove" | "token" (emoji -> emojipositif / emojinegatif)
    neg_join: bool = False       # "tidak bisa" -> "tidak_bisa"
    desc: str = ""


VARIANTS = {
    "V0": Config("V0", desc="Baseline: lowercase + split spasi"),
    "V1": Config("V1", clean=True, desc="V0 + cleaning (noise, simbol, angka, emoji, huruf berulang)"),
    "V2": Config("V2", clean=True, slang=True, desc="V1 + normalisasi slang/singkatan"),
    "V3": Config("V3", clean=True, slang=True, stopword=True, desc="V2 + stopword umum (negasi dipertahankan)"),
    "V4": Config("V4", clean=True, slang=True, stopword=True, stem=True, desc="V3 + stemming Sastrawi"),
    "V5": Config("V5", clean=True, slang=True, stopword=True, stem=True, domain_stop=True,
                 desc="V4 + stopword domain (bca, aplikasi, mobile, ...)"),
    "V6": Config("V6", clean=True, slang=True, stopword=True, stem=True, domain_stop=True, emoji_mode="token",
                 desc="V5 + emoji dipertahankan sebagai token polaritas"),
    "V7": Config("V7", clean=True, slang=True, stopword=True, stem=True, domain_stop=True, neg_join=True,
                 desc="V5 + gabung negasi (tidak_bisa, belum_masuk)"),
}


# ----------------------------------------------------------------------------
# 5. Fungsi inti
# ----------------------------------------------------------------------------
_stemmer = None
STEMMER_OK = None  # None = belum dicoba, True/False setelah dicoba


def get_stemmer():
    """Muat Sastrawi sekali saja. Jika tidak terpasang -> None (stemming dilewati + peringatan)."""
    global _stemmer, STEMMER_OK
    if STEMMER_OK is None:
        try:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
            _stemmer = StemmerFactory().create_stemmer()
            STEMMER_OK = True
        except Exception:
            _stemmer, STEMMER_OK = None, False
            print("[PERINGATAN] Sastrawi belum terpasang -> stemming dilewati. Jalankan: pip install Sastrawi")
    return _stemmer


# Cache stemming: {kata: hasil_stem}. Disimpan ke JSON supaya stemming tidak diulang oleh siapa pun.
_STEM_CACHE = {}
STEM_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stem_cache.json")


def load_stem_cache(path=STEM_CACHE_PATH):
    """Muat cache stemming dari JSON (jika ada). Return jumlah entri yang dimuat."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            _STEM_CACHE.update(json.load(f))
    return len(_STEM_CACHE)


def save_stem_cache(path=STEM_CACHE_PATH):
    """Simpan cache ke JSON. Hanya menyimpan jika Sastrawi benar-benar aktif (hindari menyimpan hasil palsu)."""
    if not get_stemmer():
        print("[PERINGATAN] Sastrawi tidak aktif -> cache TIDAK disimpan.")
        return 0
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_STEM_CACHE, f, ensure_ascii=False, indent=0, sort_keys=True)
    return len(_STEM_CACHE)


# Override stemming: kata yang dirusak / dibelokkan maknanya oleh Sastrawi -> bentuk yang dipakai
# (kata kiri TIDAK di-stem oleh Sastrawi, langsung diganti dengan kata kanan).
# Contoh: "jaringan" jadi "jaring" (artinya beda), "perbaiki" jadi "baik" (jadi mirip pujian).
STEM_OVERRIDES = {
    "jaringan": "jaringan",
    "perbaiki": "perbaiki", "diperbaiki": "perbaiki", "perbaikan": "perbaiki",
    "memperbaiki": "perbaiki", "perbaikinya": "perbaiki", "perbaiknya": "perbaiki",
    "pembaruan": "update", "perbarui": "update", "diperbarui": "update", "memperbarui": "update",
    "berhasil": "berhasil", "keberhasilan": "berhasil",
    "perangkat": "perangkat", "pemberitahuan": "pemberitahuan",
    "keterangan": "keterangan", "pengalaman": "pengalaman",
    "bertransaksi": "transaksi", "transaksinya": "transaksi", "transaksi": "transaksi",
    # hasil audit stem_cache (kata sering yang maknanya bergeser)
    "masukan": "masukan",        # masukan (saran) != masuk (login)
    "masukkan": "masukkan",      # perintah "masukkan kode"
    "alasan": "alasan",          # bukan "alas"
    "sebelah": "sebelah",        # bukan "belah"
    "memuaskan": "puas",         # Sastrawi: "muas"
    "berkurang": "berkurang",    # saldo berkurang, jangan jadi "kurang" (negasi)
    "berguna": "berguna",        # pujian, jangan digabung dengan "guna"
    # --- audit lanjutan ---
    "membatu": "bantu",                                   # typo "membantu"
    "perbankan": "perbankan",                             # bukan "perban"
    "tujuan": "tujuan",
    "penarikan": "tarik",                                 # bukan "tari"
    "mengerti": "mengerti", "dimengerti": "mengerti",     # bukan "erti"
    "pengecekan": "cek", "mengecek": "cek",               # bukan "kece"/"ecek"
    "memasukan": "masukkan", "memasukkan": "masukkan",
    "dimasukan": "masukkan", "dimasukkan": "masukkan",
    "pemasukan": "pemasukan",
    "berikan": "beri",                                    # bukan "ikan"
    "terkesan": "kesan",
    "pelanggan": "pelanggan", "perusahaan": "perusahaan", "perusahan": "perusahaan",
    "teratasi": "atasi", "mengatasi": "atasi", "mengatasinya": "atasi", "diatasi": "atasi", "atasi": "atasi",
    "dikasih": "beri",
    "tabungan": "tabungan", "menabung": "tabungan",
    "pembaharuan": "update", "perbaharui": "update", "diperbaharui": "update", "memperbaharui": "update",
    "memperbarui": "update", "perbaikannya": "perbaiki", "perbaikilah": "perbaiki",
    "pengeluaran": "pengeluaran",
    "keterangannya": "keterangan", "jaringannya": "jaringan", "alasannya": "alasan",
    "terasa": "rasa", "berasa": "rasa",
    "setuju": "setuju", "setujui": "setuju", "persetujuan": "setuju", "disetujui": "setuju",
    "terimakasih": "terimakasih",                         # jangan di-stem
    "ketauan": "tahu", "taunya": "tahu", "taulah": "tahu", "ketau": "tahu", "setau": "tahu",
    "perawatan": "rawat", "penjelasanya": "jelas", "dikenali": "kenal", "bersihkan": "bersih",
}


def stem_word(w: str) -> str:
    if w in STEM_OVERRIDES:
        return STEM_OVERRIDES[w]
    if w in _STEM_CACHE:
        return _STEM_CACHE[w]
    st = get_stemmer()
    if st is None:
        return w
    _STEM_CACHE[w] = st.stem(w)
    return _STEM_CACHE[w]


def clean_text(text, emoji_mode="remove"):
    """Tahap cleaning -> string huruf kecil, hanya a-z dan spasi."""
    t = unicodedata.normalize("NFKC", str(text)).lower()   # NFKC: font unik "𝙼𝚞𝚍𝚊𝚑" -> "mudah"
    if emoji_mode == "token":
        t = "".join(f" emojipositif " if c in POS_EMOJI else f" emojinegatif " if c in NEG_EMOJI else c for c in t)
    t = EMOJI_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = NO_NEG_RE.sub("tidak ", t)
    t = MBANKING_RE.sub("mbanking", t)
    t = REDUP_RE.sub(r"\1 \1", t)
    t = t.replace("-", " ").replace("_", " ")
    t = re.sub(r"[^a-z\s]", " ", t)                          # buang angka & tanda baca
    t = REPEAT_RE.sub(r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return TERIMA_KASIH_RE.sub("terimakasih", t)             # "terima kasih" -> 1 token


def _join_negation(tokens):
    out, i = [], 0
    while i < len(tokens):
        if tokens[i] in NEGATIONS and i + 1 < len(tokens) and tokens[i + 1] not in NEGATIONS:
            out.append(f"{tokens[i]}_{tokens[i + 1]}")
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def preprocess_tokens(text, cfg: Config):
    """Kembalikan list token sesuai konfigurasi."""
    if not cfg.clean:
        return str(text).lower().split()
    tokens = clean_text(text, cfg.emoji_mode).split()
    if cfg.slang:
        tokens = [w2 for w in tokens for w2 in SLANG.get(w, w).split()]
    tokens = [w for w in tokens if len(w) > 1]
    stop = set()
    if cfg.stopword:
        stop |= STOPWORDS_ID | STOPWORDS_EN
    if cfg.domain_stop:
        stop |= STOPWORDS_DOMAIN
    if stop:
        tokens = [w for w in tokens if w not in stop]
    if cfg.stem:
        tokens = [stem_word(w) for w in tokens]
        if stop:   # stopword dicek lagi karena hasil stem bisa menjadi stopword (aplikasinya -> aplikasi)
            tokens = [w for w in tokens if w not in stop]
        tokens = [w for w in tokens if len(w) > 1]
    if cfg.neg_join:
        tokens = _join_negation(tokens)
    return tokens


def preprocess(text, cfg: Config = VARIANTS["V5"]):
    """Kembalikan string token dipisah spasi (siap untuk TfidfVectorizer/CountVectorizer)."""
    return " ".join(preprocess_tokens(text, cfg))


def step_by_step(text):
    """Untuk demo: tampilkan hasil tiap tahap pada satu ulasan."""
    return {f"{k} - {v.desc}": preprocess(text, v) for k, v in VARIANTS.items()}
