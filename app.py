import os
import sys
import warnings

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from gradcam import (
    DEFAULT_ALPHA,
    DEFAULT_COLORMAP,
    compute_gradcam,
    create_colorbar_strip,
    create_gradcam_overlay,
    summarize_gradcam_focus,
)

warnings.filterwarnings("ignore")


# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="OvarAI — Skrining Kista Ovarium",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_DIR = os.path.join(_APP_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

REQUIRED_MODEL_FILES = [
    "best_s1_vgg16_glcm.keras",
    "best_s2_resnet_glcm.keras",
    "glcm_scaler.pkl",
]


def _get_secret(key: str, default=None):
    """Ambil secret dari st.secrets secara aman dengan fallback environment variable."""
    try:
        val = st.secrets.get(key, None)
        if val:
            return val
    except Exception:
        pass
    return os.environ.get(key, default)


_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _is_valid_local_file(path: str) -> bool:
    """Pastikan file ada, tidak kosong, dan bukan file pointer teks Git LFS."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(len(_GIT_LFS_POINTER_PREFIX))
        if head == _GIT_LFS_POINTER_PREFIX:
            return False
    except OSError:
        return False
    return True


@st.cache_resource(show_spinner=False)
def download_models_from_hf():
    """Download model dari HF Hub hanya jika file belum ada atau masih berupa pointer Git LFS."""
    missing_files = [
        fname for fname in REQUIRED_MODEL_FILES
        if not _is_valid_local_file(os.path.join(MODEL_DIR, fname))
    ]

    # Local-first: lewati HF Hub jika seluruh file model sudah valid di folder models/
    if not missing_files:
        return True

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        st.error(
            "❌ Package `huggingface_hub` tidak terinstall. Tambahkan ke `requirements.txt` "
            "atau letakkan file model secara manual di folder `models/`."
        )
        st.stop()

    token   = _get_secret("HF_TOKEN")
    repo_id = _get_secret("HF_REPO")

    if not repo_id:
        missing_list = "\n".join(f"- `{fname}`" for fname in missing_files)
        st.error(
            "❌ File model belum lengkap di folder `models/` dan `HF_REPO` tidak ditemukan "
            "di Streamlit Secrets maupun environment variable."
        )
        st.markdown(
            f"**File yang belum ditemukan / belum valid:**\n{missing_list}\n\n"
            "**Pilih salah satu solusi:**\n"
            "1. Letakkan file model secara manual di folder `models/`, **atau**\n"
            "2. Buat `.streamlit/secrets.toml` berisi `HF_REPO = \"username/nama-repo\"` "
            "(dan `HF_TOKEN = \"hf_...\"` jika repo bersifat private)."
        )
        st.stop()

    progress = st.empty()
    total_missing = len(missing_files)
    for i, fname in enumerate(missing_files, start=1):
        progress.info(f"⏬ Mengunduh `{fname}` dari Hugging Face... ({i}/{total_missing})")
        dest = os.path.join(MODEL_DIR, fname)
        if os.path.isfile(dest) and not _is_valid_local_file(dest):
            try:
                os.remove(dest)
            except OSError:
                pass
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                local_dir=MODEL_DIR,
                token=token,
            )
        except Exception as e:
            progress.empty()
            st.error(f"❌ Gagal download `{fname}`: {e}")
            st.stop()

    progress.empty()
    return True


# Jalankan pengecekan / download saat startup
download_models_from_hf()

# ── CSS Custom (WCAG 2.2 Level AA Compliant) ───────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@400;500;600;700&display=swap');

:root {
    --teal:          #0f766e;   /* 5.47:1 dengan #ffffff */
    --teal-dk:       #115e59;   /* 7.58:1 dengan #ffffff */
    --teal-deep:     #134e4a;   /* 9.48:1 dengan #ffffff */
    --teal-lt:       #ccfbf1;   /* 6.73:1 dengan --teal-dk */
    --cream:         #fdfcfb;
    --slate:         #0f172a;   /* 17.42:1 pada --cream */
    --muted:         #475569;   /* 7.58:1 pada #ffffff, 7.27:1 pada #f0fdfa */
    --border:        #cbd5e1;
    --border-strong: #64748b;   /* >= 3:1 non-text contrast */
    --ok-bg:         #d1fae5;
    --ok-fg:         #065f46;   /* 6.78:1 */
    --ok-bd:         #047857;
    --warn-bg:       #fef3c7;
    --warn-fg:       #78350f;   /* 8.15:1 */
    --warn-bd:       #b45309;   /* 4.73:1 */
    --info-bg:       #e0f2fe;
    --info-fg:       #075985;   /* 7.30:1 */
    --info-bd:       #0369a1;
    --focus-ring:    #0f766e;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--slate);
    line-height: 1.55;
}

/* Pertahankan header Streamlit agar tombol sidebar tetap aksesibel (SC 1.4.10 & 2.1.1) */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    padding-top: 1.25rem;
    max-width: 1140px;
}

/* ── Skip link (WCAG 2.2 SC 2.4.1 Bypass Blocks) ── */
.skip-link {
    position: absolute;
    left: -9999px;
    top: 0;
    z-index: 9999;
    background: var(--teal-deep);
    color: #ffffff !important;
    padding: 0.75rem 1.25rem;
    border-radius: 0 0 8px 0;
    font-weight: 600;
    text-decoration: none;
}
.skip-link:focus {
    left: 0;
    outline: 3px solid #ffffff;
    outline-offset: -3px;
}

/* ── Focus indicator kuat (WCAG 2.2 SC 2.4.7, 2.4.11, 2.4.13) ── */
a:focus-visible,
button:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
summary:focus-visible,
[tabindex]:focus-visible,
[role="button"]:focus-visible,
[role="combobox"]:focus-visible,
[role="tab"]:focus-visible {
    outline: 3px solid var(--focus-ring) !important;
    outline-offset: 2px !important;
    box-shadow: 0 0 0 5px rgba(15, 118, 110, 0.22) !important;
}

/* ── Target size minimum >= 44px (melampaui WCAG 2.2 SC 2.5.8 24x24px) ── */
.stButton > button,
div[data-testid="stExpander"] summary,
div[data-baseweb="select"] > div,
div[data-testid="stTabs"] button[role="tab"] {
    min-height: 44px !important;
}

/* ── Styling Tabs aksesibel ── */
div[data-testid="stTabs"] button[role="tab"] {
    padding: 0.5rem 0.9rem !important;
    color: var(--muted) !important;
    font-weight: 600 !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--teal-deep) !important;
    font-weight: 700 !important;
}

/* ── Semantic Section Headings (tanpa loncat level heading) ── */
.section-h2 {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    color: var(--slate);
    margin: 0 0 0.6rem;
    line-height: 1.3;
}
.section-h3 {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--slate);
    margin: 0.85rem 0 0.55rem;
    line-height: 1.35;
}
.helper-text {
    font-size: 0.9rem;
    color: var(--muted);
    margin: 0 0 0.7rem;
    line-height: 1.5;
}

/* ── Header ringkas (agar area kerja langsung terlihat above the fold) ── */
.hero {
    background: linear-gradient(135deg, #0f766e 0%, #115e59 55%, #134e4a 100%);
    border-radius: 14px;
    padding: 1.35rem 1.85rem;
    margin-bottom: 1.35rem;
    color: #ffffff;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    right: -30px; top: -50px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.06);
    pointer-events: none;
}
.hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 1.9rem;
    margin: 0 0 0.25rem;
    letter-spacing: -0.4px;
    color: #ffffff;
    line-height: 1.2;
}
.hero p {
    margin: 0;
    color: #ffffff;
    font-size: 0.98rem;
    font-weight: 400;
    line-height: 1.45;
}

/* ── Result card ── */
.result-card {
    background: #ffffff;
    border-radius: 14px;
    padding: 1.35rem 1.55rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08), 0 4px 16px rgba(0, 0, 0, 0.06);
    border: 1.5px solid var(--border);
    margin-bottom: 0.7rem;
}
.result-card.compact {
    padding: 1rem 1.15rem;
}
.result-card .label {
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.2rem;
}
.result-card .diagnosis {
    font-family: 'DM Serif Display', serif;
    font-size: 1.75rem;
    color: var(--teal-dk);
    margin: 0 0 0.3rem;
    line-height: 1.2;
}
.result-card.compact .diagnosis {
    font-size: 1.28rem;
}
.result-card .confidence {
    font-size: 0.94rem;
    color: var(--muted);
    margin-bottom: 0.65rem;
}
.result-card .confidence strong {
    color: var(--slate);
}

/* ── Probability bars (SC 1.4.1 & 1.4.11) ── */
.prob-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 0.6rem;
}
.prob-row .cls-name {
    width: 190px;
    font-size: 0.9rem;
    font-weight: 500;
    flex-shrink: 0;
    color: var(--slate);
}
.prob-row .cls-name.top {
    font-weight: 700;
    color: var(--teal-deep);
}
.prob-bar-wrap {
    flex: 1;
    min-width: 120px;
    background: #e2e8f0;
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    height: 12px;
    overflow: hidden;
}
.prob-bar {
    height: 100%;
    border-radius: 999px;
    background: var(--teal);
    transition: width 0.5s ease;
}
.prob-bar.top {
    background: var(--teal-deep);
}
.prob-pct {
    width: 54px;
    text-align: right;
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--slate);
}

/* ── Info chips (ikon + teks + gaya border berbeda untuk SC 1.4.1) ── */
.chip {
    display: inline-block;
    background: var(--teal-lt);
    color: var(--teal-dk);
    border: 1.5px solid var(--teal);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.84rem;
    font-weight: 600;
    margin-right: 6px;
    margin-bottom: 6px;
    line-height: 1.35;
}
.chip.ok {
    background: var(--ok-bg);
    color: var(--ok-fg);
    border: 1.5px solid var(--ok-bd);
}
.chip.warn {
    background: var(--warn-bg);
    color: var(--warn-fg);
    border: 1.5px dashed var(--warn-bd);
}
.chip.info {
    background: var(--info-bg);
    color: var(--info-fg);
    border: 1.5px solid var(--info-bd);
}

/* ── Info box ── */
.info-box {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-left: 4px solid var(--teal);
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.1rem;
    font-size: 0.91rem;
    line-height: 1.6;
    color: var(--slate);
    margin-top: 0.5rem;
    margin-bottom: 0.85rem;
}
.info-box strong { color: var(--teal-dk); }

/* ── Empty state box ── */
.empty-state {
    border: 2px dashed var(--border-strong);
    border-radius: 12px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    background: #ffffff;
    color: var(--muted);
}
.empty-state .title {
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--slate);
    margin-top: 0.5rem;
}
.empty-state .subtitle {
    font-size: 0.9rem;
    color: var(--muted);
    margin-top: 0.3rem;
}

/* ── Colorbar legend untuk Grad-CAM ── */
.colorbar-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--slate);
    margin-top: 0.2rem;
    margin-bottom: 0.7rem;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #fff7ed;
    border: 1.5px solid var(--warn-bd);
    border-left: 5px solid var(--warn-bd);
    border-radius: 10px;
    padding: 0.95rem 1.2rem;
    font-size: 0.9rem;
    color: #7c2d12;
    line-height: 1.6;
}

/* ── Sidebar ringkas ── */
.sidebar-brand {
    padding: 0.2rem 0 0.85rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}
.sidebar-brand .brand-name {
    font-family: 'DM Serif Display', serif;
    font-size: 1.3rem;
    color: var(--teal-dk);
    font-weight: 600;
}
.sidebar-brand .brand-sub {
    font-size: 0.86rem;
    color: var(--muted);
    margin-top: 2px;
}

/* ── Kartu performa model di sidebar ── */
.perf-card {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
    margin: 0.35rem 0 0.9rem;
}
.perf-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 0.45rem;
}
.perf-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.4px;
    text-transform: uppercase;
    color: var(--muted);
}
.perf-badge {
    display: inline-block;
    background: var(--ok-bg);
    color: var(--ok-fg);
    border: 1px solid var(--ok-bd);
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 0.75rem;
    font-weight: 700;
}
.perf-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}
.perf-table th,
.perf-table td {
    padding: 0.36rem 0.2rem;
    border-bottom: 1px solid var(--border);
    text-align: right;
    color: var(--slate);
}
.perf-table th:first-child,
.perf-table td:first-child {
    text-align: left;
    font-weight: 500;
    color: var(--muted);
}
.perf-table thead th {
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--slate);
    border-bottom: 1.5px solid var(--border-strong);
}
.perf-table tbody tr:last-child th,
.perf-table tbody tr:last-child td {
    border-bottom: none;
}
.perf-table .best-val {
    font-weight: 700;
    color: var(--teal-dk);
}
.perf-note {
    font-size: 0.8rem;
    color: var(--muted);
    margin: 0.55rem 0 0;
    line-height: 1.45;
}

/* ── Technical summary card (di Tab Detail Teknis) ── */
.tech-card {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-top: 0.5rem;
}
.metric-pill {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding: 0.42rem 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.88rem;
}
.metric-pill:last-child { border-bottom: none; }
.metric-pill .val { font-weight: 700; color: var(--teal-dk); text-align: right; }

/* ── Metadata strip ── */
.meta-strip {
    font-size: 0.88rem;
    color: var(--muted);
    margin-top: 0.45rem;
}
.meta-strip strong { color: var(--slate); }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: #e2e8f0; }
::-webkit-scrollbar-thumb { background: var(--teal); border-radius: 4px; }

/* ── stImage caption ── */
.stImage > div { border-radius: 10px; overflow: hidden; }

/* ── Responsif / Reflow 320px / Zoom 400% (WCAG 2.2 SC 1.4.10) ── */
@media (max-width: 640px) {
    .hero { padding: 1.15rem 1.2rem; }
    .hero h1 { font-size: 1.65rem; }
    .prob-row .cls-name { width: 100%; }
}

/* ── Hormati preferensi pengurangan gerak (WCAG 2.2 SC 2.3.3) ── */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        animation: none !important;
        scroll-behavior: auto !important;
    }
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# KONSTANTA
# ══════════════════════════════════════════════════════════════════
MODE_VGG16      = "VGG16 + GLCM (Skema 1)"
MODE_RESNET     = "ResNet50V2 + GLCM (Skema 2)"
MODE_COMPARISON = "Perbandingan + Ensemble (Skema 1 & 2)"
MODEL_MODES     = [MODE_VGG16, MODE_RESNET, MODE_COMPARISON]

# Metrik evaluasi final Test Set (n = 457) dari notebooks/FGD_Kelompok_1.ipynb
MODEL_PERFORMANCE = {
    MODE_VGG16: {
        "short_name": "VGG16",
        "accuracy": "96.06%",
        "f1_weighted": "96.06%",
        "auc_roc": "0.9936",
        "test_samples": 457,
        "is_best": False,
    },
    MODE_RESNET: {
        "short_name": "ResNet50V2",
        "accuracy": "96.72%",
        "f1_weighted": "96.72%",
        "auc_roc": "0.9977",
        "test_samples": 457,
        "is_best": True,
    },
}

CLASS_NAMES = [
    "complex_cyst",
    "dominant_follicle",
    "healthy",
    "poly_cyst",
    "simple_cyst",
]

CLASS_INFO = {
    "complex_cyst": {
        "label": "Kista Kompleks",
        "desc": "Kista dengan komponen internal seperti septa, nodul, atau komponen padat. Memerlukan evaluasi lanjutan untuk menyingkirkan keganasan.",
        "severity": "warn",
        "icon": "⚠️",
        "action": "Konsultasikan segera dengan dokter spesialis kandungan.",
    },
    "dominant_follicle": {
        "label": "Folikel Dominan",
        "desc": "Folikel yang tumbuh lebih besar dari lainnya dalam siklus menstruasi normal, menandakan ovulasi yang akan terjadi.",
        "severity": "ok",
        "icon": "✅",
        "action": "Kondisi fisiologis normal. Tidak memerlukan tindakan khusus.",
    },
    "healthy": {
        "label": "Ovarium Sehat",
        "desc": "Tampilan ovarium dalam batas normal tanpa temuan patologis yang bermakna.",
        "severity": "ok",
        "icon": "✅",
        "action": "Lanjutkan pemeriksaan rutin sesuai jadwal.",
    },
    "poly_cyst": {
        "label": "Polikista (PCOS)",
        "desc": "Gambaran ovarium dengan banyak folikel kecil (≥12 folikel, diameter 2–9 mm) yang tersusun di tepi. Terkait dengan sindrom ovarium polikistik.",
        "severity": "warn",
        "icon": "⚠️",
        "action": "Evaluasi hormonal dan konsultasi dokter untuk penanganan PCOS.",
    },
    "simple_cyst": {
        "label": "Kista Sederhana",
        "desc": "Kista berisi cairan jernih dengan dinding tipis dan halus. Umumnya jinak dan sering menghilang sendiri.",
        "severity": "ok",
        "icon": "🔵",
        "action": "Pantau berkala (USG ulang 6–8 minggu). Konsultasi jika membesar.",
    },
}

IMG_SIZE       = 224
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES    = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS     = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
GLCM_DIM       = len(GLCM_DISTANCES) * len(GLCM_ANGLES) * len(GLCM_PROPS)  # 48


# ══════════════════════════════════════════════════════════════════
# LOAD MODEL & SCALER
# ══════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_resources(model_choice: str):
    """Load satu model keras + scaler — cached agar tidak reload tiap interaksi."""
    import tensorflow as tf

    model_file = (
        "best_s1_vgg16_glcm.keras"
        if model_choice == MODE_VGG16
        else "best_s2_resnet_glcm.keras"
    )
    model_path  = os.path.join(MODEL_DIR, model_file)
    scaler_path = os.path.join(MODEL_DIR, "glcm_scaler.pkl")

    if not os.path.exists(model_path):
        return None, None, f"Model tidak ditemukan: {model_path}"
    if not os.path.exists(scaler_path):
        return None, None, f"Scaler tidak ditemukan: {scaler_path}"

    try:
        model  = tf.keras.models.load_model(model_path, compile=False)
        scaler = joblib.load(scaler_path)
        return model, scaler, None
    except Exception as e:
        return None, None, str(e)


def load_mode_resources(mode_choice: str):
    """Load satu atau kedua model sesuai mode (memanfaatkan cache load_resources)."""
    if mode_choice == MODE_COMPARISON:
        m_vgg, scaler, err_vgg = load_resources(MODE_VGG16)
        if err_vgg:
            return None, None, f"Skema 1 (VGG16): {err_vgg}"
        m_res, _, err_res = load_resources(MODE_RESNET)
        if err_res:
            return None, None, f"Skema 2 (ResNet50V2): {err_res}"
        return {"vgg16": m_vgg, "resnet": m_res}, scaler, None

    backbone = "vgg16" if mode_choice == MODE_VGG16 else "resnet"
    model, scaler, err = load_resources(mode_choice)
    if err:
        return None, None, err
    return {backbone: model}, scaler, None


# ══════════════════════════════════════════════════════════════════
# PREPROCESSING, GLCM, INFERENSI & ENSEMBLE
# ══════════════════════════════════════════════════════════════════
def preprocess_base(img_array: np.ndarray) -> dict[str, np.ndarray]:
    """Tahap preprocessing bersama: grayscale -> denoise -> CLAHE -> resize 224x224."""
    gray     = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    resized  = cv2.resize(enhanced, (IMG_SIZE, IMG_SIZE))
    return {
        "gray": gray,
        "denoised": denoised,
        "enhanced": enhanced,
        "resized": resized,
    }


def prepare_cnn_input(resized: np.ndarray, backbone: str = "vgg16") -> np.ndarray:
    """Konversi citra resized 224x224 ke tensor 3-channel sesuai normalisasi backbone."""
    import tensorflow as tf

    img_3ch = np.stack([resized] * 3, axis=-1).astype(np.float32)
    if backbone == "vgg16":
        return tf.keras.applications.vgg16.preprocess_input(img_3ch)
    return tf.keras.applications.resnet_v2.preprocess_input(img_3ch)


def extract_glcm_from_resized(resized: np.ndarray) -> np.ndarray:
    """Ekstraksi 48 fitur GLCM dari citra grayscale hasil preprocessing (224x224)."""
    from skimage.feature import graycomatrix, graycoprops

    img_q = (resized // 8).astype(np.uint8)
    glcm  = graycomatrix(
        img_q,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=32,
        symmetric=True,
        normed=True,
    )
    feats = []
    for prop in GLCM_PROPS:
        feats.extend(graycoprops(glcm, prop).flatten().tolist())
    return np.array(feats, dtype=np.float32)


@st.cache_data(show_spinner=False, max_entries=10)
def get_preprocessed_image(img_array: np.ndarray) -> dict[str, np.ndarray]:
    """Cache hasil preprocessing dasar agar hanya dihitung sekali per citra."""
    return preprocess_base(img_array)


@st.cache_data(show_spinner=False, max_entries=10)
def get_glcm_features(resized: np.ndarray) -> np.ndarray:
    """Cache 48 fitur GLCM agar tidak dihitung ulang antar interaksi atau ganti model."""
    return extract_glcm_from_resized(resized)


def predict(model, scaler, resized: np.ndarray, backbone: str):
    """Jalankan inferensi dual-branch dari citra yang sudah dipreprocessing."""
    cnn_input   = prepare_cnn_input(resized, backbone)[np.newaxis]  # (1,224,224,3)
    glcm_raw    = get_glcm_features(resized)
    glcm_scaled = scaler.transform(glcm_raw.reshape(1, -1))         # (1,48)

    proba = model.predict(
        {"img_input": cnn_input, "glcm_input": glcm_scaled},
        verbose=0,
    )[0]
    return np.asarray(proba, dtype=np.float32), glcm_raw


def compute_ensemble_proba(
    proba_vgg: np.ndarray,
    proba_resnet: np.ndarray,
    vgg_weight: float = 0.5,
) -> np.ndarray:
    """Soft-voting ensemble seimbang (50/50) dari Skema 1 (VGG16) dan Skema 2 (ResNet50V2)."""
    w = float(np.clip(vgg_weight, 0.0, 1.0))
    combined = (
        w * np.asarray(proba_vgg, dtype=np.float32)
        + (1.0 - w) * np.asarray(proba_resnet, dtype=np.float32)
    )
    total = float(combined.sum())
    return combined / total if total > 0 else combined


def run_gradcam(model, scaler, resized: np.ndarray, backbone: str, class_idx: int):
    """Jalankan Grad-CAM untuk cabang CNN pada citra dan kelas target."""
    cnn_input   = prepare_cnn_input(resized, backbone)[np.newaxis]
    glcm_raw    = get_glcm_features(resized)
    glcm_scaled = scaler.transform(glcm_raw.reshape(1, -1))
    return compute_gradcam(model, cnn_input, glcm_scaled, class_idx)


def get_or_compute_gradcam(models_map: dict, scaler, resized: np.ndarray, image_key, target_idx: int) -> dict:
    """Ambil atau hitung peta Grad-CAM (di-cache di session_state per citra & kelas)."""
    cache_store = st.session_state.setdefault("gradcam_cache", {})
    if cache_store.get("_image_key") != image_key:
        cache_store = {"_image_key": image_key}
        st.session_state["gradcam_cache"] = cache_store

    results = {}
    for bk in ("vgg16", "resnet"):
        if bk not in models_map:
            continue
        cache_key = (bk, target_idx)
        if cache_key not in cache_store:
            label_bk = "VGG16" if bk == "vgg16" else "ResNet50V2"
            with st.spinner(f"Menyiapkan peta fokus AI ({label_bk})..."):
                try:
                    hm, layer_name = run_gradcam(models_map[bk], scaler, resized, bk, target_idx)
                    cache_store[cache_key] = {"heatmap": hm, "layer": layer_name, "error": None}
                except Exception as e:
                    cache_store[cache_key] = {"heatmap": None, "layer": None, "error": str(e)}
        results[bk] = cache_store[cache_key]
    return results


# ══════════════════════════════════════════════════════════════════
# HELPER RENDER UI (RINGKAS & AKSESIBEL WCAG 2.2)
# ══════════════════════════════════════════════════════════════════
def _render_html(html: str):
    """Render HTML tanpa indentasi/baris kosong yang dapat diparse sebagai code block Markdown."""
    clean = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def render_diagnosis_card(
    heading_label: str,
    top_cls: str,
    top_conf: float,
    *,
    compact: bool = False,
    extra_chip_html: str = "",
):
    """Render kartu diagnosis utama atau kartu ringkas untuk mode perbandingan."""
    info = CLASS_INFO[top_cls]
    severity_cls = "ok" if info["severity"] == "ok" else "warn"
    severity_txt = "Normal / Jinak" if info["severity"] == "ok" else "Perlu Evaluasi Lanjut"
    severity_ico = "✅" if info["severity"] == "ok" else "⚠️"
    card_cls = "result-card compact" if compact else "result-card"

    _render_html(f"""
    <section class="{card_cls}" aria-live="polite" aria-label="{heading_label}: {info['label']} ({top_conf*100:.1f}%)">
        <div class="label">{heading_label}</div>
        <div class="diagnosis"><span aria-hidden="true">{info['icon']}</span> {info['label']}</div>
        <div class="confidence">Tingkat Keyakinan: <strong>{top_conf*100:.1f}%</strong></div>
        <div>
            <span class="chip {severity_cls}">
                <span aria-hidden="true">{severity_ico}</span> {severity_txt}
            </span>
            {extra_chip_html}
        </div>
    </section>
    """)


def render_info_box(top_cls: str):
    """Render kotak deskripsi klinis dan saran tindak lanjut."""
    info = CLASS_INFO[top_cls]
    _render_html(f"""
    <div class="info-box">
        <strong><span aria-hidden="true">📋</span> Ringkasan:</strong> {info['desc']}<br><br>
        <strong><span aria-hidden="true">💡</span> Saran Tindak Lanjut:</strong> {info['action']}
    </div>
    """)


def render_probability_bars(proba: np.ndarray):
    """Render bar probabilitas 5 kelas dengan atribut ARIA progressbar & indikator non-warna."""
    top_idx = int(np.argmax(proba))
    sorted_idx = np.argsort(proba)[::-1]
    bars_html = ""
    for i in sorted_idx:
        cls = CLASS_NAMES[int(i)]
        pct = float(proba[int(i)]) * 100.0
        lbl = CLASS_INFO[cls]["label"]
        is_top = int(i) == top_idx
        bar_class = "prob-bar top" if is_top else "prob-bar"
        name_class = "cls-name top" if is_top else "cls-name"
        top_tag = " (Tertinggi)" if is_top else ""
        bars_html += f"""
        <div class="prob-row">
            <div class="{name_class}">{lbl}{top_tag}</div>
            <div class="prob-bar-wrap" role="progressbar"
                 aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100"
                 aria-label="Probabilitas {lbl}: {pct:.1f} persen">
                <div class="{bar_class}" style="width:{min(max(pct, 0.0), 100.0):.1f}%"></div>
            </div>
            <div class="prob-pct">{pct:.1f}%</div>
        </div>
        """
    _render_html(bars_html)


def render_gradcam_tab(
    gradcam_results: dict,
    resized_img: np.ndarray,
    target_cls: str,
):
    """Render Tab 'Area Fokus AI' tanpa kontrol teknis berlebihan (default Inferno, alpha 0.45)."""
    target_label = CLASS_INFO[target_cls]["label"]
    _render_html(
        f'<p class="helper-text">Menyorot bagian citra USG yang paling memengaruhi prediksi '
        f'<strong>{target_label}</strong> pada cabang CNN.</p>'
    )

    backbone_meta = [
        ("vgg16", "Area Fokus — VGG16"),
        ("resnet", "Area Fokus — ResNet50V2"),
    ]
    active_items = [(bk, title) for bk, title in backbone_meta if bk in gradcam_results]

    if len(active_items) == 1:
        bk, title = active_items[0]
        entry = gradcam_results[bk]
        if entry["error"]:
            st.info(f"ℹ️ Peta fokus AI tidak tersedia: {entry['error']}")
            return

        overlay, _ = create_gradcam_overlay(
            resized_img, entry["heatmap"], alpha=DEFAULT_ALPHA, colormap=DEFAULT_COLORMAP
        )
        summary = summarize_gradcam_focus(entry["heatmap"])

        c_base, c_cam = st.columns(2)
        c_base.image(resized_img, caption="Citra Input (CLAHE 224×224)", width="stretch", clamp=True)
        c_cam.image(overlay, caption=f"{title} ({target_label})", width="stretch")

        colorbar = create_colorbar_strip(DEFAULT_COLORMAP, width=360, height=14)
        st.image(colorbar, width="stretch")
        _render_html("""
        <div class="colorbar-labels" aria-hidden="true">
            <span>Kontribusi Rendah</span>
            <span>Sedang</span>
            <span>Kontribusi Tinggi</span>
        </div>
        """)

        _render_html(f"""
        <div class="info-box" role="region" aria-label="Ringkasan area fokus AI">
            <strong><span aria-hidden="true">🧭</span> Ringkasan Fokus:</strong> {summary['summary_text']}
        </div>
        """)
    else:
        cols = st.columns(2)
        any_ok = False
        for col, (bk, title) in zip(cols, active_items):
            entry = gradcam_results[bk]
            with col:
                if entry["error"]:
                    st.info(f"ℹ️ {title} tidak tersedia: {entry['error']}")
                    continue
                any_ok = True
                overlay, _ = create_gradcam_overlay(
                    resized_img, entry["heatmap"], alpha=DEFAULT_ALPHA, colormap=DEFAULT_COLORMAP
                )
                summary = summarize_gradcam_focus(entry["heatmap"])
                st.image(overlay, caption=title, width="stretch")
                _render_html(f"""
                <div class="info-box" role="region" aria-label="Ringkasan {title}">
                    <strong>{title}:</strong><br>{summary['summary_text']}
                </div>
                """)

        if any_ok:
            colorbar = create_colorbar_strip(DEFAULT_COLORMAP, width=360, height=14)
            st.image(colorbar, width="stretch")
            _render_html("""
            <div class="colorbar-labels" aria-hidden="true">
                <span>Kontribusi Rendah</span>
                <span>Sedang</span>
                <span>Kontribusi Tinggi</span>
            </div>
            """)


def render_technical_tab(
    preprocessed: dict[str, np.ndarray],
    glcm_raw: np.ndarray,
    model_choice: str,
    gradcam_results: dict,
):
    """Render Tab 'Detail Teknis': Preprocessing 3 tahap, statistik GLCM, dan info layer/model."""
    st.markdown(
        '<h3 class="section-h3"><span aria-hidden="true">👁️</span> Tahap Preprocessing Citra (3 Tahap Aktual)</h3>',
        unsafe_allow_html=True,
    )
    col_a, col_b, col_c = st.columns(3)
    col_a.image(preprocessed["gray"], caption="1. Grayscale", width="stretch", clamp=True)
    col_b.image(preprocessed["denoised"], caption="2. Denoised", width="stretch", clamp=True)
    col_c.image(
        preprocessed["resized"],
        caption="3. CLAHE + Resize 224×224",
        width="stretch",
        clamp=True,
    )

    st.markdown(
        '<h3 class="section-h3"><span aria-hidden="true">🧮</span> Statistik Fitur Tekstur GLCM (48 Dimensi)</h3>',
        unsafe_allow_html=True,
    )
    glcm_df_data = {
        "Properti": [],
        "Min": [],
        "Max": [],
        "Mean": [],
    }
    for prop_idx, prop in enumerate(GLCM_PROPS):
        start = prop_idx * len(GLCM_DISTANCES) * len(GLCM_ANGLES)
        end   = start + len(GLCM_DISTANCES) * len(GLCM_ANGLES)
        chunk = glcm_raw[start:end]
        glcm_df_data["Properti"].append(prop.upper() if prop == "ASM" else prop.capitalize())
        glcm_df_data["Min"].append(float(chunk.min()))
        glcm_df_data["Max"].append(float(chunk.max()))
        glcm_df_data["Mean"].append(float(chunk.mean()))

    st.dataframe(
        pd.DataFrame(glcm_df_data),
        width="stretch",
        hide_index=True,
        column_config={
            "Min": st.column_config.NumberColumn(format="%.4f"),
            "Max": st.column_config.NumberColumn(format="%.4f"),
            "Mean": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    layers_used = [
        entry["layer"]
        for entry in gradcam_results.values()
        if entry and entry.get("layer")
    ]
    layer_txt = ", ".join(layers_used) if layers_used else "Tidak tersedia"

    _render_html(f"""
    <h3 class="section-h3"><span aria-hidden="true">⚙️</span> Ringkasan Inferensi</h3>
    <div class="tech-card">
        <div class="metric-pill"><span>Mode aktif</span><span class="val">{model_choice}</span></div>
        <div class="metric-pill"><span>Ukuran input CNN</span><span class="val">{IMG_SIZE} × {IMG_SIZE} px</span></div>
        <div class="metric-pill"><span>Fitur tekstur</span><span class="val">GLCM ({GLCM_DIM} dimensi)</span></div>
        <div class="metric-pill"><span>Layer target Grad-CAM</span><span class="val">{layer_txt}</span></div>
    </div>
    """)


def render_sidebar_performance(mode_choice: str):
    """Render kartu performa inti Test Set secara dinamis mengikuti mode yang dipilih."""
    if mode_choice == MODE_COMPARISON:
        p_vgg = MODEL_PERFORMANCE[MODE_VGG16]
        p_res = MODEL_PERFORMANCE[MODE_RESNET]
        _render_html(f"""
        <section class="perf-card" aria-label="Perbandingan performa model pada test set">
            <div class="perf-header">
                <span class="perf-title">Performa Test Set (n = {p_vgg['test_samples']})</span>
            </div>
            <table class="perf-table">
                <thead>
                    <tr>
                        <th scope="col">Metrik</th>
                        <th scope="col">VGG16</th>
                        <th scope="col">ResNet50V2</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <th scope="row">Accuracy</th>
                        <td>{p_vgg['accuracy']}</td>
                        <td class="best-val">{p_res['accuracy']}</td>
                    </tr>
                    <tr>
                        <th scope="row">F1-Score</th>
                        <td>{p_vgg['f1_weighted']}</td>
                        <td class="best-val">{p_res['f1_weighted']}</td>
                    </tr>
                    <tr>
                        <th scope="row">AUC-ROC</th>
                        <td>{p_vgg['auc_roc']}</td>
                        <td class="best-val">{p_res['auc_roc']}</td>
                    </tr>
                </tbody>
            </table>
            <p class="perf-note">
                Ensemble (50/50) menggabungkan probabilitas kedua model saat inferensi (belum dievaluasi terpisah di test set).
            </p>
        </section>
        """)
        return

    perf = MODEL_PERFORMANCE[mode_choice]
    badge_html = '<span class="perf-badge">Terbaik</span>' if perf["is_best"] else ""
    _render_html(f"""
    <section class="perf-card" aria-label="Performa {mode_choice} pada test set">
        <div class="perf-header">
            <span class="perf-title">Performa Test Set (n = {perf['test_samples']})</span>
            {badge_html}
        </div>
        <div class="metric-pill"><span>Accuracy</span><span class="val">{perf['accuracy']}</span></div>
        <div class="metric-pill"><span>F1-Score (Weighted)</span><span class="val">{perf['f1_weighted']}</span></div>
        <div class="metric-pill"><span>AUC-ROC</span><span class="val">{perf['auc_roc']}</span></div>
    </section>
    """)


# ══════════════════════════════════════════════════════════════════
# SIDEBAR (RAMPING & TO THE POINT)
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    _render_html("""
    <div class="sidebar-brand">
        <div class="brand-name"><span aria-hidden="true">🔬</span> OvarAI</div>
        <div class="brand-sub">Skrining Citra USG Ovarium</div>
    </div>
    """)

    model_choice = st.selectbox(
        "Mode Analisis",
        MODEL_MODES,
        help="Pilih satu skema model atau bandingkan keduanya dengan Ensemble seimbang (50/50).",
    )
    is_comparison = model_choice == MODE_COMPARISON

    render_sidebar_performance(model_choice)

    with st.expander("🏷️ 5 Kondisi yang Dideteksi", expanded=False):
        chips_html = ""
        for cls, info in CLASS_INFO.items():
            sev_cls = "ok" if info["severity"] == "ok" else "warn"
            chips_html += (
                f"<span class='chip {sev_cls}'>"
                f"<span aria-hidden='true'>{info['icon']}</span> {info['label']}</span>"
            )
        _render_html(f"<div>{chips_html}</div>")


# ══════════════════════════════════════════════════════════════════
# MAIN — SKIP LINK & HEADER RINGKAS
# ══════════════════════════════════════════════════════════════════
_render_html("""
<a class="skip-link" href="#main-content">Lewati ke konten utama</a>
<header class="hero" role="banner">
    <h1>OvarAI</h1>
    <p>Skrining awal kondisi ovarium dari citra USG berbasis Dual-Branch CNN &amp; tekstur GLCM</p>
</header>
<div id="main-content" tabindex="-1"></div>
""")


# ══════════════════════════════════════════════════════════════════
# LOAD RESOURCES (tanpa banner sukses permanen — tampilkan hanya jika error)
# ══════════════════════════════════════════════════════════════════
with st.spinner("Memuat model..."):
    models_map, scaler, err = load_mode_resources(model_choice)

if err:
    st.error(f"❌ Gagal memuat model: {err}")
    st.markdown("""
    **Pastikan folder `models/` berisi:**
    - `best_s1_vgg16_glcm.keras`
    - `best_s2_resnet_glcm.keras`
    - `glcm_scaler.pkl`
    """)
    st.stop()


# ══════════════════════════════════════════════════════════════════
# AREA KERJA UTAMA: UPLOAD & HASIL ANALISIS
# ══════════════════════════════════════════════════════════════════
col_up, col_res = st.columns([1, 1.2], gap="large")

with col_up:
    st.markdown(
        '<h2 class="section-h2"><span aria-hidden="true">📤</span> Upload Citra USG</h2>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Pilih citra USG (disarankan minimal 224×224 px)",
        type=["jpg", "jpeg", "png"],
        help="Unggah satu citra USG ovarium berformat JPG, JPEG, atau PNG.",
    )

    preprocessed = None
    image_key    = None
    analysis_key = None

    if uploaded:
        try:
            img_pil = Image.open(uploaded).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            st.error(
                f"❌ File yang diunggah tidak dapat dibaca sebagai gambar yang valid ({e}). "
                "Silakan pilih file JPG atau PNG lainnya."
            )
            st.session_state.pop("analysis_result", None)
            uploaded = None

    if uploaded:
        img_array = np.array(img_pil)
        img_bytes = uploaded.getvalue()
        image_key = (
            getattr(uploaded, "file_id", None),
            uploaded.name,
            uploaded.size,
            hash(img_bytes),
        )
        analysis_key = (image_key, model_choice)

        if img_pil.width < IMG_SIZE or img_pil.height < IMG_SIZE:
            st.warning(
                f"⚠️ Resolusi citra ({img_pil.width}×{img_pil.height} px) lebih kecil dari "
                f"ukuran input model ({IMG_SIZE}×{IMG_SIZE} px). Citra tetap dapat dianalisis, "
                "namun detail tekstur mungkin berkurang."
            )

        with st.spinner("Menyiapkan citra..."):
            preprocessed = get_preprocessed_image(img_array)

        st.image(img_pil, caption="Citra USG yang diunggah", width="stretch")

        _render_html(f"""
        <div class="meta-strip">
            <span aria-hidden="true">📐</span> Resolusi: <strong>{img_pil.width} × {img_pil.height} px</strong>
            &nbsp;|&nbsp;
            <span aria-hidden="true">📁</span> Ukuran: <strong>{uploaded.size/1024:.1f} KB</strong>
        </div>
        """)
    else:
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("gradcam_cache", None)

with col_res:
    st.markdown(
        '<h2 class="section-h2"><span aria-hidden="true">🧠</span> Hasil Analisis</h2>',
        unsafe_allow_html=True,
    )

    if not uploaded:
        _render_html("""
        <div class="empty-state" role="status">
            <div style="font-size:2.5rem" aria-hidden="true">🔍</div>
            <div class="title">Belum ada citra yang diunggah</div>
            <div class="subtitle">Unggah citra USG di panel kiri untuk memulai skrining.</div>
        </div>
        """)
    else:
        saved_result = st.session_state.get("analysis_result")
        if saved_result and saved_result.get("key") != analysis_key:
            st.session_state.pop("analysis_result", None)
            saved_result = None

        btn_label = "🔬 Bandingkan & Analisis" if is_comparison else "🔬 Analisis Sekarang"
        btn = st.button(btn_label, type="primary", width="stretch")

        if btn:
            with st.spinner("Menganalisis citra USG..."):
                try:
                    if is_comparison:
                        proba_vgg, glcm_raw = predict(
                            models_map["vgg16"], scaler, preprocessed["resized"], "vgg16"
                        )
                        proba_res, _ = predict(
                            models_map["resnet"], scaler, preprocessed["resized"], "resnet"
                        )
                        saved_result = {
                            "key": analysis_key,
                            "mode": MODE_COMPARISON,
                            "proba_vgg": proba_vgg,
                            "proba_resnet": proba_res,
                            "glcm_raw": glcm_raw,
                        }
                    else:
                        active_bk = "vgg16" if model_choice == MODE_VGG16 else "resnet"
                        proba, glcm_raw = predict(
                            models_map[active_bk], scaler, preprocessed["resized"], active_bk
                        )
                        saved_result = {
                            "key": analysis_key,
                            "mode": model_choice,
                            "proba": proba,
                            "glcm_raw": glcm_raw,
                        }
                    st.session_state["analysis_result"] = saved_result
                except Exception as e:
                    st.error(f"❌ Gagal menjalankan prediksi: {e}")
                    st.stop()

        if saved_result:
            glcm_raw = saved_result["glcm_raw"]

            if saved_result["mode"] == MODE_COMPARISON:
                proba_vgg = saved_result["proba_vgg"]
                proba_res = saved_result["proba_resnet"]
                proba_ens = compute_ensemble_proba(proba_vgg, proba_res, vgg_weight=0.5)

                vgg_idx = int(np.argmax(proba_vgg))
                res_idx = int(np.argmax(proba_res))
                ens_idx = int(np.argmax(proba_ens))
                top_cls = CLASS_NAMES[ens_idx]

                agree = vgg_idx == res_idx
                consensus_chip = (
                    '<span class="chip info"><span aria-hidden="true">🤝</span> Kedua Model Sepakat</span>'
                    if agree
                    else '<span class="chip warn"><span aria-hidden="true">🔀</span> Prediksi Antar Model Berbeda</span>'
                )

                # Selalu terlihat di atas: Diagnosis Ensemble + Ringkasan & Saran
                render_diagnosis_card(
                    "Diagnosis Ensemble (VGG16 & ResNet50V2)",
                    top_cls,
                    float(proba_ens[ens_idx]),
                    extra_chip_html=consensus_chip,
                )
                render_info_box(top_cls)

                # Siapkan Grad-CAM (di-cache di session_state per citra & kelas hasil)
                gradcam_results = get_or_compute_gradcam(
                    models_map, scaler, preprocessed["resized"], image_key, ens_idx
                )

                tab_prob, tab_focus, tab_tech = st.tabs([
                    "📊 Probabilitas",
                    "🎯 Area Fokus AI",
                    "🔬 Detail Teknis",
                ])

                with tab_prob:
                    c_vgg, c_res = st.columns(2)
                    with c_vgg:
                        render_diagnosis_card(
                            "Skema 1 — VGG16 + GLCM",
                            CLASS_NAMES[vgg_idx],
                            float(proba_vgg[vgg_idx]),
                            compact=True,
                        )
                    with c_res:
                        render_diagnosis_card(
                            "Skema 2 — ResNet50V2 + GLCM",
                            CLASS_NAMES[res_idx],
                            float(proba_res[res_idx]),
                            compact=True,
                        )

                    comp_rows = []
                    for idx, cls in enumerate(CLASS_NAMES):
                        p_v = float(proba_vgg[idx]) * 100.0
                        p_r = float(proba_res[idx]) * 100.0
                        p_e = float(proba_ens[idx]) * 100.0
                        comp_rows.append({
                            "Kelas": CLASS_INFO[cls]["label"],
                            "VGG16 (%)": p_v,
                            "ResNet50V2 (%)": p_r,
                            "Ensemble (%)": p_e,
                            "Selisih (pp)": abs(p_v - p_r),
                        })
                    comp_df = pd.DataFrame(comp_rows).sort_values("Ensemble (%)", ascending=False)
                    st.dataframe(
                        comp_df,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "VGG16 (%)": st.column_config.NumberColumn(format="%.1f%%"),
                            "ResNet50V2 (%)": st.column_config.NumberColumn(format="%.1f%%"),
                            "Ensemble (%)": st.column_config.NumberColumn(format="%.1f%%"),
                            "Selisih (pp)": st.column_config.NumberColumn(format="%.1f"),
                        },
                    )

                with tab_focus:
                    render_gradcam_tab(gradcam_results, preprocessed["resized"], top_cls)

                with tab_tech:
                    render_technical_tab(preprocessed, glcm_raw, model_choice, gradcam_results)
            else:
                proba   = saved_result["proba"]
                top_idx = int(np.argmax(proba))
                top_cls = CLASS_NAMES[top_idx]

                # Selalu terlihat di atas: Diagnosis Utama + Ringkasan & Saran
                render_diagnosis_card("Diagnosis Utama", top_cls, float(proba[top_idx]))
                render_info_box(top_cls)

                gradcam_results = get_or_compute_gradcam(
                    models_map, scaler, preprocessed["resized"], image_key, top_idx
                )

                tab_prob, tab_focus, tab_tech = st.tabs([
                    "📊 Probabilitas",
                    "🎯 Area Fokus AI",
                    "🔬 Detail Teknis",
                ])

                with tab_prob:
                    render_probability_bars(proba)

                with tab_focus:
                    render_gradcam_tab(gradcam_results, preprocessed["resized"], top_cls)

                with tab_tech:
                    render_technical_tab(preprocessed, glcm_raw, model_choice, gradcam_results)

# ══════════════════════════════════════════════════════════════════
# DISCLAIMER & TENTANG SISTEM
# ══════════════════════════════════════════════════════════════════
st.markdown("---")
_render_html("""
<aside class="disclaimer" role="note" aria-label="Peringatan Medis">
    <span aria-hidden="true">⚠️</span> <strong>Peringatan Medis:</strong> Hasil analisis ini bersifat <strong>bantuan skrining awal</strong> berbasis kecerdasan buatan
    dan <strong>bukan merupakan diagnosis medis</strong>. Selalu konsultasikan hasil dengan dokter spesialis
    kandungan (SpOG) atau radiolog berpengalaman sebelum mengambil keputusan klinis.
    Sistem ini dibangun untuk tujuan <strong>penelitian dan edukasi</strong>.
</aside>
""")

with st.expander("ℹ️ Tentang Sistem & Metodologi"):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **Arsitektur & Spesifikasi Model**
        - Arsitektur: Dual-Branch Neural Network
        - Branch A (Visual): CNN VGG16 / ResNet50V2 (ImageNet weights)
        - Branch B (Tekstur): GLCM 48 fitur (`distance=[1,3]`, 4 sudut, 6 properti)
        - Mode Perbandingan: Ensemble seimbang 50/50 (soft-voting)
        - Explainability: Grad-CAM pada cabang CNN (`Inferno`, transparansi 45%)
        - Ukuran input: `224 × 224 px` · Output: `5 kelas`
        """)
    with c2:
        st.markdown("""
        **Pipeline Preprocessing & Pelatihan**
        1. Grayscale → Denoising (`fastNlMeansDenoising`) → CLAHE → Resize `224×224`
        2. Transfer Learning (freeze backbone) → Hyperparameter Tuning (Keras Tuner) → Fine-tuning bertahap

        **Dataset**
        - [Ovarian Ultrasound Image Dataset](https://www.kaggle.com/datasets/ucimachinelearning/ovarian-ultrasound-image-dataset)
        - 5 kelas: complex cyst, dominant follicle, healthy, poly cyst, simple cyst
        """)
