# OvarAI — Deteksi Kista Ovarium 🔬

Aplikasi web berbasis Streamlit untuk deteksi kondisi ovarium dari citra USG menggunakan **Dual-Branch CNN + GLCM**.

---

## 📁 Struktur Folder

```
streamlit_app/
│
├── app.py                        ← Aplikasi utama Streamlit (UI WCAG 2.2 AA)
├── gradcam.py                    ← Modul Grad-CAM explainability (cabang CNN)
├── requirements.txt              ← Dependensi Python (streamlit>=1.49.0)
├── README.md                     ← Panduan ini
│
├── .streamlit/
│   └── config.toml               ← Tema warna WCAG 2.2 AA & batas upload
│
├── notebooks/
│   ├── FGD_Kelompok_1.ipynb      ← Notebook training & evaluasi final (Skema 1 & 2)
│   └── Ovarium_VGG16_GLCM_DualBranch_V1.ipynb  ← Eksperimen awal VGG16 + GLCM
│
└── models/                       
    ├── best_s1_vgg16_glcm.keras  ← Model Skema 1 (dari Kaggle output)
    ├── best_s2_resnet_glcm.keras ← Model Skema 2 (dari Kaggle output)
    └── glcm_scaler.pkl           ← Scaler GLCM (dari Kaggle output)
```

## 📊 Performa Model (Test Set, n = 457)

Hasil evaluasi final dari [FGD_Kelompok_1.ipynb](notebooks/FGD_Kelompok_1.ipynb):

| Model | Accuracy | F1-Score (Weighted) | Precision | Recall | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Skema 1 — VGG16 + GLCM** | 96,06% | 0,9606 | 0,9606 | 0,9606 | 0,9936 |
| **Skema 2 — ResNet50V2 + GLCM** ⭐ | **96,72%** | **0,9672** | **0,9673** | **0,9672** | **0,9977** |

> Mode **Perbandingan + Ensemble (50/50)** menggabungkan probabilitas kedua model saat inferensi untuk melihat konsistensi prediksi.

## ✨ Fitur Utama

- **Mode Tunggal & Perbandingan + Ensemble (50/50):** Pilih Skema 1 (`VGG16 + GLCM`), Skema 2 (`ResNet50V2 + GLCM`), atau **Perbandingan + Ensemble** (*soft-voting* seimbang beserta indikator konsistensi prediksi antar model).
- **Antarmuka Ringkas (*Progressive Disclosure*):** Diagnosis utama dan saran tindak lanjut tampil langsung di atas, sementara rincian dikelompokkan rapi dalam 3 tab (**Probabilitas**, **Area Fokus AI**, dan **Detail Teknis**).
- **Area Fokus AI (Grad-CAM Otomatis):** Menampilkan peta aktivasi cabang CNN untuk kelas hasil prediksi menggunakan peta warna ramah buta warna (`Inferno`, transparansi optimal 45%) lengkap dengan legenda dan ringkasan lokasi fokus tekstual—tanpa perlu konfigurasi manual.
- **Detail Teknis Terpusat:** Preview preprocessing 3 tahap aktual (`Grayscale`, `Denoised`, `CLAHE + Resize 224×224`), tabel statistik 48 fitur GLCM yang dapat diurutkan secara numerik, serta ringkasan layer inferensi.
- **Aksesibilitas WCAG 2.2 Level AA:** Rasio kontras warna ≥ 4,5:1, *skip-to-content link*, indikator fokus keyboard (`:focus-visible`), ukuran target interaktif ≥ 44 px, struktur heading semantik & ARIA, serta dukungan `prefers-reduced-motion`.

## 🤖 Konfigurasi Model (Lokal vs Hugging Face Hub)

Aplikasi menggunakan mekanisme **local-first**: saat startup, sistem terlebih dahulu memeriksa apakah seluruh file model (`best_s1_vgg16_glcm.keras`, `best_s2_resnet_glcm.keras`, dan `glcm_scaler.pkl`) sudah tersedia di folder `models/`.

### Opsi 1 — Otomatis dari Hugging Face Hub (Disarankan untuk Deployment)
Jika file `.keras` tidak ada di folder `models/`, aplikasi akan mengunduhnya otomatis dari Hugging Face Hub. Buat file `.streamlit/secrets.toml` (atau set sebagai *environment variable*):

```toml
HF_REPO = "username/nama-repo-huggingface"
HF_TOKEN = "hf_xxxxxxxxxxxx"  # Opsional, hanya diperlukan jika repo bersifat private
```

### Opsi 2 — Manual di Lokal (Tanpa `secrets.toml`)
Letakkan langsung ketiga file berikut ke dalam folder `models/`:
- `models/best_s1_vgg16_glcm.keras`
- `models/best_s2_resnet_glcm.keras`
- `models/glcm_scaler.pkl`

Jika ketiga file sudah tersedia di lokal, aplikasi dapat langsung dijalankan tanpa perlu membuat `.streamlit/secrets.toml` maupun koneksi ke Hugging Face Hub.

---

## 💻 Jalankan Lokal

```bash
# Install dependensi
pip install -r requirements.txt

# Jalankan app
streamlit run app.py
```

---

## 🔧 Konfigurasi Opsional

Buat file `.streamlit/config.toml` untuk kustomisasi:

```toml
[server]
maxUploadSize = 50

[theme]
primaryColor = "#0f766e"
backgroundColor = "#fdfcfb"
secondaryBackgroundColor = "#f0fdfa"
textColor = "#0f172a"
```

---

## 📊 Kelas yang Dideteksi

| Kelas | Label | Keterangan |
|-------|-------|------------|
| `complex_cyst` | Kista Kompleks | Kista dengan komponen internal, perlu evaluasi lanjut |
| `dominant_follicle` | Folikel Dominan | Normal, menandakan ovulasi |
| `healthy` | Ovarium Sehat | Tampilan normal |
| `poly_cyst` | Polikista (PCOS) | Gambaran PCOS, perlu evaluasi hormonal |
| `simple_cyst` | Kista Sederhana | Umumnya jinak, pantau berkala |

---

## ⚠️ Disclaimer

Sistem ini bersifat **bantuan skrining** berbasis AI dan **bukan pengganti diagnosis medis**.
Selalu konsultasikan hasil dengan dokter spesialis kandungan.
