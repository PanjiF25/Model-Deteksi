# 🏧 Menjalankan Web App Streamlit

## Quick Start

### 1. Install Dependencies (jika belum)

```bash
pip install -r requirements.txt
```

### 2. Siapkan dan Training Model Real Dataset

Jika belum training ulang dengan dataset real, jalankan dulu:

```bash
python scripts/prepare_real_dataset.py
python scripts/train_real_model.py --epochs 10
```

Untuk smoke test cepat:

```bash
python scripts/train_real_model.py --epochs 1 --fine-tune-epochs 0 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

### 3. Jalankan Streamlit App

```bash
streamlit run app.py
```

Aplikasi akan otomatis terbuka di browser pada `http://localhost:8501`

---

## Fitur Web App

### ✨ Features

1. **📸 Upload Gambar**
   - Drag & drop gambar
   - Support JPG, PNG, JPEG
   - Hasil analisis langsung ditampilkan

2. **📹 Webcam Real-time**
   - Ambil foto langsung dari webcam
   - Analisis instant
   - Ideal untuk demo

3. **⚙️ Adjustable Threshold**
   - Slider untuk mengatur sensitivitas
   - Real-time adjustment
   - Cocok untuk fine-tuning

4. **📊 Visual Results**
   - Status keamanan (AMAN/TIDAK AMAN)
   - Probabilitas per atribut
   - Progress bar visualization

---

## User Guide

### Untuk End User (Non-Technical)

1. **Buka browser** ke `http://localhost:8501`
2. **Pilih mode:**
   - Upload gambar dari komputer, ATAU
   - Ambil foto dari webcam
3. **Lihat hasil:**
   - ✅ HIJAU = Aman (boleh transaksi)
   - ⚠️ MERAH = Tidak aman (transaksi ditolak)

### Untuk Developer

#### Deployment ke Cloud

**Streamlit Cloud (Gratis):**

```bash
# 1. Push ke GitHub
git init
git add .
git commit -m "Initial commit"
git push origin main

# 2. Deploy via streamlit.io
# - Login dengan GitHub
# - Connect repository
# - Deploy!
```

**Heroku:**

```bash
# Buat Procfile
echo "web: streamlit run app.py --server.port=$PORT" > Procfile

# Deploy
heroku create atm-security-app
git push heroku main
```

#### Customization

Edit `app.py` untuk:
- Ubah threshold default
- Tambah fitur logging
- Integrate dengan database
- Add authentication

---

## Screenshots

### Mode Upload Gambar
```
[Upload Area]
   ↓
[Analisis]
   ↓
[Hasil: AMAN/TIDAK AMAN + Probabilitas]
```

### Mode Webcam
```
[Camera Input]
   ↓
[Take Photo]
   ↓
[Hasil Real-time]
```

---

## Troubleshooting

### Error: "Model belum tersedia"
**Solusi:** Siapkan dataset dan training model terlebih dahulu:
```bash
python scripts/prepare_real_dataset.py
python scripts/train_real_model.py --epochs 10
```

### Error: "ModuleNotFoundError: No module named 'streamlit'"
**Solusi:** Install dependencies:
```bash
pip install streamlit
```

### Webcam tidak detected
**Solusi:** 
- Check permission browser untuk akses camera
- Gunakan HTTPS jika deploy online
- Fallback: gunakan mode Upload Gambar

---

## Advantages vs CLI

| Feature | CLI (`inference.py`) | Web App (`app.py`) |
|---------|---------------------|-------------------|
| User-friendly | ❌ | ✅ |
| No command line | ❌ | ✅ |
| Visual interface | ❌ | ✅ |
| Drag & drop | ❌ | ✅ |
| Webcam support | ✅ | ✅ |
| Batch processing | ✅ | ❌ |
| Scriptable | ✅ | ❌ |

**Rekomendasi:**
- **End users** → Gunakan Web App (Streamlit)
- **Developers/automation** → Gunakan CLI
- **Deployment** → Web App lebih mudah di-share

---

## Next Steps

1. ✅ Training model (jika belum)
2. ✅ Test dengan `streamlit run app.py`
3. ✅ Share link ke user (jika sudah deploy)
4. 📈 Monitor penggunaan dan feedback
5. 🔄 Retrain model dengan data baru

---

**Tips:** Untuk presentasi tugas, jalankan Web App ini → lebih impressive dan mudah digunakan! 🚀
