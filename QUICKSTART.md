# Panduan Cepat - Model Deteksi Keamanan ATM

## 🎯 Quick Start Guide

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verifikasi Setup

```bash
python src/verify_setup.py
```

### 3. Siapkan Dataset Real

Pastikan dataset sudah ada di:

```text
data/raw/celeba/
data/raw/face_mask/
```

Lalu buat CSV gabungan:

```bash
python scripts/prepare_real_dataset.py
```

Output-nya:

```text
data/processed/combined_labels.csv
```

### 4. Training Model Real Dataset

Training model dengan script:

```bash
python scripts/train_real_model.py --epochs 10
```

Untuk test cepat dulu, bisa pakai sampel kecil:

```bash
python scripts/train_real_model.py --epochs 1 --fine-tune-epochs 0 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

Script akan:
- Load `data/processed/combined_labels.csv`
- Build model MobileNetV2
- Train dengan dataset real CelebA + Face Mask
- Save model ke `models/face_security_model_final.keras`
- Save threshold ke `models/thresholds.json`

⚠️ **Catatan:** CelebA punya label `Eyeglasses`, bukan khusus `Sunglasses`. Jadi label kacamata hitam masih berupa pendekatan/proxy dari label kacamata.

### 5. Testing Inference

Setelah model trained, test dengan:

```bash
# Single image
python src/inference.py --image path/to/test.jpg

# Batch processing
python src/inference.py --folder path/to/images/

# Real-time webcam
python src/inference.py --webcam
```

## 📊 Untuk Tugas Kuliah

### Checklist Pengumpulan:

- [ ] **Notebook Training** (`notebooks/train_model.ipynb`)
  - Sudah ada penjelasan lengkap di setiap step
  - Include output dari training (loss curves, metrics)
  
- [ ] **Laporan/Report** (buat sendiri)
  - Penjelasan problem dan approach
  - Arsitektur model (diagram)
  - Training results dan analysis
  - Confusion matrix dan metrics
  - Discussion: limitation dan improvement
  
- [ ] **Model File** (`models/face_security_model_final.h5`)
  - Model hasil training
  
- [ ] **Demo/Presentasi** (optional)
  - Video testing model dengan webcam
  - Screenshot hasil inference
  
- [ ] **Source Code**
  - `src/inference.py` - inference script
  - `src/utils.py` - helper functions

### Tips:

1. **Dataset Real** adalah prioritas #1:
   - Download dari Kaggle atau CelebA
   - Minimal 1000+ images untuk setiap kategori
   - Label dengan benar

2. **Analisis Hasil**:
   - Jangan hanya print accuracy
   - Analisis di mana model salah
   - Diskusikan why dan how to improve

3. **Visualization**:
   - Include sample images dengan predictions
   - Confusion matrix untuk setiap label
   - Training curves (loss, accuracy)

## 🔧 Troubleshooting

### Error: "No module named 'tensorflow'"
```bash
pip install tensorflow
```

### Error: "Cannot read image"
- Check path ke image
- Support format: .jpg, .jpeg, .png, .bmp

### Model terlalu lama training
- Kurangi EPOCHS di notebook (misal 20 instead of 50)
- Atau pakai GPU jika available

### Hasil tidak bagus
- NORMAL jika pakai synthetic data!
- Ganti dengan dataset real untuk hasil proper

## 📞 Need Help?

1. Check README.md untuk dokumentasi lengkap
2. Run `python src/verify_setup.py` untuk check setup
3. Lihat error message dengan teliti
4. Google error message jika stuck

Good luck! 🚀
