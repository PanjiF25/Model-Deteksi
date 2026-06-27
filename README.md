# Model Deteksi Keamanan ATM
## Deteksi Kacamata Hitam, Topi, dan Masker pada Wajah

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Deskripsi Proyek

Proyek ini mengembangkan model deep learning untuk **sistem keamanan ATM** yang dapat mendeteksi apakah seseorang memakai aksesoris yang menutupi wajah:

- 🕶️ **Kacamata Hitam** (Sunglasses)
- 🧢 **Topi** (Hat/Cap)
- 😷 **Masker** (Face Mask)

**Tujuan:** Mencegah transaksi ATM jika wajah pengguna tertutup, untuk meningkatkan keamanan dan identifikasi.

**Pendekatan:** Multi-label Classification menggunakan Transfer Learning dengan **MobileNetV2**.

---

## 🎯 Fitur Utama

- ✅ **Transfer Learning** dengan MobileNetV2 (pre-trained on ImageNet)
- ✅ **Multi-label Classification** (deteksi 3 atribut secara bersamaan)
- ✅ **Real-time Inference** support (webcam integration)
- ✅ **Lightweight Model** (cocok untuk edge deployment)
- ✅ **Comprehensive Evaluation** (confusion matrix, classification report)
- ✅ **Easy-to-use Inference Script** (CLI interface)

---

## 📁 Struktur Proyek

```
model-deteksi/
├── notebooks/
│   └── train_model.ipynb          # Training notebook (lengkap dengan dokumentasi)
├── data/
│   ├── raw/                        # Dataset mentah
│   └── processed/                  # Dataset yang sudah diproses
├── models/
│   ├── best_model.h5               # Best model dari training
│   ├── face_security_model_final.h5 # Final model
│   └── model_config.json           # Model configuration
├── src/
│   ├── inference.py                # Inference script untuk production
│   └── utils.py                    # Utility functions
├── requirements.txt                # Python dependencies
└── README.md                       # Dokumentasi ini
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository (jika menggunakan git)
git clone <repository-url>
cd model-deteksi

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# atau
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Siapkan Dataset Real

Pastikan dataset sudah berada di struktur berikut:

```text
data/raw/
├── celeba/
│   ├── img_align_celeba/
│   ├── list_attr_celeba.csv
│   └── list_eval_partition.csv
└── face_mask/
    └── data/
        ├── with_mask/
        └── without_mask/
```

Buat CSV gabungan untuk training:

```bash
python scripts/prepare_real_dataset.py
```

Output:

```text
data/processed/combined_labels.csv
```

### 3. Training Model

Training model dengan dataset real:

```bash
python scripts/train_real_model.py --epochs 10
```

Untuk test cepat/smoke test:

```bash
python scripts/train_real_model.py --epochs 1 --fine-tune-epochs 0 --max-train-samples 512 --max-val-samples 128 --max-test-samples 128
```

Script akan menyimpan model ke:

```text
models/face_security_model_final.keras
```

**Note:** CelebA menyediakan label `Eyeglasses`, bukan khusus `Sunglasses`. Pada pipeline ini, `Eyeglasses` dipakai sebagai proxy untuk label kacamata/kacamata hitam.

### 4. Inference

#### Single Image

```bash
python src/inference.py --image path/to/image.jpg
```

#### Batch Processing (Folder)

```bash
python src/inference.py --folder path/to/images/
```

#### Real-time Webcam

```bash
python src/inference.py --webcam
```

#### Custom Threshold

```bash
python src/inference.py --image test.jpg --threshold 0.7
```

---

## 📊 Dataset

### ⚠️ Important: Dataset untuk Tugas Nyata

Project awalnya memakai **synthetic data** untuk demonstrasi pipeline training. Untuk hasil yang bisa dipakai pada foto/webcam asli, gunakan pipeline dataset real dengan CelebA + Face Mask Dataset:

```bash
python scripts/prepare_real_dataset.py
python scripts/train_real_model.py --epochs 10
```

### Rekomendasi Dataset Publik:

#### 1. **CelebA (Recommended)**
- **URL:** http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
- **Size:** 200K+ celebrity faces
- **Attributes:** Sudah memiliki labels `Wearing_Hat`, `Eyeglasses`
- **Kelebihan:** Large-scale, diverse, sudah ada annotations

#### 2. **Face Mask Detection Dataset**
- **URL:** https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset
- **Size:** 12K images
- **Classes:** with_mask, without_mask
- **Kelebihan:** Fokus pada mask detection

#### 3. **Kombinasi Dataset**
Untuk hasil terbaik, combine multiple datasets:
- CelebA untuk sunglasses dan hat detection
- Face Mask Dataset untuk mask detection
- Kumpulkan data tambahan sendiri untuk kasus spesifik ATM

### Format Dataset yang Dibutuhkan:

```
data/raw/
├── images/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
└── labels.csv
```

**labels.csv format:**
```csv
filename,has_sunglasses,has_hat,has_mask
img_001.jpg,1,0,0
img_002.jpg,0,1,1
...
```

---

## 🏗️ Arsitektur Model

### Transfer Learning dengan MobileNetV2

```
Input (224x224x3)
    ↓
MobileNetV2 (pre-trained, frozen)
    ↓
GlobalAveragePooling2D
    ↓
Dropout(0.3)
    ↓
Dense(256, relu)
    ↓
Dropout(0.3)
    ↓
Dense(128, relu)
    ↓
Dense(3, sigmoid)  ← Output: [has_sunglasses, has_hat, has_mask]
```

### Mengapa MobileNetV2?

- ✅ **Lightweight:** ~3.5M parameters (vs ResNet50 ~25M)
- ✅ **Fast Inference:** <100ms pada CPU, <10ms pada GPU
- ✅ **Good Accuracy:** Pre-trained features dari ImageNet
- ✅ **Edge-Friendly:** Bisa di-deploy ke Raspberry Pi, Jetson Nano
- ✅ **Mobile-Ready:** Mudah convert ke TFLite

---

## 📈 Model Performance

### Training Configuration

- **Image Size:** 224x224
- **Batch Size:** 32
- **Epochs:** 50 (dengan EarlyStopping)
- **Optimizer:** Adam (lr=0.001)
- **Loss:** Binary Crossentropy (multi-label)
- **Metrics:** Accuracy, Precision, Recall, AUC

### Callbacks

- **ModelCheckpoint:** Save best model berdasarkan val_loss
- **EarlyStopping:** Stop jika tidak ada improvement (patience=10)
- **ReduceLROnPlateau:** Reduce learning rate saat plateau (factor=0.5)

### Expected Results (dengan Real Dataset)

| Metric | Sunglasses | Hat | Mask | Overall |
|--------|------------|-----|------|---------|
| Accuracy | ~95% | ~93% | ~96% | ~94% |
| Precision | ~93% | ~91% | ~95% | ~93% |
| Recall | ~94% | ~92% | ~94% | ~93% |
| F1-Score | ~93% | ~91% | ~95% | ~93% |

**Note:** Results di atas adalah estimasi dengan dataset real yang cukup besar (>10K images). Synthetic data akan memberikan hasil yang tidak reliable.

---

## 🔧 Advanced Usage

### Fine-Tuning Model

Setelah training phase 1 (frozen base), Anda bisa fine-tune:

```python
# Unfreeze top layers dari base model
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Recompile dengan learning rate lebih kecil
model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Continue training
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    callbacks=callbacks
)
```

### Threshold Tuning

Default threshold adalah 0.5. Untuk ATM security yang lebih strict:

```python
# Threshold lebih rendah = lebih sensitif = lebih aman
checker = ATMSecurityChecker(model_path, threshold=0.3)
```

**Trade-off:**
- Threshold tinggi (0.7): Lebih banyak false negatives (orang dengan aksesoris lolos)
- Threshold rendah (0.3): Lebih banyak false positives (orang tanpa aksesoris ditolak)

Untuk ATM security, lebih baik false positive daripada false negative.

### Model Optimization untuk Deployment

#### 1. Convert ke TensorFlow Lite

```python
import tensorflow as tf

# Convert
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save
with open('face_security_model.tflite', 'wb') as f:
    f.write(tflite_model)
```

#### 2. Quantization untuk Edge Devices

```python
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_quant_model = converter.convert()
```

---

## 💡 Next Steps & Improvements

### 1. Dataset Real
⚠️ **PRIORITY 1:** Replace synthetic data dengan dataset real

### 2. Additional Features
- [ ] Face detection preprocessing (MTCNN, RetinaFace)
- [ ] Multi-face detection (reject jika ada >1 wajah)
- [ ] Liveness detection (anti-spoofing)
- [ ] Age estimation (untuk validasi tambahan)

### 3. Model Improvements
- [ ] Ensemble multiple models
- [ ] Test arsitektur lain (EfficientNet, ResNet)
- [ ] Hyperparameter tuning (Grid Search, Bayesian Optimization)
- [ ] Data augmentation lebih agresif

### 4. Deployment
- [ ] REST API dengan Flask/FastAPI
- [ ] Docker containerization
- [ ] Edge deployment (Raspberry Pi, Jetson Nano)
- [ ] Cloud deployment (AWS Lambda, GCP Cloud Functions)

### 5. Monitoring & Production
- [ ] Logging system
- [ ] A/B testing framework
- [ ] Model retraining pipeline
- [ ] Performance monitoring dashboard

---

## 🤝 Contributing

Contributions are welcome! Silakan buat pull request atau open issue untuk:
- Bug fixes
- Feature requests
- Documentation improvements
- Dataset recommendations

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Tugas Mini Proyek 3 - Deep Learning**

Jika ada pertanyaan atau issue, silakan hubungi melalui [email] atau buat issue di repository.

---

## 🙏 Acknowledgments

- **TensorFlow/Keras** - Deep Learning framework
- **MobileNetV2** - Pre-trained model
- **CelebA Dataset** - Face attributes dataset
- **Kaggle** - Face mask detection datasets

---

## 📚 References

1. Sandler, M., et al. (2018). "MobileNetV2: Inverted Residuals and Linear Bottlenecks"
2. Liu, Z., et al. (2015). "Deep Learning Face Attributes in the Wild"
3. Howard, A., et al. (2017). "MobileNets: Efficient Convolutional Neural Networks"

---

**Good luck with your project! 🚀**
