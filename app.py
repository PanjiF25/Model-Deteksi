"""
Streamlit Web App - Model Deteksi Keamanan ATM
Interface user-friendly untuk deteksi kacamata hitam, topi, dan masker

Usage:
    streamlit run app.py
"""

import json

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import time

# Configuration
IMG_SIZE = 224
LABELS = ['has_sunglasses', 'has_hat', 'has_mask']
LABEL_NAMES = {
    'has_sunglasses': 'Kacamata Hitam',
    'has_hat': 'Topi',
    'has_mask': 'Masker'
}
MODEL_PATH = Path('models/face_security_model_final.keras')
THRESHOLDS_PATH = Path('models/thresholds.json')

# Page config
st.set_page_config(
    page_title="ATM Security Check",
    page_icon="🏧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .safe-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #d4edda;
        border: 2px solid #28a745;
        color: #155724;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
    }
    .unsafe-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        color: #721c24;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
    }
    .metric-card {
        padding: 15px;
        border-radius: 8px;
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load model dengan caching"""
    if not MODEL_PATH.exists():
        return None
    try:
        model = keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def load_thresholds():
    """Load per-label thresholds dari JSON jika ada."""
    if THRESHOLDS_PATH.exists():
        try:
            with open(THRESHOLDS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def ensure_rgb_image(image):
    """Convert PIL/numpy image ke RGB numpy array."""
    if isinstance(image, Image.Image):
        image = np.array(image)

    if len(image.shape) == 2:  # Grayscale
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:  # RGBA
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    return image


def crop_largest_face_rgb(image):
    """
    Crop wajah terbesar dari RGB image.

    Model dilatih dengan gambar wajah aligned/crop. Jika user upload gambar full-body,
    model harus menerima area wajah, bukan badan/background.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        # Fallback untuk foto full-body: ambil area atas-tengah agar badan/background
        # tidak mendominasi input model.
        img_h, img_w = image.shape[:2]
        x1 = int(img_w * 0.25)
        x2 = int(img_w * 0.75)
        y1 = 0
        y2 = int(img_h * 0.60)
        return image[y1:y2, x1:x2]

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    img_h, img_w = image.shape[:2]

    # Padding dibuat cukup besar agar topi/masker/kacamata tetap masuk crop.
    pad_x = int(w * 0.45)
    pad_top = int(h * 0.70)
    pad_bottom = int(h * 0.55)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_top)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_bottom)

    return image[y1:y2, x1:x2]


def preprocess_image(image):
    """
    Preprocess image untuk model.

    PENTING: Model sudah mengandung preprocess_input di dalamnya,
    jadi di sini kita hanya crop wajah + resize + convert ke float32 [0, 255].
    JANGAN panggil preprocess_input lagi!
    """
    image = ensure_rgb_image(image)
    face_crop = crop_largest_face_rgb(image)

    # Resize face crop ke input model
    img_resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))

    # Add batch dimension — raw float32 [0, 255]
    img_array = np.expand_dims(img_resized, axis=0).astype('float32')

    return img_array


def check_security(image, model, threshold=0.5):
    """Check keamanan ATM. Supports per-label thresholds from thresholds.json."""
    # Preprocess
    img_prep = preprocess_image(image)

    # Predict
    predictions = model.predict(img_prep, verbose=0)[0]

    # Load per-label thresholds (fallback ke global threshold)
    saved_thresholds = load_thresholds()

    # Parse results
    detected_items = []
    predictions_dict = {}

    for label, prob in zip(LABELS, predictions):
        predictions_dict[label] = float(prob)
        label_threshold = saved_thresholds.get(label, threshold) if saved_thresholds else threshold
        if prob > label_threshold:
            detected_items.append(LABEL_NAMES[label])

    # Determine safety
    is_safe = len(detected_items) == 0

    return {
        'is_safe': is_safe,
        'predictions': predictions_dict,
        'detected_items': detected_items
    }


def display_result(result, image):
    """Display hasil deteksi"""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Input Image", use_container_width=True)

    with col2:
        if result['is_safe']:
            st.markdown(
                '<div class="safe-box">✅ AMAN<br>Transaksi Dapat Dilanjutkan</div>',
                unsafe_allow_html=True
            )
        else:
            items = ", ".join(result['detected_items'])
            st.markdown(
                f'<div class="unsafe-box">⚠️ TIDAK AMAN<br>Terdeteksi: {items}</div>',
                unsafe_allow_html=True
            )

        # Show probabilities
        st.markdown("### Probabilitas Deteksi")
        for label, prob in result['predictions'].items():
            label_name = LABEL_NAMES[label]
            percentage = prob * 100

            # Color based on probability
            if prob > 0.5:
                color = "#dc3545"  # Red
            else:
                color = "#28a745"  # Green

            st.markdown(f"**{label_name}:** {percentage:.1f}%")
            st.progress(prob)


def main():
    # Header
    st.title("🏧 Sistem Keamanan ATM")
    st.markdown("### Deteksi Kacamata Hitam, Topi, dan Masker pada Wajah")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Pengaturan")

        # Mode selection
        mode = st.radio(
            "Pilih Mode:",
            ["📸 Upload Gambar", "📹 Kamera Webcam", "ℹ️ Informasi"]
        )

        # Threshold slider
        threshold = st.slider(
            "Threshold Deteksi",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="Threshold lebih rendah = lebih sensitif (lebih aman untuk ATM)"
        )

        st.markdown("---")
        st.markdown("""
        **Cara Penggunaan:**
        1. Pilih mode (Upload atau Webcam)
        2. Input gambar wajah
        3. Lihat hasil deteksi
        4. Transaksi hanya diizinkan jika AMAN
        """)

    # Load model
    model = load_model()

    if model is None:
        st.error("⚠️ Model belum tersedia!")
        st.info("""
        **Model belum ditraining.** Untuk menggunakan aplikasi ini:
        1. Siapkan dataset: `python scripts/prepare_real_dataset.py`
        2. Training model: `python scripts/train_real_model.py`
        3. Refresh halaman ini
        """)
        return

    # Main content based on mode
    if mode == "📸 Upload Gambar":
        st.header("Upload Gambar Wajah")

        uploaded_file = st.file_uploader(
            "Pilih gambar (JPG, PNG, JPEG)",
            type=['jpg', 'jpeg', 'png'],
            help="Upload foto wajah untuk dianalisis"
        )

        if uploaded_file is not None:
            # Load image
            image = Image.open(uploaded_file)

            # Check security
            with st.spinner("Menganalisis gambar..."):
                result = check_security(image, model, threshold)

            # Display result
            display_result(result, image)

            # Additional info
            with st.expander("ℹ️ Detail Teknis"):
                st.json({
                    'is_safe': result['is_safe'],
                    'detected_items': result['detected_items'],
                    'probabilities': {
                        LABEL_NAMES[k]: f"{v*100:.2f}%"
                        for k, v in result['predictions'].items()
                    }
                })

    elif mode == "📹 Kamera Webcam":
        st.header("Kamera Webcam")

        st.info("💡 Ambil foto dari webcam untuk analisis real-time")

        # Camera input
        camera_photo = st.camera_input("Ambil foto")

        if camera_photo is not None:
            # Load image
            image = Image.open(camera_photo)

            # Check security
            with st.spinner("Menganalisis gambar..."):
                result = check_security(image, model, threshold)

            # Display result
            display_result(result, image)

    elif mode == "ℹ️ Informasi":
        st.header("Tentang Aplikasi")

        st.markdown("""
        ## Sistem Keamanan ATM - Deteksi Wajah Tertutup

        Aplikasi ini menggunakan **Deep Learning** untuk mendeteksi apakah seseorang memakai:
        - 🕶️ **Kacamata Hitam** (Sunglasses)
        - 🧢 **Topi** (Hat/Cap)
        - 😷 **Masker** (Face Mask)

        ### Cara Kerja

        1. **Upload gambar** atau **ambil foto** dari webcam
        2. Model menganalisis wajah menggunakan **MobileNetV2** (Transfer Learning)
        3. Sistem mendeteksi 3 atribut secara bersamaan (multi-label classification)
        4. Jika terdeteksi salah satu atribut → **TIDAK AMAN** (transaksi ditolak)
        5. Jika tidak terdeteksi → **AMAN** (transaksi dapat dilanjutkan)

        ### Teknologi

        - **Model:** MobileNetV2 Transfer Learning
        - **Framework:** TensorFlow/Keras
        - **Interface:** Streamlit
        - **Task:** Multi-label Classification

        ### Threshold

        Threshold menentukan sensitivitas deteksi:
        - **Rendah (0.3):** Lebih sensitif → lebih aman, tapi bisa false positive
        - **Medium (0.5):** Balance antara akurasi dan sensitivitas
        - **Tinggi (0.7):** Kurang sensitif → ada risiko false negative

        Untuk ATM security, disarankan menggunakan threshold **medium-low (0.4-0.5)**.

        ### Keamanan & Privacy

        - ✅ Semua processing dilakukan **lokal** (tidak ada data dikirim ke server)
        - ✅ Gambar tidak disimpan secara permanen
        - ✅ Model hanya mendeteksi atribut, bukan identitas

        ### Batasan

        - Model perlu ditraining dengan **dataset real** untuk hasil optimal
        - Performa terbaik dengan pencahayaan yang baik
        - Wajah harus terlihat jelas (tidak blur)

        ---

        **Dibuat untuk:** Tugas Mini Proyek 3 - Deep Learning
        **Arsitektur:** MobileNetV2 Transfer Learning
        **License:** MIT
        """)


if __name__ == '__main__':
    main()
