"""
Inference Script untuk Model Deteksi Keamanan ATM
Mendeteksi: Kacamata Hitam, Topi, dan Masker pada Wajah

Usage:
    # Inference pada single image
    python inference.py --image path/to/image.jpg

    # Inference pada folder
    python inference.py --folder path/to/images/

    # Real-time inference dengan webcam
    python inference.py --webcam

    # Adjust threshold
    python inference.py --image test.jpg --threshold 0.7
"""

import os
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import cv2
from tensorflow import keras

# Configuration
IMG_SIZE = 224
LABELS = ['has_sunglasses', 'has_hat', 'has_mask']
DEFAULT_THRESHOLD = 0.5

# Model path (relative to script location)
BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'face_security_model_final.keras'
THRESHOLDS_PATH = BASE_DIR / 'models' / 'thresholds.json'


def load_thresholds(path=None):
    """Load per-label thresholds dari JSON jika ada."""
    path = path or THRESHOLDS_PATH
    if Path(path).exists():
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return None


class ATMSecurityChecker:
    """
    Class untuk melakukan inference pada model deteksi keamanan ATM
    """

    def __init__(self, model_path, threshold=DEFAULT_THRESHOLD):
        """
        Initialize checker

        Args:
            model_path: Path ke model file (.keras)
            threshold: Probability threshold untuk deteksi (default: 0.5)
        """
        print(f"Loading model from: {model_path}")
        self.model = keras.models.load_model(model_path)
        self.threshold = threshold
        self.labels = LABELS
        self.saved_thresholds = load_thresholds()
        if self.saved_thresholds:
            print(f"Per-label thresholds loaded: {self.saved_thresholds}")
        print(f"Model loaded successfully. Global threshold: {threshold}")

    def crop_largest_face_bgr(self, image):
        """
        Crop wajah terbesar dari BGR image.

        Model dilatih dengan gambar wajah aligned/crop. Jika input berupa full-body,
        crop wajah dulu supaya distribusi input mirip dataset training.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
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

        # Padding cukup besar agar topi/masker/kacamata tetap masuk crop.
        pad_x = int(w * 0.45)
        pad_top = int(h * 0.70)
        pad_bottom = int(h * 0.55)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_top)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_bottom)

        return image[y1:y2, x1:x2]

    def preprocess_image(self, image):
        """
        Preprocess image untuk inference

        Args:
            image: OpenCV image (BGR format)

        Returns:
            Raw RGB float32 image batch ready for model
        """
        # Crop wajah dulu agar input tidak berupa full body/background.
        face_crop = self.crop_largest_face_bgr(image)

        # Resize ke IMG_SIZE x IMG_SIZE
        img_resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))

        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        # Add batch dimension — raw float32 [0, 255]
        # PENTING: model hasil training real sudah mengandung preprocess_input,
        # jadi jangan panggil preprocess_input lagi di inference.
        img_array = np.expand_dims(img_rgb, axis=0).astype('float32')

        return img_array

    def check_security(self, image):
        """
        Check apakah wajah aman untuk transaksi ATM

        Args:
            image: OpenCV image (BGR format)

        Returns:
            dict: {
                'is_safe': bool,
                'predictions': dict dengan probabilitas setiap atribut,
                'detected_items': list item yang terdeteksi,
                'message': pesan untuk user
            }
        """
        # Preprocess
        img_prep = self.preprocess_image(image)

        # Predict
        predictions = self.model.predict(img_prep, verbose=0)[0]

        # Parse results
        detected_items = []
        predictions_dict = {}

        for label, prob in zip(self.labels, predictions):
            predictions_dict[label] = float(prob)
            label_threshold = self.saved_thresholds.get(label, self.threshold) if self.saved_thresholds else self.threshold
            if prob > label_threshold:
                item_name = label.replace('has_', '').replace('_', ' ').title()
                detected_items.append(item_name)

        # Determine safety
        is_safe = len(detected_items) == 0

        # Generate message
        if is_safe:
            message = "✅ AMAN - Transaksi dapat dilanjutkan"
        else:
            items_str = ", ".join(detected_items)
            message = f"⚠️ TIDAK AMAN - Terdeteksi: {items_str}"

        return {
            'is_safe': is_safe,
            'predictions': predictions_dict,
            'detected_items': detected_items,
            'message': message
        }

    def process_image_file(self, image_path, display=True, save_output=None):
        """
        Process single image file

        Args:
            image_path: Path ke image file
            display: Display result dengan OpenCV window
            save_output: Path untuk save output image (optional)

        Returns:
            Result dictionary
        """
        print(f"\nProcessing: {image_path}")

        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Error: Cannot read image from {image_path}")
            return None

        # Check security
        result = self.check_security(image)

        # Print result
        print(f"Result: {result['message']}")
        print(f"Predictions: {result['predictions']}")

        # Visualize
        if display or save_output:
            vis_image = self.visualize_result(image, result)

            if display:
                cv2.imshow('ATM Security Check', vis_image)
                print("Press any key to continue...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()

            if save_output:
                cv2.imwrite(save_output, vis_image)
                print(f"Output saved to: {save_output}")

        return result

    def process_folder(self, folder_path, save_results=True):
        """
        Process all images dalam folder

        Args:
            folder_path: Path ke folder dengan images
            save_results: Save hasil ke JSON file

        Returns:
            List of results
        """
        folder = Path(folder_path)
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

        # Find all images
        image_files = []
        for ext in image_extensions:
            image_files.extend(folder.glob(f'*{ext}'))
            image_files.extend(folder.glob(f'*{ext.upper()}'))

        print(f"\nFound {len(image_files)} images in {folder_path}")

        results = []
        for img_path in image_files:
            result = self.process_image_file(img_path, display=False)
            if result:
                result['file'] = str(img_path)
                results.append(result)

        # Summary
        safe_count = sum(1 for r in results if r['is_safe'])
        unsafe_count = len(results) - safe_count
        total = len(results)

        print("\n" + "="*60)
        print("SUMMARY:")
        print(f"  Total images: {total}")
        if total > 0:
            print(f"  Safe: {safe_count} ({safe_count/total*100:.1f}%)")
            print(f"  Unsafe: {unsafe_count} ({unsafe_count/total*100:.1f}%)")
        print("="*60)

        # Save results
        if save_results:
            output_file = folder / 'security_check_results.json'
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {output_file}")

        return results

    def webcam_inference(self, camera_id=0):
        """
        Real-time inference menggunakan webcam

        Args:
            camera_id: Camera ID (default: 0)
        """
        print(f"\nStarting webcam inference (Camera ID: {camera_id})")
        print("Press 'q' to quit, 's' to save screenshot")

        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"Error: Cannot open camera {camera_id}")
            return

        frame_count = 0
        screenshot_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Cannot read frame")
                break

            # Process setiap N frames untuk performance
            if frame_count % 5 == 0:
                result = self.check_security(frame)
                vis_frame = self.visualize_result(frame, result)
            else:
                vis_frame = frame

            # Display
            cv2.imshow('ATM Security - Webcam', vis_frame)

            # Keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                screenshot_path = f'screenshot_{screenshot_count}.jpg'
                cv2.imwrite(screenshot_path, vis_frame)
                print(f"Screenshot saved: {screenshot_path}")
                screenshot_count += 1

            frame_count += 1

        cap.release()
        cv2.destroyAllWindows()
        print("Webcam inference stopped")

    def visualize_result(self, image, result):
        """
        Visualize hasil deteksi pada image

        Args:
            image: OpenCV image
            result: Result dictionary dari check_security()

        Returns:
            Image dengan visualization
        """
        vis_image = image.copy()
        h, w = vis_image.shape[:2]

        # Color berdasarkan safety
        color = (0, 255, 0) if result['is_safe'] else (0, 0, 255)  # Green/Red

        # Draw border
        thickness = 5
        cv2.rectangle(vis_image, (0, 0), (w, h), color, thickness)

        # Add text background
        text_bg_height = 120
        overlay = vis_image.copy()
        cv2.rectangle(overlay, (0, h - text_bg_height), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, vis_image, 0.4, 0, vis_image)

        # Status text
        status = "AMAN" if result['is_safe'] else "TIDAK AMAN"
        cv2.putText(vis_image, status, (10, h - 80),
                   cv2.FONT_HERSHEY_BOLD, 1.2, color, 3)

        # Detected items
        if result['detected_items']:
            items_text = ", ".join(result['detected_items'])
            cv2.putText(vis_image, f"Terdeteksi: {items_text}", (10, h - 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Probabilities
        prob_text = " | ".join([f"{k.split('_')[1][:3]}: {v:.2f}"
                                for k, v in result['predictions'].items()])
        cv2.putText(vis_image, prob_text, (10, h - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return vis_image


def main():
    parser = argparse.ArgumentParser(
        description='ATM Security Checker - Deteksi Kacamata, Topi, Masker'
    )

    parser.add_argument('--image', type=str, help='Path ke single image')
    parser.add_argument('--folder', type=str, help='Path ke folder dengan images')
    parser.add_argument('--webcam', action='store_true', help='Real-time webcam inference')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID (default: 0)')
    parser.add_argument('--model', type=str, default=str(MODEL_PATH),
                       help='Path ke model file')
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD,
                       help='Detection threshold (default: 0.5)')
    parser.add_argument('--save', type=str, help='Path untuk save output image')
    parser.add_argument('--no-display', action='store_true',
                       help='Tidak display hasil (hanya print)')

    args = parser.parse_args()

    # Validate
    if not args.image and not args.folder and not args.webcam:
        parser.print_help()
        print("\nError: Harus specify --image, --folder, atau --webcam")
        sys.exit(1)

    # Check model exists
    if not Path(args.model).exists():
        print(f"Error: Model tidak ditemukan di {args.model}")
        print(f"Pastikan model sudah ditraining dan tersimpan di lokasi yang benar")
        sys.exit(1)

    # Initialize checker
    checker = ATMSecurityChecker(args.model, args.threshold)

    # Process
    if args.image:
        checker.process_image_file(
            args.image,
            display=not args.no_display,
            save_output=args.save
        )

    elif args.folder:
        checker.process_folder(args.folder)

    elif args.webcam:
        checker.webcam_inference(args.camera)


if __name__ == '__main__':
    main()
