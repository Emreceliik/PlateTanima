"""
Plaka Tanıma Sistemi - Ana Uygulama
Desteklenen modlar: resim, video, kamera (gerçek zamanlı)

Kullanım:
    python main.py --mode image  --source resim.jpg
    python main.py --mode video  --source video.mp4
    python main.py --mode camera --source 0
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from utils.plate_detector import detect_plate
from utils.ocr_reader import read_plate_text
from utils.logger import log_plate, init_log


# ----- Sabitler -----
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
MIN_CONFIDENCE = 0.25          # Minimum güven skoru
COOLDOWN_SECONDS = 2.0         # Aynı plakayı tekrar kaydetme bekleme süresi
WINDOW_NAME = "Plaka Tanıma Sistemi"


def draw_overlay(frame: np.ndarray, plate_text: str, confidence: float) -> np.ndarray:
    """Tespit sonuçlarını ekrana çizer."""
    h, w = frame.shape[:2]

    # Arka plan şeridi
    cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)

    if plate_text:
        label = f"PLAKA: {plate_text}   ({confidence * 100:.1f}%)"
        color = (0, 255, 0) if confidence >= MIN_CONFIDENCE else (0, 165, 255)
    else:
        label = "Plaka tespit edilemedi"
        color = (0, 0, 255)

    cv2.putText(frame, label, (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

    cv2.putText(frame, "Q: Cik  |  S: Kaydet", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def process_frame(frame: np.ndarray, source_name: str,
                  last_saved: dict) -> tuple[np.ndarray, str, float]:
    """
    Tek bir kareyi işler: plaka tespit + OCR + loglama.
    Returns:
        (annotated_frame, plate_text, confidence)
    """
    plate_region, enhanced_plate, annotated = detect_plate(frame)

    plate_text = ""
    confidence = 0.0

    if plate_region is not None and enhanced_plate is not None:
        plate_text, confidence = read_plate_text(enhanced_plate)

        if plate_text and confidence >= MIN_CONFIDENCE:
            now = time.time()
            last_time = last_saved.get(plate_text, 0)

            if now - last_time >= COOLDOWN_SECONDS:
                log_plate(plate_text, confidence, source_name)
                last_saved[plate_text] = now

            # Plaka bölgesini köşede göster
            ph, pw = plate_region.shape[:2]
            display_w = min(pw, 300)
            display_h = int(ph * display_w / pw)
            plate_thumb = cv2.resize(plate_region, (display_w, display_h))
            annotated[10:10 + display_h, annotated.shape[1] - display_w - 10:annotated.shape[1] - 10] = plate_thumb

    annotated = draw_overlay(annotated, plate_text, confidence)
    return annotated, plate_text, confidence


def save_snapshot(frame: np.ndarray, plate_text: str):
    """Mevcut kareyi dosyaya kaydeder."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_text = plate_text.replace(" ", "_") if plate_text else "bilinmiyor"
    filename = os.path.join(OUTPUT_DIR, f"{ts}_{safe_text}.jpg")
    cv2.imwrite(filename, frame)
    print(f"[KAYIT] Görüntü kaydedildi: {filename}")


# ───────────────────────────── MODLAR ──────────────────────────────

def run_image_mode(image_path: str):
    """Tek bir resim dosyasını analiz eder."""
    if not os.path.exists(image_path):
        print(f"[HATA] Dosya bulunamadı: {image_path}")
        sys.exit(1)

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[HATA] Resim okunamadı: {image_path}")
        sys.exit(1)

    print(f"[BİLGİ] Resim işleniyor: {image_path}")
    last_saved: dict = {}
    annotated, plate_text, confidence = process_frame(frame, os.path.basename(image_path), last_saved)

    if plate_text:
        print(f"\n{'='*40}")
        print(f"  Tespit Edilen Plaka : {plate_text}")
        print(f"  Güven Skoru         : {confidence * 100:.1f}%")
        print(f"{'='*40}\n")
    else:
        print("\n[SONUÇ] Plaka tespit edilemedi.\n")

    save_snapshot(annotated, plate_text)

    cv2.imshow(WINDOW_NAME, annotated)
    print("Çıkmak için herhangi bir tuşa basın...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video_mode(video_path: str):
    """Video dosyasını kare kare analiz eder."""
    if not os.path.exists(video_path):
        print(f"[HATA] Dosya bulunamadı: {video_path}")
        sys.exit(1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[HATA] Video açılamadı: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_skip = max(1, int(fps // 5))   # Saniyede ~5 kare işle
    frame_count = 0
    last_saved: dict = {}
    last_annotated = None
    last_plate = ""
    last_conf = 0.0

    print(f"[BİLGİ] Video oynatılıyor: {video_path}")
    print("Q: Çık  |  S: Anlık görüntü kaydet")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % frame_skip == 0:
            last_annotated, last_plate, last_conf = process_frame(
                frame, os.path.basename(video_path), last_saved
            )
        elif last_annotated is not None:
            last_annotated = draw_overlay(frame.copy(), last_plate, last_conf)
        else:
            last_annotated = frame.copy()

        cv2.imshow(WINDOW_NAME, last_annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            save_snapshot(last_annotated, last_plate)

    cap.release()
    cv2.destroyAllWindows()


def run_camera_mode(camera_index: int = 0):
    """Gerçek zamanlı kamera analizi."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[HATA] Kamera açılamadı (index: {camera_index})")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_saved: dict = {}
    frame_count = 0
    frame_skip = 3   # Her 3 karede bir işle (performans için)
    last_annotated = None
    last_plate = ""
    last_conf = 0.0

    print("[BİLGİ] Kamera başlatıldı. Gerçek zamanlı plaka tanıma aktif.")
    print("Q: Çık  |  S: Anlık görüntü kaydet")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[HATA] Kamera karesi alınamadı.")
            break

        frame_count += 1
        if frame_count % frame_skip == 0:
            last_annotated, last_plate, last_conf = process_frame(
                frame, "kamera", last_saved
            )
        elif last_annotated is not None:
            last_annotated = draw_overlay(frame.copy(), last_plate, last_conf)
        else:
            last_annotated = frame.copy()

        cv2.imshow(WINDOW_NAME, last_annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            save_snapshot(last_annotated, last_plate)

    cap.release()
    cv2.destroyAllWindows()


# ───────────────────────────── GİRİŞ ───────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Türk Araç Plakası Tanıma Sistemi",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["image", "video", "camera"],
        default="camera",
        help="Çalışma modu:\n"
             "  image  - Tek resim analizi\n"
             "  video  - Video dosyası analizi\n"
             "  camera - Gerçek zamanlı kamera (varsayılan)"
    )
    parser.add_argument(
        "--source", "-s",
        default="0",
        help="Kaynak:\n"
             "  Resim/video modu için dosya yolu\n"
             "  Kamera modu için kamera indexi (varsayılan: 0)"
    )
    return parser.parse_args()


def main():
    init_log()
    args = parse_args()

    print("\n" + "=" * 50)
    print("     TÜRK ARAÇ PLAKASI TANIMA SİSTEMİ")
    print("=" * 50 + "\n")

    if args.mode == "image":
        run_image_mode(args.source)
    elif args.mode == "video":
        run_video_mode(args.source)
    elif args.mode == "camera":
        camera_idx = int(args.source) if args.source.isdigit() else 0
        run_camera_mode(camera_idx)


if __name__ == "__main__":
    main()
