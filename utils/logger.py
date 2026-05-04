"""
Loglama ve kayıt modülü.
Tespit edilen plakaları CSV dosyasına kaydeder.
"""

import csv
import os
from datetime import datetime


LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "output", "plaka_log.csv")


def init_log():
    """Log dosyasını başlatır, başlık yoksa ekler."""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Tarih", "Saat", "Plaka", "Güven Skoru (%)", "Kaynak"])


def log_plate(plate_text: str, confidence: float, source: str = "unknown"):
    """Tespit edilen plakayı log dosyasına yazar."""
    init_log()
    now = datetime.now()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            plate_text,
            f"{confidence * 100:.1f}",
            source
        ])
    print(f"[LOG] Kaydedildi: {plate_text} (Güven: {confidence * 100:.1f}%)")
