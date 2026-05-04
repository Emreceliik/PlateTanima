"""
OCR Modülü
Plaka görüntüsündeki metni EasyOCR ile okur.
"""

import re
import numpy as np
import easyocr


_reader: easyocr.Reader | None = None


def get_reader() -> easyocr.Reader:
    """EasyOCR okuyucusunu başlatır (singleton pattern)."""
    global _reader
    if _reader is None:
        print("[OCR] EasyOCR modeli yükleniyor... (ilk çalıştırmada biraz sürebilir)")
        _reader = easyocr.Reader(["tr", "en"], gpu=False)
        print("[OCR] Model yüklendi.")
    return _reader


def clean_plate_text(raw_text: str) -> str:
    """
    Ham OCR metnini temizler ve Türk plaka formatına dönüştürür.
    Türk plaka formatı: 2 harf + 1-3 rakam + 2-4 harf/rakam  (örn: 34 ABC 1234)
    """
    text = raw_text.upper().strip()
    text = re.sub(r"[^A-Z0-9]", "", text)

    # Yaygın OCR hatalarını düzelt
    corrections = {
        "0": "O",  # rakam 0 -> harf O (harf beklenen yerde)
        "1": "I",
        "8": "B",
    }

    # Türk plaka regex: İL KODU (2 rakam) + HARF(LER) + RAKAM(LAR)
    # Örnek: 34ABC1234, 06AB123
    pattern = re.compile(r"^(\d{2})([A-Z]{1,3})(\d{2,4})([A-Z]{0,2})$")
    match = pattern.match(text)
    if match:
        parts = list(match.groups())
        return " ".join(p for p in parts if p)

    return text


def read_plate_text(plate_image: np.ndarray) -> tuple[str, float]:
    """
    Plaka görüntüsündeki metni okur.

    Args:
        plate_image: Gri tonlamalı veya renkli plaka görüntüsü (numpy array)

    Returns:
        (metin, güven_skoru) tuple'ı
    """
    reader = get_reader()

    results = reader.readtext(plate_image, detail=1, paragraph=False)

    if not results:
        return "", 0.0

    # Tüm tespitleri birleştir
    texts = []
    confidences = []
    for (_, text, confidence) in results:
        if confidence > 0.1:
            texts.append(text)
            confidences.append(confidence)

    if not texts:
        return "", 0.0

    combined_text = " ".join(texts)
    avg_confidence = float(np.mean(confidences))

    cleaned = clean_plate_text(combined_text)
    return cleaned, avg_confidence
