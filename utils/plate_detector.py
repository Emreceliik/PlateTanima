"""
Plaka Tespit Modülü
Görüntüden araç plakasını tespit eder ve keser.
"""

import cv2
import numpy as np
import imutils


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Görüntüyü gri tonlama ve gürültü azaltma ile ön işler."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    return blurred


def find_plate_contour(preprocessed: np.ndarray) -> np.ndarray | None:
    """Kenar tespiti ve kontur analizi ile plaka bölgesini bulur."""
    edged = cv2.Canny(preprocessed, 30, 200)

    contours = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(contours)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)

        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            # Türk plakaları yaklaşık 4.7:1 en-boy oranına sahiptir
            if 2.0 < aspect_ratio < 6.5 and w > 80:
                return approx

    return None


def extract_plate_region(image: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Tespit edilen plaka konturunu görüntüden keser."""
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    x, y, w, h = cv2.boundingRect(contour)
    plate_region = image[y:y + h, x:x + w]
    return plate_region


def enhance_plate(plate: np.ndarray) -> np.ndarray:
    """Plaka görüntüsünü OCR için iyileştirir."""
    # Boyutu büyüt
    scale = max(1, 200 // plate.shape[0])
    plate = cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

    # CLAHE ile kontrast iyileştir
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Gürültü azalt
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)

    # Adaptif eşikleme
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    return thresh


def detect_plate(image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Ana plaka tespit fonksiyonu.

    Returns:
        (plate_region, enhanced_plate, annotated_image) veya (None, None, annotated_image)
    """
    annotated = image.copy()
    preprocessed = preprocess_image(image)
    contour = find_plate_contour(preprocessed)

    if contour is None:
        return None, None, annotated

    # Plakayı işaretle
    cv2.drawContours(annotated, [contour], -1, (0, 255, 0), 3)

    plate_region = extract_plate_region(image, contour)
    enhanced = enhance_plate(plate_region)

    return plate_region, enhanced, annotated
