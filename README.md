# Türk Araç Plakası Tanıma Sistemi

OpenCV + EasyOCR tabanlı gerçek zamanlı plaka tespit ve okuma uygulaması.

## Özellikler

- Resim, video ve gerçek zamanlı kamera desteği
- Türk plaka formatı optimizasyonu
- Otomatik CSV loglama (`output/plaka_log.csv`)
- Anlık görüntü kaydetme (S tuşu)
- CLAHE kontrast iyileştirme
- Adaptif eşikleme ile OCR kalitesi artırımı

## Kurulum

### Hızlı Kurulum (Windows)
```
install.bat
```

### Manuel Kurulum
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
```

> **Not:** İlk çalıştırmada EasyOCR modeli (~300MB) indirilir. İnternet bağlantısı gereklidir.

## Kullanım

### Kamera (Gerçek Zamanlı)
```bash
python main.py
python main.py --mode camera --source 0
```

### Resim Analizi
```bash
python main.py --mode image --source test_images/araba.jpg
```

### Video Analizi
```bash
python main.py --mode video --source test_images/trafik.mp4
```

## Tuş Kısayolları

| Tuş | İşlev |
|-----|-------|
| `Q` | Uygulamayı kapat |
| `S` | Anlık görüntü kaydet |

## Proje Yapısı

```
PlateTanima/
├── main.py                  # Ana uygulama
├── requirements.txt         # Bağımlılıklar
├── install.bat              # Windows kurulum scripti
├── utils/
│   ├── plate_detector.py    # OpenCV tabanlı plaka tespiti
│   ├── ocr_reader.py        # EasyOCR tabanlı metin okuma
│   └── logger.py            # CSV loglama modülü
├── output/                  # Kaydedilen görüntüler ve loglar
└── test_images/             # Test görüntüleri için klasör
```

## Teknik Detaylar

### Plaka Tespit Algoritması
1. Bilateral filtre ile gürültü azaltma
2. Canny kenar tespiti
3. Kontur analizi + dörtgen filtreleme
4. En-boy oranı kontrolü (2.0 – 6.5 arası)

### OCR Pipeline
1. CLAHE kontrast iyileştirme
2. Gürültü azaltma (fastNlMeansDenoising)
3. Adaptif Gaussian eşikleme
4. EasyOCR (Türkçe + İngilizce model)
5. Plaka formatı temizleme ve doğrulama

## Gereksinimler

- Python 3.9+
- OpenCV 4.8+
- EasyOCR 1.7+
- PyTorch 2.0+ (CPU yeterli, GPU isteğe bağlı)
