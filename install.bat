@echo off
echo ============================================
echo   Plaka Tanima Sistemi - Kurulum
echo ============================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [HATA] Python bulunamadi! Lutfen Python 3.9+ yukleyin.
    pause
    exit /b 1
)

echo [1/3] Sanal ortam olusturuluyor...
python -m venv venv
call venv\Scripts\activate.bat

echo.
echo [2/3] Gereksinimler yukleniyor...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo [3/3] Kurulum tamamlandi!
echo.
echo Kullanim ornekleri:
echo   python main.py                              (kamera modu)
echo   python main.py --mode image  --source resim.jpg
echo   python main.py --mode video  --source video.mp4
echo   python main.py --mode camera --source 0
echo.
pause
