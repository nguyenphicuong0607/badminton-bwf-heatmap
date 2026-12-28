@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ====================================================================
echo   PIPELINE TV1 -^> TV2 -^> TV3 (XUAT FILE CSV SACH GUI TV4)
echo ====================================================================

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" --version >nul 2>nul
    if not errorlevel 1 (
        ".venv\Scripts\python.exe" app_tv1_to_tv3.py
        goto :check_exit
    )
)

where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py app_tv1_to_tv3.py
    goto :check_exit
)

where python >nul 2>nul
if %ERRORLEVEL%==0 (
    python app_tv1_to_tv3.py
    goto :check_exit
)

echo [LOI] Khong tim thay Python. Vui long cai Python 3.10+ va chay: pip install -r ..\requirements.txt
pause
exit /b 1

:check_exit
if not %ERRORLEVEL%==0 (
    echo.
    echo [LOI] Chuong trinh ket thuc voi ma loi %ERRORLEVEL%.
    pause
)
