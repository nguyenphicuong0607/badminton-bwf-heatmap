@echo off
chcp 65001 >nul
setlocal

set "ROOT=%~dp0"
set "APP=%ROOT%pipeline_TV1_to_TV3\app_tv1_to_tv3.py"
set "PY="

REM Tu dong do Python hop le (uu tien moi truong co du cv2 + torch + pandas)
for %%C in (
    "%ROOT%.venv\Scripts\python.exe"
    "%USERPROFILE%\miniconda3\envs\badminton-cv\python.exe"
    "%USERPROFILE%\anaconda3\envs\badminton-cv\python.exe"
) do (
    if not defined PY if exist "%%~C" (
        "%%~C" -c "import cv2, torch, pandas" >nul 2>nul
        if not errorlevel 1 set "PY=%%~C"
    )
)

if not defined PY (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -c "import cv2, torch, pandas" >nul 2>nul
        if not errorlevel 1 set "PY=py"
    )
)

if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 (
        python -c "import cv2, torch, pandas" >nul 2>nul
        if not errorlevel 1 set "PY=python"
    )
)

if not defined PY (
    where py >nul 2>nul
    if not errorlevel 1 set "PY=py"
)

if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)

if not defined PY (
    echo [LOI] Khong tim thay Python tren may. Vui long cai Python 3.10+ va chay:
    echo       pip install -r "%ROOT%requirements.txt"
    pause
    exit /b 1
)

echo [INFO] Su dung Python: %PY%
echo Dang mo phan mem Phan tich Ban do nhiet Cau long...
if /I "%PY%"=="py" (
    py "%APP%"
) else if /I "%PY%"=="python" (
    python "%APP%"
) else (
    "%PY%" "%APP%"
)

if errorlevel 1 (
    echo.
    echo [LOI] Ung dung dong voi ma loi %ERRORLEVEL%.
    pause
)

endlocal
