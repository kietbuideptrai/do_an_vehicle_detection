@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo [1/5] Tao virtualenv .venv ...
    py -3.12 -m venv .venv 2>nul
    if not exist .venv\Scripts\python.exe (
        py -3 -m venv .venv 2>nul
    )
    if not exist .venv\Scripts\python.exe (
        python -m venv .venv
    )
)

call .venv\Scripts\activate.bat

python -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo [2/5] Cai PyTorch ban CPU ^(lan dau co the vai phut^) ...
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :error
) else (
    echo [2/5] PyTorch da co san, bo qua.
)

echo [3/5] Cai cac thu vien con lai ...
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt || goto :error

echo [4/5] Kiem tra mo hinh ...
python check_model.py || goto :error

echo [5/5] Chay du doan tren anh mau ...
python predict.py --source samples || goto :error

echo.
echo Xong. Anh ket qua nam trong: %cd%\outputs
pause
exit /b 0

:error
echo.
echo [LOI] Cai dat/chay that bai. Xem thong bao phia tren.
echo Goi y: can Python 3.10-3.12. Neu pip loi khi cai torch, hay cai Python 3.12
echo tu https://www.python.org/downloads/ roi chay lai.
pause
exit /b 1
