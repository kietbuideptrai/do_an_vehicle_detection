#!/usr/bin/env bash
# Cài môi trường và chạy thử CustomNet (Linux/macOS).
# Dùng: bash run_demo.sh
set -e
cd "$(dirname "$0")"

PY=python3
if ! command -v "$PY" >/dev/null 2>&1; then
  PY=python
fi

if [ ! -d .venv ]; then
  echo "[1/5] Tạo virtualenv .venv ..."
  "$PY" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[2/5] Cài PyTorch bản CPU (lần đầu có thể vài phút) ..."
  case "$(uname -s)" in
    Linux*) python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu ;;
    *)      python -m pip install torch torchvision ;;
  esac
else
  echo "[2/5] PyTorch đã có sẵn, bỏ qua."
fi

echo "[3/5] Cài các thư viện còn lại ..."
python -m pip install --upgrade pip >/dev/null
python -m pip install -r requirements.txt

echo "[4/5] Kiểm tra mô hình ..."
python check_model.py

echo "[5/5] Chạy dự đoán trên ảnh mẫu ..."
python predict.py --source samples

echo
echo "Xong. Ảnh kết quả nằm trong: $(pwd)/outputs"
