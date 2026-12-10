#!/usr/bin/env bash
# Thí nghiệm A: YOLOv8s @640 -> eval test -> lưu bằng chứng.
# Dùng: bash experiments/A_yolov8s/run.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p logs
NAME=v8s_640

make exp-v8s BATCH_S="${BATCH_S:-8}" 2>&1 | tee "logs/train_${NAME}.log"

make eval-report NAME="${NAME}"
make save-run NAME="${NAME}"

echo
echo "Xong. Điền bảng kết quả vào experiments/A_yolov8s/README.md"
echo "rồi commit: git add experiments/A_yolov8s docs/experiments/${NAME}"
