#!/usr/bin/env bash
# Thí nghiệm B: YOLO11s @640 -> eval test -> lưu bằng chứng.
# Dùng: bash experiments/B_yolo11s/run.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p logs
NAME=yolo11s_640

make exp-yolo11s BATCH_S="${BATCH_S:-8}" 2>&1 | tee "logs/train_${NAME}.log"

make eval-report NAME="${NAME}"
make save-run NAME="${NAME}"

echo
echo "Xong. Điền bảng kết quả vào experiments/B_yolo11s/README.md"
echo "rồi commit: git add experiments/B_yolo11s docs/experiments/${NAME}"
