#!/usr/bin/env bash
# Thí nghiệm C: YOLOv8n from scratch @640 -> eval test -> lưu bằng chứng.
# Dùng: bash experiments/C_scratch/run.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p logs
NAME=v8n_scratch

make exp-scratch 2>&1 | tee "logs/train_${NAME}.log"

make eval-report NAME="${NAME}"
make save-run NAME="${NAME}"

echo
echo "Xong. Điền bảng kết quả vào experiments/C_scratch/README.md"
echo "rồi commit: git add experiments/C_scratch docs/experiments/${NAME}"
