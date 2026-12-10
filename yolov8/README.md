# Nhánh YOLOv8 — Roboflow 6 lớp

Phần **mô hình dùng transfer learning**: YOLOv8 pretrained COCO, fine-tune trên dataset
`vehicle-detection-by9xs` (9.211 ảnh, 6 lớp `bus, car, microbus, motorbike, pickup-van, truck`).

## Lệnh chính

```bash
make data          # tải dataset Roboflow (cần ROBOFLOW_API_KEY)
make split         # chia stratified 80/10/10
make train-smoke   # 3 epoch / 300 ảnh — kiểm tra pipeline (~2 phút CPU)
make train-full    # 40 epoch / 7.370 ảnh — kết quả chính
make watch         # theo dõi tiến độ realtime (NAME=<run> cho lần khác)
make eval-report   # metric test theo lớp -> outputs/eval/<run>/
make save-run      # lưu bằng chứng -> docs/experiments/<run>/
make export        # export ONNX
```

Thí nghiệm nhóm (GPU): `make exp-v8s`, `make exp-yolo11s`, `make exp-scratch` —
xem [`../experiments/README.md`](../experiments/README.md).

## Cấu hình baseline

| Tham số | Giá trị |
|---|---|
| Model | YOLOv8n (`yolov8n.pt`, COCO pretrained) |
| Ảnh | 640×640, batch 16, 40 epoch, patience 15 |
| Optimizer | AdamW tự chọn, LR cosine |
| Seed | 0 |
| Kết quả | [`../docs/RESULTS.md`](../docs/RESULTS.md) |

## File trong thư mục

| File | Việc |
|---|---|
| `eval.py` | đánh giá test, xuất Precision/Recall/F1/mAP theo lớp |
| `watch.py` | dashboard tiến độ train (đọc `results.csv` + log) |
| `save_run.py` | chép args, metric, biểu đồ, log sạch, checksum vào `docs/experiments/` |
| `TRAINING.md` | quy trình, siêu tham số, thí nghiệm gợi ý |
| `WALKTHROUGH.md` | giải thích loss/metric, cách đọc thanh tiến độ |
| `MODEL_CHOICE.md` | YOLOv8n có phải CNN? vì sao chọn nó, các phương án khác |

Code huấn luyện/suy luận dùng chung nằm ở `src/vehicle_detection/` (CLI + Gradio + config).
