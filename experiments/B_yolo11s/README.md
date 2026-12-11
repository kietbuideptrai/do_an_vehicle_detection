# Thí nghiệm B — Kiến trúc: YOLO11s vs YOLOv8s

**Câu hỏi:** ở cùng độ lớn `s`, thế hệ YOLO11 mới hơn có tốt hơn YOLOv8 trên dataset 6 lớp?

- Lệnh thực tế (Windows, không dùng `make`): xem mục **Cách chạy** bên dưới
- Tên lần train: `yolo11s_640`
- Log: `logs/train_yolo11s_640.log`
- Bằng chứng: `docs/experiments/yolo11s_640/`
- So sánh với: thí nghiệm A (`outputs/v8s_640/`) — **không** so với baseline `n` (khác cả cỡ lẫn thế hệ)

## Cách chạy

```powershell
# 1) Tải data
python -m vehicle_detection.cli download-data
python scripts/split_dataset.py

# 2) Train (RTX 3050 4GB: batch 8; giảm xuống 4 nếu OOM)
$env:PYTHONIOENCODING="utf-8"
python -m vehicle_detection.cli train --data data/vehicle-detection-by9xs-3/data.yaml `
  --model yolo11s.pt --epochs 40 --batch 8 --imgsz 640 --name yolo11s_640 `
  --patience 15 --workers 0 --device 0 2>&1 | Tee-Object -FilePath logs\train_yolo11s_640.log

# 3) Eval test + lưu bằng chứng
python yolov8/eval.py --split test --weights outputs/yolo11s_640/weights/best.pt
python yolov8/save_run.py --name yolo11s_640 --force
```

Ghi chú thực tế: lần chạy dùng `workers=0` (thay vì 4) vì `workers>0` trên Windows gây lỗi `WinError 1455 paging file too small` khi worker nạp PyTorch/CUDA; batch 8 chạy ổn trên RTX 3050 Laptop 4GB (~2,1 GB VRAM).

## Cấu hình thực tế

| Mục | Giá trị |
|---|---|
| Máy | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), CUDA 12.6 |
| Python / torch / ultralytics | 3.13.7 / 2.14.1+cu126 / 8.4.233 |
| Model | `yolo11s.pt` (pretrained COCO), 9.430.114 tham số, 21,7 GFLOPs (fused val: 21,4) |
| Data | `vehicle-detection-by9xs` v3, 6 lớp, 7370 train / 922 val / 919 test |
| imgsz / batch / epochs / patience | 640 / 8 / 40 / 15 |
| workers / optimizer / AMP | 0 / AdamW(lr=0.001, momentum=0.9, auto) / True |
| Thời gian train | **2,88 giờ** (40/40 epoch, không early stop) |
| Epoch tốt nhất (val mAP@50) | epoch 36 — mAP@50 0,7746, mAP@50-95 0,4507 |

## Kết quả (test set, 919 ảnh, 5584 instances)

So sánh với TN A (cùng cỡ `s`, cùng imgsz 640): TN A chưa có kết quả trong repo (`outputs/v8s_640/` chưa tồn tại) nên chỉ ghi số của YOLO11s; cần bổ sung cột TN A khi có.

| | Tham số | GFLOPs | mAP@50 | mAP@50-95 | Tổng giờ |
|---|---:|---:|---:|---:|---:|
| YOLOv8s (TN A) | 11,2M | 28,6 | _chưa có_ | _chưa có_ | _chưa có_ |
| **YOLO11s (TN B)** | **9,4M** | **21,5** | **0,774** | **0,466** | **2,88** |

Metric theo lớp (từ `python yolov8/eval.py --split test --weights outputs/yolo11s_640/weights/best.pt`):

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| **all** | 0.731 | 0.714 | 0.722 | **0.774** | 0.466 |
| bus | 0.802 | 0.857 | 0.828 | 0.895 | 0.617 |
| car | 0.695 | 0.708 | 0.702 | 0.760 | 0.396 |
| microbus | 0.685 | 0.717 | 0.701 | 0.738 | 0.461 |
| motorbike | 0.781 | 0.585 | 0.669 | 0.741 | 0.330 |
| pickup-van | 0.631 | 0.698 | 0.663 | 0.704 | 0.422 |
| truck | 0.793 | 0.716 | 0.752 | 0.808 | 0.568 |

## Nhận xét

- **YOLO11s đạt mAP@50 0,774 / mAP@50-95 0,466 trên test** (val best epoch 36: 0,775 / 0,451), cho thấy transfer learning từ COCO hoạt động tốt trên bộ 6 lớp phương tiện VN.
- Lớp dễ nhất: `bus` (mAP@50 0,895) và `truck` (0,808) — vật thể lớn, đặc trưng rõ. Lớp khó nhất: `pickup-van` (0,704) và `microbus` (0,738) do dễ nhầm với `car`/`truck`; `motorbike` recall thấp (0,585) dù precision cao (0,781) → mô hình bỏ sót xe máy nhỏ/đông.
- So với baseline YOLOv8n (CPU, cùng data): YOLO11s nhỉnh hơn (0,774 vs 0,763 mAP@50; 0,466 vs 0,449 mAP@50-95), nhưng đây là **khác cả cỡ lẫn thế hệ** nên không dùng để kết luận kiến trúc; kết luận kiến trúc phải chờ TN A (YOLOv8s cùng cỡ).
- Về hiệu quả: YOLO11s nhỏ hơn YOLOv8s (9,4M/21,5 GFLOPs vs 11,2M/28,6 GFLOPs) nên kỳ vọng nhanh hơn/nhẹ hơn; chưa đo được FPS so sánh trực tiếp với v8s trên cùng máy vì TN A chưa chạy. Đo trên máy này (RTX 3050 4 GB, batch 1, imgsz 640, 190 ảnh test): **5,7 FPS end-to-end FP32** (175,8 ms/ảnh) và **17,2 FPS end-to-end FP16** (58,2 ms/ảnh, inference 20,1 FPS) — đủ cho demo/near-real-time khi bật half, chưa đạt 30 FPS ở FP32.
- **Hạn chế:** chỉ 1 lần chạy (1 seed), `workers=0` do giới hạn pagefile Windows, TN A chưa có nên chưa trả lời được câu hỏi "YOLO11s có tốt hơn YOLOv8s cùng cỡ không?". Cần bổ sung TN A và (nếu có thời gian) đo FPS cả hai trên cùng máy.

## Checklist

- [x] `make doctor` hiện `device: auto -> cuda:0` (torch.cuda.is_available() = True, RTX 3050 4GB)
- [x] Train xong (40/40 epoch, 2,88h, best epoch 36)
- [x] `make eval-report NAME=yolo11s_640` (eval test → `outputs/eval/yolo11s_640/`)
- [x] `make save-run NAME=yolo11s_640` (`docs/experiments/yolo11s_640/`)
- [x] Commit `experiments/B_yolo11s` + `docs/experiments/yolo11s_640/`
- [x] Điền bảng + nhận xét vào file này
