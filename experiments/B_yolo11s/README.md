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

So sánh với TN A (YOLOv8s, cùng cỡ `s`, cùng imgsz 640; TN A train trên RTX 2050 4 GB):

| | Tham số | GFLOPs | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Tổng giờ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s (TN A) | 11,2M | 28,6 | 0,708 | 0,736 | 0,722 | 0,773 | 0,462 | 2,63 (RTX 2050) |
| **YOLO11s (TN B)** | **9,4M** | **21,5** | **0,731** | 0,714 | **0,722** | **0,774** | **0,466** | **2,88** (RTX 3050) |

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
- So với baseline YOLOv8n (CPU, cùng data): YOLO11s nhỉnh hơn (0,774 vs 0,763 mAP@50; 0,466 vs 0,449 mAP@50-95), nhưng đây là **khác cả cỡ lẫn thế hệ** nên không dùng để kết luận kiến trúc.
- **So với TN A (YOLOv8s cùng cỡ) — câu trả lời chính:** hai mô hình gần như hòa nhau trên test (YOLO11s 0,774/0,466 vs YOLOv8s 0,773/0,462; chênh 0,001 mAP@50 và 0,004 mAP@50-95, dưới mức nhiễu giữa các seed). YOLO11s có precision cao hơn (0,731 vs 0,708) nhưng recall thấp hơn (0,714 vs 0,736); F1 bằng nhau (0,722). Theo lớp, YOLO11s nhỉnh ở `motorbike` (0,741 vs 0,728) và `pickup-van` (0,704 vs 0,698), kém hơn ở `bus` (0,895 vs 0,902) và `truck` (0,808 vs 0,815). → **Nâng cấp kiến trúc YOLOv8s → YOLO11s không tạo khác biệt độ chính xác có ý nghĩa trên dataset này**; lợi ích thực tế là mô hình nhẹ hơn (9,4M vs 11,2M tham số; 21,5 vs 28,6 GFLOPs) nên phù hợp máy yếu hơn.
- Về hiệu quả: YOLO11s nhẹ hơn YOLOv8s (9,4M/21,5 GFLOPs vs 11,2M/28,6 GFLOPs). Chưa so FPS trực tiếp với TN A vì TN A chưa đo FPS và chạy trên GPU khác (RTX 2050). Đo trên máy này (RTX 3050 4 GB, batch 1, imgsz 640, 190 ảnh test): **5,7 FPS end-to-end FP32** (175,8 ms/ảnh) và **17,2 FPS end-to-end FP16** (58,2 ms/ảnh, inference 20,1 FPS) — đủ cho demo/near-real-time khi bật half, chưa đạt 30 FPS ở FP32.
- **Hạn chế:** chỉ 1 lần chạy (1 seed) mỗi thí nghiệm; `workers=0` do giới hạn pagefile Windows; TN A và TN B chạy trên hai GPU khác nhau (RTX 2050 vs RTX 3050) nên không so trực tiếp thời gian train/FPS. Muốn kết luận chắc hơn cần chạy nhiều seed và đo FPS cả hai trên cùng máy.

## Checklist

- [x] `make doctor` hiện `device: auto -> cuda:0` (torch.cuda.is_available() = True, RTX 3050 4GB)
- [x] Train xong (40/40 epoch, 2,88h, best epoch 36)
- [x] `make eval-report NAME=yolo11s_640` (eval test → `outputs/eval/yolo11s_640/`)
- [x] `make save-run NAME=yolo11s_640` (`docs/experiments/yolo11s_640/`)
- [x] Commit `experiments/B_yolo11s` + `docs/experiments/yolo11s_640/`
- [x] Điền bảng + nhận xét vào file này
