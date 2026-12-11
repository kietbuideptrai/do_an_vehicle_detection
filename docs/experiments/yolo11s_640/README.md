# Lần train `yolo11s_640`

- Lưu lúc: 2026-12-11T10:13:01
- Git commit: `7553b05` (có thay đổi chưa commit)
- Môi trường: Python 3.13.7, torch 2.14.1+cu126, ultralytics 8.4.233
- CPU: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel | CUDA: True
- Đã train: 40 epoch, tổng 2.88 giờ
- Tốt nhất: epoch 36 — mAP@50 **0.7746**, mAP@50-95 0.4507
- `weights/best.pt`: 18.29 MB, SHA-256 `d61f90880b0592e4…`
- `weights/last.pt`: 18.29 MB, SHA-256 `dc7023ce740b9485…`

## Metric theo epoch (từ `results.csv`)

| epoch | box | cls | dfl | P | R | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|---|
| 1 | 1.747 | 1.485 | 1.412 | 0.515 | 0.511 | 0.500 | 0.250 |
| 2 | 1.733 | 1.412 | 1.412 | 0.594 | 0.547 | 0.564 | 0.291 |
| 3 | 1.723 | 1.378 | 1.409 | 0.607 | 0.573 | 0.597 | 0.314 |
| 4 | 1.701 | 1.325 | 1.399 | 0.605 | 0.600 | 0.616 | 0.318 |
| 5 | 1.669 | 1.275 | 1.382 | 0.649 | 0.611 | 0.645 | 0.341 |
| 6 | 1.653 | 1.243 | 1.369 | 0.637 | 0.597 | 0.640 | 0.345 |
| 7 | 1.634 | 1.214 | 1.362 | 0.648 | 0.620 | 0.668 | 0.361 |
| 8 | 1.620 | 1.190 | 1.353 | 0.692 | 0.627 | 0.686 | 0.372 |
| 9 | 1.606 | 1.163 | 1.341 | 0.685 | 0.612 | 0.685 | 0.378 |
| 10 | 1.602 | 1.151 | 1.338 | 0.676 | 0.617 | 0.689 | 0.379 |
| 11 | 1.595 | 1.138 | 1.328 | 0.670 | 0.654 | 0.703 | 0.398 |
| 12 | 1.579 | 1.112 | 1.319 | 0.715 | 0.629 | 0.700 | 0.383 |
| 13 | 1.580 | 1.109 | 1.315 | 0.681 | 0.655 | 0.711 | 0.399 |
| 14 | 1.561 | 1.097 | 1.309 | 0.703 | 0.655 | 0.719 | 0.405 |
| 15 | 1.564 | 1.083 | 1.311 | 0.709 | 0.664 | 0.725 | 0.407 |
| 16 | 1.550 | 1.061 | 1.304 | 0.678 | 0.702 | 0.727 | 0.408 |
| 17 | 1.553 | 1.062 | 1.298 | 0.713 | 0.672 | 0.744 | 0.419 |
| 18 | 1.542 | 1.046 | 1.298 | 0.702 | 0.695 | 0.746 | 0.426 |
| 19 | 1.527 | 1.029 | 1.288 | 0.706 | 0.672 | 0.735 | 0.423 |
| 20 | 1.527 | 1.033 | 1.286 | 0.677 | 0.698 | 0.739 | 0.425 |
| 21 | 1.523 | 1.023 | 1.288 | 0.686 | 0.699 | 0.739 | 0.425 |
| 22 | 1.523 | 1.021 | 1.283 | 0.675 | 0.712 | 0.749 | 0.434 |
| 23 | 1.514 | 1.014 | 1.282 | 0.679 | 0.709 | 0.747 | 0.431 |
| 24 | 1.505 | 0.999 | 1.277 | 0.695 | 0.702 | 0.748 | 0.432 |
| 25 | 1.499 | 0.987 | 1.273 | 0.685 | 0.725 | 0.751 | 0.438 |
| 26 | 1.493 | 0.983 | 1.269 | 0.687 | 0.701 | 0.760 | 0.439 |
| 27 | 1.491 | 0.976 | 1.268 | 0.723 | 0.684 | 0.752 | 0.437 |
| 28 | 1.485 | 0.966 | 1.257 | 0.703 | 0.707 | 0.754 | 0.439 |
| 29 | 1.477 | 0.960 | 1.261 | 0.694 | 0.714 | 0.761 | 0.442 |
| 30 | 1.481 | 0.960 | 1.254 | 0.730 | 0.719 | 0.768 | 0.444 |
| 31 | 1.524 | 0.922 | 1.286 | 0.688 | 0.729 | 0.760 | 0.443 |
| 32 | 1.511 | 0.913 | 1.283 | 0.677 | 0.743 | 0.762 | 0.445 |
| 33 | 1.505 | 0.903 | 1.278 | 0.689 | 0.709 | 0.761 | 0.445 |
| 34 | 1.497 | 0.892 | 1.273 | 0.685 | 0.725 | 0.765 | 0.448 |
| 35 | 1.485 | 0.885 | 1.270 | 0.701 | 0.733 | 0.768 | 0.451 |
| 36 | 1.489 | 0.876 | 1.263 | 0.706 | 0.736 | 0.775 | 0.451 |
| 37 | 1.481 | 0.868 | 1.259 | 0.686 | 0.744 | 0.769 | 0.448 |
| 38 | 1.473 | 0.862 | 1.256 | 0.691 | 0.738 | 0.770 | 0.449 |
| 39 | 1.466 | 0.856 | 1.254 | 0.696 | 0.735 | 0.772 | 0.451 |
| 40 | 1.461 | 0.849 | 1.252 | 0.701 | 0.736 | 0.774 | 0.452 |

## Đánh giá trên tập test

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| **all** | 0.731 | 0.714 | 0.722 | **0.774** | 0.466 |
| bus | 0.802 | 0.857 | 0.828 | 0.895 | 0.617 |
| car | 0.695 | 0.708 | 0.702 | 0.760 | 0.396 |
| microbus | 0.685 | 0.717 | 0.701 | 0.738 | 0.461 |
| motorbike | 0.781 | 0.585 | 0.669 | 0.741 | 0.330 |
| pickup-van | 0.631 | 0.698 | 0.663 | 0.704 | 0.422 |
| truck | 0.793 | 0.716 | 0.752 | 0.808 | 0.568 |

## Tốc độ (đo trên máy train)

```bash
python scripts/benchmark_fps.py --weights outputs/yolo11s_640/weights/best.pt --n 200 --warmup 10 --out docs/experiments/yolo11s_640/fps.json
python scripts/benchmark_fps.py --weights outputs/yolo11s_640/weights/best.pt --n 200 --warmup 10 --half --out docs/experiments/yolo11s_640/fps_fp16_b1.json
```

RTX 3050 Laptop 4 GB, batch 1, imgsz 640, 190 ảnh test:

| Độ chính xác | Cách đo | FPS | ms/ảnh |
|---|---|---|---|
| FP32 | End-to-end (đọc + pre + infer + post) | 5,69 | 175,8 |
| FP32 | Chỉ inference | 5,99 | 167,0 |
| FP16 (`--half`) | End-to-end | **17,17** | **58,2** |
| FP16 (`--half`) | Chỉ inference | **20,14** | **49,6** |

FP16 nhanh gấp ~3 lần vì RTX 3050 có tensor core cho half; loss/mAP không đổi đáng kể khi chỉ
đổi precision lúc suy luận (weights vẫn là FP32). Batch 8 cho kết quả gần như y hệt batch 1
(18,4 FPS end-to-end, 54,2 ms/ảnh) — nút cổ chai nằm ở đọc/tiền xử lý ảnh trên CPU, không phải GPU.

(FPS thấp hơn nhiều so với card desktop; số này dùng để so sánh tương đối trên cùng máy, không
so với FPS của CustomNet/YOLO trên UA-DETRAC.)

## File trong thư mục này

| File | Nội dung |
|---|---|
| `args.yaml` | toàn bộ siêu tham số Ultralytics dùng khi train |
| `results.csv` / `results.png` | loss + metric từng epoch |
| `train.log` | log gốc đã lọc thanh tiến độ: lệnh chạy, môi trường, tóm tắt từng epoch |
| `confusion_matrix*.png` | nhầm lẫn giữa các lớp |
| `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png` | đường cong đánh giá |
| `val_batch*_pred.jpg` | dự đoán thực tế để kiểm tra bằng mắt |
| `run.json` | metadata máy đọc: commit, phiên bản, checksum weights, best epoch |
| `eval_test_*` | metric chính thức trên tập test (nếu đã chạy `make eval-report`) |
| `fps.json` | FPS FP32 đo bằng `scripts/benchmark_fps.py` |
| `fps_fp16_b1.json` | FPS FP16 (`--half`) đo bằng `scripts/benchmark_fps.py` |

> Weights (`best.pt`, `last.pt`) không chép vào đây vì quá nặng; checksum nằm trong `run.json`.
