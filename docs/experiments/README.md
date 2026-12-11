# Bằng chứng các lần train

Thư mục này chứa **bản nhỏ, commit được** của mỗi lần huấn luyện, sinh tự động bằng:

```bash
make save-run                     # mặc định: outputs/vehicle_yolov8n
make save-run NAME=smoke          # hoặc một lần train khác
```

Mỗi thư mục con gồm: `args.yaml`, `results.csv`, `results.png`, ma trận nhầm lẫn, các đường cong,
`train.log` (đã lọc thanh tiến độ), `eval_test_*` (nếu đã chạy `make eval-report`) và `run.json`
(commit hash, phiên bản thư viện, checksum weights, epoch tốt nhất).

Mục đích:

- **Kiểm chứng**: số liệu trong báo cáo truy được về đúng lần train, đúng siêu tham số.
- **Tái lập**: `run.json` ghi commit hash + phiên bản `torch`/`ultralytics` + seed.
- **Nhẹ**: không chứa weights (chỉ SHA-256), nên clone repo vẫn nhanh.

> Không chép `outputs/` hay `logs/` vào git — chỉ commit thư mục này.

## Danh sách lần train

| Lần train | Ghi chú |
|---|---|
| `vehicle_yolov8n` | YOLOv8n, 6 lớp Roboflow, xem `docs/experiments/vehicle_yolov8n/` |
| `v8s_640` | YOLOv8s (TN A), 6 lớp Roboflow, test mAP@50 0,773 — xem `docs/experiments/v8s_640/` |
| `yolo11s_640` | YOLO11s (TN B), 6 lớp Roboflow, test mAP@50 0,774 — xem `docs/experiments/yolo11s_640/` |
