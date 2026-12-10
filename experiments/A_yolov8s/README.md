# Thí nghiệm A — Độ lớn mô hình: YOLOv8s vs YOLOv8n

**Câu hỏi:** tăng từ bản `n` lên bản `s` có cải thiện mAP đủ để đánh đổi tốc độ/VRAM không?

- Lệnh: `bash experiments/A_yolov8s/run.sh` (hoặc `make exp-v8s`)
- Tên lần train: `v8s_640`
- Log: `logs/train_v8s_640.log`
- So sánh với: baseline YOLOv8n (`outputs/vehicle_yolov8n/`)

## Chạy

```bash
tmux new -s tn-a          # nên chạy trong tmux để không mất train khi đóng terminal
bash experiments/A_yolov8s/run.sh

# theo dõi ở terminal khác
make watch NAME=v8s_640
```

GPU 4 GB dùng `BATCH_S=8` (mặc định); GPU ≥6 GB có thể `BATCH_S=16 bash experiments/A_yolov8s/run.sh`.

## Kết quả (điền sau khi train + eval xong)

| | Tham số | mAP@50 | mAP@50-95 | Giờ/epoch | Tổng giờ |
|---|---|---|---|---|---|
| YOLOv8n (baseline) | 3,0M |  |  |  |  |
| YOLOv8s | 11,2M |  |  |  |  |

Metric theo lớp (dán từ `make eval-report NAME=v8s_640`):

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| all |  |  |  |  |  |
| bus |  |  |  |  |  |
| car |  |  |  |  |  |
| microbus |  |  |  |  |  |
| motorbike |  |  |  |  |  |
| pickup-van |  |  |  |  |  |
| truck |  |  |  |  |  |

## Nhận xét

- mAP tăng/giảm bao nhiêu so với baseline?
- Thời gian tăng bao nhiêu lần? Có đáng không?
- Lớp nào hưởng lợi nhiều nhất?
- Kết luận: nên dùng bản nào cho demo, vì sao?

## Checklist

- [ ] `make doctor` hiện `device: auto -> cuda:0`
- [ ] Train xong, không lỗi OOM
- [ ] `make eval-report NAME=v8s_640`
- [ ] `make save-run NAME=v8s_640`
- [ ] Commit `docs/experiments/v8s_640/`
- [ ] Điền bảng + nhận xét vào file này
