# Thí nghiệm B — Kiến trúc: YOLO11s vs YOLOv8s

**Câu hỏi:** ở cùng độ lớn `s`, thế hệ YOLO11 mới hơn có tốt hơn YOLOv8 trên dataset 6 lớp?

- Lệnh: `bash experiments/B_yolo11s/run.sh` (hoặc `make exp-yolo11s`)
- Tên lần train: `yolo11s_640`
- Log: `logs/train_yolo11s_640.log`
- So sánh với: thí nghiệm A (`outputs/v8s_640/`) — **không** so với baseline `n`

## Chạy

```bash
tmux new -s tn-b
bash experiments/B_yolo11s/run.sh

# theo dõi ở terminal khác
make watch NAME=yolo11s_640
```

Lần đầu sẽ tải `yolo11s.pt` (~19 MB). GPU 4 GB dùng `BATCH_S=8`; GPU ≥6 GB có thể dùng 16.

## Kết quả (điền sau khi train + eval xong)

| | Tham số | GFLOPs | mAP@50 | mAP@50-95 | Tổng giờ |
|---|---|---|---|---|---|
| YOLOv8s (TN A) | 11,2M | 28,6 |  |  |  |
| YOLO11s | 9,4M | 21,5 |  |  |  |

Metric theo lớp (dán từ `make eval-report NAME=yolo11s_640`):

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

- YOLO11s nhẹ hơn nhưng mAP thế nào?
- Có lặp lại kết quả UA-DETRAC (YOLO11n thua YOLOv8n) không?
- Kết luận nên chọn kiến trúc nào cho demo.

## Checklist

- [ ] `make doctor` hiện `device: auto -> cuda:0`
- [ ] Train xong
- [ ] `make eval-report NAME=yolo11s_640`
- [ ] `make save-run NAME=yolo11s_640`
- [ ] Commit `docs/experiments/yolo11s_640/`
- [ ] Điền bảng + nhận xét vào file này
