# Thí nghiệm C — Transfer learning: YOLOv8n from scratch

**Câu hỏi:** bỏ trọng số COCO, train đúng kiến trúc YOLOv8n từ đầu thì mất bao nhiêu mAP?

- Lệnh: `bash experiments/C_scratch/run.sh` (hoặc `make exp-scratch`)
- Tên lần train: `v8n_scratch`
- Log: `logs/train_v8n_scratch.log`
- So sánh với: baseline YOLOv8n pretrained (`outputs/vehicle_yolov8n/`)

## Chạy

```bash
tmux new -s tn-c
bash experiments/C_scratch/run.sh

# theo dõi ở terminal khác
make watch NAME=v8n_scratch
```

Script dùng `--model yolov8n.yaml` (đúng kiến trúc, không nạp trọng số pretrained).

## Kết quả (điền sau khi train + eval xong)

| | Pretrained | mAP@50 | mAP@50-95 | Epoch tốt nhất | Dừng sớm? |
|---|---|---|---|---|---|
| YOLOv8n (baseline) | COCO |  |  |  |  |
| YOLOv8n scratch | không |  |  |  |  |

Metric theo lớp (dán từ `make eval-report NAME=v8n_scratch`):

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

- Pretrained giúp bao nhiêu điểm mAP?
- Bản scratch mất bao nhiêu epoch để đạt mức baseline đạt ngay epoch 1?
- So sánh định tính với CustomNet (tự viết, test mAP@50 0,138) — không so số trực tiếp.

## Checklist

- [ ] `make doctor` hiện `device: auto -> cuda:0`
- [ ] Train xong (hoặc early stop — ghi rõ epoch)
- [ ] `make eval-report NAME=v8n_scratch`
- [ ] `make save-run NAME=v8n_scratch`
- [ ] Commit `docs/experiments/v8n_scratch/`
- [ ] Điền bảng + nhận xét vào file này
