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

## Kết quả

Train 40 epoch, YOLOv8s pretrained COCO, `imgsz=640`, **batch 8**, patience 15,
seed 0, RTX 2050 4 GB (Windows). Không dừng sớm; epoch tốt nhất là **34** (mAP@50 = 0.7722).

| | Tham số | mAP@50 | mAP@50-95 | Giờ/epoch | Tổng giờ |
|---|---|---|---|---|---|
| YOLOv8n (baseline) | 3,0M | _chờ_ | _chờ_ | _chờ_ | _chờ_ |
| YOLOv8s | 11,2M | **0.772** | 0.447 | ~0,066 h (~4 phút) | 2,63 h |

Metric test theo lớp (`eval.py --split test`, 919 ảnh):

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| **all** | 0.708 | 0.736 | 0.722 | **0.773** | 0.462 |
| bus | 0.792 | 0.878 | 0.833 | 0.902 | 0.612 |
| car | 0.657 | 0.746 | 0.699 | 0.756 | 0.392 |
| microbus | 0.655 | 0.732 | 0.691 | 0.736 | 0.456 |
| motorbike | 0.730 | 0.601 | 0.659 | 0.728 | 0.315 |
| pickup-van | 0.623 | 0.706 | 0.662 | 0.698 | 0.417 |
| truck | 0.789 | 0.755 | 0.772 | 0.815 | 0.581 |

## Nhận xét

- **YOLOv8s đạt mAP@50 = 0.773, mAP@50-95 = 0.462** trên tập test 919 ảnh. So với baseline
  YOLOv8n (đang chờ kết quả CPU) cần cập nhật sau; con số tuyệt đối này đủ để thấy bản `s`
  học tốt 6 lớp của Roboflow.
- **Lớp mạnh nhất: `bus`** (mAP@50 0.902, F1 0.833) và `truck` (0.815 / 0.772) — hai lớp có
  hình dạng đặc trưng, ít nhầm với xe con.
- **Lớp yếu nhất: `motorbike`** (mAP@50 0.728 nhưng recall chỉ 0.601) — bỏ sót khá nhiều xe máy,
  thường do vật thể nhỏ/che khuất trong ảnh giao thông đông. `pickup-van` cũng thấp hơn
  (0.698) vì dễ nhầm với `car`/`microbus`.
- **Chi phí:** 2,63 giờ cho 40 epoch trên RTX 2050 4 GB, batch 8, ~4 phút/epoch; VRAM đỉnh
  khoảng 1,93 GB nên không OOM. Chưa đo FPS trên cùng máy với baseline nên không so tốc độ.
- **Kết luận:** YOLOv8s cho mAP@50 test 0.773 — đủ tốt để dùng cho demo/Gradio. Việc chọn bản
  `s` hay `n` cho demo nên chờ số baseline YOLOv8n cùng split để so trực tiếp; nếu ưu tiên
  nhẹ và nhanh, bản `n` vẫn là lựa chọn hợp lý.

## Checklist

- [x] `doctor` hiện `device: auto -> cuda:0`
- [x] Train xong, không lỗi OOM
- [x] `eval.py --split test` (metric test theo lớp)
- [x] `save_run.py --name v8s_640` → `docs/experiments/v8s_640/`
- [ ] Commit `docs/experiments/v8s_640/`
- [x] Điền bảng + nhận xét vào file này
