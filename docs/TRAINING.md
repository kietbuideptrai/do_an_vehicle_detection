# Huấn luyện

> Muốn xem tiến độ đang chạy và hiểu từng con số (loss, mAP, thanh tiến độ):
> chạy `make watch` và đọc [`TRAINING_WALKTHROUGH.md`](TRAINING_WALKTHROUGH.md).
> Chia thí nghiệm cho 4 người trong nhóm: [`TEAM_EXPERIMENTS.md`](TEAM_EXPERIMENTS.md).

## Luồng tổng quát

```text
.env (API key)
   │
   ▼
make data ──► data/*.zip → giải nén → data/train/{images,labels}   (9.211 ảnh, CHỈ có train)
   │
   ▼
make split ─► scripts/split_dataset.py ──► data/vehicle-detection-by9xs-3/
   │                                          train 7.370 / val 922 / test 919
   ▼
make train-full ─► src/vehicle_detection/cli.py train
   │                 └─► ultralytics YOLO.train(...)
   ▼
outputs/vehicle_yolov8n/
   ├── weights/best.pt        ← dùng cho demo/eval
   ├── weights/last.pt
   ├── results.csv            ← loss + mAP từng epoch
   ├── results.png
   ├── PR_curve.png, P_curve.png, R_curve.png, F1_curve.png
   ├── confusion_matrix.png
   └── val_batch*.jpg         ← ảnh dự đoán để xem bằng mắt
   │
   ▼
make eval-report ─► mAP trên test (số liệu đưa vào báo cáo)
```

## Bắt đầu từ con số 0

```bash
make data          # 1. tải dataset
make split         # 2. chia train/val/test
make train-smoke   # 3. train thử 3 epoch trên 300 ảnh (~2 phút CPU)
make train-full    # 4. train thật 40 epoch (~9 giờ CPU)
make eval-report   # 5. đánh giá test + xuất CSV theo lớp
```

`make train-smoke` là bước **quan trọng**: nó xác nhận dataset đọc được, `data.yaml` đúng, không lỗi nhãn — trước khi bỏ 9 tiếng cho lần train thật. Đừng bỏ qua.

## Siêu tham số

Lệnh tương ứng trong `Makefile`:

```bash
python -m vehicle_detection.cli train \
    --data data/vehicle-detection-by9xs-3/data.yaml \
    --epochs 40 --batch 16 --imgsz 640 \
    --name vehicle_yolov8n --patience 15 --workers 4
```

| Tham số | Giá trị | Ý nghĩa | Khi nào đổi |
|---|---|---|---|
| `--model` | `yolov8n.pt` | trọng số khởi tạo (pretrained COCO) | `yolov8s.pt` nếu muốn chính xác hơn, chậm hơn ~2× |
| `--epochs` | 40 | số vòng duyệt toàn bộ train | dataset nhỏ → 60–100 |
| `--batch` | 16 | số ảnh mỗi lần cập nhật | hết RAM/VRAM → giảm 8 hoặc 4 |
| `--imgsz` | 640 | kích thước ảnh đầu vào | CPU yếu → 512 (nhanh ~35%, giảm mAP chút) |
| `--patience` | 15 | dừng sớm nếu 15 epoch không cải thiện | tăng nếu muốn train đủ 40 epoch |
| `--workers` | 4 | số process đọc dữ liệu | CPU nhiều core → 4–8; lỗi shared memory → 0 |
| `--device` | `cpu` | thiết bị | có GPU → `0` |
| `--name` | `vehicle_yolov8n` | tên thư mục trong `outputs/` | đặt tên theo thí nghiệm |

Các tham số còn lại (learning rate, optimizer, augmentation) dùng mặc định của Ultralytics — với transfer learning trên 7k ảnh, mặc định thường đã tốt.

### Vì sao khởi tạo từ `yolov8n.pt` thay vì train từ đầu?

YOLOv8n pretrained trên COCO đã học đặc trưng cạnh/ hình khối/ texture. Fine-tune trên 7k ảnh cho kết quả cao hơn nhiều so với train from scratch. Đây chính là điểm so sánh với CustomNet (train từ đầu) trong báo cáo.

### Chạy trên CPU

| Cấu hình | 1 epoch | 40 epoch |
|---|---|---|
| 8 core / 16 thread, batch 16, imgsz 640 | ~13,5 phút | ~9 giờ |

Gợi ý nếu máy yếu hoặc không đủ thời gian:

```bash
# nhanh hơn ~35%
python -m vehicle_detection.cli train --data ... --imgsz 512 --epochs 30 --batch 8

# hoặc train trên subset để có kết quả sớm
make subset && python -m vehicle_detection.cli train --data data/subset/data.yaml --epochs 20
```

Chạy qua đêm và ghi log:

```bash
nohup make train-full > logs/train_full.log 2>&1 &
make watch                      # dashboard gọn, hoặc: tail -f logs/train_full.log
```

Dừng khi cần: `pkill -f "vehicle_detection.cli train"` (weights tốt nhất tính đến lúc dừng vẫn nằm ở `last.pt`).

### Chạy trên GPU (nếu có)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
DEVICE=0 make train-full
```

## Đọc kết quả

Sau khi train, xem `outputs/vehicle_yolov8n/results.csv` (mở bằng Excel/pandas) hoặc `results.png`.

Các cột quan trọng:

| Cột | Ý nghĩa |
|---|---|
| `train/box_loss`, `cls_loss`, `dfl_loss` | loss huấn luyện — phải giảm dần |
| `metrics/precision(B)` | trong các box dự đoán, bao nhiêu % đúng |
| `metrics/recall(B)` | trong các box thật, bắt được bao nhiêu % |
| `metrics/mAP50(B)` | mAP ở IoU 0,5 — chỉ số chính để so sánh |
| `metrics/mAP50-95(B)` | trung bình mAP ở IoU 0,5→0,95 — khắt khe hơn |

**Dấu hiệu cần chú ý:**

- train loss giảm nhưng val mAP giảm/không tăng → **overfit** → tăng augmentation, giảm epoch, hoặc thêm dữ liệu
- cả hai đều cao và không giảm → **underfit / lỗi dữ liệu** → kiểm tra `data.yaml`, nhãn, learning rate
- mAP của `truck` luôn thấp → bình thường (chỉ 2,67% box), ghi vào phần hạn chế

Xem ảnh trong `val_batch*.jpg` (có cặp `*_labels.jpg` / `*_pred.jpg`) để phát hiện lỗi nhãn bằng mắt — cách nhanh nhất để biết dataset có vấn đề.

Đánh giá trên test và lấy số theo từng lớp:

```bash
make eval-report
```

## Các thí nghiệm gợi ý (cho báo cáo)

Mỗi thí nghiệm nên chạy với cùng split và ghi lại vào `docs/RESULTS.md`.

| # | Thí nghiệm | Câu hỏi cần trả lời |
|---|---|---|
| 1 | YOLOv8n baseline (40 epoch, 640) | kết quả gốc |
| 2 | imgsz 512 vs 640 | đánh đổi tốc độ / độ chính xác |
| 3 | batch 8 vs 16 | ảnh hưởng của batch size |
| 4 | YOLOv8s vs YOLOv8n | tham số nhiều hơn có đáng không |
| 5 | CustomNet from scratch | pretrained đáng giá bao nhiêu mAP |
| 6 | Ablation: bỏ hẳn augmentation | augmentation mặc định đóng góp bao nhiêu |

Mẹo: mỗi lần đổi tham số, đổi luôn `--name` (vd `--name v8n_img512`) để không ghi đè kết quả cũ.

## Những lỗi hay gặp

| Hiện tượng | Nguyên nhân thường gặp |
|---|---|
| `nc` không khớp số lớp / mAP gần 0 | `CLASS_NAMES` sai thứ tự so với `data.yaml` |
| `0 background` trong confusion matrix | nhãn sai định dạng hoặc thiếu file `.txt` |
| Loss = NaN | learning rate quá cao hoặc nhãn có toạ độ ngoài [0,1] |
| Train xong nhưng `make demo` vẫn dùng COCO | `outputs/vehicle_yolov8n/weights/best.pt` chưa tồn tại — kiểm tra `make doctor` |
| `DataLoader worker ... exited unexpectedly` | giảm `--workers 2` hoặc `--workers 0` |
