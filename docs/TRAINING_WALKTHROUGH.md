# Xem và hiểu quá trình huấn luyện

Tài liệu này trả lời 2 câu hỏi: **xem tiến độ train ở đâu** và **mỗi con số hiện ra nghĩa là gì**.

## 1. Xem nhanh trong lúc train

### Cách 1 — dashboard gọn (khuyến nghị)

```bash
make watch
```

Màn hình cập nhật mỗi 10 giây:

```text
Lần train : outputs/vehicle_yolov8n
Log       : logs/train_full.log

Đã xong   : 3 epoch | tốt nhất: epoch 2 (mAP50 0.543)

  ep     box     cls     dfl |      P      R  mAP50 mAP50-95 |        lr   phút
-------------------------------------------------------------------------------
   1   1.747   1.801   1.404 |  0.505  0.490  0.474    0.232 |  0.000333   13.0
   2   1.708   1.415   1.373 |  0.595  0.524  0.543    0.275 |  0.000649   26.6
   3   1.699   1.378   1.374 |  0.556  0.522  0.531    0.273 |  0.000950   39.7

Đang chạy : epoch 4/40 — 73% (339/461 batch), 1.6 s/batch, epoch này đã chạy 8:44, còn ~3:20
```

Lấy một ảnh chụp rồi thoát: `python scripts/watch_training.py --once`.

> Script chỉ đọc file, **không can thiệp** vào tiến trình train, nên mở bao nhiêu cửa sổ cũng được.

### Cách 2 — log thô của Ultralytics

```bash
tail -f logs/train_full.log
```

Log dùng ký tự `\r` nên trong terminal sẽ thấy thanh tiến độ tự cập nhật. Nếu chạy `make train-full` trực tiếp (không redirect), log không được ghi ra file — khi đó dùng `make watch --name <tên>` vẫn xem được phần `results.csv`.

### Cách 3 — đọc bảng kết quả từng epoch

```bash
column -s, -t < outputs/vehicle_yolov8n/results.csv | less -S
```

Hoặc mở bằng Excel / pandas. Cột nào nghĩa là gì: xem mục 5.

## 2. Một epoch diễn ra những gì

Với cấu hình hiện tại: 7.370 ảnh train, batch 16 → **461 batch/epoch**; sau đó validate trên 922 ảnh.

```text
epoch bắt đầu
│
├─ TRAIN (461 batch)
│   lặp từng batch 16 ảnh:
│     1. lấy ảnh + nhãn, augment (flip, màu, scale, mosaic…)
│     2. forward qua YOLOv8n  → dự đoán box + lớp cho 3 mức lưới (stride 8/16/32)
│     3. tính loss = 7.5·box + 0.5·cls + 1.5·dfl
│     4. backward (lan truyền ngược) → cập nhật trọng số bằng optimizer
│   → trung bình loss của epoch ghi vào results.csv (cột train/*)
│
├─ VALIDATE (922 ảnh, không augment, không cập nhật trọng số)
│   → tính Precision, Recall, mAP@50, mAP@50-95
│   → nếu mAP@50 tốt hơn mọi epoch trước: lưu weights/best.pt
│   → luôn lưu weights/last.pt
│
├─ cập nhật learning rate theo cosine schedule
└─ nếu 15 epoch liên tiếp không cải thiện: dừng sớm (patience = 15)
```

Sau epoch đầu tiên, Ultralytics vẽ thêm `results.png`, `PR_curve.png`, `confusion_matrix.png`… trong `outputs/vehicle_yolov8n/`.

### 3 loss nói lên điều gì

| Loss | Tên đầy đủ | Đo cái gì | Dấu hiệu tốt |
|---|---|---|---|
| `box_loss` | CIoU loss | box dự đoán lệch bao nhiêu so với box thật (vị trí + kích thước) | giảm dần |
| `cls_loss` | BCE loss | xác suất gán sai lớp (6 lớp + background) | giảm dần |
| `dfl_loss` | Distribution Focal Loss | độ "sắc" của phân bố 4 cạnh box | giảm dần |

Loss **train** luôn giảm nếu mọi thứ bình thường. Loss **val** giảm rồi có thể tăng lại → dấu hiệu overfit.

## 3. Đọc thanh tiến độ của Ultralytics

Một dòng trong log:

```text
       4/40         0G      1.699      1.378      1.374        129        640: 73% ━━━ 339/461 1.6s/it 8:44<3:20
```

| Vị trí | Ý nghĩa |
|---|---|
| `4/40` | epoch hiện tại / tổng epoch |
| `0G` | bộ nhớ GPU đang dùng (máy CPU nên luôn 0G) |
| `1.699 1.378 1.374` | box_loss, cls_loss, dfl_loss trung bình của epoch đang chạy |
| `129` | số instance (box) đã thấy trong epoch này |
| `640` | kích thước ảnh đầu vào |
| `73%` + thanh | tiến độ trong epoch |
| `339/461` | batch hiện tại / tổng batch |
| `1.6s/it` | giây mỗi batch |
| `8:44<3:20` | đã chạy / dự kiến còn lại **của epoch này** |

## 4. Sau khi train xong xem gì

| File | Nội dung | Cách đọc |
|---|---|---|
| `results.png` | loss + metric theo epoch | loss giảm, mAP tăng rồi chững = bình thường |
| `results.csv` | số liệu gốc của `results.png` | bảng chi tiết, dễ so sánh |
| `confusion_matrix.png` | nhầm lẫn giữa 6 lớp + background | nhìn hàng `microbus`/`bus` xem có lẫn nhau không |
| `PR_curve.png`, `F1_curve.png` | precision–recall, F1 theo ngưỡng conf | chọn ngưỡng conf hợp lý |
| `train_batch0.jpg` | ảnh train **sau augment** | kiểm tra augment có phá ảnh không |
| `val_batch*_pred.jpg` | dự đoán trên val | kiểm tra bằng mắt, phát hiện nhãn sai |
| `weights/best.pt` | weights tốt nhất (theo mAP@50 val) | dùng cho demo/eval |
| `weights/last.pt` | weights ở epoch cuối | dùng khi muốn train tiếp |

Xem metric chi tiết từng lớp trên tập **test**:

```bash
make eval-report     # in bảng + lưu outputs/eval/<tên lần train>/test_per_class.csv
make save-run        # -> docs/experiments/<tên>/ (đủ bằng chứng để nộp kèm báo cáo)
```

## 5. Ý nghĩa các cột trong `results.csv`

| Cột | Ý nghĩa |
|---|---|
| `epoch` | số thứ tự epoch (bắt đầu từ 1) |
| `time` | tổng giây đã train (không tính validate) |
| `train/box_loss`, `train/cls_loss`, `train/dfl_loss` | loss trung bình trên tập train |
| `metrics/precision(B)` | trong các box mô hình nói "có xe", bao nhiêu % đúng |
| `metrics/recall(B)` | trong các xe thật, mô hình bắt được bao nhiêu % |
| `metrics/mAP50(B)` | mAP tại IoU ≥ 0,5 — **chỉ số chính** |
| `metrics/mAP50-95(B)` | trung bình mAP tại 10 ngưỡng IoU 0,5→0,95 — khắt khe hơn |
| `val/box_loss`, `val/cls_loss`, `val/dfl_loss` | loss trên tập val (không dùng để cập nhật trọng số) |
| `lr/pg0..2` | learning rate của 3 nhóm tham số (backbone/neck/head) |

## 6. Những hiện tượng thường gặp

| Hiện tượng | Cách hiểu |
|---|---|
| mAP dao động vài % giữa các epoch | bình thường, nhất là khi val chỉ 922 ảnh |
| `val/*_loss` tăng trong khi `train/*_loss` vẫn giảm | bắt đầu overfit → giảm epoch, tăng augment, thêm dữ liệu |
| mAP epoch đầu đã ~0.45 | nhờ transfer learning từ COCO, không phải train from scratch |
| mAP của `truck` thấp hơn hẳn | `truck` chỉ chiếm 2,7% số box — ghi vào phần hạn chế của báo cáo |
| train rất chậm (1,6 s/batch) | CPU-only là vậy; `--imgsz 512` nhanh hơn ~35% |
| train dừng trước 40 epoch | early stopping: 15 epoch không cải thiện mAP@50 |

## 7. TensorBoard (tuỳ chọn, cho lần train sau)

Ultralytics có sẵn callback TensorBoard nhưng mặc định tắt:

```bash
uv pip install --python .venv/bin/python tensorboard
.venv/bin/yolo settings tensorboard=True
make train-full        # lần train mới sẽ ghi log TensorBoard
tensorboard --logdir outputs
```

Mở <http://localhost:6006> để xem loss/metric theo từng batch. **Lưu ý:** chỉ áp dụng cho lần train bắt đầu sau khi bật, không gắn được vào lần đang chạy.

## 8. Bài tập để hiểu sâu hơn

1. Chạy `make train-smoke` rồi `make watch --name smoke`: so sánh đường cong loss với lần train full.
2. Mở `outputs/vehicle_yolov8n/train_batch0.jpg`, đếm xem augment đã lật/mosaic ảnh thế nào.
3. Train lại với `--imgsz 512` và `--name v8n_512`, so `results.csv` về tốc độ và mAP.
4. Đổi `--batch 8` và quan sát loss nhiễu hơn hay mượt hơn.
5. Đọc `confusion_matrix.png` sau khi train xong, tìm cặp lớp bị nhầm nhiều nhất.

Kiến thức nền và công thức chi tiết của YOLO: xem [tài liệu Ultralytics](https://docs.ultralytics.com/) mục *YOLOv8 → Train*.
