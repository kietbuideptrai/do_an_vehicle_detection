# Kết quả

Cập nhật file này mỗi khi chạy xong một thí nghiệm. Ghi **cùng một bảng** để dễ so sánh.

## 1. YOLOv8n — Roboflow `vehicle-detection-by9xs` (6 lớp)

### Smoke test (kiểm tra pipeline, không dùng để báo cáo)

3 epoch, 300 ảnh train / 60 val, `imgsz=640`, batch 8, CPU.

| Lớp | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| **all** | 60 | 420 | 0.487 | 0.366 | **0.399** | 0.197 |
| bus | 28 | 49 | 0.489 | 0.571 | 0.521 | 0.266 |
| car | 41 | 212 | 0.668 | 0.538 | 0.581 | 0.229 |
| microbus | 15 | 22 | 0.338 | 0.227 | 0.201 | 0.125 |
| motorbike | 37 | 92 | 0.536 | 0.370 | 0.401 | 0.140 |
| pickup-van | 15 | 29 | 0.459 | 0.176 | 0.280 | 0.153 |
| truck | 10 | 16 | 0.431 | 0.312 | 0.408 | 0.266 |

Lệnh: `make subset && make train-smoke`

### Train đầy đủ (đã chạy xong)

40 epoch, 7.370 ảnh train / 922 val, `imgsz=640`, batch 16, patience 15, CPU. Epoch tốt nhất: 40.

| Lớp (val, best epoch) | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| all | 0.6871 | 0.7179 | 0.7546 | 0.4391 |

Lệnh: `make train-full`

### Test (số liệu chính thức để báo cáo)

Đánh giá trên test 919 ảnh (5.584 instance), `imgsz=640`, `conf=0.001`:

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| **all** | 0.7036 | 0.7135 | 0.7085 | **0.7631** | 0.4492 |
| bus | 0.8204 | 0.8510 | 0.8354 | 0.8876 | 0.5986 |
| car | 0.6515 | 0.7405 | 0.6932 | 0.7593 | 0.3898 |
| microbus | 0.6731 | 0.6942 | 0.6835 | 0.7303 | 0.4409 |
| motorbike | 0.7010 | 0.5937 | 0.6429 | 0.7013 | 0.2956 |
| pickup-van | 0.6146 | 0.6611 | 0.6370 | 0.6924 | 0.4078 |
| truck | 0.7612 | 0.7403 | 0.7506 | 0.8075 | 0.5626 |

Lệnh: `make eval-report` (in bảng theo lớp + lưu `outputs/eval/vehicle_yolov8n/test_per_class.csv`)
Lần train khác: `make eval-report NAME=v8n_img512` → `outputs/eval/v8n_img512/`

### Lưu bằng chứng của lần train

```bash
make save-run     # -> docs/experiments/vehicle_yolov8n/
```

Lệnh này chép ra một thư mục nhỏ, đủ để kiểm chứng và nộp kèm báo cáo: `args.yaml` (siêu tham số),
`results.csv`/`results.png`, ma trận nhầm lẫn, các đường cong, log đã lọc thanh tiến độ,
`eval_test_summary.json` + `eval_test_per_class.csv`, và `run.json` (git commit, phiên bản thư viện,
checksum weights, epoch tốt nhất). Weights không chép vì nặng — chỉ ghi SHA-256.

> Nên chạy `make save-run` **sau khi train + eval xong** và commit `docs/experiments/` lên GitHub.
> `outputs/` và `logs/` vẫn nằm trong `.gitignore`.

### Thí nghiệm nhóm (YOLO trên Roboflow 6 lớp)

Các thí nghiệm YOLO chạy trên cùng dataset để so sánh có kiểm soát. Lệnh và cách ghi kết quả:
[`experiments/README.md`](../experiments/README.md).

| Mô hình | Pretrained | imgsz | Tham số | mAP@50 | mAP@50-95 | Thời gian |
|---|---|---|---|---|---|---|
| YOLOv8n (baseline, CPU) | COCO | 640 | 3,0M | 0.7631 | 0.4492 | 8,26 h (CPU Ryzen 7 8845H) |
| YOLOv8s — TN A | COCO | 640 | 11,2M | 0.7726 | 0.4622 | 2,63 h (RTX 2050 4 GB) |
| **YOLO11s — TN B** | COCO | 640 | 9,4M | **0,774** | **0,466** | **2,88 h (RTX 3050)** |
| YOLOv8n — TN C (GPU) | không | 640 | 3,0M | _chờ_ | _chờ_ | _chờ_ |

TN A (YOLOv8s, test 919 ảnh): P 0,708 · R 0,736 · F1 0,722 · **mAP@50 0,773 / mAP@50-95 0,462**.
TN B (YOLO11s, cùng split): P 0,731 · R 0,714 · F1 0,722 · **mAP@50 0,774 / mAP@50-95 0,466**.
Hai mô hình gần như hòa nhau (chênh 0,001 mAP@50 và 0,004 mAP@50-95), trong khi YOLO11s nhẹ hơn
(9,4M vs 11,2M tham số; 21,5 vs 28,6 GFLOPs). Không so tốc độ/thời gian train trực tiếp vì TN A chạy
trên RTX 2050 còn TN B trên RTX 3050. Chi tiết và nhận xét:
[`experiments/A_yolov8s/`](../experiments/A_yolov8s/), [`experiments/B_yolo11s/`](../experiments/B_yolo11s/);
bằng chứng thô: [`docs/experiments/v8s_640/`](experiments/v8s_640/) và
[`docs/experiments/yolo11s_640/`](experiments/yolo11s_640/).

Sau khi có đủ weights: `make eval-runs` chạy eval test + lưu bằng chứng cho cả 4 lần train.

### YOLOv8s — TN A (Roboflow 6 lớp)

Train 40 epoch, batch 8, `imgsz=640`, patience 15, seed 0, RTX 2050 4 GB. Không dừng sớm;
epoch tốt nhất **34** (mAP@50 = 0.7722). Bằng chứng đầy đủ: [`experiments/v8s_640/`](experiments/v8s_640/).

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| **all** | 0.708 | 0.736 | 0.722 | **0.773** | 0.462 |
| bus | 0.792 | 0.878 | 0.833 | 0.902 | 0.612 |
| car | 0.657 | 0.746 | 0.699 | 0.756 | 0.392 |
| microbus | 0.655 | 0.732 | 0.691 | 0.736 | 0.456 |
| motorbike | 0.730 | 0.601 | 0.659 | 0.728 | 0.315 |
| pickup-van | 0.623 | 0.706 | 0.662 | 0.698 | 0.417 |
| truck | 0.789 | 0.755 | 0.772 | 0.815 | 0.581 |

`motorbike` có recall thấp nhất (0.601) — xe máy nhỏ/che khuất; `bus` và `truck` học tốt nhất.

### YOLO11s — TN B (Roboflow 6 lớp)

Train 40 epoch, batch 8, `imgsz=640`, patience 15, seed 0, RTX 3050 Laptop 4 GB. Không dừng sớm;
epoch tốt nhất **36** (mAP@50 = 0.7746). Bằng chứng đầy đủ: [`experiments/yolo11s_640/`](experiments/yolo11s_640/).

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| **all** | 0.731 | 0.714 | 0.722 | **0.774** | 0.466 |
| bus | 0.802 | 0.857 | 0.828 | 0.895 | 0.617 |
| car | 0.695 | 0.708 | 0.702 | 0.760 | 0.396 |
| microbus | 0.686 | 0.717 | 0.701 | 0.738 | 0.461 |
| motorbike | 0.781 | 0.585 | 0.669 | 0.741 | 0.330 |
| pickup-van | 0.631 | 0.698 | 0.663 | 0.704 | 0.422 |
| truck | 0.793 | 0.716 | 0.752 | 0.808 | 0.568 |

So với TN A (YOLOv8s), YOLO11s gần như hòa (chênh +0,001 mAP@50, +0,004 mAP@50-95) nhưng nhẹ hơn
(9,4M vs 11,2M tham số). `motorbike` có recall thấp tương tự TN A (0.585), cho thấy đây là lớp khó
do vật thể nhỏ/đông.

## 2. CustomNet vs YOLO — UA-DETRAC (4 lớp)

Test set 971 ảnh, 100 sequence. GPU RTX 3050 Ti (4 GB).

| Mô hình | Pretrained | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Tham số | FPS |
|---|---|---|---|---|---|---|---|---|
| **CustomNet (from scratch)** | Không | 0.301 | 0.302 | 0.302 | 0.138 | 0.082 | **1,17M** | **33,8** |
| YOLOv8n | COCO | 0.442 | 0.316 | 0.368 | **0.308** | **0.214** | 3,14M | 23,7 |
| YOLO11n | COCO | **0.463** | 0.278 | 0.347 | 0.292 | 0.202 | 2,61M | 18,9 |

AP@50 theo lớp của CustomNet: `car` 0.311, `truck` 0.133, `van` 0.103, `bus` 0.006.

Cấu hình: 40 epoch, `imgsz=640`, `batch=8`, early stopping (patience 10–12), 1.569 train / 275 val / 971 test.

> ⚠️ `val mAP@50` của CustomNet đạt ~0.95 nhưng test chỉ 0.138. Nguyên nhân: val dùng chung 14 sequence video với train nên bị thổi phồng. **Chỉ số test mới dùng được trong báo cáo.**

## 3. Cách đọc metric

| Metric | Ý nghĩa | Dùng khi nào |
|---|---|---|
| **Precision** | trong số box mô hình nói "có xe", bao nhiêu % đúng | quan tâm báo nhầm |
| **Recall** | trong số xe thật, bắt được bao nhiêu % | quan tâm bỏ sót |
| **F1** | trung bình điều hoà của P và R | cần một số tổng hợp cân bằng |
| **mAP@50** | diện tích dưới đường PR, IoU ≥ 0,5 | **chỉ số chính** để so sánh mô hình |
| **mAP@50-95** | trung bình mAP ở 10 ngưỡng IoU 0,5→0,95 | đánh giá chất lượng *định vị* box |

Lưu ý: mAP tổng bị chi phối bởi lớp nhiều box nhất (`car` ~47%). Vì vậy luôn kèm **bảng theo lớp**, đừng chỉ báo một con số `all`.

## 4. Biểu đồ cần đưa vào báo cáo

Trong `outputs/vehicle_yolov8n/`:

| File | Nội dung |
|---|---|
| `results.png` | loss + metric theo epoch |
| `confusion_matrix.png` | nhầm lẫn giữa 6 lớp + background |
| `PR_curve.png` | precision–recall từng lớp |
| `F1_curve.png` | F1 theo ngưỡng conf → chọn ngưỡng tối ưu |
| `val_batch*_pred.jpg` | ảnh dự đoán thực tế (để minh hoạ) |

## 5. Tái lập

```bash
git checkout <commit>
make setup
make data && make split
make train-full
make eval-report      # bảng metric theo lớp + CSV/JSON
make save-run         # lưu bằng chứng vào docs/experiments/
```

Notebook báo cáo:

```bash
make notebook-custom            # sinh lại notebook CustomNet
jupyter nbconvert --to notebook --execute --inplace \
    notebooks/custom_detector_from_scratch.ipynb
make report                     # xuất PDF
```
