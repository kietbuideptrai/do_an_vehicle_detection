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

### Train đầy đủ (đang chạy)

40 epoch, 7.370 ảnh train / 922 val, `imgsz=640`, batch 16, patience 15, CPU.

| Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| all | _chờ_ | _chờ_ | _chờ_ | _chờ_ |

Lệnh: `make train-full`

### Test (số liệu chính thức để báo cáo)

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| all | _chờ_ | _chờ_ | _chờ_ | _chờ_ | _chờ_ |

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

### Thí nghiệm nhóm (3 người còn lại)

Ba thí nghiệm song song, mỗi người đổi đúng một biến so với baseline. Lệnh và cách ghi kết quả:
[`experiments/README.md`](../experiments/README.md).

| Mô hình | Pretrained | imgsz | Tham số | mAP@50 | mAP@50-95 | Thời gian |
|---|---|---|---|---|---|---|
| YOLOv8n (baseline, CPU) | COCO | 640 | 3,0M | _chờ_ | _chờ_ | _chờ_ |
| YOLOv8s — TN A | COCO | 640 | 11,2M | _chờ_ | _chờ_ | _chờ_ |
| **YOLO11s — TN B** | COCO | 640 | 9,4M | **0,774** | **0,466** | **2,88 h (RTX 3050)** |
| YOLOv8n — TN C (GPU) | không | 640 | 3,0M | _chờ_ | _chờ_ | _chờ_ |

TN B (YOLO11s, test 919 ảnh / 5.584 instances): P 0,731 · R 0,714 · F1 0,722. Tốc độ trên RTX 3050
4 GB (batch 1, imgsz 640): 5,7 FPS end-to-end FP32, 17,2 FPS khi bật FP16. Chi tiết theo lớp,
tham số, thời gian và nhận xét: [`experiments/B_yolo11s/README.md`](../experiments/B_yolo11s/README.md);
bằng chứng thô: [`docs/experiments/yolo11s_640/`](experiments/yolo11s_640/). TN A (YOLOv8s) chưa có
kết quả trong repo nên chưa so sánh trực tiếp được.

Sau khi có đủ weights: `make eval-runs` chạy eval test + lưu bằng chứng cho cả 4 lần train.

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
