# BÁO CÁO ĐỒ ÁN CUỐI KỲ — MÁY HỌC

## NHẬN DẠNG PHƯƠNG TIỆN TRONG ẢNH/VIDEO BẰNG HỌC SÂU (YOLO & CUSTOMNET)

- **Môn học:** Máy học
- **Nhóm:** 20 — Vehicle Detection
- **Số thành viên:** 4
- **Giảng viên hướng dẫn:** Nguyễn Thanh Phước
- **Ngày báo cáo:** 12/12/2026
- **Repository:** `do_an_vehicle_detection`

### Thành viên nhóm

| STT | Họ và tên | Vai trò / Thí nghiệm |
|---:|---|---|
| 1 | Bùi Quyền Kiệt | YOLOv8n baseline (CPU), tích hợp pipeline/demo, tổng hợp báo cáo |
| 2 | Nguyễn Quốc Huy | CustomNet (CNN tự viết, from scratch), UA-DETRAC |
| 3 | Nguyễn Hoàng Gia Hân | Thí nghiệm A — YOLOv8s (Roboflow 6 lớp) |
| 4 | Nguyễn Hoàng Minh Quân | Thí nghiệm B — YOLO11s (Roboflow 6 lớp) |

---

## LỜI CAM ĐOAN / LỜI NÓI ĐẦU (mẫu)

Nhóm xin cam đoan đây là kết quả thực hiện của nhóm trong khuôn khổ môn Máy học. Các số liệu báo cáo được trích xuất từ file bằng chứng (`docs/experiments/*/eval_test_summary.json`, `run.json`, `customnet/results/summary.json`) và mã nguồn trong repository.

Nhóm xin cảm ơn GVHD Nguyễn Thanh Phước đã hướng dẫn và góp ý trong quá trình thực hiện đồ án.

---

## MỤC LỤC (tự tạo trong Word)

> Trong Word: References → Table of Contents. Các heading bên dưới dùng đúng cấp `#`, `##`, `###` để dễ copy/chuyển.

---

## DANH MỤC HÌNH

- Hình 1. Ảnh demo Gradio nhận dạng phương tiện (`docs/assets/demo/demo-gradio-pic.png`)
- Hình 2. Giao diện demo video/tracking (`docs/assets/demo/demo-gradio-video.png`)
- Hình 3. Kết quả YOLO (ảnh) (`docs/assets/demo/yolo-ketqua.webp`)
- Hình 4. Kết quả CustomNet (ảnh) (`docs/assets/demo/customnet-ketqua.webp`)
- Hình 5. Phân bố nhãn YOLOv8n (`docs/experiments/vehicle_yolov8n/labels.jpg`)
- Hình 6. Confusion matrix chuẩn hóa YOLOv8n (`docs/experiments/vehicle_yolov8n/confusion_matrix_normalized.png`)
- Hình 7. Kết quả train YOLOv8s (`docs/experiments/v8s_640/results.png`)
- Hình 8. Dự đoán mẫu YOLOv8s (`docs/experiments/v8s_640/val_batch0_pred.jpg`)
- Hình 9. Confusion matrix YOLOv8s (`docs/experiments/v8s_640/confusion_matrix_normalized.png`)
- Hình 10. Confusion matrix YOLO11s (`docs/experiments/yolo11s_640/confusion_matrix_normalized.png`)
- Hình 11. Đường cong train CustomNet (`customnet/results/training_curves.png`)
- Hình 12. PR/confusion theo lớp CustomNet (`customnet/results/per_class_pr_confusion.png`)
- Hình 13. Dự đoán mẫu CustomNet (`customnet/results/predictions.png`)

## DANH MỤC BẢNG

- Bảng 1. Phân chia tập Roboflow
- Bảng 2. Thiết lập thí nghiệm
- Bảng 3. Kết quả test YOLOv8n baseline (Roboflow 6 lớp)
- Bảng 4. So sánh thí nghiệm YOLO (Roboflow 6 lớp)
- Bảng 5. Kết quả test YOLOv8s TN A theo lớp
- Bảng 6. Kết quả test YOLO11s TN B theo lớp
- Bảng 7. So sánh CustomNet vs YOLO (UA-DETRAC 4 lớp)
- Bảng 8. AP theo lớp CustomNet (UA-DETRAC)

---

# CHƯƠNG 1. GIỚI THIỆU

## 1.1. Bối cảnh và động lực
Giao thông đô thị tạo ra nhu cầu tự động quan sát, nhận dạng và đếm phương tiện từ camera. Các hệ thống thủ công khó mở rộng khi lưu lượng xe lớn, điều kiện ánh sáng thay đổi và nhiều loại phương tiện xuất hiện cùng lúc.

Bài toán trong đồ án là **phát hiện đối tượng (Object Detection)**: mô hình phải xác định **loại phương tiện** và **vị trí bounding box** của từng phương tiện trong ảnh/video.

## 1.2. Mục tiêu
- Xây dựng hệ thống nhận dạng phương tiện từ ảnh/video.
- Chuẩn hóa pipeline dữ liệu, huấn luyện, đánh giá và demo.
- Huấn luyện/đánh giá YOLO trên dataset thực tế (Roboflow 6 lớp).
- So sánh các cấu hình YOLO: baseline nhỏ (YOLOv8n), mô hình lớn hơn (YOLOv8s), kiến trúc mới cùng cỡ (YOLO11s).
- Tự xây dựng detector CNN (CustomNet, from scratch) để hiểu pipeline detection và so sánh với YOLO.
- Xây dựng demo CLI + Gradio (ảnh/webcam/video/tracking).

## 1.3. Phạm vi
- Phạm vi lớp (Roboflow): `bus, car, microbus, motorbike, pickup-van, truck` (6 lớp).
- Phạm vi lớp (UA-DETRAC cho CustomNet): `car, bus, truck, van` (4 lớp).
- Có: detect ảnh/video, webcam, tracking ByteTrack, đếm xe theo ID.
- Chưa làm: đếm theo làn/hướng, triển khai cloud/edge production, tối ưu TensorRT/ONNX đầy đủ.

## 1.4. Ý nghĩa thực tiễn
Hệ thống có thể dùng làm nền tảng cho bài toán thống kê lưu lượng xe, hỗ trợ giám sát giao thông, hoặc làm module tiền xử lý cho các hệ thống phân tích thông minh hơn.

---

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ

## 2.1. Bài toán Object Detection
Object Detection kết hợp hai nhiệm vụ:
- **Classification**: xác định lớp đối tượng.
- **Localization**: xác định vị trí đối tượng bằng bounding box.

Đầu ra của một dự đoán: `class_name`, `confidence`, `bbox (x1,y1,x2,y2)`.

## 2.2. YOLO (You Only Look Once)
YOLO là họ mô hình one-stage detector: dự đoán box và class trong một lần suy luận, phù hợp bài toán realtime. Nhóm sử dụng Ultralytics để train/eval/infer các biến thể:

- **YOLOv8n**: bản nano, nhẹ, dùng làm baseline.
- **YOLOv8s**: bản small, nhiều tham số hơn, kiểm tra trade-off độ lớn mô hình.
- **YOLO11s**: kiến trúc thế hệ mới hơn, cùng cỡ small.

Lý do chọn YOLO: tốc độ tốt, dễ fine-tune, cộng đồng/tooling mạnh, phù hợp demo.

## 2.3. Transfer Learning
Transfer learning sử dụng trọng số pretrained (COCO) làm điểm khởi tạo, sau đó fine-tune trên dataset phương tiện. Kỳ vọng:
- Hội tụ nhanh hơn.
- Đạt mAP cao hơn khi dữ liệu không quá lớn.
- Giảm chi phí train so với huấn luyện từ đầu.

## 2.4. CustomNet (CNN tự viết)
CustomNet là detector anchor-free tự thiết kế (grid stride 8), gồm backbone CNN + head dự đoán:
- Heatmap (tâm đối tượng theo lớp)
- WH (kích thước box)
- Offset (bù sai số tâm)

Mục tiêu của CustomNet không phải vượt YOLO pretrained, mà để:
- Hiểu end-to-end pipeline detection.
- Tự hiện thực dataset/loss/decode/NMS/evaluation.
- Có cơ sở so sánh với mô hình công nghiệp (YOLO).

## 2.5. Chỉ số đánh giá
- **Precision** = TP / (TP + FP): tỷ lệ dự đoán đúng trong các box dự đoán.
- **Recall** = TP / (TP + FN): tỷ lệ phát hiện được trên các đối tượng thật.
- **F1** = 2PR / (P + R): cân bằng Precision/Recall.
- **AP@50**: diện tích dưới đường Precision-Recall với IoU >= 0.5.
- **mAP@50**: trung bình AP@50 trên các lớp (chỉ số chính).
- **mAP@50-95**: trung bình AP ở các ngưỡng IoU 0.50:0.95, đánh giá chặt hơn.
- **FPS**: số ảnh xử lý/giây.

## 2.6. Công nghệ sử dụng
- Python 3.11/3.12
- PyTorch, Ultralytics YOLO
- OpenCV, NumPy
- Gradio (demo web)
- Roboflow SDK (tải dataset)
- Makefile/scripts để tự động hóa

---

# CHƯƠNG 3. DỮ LIỆU VÀ PHƯƠNG PHÁP

## 3.1. Dataset Roboflow (dùng cho YOLO)

- **Nguồn:** Roboflow Universe — `vehicle-detection-by9xs` (CC BY 4.0)
- **Quy mô:** 9.211 ảnh, 58.324 bounding box
- **Kích thước ảnh:** 640x640
- **Số lớp:** 6
- **Tên lớp (theo data.yaml):** `bus, car, microbus, motorbike, pickup-van, truck`

### 3.1.1. Phân bố lớp (tổng quan)
- `car`: 27.293 box (46.80%)
- `motorbike`: 14.971 box (25.67%)
- `bus`: 6.681 box (11.45%)
- `pickup-van`: 4.246 box (7.28%)
- `microbus`: 3.574 box (6.13%)
- `truck`: 1.559 box (2.67%) — lớp hiếm nhất

### 3.1.2. Chia tập dữ liệu
Dataset gốc chỉ có `train/`, không có split chuẩn cho val/test. Nhóm thực hiện tách stratified 80/10/10 theo lớp hiếm nhất trong ảnh (ưu tiên lớp hiếm để không bị lệch split).

**Bảng 1. Phân chia tập Roboflow**

| Split | Số ảnh | Số box |
|---|---:|---:|
| Train | 7.370 | 46.543 |
| Val | 922 | 6.008 |
| Test | 919 | 5.773 |
| **Tổng** | **9.211** | **58.324** |

*Ghi chú:* Cần nêu hạn chế leakage tiềm ẩn do ảnh có thể trích từ frame video gần nhau (dataset không cung cấp ID video/frame).

## 3.2. Dataset UA-DETRAC (dùng cho CustomNet)

- **Nguồn:** UA-DETRAC (mirror Hugging Face `thundarstrom/traffic-vehicle-detection`)
- **Số lớp:** 4 (`car, bus, truck, van`)
- **Quy mô dùng:** 1.569 train / 275 val / 971 test (100 sequence)

### 3.2.1. Xử lý dữ liệu
- Chuẩn hóa label format YOLO.
- Remap class id về đúng thứ tự lớp.
- Chia theo frame gốc / nhóm frame để giảm leakage từ các bản augment cùng nguồn.

*Ghi chú quan trọng:* Kết quả CustomNet cho thấy val rất cao nhưng test thấp (mAP@50 val 0.949, test 0.138), là dấu hiệu overfit/leakage do đặc thù dữ liệu video. Vì vậy chỉ dùng kết quả test để kết luận.

## 3.3. Pipeline hệ thống

### 3.3.1. Cấu trúc mã nguồn
- `src/vehicle_detection/config.py`: cấu hình, đường dẫn, class names, chọn weights.
- `src/vehicle_detection/detector.py`: wrapper suy luận YOLO, parse/draw kết quả.
- `src/vehicle_detection/cli.py`: CLI (`download-data`, `train`, `eval`, `detect`, `video`, ...).
- `src/vehicle_detection/app.py`: Gradio demo (ảnh/webcam/video, chọn model YOLO/CustomNet, tracking).
- `yolov8/eval.py`: đánh giá test theo class và xuất CSV/JSON.
- `yolov8/save_run.py`: lưu bằng chứng train vào `docs/experiments/<run>/`.
- `customnet/`: mô hình, train, prepare_data, predict, kết quả.
- `scripts/`: split dataset, doctor, build notebook/export.

### 3.3.2. Luồng xử lý
`Dataset -> Split/Prepare -> Train -> best.pt -> Evaluate (test/val) -> Demo (CLI/Gradio)`

## 3.4. Thiết lập thí nghiệm

**Bảng 2. Thiết lập thí nghiệm**

| Thí nghiệm | Model | Pretrained | Dataset | imgsz | Batch | Epoch | Patience | Thiết bị | Ghi chú |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| Baseline | YOLOv8n | COCO | Roboflow 6 lớp | 640 | 16 | 40 | 15 | CPU Ryzen 7 8845H | 8.26h |
| TN A | YOLOv8s | COCO | Roboflow 6 lớp | 640 | 8 | 40 | 15 | RTX 2050 4GB | 2.63h |
| TN B | YOLO11s | COCO | Roboflow 6 lớp | 640 | 8 | 40 | 15 | RTX 3050 4GB | 2.88h |
| TN C (khung repo) | YOLOv8n | Không | Roboflow 6 lớp | 640 | 16 | 40 | 15 | GPU (dự kiến) | Chưa chạy |
| CustomNet | CustomNet | Không | UA-DETRAC 4 lớp | 640 | 8 | 40 | 10-12 (early stop) | RTX 3050 Ti 4GB | 126.92 phút |

## 3.5. Môi trường và tái lập
- Cài đặt: `make setup` (CPU) hoặc `make setup-gpu`.
- Kiểm tra: `make doctor`.
- Train: `make train-full`, `make exp-v8s`, `make exp-yolo11s`, `make train-custom`.
- Đánh giá: `make eval-report NAME=<run>`.
- Lưu bằng chứng: `make save-run NAME=<run>`.
- Demo: `make demo`, `make custom-demo`, `make app`, `make track`.

Bằng chứng thực nghiệm được lưu tại `docs/experiments/<run>/` (args, results, confusion matrix, summary JSON, run metadata).

---

# CHƯƠNG 4. THỰC NGHIỆM VÀ KẾT QUẢ

## 4.1. Kết quả YOLOv8n baseline (Roboflow 6 lớp)

### 4.1.1. Thiết lập và thời gian
- Mô hình: YOLOv8n (COCO pretrained)
- Epoch: 40/40 (best epoch 40)
- Thời gian: 8.26 giờ (CPU Ryzen 7 8845H)
- Test set: 919 ảnh, 5.584 instances

### 4.1.2. Kết quả test theo lớp

**Bảng 3. Kết quả test YOLOv8n baseline (Roboflow 6 lớp)**

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| **all** | 0.7036 | 0.7135 | 0.7085 | **0.7631** | 0.4492 |
| bus | 0.8204 | 0.8510 | 0.8354 | 0.8876 | 0.5986 |
| car | 0.6515 | 0.7405 | 0.6932 | 0.7593 | 0.3898 |
| microbus | 0.6731 | 0.6942 | 0.6835 | 0.7303 | 0.4409 |
| motorbike | 0.7010 | 0.5937 | 0.6429 | 0.7013 | 0.2956 |
| pickup-van | 0.6146 | 0.6611 | 0.6370 | 0.6924 | 0.4078 |
| truck | 0.7612 | 0.7403 | 0.7506 | 0.8075 | 0.5626 |

**Nhận xét:**
- `bus` đạt kết quả cao nhất (mAP@50 0.888, F1 0.835).
- `truck` và `car` cũng ổn (mAP@50 0.808 và 0.759).
- `motorbike` có recall thấp nhất (0.594), cho thấy khó khăn với đối tượng nhỏ/đông.
- `pickup-van` thấp nhất mAP@50 (0.692), dễ nhầm với car/microbus.

## 4.2. So sánh các thí nghiệm YOLO (cùng Roboflow 6 lớp)

**Bảng 4. So sánh thí nghiệm YOLO (Roboflow 6 lớp)**

| Mô hình | Pretrained | P | R | F1 | mAP@50 | mAP@50-95 | Thời gian | Thiết bị |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| YOLOv8n baseline | COCO | 0.7036 | 0.7135 | 0.7085 | 0.7631 | 0.4492 | 8.26h | CPU Ryzen 7 8845H |
| YOLOv8s (TN A) | COCO | 0.7076 | 0.7362 | 0.7216 | 0.7726 | 0.4622 | 2.63h | RTX 2050 4GB |
| YOLO11s (TN B) | COCO | 0.7312 | 0.7135 | 0.7222 | 0.7741 | 0.4656 | 2.88h | RTX 3050 4GB |

**Nhận xét:**
- YOLOv8s cải thiện nhẹ so với YOLOv8n (+0.0095 mAP@50, +0.013 mAP@50-95).
- YOLO11s gần hòa YOLOv8s (+0.0015 mAP@50, +0.0034 mAP@50-95), nhưng nhẹ hơn (9.4M vs 11.2M params).
- GPU giúp giảm thời gian train rất lớn (2.6–2.9h so với 8.26h CPU).
- Không so FPS/time trực tiếp giữa TN A và TN B vì khác GPU.

## 4.3. Kết quả chi tiết TN A — YOLOv8s

**Bảng 5. Kết quả test YOLOv8s TN A theo lớp**

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| **all** | 0.7076 | 0.7362 | 0.7216 | **0.7726** | 0.4622 |
| bus | 0.7916 | 0.8780 | 0.8326 | 0.9023 | 0.6118 |
| car | 0.6567 | 0.7461 | 0.6986 | 0.7559 | 0.3922 |
| microbus | 0.6546 | 0.7318 | 0.6910 | 0.7360 | 0.4557 |
| motorbike | 0.7303 | 0.6006 | 0.6591 | 0.7281 | 0.3153 |
| pickup-van | 0.6231 | 0.7057 | 0.6619 | 0.6984 | 0.4175 |
| truck | 0.7892 | 0.7548 | 0.7716 | 0.8150 | 0.5807 |

## 4.4. Kết quả chi tiết TN B — YOLO11s

**Bảng 6. Kết quả test YOLO11s TN B theo lớp**

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| **all** | 0.7312 | 0.7135 | 0.7222 | **0.7741** | 0.4656 |
| bus | 0.8017 | 0.8567 | 0.8283 | 0.8948 | 0.6169 |
| car | 0.6954 | 0.7078 | 0.7015 | 0.7598 | 0.3960 |
| microbus | 0.6855 | 0.7172 | 0.7010 | 0.7376 | 0.4607 |
| motorbike | 0.7813 | 0.5847 | 0.6688 | 0.7407 | 0.3296 |
| pickup-van | 0.6306 | 0.6983 | 0.6627 | 0.7035 | 0.4221 |
| truck | 0.7926 | 0.7161 | 0.7524 | 0.8082 | 0.5682 |

## 4.5. CustomNet vs YOLO (UA-DETRAC 4 lớp)

### 4.5.1. Kết quả tổng hợp

**Bảng 7. So sánh CustomNet vs YOLO (UA-DETRAC 4 lớp, test 971 ảnh)**

| Mô hình | Pretrained | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Params | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CustomNet | Không | 0.3011 | 0.3025 | 0.3018 | 0.1383 | 0.0816 | 1.17M | 33.8 |
| YOLOv8n | COCO | 0.442 | 0.316 | 0.368 | 0.308 | 0.214 | 3.14M | 23.7 |
| YOLO11n | COCO | 0.463 | 0.278 | 0.347 | 0.292 | 0.202 | 2.61M | 18.9 |

### 4.5.2. AP theo lớp của CustomNet

**Bảng 8. AP theo lớp CustomNet (UA-DETRAC)**

| Lớp | AP@50 | AP@50-95 |
|---|---:|---:|
| car | 0.3113 | 0.1706 |
| bus | 0.0062 | 0.0038 |
| truck | 0.1328 | 0.0826 |
| van | 0.1029 | 0.0693 |

**Nhận xét:**
- CustomNet nhẹ và nhanh nhất, nhưng độ chính xác thấp hơn rõ rệt.
- YOLO pretrained vượt trội nhờ pretrain COCO và kiến trúc tối ưu.
- `bus` của CustomNet rất thấp (AP@50 0.006), do dữ liệu/đặc trưng khó và mô hình nhỏ.
- Val mAP@50 của CustomNet (~0.949) cao bất thường so với test (0.138) → cần cẩn trọng khi diễn giải; **dùng test làm kết luận**.

## 4.6. Phân tích lỗi và thảo luận
- **Lệch lớp:** lớp nhiều dữ liệu (`car`) học tốt hơn; lớp hiếm (`truck`, `pickup-van`) kém ổn định hơn.
- **Đối tượng nhỏ/che khuất:** `motorbike` có recall thấp.
- **Nhầm lớp gần nhau:** `microbus`/`pickup-van` dễ nhầm với `car`/`truck`.
- **Transfer learning hiệu quả:** YOLO pretrained cho mAP tốt trên Roboflow; CustomNet from scratch trên UA-DETRAC khó đạt mức tương đương.
- **Trade-off:** model lớn hơn cho cải thiện nhẹ nhưng tốn tài nguyên hơn.

---

# CHƯƠNG 5. DEMO ỨNG DỤNG

## 5.1. Chức năng demo
- Nhận dạng phương tiện trên ảnh.
- Nhận dạng webcam realtime.
- Nhận dạng video và xuất file kết quả.
- Tracking phương tiện (ByteTrack) và đếm số lượng theo ID (không đếm trùng).
- Chọn model trong Gradio: YOLO pretrained, YOLO tự train (outputs/experiments), hoặc CustomNet.

## 5.2. Giao diện và kịch bản demo

### Kịch bản 1 — Demo ảnh (YOLO)
1. Chạy `make app`.
2. Chọn model YOLO (`auto` hoặc weights cụ thể).
3. Upload ảnh giao thông.
4. Bấm “Nhận dạng ảnh”.
5. Quan sát bounding box, class, confidence và bảng đếm.

### Kịch bản 2 — Demo video + tracking
1. Chọn video mẫu.
2. Bật “Tracking”.
3. Chạy nhận dạng video.
4. Quan sát ID và `unique_counts`.

### Kịch bản 3 — Demo CustomNet
1. Chọn model `customnet`.
2. Upload ảnh/video phù hợp ngữ cảnh UA-DETRAC.
3. So sánh trực quan với YOLO (tốc độ/độ chính xác).

## 5.3. Hình minh họa demo
- Hình 1: `docs/assets/demo/demo-gradio-pic.png` — demo nhận dạng ảnh trên Gradio.
- Hình 2: `docs/assets/demo/demo-gradio-video.png` — demo giao diện video/tracking.
- Hình 3: `docs/assets/demo/yolo-ketqua.webp` — kết quả nhận dạng YOLO.
- Hình 4: `docs/assets/demo/customnet-ketqua.webp` — kết quả nhận dạng CustomNet.

*Ghi chú:* Có thể dùng thêm `docs/assets/demo/yolo-ketqua.mp4` và `docs/assets/demo/customnet-video-ketqua.mp4` khi trình chiếu.

---

# CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 6.1. Kết luận
Đồ án đã hoàn thành các mục tiêu chính:
- Xây dựng pipeline nhận dạng phương tiện end-to-end (dữ liệu → train → eval → demo).
- Train và đánh giá YOLO trên dataset Roboflow 6 lớp có bằng chứng đầy đủ.
- So sánh các biến thể YOLO: YOLOv8n, YOLOv8s, YOLO11s.
- Tự xây dựng CustomNet và so sánh với YOLO trên UA-DETRAC.
- Xây dựng demo CLI/Gradio có thể minh họa kết quả.

Kết quả nổi bật:
- YOLOv8n baseline: **mAP@50 0.7631**, mAP@50-95 0.4492 (Roboflow test).
- YOLOv8s (TN A): **mAP@50 0.7726**, mAP@50-95 0.4622.
- YOLO11s (TN B): **mAP@50 0.7741**, mAP@50-95 0.4656.
- CustomNet (UA-DETRAC): mAP@50 0.1383, mAP@50-95 0.0816, FPS 33.8 (nhanh/nhẹ nhưng kém chính xác).

## 6.2. Hạn chế
- Mất cân bằng dữ liệu và lớp khó (motorbike/pickup-van/microbus).
- Nguy cơ leakage dữ liệu video (đặc biệt khi đánh giá from-scratch).
- TN C (YOLOv8n from scratch) chưa chạy nên chưa chốt định lượng transfer learning trên cùng dataset Roboflow.
- Chưa đo FPS đồng nhất cho tất cả model trên cùng một máy.
- Chưa có đếm theo làn/hướng và chưa triển khai tối ưu production.

## 6.3. Hướng phát triển
- Chạy TN C (scratch) để hoàn thiện so sánh transfer learning.
- Bổ sung dữ liệu cho lớp hiếm/khó, tăng đa dạng bối cảnh.
- Chuẩn hóa benchmark FPS trên cùng phần cứng.
- Thử augment và chiến lược sampling cho lớp hiếm.
- Thêm đếm theo line/ROI, hướng di chuyển.
- Export ONNX/TensorRT và đóng gói API/web.

---

# TÀI LIỆU THAM KHẢO

1. Ultralytics YOLO Documentation. https://docs.ultralytics.com/
2. Ultralytics Tracking (ByteTrack). https://docs.ultralytics.com/modes/track/
3. Roboflow Universe Dataset: `vehicle-detection-by9xs`. https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs
4. UA-DETRAC Dataset (Hugging Face mirror). https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection
5. Gradio Documentation. https://www.gradio.app/docs/
6. PyTorch Documentation. https://pytorch.org/docs/stable/index.html

---

# PHỤ LỤC

## Phụ lục A. Lệnh chạy chính

```bash
# cài đặt
make setup        # CPU
make setup-gpu    # GPU
make doctor

# dữ liệu
make data
make split
make data-detrac

# train
make train-smoke
make train-full
make exp-v8s
make exp-yolo11s
make train-custom

# đánh giá / bằng chứng
make eval-report NAME=vehicle_yolov8n
make save-run NAME=vehicle_yolov8n

# demo
make demo
make custom-demo
make video
make track
make app
```

## Phụ lục B. Bằng chứng kết quả (files)

- `docs/RESULTS.md` — tổng hợp kết quả chính.
- `docs/experiments/vehicle_yolov8n/` — baseline YOLOv8n.
- `docs/experiments/v8s_640/` — TN A YOLOv8s.
- `docs/experiments/yolo11s_640/` — TN B YOLO11s.
- `customnet/results/summary.json` — kết quả CustomNet.
- `customnet/results/test_metrics.csv` — metric test CustomNet.
- `customnet/results/per_class_metrics.csv` — AP theo lớp CustomNet.

## Phụ lục C. Ghi chú trung thực khi báo cáo
- Không gộp số liệu Roboflow và UA-DETRAC vào cùng một bảng kết luận.
- Với CustomNet, chỉ dùng kết quả test để kết luận (val bị lệch do đặc thù video).
- TN A và TN B chạy khác GPU nên không so sánh trực tiếp thời gian/FPS.
