# Nội dung chuẩn bị cho báo cáo DOCX và slide thuyết trình

Tài liệu này tổng hợp nội dung sẵn để đưa vào **báo cáo Word (.docx)** và **slide PowerPoint (.pptx)**. Số liệu lấy từ kết quả đã có trong repo (`docs/RESULTS.md`, `docs/experiments/`, `customnet/results/`).

> Lưu ý: các mục đánh dấu **[CẦN CHỐT]** là chỗ cần nhóm xác nhận/điền thêm (tên GVHD, tên thành viên đầy đủ, ảnh demo cuối, số liệu TN B nếu hoàn thành).

---

## 1. Thông tin chung
- **Đồ án :** Nhận dạng phương tiện trong ảnh/video bằng học sâu
- **Môn học:** Máy học (Đồ án cuối kỳ)
- **Nhóm:** [20 Vehicle Detection / 4]
- **Thành viên:**
  - [Bùi Quyền Kiệt] — YOLOv8n baseline (CPU), tích hợp pipeline/demo, tổng hợp báo cáo
  - Nguyễn Quốc Huy — CustomNet (CNN tự viết, from scratch)
  - Nguyễn Hoàng Gia Hân — Thí nghiệm A: YOLOv8s
  - Nguyễn Hoàng Minh Quân — Thí nghiệm B: YOLO11s
- **Repo:** `do_an_vehicle_detection`
- **Ngày báo cáo:** [12/12/2026]

### Thông điệp chính (1 câu)
Đồ án xây dựng pipeline nhận dạng phương tiện end-to-end (dữ liệu → train → đánh giá → demo) và so sánh hai hướng: **transfer learning (YOLO)** và **tự thiết kế CNN từ đầu (CustomNet)**, qua đó cho thấy transfer learning đạt mAP cao hơn rõ rệt trên bài toán thực tế.

---

## 2. Nội dung cho báo cáo DOCX

### Cấu trúc đề xuất

1. Trang bìa
2. Lời cảm ơn / Nhận xét (tùy yêu cầu)
3. Mục lục
4. Danh mục hình/bảng (tùy)
5. Chương 1. Giới thiệu
6. Chương 2. Cơ sở lý thuyết và công nghệ
7. Chương 3. Dữ liệu và phương pháp
8. Chương 4. Thực nghiệm và kết quả
9. Chương 5. Demo ứng dụng
10. Chương 6. Kết luận và hướng phát triển
11. Tài liệu tham khảo
12. Phụ lục (lệnh chạy, cấu trúc repo, môi trường)

### Chương 1. Giới thiệu (0.5–1 trang)

**1.1. Bối cảnh và động lực**
- Giao thông đô thị tạo ra nhu cầu tự động nhận dạng/đếm phương tiện từ camera.
- Bài toán thuộc nhóm Object Detection: vừa xác định **vị trí** (bounding box) vừa xác định **loại** phương tiện.

**1.2. Mục tiêu**
- Xây dựng hệ thống nhận dạng phương tiện từ ảnh/video.
- Huấn luyện và đánh giá mô hình YOLO trên dataset thực tế.
- So sánh các cấu hình YOLO (kích thước mô hình/kiến trúc/transfer learning).
- Tự xây dựng CNN detector (CustomNet) để hiểu rõ pipeline detection và so sánh với YOLO.
- Xây dựng demo (CLI + Gradio) có thể chạy thực tế.

**1.3. Phạm vi**
- 6 lớp phương tiện (Roboflow): bus, car, microbus, motorbike, pickup-van, truck.
- 4 lớp (UA-DETRAC, cho CustomNet): car, bus, truck, van.
- Hỗ trợ detect ảnh/video, tracking ByteTrack và đếm xe theo ID.
- Chưa làm: đếm theo làn/hướng đi, triển khai cloud/edge production, tối ưu TensorRT.

### Chương 2. Cơ sở lý thuyết (1–2 trang)

**2.1. Bài toán Object Detection**
- Input: ảnh/video. Output: `class + confidence + bbox (x1,y1,x2,y2)`.
- Khác classification: detection trả lời "vật thể gì, ở đâu, bao nhiêu".

**2.2. YOLO (You Only Look Once)**
- One-stage detector: dự đoán box và class trong một lần suy luận, nhanh cho realtime.
- Lý do chọn: cân bằng tốc độ/độ chính xác, dễ fine-tune bằng Ultralytics, phù hợp demo.
- Phiên bản dùng: YOLOv8n (baseline), YOLOv8s (TN A), YOLO11s (TN B).

**2.3. Transfer learning**
- Dùng trọng số pretrained COCO làm điểm khởi đầu, fine-tune trên dataset phương tiện.
- Kỳ vọng: hội tụ nhanh hơn, mAP cao hơn so với train from scratch.

**2.4. CustomNet (CNN tự viết)**
- Mạng CNN tự thiết kế (anchor-free, grid-based), train from scratch.
- Mục tiêu học thuật: hiểu trọn pipeline (dataset, label assignment, loss, decode, NMS, mAP).
- Không đặt mục tiêu vượt YOLO pretrained mà để so sánh công bằng về vai trò pretrain/kiến trúc.

**2.5. Chỉ số đánh giá**
- Precision = TP/(TP+FP): dự đoán đúng trong các box dự đoán.
- Recall = TP/(TP+FN): phát hiện được bao nhiêu xe thật.
- F1 = 2PR/(P+R): cân bằng Precision/Recall.
- mAP@50: AP trung bình ở IoU >= 0.5 (chỉ số chính).
- mAP@50-95: trung bình AP ở IoU 0.5:0.95 (đánh giá định vị chặt hơn).
- FPS: tốc độ suy luận.

### Chương 3. Dữ liệu và phương pháp (2–3 trang)

**3.1. Dataset Roboflow (YOLO)**
- Nguồn: Roboflow Universe `vehicle-detection-by9xs` (CC BY 4.0).
- 9.211 ảnh, 58.324 box, 640x640.
- 6 lớp: `bus, car, microbus, motorbike, pickup-van, truck`.
- Split gốc chỉ có `train/` → repo tự chia stratified 80/10/10 theo lớp hiếm nhất.

| Split | Ảnh | Box |
|---|---:|---:|
| Train | 7.370 | 46.543 |
| Val | 922 | 6.008 |
| Test | 919 | 5.773 |

- Lưu ý: `truck` hiếm (2.67%), `car` chiếm ~46.8% tổng box → cần báo cáo theo từng lớp.

**3.2. Dataset UA-DETRAC (CustomNet)**
- 4 lớp: car, bus, truck, van. Ảnh CCTV giao thông.
- 1.569 train / 275 val / 971 test (100 sequence).
- Script chuẩn hóa nhãn, remap class id, chia theo frame gốc để tránh leakage.

**3.3. Tiền xử lý / chia dữ liệu**
- Roboflow: stratified split theo lớp hiếm nhất.
- UA-DETRAC: group split theo frame gốc (tránh augment của cùng frame rơi vào train/val).
- Ảnh đầu vào YOLO/CustomNet: 640x640.

**3.4. Pipeline hệ thống**
- `src/vehicle_detection/`: config, detector, CLI, Gradio app.
- `yolov8/`: eval, watch, save-run.
- `customnet/`: model, train, predict, prepare_data.
- `scripts/`: doctor, split dataset, build notebook.

Sơ đồ pipeline (đưa vào báo cáo):

```text
Dataset -> Split/Prepare -> Train -> best.pt -> Evaluate (val/test)
                                         -> Demo (image/webcam/video/track)
```

**3.5. Thiết lập thí nghiệm**

| Thí nghiệm | Model | Pretrained | imgsz | Batch | Epoch | Thiết bị |
|---|---|---:|---:|---:|---:|---|
| Baseline | YOLOv8n | COCO | 640 | 16 | 40 | CPU Ryzen 7 8845H |
| TN A (Gia Hân) | YOLOv8s | COCO | 640 | 8 | 40 | RTX 2050 4GB |
| TN B (Minh Quân) | YOLO11s | COCO | 640 | 8 | 40 | RTX 3050 4GB |
| TN C (repo) | YOLOv8n | Không | 640 | 16 | 40 | GPU (nếu chạy) |
| CustomNet (Huy) | CustomNet | Không | 640 | 8 | 40 | RTX 3050 Ti 4GB |

### Chương 4. Thực nghiệm và kết quả (2–3 trang)

**4.1. Kết quả YOLOv8n baseline (Roboflow 6 lớp, test 919 ảnh)**

| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| all | 0.7036 | 0.7135 | 0.7085 | 0.7631 | 0.4492 |
| bus | 0.8204 | 0.8510 | 0.8354 | 0.8876 | 0.5986 |
| car | 0.6515 | 0.7405 | 0.6932 | 0.7593 | 0.3898 |
| microbus | 0.6731 | 0.6942 | 0.6835 | 0.7303 | 0.4409 |
| motorbike | 0.7010 | 0.5937 | 0.6429 | 0.7013 | 0.2956 |
| pickup-van | 0.6146 | 0.6611 | 0.6370 | 0.6924 | 0.4078 |
| truck | 0.7612 | 0.7403 | 0.7506 | 0.8075 | 0.5626 |

Nhận xét:
- `bus` đạt tốt nhất (mAP@50 0.888); `truck` và `car` cũng cao.
- `motorbike` và `pickup-van` thấp hơn (vật thể nhỏ/đa dạng bối cảnh); `microbus` trung bình-khá.
- mAP tổng bị chi phối bởi lớp `car` (nhiều box nhất) → cần nhìn cả bảng theo lớp.

**4.2. So sánh các thí nghiệm YOLO (Roboflow)**

| Mô hình | Pretrained | mAP@50 | mAP@50-95 | Thời gian |
|---|---:|---:|---:|---:|
| YOLOv8n (baseline, CPU) | COCO | 0.7631 | 0.4492 | 8.26 h (CPU Ryzen 7 8845H) |
| YOLOv8s (TN A) | COCO | 0.7726 | 0.4622 | 2.63 h (RTX 2050 4GB) |
| YOLO11s (TN B) | COCO | 0.774 | 0.466 | 2.88 h (RTX 3050 4GB) |
| YOLOv8n scratch (TN C, tham khảo repo) | Không | _chưa chạy_ | _chưa chạy_ | _chưa chạy_ |

Nhận xét sơ bộ:
- YOLOv8s cho mAP cao hơn YOLOv8n một chút (0.7726 vs 0.7631) nhưng model lớn hơn.
- GPU rút ngắn thời gian train rất mạnh (2.63h vs 8.26h).

**4.3. CustomNet vs YOLO trên UA-DETRAC (test 971 ảnh, 4 lớp)**

| Mô hình | Pretrained | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Params | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CustomNet | Không | 0.301 | 0.302 | 0.302 | 0.138 | 0.082 | 1.17M | 33.8 |
| YOLOv8n | COCO | 0.442 | 0.316 | 0.368 | 0.308 | 0.214 | 3.14M | 23.7 |
| YOLO11n | COCO | 0.463 | 0.278 | 0.347 | 0.292 | 0.202 | 2.61M | 18.9 |

Nhận xét:
- YOLO pretrained vượt trội về mAP/F1 nhờ pretrained + kiến trúc tối ưu.
- CustomNet nhẹ nhất (1.17M params) và FPS cao nhất (33.8), phù hợp mục tiêu học thuật.
- CustomNet có dấu hiệu overfit/leakage trên val (val mAP@50 ~0.95 nhưng test 0.138) do đặc thù chia dữ liệu video; **chỉ dùng số test trong kết luận**.

**4.4. Hình/biểu đồ nên đưa vào báo cáo**
- `docs/experiments/vehicle_yolov8n/results.png` (loss/mAP theo epoch)
- `docs/experiments/vehicle_yolov8n/confusion_matrix_normalized.png`
- `docs/experiments/vehicle_yolov8n/val_batch0_pred.jpg`
- `docs/experiments/v8s_640/results.png` và `val_batch0_pred.jpg`
- `customnet/results/training_curves.png`
- `customnet/results/per_class_pr_confusion.png`
- `customnet/results/predictions.png`
- Ảnh demo Gradio/video (tự chụp màn hình khi chạy `make app` / `make track`)

### Chương 5. Demo ứng dụng (0.5–1 trang)

**5.1. Chức năng**
- Detect ảnh: upload ảnh → bounding box + nhãn + confidence + bảng đếm.
- Webcam realtime.
- Video: xử lý theo frame/stride, xuất video kết quả.
- Tracking (ByteTrack): gán ID, đếm xe không trùng (`unique_counts`).

**5.2. Công nghệ**
- Python, Ultralytics YOLO, OpenCV, Gradio.
- CLI: `detect`, `video`, `track`, `train`, `eval`.
- Cấu hình qua `.env` và `src/vehicle_detection/config.py`.

**5.3. Kịch bản demo**
1. `make doctor` (môi trường OK).
2. `make demo` (ảnh mẫu).
3. `make app` (mở Gradio).
4. Upload ảnh/video, chỉnh conf/IoU, bật tracking.

**Hình demo (cần bổ sung):** **[TODO: chèn screenshot Gradio — tab Ảnh/Webcam/Video, có bounding box + bảng đếm JSON/count]**. **[TODO: chèn screenshot/video/gif demo tracking (ByteTrack, hiển thị ID/đếm unique)]**.

### Chương 6. Kết luận và hướng phát triển

**6.1. Kết luận**
- Đã xây dựng pipeline hoàn chỉnh cho nhận dạng phương tiện: dữ liệu, train, eval, demo.
- YOLOv8n baseline đạt mAP@50 0.7631 trên tập test Roboflow 6 lớp.
- YOLOv8s cải thiện nhẹ mAP (0.7726) nhưng cần GPU và model lớn hơn.
- CustomNet giúp hiểu sâu bản chất detection; tuy nhẹ và nhanh, độ chính xác thấp hơn YOLO pretrained trên UA-DETRAC.
- Kết quả cho thấy transfer learning là lựa chọn hiệu quả cho dataset vừa/nhỏ.

**6.2. Hạn chế**
- Dataset Roboflow có nguy cơ leakage do frame gần nhau từ cùng video.
- Lớp hiếm (`truck`, `microbus`, `pickup-van`) có hiệu năng thấp.
- Máy CPU train chậm; TN C (scratch) chưa chạy nên chưa kết luận đầy đủ về transfer learning.
- Chưa đếm theo hướng/làn, chưa tối ưu triển khai.

**6.3. Hướng phát triển**
- Bổ sung dữ liệu cho lớp hiếm, augment hợp lý.
- Hoàn thiện TN C (scratch) để có so sánh transfer learning đầy đủ.
- Dùng tracking mạnh hơn (OC-SORT/DeepSORT) và counting theo line/ROI.
- Export ONNX/TensorRT, đóng gói web/API.

### Tài liệu tham khảo (gợi ý)
- Ultralytics YOLO Docs: https://docs.ultralytics.com/
- Roboflow Universe dataset: https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs
- UA-DETRAC dataset (mirror): https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection
- ByteTrack (Ultralytics tracking): https://docs.ultralytics.com/modes/track/
- Gradio: https://www.gradio.app/docs/

### Phụ lục gợi ý
- Cấu trúc thư mục repo.
- Lệnh chạy chính (`make setup`, `make data`, `make split`, `make train-full`, `make eval-report`, `make app`).
- Môi trường: Python 3.12, torch/ultralytics, CPU/GPU.
- Link commit/tag bằng chứng.

---

## 3. Nội dung cho slide PPT (15–17 slide)

> Mỗi slide có: **Tiêu đề / Nội dung hiển thị / Hình gợi ý / Lời nói**.

### Slide 1 — Trang bìa
- **Nội dung:** Nhận dạng phương tiện bằng học sâu (YOLO & CustomNet) | Môn Máy học | Nhóm/Tên SV | GVHD [Nguyễn Thanh Phước] | Ngày.
- **Hình:** ảnh nền giao thông + box detection (dùng `docs/experiments/v8s_640/val_batch0_pred.jpg` làm nền mờ).
- **Lời nói:** "Nhóm em xin trình bày đồ án nhận dạng phương tiện trong ảnh/video, tập trung vào so sánh YOLO transfer learning và CNN tự thiết kế."

### Slide 2 — Bài toán & mục tiêu
- **Nội dung:**
  - Bài toán: phát hiện + phân loại phương tiện trong ảnh/video.
  - Output: bounding box, class, confidence, đếm số xe.
  - Mục tiêu: pipeline hoàn chỉnh + so sánh mô hình + demo.
- **Hình:** sơ đồ input ảnh → output box + bảng đếm.
- **Lời nói:** Nhấn mạnh đây là object detection, không chỉ classification.

### Slide 3 — Tổng quan hướng tiếp cận
- **Nội dung:**
  - Hướng 1: YOLO pretrained (transfer learning) — kết quả chính.
  - Hướng 2: CustomNet tự viết (from scratch) — mục tiêu học thuật.
  - Demo: CLI + Gradio + tracking.
- **Hình:** bảng 2 hướng (như README).
- **Lời nói:** "Nhóm vừa làm sản phẩm chạy được, vừa làm phần so sánh để hiểu mô hình."

### Slide 4 — Dataset Roboflow
- **Nội dung:**
  - 9.211 ảnh, 58.324 box, 6 lớp.
  - Lớp: bus, car, microbus, motorbike, pickup-van, truck.
  - Chia stratified 80/10/10: 7370/922/919.
- **Hình:** biểu đồ phân bố lớp (tự vẽ) hoặc bảng lớp.
- **Lời nói:** Nêu vấn đề mất cân bằng lớp (truck 2.67%, car 46.8%).

### Slide 5 — Dataset UA-DETRAC & CustomNet
- **Nội dung:**
  - UA-DETRAC: 4 lớp, 1.569 train / 275 val / 971 test.
  - Dùng cho CustomNet from scratch.
  - Đã xử lý remap nhãn và split theo frame gốc để giảm leakage.
- **Hình:** ảnh mẫu UA-DETRAC + sơ đồ split.
- **Lời nói:** "Dataset này dùng cho phần tự viết CNN để so sánh công bằng ở bối cảnh riêng."

### Slide 6 — Kiến trúc hệ thống / Pipeline
- **Nội dung:**
  - Data -> Train -> Evaluate -> Demo.
  - Module: `src/vehicle_detection`, `yolov8`, `customnet`, `scripts`.
  - Lệnh chính: `make data split train-full eval-report app`.
- **Hình:** sơ đồ pipeline (Mermaid/box diagram).
- **Lời nói:** Nhấn mạnh repo có thể tái lập bằng Makefile.

### Slide 7 — Mô hình YOLO & thiết lập thí nghiệm
- **Nội dung:**
  - YOLOv8n baseline: 3.0M params, pretrained COCO, 40 epoch, CPU.
  - TN A: YOLOv8s (11.2M) — kiểm tra mô hình lớn hơn.
  - TN B: YOLO11s (9.4M) — so kiến trúc mới.
- **Hình:** bảng thiết lập thí nghiệm.
- **Lời nói:** "Mỗi thí nghiệm chỉ đổi một biến để so sánh có kiểm soát."

### Slide 8 — CustomNet (tự thiết kế)
- **Nội dung:**
  - CNN anchor-free, 1.17M params.
  - Tự viết dataset/loss/decode/NMS/train loop.
  - Mục tiêu: hiểu pipeline, không chỉ gọi API.
- **Hình:** sơ đồ kiến trúc CustomNet (từ notebook/hình tự vẽ).
- **Lời nói:** "Đây là phần chứng minh nhóm hiểu cơ chế detection ở mức thấp hơn."

### Slide 9 — Kết quả YOLOv8n baseline (chính)
- **Nội dung (bảng rút gọn):**
  - all: P 0.704, R 0.714, F1 0.709, mAP@50 0.763, mAP@50-95 0.449.
  - Tốt: bus (mAP@50 0.888), truck (0.808), car (0.759).
  - Khó hơn: pickup-van (0.692), motorbike (0.701), microbus (0.730) — thấp hơn bus/car nhưng không quá tệ.
- **Hình:** `docs/experiments/vehicle_yolov8n/confusion_matrix_normalized.png`.
- **Lời nói:** Giải thích lớp hiếm/nhỏ/giống nhau gây khó.

### Slide 10 — So sánh thí nghiệm YOLO
- **Nội dung:**
  - YOLOv8n CPU: 0.7631 / 0.4492 / 8.26h.
  - YOLOv8s (RTX 2050): 0.7726 / 0.4622 / 2.63h.
  - YOLO11s (TN B): 0.774 / 0.466 / 2.88h (RTX 3050).
- **Hình:** biểu đồ cột mAP@50 và mAP@50-95.
- **Lời nói:** "Mô hình lớn hơn cải thiện nhẹ; GPU giúp rút ngắn thời gian đáng kể."

### Slide 11 — So sánh CustomNet vs YOLO (UA-DETRAC)
- **Nội dung:**
  - CustomNet: F1 0.302, mAP@50 0.138, 1.17M, 33.8 FPS.
  - YOLOv8n: F1 0.368, mAP@50 0.308, 3.14M, 23.7 FPS.
  - YOLO11n: F1 0.347, mAP@50 0.292.
- **Hình:** `customnet/results/predictions.png`.
- **Lời nói:** "CustomNet nhanh/nhẹ nhưng kém chính xác; YOLO pretrained thắng rõ về chất lượng. Trong demo, nhóm cho chọn cả 2 loại model để minh họa sự khác biệt."

### Slide 12 — Trực quan kết quả train
- **Nội dung:**
  - Loss giảm, mAP tăng theo epoch.
  - Minh họa dự đoán thực tế.
- **Hình:** `docs/experiments/v8s_640/results.png` + `docs/experiments/v8s_640/val_batch0_pred.jpg`.
- **Lời nói:** "Bằng chứng train được lưu trong `docs/experiments/` để tái lập."

### Slide 13 — Demo ứng dụng
- **Nội dung:**
  - Gradio: Ảnh/Webcam/Video.
  - Chọn model YOLO tự train (outputs/experiments) hoặc CustomNet tự viết; có ô nhập đường dẫn weights thủ công + nút refresh.
  - Tracking ByteTrack: đếm xe không trùng ID (YOLO).
- **Hình:** **[TODO: screenshot Gradio — tab Ảnh/Webcam/Video (box + bảng đếm JSON/count)]**; **[TODO: screenshot/video/gif demo tracking ByteTrack (ID + unique counts)]**.
- **Lời nói:** Demo live 30–60s: chọn model (YOLO/CustomNet) → upload ảnh → chỉnh conf → bật tracking video (YOLO).

### Slide 14 — Hạn chế & bài học
- **Nội dung:**
  - Mất cân bằng/lớp khó (microbus, pickup-van, motorbike nhỏ/che khuất).
  - Nguy cơ leakage với dữ liệu trích từ video.
  - CPU chậm; TN C (scratch) chưa có bằng chứng.
  - CustomNet overfit val khi chia video không chuẩn (val cao, test thấp).
- **Hình:** icon cảnh báo / bảng hạn chế.
- **Lời nói:** Nêu thẳng hạn chế để tăng độ tin cậy.

### Slide 15 — Kết luận & hướng phát triển
- **Nội dung:**
  - Đã có pipeline + demo + kết quả so sánh.
  - YOLO pretrained phù hợp cho bài toán thực tế.
  - Hướng phát triển: thêm data, hoàn thiện TN C, counting theo làn, ONNX/TensorRT.
- **Hình:** slide tổng kết 3 gạch đầu dòng.
- **Lời nói:** "Đồ án đáp ứng mục tiêu môn học và có thể mở rộng thành hệ thống đếm xe thực tế."

### Slide 16 — Q&A / Tài liệu tham khảo
- **Nội dung:** link repo/tài liệu, cảm ơn, Q&A.
- **Hình:** QR repo (nếu có) hoặc logo công cụ.
- **Lời nói:** Mời câu hỏi.

> Ghi chú kỹ thuật cho demo: model YOLO tự train đặt trong `outputs/` hoặc `experiments/` sẽ tự hiện trong dropdown; CustomNet dùng `customnet/weights/CustomNet_UA-DETRAC_best.pt` (4 lớp UA-DETRAC, không tracking).

---

## 4. Câu hỏi phản biện thường gặp (chuẩn bị trả lời)

1. **Vì sao chọn YOLO?** Nhanh, dễ fine-tune, phù hợp realtime và demo.
2. **Vì sao mAP không quá cao ở vài lớp?** Dữ liệu lệch lớp, lớp nhỏ/giống nhau (`microbus` vs `bus/car`).
3. **Transfer learning có ích gì?** Hội tụ nhanh, mAP tốt hơn train from scratch (đặc biệt khi data hạn chế).
4. **CustomNet để làm gì nếu kém hơn YOLO?** Để hiểu và tự hiện thực pipeline detection; chứng minh nhóm không chỉ dùng framework.
5. **Vì sao test CustomNet thấp nhưng val cao?** Chia dữ liệu video không tách frame gốc sẽ gây leakage; kết luận dùng test.
6. **Có đếm xe được không?** Có, bằng ByteTrack theo track ID (`make track` / bật tracking trong app).
7. **Làm sao tái lập kết quả?** Có `Makefile`, `docs/experiments/*/run.json`, args, CSV, và hướng dẫn trong README/docs.

---

## 5. Checklist nộp / thuyết trình

- [x] Chốt tên nhóm, GVHD, danh sách thành viên.
- [x] Chụp screenshot Gradio + video demo tracking. **[TODO]**
- [x] Đã có số liệu TN B (YOLO11s): mAP@50 0.774, mAP@50-95 0.466 (RTX 3050).
- [ ] Chèn hình từ `docs/experiments/` và `customnet/results/` (kèm TODO chỗ thiếu demo).
- [ ] Xuất báo cáo DOCX theo mục lục Chương 1–6.
- [ ] Tạo PPT 15–16 slide theo mục 3.
- [ ] Chuẩn bị demo local: `make doctor`, `make app`, `make track` (chuẩn bị sẵn ảnh/video demo để chèn).
