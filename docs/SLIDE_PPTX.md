# SLIDE PPTX — Nội dung hoàn chỉnh (copy vào PowerPoint)

Tài liệu này là bản **sẵn sàng đưa vào slide**. Mỗi slide có: tiêu đề, nội dung nên đặt trên slide, hình nên chèn, và lời nói gợi ý.
Số liệu đã đối chiếu với `docs/RESULTS.md`, `docs/experiments/*/eval_test_summary.json`, `docs/experiments/*/run.json`, `customnet/results/summary.json`.

---

## Thông tin dùng cho slide bìa / footer

- Tên đề tài: **Nhận dạng phương tiện trong ảnh/video bằng học sâu (YOLO & CustomNet)**
- Môn: Máy học — Đồ án cuối kỳ
- Nhóm: 20 — Vehicle Detection (4 thành viên)
- Thành viên:
  - Bùi Quyền Kiệt — YOLOv8n baseline (CPU), tích hợp pipeline/demo, tổng hợp báo cáo
  - Nguyễn Quốc Huy — CustomNet (CNN tự viết, from scratch)
  - Nguyễn Hoàng Gia Hân — Thí nghiệm A: YOLOv8s
  - Nguyễn Hoàng Minh Quân — Thí nghiệm B: YOLO11s
- GVHD: Nguyễn Thanh Phước
- Ngày: 12/12/2026
- Repo: `do_an_vehicle_detection`

---

## Slide 1 — Bìa
**Trên slide**
- NHẬN DẠNG PHƯƠNG TIỆN TRONG ẢNH/VIDEO BẰNG HỌC SÂU
- So sánh YOLO (transfer learning) và CustomNet (from scratch)
- Nhóm 20 — Vehicle Detection | GVHD: Nguyễn Thanh Phước | 12/12/2026

**Hình**
- `docs/experiments/v8s_640/val_batch0_pred.jpg` (đặt nền mờ) hoặc `docs/assets/demo/demo-gradio-pic.png`.

**Lời nói (20-30s)**
Nhóm em xin trình bày đồ án nhận dạng phương tiện trong ảnh/video. Đồ án không chỉ train một mô hình, mà xây dựng pipeline hoàn chỉnh và so sánh hai hướng: YOLO transfer learning và CNN tự thiết kế.

## Slide 2 — Bài toán & mục tiêu
**Trên slide**
- Bài toán: **Object Detection** phương tiện giao thông (ảnh/video)
- Đầu vào: ảnh / webcam / video
- Đầu ra: `class + confidence + bounding box` + số lượng xe
- Mục tiêu:
  1. Pipeline hoàn chỉnh: data → train → eval → demo
  2. So sánh YOLO các cấu hình (baseline / mô hình lớn hơn / kiến trúc mới)
  3. Tự viết CustomNet để hiểu bản chất detection
  4. Demo chạy được (CLI + Gradio)

**Hình**
- Sơ đồ 3 khối: `Input image/video -> Model -> Boxes + labels + counts`.

**Lời nói**
Đây là bài toán object detection: không chỉ phân loại có xe hay không, mà phải chỉ ra xe gì và nằm ở đâu trong ảnh.

## Slide 3 — Hai hướng tiếp cận
**Trên slide**
| Hướng | Mô hình | Dataset | Vai trò |
|---|---|---|---|
| Transfer learning | YOLOv8n / YOLOv8s / YOLO11s (COCO pretrained) | Roboflow 9.211 ảnh, 6 lớp | Kết quả chính, demo |
| From scratch | CustomNet (CNN anchor-free tự viết) | UA-DETRAC 2.815 ảnh dùng, 4 lớp | Học thuật, so sánh |

**Hình**
- Chèn icon 2 nhánh (Pretrained YOLO vs Custom CNN).

**Lời nói**
Nhóm chọn 2 hướng để vừa có kết quả thực dụng, vừa chứng minh hiểu cơ chế detection khi tự hiện thực mô hình.

## Slide 4 — Dataset Roboflow (YOLO)
**Trên slide**
- Nguồn: Roboflow Universe `vehicle-detection-by9xs` (CC BY 4.0)
- 9.211 ảnh, 58.324 box, ảnh 640x640, định dạng YOLO
- 6 lớp: `bus, car, microbus, motorbike, pickup-van, truck`
- Split stratified 80/10/10 (theo lớp hiếm nhất):

| Split | Ảnh | Box |
|---|---:|---:|
| Train | 7.370 | 46.543 |
| Val | 922 | 6.008 |
| Test | 919 | 5.773 |

**Hình**
- `docs/experiments/vehicle_yolov8n/labels.jpg` (phân bố nhãn) hoặc tự vẽ bar chart.

**Lời nói**
Dataset gốc chỉ có train, nên nhóm tự chia stratified train/val/test. Lớp `car` chiếm nhiều nhất, `truck` hiếm hơn nên cần xem metric theo từng lớp.

## Slide 5 — Dataset UA-DETRAC (CustomNet)
**Trên slide**
- Nguồn: UA-DETRAC (mirror Hugging Face)
- 4 lớp: `car, bus, truck, van`
- Dùng cho CustomNet from scratch
- Quy mô: 1.569 train / 275 val / 971 test
- Xử lý quan trọng:
  - Remap nhãn đúng class id
  - Split theo **frame gốc** để tránh leakage từ frame augment liền nhau

**Hình**
- `customnet/samples/sample_01.jpg` (ảnh mẫu dataset).

**Lời nói**
Với video/ảnh trích từ video, nếu chia ngẫu nhiên có thể bị leakage. Nhóm đã tách theo frame gốc để đánh giá công bằng hơn.

## Slide 6 — Pipeline hệ thống
**Trên slide**
- `Dataset -> Prepare/Split -> Train -> Evaluate -> Demo`
- Code chính:
  - `src/vehicle_detection/`: config, detector, CLI, Gradio app
  - `yolov8/`: eval, watch, save-run
  - `customnet/`: model, train, predict, prepare_data
  - `scripts/`: split/download/doctor
- Lệnh demo: `make doctor` → `make demo` → `make app`

**Hình**
- Sơ đồ pipeline (khối) hoặc sơ đồ thư mục.

**Lời nói**
Nhóm đóng gói thành pipeline có thể tái lập bằng Makefile, từ chuẩn bị dữ liệu đến train, đánh giá và demo.

## Slide 7 — Mô hình & thiết lập thí nghiệm YOLO
**Trên slide**
| Thí nghiệm | Model | Pretrained | imgsz | Batch | Epoch | Thiết bị |
|---|---|---:|---:|---:|---:|---|
| Baseline | YOLOv8n | COCO | 640 | 16 | 40 | CPU Ryzen 7 8845H |
| TN A (Gia Hân) | YOLOv8s | COCO | 640 | 8 | 40 | RTX 2050 4GB |
| TN B (Minh Quân) | YOLO11s | COCO | 640 | 8 | 40 | RTX 3050 4GB |

- Cùng dataset/split, cùng 40 epoch, patience 15.

**Hình**
- Bảng thiết lập (trên slide).

**Lời nói**
Mỗi thí nghiệm chỉ đổi một biến chính để so sánh công bằng: baseline nano, lên small, rồi sang kiến trúc YOLO11s cùng cỡ.

## Slide 8 — CustomNet tự thiết kế
**Trên slide**
- CNN anchor-free, grid stride 8
- Head dự đoán: `heatmap + box size (wh) + offset`
- 1.17M tham số (nhẹ)
- Tự hiện thực: dataset, loss, decode, NMS, train/eval
- Mục tiêu: hiểu pipeline detection, không chỉ gọi API

**Hình**
- `customnet/results/training_curves.png` (hoặc sơ đồ kiến trúc tự vẽ).

**Lời nói**
CustomNet là phần học thuật để nhóm hiểu sâu cách một detector hoạt động từ dữ liệu đến dự đoán box.

## Slide 9 — Kết quả YOLOv8n baseline (Roboflow, test 919 ảnh)
**Trên slide**
| Lớp | P | R | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| **all** | 0.704 | 0.714 | 0.709 | **0.763** | 0.449 |
| bus | 0.820 | 0.851 | 0.835 | 0.888 | 0.599 |
| car | 0.652 | 0.741 | 0.693 | 0.759 | 0.390 |
| microbus | 0.673 | 0.694 | 0.684 | 0.730 | 0.441 |
| motorbike | 0.701 | 0.594 | 0.643 | 0.701 | 0.296 |
| pickup-van | 0.615 | 0.661 | 0.637 | 0.692 | 0.408 |
| truck | 0.761 | 0.740 | 0.751 | 0.808 | 0.563 |

**Hình**
- `docs/experiments/vehicle_yolov8n/confusion_matrix_normalized.png`.

**Lời nói**
Baseline YOLOv8n đạt mAP@50 0.763. Bus và truck tốt; motorbike/pickup-van khó hơn do nhỏ hoặc dễ nhầm.

## Slide 10 — So sánh YOLO (Roboflow)
**Trên slide**
| Mô hình | Pretrained | mAP@50 | mAP@50-95 | Thời gian |
|---|---:|---:|---:|---:|
| YOLOv8n (baseline) | COCO | 0.7631 | 0.4492 | 8.26h (CPU) |
| YOLOv8s (TN A) | COCO | 0.7726 | 0.4622 | 2.63h (RTX 2050) |
| YOLO11s (TN B) | COCO | 0.7741 | 0.4656 | 2.88h (RTX 3050) |

- YOLO11s gần hòa YOLOv8s (+0.0015 mAP@50) nhưng nhẹ hơn (9.4M vs 11.2M tham số).

**Hình**
- Biểu đồ cột 3 model (mAP@50/mAP@50-95) tự vẽ từ bảng.

**Lời nói**
Transfer learning cho kết quả tốt. Nâng model lên small/YOLO11s cải thiện nhẹ; khác biệt giữa v8s và v11s không lớn.

## Slide 11 — CustomNet vs YOLO (UA-DETRAC, test 971 ảnh)
**Trên slide**
| Mô hình | Pretrained | F1 | mAP@50 | mAP@50-95 | Params | FPS |
|---|---:|---:|---:|---:|---:|---:|
| CustomNet | Không | 0.302 | 0.138 | 0.082 | 1.17M | 33.8 |
| YOLOv8n | COCO | 0.368 | 0.308 | 0.214 | 3.14M | 23.7 |
| YOLO11n | COCO | 0.347 | 0.292 | 0.202 | 2.61M | 18.9 |

**Hình**
- `customnet/results/predictions.png`.

**Lời nói**
CustomNet nhanh và nhẹ nhưng mAP thấp hơn rõ rệt. Điều này cho thấy pretrained + kiến trúc tối ưu của YOLO có lợi thế lớn khi dữ liệu hạn chế.

## Slide 12 — Trực quan quá trình train
**Trên slide**
- Loss giảm, mAP tăng theo epoch
- YOLOv8n: best epoch 40/40, 8.26h CPU
- YOLOv8s: best epoch 34/40, 2.63h GPU
- YOLO11s: best epoch 36/40, 2.88h GPU

**Hình**
- Trái: `docs/experiments/v8s_640/results.png`
- Phải: `docs/experiments/v8s_640/val_batch0_pred.jpg`

**Lời nói**
Nhóm lưu đầy đủ bằng chứng train (args, results.csv, confusion matrix, run.json) để có thể kiểm chứng lại.

## Slide 13 — Demo ứng dụng
**Trên slide**
- Giao diện Gradio: **Ảnh / Webcam / Video**
- Chọn model: YOLO pretrained, YOLO tự train, CustomNet
- Tracking ByteTrack: gán ID, đếm xe không trùng (`unique_counts`)
- CLI: `detect`, `video`, `track`, `eval`

**Hình**
- `docs/assets/demo/demo-gradio-pic.png`
- `docs/assets/demo/demo-gradio-video.png`

**Lời nói**
Demo trực tiếp: chọn model, upload ảnh/video, chỉnh confidence/IoU, bật tracking để đếm xe theo ID.

## Slide 14 — Kết quả demo (minh họa)
**Trên slide**
- YOLO: detect tốt nhiều lớp phương tiện trong cảnh giao thông
- CustomNet: chạy được, minh họa pipeline tự viết (4 lớp UA-DETRAC)
- Tracking: đếm theo ID, giảm đếm trùng

**Hình**
- `docs/assets/demo/yolo-ketqua.webp` (hoặc `.mp4`)
- `docs/assets/demo/customnet-ketqua.webp`

**Lời nói**
Phần demo cho thấy hệ thống dùng được thực tế; YOLO phù hợp cho kết quả chính, CustomNet phù hợp cho mục tiêu học thuật.

## Slide 15 — Hạn chế & bài học
**Trên slide**
- Mất cân bằng lớp: `car` nhiều, `truck`/`pickup-van` ít
- Lớp khó: motorbike nhỏ, pickup-van/microbus dễ nhầm
- Roboflow tách từ video → có nguy cơ leakage nhẹ nếu frame gần nhau
- CustomNet: val rất cao (0.949 mAP@50) nhưng test thấp (0.138) → dấu hiệu leakage/overfit do đặc thù video
- CPU train chậm; chưa chạy TN C (scratch)

**Hình**
- `customnet/results/per_class_pr_confusion.png` hoặc bảng hạn chế.

**Lời nói**
Nhóm nêu rõ hạn chế để kết luận trung thực: số test mới là số đáng tin, và cần cẩn thận với cách chia dữ liệu video.

## Slide 16 — Kết luận & hướng phát triển
**Trên slide**
- Đã xây dựng pipeline end-to-end + demo hoạt động
- Kết quả chính (Roboflow test): YOLOv8n **0.763** mAP@50, YOLOv8s **0.773**, YOLO11s **0.774**
- CustomNet chứng minh hiểu pipeline detection; YOLO pretrained hiệu quả hơn cho dữ liệu thực tế
- Hướng phát triển:
  - Chạy TN C (scratch) để chốt vai trò transfer learning
  - Bổ sung data lớp hiếm, augment
  - Đếm theo làn/ROI, DeepSORT/OC-SORT
  - Export ONNX/TensorRT

**Hình**
- Slide tổng kết 3 cột: Đã làm / Kết quả / Hướng phát triển.

**Lời nói**
Đồ án đáp ứng mục tiêu môn học: có hệ thống chạy được, có đánh giá định lượng, và có so sánh có kiểm chứng.

## Slide 17 — Q&A
**Trên slide**
- Cảm ơn thầy/cô và các bạn đã lắng nghe
- Q&A
- Tài liệu tham khảo:
  - Ultralytics YOLO Docs
  - Roboflow Universe dataset `vehicle-detection-by9xs`
  - UA-DETRAC (HF mirror)
  - Gradio Docs

**Hình**
- QR repo (nếu có) / ảnh demo nhỏ.

**Lời nói**
Nhóm xin sẵn sàng trả lời câu hỏi.

---

## Phụ lục: Câu hỏi phản biện (để trả lời khi được hỏi)

1. **Vì sao chọn YOLO?** One-stage, nhanh, dễ fine-tune, có ecosystem Ultralytics, phù hợp demo realtime.
2. **Vì sao không chỉ dùng accuracy?** Detection cần đánh giá cả vị trí box; dùng Precision/Recall/F1/mAP.
3. **mAP@50 và mAP@50-95 khác gì?** mAP@50 dễ hơn (IoU 0.5); mAP@50-95 chặt hơn, đo chất lượng localization tốt hơn.
4. **Vì sao YOLOv8s chỉ hơn YOLOv8n một chút?** Dataset có thể đã bão hòa với model nhỏ; gain nhỏ nhưng nhất quán.
5. **YOLO11s có đáng hơn YOLOv8s không?** mAP gần như hòa (0.7741 vs 0.7726) nhưng nhẹ hơn (9.4M vs 11.2M params) → lợi thế về hiệu quả.
6. **CustomNet kém hơn vì sao?** Không pretrained, kiến trúc đơn giản hơn, dữ liệu UA-DETRAC khó và có đặc thù video; mục tiêu là học thuật.
7. **Val cao nhưng test thấp của CustomNet nghĩa là gì?** Có nguy cơ leakage/overfit do frame gần nhau; vì vậy chỉ dùng test trong kết luận.
8. **Có đếm xe không?** Có, dùng ByteTrack gán ID để đếm unique (`make track` / bật tracking trong Gradio).
9. **Làm sao tái lập?** `make setup`, `make data`, `make split`, `make train-full`, `make eval-report`, `make save-run`; bằng chứng lưu ở `docs/experiments/*/run.json`.

## Phụ lục: Mapping hình cho PPT

| Slide | Hình khuyến nghị |
|---|---|
| 1 | `docs/experiments/v8s_640/val_batch0_pred.jpg` hoặc `docs/assets/demo/demo-gradio-pic.png` |
| 4 | `docs/experiments/vehicle_yolov8n/labels.jpg` |
| 5 | `customnet/samples/sample_01.jpg` |
| 8 | `customnet/results/training_curves.png` |
| 9 | `docs/experiments/vehicle_yolov8n/confusion_matrix_normalized.png` |
| 11 | `customnet/results/predictions.png` |
| 12 | `docs/experiments/v8s_640/results.png`, `docs/experiments/v8s_640/val_batch0_pred.jpg` |
| 13 | `docs/assets/demo/demo-gradio-pic.png`, `docs/assets/demo/demo-gradio-video.png` |
| 14 | `docs/assets/demo/yolo-ketqua.webp`, `docs/assets/demo/customnet-ketqua.webp` |
| 15 | `customnet/results/per_class_pr_confusion.png` |
