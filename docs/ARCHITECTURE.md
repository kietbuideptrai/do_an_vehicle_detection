# Kiến trúc code

Mục tiêu: đủ gọn để đọc hết trong 30 phút, nhưng tách bạch rõ để sửa từng phần.

## Bản đồ module

```text
src/vehicle_detection/
├── config.py     Đọc .env, hằng số lớp, tìm data.yaml, chọn weights
├── detector.py   Bọc Ultralytics YOLO: predict / track / vẽ box
├── dataset.py    Tải dataset Roboflow, tạo subset nhỏ
├── cli.py        Giao diện dòng lệnh (11 lệnh con)
├── app.py        Giao diện Gradio (ảnh, webcam, video, tracking)
├── video_io.py   Đổi video mp4v → H.264 để phát được trên browser
└── __init__.py
```

Quan hệ phụ thuộc (mũi tên = `import`):

```text
cli.py ──► detector.py ──► config.py
   │            │
   │            └────────► video_io.py (qua cli/app)
   ├──► dataset.py ──► config.py
   └──► app.py ──► detector.py, video_io.py, config.py
```

`config.py` không import module nào khác trong package → sửa nó không làm hỏng chỗ khác.

## Luồng dữ liệu khi suy luận

```text
ảnh/video
   │
   ▼
VehicleDetector.__init__           config.resolve_weights("auto")
   │                                └─ outputs/vehicle_yolov8n/weights/best.pt
   │                                   nếu chưa có → "yolov8n.pt" (COCO)
   ▼
model.predict(...)                 Ultralytics trả Results
   │
   ▼
detections_from_result()           → list[Detection(class_name, conf, bbox, track_id)
   │                                  COCO fallback: map id COCO → 6 lớp của đề tài
   ▼
draw_detections()                  vẽ box + nhãn lên ảnh BGR
   │
   ▼
DetectionResult(annotated, detections, counts).payload()  → dict để in/JSON
```

`uses_coco_fallback` được bật khi model có các lớp đặc trưng COCO (`person`, `bicycle`, `stop sign`). Nhờ vậy có thể demo ngay bằng YOLOv8n COCO dù chưa train.

## Mỗi file làm gì

| File | Trách nhiệm | Muốn sửa gì thì vào đây |
|---|---|---|
| `config.py` | Nguồn sự thật duy nhất cho đường dẫn, tên lớp, ngưỡng | đổi số lớp, màu box, đường dẫn data/output |
| `detector.py` | Toàn bộ phần "model → box" | đổi cách vẽ, thêm model mới, đổi logic lọc lớp |
| `dataset.py` | Tải Roboflow, tạo subset stratified | đổi cách lấy dữ liệu nhỏ để train thử |
| `cli.py` | Parse tham số, gọi hàm | thêm lệnh mới |
| `app.py` | Giao diện | thêm tab, đổi slider |
| `video_io.py` | Chuyển codec video | đổi chất lượng video ra |

## Vòng đời một lần train

```text
make train-full
 └─ python -m vehicle_detection.cli train ...
     └─ cmd_train()
         ├─ CONFIG.find_data_yaml(None)  → data/vehicle-detection-by9xs-3/data.yaml
         ├─ YOLO("yolov8n.pt")           → tải/nạp weights COCO
         └─ model.train(epochs=40, ...)
             └─ outputs/vehicle_yolov8n/  (Ultralytics tự ghi)
```

Sau khi train, `config.trained_weights` trỏ đúng file `best.pt` đó, nên **mọi lệnh demo/eval tự dùng weights mới** mà không cần truyền đường dẫn.

## Scripts

| Script | Vai trò |
|---|---|
| `doctor.py` | Kiểm tra môi trường, dataset, weights (chạy đầu tiên khi có lỗi) |
| `split_dataset.py` | Chia dataset Roboflow thành train/val/test stratified |
| `prepare_data.py` | Tải + chuẩn hoá UA-DETRAC (remap nhãn, chia theo frame gốc) |
| `download_sample.py` | Tải ảnh mẫu để demo |
| `custom_detector.py` | Toàn bộ CustomNet: dataset, model, loss, mAP, train |
| `train_custom.py` | CLI train CustomNet |
| `build_notebook.py` | Sinh notebook so sánh YOLOv8n vs YOLO11n |
| `build_custom_notebook.py` | Sinh notebook CustomNet |
| `export_pdf.py` | Xuất notebook đã execute thành PDF |

> `build_*.py` sinh notebook bằng cách tách `scripts/custom_detector.py` theo dấu `# %%`. Sửa logic trong script, chạy lại `make notebook-custom` là notebook cập nhật theo — không sửa tay trong `.ipynb`.

## Gói CustomNet (`customnet_ua_detrac/`)

Gói **độc lập** để chạy suy luận CustomNet khi không cài Ultralytics:

```text
customnet_ua_detrac/
├── custom_net.py       # CHỈ phần suy luận (kiến trúc + decode + vẽ)
├── predict.py          # CLI dự đoán ảnh/thư mục
├── check_model.py      # tự kiểm tra môi trường + nạp weights
├── CustomNet_UA-DETRAC_best.pt
├── samples/            # 3 ảnh test UA-DETRAC
├── results/            # metrics test
└── run_demo.sh|.bat    # cài + chạy tự động
```

`custom_net.py` và `scripts/custom_detector.py` **cố ý trùng một phần**: gói kia chỉ chứa phần cần cho suy luận (nhẹ, không cần torchvision.ops), còn `custom_detector.py` chứa cả dataset/loss/train. Nếu sửa kiến trúc mạng, phải sửa **cả hai**.

## Quy ước code

- Python 3.11+, dùng `from __future__ import annotations`
- Type hint đầy đủ ở chữ ký hàm
- Docstring tiếng Việt, ngắn, nói *vì sao* chứ không chỉ *làm gì*
- Không hard-code đường dẫn tuyệt đối — luôn qua `CONFIG` hoặc `ROOT`
- Mọi thay đổi hành vi phải thêm/sửa test trong `tests/`

## Thêm một lớp mới (ví dụ dataset khác có thêm `xe_tai_nang`)

1. `src/vehicle_detection/config.py`: thêm vào `CLASS_NAMES` **đúng vị trí** theo `data.yaml`, thêm màu trong `CLASS_COLORS`
2. Chạy `make test` — `tests/test_config.py` sẽ nhắc nếu quên màu
3. Không cần sửa `detector.py` (nó đọc tên lớp từ model)
