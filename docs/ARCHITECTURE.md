# Kiến trúc code

Mục tiêu: đủ gọn để đọc hết trong 30 phút, tách bạch để sửa từng phần.

## Cấu trúc tổng

```text
src/vehicle_detection/   thư viện dùng chung: config, detector, CLI, app
yolov8/                  nhánh YOLOv8: eval, watch, save-run + tài liệu train
customnet/               nhánh CNN tự train: model, train, predict, weights, kết quả
experiments/             khung làm việc của 3 thành viên (A/B/C)
scripts/                 hạ tầng dùng chung: setup dữ liệu, split, doctor, build notebook
tests/                   unit test
docs/                    tài liệu chung: setup, data, kết quả, thuyết trình
data/ outputs/ logs/     dữ liệu, kết quả, log (không commit)
```

## Thư viện dùng chung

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

## Luồng suy luận

```text
ảnh/video
   ▼
VehicleDetector.__init__           config.resolve_weights("auto")
   │                                └─ outputs/vehicle_yolov8n/weights/best.pt
   │                                   nếu chưa có → "yolov8n.pt" (COCO)
   ▼
model.predict(...)                 Ultralytics trả Results
   ▼
detections_from_result()           → list[Detection(class_name, conf, bbox, track_id)
   ▼
draw_detections()                  vẽ box + nhãn lên ảnh BGR
   ▼
DetectionResult(...).payload()     → dict để in/JSON
```

`uses_coco_fallback` bật khi model có lớp đặc trưng COCO, nhờ vậy demo được ngay trước khi train.

## Vòng đời một lần train YOLO

```text
make train-full
 └─ python -m vehicle_detection.cli train ...
     ├─ CONFIG.find_data_yaml(None)  → data/vehicle-detection-by9xs-3/data.yaml
     ├─ YOLO("yolov8n.pt")           → nạp weights COCO
     └─ model.train(...)             → outputs/vehicle_yolov8n/ (Ultralytics tự ghi)
```

Sau khi train, `config.trained_weights` trỏ đúng `best.pt`, nên demo/eval tự dùng weights mới.

## Nhánh YOLOv8 (`yolov8/`)

| File | Vai trò |
|---|---|
| `eval.py` | Đánh giá test, xuất metric theo lớp (CSV/JSON) |
| `watch.py` | Dashboard tiến độ train (đọc `results.csv` + log) |
| `save_run.py` | Lưu bằng chứng vào `docs/experiments/` |
| `TRAINING.md` | Quy trình, siêu tham số, thí nghiệm |
| `WALKTHROUGH.md` | Giải thích loss/metric/thanh tiến độ |
| `MODEL_CHOICE.md` | Vì sao chọn YOLOv8n, các phương án khác |

## Nhánh CustomNet (`customnet/`)

```text
customnet/
├── custom_net.py       # kiến trúc + suy luận (bản gọn, không cần Ultralytics)
├── custom_detector.py  # dataset, loss, train, mAP (nguồn sinh notebook)
├── train.py            # CLI huấn luyện
├── prepare_data.py     # tải + chuẩn hoá UA-DETRAC
├── predict.py          # CLI dự đoán ảnh/thư mục
├── check_model.py      # kiểm tra weights + chạy thử
├── weights/            # CustomNet_UA-DETRAC_best.pt
├── samples/ results/   # ảnh mẫu, metric
└── run_demo.sh|.bat    # chạy demo độc lập
```

`custom_net.py` và `custom_detector.py` **cố ý trùng phần kiến trúc**: bản `custom_net.py` chỉ đủ
để suy luận, bản `custom_detector.py` có thêm dataset/loss/train. Sửa mạng phải sửa **cả hai**.

## Scripts dùng chung

| Script | Vai trò |
|---|---|
| `doctor.py` | Kiểm tra môi trường, dataset, weights |
| `split_dataset.py` | Chia dataset Roboflow stratified train/val/test |
| `download_sample.py` | Tải ảnh mẫu để demo |
| `build_notebook.py` | Sinh notebook so sánh YOLOv8n vs YOLO11n |
| `build_custom_notebook.py` | Sinh notebook CustomNet từ `customnet/custom_detector.py` |
| `export_pdf.py` | Xuất notebook đã execute thành PDF |

> `build_*.py` tách source theo marker `# %%`. Sửa logic trong script nguồn rồi chạy lại
> `make notebook-custom` — không sửa tay file `.ipynb`.

## Kết quả và bằng chứng

- `outputs/` — weights, log, biểu đồ đầy đủ (không commit).
- `docs/experiments/<tên>/` — bản nhỏ, commit được, sinh bởi `make save-run`.
- `docs/RESULTS.md` — bảng số liệu chính thức dùng trong báo cáo.
- `experiments/A_*/`, `B_*/`, `C_*/` — nơi mỗi thành viên ghi kết quả thí nghiệm của mình.

## Quy ước code

- Python 3.11+, dùng `from __future__ import annotations`
- Type hint đầy đủ ở chữ ký hàm
- Docstring tiếng Việt, ngắn, nói *vì sao* chứ không chỉ *làm gì*
- Không hard-code đường dẫn tuyệt đối — luôn qua `CONFIG` hoặc `ROOT`
- Mọi thay đổi hành vi phải thêm/sửa test trong `tests/`

## Thêm một lớp mới

1. `src/vehicle_detection/config.py`: thêm vào `CLASS_NAMES` **đúng vị trí** trong `data.yaml`,
   thêm màu trong `CLASS_COLORS`
2. Chạy `make test` — `tests/test_config.py` nhắc nếu quên màu
3. Không cần sửa `detector.py` (nó đọc tên lớp từ model)
