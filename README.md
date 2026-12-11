# Nhận dạng phương tiện — Đồ án cuối kỳ môn Máy học

Phát hiện phương tiện trong ảnh/video theo **hai hướng tiếp cận** để so sánh:

| Hướng | Mô hình | Dataset | Vai trò |
|---|---|---|---|
| Transfer learning | YOLOv8n/YOLOv8s/YOLO11s (pretrained COCO) | Roboflow — 9.211 ảnh, 6 lớp | Kết quả chính, dùng cho demo |
| From scratch | CustomNet — CNN anchor-free tự viết | UA-DETRAC — 4 lớp | Nhánh so sánh, không pretrained |

Kèm CLI (`detect`, `video`, `track`), giao diện Gradio, notebook báo cáo và script tái lập.

## Kết quả

CustomNet vs YOLO trên UA-DETRAC (test 971 ảnh):

| Mô hình | Pretrained | F1 | mAP@50 | mAP@50-95 | Tham số | FPS |
|---|---|---|---|---|---|---|
| CustomNet | Không | 0,302 | 0,138 | 0,082 | **1,17M** | **33,8** |
| YOLOv8n | COCO | 0,368 | **0,308** | **0,214** | 3,14M | 23,7 |
| YOLO11n | COCO | 0,347 | 0,292 | 0,202 | 2,61M | 18,9 |

YOLO trên Roboflow 6 lớp (test 919 ảnh): TN A — **YOLOv8s** đạt **mAP@50 0,773** / mAP@50-95 0,462
(40 epoch, RTX 2050); TN B — **YOLO11s** đạt **0,774** / 0,466 (40 epoch, RTX 3050). Hai mô hình gần
như hòa nhau, YOLO11s nhẹ hơn (9,4M vs 11,2M tham số). Chi tiết và bằng chứng:
[`experiments/A_yolov8s/`](experiments/A_yolov8s/), [`experiments/B_yolo11s/`](experiments/B_yolo11s/).
Giải thích metric, bảng đầy đủ và cách tái lập: [`docs/RESULTS.md`](docs/RESULTS.md).

## Bắt đầu nhanh

Yêu cầu: Python 3.11–3.12, `uv` (hoặc `pip`), `git`.

```bash
git clone <repo-url> && cd do_an_vehicle_detection
cp .env.example .env          # điền ROBOFLOW_API_KEY nếu muốn tải dataset

make setup                    # torch CPU
# hoặc: make setup-gpu        # máy có GPU NVIDIA (RTX 2050 trở lên)
make doctor                   # kiểm tra môi trường + device (auto -> cuda:0 nếu có GPU)
make demo                     # thử YOLO trên ảnh mẫu (không cần dataset)
make custom-demo              # thử CustomNet trên ảnh mẫu
```

Không dùng được `make`? Xem [`docs/SETUP.md`](docs/SETUP.md) — có lệnh tương đương cho PowerShell.

## Dữ liệu

```bash
make data      # tải Roboflow (cần API key)
make split     # chia stratified 80/10/10
```

Dataset v3 có **6 lớp**, đúng thứ tự:

```text
0 bus · 1 car · 2 microbus · 3 motorbike · 4 pickup-van · 5 truck
```

Bản gốc chỉ có `train/`, repo tự chia val/test. Chi tiết + cảnh báo leakage:
[`docs/DATA.md`](docs/DATA.md).

## Huấn luyện

**YOLO** — xem [`yolov8/README.md`](yolov8/README.md):

```bash
make train-smoke   # 3 epoch / 300 ảnh, kiểm tra pipeline
make train-full    # baseline 40 epoch / 7.370 ảnh
make watch         # theo dõi realtime (NAME=<run> cho lần khác)
make eval-report   # metric test theo lớp -> outputs/eval/<run>/
make save-run      # bằng chứng -> docs/experiments/<run>/
```

**CustomNet** — xem [`customnet/README.md`](customnet/README.md):

```bash
make data-detrac   # tải UA-DETRAC
make train-custom  # train from scratch -> outputs/custom/customnet/
```

**Thí nghiệm nhóm** — mỗi người một thư mục có sẵn README + `run.sh`:

| Thành viên | Thí nghiệm | Thư mục |
|---|---|---|
| A | YOLOv8s vs YOLOv8n (độ lớn) | [`experiments/A_yolov8s/`](experiments/A_yolov8s/) |
| B | YOLO11s vs YOLOv8s (kiến trúc) | [`experiments/B_yolo11s/`](experiments/B_yolo11s/) |
| C | YOLOv8n from scratch (transfer learning) | [`experiments/C_scratch/`](experiments/C_scratch/) |

Hướng dẫn chung: [`experiments/README.md`](experiments/README.md).

## Cấu trúc

```text
yolov8/                # nhánh YOLOv8: eval, watch, save-run, tài liệu train
customnet/             # nhánh CNN tự train: model, train, predict, weights
experiments/           # khung làm việc A/B/C (README + run.sh + results/)
src/vehicle_detection/ # thư viện dùng chung: config, detector, CLI, Gradio
scripts/               # hạ tầng: split dataset, doctor, build notebook
docs/                  # setup, data, kiến trúc, kết quả, thuyết trình
notebooks/             # notebook báo cáo (.ipynb + .pdf)
data/ outputs/ logs/   # dữ liệu, kết quả, log (gitignore)
```

Bản đồ code chi tiết: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Lệnh thường dùng

```bash
make help        # danh sách lệnh
make app         # Gradio: ảnh + webcam + video
make video       # nhận dạng video
make track       # video + ByteTrack, đếm xe
make test        # unit test
```

## Tài liệu

| File | Nội dung |
|---|---|
| [`docs/SETUP.md`](docs/SETUP.md) | Cài đặt CPU/GPU, Windows, lỗi thường gặp |
| [`docs/DATA.md`](docs/DATA.md) | Dataset, 6 lớp, chia split, leakage |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Kết quả, cách đọc metric, tái lập |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Kiến trúc code, luồng dữ liệu |
| [`yolov8/TRAINING.md`](yolov8/TRAINING.md) | Siêu tham số, quy trình train YOLO |
| [`yolov8/WALKTHROUGH.md`](yolov8/WALKTHROUGH.md) | Xem tiến độ, hiểu loss/metric |
| [`yolov8/MODEL_CHOICE.md`](yolov8/MODEL_CHOICE.md) | Vì sao YOLOv8n, các phương án khác |
| [`docs/experiments/`](docs/experiments/) | Bằng chứng từng lần train (`make save-run`) |
| [`docs/NOI_DUNG_BAO_CAO_VA_SLIDE.md`](docs/NOI_DUNG_BAO_CAO_VA_SLIDE.md) | Nội dung chuẩn cho báo cáo DOCX + slide (số liệu thật) |
| [`docs/PRESENTATION.md`](docs/PRESENTATION.md) | ⚠️ Bản cũ — dàn ý slide + speaker notes (xem tài liệu mới ở trên) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Quy trình làm việc nhóm |

## Nguồn dữ liệu

- Roboflow Universe — [vehicle-detection-by9xs](https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs), CC BY 4.0
- UA-DETRAC qua Hugging Face — [thundarstrom/traffic-vehicle-detection](https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection)
- YOLOv8/YOLO11 — [Ultralytics](https://docs.ultralytics.com/)
