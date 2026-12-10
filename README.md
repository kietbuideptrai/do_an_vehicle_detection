# Nhận dạng phương tiện — Đồ án cuối kỳ môn Máy học

Phát hiện và phân loại phương tiện giao thông trong ảnh/video, gồm **hai hướng tiếp cận** để so sánh:

| Hướng | Mô hình | Dataset | Đặc điểm |
|---|---|---|---|
| **Transfer learning** | YOLOv8n (pretrained COCO) | Roboflow `vehicle-detection-by9xs` — 9.211 ảnh, 6 lớp | Kết quả cao, train nhanh, dùng trong demo |
| **Từ đầu (from scratch)** | CustomNet — CNN anchor-free tự viết bằng PyTorch | UA-DETRAC — 4 lớp | Không pretrained, 1,17M tham số, để so sánh |

Kèm theo: CLI (`detect`, `video`, `track`), giao diện Gradio, notebook báo cáo và bộ script tái lập thực nghiệm.

---

## Kết quả

**CustomNet vs YOLO trên UA-DETRAC** (test set 971 ảnh, GPU RTX 3050 Ti):

| Mô hình | Pretrained | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Tham số | FPS |
|---|---|---|---|---|---|---|---|---|
| CustomNet (from scratch) | Không | 0.301 | 0.302 | 0.302 | 0.138 | 0.082 | **1.17M** | **33.8** |
| YOLOv8n | COCO | 0.442 | 0.316 | 0.368 | **0.308** | **0.214** | 3.14M | 23.7 |
| YOLO11n | COCO | **0.463** | 0.278 | 0.347 | 0.292 | 0.202 | 2.61M | 18.9 |

**YOLOv8n trên dataset Roboflow (6 lớp)** — kết quả đầy đủ đang được train, xem [`docs/RESULTS.md`](docs/RESULTS.md).
Kết quả smoke test (3 epoch, 300 ảnh) đạt **mAP@50 = 0.399** trên val, cho thấy transfer learning từ COCO hoạt động tốt.

---

## Cài đặt nhanh

Yêu cầu: **Python 3.11–3.12** (khuyến nghị 3.12), `uv` (hoặc `pip`), `git`.

```bash
git clone <repo-url> && cd <repo>
cp .env.example .env          # điền ROBOFLOW_API_KEY nếu muốn tải dataset
make setup                    # tạo .venv + cài torch CPU + thư viện
# hoặc: make setup-gpu        # máy có GPU NVIDIA → cài torch CUDA
make doctor                   # kiểm tra môi trường
make demo                     # chạy thử trên ảnh mẫu, không cần dataset
```

Không dùng được `make` (Windows)? Xem [`docs/SETUP.md`](docs/SETUP.md) — có lệnh tương đương cho PowerShell.

---

## Huấn luyện

```bash
make data      # tải dataset từ Roboflow (cần API key)
make split     # chia train/val/test 80/10/10 (stratified)
make train-smoke   # 3 epoch trên 300 ảnh — kiểm tra pipeline (~2 phút CPU)
make train-full    # 40 epoch trên 7.370 ảnh — kết quả dùng cho báo cáo (~9h CPU)
make eval-report   # đánh giá test + xuất metric từng lớp ra CSV/JSON
```

Giải thích từng siêu tham số, cách đọc kết quả và các thí nghiệm nên thử:
[`docs/TRAINING.md`](docs/TRAINING.md).

---

## ⚠️ Lưu ý về dataset Roboflow

Bản export **v3** thực tế có **6 lớp**, không phải 5 như mô tả trên trang Universe:

```
0: bus   1: car   2: microbus   3: motorbike   4: pickup-van   5: truck
```

Thứ tự này do Roboflow sinh ra theo alphabet, **không phải** `car` đầu tiên. Nếu khai báo sai thứ tự, mọi nhãn sẽ bị lệch. Code trong repo đã khớp đúng thứ tự này (`src/vehicle_detection/config.py`) và có test kiểm tra.

Ngoài ra dataset không chia sẵn `valid/`/`test/` — toàn bộ 9.211 ảnh nằm trong `train/`. Vì vậy repo có `scripts/split_dataset.py` để chia lại.

Chi tiết: [`docs/DATA.md`](docs/DATA.md).

---

## Cấu trúc thư mục

```text
.
├── assets/                    # ảnh/video mẫu (tự tải, gitignore)
├── configs/data.yaml          # template data.yaml (6 lớp)
├── data/                      # dataset tải về (gitignore)
├── docs/                      # tài liệu: setup, data, training, kiến trúc, kết quả
├── notebooks/                 # notebook báo cáo (.ipynb + .pdf)
├── outputs/                   # weights, biểu đồ, ảnh/video kết quả (gitignore)
├── scripts/                   # tải dataset, chia split, CustomNet, build notebook
├── src/vehicle_detection/     # package chính (config, detector, cli, app)
├── tests/                     # unit test (pytest)
├── customnet_ua_detrac/       # gói suy luận CustomNet (weights + predict.py)
├── .github/workflows/         # CI: chạy pytest trên mỗi push
├── Makefile                   # lệnh tắt: make help
└── pyproject.toml
```

Bản đồ code chi tiết: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Lệnh thường dùng

```bash
make help        # danh sách tất cả lệnh
make watch       # theo dõi tiến độ train realtime
make app         # giao diện Gradio: ảnh + webcam + video
make video       # nhận dạng video
make track       # video + ByteTrack, đếm xe không trùng
make test        # chạy unit test
make save-run    # lưu bằng chứng train vào docs/experiments/
```

---

## Tài liệu

| File | Nội dung |
|---|---|
| [`docs/SETUP.md`](docs/SETUP.md) | Cài đặt chi tiết, CPU/GPU, Windows, lỗi thường gặp |
| [`docs/DATA.md`](docs/DATA.md) | Dataset, 6 lớp, cách chia split, cảnh báo leakage |
| [`docs/TRAINING.md`](docs/TRAINING.md) | Quy trình train, siêu tham số, thí nghiệm gợi ý |
| [`docs/TRAINING_WALKTHROUGH.md`](docs/TRAINING_WALKTHROUGH.md) | Xem tiến độ realtime, giải thích loss/metric và cách đọc kết quả |
| [`docs/TEAM_EXPERIMENTS.md`](docs/TEAM_EXPERIMENTS.md) | Chia việc: 3 thí nghiệm trên GPU (YOLOv8s, YOLO11s, from scratch) kèm lệnh và cách ghi kết quả |
| [`docs/MODEL_CHOICE.md`](docs/MODEL_CHOICE.md) | YOLOv8n có phải CNN? Vì sao chọn nó và các cách khác đã cân nhắc |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Kiến trúc code, luồng dữ liệu, chỗ cần sửa |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Kết quả, cách đọc metric, cách tái lập |
| [`docs/experiments/`](docs/experiments/) | Bằng chứng từng lần train (siêu tham số, log, metric) — sinh bởi `make save-run` |
| [`docs/CNN_FROM_SCRATCH_PLAN.md`](docs/CNN_FROM_SCRATCH_PLAN.md) | Kế hoạch chia việc nhóm cho CustomNet |
| [`docs/PRESENTATION.md`](docs/PRESENTATION.md) | Dàn ý slide thuyết trình + speaker notes |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Quy trình làm việc nhóm trên GitHub |

---

## Nguồn dữ liệu

- Roboflow Universe — [vehicle-detection-by9xs](https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs), license CC BY 4.0
- UA-DETRAC qua Hugging Face — [thundarstrom/traffic-vehicle-detection](https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection)
- YOLOv8/YOLO11 — [Ultralytics](https://docs.ultralytics.com/)
