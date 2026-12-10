# Cài đặt môi trường

Hướng dẫn cho thành viên mới clone repo về máy. Làm tuần tự, mỗi bước ~1 phút.

## 0. Yêu cầu

| Thành phần | Ghi chú |
|---|---|
| Python **3.11 – 3.12** | Khuyến nghị 3.12 (đã kiểm chứng). Bản Python mới hơn có thể chưa có wheel cho `torch`/`onnxruntime` |
| `git` | để clone |
| `uv` (khuyến nghị) hoặc `pip` | `uv` nhanh hơn nhiều, cài: `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| `ffmpeg` (tuỳ chọn) | chỉ cần cho `make video` / `make demo-input` |
| GPU NVIDIA (tuỳ chọn) | không bắt buộc, CPU vẫn train được |

Kiểm tra:

```bash
python3 --version    # phải là 3.11 hoặc 3.12
uv --version
```

## 1. Clone và cấu hình

```bash
git clone <repo-url>
cd <repo>

cp .env.example .env
```

Mở `.env`, điền `ROBOFLOW_API_KEY`. Lấy key tại <https://app.roboflow.com> → **Settings → API Keys → Private API Key**.

> Không có key vẫn chạy demo được bằng YOLOv8n COCO (`make demo`), chỉ không tải được dataset.

## 2. Cài thư viện

### Cách 1 — tự động (Linux/macOS)

```bash
make setup
```

Lệnh này làm 4 việc:

1. Tạo `.venv` bằng Python 3.12
2. Cài `torch` + `torchvision` bản **CPU**
3. Cài `requirements.txt` (ultralytics, gradio, roboflow, opencv…)
4. Cài package này ở chế độ editable (`pip install -e .`)

**Máy có GPU NVIDIA:** dùng `make setup-gpu` thay cho `make setup` — cài torch bản CUDA 12.6.
Sau đó `make doctor` phải hiện `device: auto -> cuda:0`. Nếu đã lỡ cài bản CPU, xóa `.venv`
rồi chạy lại `make setup-gpu`. Nếu index CUDA 12.6 không có wheel cho máy, thử `cu124` hoặc
`cu121` trong lệnh `pip install torch` ở mục Cách 2.

### Cách 2 — thủ công (dùng được trên Windows)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# torch bản CPU (Linux/macOS)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# torch bản CUDA 12.6 (nếu có GPU NVIDIA)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
pip install -e .
```

### Cài thêm công cụ phát triển (chạy test, dựng notebook)

```bash
pip install -r requirements-dev.txt
```

## 3. Kiểm tra

```bash
make doctor
```

Kết quả mong đợi (khi đã có dataset và weights):

```text
[OK  ] torch        2.15.0+cpu
[OK  ] ultralytics  8.4.231
...
  train:  7370 ảnh
  val  :   922 ảnh
  test :   919 ảnh
  Sẵn sàng chạy.
```

Nếu báo `THIẾU` ở dataset/weights thì vẫn chạy demo được, chỉ chưa train/eval được.

## 4. Chạy thử

```bash
make demo     # nhận dạng 1 ảnh mẫu, không cần dataset
make app      # mở giao diện web http://127.0.0.1:7860
```

## 5. Lấy dataset và train

```bash
make data      # tải dataset (cần ROBOFLOW_API_KEY)
make split     # chia train/val/test
make train-smoke
```

Tiếp theo: [`TRAINING.md`](TRAINING.md).

---

## Lỗi thường gặp

| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `make: No rule to make target 'setup'` | Đang đứng sai thư mục — phải ở thư mục gốc repo (nơi có `Makefile`) |
| `No module named cv2` | Chưa kích hoạt `.venv` hoặc chưa `pip install -r requirements.txt` |
| `No module named torch` | Tương tự; kiểm tra `which python` / `where python` |
| `Version number 1 is not found` | Dataset chỉ có version 3 → sửa `ROBOFLOW_VERSION=3` trong `.env` |
| `Could not load library c10.dll` (Windows) | Cài Microsoft Visual C++ Redistributable 2015–2022 |
| `unexpected keyword argument 'weights_only'` | PyTorch quá cũ → `pip install "torch>=2.1"` |
| `ensurepip is not available` (Linux) | `sudo apt install python3-venv` |
| pip không có wheel `torch` | Đang dùng Python 3.13+ → tạo lại venv với 3.12 |
| `CUDA out of memory` | Giảm `--batch` (16 → 8 → 4) |
| Train rất chậm | Bình thường trên CPU. Xem `yolov8/TRAINING.md` mục "Chạy trên CPU" |
| Không phát hiện box nào | Hạ `--conf` xuống 0.15; ảnh quá mờ/nhỏ cũng khó |
| `make video` lỗi ffmpeg | `sudo dnf install ffmpeg` / `sudo apt install ffmpeg` |

## Cấu trúc `.env`

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `ROBOFLOW_API_KEY` | (trống) | key để tải dataset |
| `ROBOFLOW_WORKSPACE` | `lynkeus03` | workspace Roboflow |
| `ROBOFLOW_DATASET` | `vehicle-detection-by9xs` | tên project |
| `ROBOFLOW_VERSION` | `3` | version dataset (bản này chỉ có v3) |
| `CONF_THRESHOLD` | `0.25` | ngưỡng tin cậy khi suy luận |
| `IOU_THRESHOLD` | `0.45` | ngưỡng IoU cho NMS |
| `IMG_SIZE` | `640` | kích thước ảnh đầu vào |
| `DEVICE` | (trống = tự chọn) | `cpu`, `cuda`, hoặc `0` (GPU id). Để trống: dùng GPU nếu có, không thì CPU |

> `.env` đã nằm trong `.gitignore` — **không commit key**.
