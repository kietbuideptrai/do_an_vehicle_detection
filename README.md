# CustomNet — gói chạy thử mô hình tự huấn luyện (UA-DETRAC)

Gói này chứa **mô hình CustomNet do đồ án tự thiết kế và huấn luyện từ đầu** trên
UA-DETRAC (4 lớp `car`, `bus`, `truck`, `van`), kèm code suy luận, ảnh mẫu và
hướng dẫn chạy. **Không dùng YOLO, không nạp trọng số pretrained.**

> [!IMPORTANT]
> Gói này **không dùng `make`/`Makefile`, không cần `src/`, không cần dataset**.
> Nếu bạn thấy hướng dẫn `make setup` ở đâu đó thì đó là repo Roboflow gốc khác,
> không liên quan đến gói này. Chỉ cần làm đúng các bước bên dưới.

## 1. Trong gói có gì

| File / thư mục | Mô tả |
|---|---|
| `CustomNet_UA-DETRAC_best.pt` | Trọng số CustomNet (epoch 31, 1.174.888 tham số) |
| `custom_net.py` | Kiến trúc mạng + decode + vẽ box (chỉ phần suy luận) |
| `predict.py` | Chạy dự đoán trên 1 ảnh hoặc cả thư mục |
| `check_model.py` | Tự kiểm tra môi trường + nạp thử mô hình |
| `requirements.txt` | Thư viện cần cài (torch, torchvision, opencv, numpy) |
| `run_demo.sh` / `run_demo.bat` | Script cài + chạy tự động (Linux/macOS hoặc Windows) |
| `samples/` | 3 ảnh mẫu lấy từ tập test UA-DETRAC |
| `results/` | Số liệu đánh giá test của mô hình (`summary.json`, CSV) |

## 2. Yêu cầu

- Python **3.10 – 3.12** (đã test với 3.12).
- Không bắt buộc GPU: chạy CPU được (chậm hơn, ~0,4 giây/ảnh trên laptop).
- Windows / Linux / macOS đều được.

## 3. Chạy nhanh (khuyến nghị)

### Linux / macOS

```bash
cd CustomNet_self_trained_package
bash run_demo.sh
```

### Windows (PowerShell hoặc CMD)

```bat
cd CustomNet_self_trained_package
run_demo.bat
```

Script sẽ tự tạo `.venv`, cài thư viện, kiểm tra mô hình và dự đoán 3 ảnh mẫu.
Lần đầu cài `torch` có thể mất vài phút.

## 4. Chạy thủ công (nếu không dùng script)

### Linux / macOS

```bash
cd CustomNet_self_trained_package
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python check_model.py                 # kiểm tra
python predict.py --source samples    # dự đoán ảnh mẫu
```

### Windows

```bat
cd CustomNet_self_trained_package
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python check_model.py
python predict.py --source samples
```

Kết quả (ảnh đã vẽ box) nằm trong `outputs/`, ví dụ `outputs/sample_01_pred.jpg`.

## 5. Kết quả mong đợi

`python check_model.py` in ra thông tin kiểu:

```text
Python : 3.12.10
PyTorch: 2.14.1
CUDA   : False

--- Checkpoint ---
classes    : ['car', 'bus', 'truck', 'van']
epoch      : 31
width      : [32, 64, 128, 192]
tham số    : 1,174,888
val mAP@50 : 0.9488
output     : (1, 8, 80, 80) (C+4, H, W)
```

`python predict.py --source samples` (CPU) cho kết quả tương tự:

```text
Thiết bị: cpu | ảnh: 3 | classes: ['car', 'bus', 'truck', 'van']
[1/3] sample_01.jpg | 6 box | 349 ms | car=6
[2/3] sample_02.jpg | 14 box | 462 ms | car=13, van=1
[3/3] sample_03.jpg | 17 box | 351 ms | car=17
----------------------------------------------------------------------
Tổng box theo lớp: {'car': 36, 'bus': 0, 'truck': 0, 'van': 1}
Thời gian TB: 387 ms/ảnh (2.6 FPS)
Ảnh kết quả: .../outputs
```

> Số box có thể lệch nhẹ giữa CPU/GPU do sai số số thực, nhưng cùng một mô hình.

## 6. Các tham số của `predict.py`

```text
--source   Ảnh hoặc thư mục ảnh (bắt buộc)
--weights  File .pt (mặc định CustomNet_UA-DETRAC_best.pt cùng thư mục)
--out      Thư mục lưu ảnh kết quả (mặc định ./outputs)
--conf     Ngưỡng tin cậy, mặc định 0.25 (giảm xuống 0.15 nếu muốn nhiều box hơn)
--nms      Ngưỡng IoU cho NMS, mặc định 0.5
--device   auto | cpu | cuda (mặc định auto)
--save-txt Ghi thêm nhãn YOLO .txt
--no-save  Không ghi ảnh kết quả
```

Ví dụ:

```bash
python predict.py --source anh_cua_ban.jpg --conf 0.15
python predict.py --source /duong/dan/thu_muc_anh --out ket_qua --device cpu
```

## 7. Thông tin mô hình

- Kiến trúc: CNN anchor-free một mức đặc trưng (stride 8), backbone 3 stage
  (32/64/128 kênh) + neck 192 kênh + head dự đoán heatmap + width/height + offset.
- Huấn luyện: 40 epoch, 640×640, batch 8, AdamW lr 2e-3, cosine, AMP.
- Không pretrained, không dùng YOLO/ultralytics.
- Kết quả **test** (971 ảnh, 100 sequence):

| Chỉ số | Giá trị |
|---|---|
| mAP@50 | 0.1383 |
| mAP@50-95 | 0.0816 |
| Precision | 0.3011 |
| Recall | 0.3025 |
| F1 | 0.3018 |

AP@50 theo lớp: `car` 0.311, `truck` 0.133, `van` 0.103, `bus` 0.006.

Lưu ý: `val mAP@50 = 0.9488` trong checkpoint bị thổi phồng vì val dùng chung
sequence video với train; **chỉ số test ở trên mới là kết quả thật**.

## 8. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `No module named cv2` | Chưa kích hoạt venv hoặc chưa cài requirements: `pip install -r requirements.txt` |
| `No module named torch` | Tương tự; kiểm tra đang dùng đúng Python (`which python` / `where python`) |
| `Could not load library ... c10.dll` (Windows) | Cài Microsoft Visual C++ Redistributable 2015–2022 |
| `unexpected keyword argument 'weights_only'` | PyTorch quá cũ: `pip install "torch>=2.1"` |
| `make: No rule to make target 'setup'` | **Bỏ qua** — gói này không dùng make. Chạy `bash run_demo.sh` hoặc các lệnh ở mục 4 |
| `ensurepip is not available` (Linux) | Cài gói venv: `sudo apt install python3-venv` (Ubuntu/Debian) |
| pip báo không có wheel `torch` cho Python 3.13/3.14 | Dùng Python 3.12 (khuyến nghị) rồi tạo lại `.venv` |
| Không phát hiện box nào | Hạ `--conf` xuống 0.15; ảnh quá nhỏ/mờ cũng khó |
| Chậm trên CPU | Bình thường (~0,4 s/ảnh). Cài torch bản CUDA nếu có GPU |
| Ảnh tiếng Việt/Unicode không đọc được | Đã xử lý sẵn bằng `np.fromfile` + `cv2.imdecode` |

### Cài PyTorch có GPU (tuỳ chọn)

```bash
# Linux/Windows, CUDA 12.1 (kiểm tra driver trước)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Sau đó `python predict.py --source samples --device cuda`.

## 9. Nguồn dữ liệu

- UA-DETRAC, định dạng qua Hugging Face:
  `thundarstrom/traffic-vehicle-detection`
- Ảnh mẫu trong `samples/` trích từ tập test của đồ án.
