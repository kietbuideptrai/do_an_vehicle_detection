# Quy trình làm việc nhóm

Repo dùng cho cả nhóm cùng train và cùng viết báo cáo. Mục tiêu: mỗi người làm được độc lập trên máy mình, không giẫm lên nhau.

## 1. Chuẩn bị lần đầu

```bash
git clone <repo-url>
cd <repo>
cp .env.example .env      # điền ROBOFLOW_API_KEY (mỗi người dùng key riêng)
make setup          # hoặc make setup-gpu nếu có GPU NVIDIA
make doctor
```

Nếu chưa có key, vẫn chạy được `make demo` để làm quen.

## 2. Quy tắc bất di bất dịch

**Không commit:**

| Thứ | Lý do |
|---|---|
| `data/` | 614 MB, tải lại bằng `make data` |
| `outputs/` | weights + kết quả sinh ra, mỗi máy khác nhau |
| `.venv/` | phụ thuộc máy, mỗi người tự tạo |
| `.env` | **chứa API key** |
| `*.pt`, `*.onnx` | weights (trừ `customnet/weights/*.pt`) |
| `logs/` | log train |

`.gitignore` đã chặn sẵn. Kiểm tra trước khi commit:

```bash
git status --short
```

Nếu thấy `data/`, `outputs/`, `.venv/` trong danh sách → **dừng lại**, đừng commit.

## 3. Nhánh

Không push trực tiếp lên `main`.

```bash
git checkout main
git pull
git checkout -b feat/ten-viec
```

Đặt tên nhánh:

| Tiền tố | Dùng cho | Ví dụ |
|---|---|---|
| `feat/` | tính năng mới | `feat/gradio-tracking` |
| `fix/` | sửa lỗi | `fix/split-leakage` |
| `exp/` | thí nghiệm, không merge vội | `exp/yolov8s-512` |
| `docs/` | tài liệu | `docs/training-guide` |

## 4. Commit

Viết theo dạng `loại: mô tả ngắn ở thể mệnh lệnh`.

```text
feat: thêm tuỳ chọn --track cho lệnh video
fix: sửa thứ tự lớp theo data.yaml v3
docs: bổ sung hướng dẫn chạy trên CPU
exp: kết quả YOLOv8s imgsz 512
```

Quy tắc:

- Mỗi commit một việc, không gộp "sửa 5 thứ" vào một commit
- Commit message nói **vì sao**, code đã nói **cái gì**
- Chạy `make test` trước khi commit

## 5. Pull request

```bash
git push -u origin feat/ten-viec
```

Mở PR trên GitHub, phần mô tả ghi:

1. Việc gì đã làm
2. Cách kiểm chứng (lệnh đã chạy, kết quả)
3. Ảnh chụp nếu có thay đổi giao diện/kết quả

Checklist trước khi nhờ review:

- [ ] `make test` xanh
- [ ] `make doctor` không báo THIẾU bất thường
- [ ] Không có file dữ liệu/weights/`.env` trong diff
- [ ] Nếu đổi hành vi → đã cập nhật tài liệu tương ứng trong `docs/`

## 6. Thí nghiệm và kết quả

Mỗi lần train, đặt tên riêng:

```bash
python -m vehicle_detection.cli train --data ... --name v8n_img512_b8
```

Ghi kết quả vào `docs/RESULTS.md` (bảng có sẵn). **Không** commit thư mục `outputs/` — dùng:

```bash
make save-run      # -> docs/experiments/<tên lần train>/
```

Lệnh này chép ra bản nhỏ, commit được: `args.yaml`, `results.csv`, biểu đồ, log đã lọc, metric test,
và `run.json` (commit hash, phiên bản thư viện, checksum weights, epoch tốt nhất). Nhờ đó người khác
kiểm chứng được số liệu mà không cần tải weights 6 MB. Thư mục `docs/experiments/` **nên commit**.

Để tái lập một thí nghiệm cũ, commit hash đã có sẵn trong `docs/experiments/<tên>/run.json`:

```bash
git rev-parse --short HEAD
```

## 7. Giữ nhánh đồng bộ

```bash
git fetch origin
git rebase origin/main      # hoặc: git merge origin/main
```

Nếu conflict ở `notebooks/*.ipynb` (rất dễ xảy ra): **không sửa tay file .ipynb**. Notebook được sinh từ script:

```bash
make notebook-custom
```

Sửa logic trong `customnet/custom_detector.py` rồi sinh lại.

## 8. Chia việc gợi ý

| Mảng | File phụ trách |
|---|---|
| Dataset & split | `scripts/split_dataset.py`, `docs/DATA.md` |
| Train & tinh chỉnh | `src/vehicle_detection/cli.py`, `yolov8/` |
| CustomNet | `customnet/custom_detector.py`, `customnet/` |
| Demo & app | `src/vehicle_detection/detector.py`, `src/vehicle_detection/app.py` |
| Báo cáo | `notebooks/`, `docs/RESULTS.md` |

Chia thí nghiệm cụ thể: [`experiments/README.md`](experiments/README.md).
