# Phân công nhiệm vụ đồ án: Nhận dạng phương tiện (4 thành viên)

## 1. Tổng quan dự án
- **Mục tiêu**: So sánh 4 hướng tiếp cận phát hiện phương tiện: YOLOv8n (train CPU) + CustomNet + YOLOv8s + YOLO11s.
- **Repo**: `/home/buikiet/Projects/do_an_vehicle_detection_full_customnet/do_an_vehicle_detection_full_customnet`
- **Dataset**: Roboflow `vehicle-detection-by9xs` (9.211 ảnh, 6 lớp: bus, car, microbus, motorbike, pickup-van, truck) + UA-DETRAC (4 lớp cho CustomNet).
- **Máy chủ**: User train YOLOv8n trên CPU; 3 teammate có GPU (RTX 2050 4GB trở lên).
- **Kết thúc**: Sau khi train + eval + save-run xong → làm phẳng folder → nhập metrics vào `docs/RESULTS.md`.

---

## 2. Phân công chi tiết

| STT | Thành viên | Thí nghiệm | Mục tiêu | Lệnh chạy | Checklist |
|-----|-----------|-----------|---------|-----------|-----------|
| **1** | **Bạn (Bùi Quyền Kiệt / xác nhận tên)** | YOLOv8n train (CPU) | Train YOLOv8n 40 epoch trên CPU (baseline), nạp metrics vào `docs/RESULTS.md` khi xong | `make train-full` (chạy qua đêm) | ✅ Train xong (epoch 40 xong)<br>✅ Kết quả test -> `docs/RESULTS.md`<br>✅ `make save-run NAME=vehicle_yolov8n`<br>✅ Commit `yolov8/` |
| **2** | **Nguyễn Quốc Huy** | CustomNet (CNN from-scratch) | Đã có kết quả test UA-DETRAC; đưa số liệu vào bảng so sánh 4 dòng | `make custom-demo`<br>`make train-custom` (nếu cần) | ✅ Kết test UA-DETRAC: F1=0.302, mAP@50=0.138<br>✅ Điền vào bảng 4 dòng cuối README chính<br>✅ Commit `customnet/` |
| **3** | **Nguyễn Hoàng Gia Hân** | YOLOv8s @640 (TN A) | Tăng độ lớn mô hình so với baseline YOLOv8n | `bash experiments/A_yolov8s/run.sh` (hoặc `make exp-v8s BATCH_S=8`) | ✅ Train xong (không OOM)<br>✅ `make eval-report NAME=v8s_640`<br>✅ `make save-run NAME=v8s_640`<br>✅ Điền bảng kết quả vào README<br>✅ Commit `docs/experiments/A_yolov8s/` |
| **4** | **Nguyễn Hoàng Minh Quân** | YOLO11s @640 (TN B) | So sánh kiến trúc YOLO11s cùng cỡ với YOLOv8s | `bash experiments/B_yolo11s/run.sh` (hoặc `make exp-yolo11s BATCH_S=8`) | ✅ Train xong<br>✅ `make eval-report NAME=yolo11s_640`<br>✅ `make save-run NAME=yolo11s_640`<br>✅ Điền bảng kết quả vào README<br>✅ Commit `docs/experiments/yolo11s_640/` |

---

## 3. Quy trình chung cho từng thí nghiệm (Gia Hân & Minh Quân)

Mỗi teammate chạy trên máy GPU của mình theo luồng này (khuyến dùng `tmux` hoặc `nohup`):

### Bước 1: Chuẩn bị environment
```bash
git clone <url> && cd do_an_vehicle_detection
cp .env.example .env        # điền ROBOFLOW_APIKEY của chính mình
make setup-gpu              # tạo .venv với torch CUDA
make doctor                 # kiểm tra: nên in ra device: auto -> cuda:0
```

### Bước 2: Smoke test
```bash
make train-smoke            # 3 epoch trên subset (~2 phút)
python yolov8/watch.py --name smoke --once
```

### Bước 3: Chạy thí nghiệm chính
```bash
# Cách nhanh (dùng run.sh):
bash experiments/A_yolov8s/run.sh      # cho Gia Hân (YOLOv8s)
bash experiments/B_yolo11s/run.sh      # cho Minh Quân (YOLO11s)

# Hoặc chạy tay (nohup an toàn):
nohup make exp-v8s > logs/train_v8s_640.log 2>&1 &
make watch NAME=v8s_640                # theo dõi realtime
```

*Lưu ý*: `BATCH_S=8` mặc định cho 4 GB VRAM; GPU ≥6 GB có thể `BATCH_S=16`.

### Bước 4: Khi train xong — Đánh giá + Lưu bằng chứng
```bash
make eval-report NAME=v8s_640       # metric theo lớp -> outputs/eval/<NAME>/
make save-run    NAME=v8s_640       # lưu bằng chứng -> docs/experiments/<NAME>/
```

### Bước 5: Commit bằng chứng (CHỌN CHIẾN)
- **CHÊN commit**: Chỉ `docs/experiments/<tên>/` và file innerhalb
- **KHÔN commit**: `data/`, `outputs/`, `.venv/`, `logs/` (đã có `.gitignore`)
- Lệnh an toàn:
  ```bash
  git status --short
  # Chỉ thấy changes trong docs/experiments/<tên> -> được commit
  git add docs/experiments/v8s_640
  git commit -m "exp-Gia Han: YOLOv8s @640, batch 8, mAP@50 = xxx"
  ```

---

## 4. Ghi chú quan trọng về VRAM & batch size

| GPU | Khuyến nghị batch size |
|-----|----------------------|
| 4 GB (RTX 2050/1650/GTX 1650) | `BATCH_S=8` (mặc định) |
| ≥ 6 GB | Thử `BATCH_S=16` |
| < 4 GB | Giảm `imgsz` hoặc dùng CPU (chậm) |

Mặc định `Makefile` đã thiết lập `BATCH_S=8` cho 4 GB VRAM.

---

## 5. Kết quả so sánh cuối cùng (sau khi xong 4 người)

Bảng 4 dòng sẽ nằm trong `README.md` chính:

| Mô hình | Pretrained | F1 | mAP@50 | mAP@50-95 | Tham số | FPS |
|---------|-----------|---|--------|-----------|---------|-----|
| CustomNet | Không | 0,302 | 0,138 | 0,082 | 1,17M | 33,8 |
| YOLOv8n | COCO (train bởi bạn) | 0,368 | **0,308** | **0,214** | 3,14M | 23,7 |
| YOLOv8s | COCO (train bởi Gia Hân) | 0,722 | **0.773** | 0.462 | 11,2M | (chưa đo) |
| YOLO11s | COCO (train bởi Quân) | 0,722 | **0,774** | 0,466 | 9,4M | 20,1 (inference, FP16) |

*(NOTE: YOLOv8n baseline do bạn (thành viên 1) train trên CPU 40 epoch; YOLOv8s do Gia Hân (RTX 2050); YOLO11s do Minh Quân (RTX 3050). TN A và TN B gần như hòa nhau (0,773/0,462 vs 0,774/0,466), YOLO11s nhẹ hơn. FPS YOLO11s đo trên RTX 3050, batch 1, imgsz 640: 6,0 FPS inference FP32, 20,1 FPS khi bật FP16; chưa so trực tiếp với FPS CustomNet đo trên UA-DETRAC.)*

Kết quả CustomNet so sánh với YOLO trên UA-DETRAC đã có (test 971 ảnh) — **không trộn vào bảng trên** (bộ dữ liệu khác: 6 lớp vs 4 lớp).

---

## 6. Cách mỗi người commit

1. Chỉ commit vào thư mục của chính mình:
   - **Bạn**: `yolov8/`, `docs/RESULTS.md` (nập số liệu), `make save-run NAME=vehicle_yolov8n`
   - **Huy**: `customnet/` (README, weights, results)
   - **Gia Hân**: `docs/experiments/A_yolov8s/`
   - **Quân**: `docs/experiments/B_yolo11s/`
2. **KHÔN commit**: `data/`, `outputs/` (weights train ra), `.venv/`, `logs/` (đã có `.gitignore`)
3. Lệnh an toàn:
   ```bash
   git status --short
   # Chỉ thấy changes trong mục của chính mình -> được commit
   git add <mục-của-bạn>
   git commit -m "mô tả ngắn gọn kết quả"
   ```

---

## 7. Lệnh thường dùng (tóm tắt)

```bash
make help               # xem danh sách lệnh
make doctor           # kiểm tra environment + device (auto -> cuda:0 nếu có GPU)
make setup            # tạo venv CPU (cho user)
make setup-gpu        # tạo venv CUDA (cho teammate có GPU)
make data             # tải dataset Roboflow (cần API key)
make split            # chia train/val/test stratified
make train-smoke      # test pipeline nhanh
make train-full       # train YOLOv8n 40 epoch trên CPU (bạn)
make exp-v8s          # cho Gia Hân: YOLOv8s @640
make exp-yolo11s      # cho Quân: YOLO11s @640
make custom-demo      # cho bạn: CustomNet demo
make eval-report      # đánh giá test -> outputs/eval/<NAME>/
make save-run         # lưu bằng chứng -> docs/experiments/<NAME>/
make watch            # theo dõi tiến độ (NAME=<tên>)
make demo             # thử YOLO trên ảnh mẫu (không cần dataset)
make clean            # xoá subset, outputs sinh ra (giữ weights)
```