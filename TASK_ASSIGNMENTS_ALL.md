# Phân công nhiệm vụ đồ án: Nhận dạng phương tiện (4 thành viên)

## 1. Tổng quan dự án
- **Mục tiêu**: So sánh 4 hướng tiếp cận phát hiện phương tiện: CustomNet (from-scratch) + 3 thí nghiệm YOLO trên GPU.
- **Repo**: `/home/buikiet/Projects/do_an_vehicle_detection_full_customnet/do_an_vehicle_detection_full_customnet`
- **Dataset**: Roboflow `vehicle-detection-by9xs` (9.211 ảnh, 6 lớp: bus, car, microbus, motorbike, pickup-van, truck) + UA-DETRAC (4 lớp cho CustomNet).
- **Máy chủ**: User chạy CPU; 3 teammate có GPU (RTX 2050 4GB trở lên).
- **Kết thúc**: Sau khi train + eval + save-run xong → làm phẳng folder → nhập metrics vào `docs/RESULTS.md`.

---

## 2. Phân công chi tiết theo từng người

| STT | Thành viên | Roll | Thí nghiệm / Nhiệm vụ | Thư mục | File then | Lệnh chạy | Checklist xong |
|-----|-----------|------|----------------------|---------|-----------|-----------|----------------|
| **1** | **Bạn (Người dùng)** | YOLOv8n train (CPU) | Train YOLOv8n 40 epoch trên CPU (baseline), nhập metrics vào `docs/RESULTS.md` khi kết thúc | `yolov8/` / `outputs/vehicle_yolov8n/` | `Makefile`, `docs/RESULTS.md`, `outputs/vehicle_yolov8n/` | `make train-full` (chạy qua đêm trên CPU) | ✅ Train xong (epoch 40 xong)<br>✅ Kết quả test tập -> `docs/RESULTS.md`<br>✅ `make save-run NAME=vehicle_yolov8n`<br>✅ Commit `yolov8/` |
| **2** | **Nguyễn Quốc Huy** | CustomNet (CNN from-scratch) | Đã có kết quả test UA-DETRAC; đưa số liệu vào bảng so sánh 4 dòng | `customnet/` | `customnet/README.md`, `customnet/weights/CustomNet_UA-DETRAC_best.pt` | `make custom-demo`<br>`make train-custom` (nếu cần) | ✅ Kết test UA-DETRAC: F1=0.302, mAP@50=0.138<br>✅ Điền vào bảng 4 dòng cuối README chính<br>✅ Commit `customnet/` |
| **3** | **Nguyễn Hoàng Gia Hân** | YOLOv8s @640 (TN A) | Tăng độ lớn mô hình so với baseline YOLOv8n | `experiments/A_yolov8s/` | `README.md`, `run.sh`, `results/` | `bash experiments/A_yolov8s/run.sh` (hoặc `make exp-v8s BATCH_S=8`) | ✅ Train xong (không OOM)<br>✅ `make eval-report NAME=v8s_640`<br>✅ `make save-run NAME=v8s_640`<br>✅ Điền bảng kết quả vào README<br>✅ Commit `docs/experiments/A_yolov8s/` |
| **4** | **Nguyễn Hoàng Minh Quân** | YOLO11s @640 (TN B) | So sánh kiến trúc YOLO11s cùng cỡ với YOLOv8s | `experiments/B_yolo11s/` | `README.md`, `run.sh`, `results/` | `bash experiments/B_yolo11s/run.sh` (hoặc `make exp-yolo11s BATCH_S=8`) | ✅ Train xong<br>✅ `make eval-report NAME=yolo11s_640`<br>✅ `make save-run NAME=yolo11s_640`<br>✅ Điền bảng kết quả vào README<br>✅ Commit `docs/experiments/B_yolo11s/` |

---

## 3. Quy trình chung cho 3 thí nghiệm YOLO (A/B/C)

Mỗi teammate chạy trên máy GPU của mình theo luồng này (khuyến dùng `tmux` hoặc `nohup`):

### Bước 1: Chuẩn bị environment
```bash
# Clone repo, tạo venv CUDA
git clone <url> && cd do_an_vehicle_detection
cp .env.example .env        # điền ROBOFLOW_API_KEY của chính mình
make setup-gpu              # tạo .venv với torch CUDA cho GPU NVIDIA
make doctor                 # kiểm tra: nên in ra device: auto -> cuda:0
```

### Bước 2: Smoke test (xác nhận pipeline hoạt động)
```bash
make train-smoke            # 3 epoch trên subset (~2 phút CPU/gpu)
python yolov8/watch.py --name smoke --once
```

### Bước 3: Chạy thí nghiệm chính
```bash
# Cách nhanh (dùng run.sh có sẵn):
bash experiments/A_yolov8s/run.sh      # cho A
bash experiments/B_yolo11s/run.sh      # cho B
bash experiments/C_scratch/run.sh      # cho C

# Hoặc chạy tay (an toàn với nohup):
nohup make exp-v8s > logs/train_v8s_640.log 2>&1 &
make watch NAME=v8s_640                # theo dõi realtime ở terminal khác
```
*Lưu ý*: `BATCH_S=8` mặc định cho 4 GB VRAM; GPU ≥6 GB có thể `BATCH_S=16 bash experiments/A_yolov8s/run.sh`.

### Bước 4: Khi train xong — Đánh giá + Lưu bằng chứng
```bash
make eval-report NAME=v8s_640       # xuất CSV/JSON metric theo lớp -> outputs/eval/<NAME>/
make save-run    NAME=v8s_640       # lưu args, metric, biểu đồ, log sạch vào docs/experiments/<NAME>/
```

### Bước 5: Commit bằng chứng (QUAN TRỌNG)
- **CHÊN commit**: Chỉ `docs/experiments/<tên>/` và file innerhalb (README.md, run.sh)
- **KHÔN commit**: `data/`, `outputs/`, `.venv/`, `logs/` (đã có `.gitignore`)
- Lệnh an toàn:
  ```bash
  git status --short
  # Chỉ thấy changes trong docs/experiments/<tên> -> được commit
  git add docs/experiments/v8s_640
  git commit -m "exp-A: YOLOv8s @640, batch 8, mAP@50 = 0.312 (6 classes)"
  ```

---

## 4. Sơ đồ kết quả cuối cùng (sau khi xong 4 người)

Bảng 4 dòng sẽ nằm trong `README.md` chính tại repo root:

| Mô hình | Pretrained | F1 | mAP@50 | mAP@50-95 | Tham số | FPS |
|---------|-----------|---|--------|-----------|---------|-----|
| CustomNet | Không | 0,302 | 0,138 | 0,082 | 1,17M | 33,8 |
| YOLOv8n | COCO (train bởi bạn) | 0,368 | **0,308** | **0,214** | 3,14M | 23,7 |
| YOLOv8s | COCO (train bởi Gia Hân) | (sau A) | (sau A) | (sau A) | 11,2M | (sau A) |
| YOLO11s | COCO (train bởi Quân) | (sau B) | (sau B) | (sau B) | 9,4M | (sau B) |

*(NOTE: YOLOv8n baseline do bạn train trên CPU 40 epoch; YOLOv8s do Gia Hân; YOLO11s do Quân. Cột mAP@50 sau khi xong sẽ là số thực).* 

Kếtustom CustomNet so sánh với YOLO trên UA-DETRAC đã có (test 971 ảnh) — **không trộn vào bảng trên** (bộ dữ liệu khác: 6 lớp vs 4 lớp).

---

## 5. Danh sách file then đối mỗi người

| Người | File then cần commit (chỉ) |
|-------|---------------------------|
| Bạn (Người dùng) | `yolov8/` (weights, results.csv, log train)<br>`docs/RESULTS.md` (nập số liệu khi train xong)<br>`make save-run NAME=vehicle_yolov8n` |
| Nguyễn Quốc Huy | `customnet/README.md`<br>`customnet/weights/CustomNet_UA-DETRAC_best.pt`<br>`customnet/results/*.csv` |
| Nguyễn Hoàng Gia Hân | `experiments/A_yolov8s/README.md`<br>`experiments/A_yolov8s/run.sh`<br>`experiments/A_yolov8s/results/.gitkeep` |
| Nguyễn Hoàng Minh Quân | `experiments/B_yolo11s/README.md`<br>`experiments/B_yolo11s/run.sh`<br>`experiments/B_yolo11s/results/.gitkeep` |

---

## 6. Lệnh thường dùng chung (trong Makefile)

```bash
make help               # xem danh sách lệnh
make doctor           # kiểm tra environment + device (auto -> cuda:0 nếu có GPU)
make setup            # tạo venv CPU (cho user)
make setup-gpu        # tạo venv CUDA (cho teammate có GPU)
make data             # tải dataset Roboflow (cần API key)
make split            # chia train/val/test stratified
make train-smoke      # test pipeline nhanh
make exp-v8s          # cho A: YOLOv8s @640
make exp-yolo11s      # cho B: YOLO11s @640
make exp-scratch      # cho C: YOLOv8n from scratch
make custom-demo      # cho bạn: CustomNet demo
make eval-report      # đánh giá test -> outputs/eval/<NAME>/
make save-run         # lưu bằng chứng -> docs/experiments/<NAME>/
make watch            # theo dõi tiến độ (NAME=<tên>)
make demo             # thử YOLO trên ảnh mẫu (không cần dataset)
make custom-demo      # thử CustomNet trên ảnh mẫu
make clean            # xoá subset, outputs sinh ra (giữ weights)
```

---

## 7. Q&A & Communication

- **Câu hỏi về cấu trúc repo**: Xem `docs/ARCHITECTURE.md` hoặc hỏi group chat.
- **Câu hỏi về experiment**: Mỗi người tự điền kết quả vào README riêng của mình; sau cùng chung lại bảng trong README chính.
- **Tránh trùng lặp**: Mỗi người dùng `NAME` riêng trong `make watch NAME=<tên>`; không chạy `make train-full` song song trên 1 máy.
- **Khi nào xong**: Khi 4 người xong train + eval + save-run →commit docs/experiments/ → user nhập metrics vào `docs/RESULTS.md` → làm phẳng folder `/home/buikiet/Projects/do_an_vehicle_detection` → commit kết luận.

---
*File này sẽ được commit cùng repo sau khi restructure xong.*