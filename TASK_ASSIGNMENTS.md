# Nhiệm vụ phân công cho 4 thành viên nhóm

## Tổng quan
- **Người dùng (Bạn)**: Nhánh CustomNet (CNN tự viết from scratch) — kết quả đã có trên UA-DETRAC.
- **3 người bạn khác**: Mỗi người một thí nghiệm YOLO trên GPU (RTX 2050 4GB trở lên), cùng dataset Roboflow 6 lớp.

---

## Phân công chi tiết

| STT | Thành viên | Thí nghiệm | Thư mục | Mục tiêu | Lệnh chạy | Checklist |
|-----|-----------|-----------|---------|---------|-----------|-----------|
| 1 | **A** | YOLOv8s @640 (to hơn baseline n) | `experiments/A_yolov8s/` | Đo lường tăng mAP có đáng giá tiền/VRAM không? | `bash experiments/A_yolov8s/run.sh` (hoặc `make exp-v8s BATCH_S=8`) | ✅ Train xong<br>✅ `make eval-report NAME=v8s_640`<br>✅ `make save-run NAME=v8s_640`<br>✅ Điền bảng kết quả vào README<br>✅ Commit `docs/experiments/A_yolov8s/` |
| 2 | **B** | YOLO11s @640 (cùng cỡ s, thế hệ mới) | `experiments/B_yolo11s/` | So sánh YOLO11s vs YOLOv8s ở cùng độ lớn | `bash experiments/B_yolo11s/run.sh` (hoặc `make exp-yolo11s BATCH_S=8`) | ✅ Train xong<br>✅ `make eval-report NAME=yolo11s_640`<br>✅ `make save-run NAME=yolo11s_640`<br>✅ Điền bảng kết quả vào README<br>✅ Commit `docs/experiments/B_yolo11s/` |
| 3 | **C** | YOLOv8n from scratch (không pretrained) | `experiments/C_scratch/` | Đo giá trị transfer learning: loss khi train từ đầu | `bash experiments/C_scratch/run.sh` (hoặc `make exp-scratch`) | ✅ Train xong (ghi epoch early-stop)<br>✅ `make eval-report NAME=v8n_scratch`<br>✅ `make save-run NAME=v8n_scratch`<br>✅ Điền bảng kết quả vào README<br>✅ Commit `docs/experiments/C_scratch/` |
| 4 | **Bạn** | CustomNet (CNN tự train) | `customnet/` | Đề xuất so sánh tham số & metric với YOLO experiments | `make custom-demo`<br>`make train-custom` (nếu cần) | ✅ Kết quả test UA-DETRAC đã có (mAP@50 0.138)<br>✅ Đưa vào bảng so sánh 4 dòng cuối cùng<br>✅ Commit `customnet/` |

---

## Quy trình chung cho từng thí nghiệm YOLO (A/B/C)

Mỗi người chạy theo luồng sau (khuyến nghị dùng `tmux` hoặc `nohup` để không mất tiến độ khi đóng terminal):

### 1. Smoke test (xác nhận CUDA hoạt động)
```bash
make setup-gpu          # nếu chưa có .venv CUDA
make train-smoke        # 3 epoch / subset, kiểm tra pipeline
python yolov8/watch.py --name smoke --once
```

### 2. Chạy thí nghiệm chính
```bash
# Cách nhanh: dùng run.sh có sẵn
bash experiments/A_yolov8s/run.sh   # hoặc B_yolo11s, C_scratch

# Cách tay (nohup an toàn):
nohup make exp-v8s > logs/train_v8s_640.log 2>&1 &
make watch NAME=v8s_640              # theo dõi realtime ở terminal khác
```

### 3. Khi train xong: đánh giá + lưu bằng chứng
```bash
make eval-report NAME=v8s_640       # xuất CSV/JSON metric theo lớp -> outputs/eval/<NAME>/
make save-run    NAME=v8s_640       # lưu args, metric, biểu đồ, log sạch vào docs/experiments/<NAME>/
```

### 4. Commit bằng chứng (KHÔNG commit outputs/, data/, .venv/)
```bash
git add docs/experiments/v8s_640
git commit -m "docs: kết quả thí nghiệm A (YOLOv8s)"
# hoặc: git commit -m "exp-A: YOLOv8s @640, batch 8, mAP@50 = xxx"
```

---

## Ghi chú quan trọng về VRAM & batch size

| GPU | Khuyến nghị batch size |
|-----|----------------------|
| 4 GB (RTX 2050/1650/GTX 1650) | `BATCH_S=8` (mặc định) |
| ≥ 6 GB | Thử `BATCH_S=16` |
| < 4 GB | Giảm `imgsz` hoặc dùng CPU (chậm) |

Mặc định `Makefile` đã thiết lập `BATCH_S=8` cho 4 GB VRAM.

---

## Kết quả so sánh cuối cùng (sau khi xong 4 người)

Bảng 4 dòng sẽ nằm trong `README.md` chính:

| Mô hình | Pretrained | F1 | mAP@50 | mAP@50-95 | Tham số | FPS |
|---------|-----------|---|--------|-----------|---------|-----|
| CustomNet | Không | 0,302 | 0,138 | 0,082 | 1,17M | 33,8 |
| YOLOv8n | COCO | 0,368 | **0,308** | **0,214** | 3,14M | 23,7 |
| YOLOv8s | COCO |  |  |  | 11,2M | |
| YOLO11s | COCO |  |  |  | 9,4M | |

*(Cột YOLOv8s và YOLO11s sẽ điền sau khi experiment xong)*

---

## Cách mỗi người commit

1. Chỉ commit vào `docs/experiments/<tên-thí-nghiệm>/` (và file README/run.sh trong experiments/)
2. **KHÔNG commit**: `data/`, `outputs/`, `.venv/`, `logs/` (đã có `.gitignore`)
3. Lệnh an toàn:
   ```bash
   git status --short
   # Chỉ thấy changes trong docs/experiments/<tên> -> được commit
   git add docs/experiments/<tên>
   git commit -m "exp-<A/B/C>: kết quả thí nghiệm YOLO @640"
   ```