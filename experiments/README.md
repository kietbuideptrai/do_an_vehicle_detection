# Chia việc thí nghiệm cho nhóm 4 người (máy có GPU)

- **Bạn**: nhánh **CustomNet** (CNN tự viết, train from scratch) — đã có kết quả trên UA-DETRAC.
- **3 người còn lại**: mỗi người một thí nghiệm **YOLO trên GPU** (RTX 2050 4 GB trở lên),
  cùng dataset, ghép thành bảng so sánh 4 dòng.

Baseline để so sánh (bạn đang chạy trên CPU):

```text
YOLOv8n (pretrained COCO) · imgsz 640 · batch 16 · 40 epoch · patience 15 · seed 0
→ outputs/vehicle_yolov8n/
```

## 1. Phân công

| Người | Mã | Thay đổi duy nhất so với baseline | Lệnh | VRAM | Thời gian GPU* |
|---|---|---|---|---|---|
| **A** | `exp-v8s` | YOLOv8n → **YOLOv8s** | `make exp-v8s` | 4 GB+ (batch 8) | ~2–3 giờ |
| **B** | `exp-yolo11s` | YOLOv8s → **YOLO11s** (cùng cỡ) | `make exp-yolo11s` | 4 GB+ (batch 8) | ~1,5–2,5 giờ |
| **C** | `exp-scratch` | pretrained COCO → **train từ đầu** | `make exp-scratch` | 4 GB+ (batch 16) | ~45–75 phút |

\* Ước tính trên RTX 2050 4 GB, `imgsz=640`, AMP. Máy mạnh hơn thì nhanh hơn; **luôn lấy số thật**
từ cột `time` trong `results.csv`.

Ba thí nghiệm tạo thành một thiết kế so sánh có kiểm soát:

| So sánh | Cặp | Kết luận rút ra |
|---|---|---|
| **Độ lớn mô hình** | YOLOv8n vs YOLOv8s | Thêm tham số có đáng không? |
| **Thế hệ kiến trúc** | YOLOv8s vs YOLO11s | Bản mới hơn có tốt hơn ở cùng cỡ? |
| **Transfer learning** | YOLOv8n vs YOLOv8n-scratch | Pretrained COCO đáng giá bao nhiêu mAP? |

Không chọn YOLOv8m: 25,9M tham số / 78,9 GFLOPs, batch 8 đã sát 4 GB VRAM và chậm gấp ~3 lần
YOLOv8s — không kịp tiến độ đồ án.

## Khung làm việc của từng người

| Người | Thư mục | Nội dung có sẵn |
|---|---|---|
| A | [`A_yolov8s/`](A_yolov8s/) | README (mục tiêu, bảng kết quả trống, checklist) + `run.sh` |
| B | [`B_yolo11s/`](B_yolo11s/) | như trên, cho YOLO11s |
| C | [`C_scratch/`](C_scratch/) | như trên, cho from-scratch |

Mỗi người chỉ cần: mở README trong thư mục của mình → chạy `run.sh` → điền bảng → commit.
Kết quả thô (args, metric, biểu đồ) do `make save-run` tự lưu vào `docs/experiments/<tên>/`.

## 2. Cài đặt trên máy GPU

```bash
git clone <repo-url> && cd do_an_vehicle_detection
cp .env.example .env        # điền ROBOFLOW_API_KEY

make setup-gpu              # torch bản CUDA (KHÁC make setup của bản CPU)
make doctor                 # phải thấy: device: auto -> cuda:0
nvidia-smi                  # kiểm tra VRAM còn trống
```

> Nếu lỡ chạy `make setup` (bản CPU) trước: `rm -rf .venv` rồi chạy `make setup-gpu`.
> Máy không có GPU vẫn dùng `make setup` như cũ.

Lấy dữ liệu (mỗi máy cần bản riêng, ~2 GB):

```bash
make data && make split     # hoặc copy thư mục data/ từ máy bạn sang
```

## 3. Quy trình chung

```bash
# 1. Smoke test trên GPU: xác nhận pipeline + CUDA hoạt động
make train-smoke
python yolov8/watch.py --name smoke --once

# 2. Chạy thí nghiệm được giao (cách nhanh nhất: dùng run.sh có sẵn)
bash experiments/A_yolov8s/run.sh

# hoặc chạy tay:
nohup make exp-v8s > logs/train_v8s_640.log 2>&1 &
make watch NAME=v8s_640

# 3. Khi train xong: đánh giá test + lưu bằng chứng
make eval-report NAME=v8s_640
make save-run    NAME=v8s_640

# 4. Commit bằng chứng (KHÔNG commit outputs/)
git add docs/experiments/v8s_640
git commit -m "docs: kết quả thí nghiệm A (YOLOv8s)"
```

Tên lần train và log tương ứng:

| Người | `NAME` | Log |
|---|---|---|
| A | `v8s_640` | `logs/train_v8s_640.log` |
| B | `yolo11s_640` | `logs/train_yolo11s_640.log` |
| C | `v8n_scratch` | `logs/train_v8n_scratch.log` |

### Chọn batch theo VRAM

`make exp-v8s` / `make exp-yolo11s` mặc định `BATCH_S=8` — an toàn cho GPU 4 GB.

```bash
nvidia-smi                                  # 4 GB  → giữ batch 8
make exp-v8s BATCH_S=16                     # ≥6 GB → batch 16
```

Nếu gặp `CUDA out of memory`: giảm `BATCH_S=4`. **Ghi lại batch thực tế** vào báo cáo.
Baseline của bạn chạy batch 16 trên CPU, nên khi so mAP với các bản `s` (batch 8) nhớ ghi
đây là hạn chế nhỏ — chênh lệch mAP do batch thường dưới 0,5 điểm.

## 4. Chi tiết từng thí nghiệm

### A. Độ lớn mô hình: YOLOv8s vs YOLOv8n — `make exp-v8s`

**Giả thuyết:** nhiều tham số hơn (11,2M vs 3,0M; 28,6 vs 8,2 GFLOPs) giúp tăng mAP@50 khoảng
1–3 điểm, nhất là lớp khó như `truck`. Nếu tăng dưới 1 điểm thì bản `n` là đủ.

**Cần ghi:**

1. Bảng metric test theo lớp (`make eval-report NAME=v8s_640`), so với baseline.
2. Tham số, GFLOPs, thời gian/epoch, tổng thời gian.
3. Nhận xét đánh đổi: mAP tăng bao nhiêu so với thời gian tăng bao nhiêu lần.
4. Kết luận nên dùng bản nào cho demo — kèm lý do (tốc độ, VRAM, mAP).

**Bẫy:** GPU 4 GB dùng batch 8; đừng tăng batch 16 rồi OOM giữa chừng.

### B. Thế hệ kiến trúc: YOLO11s vs YOLOv8s — `make exp-yolo11s`

**Giả thuyết:** YOLO11s nhẹ hơn (9,4M tham số, 21,5 GFLOPs) nhưng có thể tương đương hoặc nhỉnh hơn
YOLOv8s. Trên UA-DETRAC trước đó YOLO11n **thua** YOLOv8n (0,292 vs 0,308 mAP@50), nên đây là câu hỏi
mở — kết quả nào cũng đáng viết.

**Cần ghi:**

1. Bảng metric test theo lớp + mAP@50, mAP@50-95.
2. So sánh trực tiếp với TN A (cùng cỡ `s`, cùng batch, cùng imgsz) — **chỉ khác thế hệ**.
3. Thời gian train và tốc độ inference (nếu cùng máy với TN A thì so được).
4. Kết luận: thế hệ mới hơn có thực sự tốt hơn trên dataset 6 lớp này không.

**Bẫy:** lần đầu tải `yolo11s.pt` (~19 MB) từ GitHub — cần mạng. Phải so với TN A, không so với
baseline `n` (khác cả cỡ lẫn thế hệ).

**Kết quả thực tế (đã chạy):** YOLO11s @640, batch 8, 40/40 epoch, 2,88 h trên RTX 3050 4 GB
(`workers=0` do giới hạn pagefile Windows). Test 919 ảnh: **mAP@50 0,774 · mAP@50-95 0,466**.
So với TN A (YOLOv8s 0,773/0,462) gần như hòa — chênh 0,001/0,004, trong khi YOLO11s nhẹ hơn
(9,4M/21,5 GFLOPs vs 11,2M/28,6 GFLOPs). Không so thời gian train/FPS vì khác GPU (RTX 3050 vs 2050).
Best epoch 36 (val mAP@50 0,7746). Chi tiết: [`B_yolo11s/README.md`](B_yolo11s/README.md).

### C. Giá trị của transfer learning — `make exp-scratch`

**Giả thuyết:** cùng kiến trúc YOLOv8n nhưng không có trọng số COCO → mAP thấp hơn rõ rệt
(có thể 0,2–0,4 so với ~0,6 của baseline), hội tụ chậm hơn, có thể bị early stopping trước 40 epoch.

**Cần ghi:**

1. Bảng metric test theo lớp + mAP@50, mAP@50-95.
2. Số epoch thực tế và epoch tốt nhất (có dừng sớm không).
3. So đường cong `results.png` với baseline: bản pretrained đạt mức mAP nào ngay epoch 1,
   bản scratch mất bao nhiêu epoch để đạt mức tương đương.
4. Liên hệ định tính với CustomNet (test mAP@50 0,138 trên UA-DETRAC). **Không** so trực tiếp số
   vì khác dataset và khác số lớp — chỉ dùng để nói "train from scratch trên dữ liệu nhỏ rất khó".

**Bẫy:** phải dùng `--model yolov8n.yaml`. Nếu dùng `yolov8n.pt` thì vẫn là pretrained và
thí nghiệm mất ý nghĩa.

## 5. Bảng tổng hợp để đưa vào báo cáo

Điền sau khi cả 4 lần train xong (`make eval-runs` chạy hết một lượt):

| Mô hình | Pretrained | imgsz | Batch | Tham số | GFLOPs | mAP@50 | mAP@50-95 | Thời gian | Máy |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8n (baseline) | COCO | 640 | 16 | 3,0M | 8,2 | 0,763 | 0,449 | 8,26 h | CPU |
| YOLOv8s — TN A | COCO | 640 | 8 | 11,2M | 28,6 | **0.773** | 0.462 | 2,63 h | RTX 2050 4 GB |
| **YOLO11s — TN B** | COCO | 640 | 8 | 9,4M | 21,5 | **0,774** | **0,466** | **2,88 h** | RTX 3050 |
| YOLOv8n — TN C | không | 640 | 16 | 3,0M | 8,2 | _chờ_ | _chờ_ | _chờ_ | GPU |

> Cột "Thời gian" giữa CPU và GPU **không so sánh được** — chỉ dùng để mô tả chi phí.
> So sánh chính là mAP@50 / mAP@50-95.

Bảng CustomNet/UA-DETRAC đã có ở [`RESULTS.md`](../docs/RESULTS.md) mục 2 — **không trộn** vào bảng trên
vì khác dataset và khác số lớp.

## 6. Mẫu viết phần thí nghiệm (mỗi người ~1 trang)

```markdown
### Thí nghiệm A — Ảnh hưởng của độ lớn mô hình (YOLOv8s vs YOLOv8n)

**Câu hỏi:** tăng từ bản nano lên bản small có cải thiện mAP đủ để đánh đổi tốc độ không?

**Thiết lập:** cùng split 7.370/922/919, 40 epoch, patience 15, seed 0, imgsz 640.
YOLOv8s batch 8 (giới hạn 4 GB VRAM), YOLOv8n batch 16.

**Kết quả:**

| | Tham số | mAP@50 | mAP@50-95 | Thời gian/epoch |
|---|---|---|---|---|
| YOLOv8n | 3,0M | ... | ... | ... |
| YOLOv8s | 11,2M | ... | ... | ... |

(Chèn `results.png` của cả hai lần cạnh nhau.)

**Diễn giải:** ...
**Hạn chế:** khác batch (8 vs 16), chỉ 1 seed, ...
```

## 7. Câu hỏi vấn đáp để hiểu bài

1. Vì sao so YOLOv8s với YOLO11s chứ không so YOLO11s với YOLOv8n? — để giữ cùng độ lớn,
   chỉ khác thế hệ kiến trúc.
2. Vì sao thí nghiệm C vẫn dùng đúng kiến trúc YOLOv8n? — tách "kiến trúc" khỏi "khởi tạo trọng số".
3. Batch 8 khác batch 16 ảnh hưởng thế nào? — thường dưới 0,5 điểm mAP; đó là lý do phải ghi rõ.
4. Nếu early stopping dừng trước 40 epoch thì so sánh còn công bằng không? — có, cùng patience;
   nhưng phải báo số epoch thực tế.
5. Vì sao không so FPS giữa các máy? — FPS phụ thuộc GPU; chỉ so khi chạy trên cùng một máy.

## 8. Nếu còn thời gian

| Ý tưởng | Cách làm | Giá trị |
|---|---|---|
| YOLOv8m @ 640 | `--model yolov8m.pt --batch 4` (4 GB) | kiểm tra giới hạn VRAM |
| Tắt mosaic | `mosaic=0.0` | đo đóng góp của augmentation |
| Bù lớp hiếm (`truck` 2,7% box) | oversample ảnh có truck | cải thiện lớp yếu nhất |
| imgsz 512 | `--imgsz 512` | đánh đổi tốc độ cho demo real-time |
| Export ONNX | `make export` | đo tốc độ triển khai thực tế |

Mỗi ý tưởng vẫn là **một biến**. Có GPU thì chạy full được, không cần subset.
