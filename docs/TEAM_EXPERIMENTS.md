# Chia việc thí nghiệm cho nhóm 4 người

Tài liệu này dành cho 3 thành viên còn lại: mỗi người chạy **một thí nghiệm khác nhau**,
cùng một dataset, để ghép thành bảng so sánh 4 dòng trong báo cáo.

Người 1 (baseline) đã chạy xong / đang chạy:

```text
YOLOv8n (pretrained COCO) · imgsz 640 · batch 16 · 40 epoch · patience 15 · seed 0
→ outputs/vehicle_yolov8n/
```

## 1. Phân công

| Người | Mã | Thay đổi duy nhất so với baseline | Lệnh | Thời gian CPU* | Câu hỏi nghiên cứu |
|---|---|---|---|---|---|
| **A** | `exp-512` | `imgsz` 640 → **512** | `make exp-512` | ~5,5 giờ | Giảm độ phân giải mất bao nhiêu mAP, tiết kiệm bao nhiêu thời gian? |
| **B** | `exp-yolo11n` | kiến trúc YOLOv8n → **YOLO11n** | `make exp-yolo11n` | ~8–9 giờ | Kiến trúc mới hơn có tốt hơn trên **cùng** dữ liệu? |
| **C** | `exp-scratch` | pretrained COCO → **train từ đầu** | `make exp-scratch` | ~9 giờ | Transfer learning đáng giá bao nhiêu mAP? |

\* Ước tính trên Ryzen 7 8845H, CPU-only, baseline ~13 phút/epoch. Máy yếu hơn thì lâu hơn;
nếu có GPU thì nhanh hơn nhiều nhưng **thời gian chỉ dùng để tham khảo**, không phải tiêu chí chính.

Ba thí nghiệm tương ứng ba trục khác nhau: **dữ liệu đầu vào** (A), **kiến trúc** (B),
**cách khởi tạo trọng số** (C). Mỗi người chỉ đổi đúng một thứ, nên chênh lệch kết quả quy được về
đúng nguyên nhân đó.

> Nếu cả nhóm dùng chung một máy: **chạy lần lượt**, không chạy song song. Chạy song song thì CPU bị
> chia, mỗi epoch chậm gấp nhiều lần và cột "thời gian" trong báo cáo sẽ vô nghĩa.

## 2. Quy trình chung (làm đúng thứ tự)

```bash
# 0. Cài đặt — chỉ lần đầu
git clone <repo-url> && cd do_an_vehicle_detection
make setup
make data          # cần ROBOFLOW_API_KEY trong .env
make split         # chia stratified 80/10/10, idempotent

# 1. Smoke test: xác nhận pipeline chạy được (~2 phút)
make train-smoke
python scripts/watch_training.py --name smoke --once

# 2. Chạy thí nghiệm được giao, ghi log để còn kiểm chứng
nohup make exp-512 > logs/train_v8n_img512.log 2>&1 &
make watch NAME=v8n_img512

# 3. Khi train xong: đánh giá test + lưu bằng chứng
make eval-report NAME=v8n_img512
make save-run    NAME=v8n_img512

# 4. Commit bằng chứng (KHÔNG commit outputs/)
git add docs/experiments/v8n_img512
git commit -m "docs: kết quả thí nghiệm v8n_img512"
```

Thay `v8n_img512` bằng tên tương ứng:

| Người | Tên lần train (`NAME`) | Log |
|---|---|---|
| A | `v8n_img512` | `logs/train_v8n_img512.log` |
| B | `yolo11n_640` | `logs/train_yolo11n_640.log` |
| C | `v8n_scratch` | `logs/train_v8n_scratch.log` |

Mỗi lần train ghi ra một thư mục riêng trong `outputs/`, mỗi lần eval ghi ra
`outputs/eval/<tên>/`, nên **không đè kết quả của nhau**.

## 3. Chi tiết từng thí nghiệm

### A. Độ phân giải đầu vào: 512 vs 640 — `make exp-512`

**Giả thuyết:** mAP@50 giảm nhẹ (khoảng 0–3 điểm), thời gian train giảm ~35–40%.
Vật nhỏ như `motorbike` ở xa sẽ giảm nhiều nhất, `bus`/`truck` gần như không đổi.

**Cần ghi:**

1. Bảng metric test theo lớp (`make eval-report NAME=v8n_img512`) — so với baseline.
2. Tổng thời gian train (lấy từ `results.csv`, cột `time` dòng cuối) và số epoch thực tế.
3. **Tốc độ inference**: cùng một ảnh, đo thời gian dự đoán ở 512 và 640
   (`time python -m vehicle_detection.cli detect --source assets/sample_traffic.jpg --imgsz 512`).
4. Nhận xét: nếu mAP chỉ giảm ~1 điểm mà nhanh hơn ~35% thì 512 là lựa chọn tốt cho demo real-time.

**Bẫy:** giữ nguyên `batch 16`. Nếu đổi luôn batch để "tận dụng" 512 thì thành 2 biến, không so sánh được.

### B. Kiến trúc: YOLO11n vs YOLOv8n — `make exp-yolo11n`

**Giả thuyết:** hai mô hình tương đương (chênh dưới 1 điểm mAP). Trên UA-DETRAC trước đó
YOLOv8n nhỉnh hơn (0,308 vs 0,292 mAP@50), nên kết quả trên Roboflow có thể lặp lại hoặc ngược —
cả hai đều là kết luận đáng viết.

**Cần ghi:**

1. Bảng metric test theo lớp + mAP@50, mAP@50-95.
2. Tham số và GFLOPs: YOLO11n 2,6M / 6,5 GFLOPs so với YOLOv8n 3,0M / 8,2 GFLOPs (ảnh 640).
3. Thời gian/epoch và tổng thời gian.
4. Kết luận chọn mô hình nào cho demo, kèm lý do (không chỉ mAP).

**Bẫy:** lần chạy đầu sẽ tải `yolo11n.pt` (~5 MB) từ GitHub — cần mạng. Giữ nguyên mọi siêu tham số khác.

### C. Giá trị của transfer learning — `make exp-scratch`

**Giả thuyết:** mAP thấp hơn rõ rệt (có thể 0,15–0,35 so với ~0,6 của baseline), học chậm hơn,
loss còn cao; early stopping có thể dừng trước 40 epoch. Đây chính là bằng chứng định lượng cho
việc "pretrained COCO giúp gì".

**Cần ghi:**

1. Bảng metric test theo lớp + mAP@50, mAP@50-95.
2. Số epoch thực tế đã chạy và epoch tốt nhất (early stopping hay không).
3. So sánh đường cong `results.png` với baseline: mất bao nhiêu epoch để đạt mức mAP mà bản
   pretrained đạt được ngay epoch 1.
4. Liên hệ (định tính) với CustomNet — CNN tự viết, test mAP@50 0,138 trên UA-DETRAC.
   **Không** so trực tiếp số vì khác dataset và khác số lớp.

**Bẫy:** phải dùng `--model yolov8n.yaml` (cùng kiến trúc, chỉ khác khởi tạo trọng số).
Nếu dùng `--model yolov8n.pt` thì vẫn là pretrained, thí nghiệm mất ý nghĩa.

## 4. Bảng tổng hợp để đưa vào báo cáo

Điền sau khi cả 4 lần train xong (`make eval-runs` chạy hết một lượt):

| Mô hình | Pretrained | imgsz | Tham số | mAP@50 | mAP@50-95 | Thời gian | Ghi chú |
|---|---|---|---|---|---|---|---|
| YOLOv8n (baseline) | COCO | 640 | 3,0M | _chờ_ | _chờ_ | _chờ_ | |
| YOLOv8n | COCO | 512 | 3,0M | _chờ_ | _chờ_ | _chờ_ | TN A |
| YOLO11n | COCO | 640 | 2,6M | _chờ_ | _chờ_ | _chờ_ | TN B |
| YOLOv8n | không | 640 | 3,0M | _chờ_ | _chờ_ | _chờ_ | TN C |

Bảng riêng cho CustomNet/UA-DETRAC đã có ở [`RESULTS.md`](RESULTS.md) mục 2 — **không trộn**
vào bảng trên vì khác dataset.

## 5. Mẫu viết phần thí nghiệm (mỗi người ~1 trang)

```markdown
### Thí nghiệm A — Ảnh hưởng của độ phân giải đầu vào

**Câu hỏi:** giảm imgsz từ 640 xuống 512 ảnh hưởng thế nào tới độ chính xác và tốc độ?

**Thiết lập:** YOLOv8n pretrained COCO, cùng split 7.370/922/919, 40 epoch, batch 16,
patience 15, seed 0. Chỉ đổi imgsz = 512.

**Kết quả:**

| | mAP@50 | mAP@50-95 | Thời gian | Giây/epoch |
|---|---|---|---|---|
| 640 (baseline) | ... | ... | ... | ... |
| 512 | ... | ... | ... | ... |

(Chèn `results.png` của cả hai lần cạnh nhau.)

**Diễn giải:** ...
**Hạn chế:** chỉ 1 seed, chưa đo trên video thực tế, ...
```

## 6. Câu hỏi vấn đáp để hiểu bài

1. Vì sao phải giữ nguyên epochs, batch, split, seed khi so sánh? — để chênh lệch chỉ do biến đang xét.
2. Vì sao báo cáo cả mAP@50 **và** mAP@50-95? — cái đầu đo "bắt đúng vật", cái sau đo cả chất lượng định vị box.
3. Vì sao thí nghiệm C vẫn dùng đúng kiến trúc YOLOv8n? — để tách "kiến trúc" khỏi "khởi tạo trọng số".
4. Nếu một lần chạy dừng sớm vì early stopping thì so sánh còn công bằng không? — có, vì cùng patience;
   nhưng phải ghi rõ số epoch thực tế.
5. Vì sao không so FPS khi train trên CPU? — FPS phụ thuộc máy; nếu muốn so, phải chạy trên cùng một máy
   và cùng điều kiện (đã làm ở mục 2 với GPU).

## 7. Nếu còn thời gian (không bắt buộc)

| Ý tưởng | Lệnh / cách làm | Giá trị |
|---|---|---|
| YOLOv8s @ 512 | `--model yolov8s.pt --imgsz 512 --name v8s_img512` | xem tham số nhiều hơn có đáng không |
| Tắt mosaic | thêm `mosaic=0.0` (sửa tạm trong script) | đo đóng góp của augmentation |
| Optimizer SGD | `optimizer=SGD` | so với AdamW mặc định |
| Bù lớp hiếm (`truck` 2,7% box) | oversample ảnh có truck khi train | cải thiện lớp yếu nhất |
| Export ONNX | `make export` | đo tốc độ triển khai thực tế |

Mỗi ý tưởng vẫn là **một biến**, chạy trên subset trước để xem xu hướng rồi mới chạy full.
