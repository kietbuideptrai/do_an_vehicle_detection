# Chọn mô hình: YOLOv8n có phải CNN không, và vì sao không dùng cách khác

## 1. YOLOv8n là CNN — cụ thể là CNN phát hiện vật thể

YOLO (You Only Look Once) là **họ kiến trúc mạng tích chập (CNN)** cho bài toán object detection.
YOLOv8n ("nano") không dùng transformer, không dùng attention — toàn bộ là convolution.
Bản đang train trong repo:

```text
Model summary: 129 layers, 3.012.018 parameters, 8.2 GFLOPs (ảnh 640×640, 6 lớp)
```

### Luồng dữ liệu

```text
ảnh 640×640×3
   │
   ▼
BACKBONE (CSPDarknet thu gọn)           Conv + C2f + SPPF
   │  trích đặc trưng ở 3 mức: stride 8 / 16 / 32
   ▼
NECK (PAN-FPN)                          C2f + upsample + concat
   │  trộn đặc trưng ngữ nghĩa (lớp) với đặc trưng vị trí (cạnh, hình dạng)
   ▼
HEAD (decoupled, anchor-free)
   │  nhánh classification: 6 lớp + background, dùng BCE
   │  nhánh regression    : 4 cạnh box dạng phân bố, dùng DFL + CIoU
   ▼
hậu xử lý: giải mã box + NMS → danh sách (lớp, conf, x1,y1,x2,y2)
```

- **Anchor-free**: không cần thiết kế anchor box như YOLOv3/v5, giảm hyperparameter phải tune.
- **3 mức đặc trưng**: stride 8 bắt vật nhỏ (xe máy ở xa), stride 32 bắt vật lớn (xe buýt).
- **Transfer learning**: backbone/neck khởi tạo từ `yolov8n.pt` (pretrained COCO), chỉ head được
  thay cho 6 lớp. COCO đã có `car`, `bus`, `truck`, `motorcycle` nên đặc trưng học được dùng lại rất tốt.

### Vì sao gọi là "nano"?

Ultralytics nhân độ rộng/kênh với hệ số nhỏ (width 0.25, depth 0.33) để có bản nhỏ nhất:
3,0M tham số, 8,2 GFLOPs. Trên CPU Ryzen 7 8845H: ~1,6 s/batch 16 ảnh, ~13,5 phút/epoch,
inference ~20–30 ms/ảnh. Đây là lý do chọn `n` thay vì `s/m/l/x` — máy không có GPU.

> **Kết luận:** YOLOv8n là CNN. "YOLO" là tên họ mô hình, "CNN" là loại mạng — hai khái niệm
> không loại trừ nhau, giống như "xe Toyota" vẫn là "ô tô".

## 2. Vì sao chọn YOLOv8n cho đồ án này

| Tiêu chí | YOLOv8n đáp ứng thế nào |
|---|---|
| Độ chính xác | mAP@50 ≈ 0,57 chỉ sau 4 epoch nhờ pretrained COCO |
| Tốc độ trên CPU | train được qua đêm, inference ~7–15 FPS trên CPU |
| Công cụ | Ultralytics có sẵn train/val/export ONNX/tracking ByteTrack |
| Demo | tích hợp trực tiếp vào CLI + Gradio của repo |
| Dữ liệu nhỏ (9,2k ảnh) | transfer learning phù hợp hơn train from scratch |
| Học thuật | dễ giải thích kiến trúc, loss, metric trong báo cáo |

## 3. "Thử cách khác" — những lựa chọn đã cân nhắc

| Cách khác | Vì sao không chọn (ở phạm vi đồ án này) |
|---|---|
| **Faster R-CNN / Mask R-CNN** | hai giai đoạn (RPN + RoI head), chính xác nhưng chậm hơn YOLO nhiều lần; train trên CPU rất lâu |
| **SSD / RetinaNet** | kiến trúc cũ, phụ thuộc thiết kế anchor, không vượt trội trong cùng điều kiện |
| **YOLOv5 / YOLOv7** | cùng họ, nhưng YOLOv8 có tooling và tài liệu tốt hơn, head anchor-free gọn hơn |
| **YOLO11n** | đã **thử so sánh trên UA-DETRAC**: mAP@50 0,292 vs 0,308 của YOLOv8n; không có lợi thế rõ ràng, lại tốn thêm ~9h CPU nếu chạy trên Roboflow |
| **YOLOv8s/m/l** | chính xác hơn nhưng 2–10× chậm hơn; không khả thi trên CPU trong thời gian đồ án |
| **DETR / RT-DETR** | dùng transformer, cần lịch train dài và nhiều dữ liệu/GPU hơn; khó tái lập trên CPU |
| **Open-vocabulary (Grounding DINO, YOLO-World)** | thú vị nhưng nặng, khó chạy CPU; đánh giá trên dataset 6 lớp không công bằng |
| **Segmentation (YOLOv8-seg)** | dataset chỉ có bounding box, không có mask → không train được |
| **CNN tự viết from scratch** | **đã làm**: CustomNet (1,17M tham số) train trên UA-DETRAC, test mAP@50 0,138 — dùng làm nhánh so sánh |
| **Thị giác cổ điển (HOG+SVM, trừ nền)** | chỉ hợp camera cố định, không phân biệt được 6 lớp, vỡ khi che khuất |

### Nguyên tắc so sánh công bằng

Đồ án giữ **một biến thay đổi** trong mỗi so sánh:

1. **Pretrained vs from scratch**: YOLOv8n/YOLO11n (COCO) vs CustomNet (0 pretrained)
   — cùng dataset UA-DETRAC, cùng split, cùng imgsz.
2. **Kiến trúc trong cùng họ**: YOLOv8n vs YOLO11n — cùng pretrained, cùng dữ liệu.

Thêm nhiều kiến trúc nữa sẽ cần thêm thời gian train, tuning riêng cho từng mô hình, và dễ biến
đồ án thành "chạy thử nhiều thứ" thay vì phân tích sâu một so sánh có kiểm soát.

## 4. Nếu có thêm thời gian / GPU

Thứ tự ưu tiên thí nghiệm (đã ghi trong [`TRAINING.md`](TRAINING.md)):

1. `imgsz 512` — nhanh hơn ~35%, đo đánh đổi tốc độ/độ chính xác.
2. `YOLOv8s` — xem tham số nhiều hơn có đáng không.
3. `YOLO11n` trên đúng split Roboflow — kiểm tra kết quả UA-DETRAC có lặp lại không.
4. Ablation augmentation (tắt mosaic/flip) — định lượng đóng góp của augmentation.
5. RT-DETR trên subset nhỏ — chỉ để tham khảo, không đưa vào kết quả chính.

## 5. Tài liệu tham khảo

- Ultralytics — [YOLOv8 architecture](https://docs.ultralytics.com/models/yolov8/)
- Redmon et al., *You Only Look Once* (2016) — ý tưởng one-stage detector
- Tian et al., *FCOS* (2019) — anchor-free detection
- Li et al., *Generalized Focal Loss* (2020) — DFL dùng trong YOLOv8
