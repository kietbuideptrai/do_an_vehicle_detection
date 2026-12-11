# CustomNet — CNN phát hiện phương tiện tự viết

Nhánh **mô hình tự train from scratch** của đồ án: không dùng bất kỳ trọng số pretrained nào.

- Mặc định: **UA-DETRAC** (CCTV giao thông, 4 lớp `car, bus, truck, van`).
- Đã hỗ trợ train trên **dataset YOLO khác** (vd. Roboflow 6 lớp của đồ án) bằng `--data`.

> UA-DETRAC và Roboflow là hai bộ dữ liệu khác nhau, nên **không so trực tiếp số liệu giữa hai nhánh/dataset**.

## Kết quả (test UA-DETRAC, 971 ảnh / 100 sequence)

| Precision | Recall | F1 | mAP@50 | mAP@50-95 | Tham số | FPS |
|---|---|---|---|---|---|---|
| 0,301 | 0,302 | 0,302 | **0,138** | 0,082 | **1,17M** | 33,8 |

AP@50 theo lớp: `car` 0,311 · `truck` 0,133 · `van` 0,103 · `bus` 0,006.

> `val mAP@50` đạt ~0,95 nhưng **bị thổi phồng** do val dùng chung sequence video với train.
> Chỉ số test ở trên mới dùng để báo cáo. Chi tiết trong [`../docs/RESULTS.md`](../docs/RESULTS.md).

## Cấu trúc

```text
customnet/
├── custom_net.py       # kiến trúc mạng + suy luận (bản gọn, để chạy demo)
├── custom_detector.py  # dataset, loss, train, mAP (nguồn sinh notebook)
├── train.py            # CLI huấn luyện
├── prepare_data.py     # tải + chuẩn hoá UA-DETRAC
├── predict.py          # dự đoán ảnh / thư mục ảnh
├── check_model.py      # kiểm tra weights + chạy thử
├── weights/            # CustomNet_UA-DETRAC_best.pt
├── samples/            # 3 ảnh mẫu
├── results/            # metric, biểu đồ của lần train đã có
└── run_demo.sh|.bat    # chạy demo độc lập
```

## Chạy thử

Dùng môi trường chung của repo (khuyến nghị):

```bash
make custom-demo          # dự đoán 3 ảnh mẫu -> outputs/custom_demo/
```

Hoặc chạy trực tiếp:

```bash
.venv/bin/python customnet/predict.py --source customnet/samples
.venv/bin/python customnet/check_model.py
```

Muốn chạy độc lập không cần repo (tự tạo `.venv` riêng): `bash customnet/run_demo.sh`.

## Train lại từ đầu

```bash
make data-detrac          # tải UA-DETRAC (~vài GB), chia theo frame gốc
make train-custom         # 40 epoch, batch 8 -> outputs/custom/customnet/
```

Lưu ý: `customnet/custom_net.py` (bản suy luận nhẹ) và `customnet/custom_detector.py` (bản đầy đủ
để train) **cố ý trùng phần kiến trúc**. Nếu sửa mạng, phải sửa cả hai.

Notebook giải thích từng bước (dataset → loss → train → mAP):
`notebooks/custom_detector_from_scratch.ipynb` (sinh lại bằng `make notebook-custom`).
