# Dataset

Đồ án dùng hai bộ dữ liệu cho hai mục đích khác nhau.

## 1. Roboflow `vehicle-detection-by9xs` (dùng chính)

Nguồn: <https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs> — license **CC BY 4.0**.

| Thuộc tính | Giá trị |
|---|---|
| Số ảnh | 9.211 |
| Số box | 58.324 |
| Kích thước | 640 × 640 (Roboflow resize *Stretch*) |
| Augmentation | Không |
| Version dùng | **3** (2023-07-31) — đây là version duy nhất |
| Split có sẵn | **Chỉ có `train/`** |

### ⚠️ Dataset có 6 lớp, không phải 5

Trang mô tả ghi 5 lớp, nhưng file `data.yaml` thực tế export ra **6 lớp**, và thứ tự là alphabet:

| id | lớp | box | % tổng | số ảnh chứa |
|---|---|---|---|---|
| 0 | bus | 6.681 | 11,45% | 4.566 |
| 1 | car | 27.293 | 46,80% | 6.783 |
| 2 | microbus | 3.574 | 6,13% | 2.775 |
| 3 | motorbike | 14.971 | 25,67% | 5.521 |
| 4 | pickup-van | 4.246 | 7,28% | 3.192 |
| 5 | truck | 1.559 | **2,67%** | 1.212 |

Hệ quả cần nhớ:

- `CLASS_NAMES` trong `src/vehicle_detection/config.py` **phải** đúng thứ tự trên. Có test `tests/test_config.py` kiểm tra.
- `truck` là lớp hiếm nhất (2,67%) → sẽ có mAP thấp, cần nêu trong phần hạn chế của báo cáo.
- `car` chiếm gần nửa dataset → mAP tổng bị chi phối bởi `car`.

### Vì sao phải chia lại split

Roboflow để toàn bộ ảnh trong `train/`. Nếu train rồi eval trên chính tập đó thì kết quả vô nghĩa. Repo có `scripts/split_dataset.py` chia **stratified 80/10/10**:

```bash
make split
```

Cách chia: mỗi ảnh được gán vào nhóm theo **lớp hiếm nhất** mà nó chứa (pickup-van → microbus → bus → car → motorbike → truck), rồi chia đều trong từng nhóm. Nhờ vậy lớp hiếm vẫn xuất hiện đủ ở val/test thay vì dồn hết vào train.

| Split | Ảnh | Box | truck |
|---|---|---|---|
| train | 7.370 | 46.543 | 1.261 (2,7%) |
| val | 922 | 6.008 | 144 (2,4%) |
| test | 919 | 5.773 | 154 (2,7%) |

Muốn tỉ lệ khác:

```bash
python scripts/split_dataset.py --ratios 0.7,0.15,0.15 --seed 42
```

> Script mặc định **move** file (nhanh, không tốn thêm dung lượng). Dùng `--copy` nếu muốn giữ bản gốc trong `data/train/`.
> `make split` tự tìm thư mục train (kể cả `data/<dataset>-<version>/train`), **chạy lại nhiều lần không sao**: nếu đã có val/test thì nó bỏ qua. Muốn chia lại từ đầu thì xoá `data/vehicle-detection-by9xs-3/` rồi `make split`.

### ⚠️ Hạn chế: nguy cơ leakage

Dataset gốc gồm ảnh cắt từ các **video** giao thông. Roboflow không cung cấp thông tin ảnh nào thuộc video nào, nên cách chia ngẫu nhiên của repo **có thể** đưa hai frame gần nhau của cùng một video vào cả train và test → điểm test bị lạc quan hơn thực tế.

Đây là hạn chế cần ghi rõ trong báo cáo. Với UA-DETRAC (bộ còn lại), repo chia theo *frame gốc* để tránh đúng vấn đề này — xem `customnet/prepare_data.py`.

### Tải lại dataset

```bash
make data     # tải về data/
make split    # chia split
```

Sau khi tải, cấu trúc:

```text
data/
├── data.yaml.original-roboflow     # giữ lại để đối chiếu
├── README.dataset.txt
├── README.roboflow.txt
└── vehicle-detection-by9xs-3/
    ├── data.yaml                   # data.yaml đã sửa, dùng cho train
    ├── train/{images,labels}/
    ├── val/{images,labels}/
    └── test/{images,labels}/
```

> Không commit `data/` lên GitHub (đã có trong `.gitignore`) — dung lượng lớn và có thể tải lại.

## 2. UA-DETRAC (dùng cho CustomNet + thực nghiệm so sánh)

Nguồn: <https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection> — ảnh CCTV giao thông, 4 lớp `car`, `bus`, `truck`, `van`.

```bash
make data-detrac    # hoặc: python customnet/prepare_data.py
```

Script tải và chuẩn hoá về `data/ua-detrac/{images,labels}/{train,val,test}` + `data.yaml`.

Hai điểm quan trọng script đã xử lý:

1. **Đánh lại số lớp**: repo gốc ghi `[car, bus, truck, van]` nhưng nhãn thực tế đánh số `0=bus, 1=car, 2=truck, 3=van`. Script remap về đúng thứ tự.
2. **Chia theo frame gốc**: ảnh train gồm nhiều bản augment của cùng một frame (hậu tố `_jpg.rf.<hash>`). Nếu chia ngẫu nhiên, bản augment của cùng frame sẽ nằm ở cả train và val → rò rỉ dữ liệu. Script gom theo frame gốc trước khi chia.

Quy mô: 1.569 ảnh train / 275 val / 971 test.

## 3. Câu hỏi thường gặp

**Có cần cả hai dataset không?**
Không. Muốn train model nộp bài → chỉ cần Roboflow (`make data && make split && make train-full`). UA-DETRAC chỉ dùng để làm thực nghiệm "tự viết CNN" và so sánh kiến trúc.

**Dataset chiếm bao nhiêu dung lượng?**
Roboflow ~614 MB. UA-DETRAC vài GB.

**Có thể dùng bản dataset khác của Roboflow không?**
Được, sửa `ROBOFLOW_WORKSPACE` / `ROBOFLOW_DATASET` / `ROBOFLOW_VERSION` trong `.env`, **và nhớ sửa `CLASS_NAMES`** cho khớp `data.yaml` mới.
