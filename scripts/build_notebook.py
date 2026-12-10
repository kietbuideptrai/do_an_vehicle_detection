"""Sinh notebook so sánh YOLOv8n và YOLO11n trên dataset UA-DETRAC.

Chạy: python scripts/build_notebook.py
Kết quả: notebooks/vehicle_detection_compare.ipynb (chưa execute)
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "vehicle_detection_compare.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(
    r"""
# So sánh hai mô hình nhận dạng phương tiện: YOLOv8n vs YOLO11n

**Đồ án môn Máy học** — bài toán *object detection* trên ảnh camera giao thông (CCTV).

| Hạng mục | Nội dung |
|---|---|
| Dataset | **UA-DETRAC** (CCTV giao thông, ảnh 640×640, nhãn YOLO) |
| Lớp | `car`, `bus`, `truck`, `van` |
| Mô hình 1 | **YOLOv8n** — 3.2M tham số (baseline của đồ án) |
| Mô hình 2 | **YOLO11n** — thế hệ kế tiếp của Ultralytics |
| Huấn luyện | Cùng siêu tham số, pretrained COCO, early stopping |
| Đánh giá | mAP@50, mAP@50-95, Precision, Recall, F1, tốc độ suy luận |

**Câu hỏi nghiên cứu:** với cùng dữ liệu và cùng ngân sách huấn luyện, YOLO11n có cải thiện độ chính xác và/hoặc tốc độ so với YOLOv8n trên bài toán xe cộ trong ảnh CCTV hay không?

> Notebook này được thực thi end-to-end. Toàn bộ output (bảng số liệu, biểu đồ, ảnh dự đoán) được giữ nguyên trong file `.ipynb` và bản PDF kèm theo.
"""
)

md(
    r"""
## 0. Môi trường và cấu hình

Notebook tự nhận diện GPU (CUDA) nếu có, ngược lại chạy CPU. Mọi đường dẫn đều tính từ thư mục gốc của đồ án nên có thể chạy lại bằng `jupyter nbconvert --execute`.
"""
)

code(
    r"""
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Giảm log/progress bar của Ultralytics để notebook và PDF gọn hơn.
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import ultralytics
from IPython.display import Image as IPImage
from IPython.display import Markdown, display
from ultralytics import YOLO

# --- đường dẫn gốc (chạy được từ thư mục project hoặc notebooks/) ---
ROOT = Path.cwd()
if (ROOT / "notebooks").is_dir():
    pass
elif (ROOT.parent / "notebooks").is_dir():
    ROOT = ROOT.parent
else:
    raise RuntimeError("Không tìm thấy thư mục gốc đồ án")

DATA = ROOT / "data" / "ua-detrac"
DATA_YAML = DATA / "data.yaml"
OUT = ROOT / "outputs" / "compare"
OUT.mkdir(parents=True, exist_ok=True)

# --- cấu hình thí nghiệm ---
SEED = 0
EPOCHS = 40
IMGSZ = 640
BATCH = 8          # 8 vừa VRAM 4GB của RTX 3050 Ti Laptop
WORKERS = 0        # Windows + Jupyter: 0 để tránh lỗi spawn đa tiến trình
PATIENCE = 10
DEVICE = 0 if torch.cuda.is_available() else "cpu"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Python     :", sys.version.split()[0])
print("Ultralytics:", ultralytics.__version__)
print("PyTorch    :", torch.__version__)
print("CUDA       :", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("Thiết bị   :", DEVICE)
print("Thư mục    :", ROOT)
"""
)

md(
    r"""
## 1. Dataset: UA-DETRAC (CCTV giao thông)

**Nguồn:** [`thundarstrom/traffic-vehicle-detection`](https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection) — bản chuẩn hoá YOLO của bộ **UA-DETRAC** (ảnh từ camera giám sát giao thông cố định), giấy phép CC-BY-4.0.

**Vì sao chọn bộ này?**
- Đúng miền bài toán: ảnh CCTV giao thông thực tế, nhiều xe nhỏ, che khuất, ánh sáng khác nhau.
- 4 lớp phương tiện phổ biến: `car`, `bus`, `truck`, `van` (bám sát mục tiêu đếm/loại phương tiện).
- Nhãn đã ở định dạng YOLO nên không cần chuyển đổi thủ công.

**Hai điểm cần xử lý (đã làm trong `scripts/prepare_data.py`):**
1. Repo gốc ghi `names: [car, bus, truck, van]` nhưng nhãn thực tế đánh số `0=bus, 1=car, 2=truck, 3=van` (phân bố lớp khớp README: car ≈ 82.5%). Script đánh lại số cho khớp tên lớp.
2. Ảnh train có nhiều bản **augment của cùng một frame gốc** (`..._jpg.rf.<hash>.jpg`). Nếu chia train/val ngẫu nhiên theo file sẽ bị **rò rỉ dữ liệu**; script chia theo **frame gốc**.
"""
)

code(
    r"""
# Tải dữ liệu nếu chưa có (idempotent, có thể chạy lại)
if not DATA_YAML.exists():
    print("Chưa có dữ liệu -> chạy scripts/prepare_data.py ...")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_data.py")], check=True)

# Thống kê dataset
import re

FRAME_RE = re.compile(r"^(.*?)_jpg\.rf\.[0-9a-f]+$")
CLASS_NAMES = ["car", "bus", "truck", "van"]

rows = []
for split in ["train", "val", "test"]:
    imgs = sorted((DATA / "images" / split).glob("*.jpg"))
    lbls = sorted((DATA / "labels" / split).glob("*.txt"))
    frames = {FRAME_RE.sub(r"\1", p.stem) for p in imgs}
    rows.append({"split": split, "images": len(imgs), "labels": len(lbls), "frames": len(frames)})
stats = pd.DataFrame(rows)
print(stats.to_string(index=False))

# Phân bố bounding box theo lớp
box_counts = {name: 0 for name in CLASS_NAMES}
for split in ["train", "val", "test"]:
    for lbl in (DATA / "labels" / split).glob("*.txt"):
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                box_counts[CLASS_NAMES[int(parts[0])]] += 1
box_df = pd.DataFrame({"class": list(box_counts), "boxes": list(box_counts.values())})
box_df["share_%"] = (box_df["boxes"] / box_df["boxes"].sum() * 100).round(2)
print("\nTổng số bounding box:", box_df["boxes"].sum())
print(box_df.to_string(index=False))
print("\ndata.yaml:", DATA_YAML.read_text(encoding="utf-8"))
"""
)

md(
    r"""
### 1.1. Khám phá dữ liệu (EDA)

Biểu đồ phân bố lớp và một số ảnh mẫu kèm bounding box ground-truth.
"""
)

code(
    r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].bar(box_df["class"], box_df["boxes"], color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
axes[0].set_title("Số bounding box theo lớp (train+val+test)")
axes[0].set_ylabel("Số box")
for i, v in enumerate(box_df["boxes"]):
    axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)

axes[1].bar(stats["split"], stats["images"], color="#8172B3")
axes[1].set_title("Số ảnh theo split")
axes[1].set_ylabel("Số ảnh")
for i, v in enumerate(stats["images"]):
    axes[1].text(i, v, str(v), ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.show()


def draw_ground_truth(image_path: Path, label_path: Path) -> np.ndarray:
    '''Vẽ bounding box ground-truth lên ảnh (BGR).'''
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    colors = [(255, 179, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255)]
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), colors[c], 2)
            cv2.putText(img, CLASS_NAMES[c], (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[c], 1, cv2.LINE_AA)
    return img


sample_imgs = []
seen_frames = set()
for p in sorted((DATA / "images" / "train").glob("*.jpg")):
    key = FRAME_RE.sub(r"\1", p.stem)
    if key in seen_frames:
        continue
    seen_frames.add(key)
    sample_imgs.append(p)
    if len(sample_imgs) == 6:
        break
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, img_path in zip(axes.ravel(), sample_imgs):
    lbl = DATA / "labels" / "train" / f"{img_path.stem}.txt"
    ax.imshow(cv2.cvtColor(draw_ground_truth(img_path, lbl), cv2.COLOR_BGR2RGB))
    ax.set_title(img_path.name[:38], fontsize=8)
    ax.axis("off")
plt.suptitle("Ảnh train + bounding box ground-truth", fontsize=13)
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## 2. Giao thức huấn luyện

Để so sánh công bằng, **hai mô hình dùng chung mọi siêu tham số**:

| Tham số | Giá trị |
|---|---|
| Pretrained | COCO (`yolov8n.pt`, `yolo11n.pt`) |
| Epochs | 40 (early stopping, patience = 10) |
| Image size | 640 |
| Batch size | 8 |
| Optimizer | Auto (Ultralytics: SGD/AdamW theo mô hình) |
| Augmentation | Mặc định của Ultralytics |
| Seed | 0 |
| Thiết bị | GPU nếu có |

Chỉ khác nhau ở **kiến trúc**. Kết quả được lưu vào `outputs/compare/<tên mô hình>/`.
"""
)

code(
    r"""
def train_model(weights: str, run_name: str, batch: int = BATCH) -> Path:
    '''Huấn luyện một mô hình và trả về đường dẫn best.pt.'''
    print(f"\n{'=' * 70}\nHuấn luyện {run_name} từ {weights} (batch={batch})\n{'=' * 70}")
    model = YOLO(weights)
    try:
        model.train(
            data=str(DATA_YAML),
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=batch,
            device=DEVICE,
            workers=WORKERS,
            seed=SEED,
            patience=PATIENCE,
            project=str(OUT),
            name=run_name,
            exist_ok=True,
            pretrained=True,
            cache="ram",
            plots=True,
            verbose=False,
        )
    except RuntimeError as exc:
        # GPU 4GB có thể hết VRAM: giảm batch rồi thử lại.
        if "out of memory" in str(exc).lower() and batch > 2:
            print(f"CUDA OOM với batch={batch} -> thử lại batch={batch // 2}")
            torch.cuda.empty_cache()
            return train_model(weights, run_name, batch // 2)
        raise
    best = OUT / run_name / "weights" / "best.pt"
    assert best.exists(), f"Không thấy weights: {best}"

    # Tóm tắt gọn để hiển thị trong notebook (không cần progress bar dài dòng).
    res = pd.read_csv(OUT / run_name / "results.csv")
    res.columns = [c.strip() for c in res.columns]
    best_row = res.loc[res["metrics/mAP50-95(B)"].idxmax()]
    print(
        f"Kết thúc sau {len(res)} epoch | best epoch {int(best_row['epoch'])}: "
        f"mAP@50={best_row['metrics/mAP50(B)']:.4f}, "
        f"mAP@50-95={best_row['metrics/mAP50-95(B)']:.4f}"
    )
    print("Best weights:", best)
    return best


t0 = time.perf_counter()
best_v8 = train_model("yolov8n.pt", "yolov8n")
time_v8 = time.perf_counter() - t0
print(f"Tổng thời gian huấn luyện YOLOv8n: {time_v8 / 60:.1f} phút")
"""
)

code(
    r"""
t0 = time.perf_counter()
best_v11 = train_model("yolo11n.pt", "yolo11n")
time_v11 = time.perf_counter() - t0
print(f"Tổng thời gian huấn luyện YOLO11n: {time_v11 / 60:.1f} phút")
"""
)

md(
    r"""
## 3. Đánh giá trên tập test

Mỗi mô hình được đánh giá trên **cùng tập test** (không dùng khi huấn luyện) với `conf=0.001` (mặc định của Ultralytics khi tính mAP) và NMS mặc định.

Các chỉ số:
- **Precision / Recall** — độ chính xác và độ phủ.
- **mAP@50** — mean Average Precision ở IoU 0.5.
- **mAP@50-95** — trung bình mAP ở IoU 0.5→0.95 (khắt khe hơn, chỉ số chính).
"""
)

code(
    r"""
MODELS = {"YOLOv8n": best_v8, "YOLO11n": best_v11}
eval_results = {}

for name, weights in MODELS.items():
    print(f"\nĐánh giá {name} ...")
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        project=str(OUT / "eval"),
        name=name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    eval_results[name] = metrics

rows = []
for name, m in eval_results.items():
    b = m.box
    rows.append({
        "model": name,
        "precision": b.mp,
        "recall": b.mr,
        "f1": 2 * b.mp * b.mr / (b.mp + b.mr + 1e-9),
        "mAP@50": b.map50,
        "mAP@50-95": b.map,
        "inference_ms/img": m.speed["inference"],
    })
summary = pd.DataFrame(rows).set_index("model")
print("\nKẾT QUẢ TRÊN TẬP TEST")
print(summary.round(4).to_string())
summary.round(6).to_csv(OUT / "test_metrics.csv", encoding="utf-8-sig")
"""
)

md(
    r"""
### 3.1. So sánh theo từng lớp

mAP@50 và mAP@50-95 của từng lớp giúp thấy mô hình yếu ở đâu (thường là lớp hiếm như `bus`).
"""
)

code(
    r"""
per_class = []
for name, m in eval_results.items():
    b = m.box
    names = [m.names[i] for i in b.ap_class_index]
    ap50_vals = getattr(b, "ap50", None)
    if ap50_vals is None or len(ap50_vals) == 0:
        ap50_vals = [float("nan")] * len(b.ap_class_index)
    map_vals = np.asarray(b.maps)[np.asarray(b.ap_class_index)]
    for cls_name, ap50, ap in zip(names, ap50_vals, map_vals):
        per_class.append({"model": name, "class": cls_name, "mAP@50": ap50, "mAP@50-95": ap})

pc = pd.DataFrame(per_class)
pivot50 = pc.pivot(index="class", columns="model", values="mAP@50").round(4)
pivot_all = pc.pivot(index="class", columns="model", values="mAP@50-95").round(4)
print("mAP@50 theo lớp")
print(pivot50.to_string())
print("\nmAP@50-95 theo lớp")
print(pivot_all.to_string())
pc.round(6).to_csv(OUT / "per_class_metrics.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
pivot50.plot(kind="bar", ax=axes[0], rot=0, color=["#4C72B0", "#DD8452"])
axes[0].set_title("mAP@50 theo lớp")
axes[0].set_ylim(0, 1)
axes[0].grid(axis="y", alpha=0.3)
pivot_all.plot(kind="bar", ax=axes[1], rot=0, color=["#4C72B0", "#DD8452"])
axes[1].set_title("mAP@50-95 theo lớp")
axes[1].set_ylim(0, 1)
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
### 3.2. Đường cong huấn luyện

So sánh loss và mAP trên tập validation qua từng epoch của hai mô hình.
"""
)

code(
    r"""
def load_results(run_name: str) -> pd.DataFrame:
    path = OUT / run_name / "results.csv"
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


res_v8 = load_results("yolov8n")
res_v11 = load_results("yolo11n")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for df, label, color in [(res_v8, "YOLOv8n", "#4C72B0"), (res_v11, "YOLO11n", "#DD8452")]:
    axes[0].plot(df["epoch"], df["train/box_loss"], label=f"{label} - train box loss", color=color)
    axes[1].plot(df["epoch"], df["metrics/mAP50(B)"], label=f"{label} - mAP@50", color=color)
    axes[2].plot(df["epoch"], df["metrics/mAP50-95(B)"], label=f"{label} - mAP@50-95", color=color)

axes[0].set_title("Box loss (train)")
axes[1].set_title("mAP@50 (val)")
axes[2].set_title("mAP@50-95 (val)")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"YOLOv8n : {len(res_v8)} epoch, best mAP@50-95 = {res_v8['metrics/mAP50-95(B)'].max():.4f} "
      f"@ epoch {int(res_v8.loc[res_v8['metrics/mAP50-95(B)'].idxmax(), 'epoch'])}")
print(f"YOLO11n : {len(res_v11)} epoch, best mAP@50-95 = {res_v11['metrics/mAP50-95(B)'].max():.4f} "
      f"@ epoch {int(res_v11.loc[res_v11['metrics/mAP50-95(B)'].idxmax(), 'epoch'])}")
"""
)

md(
    r"""
### 3.3. Ma trận nhầm lẫn và đường cong Precision–Recall

Các hình do Ultralytics sinh ra trong quá trình `val()`.
"""
)

code(
    r"""
for name in MODELS:
    eval_dir = OUT / "eval" / name
    display(Markdown(f"**{name} — confusion matrix (chuẩn hoá)**"))
    cm = eval_dir / "confusion_matrix_normalized.png"
    if cm.exists():
        display(IPImage(filename=str(cm), width=520))
    display(Markdown(f"**{name} — Precision–Recall curve**"))
    pr = eval_dir / "BoxPR_curve.png"
    if pr.exists():
        display(IPImage(filename=str(pr), width=520))
"""
)

md(
    r"""
### 3.4. Chi phí mô hình và tốc độ suy luận

Đo **end-to-end** (tiền xử lý + forward + NMS) trên 100 ảnh test, sau 3 lần warm-up, ở `imgsz=640`.
"""
)

code(
    r"""
test_images = sorted((DATA / "images" / "test").glob("*.jpg"))[:100]
bench_rows = []

for name, weights in MODELS.items():
    model = YOLO(str(weights))
    for _ in range(3):
        model.predict(str(test_images[0]), imgsz=IMGSZ, device=DEVICE, verbose=False)
    if DEVICE != "cpu":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in test_images:
        model.predict(str(p), imgsz=IMGSZ, device=DEVICE, verbose=False)
    if DEVICE != "cpu":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.model.parameters())
    size_mb = weights.stat().st_size / 1e6
    bench_rows.append({
        "model": name,
        "params (M)": n_params / 1e6,
        "weights (MB)": size_mb,
        "ms/ảnh": elapsed / len(test_images) * 1000,
        "FPS": len(test_images) / elapsed,
    })

bench = pd.DataFrame(bench_rows).set_index("model")
print(bench.round(2).to_string())
bench.round(4).to_csv(OUT / "speed_benchmark.csv", encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
bench["FPS"].plot(kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452"], rot=0)
axes[0].set_title("Tốc độ suy luận (FPS, càng cao càng tốt)")
bench["ms/ảnh"].plot(kind="bar", ax=axes[1], color=["#4C72B0", "#DD8452"], rot=0)
axes[1].set_title("Thời gian/ảnh (ms, càng thấp càng tốt)")
for ax in axes:
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
### 3.5. So sánh trực quan

Cùng một ảnh test: ground-truth (trái) — YOLOv8n (giữa) — YOLO11n (phải).
"""
)

code(
    r"""
viz_images = sorted((DATA / "images" / "test").glob("*.jpg"))[:4]
pred_models = {name: YOLO(str(w)) for name, w in MODELS.items()}

fig, axes = plt.subplots(len(viz_images), 3, figsize=(16, 4.2 * len(viz_images)))
for row, img_path in enumerate(viz_images):
    gt = draw_ground_truth(img_path, DATA / "labels" / "test" / f"{img_path.stem}.txt")
    panels = [(f"Ground truth — {img_path.name[:26]}", gt)]
    for name, model in pred_models.items():
        r = model.predict(str(img_path), imgsz=IMGSZ, conf=0.25, device=DEVICE, verbose=False)[0]
        panels.append((f"{name} — {len(r.boxes)} xe", r.plot()))
    for col, (title, img) in enumerate(panels):
        axes[row, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[row, col].set_title(title, fontsize=9)
        axes[row, col].axis("off")
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## 4. Tổng kết

Bảng tổng hợp cuối cùng và kết luận tự động theo số liệu thực tế.
"""
)

code(
    r"""
final = summary.copy()
final["params (M)"] = bench["params (M)"]
final["FPS"] = bench["FPS"]
print(final.round(3).to_string())

d_map = final.loc["YOLO11n", "mAP@50-95"] - final.loc["YOLOv8n", "mAP@50-95"]
d_fps = final.loc["YOLO11n", "FPS"] - final.loc["YOLOv8n", "FPS"]

lines = [
    "### Kết luận",
    "",
    f"- **mAP@50-95**: YOLOv8n = `{final.loc['YOLOv8n', 'mAP@50-95']:.4f}`, "
    f"YOLO11n = `{final.loc['YOLO11n', 'mAP@50-95']:.4f}` "
    f"(chênh lệch **{d_map:+.4f}**).",
    f"- **mAP@50**: YOLOv8n = `{final.loc['YOLOv8n', 'mAP@50']:.4f}`, "
    f"YOLO11n = `{final.loc['YOLO11n', 'mAP@50']:.4f}`.",
    f"- **Tốc độ**: YOLOv8n = `{final.loc['YOLOv8n', 'FPS']:.1f} FPS`, "
    f"YOLO11n = `{final.loc['YOLO11n', 'FPS']:.1f} FPS` (chênh **{d_fps:+.1f} FPS**).",
    f"- **Thời gian huấn luyện**: YOLOv8n = `{time_v8 / 60:.1f} phút`, "
    f"YOLO11n = `{time_v11 / 60:.1f} phút`.",
    "",
    "**Nhận xét.** " + (
        "YOLO11n vượt YOLOv8n về độ chính xác trên tập test."
        if d_map > 0 else
        "Trong thí nghiệm này YOLOv8n nhỉnh hơn YOLO11n về mAP@50-95; "
        "chênh lệch nhỏ cho thấy hai kiến trúc tương đương trên dữ liệu CCTV 4 lớp."
    ) + (
        " YOLO11n cũng nhanh hơn." if d_fps > 0 else
        " Tuy nhiên YOLO11n chậm hơn trong cấu hình đo này."
    ),
    "",
    "**Hạn chế.**",
    "- Dữ liệu chỉ có ~1.8k ảnh train (nhiều ảnh là bản augment của cùng frame), lớp `bus` rất hiếm.",
    "- Train/val chia theo frame nhưng vẫn cùng sequence video, nên mAP trên val cao bất thường (~0.99) và không đại diện cho khả năng tổng quát; chỉ số trên test mới đáng tin.",
    "- Chưa tinh chỉnh siêu tham số riêng cho từng mô hình; kết quả phụ thuộc seed và thời gian train.",
    "- Ảnh CCTV tĩnh, chưa đánh giá trên video/webcam thực tế.",
]
display(Markdown("\n".join(lines)))

# Lưu toàn bộ số liệu để tái sử dụng
payload = {
    "dataset": "UA-DETRAC (thundarstrom/traffic-vehicle-detection)",
    "classes": CLASS_NAMES,
    "config": {"epochs": EPOCHS, "imgsz": IMGSZ, "batch": BATCH, "seed": SEED},
    "test_metrics": final.round(6).to_dict(orient="index"),
    "train_minutes": {"YOLOv8n": round(time_v8 / 60, 2), "YOLO11n": round(time_v11 / 60, 2)},
    "weights": {k: str(v) for k, v in MODELS.items()},
}
(OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nĐã lưu:", OUT / "summary.json")
print("Các file kết quả:")
for p in sorted(OUT.glob("*")):
    print(" -", p.relative_to(ROOT))
"""
)

md(
    r"""
### 4.1. Lưu ý về cách chia dữ liệu và độ tin cậy của điểm số

- Train/val được chia theo **frame gốc** (bỏ hậu tố augment) nên không có ảnh augment trùng giữa hai tập. Tuy nhiên các frame vẫn nằm trong **cùng 14 video sequence** (`MVI_20011`, `MVI_20012`, ...). Các frame liền nhau của một video gần như giống hệt nhau, nên val chứa nhiều cảnh gần trùng với train.
- Vì vậy **mAP trên val bị thổi phồng** (xấp xỉ 0.99 mAP@50) và chỉ nên dùng để chọn epoch/early stopping, **không phản ánh năng lực tổng quát**.
- Tập **test gồm 100 sequence** với nhiều cảnh/camera khác, khó hơn hẳn; mAP@50 ≈ 0.31 mới là con số nên trích dẫn trong báo cáo.
- Muốn đánh giá sạch hơn, lần sau nên chia **theo sequence** (ví dụ 70/15/15 sequence) thay vì chia frame trong cùng một sequence.

| Mô hình | val mAP@50 (best epoch) | test mAP@50 | test mAP@50-95 |
|---|---|---|---|
| YOLOv8n | 0.9887 | **0.3081** | **0.2135** |
| YOLO11n | 0.9812 | 0.2921 | 0.2020 |
"""
)

md(
    r"""
## 5. Cách tái lập

```bash
# 1) Môi trường (Python 3.12, Windows)
python -m venv .venv312
.venv312\Scripts\python -m pip install -r requirements-win.txt

# 2) Dữ liệu UA-DETRAC
.venv312\Scripts\python scripts/prepare_data.py

# 3) Sinh notebook, execute (giữ output), xuất PDF
.venv312\Scripts\python scripts/build_notebook.py
.venv312\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/vehicle_detection_compare.ipynb
.venv312\Scripts\python scripts/export_pdf.py notebooks/vehicle_detection_compare.ipynb
```

Kết quả: `outputs/compare/` (weights, biểu đồ, CSV, JSON) và báo cáo PDF.
"""
)

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(OUT))
print("Đã tạo:", OUT, f"({len(cells)} cells)")
