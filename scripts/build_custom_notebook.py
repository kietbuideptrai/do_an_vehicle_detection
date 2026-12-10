"""Sinh notebook cho thực nghiệm CustomNet (detector CNN tự viết, from scratch).

Cách dùng:
    python scripts/build_custom_notebook.py

Notebook sinh ra: notebooks/custom_detector_from_scratch.ipynb
Toàn bộ định nghĩa (dataset, model, loss, mAP, train) lấy trực tiếp từ
scripts/custom_detector.py và tách thành cell theo marker `# %%`.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "custom_detector.py"
OUT = ROOT / "notebooks" / "custom_detector_from_scratch.ipynb"


def split_module(text: str):
    """Tách source thành [(kind, content)] theo marker `# %%`."""
    cells = []
    buf = []
    kind = "code"

    def flush():
        nonlocal buf
        content = "\n".join(buf).strip("\n")
        if content.strip():
            cells.append((kind, content))
        buf = []

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            continue
        if kind == "markdown" and line.startswith("#"):
            line = line[1:]
            if line.startswith(" "):
                line = line[1:]
        buf.append(line)
    flush()
    return cells


def main() -> None:
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip("\n")))

    md(
        """
# CustomNet — detector CNN tự viết từ đầu (không dùng YOLO, không pretrained)

Notebook này huấn luyện **một mô hình phát hiện phương tiện do đồ án tự thiết kế** trên
UA-DETRAC (4 lớp `car`, `bus`, `truck`, `van`). Khác với thực nghiệm YOLO trước đó:

- **Không dùng YOLO**, không gọi `ultralytics` để train.
- **Không nạp bất kỳ trọng số pretrained nào** (không COCO, không ImageNet).
- Toàn bộ backbone, head, hàm loss, decode và mAP đều viết trong notebook.

Kiến trúc: CNN anchor-free một mức đặc trưng (stride 8), dự đoán heatmap 4 lớp +
kích thước + offset; huấn luyện bằng focal loss + L1, suy luận bằng peak + NMS.
"""
    )

    # Chèn phần định nghĩa từ module, giữ nguyên thứ tự.
    module_cells = split_module(SRC.read_text(encoding="utf-8"))

    # EDA được chèn ngay trước mục "2. Kiến trúc CustomNet".
    eda_md = """
## 1.1. Khám phá dữ liệu (EDA)

Thống kê số ảnh/box theo split và xem vài ảnh train kèm ground-truth.
"""
    eda_code = r"""
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from collections import Counter

rows = []
for split in ["train", "val", "test"]:
    imgs = sorted((DATA / "images" / split).glob("*.jpg"))
    counts = Counter()
    n_boxes = 0
    for p in imgs:
        lbl = DATA / "labels" / split / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                counts[int(parts[0])] += 1
                n_boxes += 1
    rows.append(
        {
            "split": split,
            "images": len(imgs),
            "boxes": n_boxes,
            **{CLASS_NAMES[k]: counts[k] for k in range(NUM_CLASSES)},
        }
    )

split_df = pd.DataFrame(rows)
print(split_df.to_string(index=False))
print(f"\nTổng bounding box: {split_df['boxes'].sum():,}")

totals = split_df[CLASS_NAMES].sum()
fig, ax = plt.subplots(figsize=(6.5, 3.6))
bars = ax.bar(CLASS_NAMES, totals.values, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
for b, v in zip(bars, totals.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
ax.set_title("Số bounding box theo lớp (train + val + test)")
ax.set_ylabel("Số box")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

ds_eda = VehicleDataset("train")
fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
for ax, p in zip(axes, ds_eda.paths[:4]):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    boxes, labels = ds_eda._read_labels(w, h, p)
    for (x1, y1, x2, y2), c in zip(boxes, labels):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(
            img, CLASS_NAMES[int(c)], (int(x1), max(12, int(y1) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
        )
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(p.name[:24], fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.show()
"""

    inserted_eda = False
    for kind, content in module_cells:
        if kind == "markdown" and "## 2. Kiến trúc CustomNet" in content:
            md(eda_md)
            code(eda_code)
            inserted_eda = True
        cells.append(nbf.v4.new_markdown_cell(content) if kind == "markdown" else nbf.v4.new_code_cell(content))
    assert inserted_eda, "Không tìm thấy mục '## 2. Kiến trúc CustomNet' để chèn EDA"

    md(
        """
## 5. Huấn luyện CustomNet

Huấn luyện **từ đầu** (random init), 40 epoch, batch 8, AdamW + cosine + AMP.
Val dùng mAP@50 để chọn checkpoint và early stopping (patience 12).
"""
    )
    code(
        r"""
OUT = ROOT / "outputs" / "custom"
RUN = OUT / "customnet"

model, meta, history = train_model(
    "customnet",
    width=(32, 64, 128, 192),
    epochs=40,
    batch_size=8,
    lr=2e-3,
    out_dir=RUN,
    seed=0,
    patience=12,
)
print()
print(meta)
"""
    )

    md("### 5.1. Đường cong huấn luyện")
    code(
        r"""
hist = pd.DataFrame(history)

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
axes[0].plot(hist["epoch"], hist["loss"], label="total", lw=2)
axes[0].plot(hist["epoch"], hist["loss_hm"], label="heatmap")
axes[0].plot(hist["epoch"], hist["loss_wh"], label="wh")
axes[0].set_title("Loss train")
axes[0].set_xlabel("epoch")
axes[0].grid(alpha=0.3)
axes[0].legend()

axes[1].plot(hist["epoch"], hist["val_mAP50"], color="#c44e52", lw=2)
axes[1].set_title("Val mAP@50 (dùng chọn checkpoint)")
axes[1].set_xlabel("epoch")
axes[1].grid(alpha=0.3)

axes[2].plot(hist["epoch"], hist["minutes"], color="#55a868", lw=2)
axes[2].set_title("Thời gian tích luỹ (phút)")
axes[2].set_xlabel("epoch")
axes[2].grid(alpha=0.3)
plt.tight_layout()
fig.savefig(OUT / "training_curves.png", dpi=140, bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
## 6. Đánh giá trên tập test

Tập test có 971 ảnh thuộc 100 sequence, khó hơn val (val dùng chung sequence với train).
Chỉ số dưới đây là kết quả thật của CustomNet, không qua pretrained.
"""
    )
    code(
        r"""
test_ds = VehicleDataset("test", augment=False)
test_loader = DataLoader(
    test_ds, batch_size=8, shuffle=False, num_workers=0,
    pin_memory=True, collate_fn=collate_fn,
)

ckpt = torch.load(RUN / "best.pt", map_location="cuda", weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()

test_m = evaluate(model, test_loader, "cuda", iou_thrs=np.arange(0.5, 1.0, 0.05))
print(f"Test mAP@50    : {test_m['mAP@50']:.4f}")
print(f"Test mAP@50-95 : {test_m['mAP@50-95']:.4f}")
print(f"Precision      : {test_m['precision']:.4f}")
print(f"Recall         : {test_m['recall']:.4f}")
print(f"F1             : {test_m['f1']:.4f}")

test_row = {
    "model": "CustomNet (from scratch)",
    "precision": test_m["precision"],
    "recall": test_m["recall"],
    "f1": test_m["f1"],
    "mAP@50": test_m["mAP@50"],
    "mAP@50-95": test_m["mAP@50-95"],
    "params (M)": meta["params"] / 1e6,
}
print()
print(pd.DataFrame([test_row]).round(4).to_string(index=False))
"""
    )

    md("### 6.1. AP theo từng lớp, đường cong PR và ma trận nhầm lẫn")
    code(
        r"""
per_class = pd.DataFrame(
    [
        {
            "class": name,
            "AP@50": test_m["ap_per_class"].get(name, float("nan")),
            "AP@50-95": float(np.nanmean(test_m["aps"][i])) if not np.isnan(test_m["aps"][i]).all() else float("nan"),
        }
        for i, name in enumerate(CLASS_NAMES)
    ]
)
print(per_class.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for i, name in enumerate(CLASS_NAMES):
    rec, prec = pr_curve(test_m["preds"], test_m["gts"], i)
    axes[0].plot(rec, prec, label=f"{name} (AP50={test_m['aps'][i, 0]:.3f})")
axes[0].set_xlabel("Recall")
axes[0].set_ylabel("Precision")
axes[0].set_title("Precision–Recall @ IoU=0.5")
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1.02)
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

cm = confusion_matrix(test_m["preds"], test_m["gts"])
axes[1].imshow(cm, cmap="Blues")
axes[1].set_xticks(range(NUM_CLASSES + 1), CLASS_NAMES + ["background"], rotation=30)
axes[1].set_yticks(range(NUM_CLASSES + 1), CLASS_NAMES + ["background"])
axes[1].set_xlabel("Dự đoán")
axes[1].set_ylabel("Ground truth")
axes[1].set_title("Confusion matrix (conf≥0.25, IoU≥0.5)")
for i in range(NUM_CLASSES + 1):
    for j in range(NUM_CLASSES + 1):
        axes[1].text(
            j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )
plt.tight_layout()
fig.savefig(OUT / "per_class_pr_confusion.png", dpi=140, bbox_inches="tight")
plt.show()
"""
    )

    md("### 6.2. Tốc độ suy luận (end-to-end)")
    code(
        r"""
speed_imgs = [test_ds[i][0] for i in range(100)]

with torch.no_grad():
    for x in speed_imgs[:3]:
        out = model(x[None].to("cuda"))
        decode_predictions(out[0])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x in speed_imgs:
        out = model(x[None].to("cuda"))
        decode_predictions(out[0])
    torch.cuda.synchronize()

ms_per_img = (time.perf_counter() - t0) / len(speed_imgs) * 1000
print(f"{ms_per_img:.2f} ms/ảnh | {1000 / ms_per_img:.1f} FPS (batch=1, gồm decode + NMS)")
"""
    )

    md("### 6.3. So sánh trực quan ground-truth và dự đoán")
    code(
        r"""
fig, axes = plt.subplots(4, 2, figsize=(11, 17))
for row, p in enumerate(test_ds.paths[:4]):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    boxes, labels = test_ds._read_labels(w, h, p)

    gt = img.copy()
    for (x1, y1, x2, y2), c in zip(boxes, labels):
        cv2.rectangle(gt, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(gt, CLASS_NAMES[int(c)], (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    x = test_ds[row][0][None].to("cuda")
    with torch.no_grad():
        out = model(x)
    pb, ps, pc = decode_predictions(out[0], conf_thresh=0.25)
    pred = img.copy()
    for b, s, c in zip(pb.cpu().numpy(), ps.cpu().numpy(), pc.cpu().numpy()):
        cv2.rectangle(pred, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
        cv2.putText(pred, f"{CLASS_NAMES[int(c)]} {s:.2f}", (int(b[0]), max(12, int(b[1]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    axes[row, 0].imshow(cv2.cvtColor(gt, cv2.COLOR_BGR2RGB))
    axes[row, 0].set_title("Ground truth")
    axes[row, 0].axis("off")
    axes[row, 1].imshow(cv2.cvtColor(pred, cv2.COLOR_BGR2RGB))
    axes[row, 1].set_title(f"CustomNet — {len(pb)} dự đoán")
    axes[row, 1].axis("off")
plt.tight_layout()
fig.savefig(OUT / "predictions.png", dpi=130, bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
## 7. So sánh với baseline YOLO (chỉ tham khảo)

CustomNet được train **from scratch**; hai mô hình YOLO bên dưới dùng pretrained COCO.
Đây không phải so sánh công bằng tuyệt đối, nhưng cho thấy khoảng cách giữa một CNN
nhỏ tự viết và kiến trúc YOLO hiện đại.
"""
    )
    code(
        r"""
comp_rows = [test_row]
base_csv = ROOT / "outputs" / "compare" / "test_metrics.csv"
bench_csv = ROOT / "outputs" / "compare" / "speed_benchmark.csv"

if base_csv.exists():
    base = pd.read_csv(base_csv, index_col=0)
    bench = pd.read_csv(bench_csv, index_col=0) if bench_csv.exists() else None
    for name, r in base.iterrows():
        row = {
            "model": name,
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "mAP@50": r["mAP@50"],
            "mAP@50-95": r["mAP@50-95"],
            "params (M)": float(bench.loc[name, "params (M)"]) if bench is not None and name in bench.index else float("nan"),
        }
        comp_rows.append(row)

comp = pd.DataFrame(comp_rows)
print(comp.round(4).to_string(index=False))
"""
    )

    md("## 8. Kết luận và lưu kết quả")
    code(
        r"""
yolo_best = None
if base_csv.exists():
    yolo_best = float(pd.read_csv(base_csv, index_col=0)["mAP@50"].max())

lines = [
    "### Kết luận",
    "",
    f"- **CustomNet** (tự viết, {meta['params'] / 1e6:.2f}M tham số, from scratch): "
    f"test mAP@50 = `{test_m['mAP@50']:.4f}`, mAP@50-95 = `{test_m['mAP@50-95']:.4f}`, "
    f"F1 = `{test_m['f1']:.4f}`, `{ms_per_img:.1f} ms/ảnh`.",
]
if yolo_best is not None:
    lines += [
        f"- Baseline YOLO tốt nhất (pretrained COCO) đạt test mAP@50 = `{yolo_best:.4f}`. "
        f"CustomNet thấp hơn `{yolo_best - test_m['mAP@50']:.4f}` — hợp lý vì mô hình nhỏ, "
        "không pretrained và chỉ có ~1.5k ảnh train.",
    ]
lines += [
    f"- Theo lớp: `car` AP50 = `{test_m['ap_per_class'].get('car', float('nan')):.4f}` (tốt nhất), "
    f"`truck` = `{test_m['ap_per_class'].get('truck', float('nan')):.4f}`, "
    f"`van` = `{test_m['ap_per_class'].get('van', float('nan')):.4f}`, "
    f"`bus` = `{test_m['ap_per_class'].get('bus', float('nan')):.4f}` (gần như không học được do chỉ có 217 box).",
    f"- Val mAP@50 = `{meta['val_mAP50']:.4f}` nhưng test chỉ `{test_m['mAP@50']:.4f}`: "
    "val dùng chung 14 sequence video với train nên bị thổi phồng; chỉ số test mới đáng tin.",
    "- Ưu điểm: kiến trúc nhỏ (~1.2M tham số), minh bạch, không phụ thuộc YOLO/pretrained, dễ chỉnh sửa.",
    "- Hạn chế: độ chính xác còn thấp so với YOLO; một mức đặc trưng stride 8 nên khó phát hiện xe rất nhỏ; "
    "chưa dùng multi-scale/FPN, EMA hay mosaic augmentation.",
]
display(Markdown("\n".join(lines)))

pd.DataFrame([test_row]).to_csv(OUT / "test_metrics.csv", index=False)
per_class.to_csv(OUT / "per_class_metrics.csv", index=False)
hist.to_csv(RUN / "history.csv", index=False)

summary = {
    "model": "CustomNet (from scratch, no pretrained)",
    "architecture": "CNN anchor-free stride 8: heatmap + wh + offset",
    "dataset": "UA-DETRAC (thundarstrom/traffic-vehicle-detection)",
    "classes": CLASS_NAMES,
    "train_config": meta,
    "test_metrics": {
        "precision": test_m["precision"],
        "recall": test_m["recall"],
        "f1": test_m["f1"],
        "mAP@50": test_m["mAP@50"],
        "mAP@50-95": test_m["mAP@50-95"],
        "ms_per_image": ms_per_img,
        "FPS": 1000 / ms_per_img,
    },
    "per_class": per_class.to_dict(orient="records"),
    "weights": str(RUN / "best.pt"),
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nĐã lưu:", OUT)
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print(" -", p.relative_to(ROOT))
"""
    )

    md(
        """
## 9. Cách tái lập

```bash
# 1) Môi trường (Python 3.12, Windows)
python -m venv .venv312
.venv312\\Scripts\\python -m pip install -r requirements-win.txt

# 2) Dữ liệu UA-DETRAC
.venv312\\Scripts\\python scripts/prepare_data.py

# 3) Sinh notebook, execute (giữ output), xuất PDF
.venv312\\Scripts\\python scripts/build_custom_notebook.py
.venv312\\Scripts\\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/custom_detector_from_scratch.ipynb
.venv312\\Scripts\\python scripts/export_pdf.py notebooks/custom_detector_from_scratch.ipynb
```

Trọng số: `outputs/custom/customnet/best.pt`; số liệu: `outputs/custom/*.csv|json`.
"""
    )

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3.12 (venv312)",
            "language": "python",
            "name": "venv312",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"Đã tạo: {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
