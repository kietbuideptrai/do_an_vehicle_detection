"""Chia dataset Roboflow (chỉ có split train) thành train/val/test.

Dataset `vehicle-detection-by9xs` v3 được export với toàn bộ 9211 ảnh nằm trong
`train/`, không có `valid/` và `test/`. Script này:

1. Đọc toàn bộ nhãn YOLO trong `--source`.
2. Stratify theo **lớp hiếm nhất** có trong ảnh (pickup-van > microbus > bus >
   car > motorbike > truck) để lớp hiếm vẫn xuất hiện đủ trong val/test.
3. Chia theo tỉ lệ (mặc định 80/10/10) và **move** file sang `--dest`.

Chạy:
    python scripts/split_dataset.py
    python scripts/split_dataset.py --source data/train --dest data/vehicle-detection-by9xs-3
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Thứ tự lớp đúng theo data.yaml do Roboflow v3 export.
CLASS_NAMES = ["bus", "car", "microbus", "motorbike", "pickup-van", "truck"]

# Lớp hiếm hơn -> ưu tiên stratify trước.
RARITY_ORDER = [4, 2, 0, 1, 3, 5]  # pickup-van, microbus, bus, car, motorbike, truck


def label_classes(label_path: Path) -> set[int]:
    out: set[int] = set()
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if parts:
            out.add(int(float(parts[0])))
    return out


def distribute(n: int, ratios: list[float]) -> list[int]:
    """Chia n phần tử theo tỉ lệ, dùng largest remainder để tổng không lệch."""
    total = sum(ratios)
    raw = [n * r / total for r in ratios]
    base = [int(x) for x in raw]
    rest = n - sum(base)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - base[i], reverse=True)
    for i in order[:rest]:
        base[i] += 1
    return base


def find_train_dir(here: Path, explicit: str | None, dest: Path) -> Path:
    """Tìm thư mục `train/` (chứa images + labels) của bản tải Roboflow.

    Roboflow đặt dataset vào `data/<dataset>-<version>/train/`, nhưng nếu người
    dùng giải nén tay thì có thể là `data/train/`. Hàm này chấp nhận cả hai,
    và cũng chấp nhận truyền vào thư mục dataset hoặc chính thư mục train.
    """
    if explicit:
        path = Path(explicit).expanduser()
        if (path / "images").is_dir():
            return path
        if (path / "train" / "images").is_dir():
            return path / "train"
        raise SystemExit(f"Không thấy {path}/train/images")

    data = here / "data"
    # Ưu tiên: ngay trong thư mục đích -> bản giải nén tay -> dataset khác.
    candidates = [
        dest / "train",
        data / "train",
        *(p for p in sorted(data.glob("*/train")) if p.parent.name != "subset"),
    ]
    for candidate in candidates:
        if (candidate / "images").is_dir():
            return candidate
    raise SystemExit(
        "Không tìm thấy dữ liệu train. Chạy `make data` trước "
        "(cần ROBOFLOW_API_KEY trong .env)."
    )


def main() -> int:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Chia dataset YOLO thành train/val/test")
    ap.add_argument("--source", help="Thư mục train hoặc thư mục dataset (mặc định: tự tìm)")
    ap.add_argument("--dest", default=str(here / "data" / "vehicle-detection-by9xs-3"))
    ap.add_argument("--ratios", default="0.8,0.1,0.1", help="train,val,test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy", action="store_true", help="Copy thay vì move")
    args = ap.parse_args()

    dest = Path(args.dest).expanduser()
    ratios = [float(x) for x in args.ratios.split(",")]
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit("--ratios phải là 3 số cộng lại bằng 1, ví dụ 0.8,0.1,0.1")

    if (dest / "val" / "images").is_dir() and any((dest / "val" / "images").iterdir()):
        print(f"Dataset đã được chia sẵn tại {dest} — không làm gì thêm.")
        print("Muốn chia lại: xoá thư mục đó rồi chạy lại (dữ liệu gốc cần tải lại).")
        return 0

    src = find_train_dir(here, args.source, dest)
    img_dir, lab_dir = src / "images", src / "labels"
    if not img_dir.is_dir():
        raise SystemExit(f"Không thấy {img_dir}")

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"Không có ảnh trong {img_dir}")

    # Gom nhóm theo lớp hiếm nhất xuất hiện trong ảnh.
    groups: dict[int, list[Path]] = defaultdict(list)
    for img in images:
        classes = label_classes(lab_dir / f"{img.stem}.txt")
        key = next((c for c in RARITY_ORDER if c in classes), -1)  # -1: không có nhãn
        groups[key].append(img)

    rng = random.Random(args.seed)
    splits = ["train", "val", "test"]
    plan: dict[str, list[Path]] = {s: [] for s in splits}
    for key in sorted(groups):
        items = groups[key][:]
        rng.shuffle(items)
        counts = distribute(len(items), ratios)
        cursor = 0
        for split, n in zip(splits, counts):
            plan[split].extend(items[cursor:cursor + n])
            cursor += n

    # Tạo thư mục đích.
    for split in splits:
        (dest / split / "images").mkdir(parents=True, exist_ok=True)
        (dest / split / "labels").mkdir(parents=True, exist_ok=True)

    op = shutil.copy2 if args.copy else shutil.move
    # Roboflow tải thẳng vào `data/<dataset>-<version>`: ảnh train đã nằm đúng
    # chỗ, chỉ cần tách val/test ra, tránh move file lên chính nó.
    in_place = src.resolve() == (dest / "train").resolve()
    moved = Counter()
    for split in splits:
        for img in plan[split]:
            if not (in_place and split == "train"):
                op(img, dest / split / "images" / img.name)
            lab = lab_dir / f"{img.stem}.txt"
            if lab.exists() and not (in_place and split == "train"):
                op(lab, dest / split / "labels" / lab.name)
            moved[split] += 1

    data_yaml = {
        "path": str(dest.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    out = dest / "data.yaml"
    out.write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(f"Nguồn: {src} -> đích: {dest}")
    for split in splits:
        print(f"  {split:5s}: {moved[split]:5d} ảnh")
    print(f"  tổng : {sum(moved.values()):5d} ảnh")
    print(f"data.yaml: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
