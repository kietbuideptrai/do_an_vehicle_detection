"""Tải và chuẩn hoá dataset UA-DETRAC (CCTV giao thông) từ Hugging Face.

Nguồn: https://huggingface.co/datasets/thundarstrom/traffic-vehicle-detection
- Ảnh 640x640, nhãn YOLO, 4 lớp phương tiện: car / bus / truck / van.
- Repo gốc đặt tên lớp trong data.yaml là [car, bus, truck, van] nhưng nhãn thực tế
  lại đánh số 0=bus, 1=car, 2=truck, 3=van (kiểm chứng bằng phân bố lớp khớp README:
  car ~82.5%, truck ~7.5%, van ~8.4%, bus ~1.6%). Script này đánh lại số cho khớp
  thứ tự car, bus, truck, van.
- Ảnh train gồm nhiều bản augment của cùng một frame gốc (hậu tố `_jpg.rf.<hash>`),
  nên khi chia train/val phải chia theo *frame gốc* để tránh rò rỉ dữ liệu.

Chạy:  python customnet/prepare_data.py
Kết quả: data/ua-detrac/{images,labels}/{train,val,test} + data/ua-detrac/data.yaml
"""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "thundarstrom/traffic-vehicle-detection"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "ua-detrac"

# nhãn gốc -> nhãn mới (car, bus, truck, van)
REMAP = {1: 0, 0: 1, 2: 2, 3: 3}
NAMES = ["car", "bus", "truck", "van"]
FRAME_RE = re.compile(r"^(.*?)_jpg\.rf\.[0-9a-f]+$")


def list_dir(path: str) -> list[dict]:
    """Liệt kê toàn bộ file trong một thư mục của repo HF (có phân trang)."""
    url = f"{API}/{path}"
    out: list[dict] = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "vehicle-detection-demo"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            out.extend(json.loads(resp.read()))
            link = resp.headers.get("Link", "")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else ""
    return out


def download(url: str, dest: Path) -> None:
    """Tải 1 file, tự thử lại khi gặp 429/5xx hoặc lỗi mạng."""
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(8):
        try:
            # Giãn nhịp để tránh bị Hugging Face giới hạn 429.
            time.sleep(0.15 + random.random() * 0.15)
            req = urllib.request.Request(url, headers={"User-Agent": "vehicle-detection-demo"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < 7:
                time.sleep(min(2**attempt, 30) + random.random() * 2)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            if attempt < 7:
                time.sleep(min(2**attempt, 30) + random.random() * 2)
                continue
            raise
    raise RuntimeError(f"Không tải được {url}: {last_error}")


def frame_key(stem: str) -> str:
    match = FRAME_RE.match(stem)
    return match.group(1) if match else stem


def main() -> None:
    random.seed(42)

    print("Đang liệt kê file trên Hugging Face ...")
    train_images = list_dir("train/images")
    train_labels = {Path(e["path"]).stem: e["path"] for e in list_dir("train/labels")}
    test_images = list_dir("test/images")
    test_labels = {Path(e["path"]).stem: e["path"] for e in list_dir("test/labels")}

    # Chỉ giữ ảnh có nhãn tương ứng.
    train_pairs = [e for e in train_images if Path(e["path"]).stem in train_labels]
    test_pairs = [e for e in test_images if Path(e["path"]).stem in test_labels]
    print(f"Train: {len(train_pairs)} ảnh có nhãn / {len(train_images)} ảnh")
    print(f"Test : {len(test_pairs)} ảnh có nhãn / {len(test_images)} ảnh")

    # Chia train/val theo frame gốc để tránh rò rỉ do augment.
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in train_pairs:
        groups[frame_key(Path(entry["path"]).stem)].append(entry)
    keys = sorted(groups)
    random.shuffle(keys)
    n_val = max(1, round(len(keys) * 0.15))
    val_keys = set(keys[:n_val])
    print(f"Frame gốc train: {len(keys)} -> {len(keys) - n_val} train / {n_val} val")

    splits: dict[str, list[tuple[dict, str]]] = {"train": [], "val": [], "test": []}
    for key, entries in groups.items():
        split = "val" if key in val_keys else "train"
        splits[split].extend((e, train_labels[Path(e["path"]).stem]) for e in entries)
    splits["test"].extend((e, test_labels[Path(e["path"]).stem]) for e in test_pairs)

    DEST.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path]] = []
    for split, pairs in splits.items():
        for entry, label_path in pairs:
            name = Path(entry["path"]).name
            jobs.append((f"{RAW}/{entry['path']}", DEST / "images" / split / name))
            jobs.append((f"{RAW}/{label_path}", DEST / "labels" / split / f"{Path(name).stem}.txt"))

    print(f"Tải {len(jobs)} file (bỏ qua file đã có) ...")
    done = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(download, url, dest) for url, dest in jobs]
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 250 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)}")

    # Đánh lại số lớp và thống kê.
    # Nhãn gốc: 1=car chiếm đa số. Nhãn sau remap: 0=car chiếm đa số.
    # Dùng quy tắc này để không remap 2 lần khi chạy lại script.
    raw_counts: Counter[int] = Counter()
    for label in (DEST / "labels").rglob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5 and parts[0].isdigit():
                raw_counts[int(parts[0])] += 1
    already_remapped = raw_counts[0] > raw_counts[1]
    if already_remapped:
        print("Nhãn đã được đánh lại số trước đó -> bỏ qua bước remap.")

    class_counts: Counter[int] = Counter()
    bad_lines = 0
    for label in (DEST / "labels").rglob("*.txt"):
        lines = []
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                if line.strip():
                    bad_lines += 1
                continue
            cls = int(float(parts[0]))
            if cls not in REMAP:
                bad_lines += 1
                continue
            if not already_remapped:
                cls = REMAP[cls]
            class_counts[cls] += 1
            lines.append(" ".join([str(cls), *parts[1:]]))
        if not already_remapped:
            label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    data = {
        "path": str(DEST.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(NAMES),
        "names": {i: n for i, n in enumerate(NAMES)},
    }
    yaml_text = "\n".join(
        [
            f"path: {data['path']}",
            f"train: {data['train']}",
            f"val: {data['val']}",
            f"test: {data['test']}",
            f"nc: {data['nc']}",
            "names:",
            *[f"  {i}: {n}" for i, n in data["names"].items()],
            "",
        ]
    )
    (DEST / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("\nHoàn tất:", DEST)
    for split in splits:
        n_img = len(list((DEST / "images" / split).glob("*.jpg")))
        n_lbl = len(list((DEST / "labels" / split).glob("*.txt")))
        print(f"  {split:5s}: {n_img:5d} ảnh, {n_lbl:5d} nhãn")
    print("  Box theo lớp:", {NAMES[k]: v for k, v in sorted(class_counts.items())})
    if bad_lines:
        print(f"  Bỏ qua {bad_lines} dòng nhãn không hợp lệ")


if __name__ == "__main__":
    sys.exit(main())
