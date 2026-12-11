"""Đo FPS của một weights YOLO trên tập test — cùng máy, cùng imgsz.

Chạy:
    python scripts/benchmark_fps.py --weights outputs/yolo11s_640/weights/best.pt
    python scripts/benchmark_fps.py --weights outputs/v8s_640/weights/best.pt --n 300

Kết quả in ra màn hình và lưu `outputs/eval/<tên lần train>/fps.json`:
  - `fps_end_to_end`: số ảnh/giây tính cả đọc ảnh, preprocess, inference, postprocess
    (giống cách đo FPS khi chạy demo thực tế).
  - `fps_inference`: chỉ tính lượt forward của mạng (1000 / ms inference trung bình),
    dùng khi muốn so tốc độ thuần của kiến trúc.

Lưu ý: FPS phụ thuộc GPU và batch size. Chỉ so sánh khi chạy **cùng máy, cùng batch**;
luôn ghi lại cấu hình trong báo cáo.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vehicle_detection.config import CONFIG  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def infer_run_name(weights: str) -> str:
    parts = Path(weights).parts
    if "outputs" in parts:
        idx = parts.index("outputs")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return Path(weights).stem


def test_images(data_yaml: Path, split: str) -> list[Path]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    split_dir = Path(cfg.get(split) or cfg.get("val"))
    if not split_dir.is_absolute():
        split_dir = data_yaml.parent / split_dir
    images = sorted(p for p in split_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"Không có ảnh trong {split_dir}")
    return images


def pick_evenly(items: list[Path], count: int) -> list[Path]:
    if count <= 0 or count >= len(items):
        return items
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Đo FPS YOLO trên tập test")
    parser.add_argument("--weights", default="auto")
    parser.add_argument("--data", default=None)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=CONFIG.imgsz)
    parser.add_argument("--device", default=CONFIG.device)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--n", type=int, default=200, help="Số ảnh đem đo (0 = toàn bộ)")
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    data_yaml = CONFIG.find_data_yaml(args.data)
    weights = CONFIG.resolve_weights(args.weights)
    run_name = infer_run_name(weights)
    images = pick_evenly(test_images(data_yaml, args.split), args.n)
    if len(images) <= args.warmup:
        raise SystemExit(f"Cần nhiều hơn {args.warmup} ảnh để warmup + đo.")

    print(f"Weights : {weights}")
    print(f"Data    : {data_yaml} ({args.split})")
    print(f"Đo      : {len(images)} ảnh, batch {args.batch}, imgsz {args.imgsz}, device {args.device}")
    model = YOLO(weights)

    # Warmup: lần đầu tiên còn cấp phát bộ nhớ, không tính vào kết quả.
    model.predict(
        source=[str(p) for p in images[: args.warmup]],
        imgsz=args.imgsz,
        device=args.device,
        batch=args.batch,
        verbose=False,
    )

    measured = images[args.warmup :]
    start = time.perf_counter()
    results = model.predict(
        source=[str(p) for p in measured],
        imgsz=args.imgsz,
        device=args.device,
        batch=args.batch,
        verbose=False,
    )
    wall = time.perf_counter() - start

    inference = [float(r.speed["inference"]) for r in results]
    preprocess = [float(r.speed["preprocess"]) for r in results]
    postprocess = [float(r.speed["postprocess"]) for r in results]
    summary = {
        "weights": str(weights),
        "split": args.split,
        "images": len(measured),
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "fps_end_to_end": round(len(measured) / wall, 2),
        "ms_per_image_end_to_end": round(wall / len(measured) * 1000, 2),
        "fps_inference": round(1000 / statistics.mean(inference), 2),
        "ms_inference": round(statistics.mean(inference), 2),
        "ms_preprocess": round(statistics.mean(preprocess), 2),
        "ms_postprocess": round(statistics.mean(postprocess), 2),
    }

    out_dir = CONFIG.output_dir / "eval" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fps.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| Cách đo | FPS | ms/ảnh |")
    print("|---|---|---|")
    print(
        f"| End-to-end (đọc + pre + infer + post) | **{summary['fps_end_to_end']}** "
        f"| {summary['ms_per_image_end_to_end']} |"
    )
    print(f"| Chỉ inference | {summary['fps_inference']} | {summary['ms_inference']} |")
    print(f"\nĐã lưu: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
