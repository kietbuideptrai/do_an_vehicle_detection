"""Chạy CustomNet (tự train từ đầu) trên ảnh hoặc cả thư mục.

Ví dụ:
    python predict.py --source samples
    python predict.py --source samples/MVI_40855_img00410.jpg --conf 0.3
    python predict.py --source /duong/dan/anh --out ket_qua
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from custom_net import (
    CLASS_NAMES,
    draw_boxes,
    load_image,
    load_model,
    predict_image,
    save_image,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CustomNet inference (UA-DETRAC, 4 classes)")
    parser.add_argument("--weights", default=str(here / "weights" / "CustomNet_UA-DETRAC_best.pt"),
                        help="Đường dẫn file .pt của CustomNet")
    parser.add_argument("--source", required=True,
                        help="Ảnh hoặc thư mục ảnh cần dự đoán")
    parser.add_argument("--out", default=str(here / "outputs"),
                        help="Thư mục lưu ảnh đã vẽ (mặc định ./outputs)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Ngưỡng tin cậy (mặc định 0.25)")
    parser.add_argument("--nms", type=float, default=0.5,
                        help="Ngưỡng IoU cho NMS (mặc định 0.5)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Kích thước đầu vào, phải chia hết cho 8 (mặc định 640)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="Thiết bị chạy (mặc định tự chọn GPU nếu có)")
    parser.add_argument("--no-save", action="store_true", help="Không ghi ảnh kết quả")
    parser.add_argument("--save-txt", action="store_true",
                        help="Ghi thêm file .txt nhãn YOLO (class x_center y_center w h, chuẩn hoá)")
    return parser.parse_args()


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        print("[!] Không có CUDA, chuyển sang CPU.")
        return "cpu"
    return name


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.suffix.lower() in IMG_EXTS)
    raise SystemExit(f"Không tìm thấy đường dẫn: {source}")


def main() -> None:
    args = parse_args()
    if args.imgsz % 8 != 0:
        raise SystemExit("--imgsz phải chia hết cho 8")

    device = pick_device(args.device)
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(
            f"Không thấy file trọng số: {weights}\n"
            "Mặc định là customnet/weights/CustomNet_UA-DETRAC_best.pt; "
            "hoặc truyền --weights /duong/dan/best.pt"
        )

    images = collect_images(Path(args.source))
    if not images:
        raise SystemExit("Không có ảnh nào để chạy.")

    model, ckpt = load_model(weights, device=device)
    names = ckpt.get("names", CLASS_NAMES)
    print(f"Thiết bị: {device} | ảnh: {len(images)} | classes: {names}")

    out_dir = Path(args.out)
    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)

    total = {name: 0 for name in names}
    t_all = 0.0
    for i, path in enumerate(images, 1):
        img = load_image(path)
        t0 = time.perf_counter()
        boxes, scores, classes = predict_image(
            model, img, device=device, conf_thresh=args.conf,
            nms_iou=args.nms, imgsz=args.imgsz,
        )
        ms = (time.perf_counter() - t0) * 1000
        t_all += ms
        for c in classes:
            total[names[int(c)]] += 1

        counts = ", ".join(
            f"{name}={int((classes == k).sum())}"
            for k, name in enumerate(names)
            if (classes == k).any()
        ) or "không phát hiện"
        print(f"[{i}/{len(images)}] {path.name} | {len(boxes)} box | {ms:.0f} ms | {counts}")

        if not args.no_save:
            annotated = draw_boxes(img, boxes, scores, classes, names)
            save_image(out_dir / f"{path.stem}_pred.jpg", annotated)

        if args.save_txt:
            h, w = img.shape[:2]
            lines = []
            for (x1, y1, x2, y2), cls in zip(boxes, classes):
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (out_dir / f"{path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    print("-" * 70)
    print(f"Tổng box theo lớp: {total}")
    print(f"Thời gian TB: {t_all / len(images):.0f} ms/ảnh ({1000 * len(images) / t_all:.1f} FPS)")
    if not args.no_save:
        print(f"Ảnh kết quả: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
