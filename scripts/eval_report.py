"""Đánh giá weights và xuất bảng metric theo từng lớp.

Chạy:
    python scripts/eval_report.py                 # tập test (mặc định)
    python scripts/eval_report.py --split val
    make eval-report

Kết quả:
    outputs/eval/<split>_per_class.csv
    outputs/eval/<split>_summary.json
    + bảng markdown in ra màn hình, dán trực tiếp vào docs/RESULTS.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ultralytics import YOLO  # noqa: E402

from vehicle_detection.config import CONFIG  # noqa: E402


def infer_run_name(weights: str) -> str:
    """Lấy tên lần train từ đường dẫn weights (outputs/<tên>/weights/best.pt)."""
    parts = Path(weights).parts
    if "outputs" in parts:
        idx = parts.index("outputs")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return Path(weights).stem


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá YOLO và xuất metric theo lớp")
    parser.add_argument("--weights", default="auto")
    parser.add_argument("--data", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=CONFIG.imgsz)
    parser.add_argument("--device", default=CONFIG.device)
    parser.add_argument(
        "--out",
        default=None,
        help="Thư mục lưu kết quả (mặc định: outputs/eval/<tên lần train>)",
    )
    args = parser.parse_args()

    data_yaml = CONFIG.find_data_yaml(args.data)
    weights = CONFIG.resolve_weights(args.weights)
    run_name = infer_run_name(weights)
    out_dir = Path(args.out).expanduser() if args.out else CONFIG.output_dir / "eval" / run_name
    print(f"Weights : {weights}")
    print(f"Data    : {data_yaml}")
    print(f"Split   : {args.split}")
    print(f"Run     : {run_name} -> {out_dir}")

    model = YOLO(weights)
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        project=str(out_dir),
        name=args.split,
        exist_ok=True,
    )

    box = metrics.box
    names = model.names  # dict hoặc list, đều truy cập được bằng chỉ số lớp
    rows: list[dict[str, object]] = []
    for idx, class_id in enumerate(box.ap_class_index):
        p = float(box.p[idx])
        r = float(box.r[idx])
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        rows.append(
            {
                "class": str(names[int(class_id)]),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "map50": round(float(box.ap50[idx]), 4),
                "map50_95": round(float(box.maps[idx]), 4),
            }
        )

    mp, mr, map50, map95 = (float(x) for x in box.mean_results())
    summary = {
        "weights": str(weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "f1": round(2 * mp * mr / (mp + mr), 4) if (mp + mr) else 0.0,
        "map50": round(map50, 4),
        "map50_95": round(map95, 4),
        "per_class": rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.split}_per_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["class", "precision", "recall", "f1", "map50", "map50_95"])
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / f"{args.split}_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |")
    print("|---|---|---|---|---|---|")
    print(
        f"| **all** | {summary['precision']:.3f} | {summary['recall']:.3f} | "
        f"{summary['f1']:.3f} | **{summary['map50']:.3f}** | {summary['map50_95']:.3f} |"
    )
    for row in rows:
        print(
            f"| {row['class']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['map50']:.3f} | {row['map50_95']:.3f} |"
        )
    print(f"\nĐã lưu: {csv_path}\n        {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
