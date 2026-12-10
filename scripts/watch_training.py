"""Theo dõi quá trình huấn luyện YOLO ngay trên terminal.

Đọc 2 nguồn do Ultralytics ghi ra:
  - `results.csv`  : metric của các epoch đã xong (cập nhật mỗi epoch).
  - `train_full.log`: thanh tiến độ realtime (cập nhật mỗi batch).

Chạy:
    make watch                                  # theo dõi liên tục (Ctrl+C để thoát)
    python scripts/watch_training.py --once      # xem nhanh 1 lần
    python scripts/watch_training.py --name smoke
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PROGRESS_RE = re.compile(
    r"(\d+)/(\d+)\s+\S+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\d+\s+\d+:\s+(\d+)%\s+.*?"
    r"(\d+)/(\d+)\s+([\d.]+)s/it\s+([\d:]+)<([\d:]+)"
)


def find_run_dir(name: str | None) -> Path:
    """Tìm thư mục lần train: --name, hoặc thư mục có results.csv mới nhất."""
    if name:
        path = ROOT / "outputs" / name
        if not path.is_dir():
            raise SystemExit(f"Không thấy thư mục: {path}")
        return path

    candidates = [
        p for p in (ROOT / "outputs").glob("*")
        if p.is_dir() and (p / "results.csv").exists() and not p.name.startswith("eval")
    ]
    if not candidates:
        raise SystemExit("Chưa có lần train nào trong outputs/. Chạy `make train-smoke` trước.")
    return max(candidates, key=lambda p: (p / "results.csv").stat().st_mtime)


def load_results(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh):
            try:
                rows.append({k: float(v) for k, v in row.items() if k and v not in ("", None)})
            except ValueError:
                continue
    return rows


def read_progress(log_path: Path) -> dict[str, object] | None:
    """Lấy dòng tiến độ mới nhất trong log (tqdm ghi bằng ký tự \\r)."""
    if not log_path.exists():
        return None
    with log_path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 200_000))
        chunk = fh.read().decode("utf-8", errors="ignore")
    for segment in reversed(chunk.split("\r")):
        clean = ANSI_RE.sub("", segment).strip()
        match = PROGRESS_RE.search(clean)
        if match:
            epoch, epochs, pct, batch, total, sec_it, elapsed, remaining = match.groups()
            return {
                "epoch": int(epoch),
                "epochs": int(epochs),
                "pct": int(pct),
                "batch": int(batch),
                "total": int(total),
                "sec_it": float(sec_it),
                "elapsed": elapsed,
                "remaining": remaining,
            }
    return None


def fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render(run_dir: Path, log_path: Path) -> str:
    rows = load_results(run_dir / "results.csv")
    progress = read_progress(log_path)
    lines: list[str] = []
    lines.append(f"Lần train : {run_dir.relative_to(ROOT)}")
    lines.append(f"Log       : {log_path.relative_to(ROOT) if log_path.is_relative_to(ROOT) else log_path}")
    lines.append("")

    if rows:
        best = max(rows, key=lambda r: r.get("metrics/mAP50(B)", 0.0))
        epochs_done = int(rows[-1]["epoch"])
        lines.append(
            f"Đã xong   : {epochs_done} epoch | tốt nhất: epoch {int(best['epoch'])} "
            f"(mAP50 {fmt(best.get('metrics/mAP50(B)'))})"
        )
        lines.append("")
        header = (
            f"{'ep':>4} {'box':>7} {'cls':>7} {'dfl':>7} | "
            f"{'P':>6} {'R':>6} {'mAP50':>6} {'mAP50-95':>8} | {'lr':>9} {'phút':>6}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for row in rows[-12:]:
            lr = row.get("lr/pg0")
            lines.append(
                f"{int(row['epoch']):>4} {fmt(row.get('train/box_loss')):>7} "
                f"{fmt(row.get('train/cls_loss')):>7} {fmt(row.get('train/dfl_loss')):>7} | "
                f"{fmt(row.get('metrics/precision(B)')):>6} "
                f"{fmt(row.get('metrics/recall(B)')):>6} "
                f"{fmt(row.get('metrics/mAP50(B)')):>6} "
                f"{fmt(row.get('metrics/mAP50-95(B)')):>8} | "
                f"{fmt(lr, 6):>9} {row.get('time', 0) / 60:>6.1f}"
            )
        if len(rows) > 12:
            lines.append(f"... (ẩn {len(rows) - 12} epoch cũ; tất cả nằm trong results.csv)")
    else:
        lines.append("Chưa có epoch nào xong — results.csv sẽ xuất hiện sau epoch đầu tiên.")

    lines.append("")
    if progress:
        lines.append(
            f"Đang chạy : epoch {progress['epoch']}/{progress['epochs']} — "
            f"{progress['pct']}% ({progress['batch']}/{progress['total']} batch), "
            f"{progress['sec_it']:.1f} s/batch, epoch này đã chạy {progress['elapsed']}, "
            f"còn ~{progress['remaining']}"
        )
    else:
        lines.append("Không thấy thanh tiến độ — train có thể đã dừng hoặc log chưa cập nhật.")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Theo dõi tiến độ train YOLO")
    parser.add_argument("--name", help="Tên thư mục trong outputs/ (mặc định: mới nhất)")
    parser.add_argument("--log", help="Đường dẫn log (mặc định: logs/train_full.log)")
    parser.add_argument("--interval", type=float, default=10, help="Giây giữa các lần cập nhật")
    parser.add_argument("--once", action="store_true", help="In 1 lần rồi thoát")
    parser.add_argument("--follow", action="store_true", help="Theo dõi liên tục (mặc định nếu không --once)")
    args = parser.parse_args()

    run_dir = find_run_dir(args.name)
    if args.log:
        log_path = Path(args.log).expanduser()
    elif args.name:
        log_path = ROOT / "logs" / f"train_{args.name}.log"
    else:
        log_path = ROOT / "logs" / "train_full.log"

    follow = args.follow or not args.once
    try:
        while True:
            text = render(run_dir, log_path)
            if sys.stdout.isatty():
                sys.stdout.write("\x1b[2J\x1b[H")
            print(text, flush=True)
            if not follow:
                break
            print(f"\n(cập nhật mỗi {args.interval:g}s — Ctrl+C để thoát)", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nĐã dừng theo dõi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
