"""Lưu "bằng chứng" của một lần train vào docs/experiments/ để đưa vào báo cáo.

Sao chép các file nhỏ, cần cho việc kiểm chứng:
  - args.yaml, results.csv (siêu tham số + metric từng epoch)
  - biểu đồ: results.png, confusion_matrix*, PR/F1 curve, labels.jpg
  - train.log đã lọc bỏ thanh tiến độ (giữ lệnh chạy + môi trường + tóm tắt epoch)
  - kết quả eval trên test nếu đã chạy `make eval-report`
  - run.json: commit git, phiên bản thư viện, checksum weights, epoch tốt nhất
  - README.md: bảng tóm tắt để dán/nộp kèm báo cáo

Không sao chép weights (quá nặng) — chỉ ghi kích thước + SHA-256.

Chạy:
    make save-run
    python yolov8/save_run.py --name vehicle_yolov8n
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

SMALL_ARTIFACTS = [
    "args.yaml",
    "results.csv",
    "results.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "PR_curve.png",
    "P_curve.png",
    "R_curve.png",
    "F1_curve.png",
    "labels.jpg",
    "labels_correlogram.jpg",
    "val_batch0_pred.jpg",
    "val_batch0_labels.jpg",
]


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_results(path: Path) -> list[dict[str, float]]:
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


def decode_log_text(raw: bytes) -> str:
    """Giải mã log: PowerShell `Tee-Object` trên Windows ghi UTF-16, Linux ghi UTF-8."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="ignore")
    if len(raw) > 1 and raw[1] == 0:  # UTF-16LE không BOM (ký tự ASCII + byte 0)
        return raw.decode("utf-16-le", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def clean_log(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    raw = decode_log_text(src.read_bytes())
    lines = []
    for segment in raw.replace("\r", "\n").split("\n"):
        line = ANSI_RE.sub("", segment).rstrip()
        if not line.strip():
            continue
        if "s/it" in line or "it/s" in line:
            continue
        lines.append(line.replace(str(ROOT), "<repo>"))
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "?"


def main() -> int:
    parser = argparse.ArgumentParser(description="Lưu bằng chứng train vào docs/experiments/")
    parser.add_argument("--name", default="vehicle_yolov8n", help="Tên thư mục trong outputs/")
    parser.add_argument("--log", help="Log gốc (mặc định: logs/train_<name>.log hoặc train_full.log)")
    parser.add_argument("--dest", default=str(ROOT / "docs" / "experiments"))
    parser.add_argument("--force", action="store_true", help="Ghi đè thư mục đã có")
    args = parser.parse_args()

    run_dir = ROOT / "outputs" / args.name
    if not run_dir.is_dir():
        raise SystemExit(f"Không thấy thư mục train: {run_dir}")

    if args.log:
        log_path: Path | None = Path(args.log).expanduser()
    else:
        specific = ROOT / "logs" / f"train_{args.name}.log"
        full = ROOT / "logs" / "train_full.log"
        if specific.exists():
            log_path = specific
        elif args.name == "vehicle_yolov8n" and full.exists():
            log_path = full
        else:
            log_path = None

    dest = Path(args.dest).expanduser() / args.name
    if dest.exists():
        if not args.force:
            raise SystemExit(f"{dest} đã có. Dùng --force để ghi đè.")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    copied: list[str] = []
    for name in SMALL_ARTIFACTS:
        src = run_dir / name
        if src.exists() and src.stat().st_size > 0:
            shutil.copy2(src, dest / name)
            copied.append(name)

    # Làm sạch args.yaml: thay đường dẫn tuyệt đối bằng <repo> cho dễ đọc/chia sẻ.
    args_file = dest / "args.yaml"
    if args_file.exists():
        text = args_file.read_text(encoding="utf-8").replace(str(ROOT), "<repo>")
        args_file.write_text(text, encoding="utf-8")

    if log_path and clean_log(log_path, dest / "train.log"):
        copied.append("train.log")
    elif not log_path:
        print("Không tìm thấy log riêng cho lần train này — bỏ qua train.log.")

    weights: dict[str, dict[str, object]] = {}
    for wname in ("best.pt", "last.pt"):
        wpath = run_dir / "weights" / wname
        if wpath.exists():
            weights[wname] = {"size_mb": round(wpath.stat().st_size / 2**20, 2), "sha256": sha256(wpath)}

    rows = read_results(run_dir / "results.csv")
    best = max(rows, key=lambda r: r.get("metrics/mAP50(B)", 0.0)) if rows else None

    eval_summary = None
    candidates = [
        ROOT / "outputs" / "eval" / args.name / "test_summary.json",
        ROOT / "outputs" / "eval" / "test_summary.json",
    ]
    eval_json = next((p for p in candidates if p.exists()), None)
    if eval_json:
        eval_summary = json.loads(eval_json.read_text(encoding="utf-8"))
        shutil.copy2(eval_json, dest / "eval_test_summary.json")
        eval_csv = eval_json.parent / "test_per_class.csv"
        if eval_csv.exists():
            shutil.copy2(eval_csv, dest / "eval_test_per_class.csv")
        copied.extend(["eval_test_summary.json", "eval_test_per_class.csv"])

    meta = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "run": args.name,
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "log_source": str(log_path) if log_path else "",
        "environment": {
            "python": sys.version.split()[0],
            "torch": version("torch"),
            "ultralytics": version("ultralytics"),
            "platform": platform.platform(),
            "cpu": cpu_name(),
            "cuda_available": _cuda_available(),
        },
        "epochs_done": int(rows[-1]["epoch"]) if rows else 0,
        "total_time_hours": round(rows[-1].get("time", 0) / 3600, 2) if rows else 0,
        "best_epoch": int(best["epoch"]) if best else None,
        "best": {
            key: round(best[key], 4)
            for key in (
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
            )
            if best and key in best
        },
        "weights": weights,
        "test": eval_summary,
    }
    (dest / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# Lần train `{args.name}`",
        "",
        f"- Lưu lúc: {meta['saved_at']}",
        f"- Git commit: `{meta['git_commit'] or 'không có'}`"
        + (" (có thay đổi chưa commit)" if meta["git_dirty"] else ""),
        f"- Môi trường: Python {meta['environment']['python']}, torch {meta['environment']['torch']}, "
        f"ultralytics {meta['environment']['ultralytics']}",
        f"- CPU: {meta['environment']['cpu']} | CUDA: {meta['environment']['cuda_available']}",
        f"- Đã train: {meta['epochs_done']} epoch, tổng {meta['total_time_hours']} giờ",
    ]
    if best:
        lines += [
            f"- Tốt nhất: epoch {meta['best_epoch']} — mAP@50 **{meta['best'].get('metrics/mAP50(B)', 0):.4f}**, "
            f"mAP@50-95 {meta['best'].get('metrics/mAP50-95(B)', 0):.4f}",
        ]
    for wname, info in weights.items():
        lines.append(f"- `weights/{wname}`: {info['size_mb']} MB, SHA-256 `{str(info['sha256'])[:16]}…`")

    lines += ["", "## Metric theo epoch (từ `results.csv`)", ""]
    if rows:
        lines += [
            "| epoch | box | cls | dfl | P | R | mAP@50 | mAP@50-95 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            lines.append(
                f"| {int(row['epoch'])} | {row.get('train/box_loss', 0):.3f} | {row.get('train/cls_loss', 0):.3f} "
                f"| {row.get('train/dfl_loss', 0):.3f} | {row.get('metrics/precision(B)', 0):.3f} "
                f"| {row.get('metrics/recall(B)', 0):.3f} | {row.get('metrics/mAP50(B)', 0):.3f} "
                f"| {row.get('metrics/mAP50-95(B)', 0):.3f} |"
            )
    else:
        lines.append("_Chưa có epoch nào hoàn tất._")

    if eval_summary:
        lines += [
            "",
            "## Đánh giá trên tập test",
            "",
            "| Lớp | Precision | Recall | F1 | mAP@50 | mAP@50-95 |",
            "|---|---|---|---|---|---|",
            f"| **all** | {eval_summary['precision']:.3f} | {eval_summary['recall']:.3f} "
            f"| {eval_summary['f1']:.3f} | **{eval_summary['map50']:.3f}** | {eval_summary['map50_95']:.3f} |",
        ]
        for row in eval_summary.get("per_class", []):
            lines.append(
                f"| {row['class']} | {row['precision']:.3f} | {row['recall']:.3f} "
                f"| {row['f1']:.3f} | {row['map50']:.3f} | {row['map50_95']:.3f} |"
            )

    lines += [
        "",
        "## File trong thư mục này",
        "",
        "| File | Nội dung |",
        "|---|---|",
        "| `args.yaml` | toàn bộ siêu tham số Ultralytics dùng khi train |",
        "| `results.csv` / `results.png` | loss + metric từng epoch |",
    ]
    if (dest / "train.log").exists():
        lines.append(
            "| `train.log` | log gốc đã lọc thanh tiến độ: lệnh chạy, môi trường, tóm tắt từng epoch |"
        )
    lines += [
        "| `confusion_matrix*.png` | nhầm lẫn giữa các lớp |",
        "| `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png` | đường cong đánh giá |",
        "| `val_batch*_pred.jpg` | dự đoán thực tế để kiểm tra bằng mắt |",
        "| `run.json` | metadata máy đọc: commit, phiên bản, checksum weights, best epoch |",
        "| `eval_test_*` | metric chính thức trên tập test (nếu đã chạy `make eval-report`) |",
        "",
        "> Weights (`best.pt`, `last.pt`) không chép vào đây vì quá nặng; checksum nằm trong `run.json`.",
        "",
    ]
    (dest / "README.md").write_text("\n".join(lines), encoding="utf-8")

    shown = dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest
    print(f"Đã lưu bằng chứng vào: {shown}")
    print(f"  {len(copied)} file dữ liệu + README.md + run.json")
    if best:
        print(f"  best epoch {meta['best_epoch']}: mAP@50 = {meta['best'].get('metrics/mAP50(B)', 0):.4f}")
    return 0


def _cuda_available() -> bool | str:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return "?"


if __name__ == "__main__":
    raise SystemExit(main())
