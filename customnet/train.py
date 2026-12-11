"""Huấn luyện CustomNet from scratch từ dòng lệnh.

Ví dụ:
    # UA-DETRAC (mặc định, 4 lớp)
    python customnet/train.py --epochs 40 --batch 8 --width 32 64 128 192

    # Roboflow 6 lớp (dataset đồ án)
    python customnet/train.py --data data/vehicle-detection-by9xs-3 --name customnet_roboflow6 --epochs 40 --batch 8

Trọng số và log được lưu vào outputs/custom/<name>/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from custom_detector import ROOT, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CustomNet from scratch (UA-DETRAC hoặc dataset YOLO khác)")
    parser.add_argument("--name", default="customnet")
    parser.add_argument("--data", default=None, help="Đường dẫn dataset hoặc data.yaml (mặc định: data/ua-detrac)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--width", type=int, nargs=4, default=[32, 64, 128, 192])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default=None, help="cuda | cpu (mặc định: tự chọn)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out or (ROOT / "outputs" / "custom" / args.name)
    model, meta, history = train_model(
        args.name,
        width=tuple(args.width),
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        device=device,
        out_dir=out_dir,
        seed=args.seed,
        patience=args.patience,
        data=args.data,
    )
    print(meta)


if __name__ == "__main__":
    main()
