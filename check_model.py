"""Kiểm tra gói CustomNet đã sẵn sàng chạy chưa.

Chạy:
    python check_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from custom_net import CLASS_NAMES, load_model, predict_image, load_image


def main() -> int:
    here = Path(__file__).resolve().parent
    weights = here / "CustomNet_UA-DETRAC_best.pt"

    print("Python :", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("CUDA   :", torch.cuda.is_available())

    if not weights.exists():
        print(f"\n[LỖI] Không thấy {weights.name} cạnh check_model.py")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(weights, device=device)
    n_params = sum(p.numel() for p in model.parameters())

    print("\n--- Checkpoint ---")
    print("classes    :", ckpt.get("names", CLASS_NAMES))
    print("epoch      :", ckpt.get("epoch", "?"))
    print("width      :", ckpt.get("width", "?"))
    print("tham số    :", f"{n_params:,}")
    if "val_mAP50" in ckpt:
        print("val mAP@50 :", f"{ckpt['val_mAP50']:.4f}", "(val bi leak sequence, chi de chon epoch)")
    print("test mAP@50: 0.1383 | mAP@50-95: 0.0816 | F1: 0.3018 (ket qua that)")

    dummy = torch.zeros(1, 3, 640, 640, device=device)
    with torch.no_grad():
        out = model(dummy)
    print("output     :", tuple(out.shape), "(C+4, H, W)")

    sample_dir = here / "samples"
    samples = sorted(sample_dir.glob("*.jpg")) if sample_dir.is_dir() else []
    if samples:
        img = load_image(samples[0])
        boxes, scores, classes = predict_image(model, img, device=device, conf_thresh=0.25)
        print(f"\n--- Thử ảnh mẫu: {samples[0].name} ---")
        print(f"kích thước : {img.shape[1]}x{img.shape[0]}")
        print(f"dự đoán    : {len(boxes)} box (conf >= 0.25)")
        for name in CLASS_NAMES:
            k = CLASS_NAMES.index(name)
            if (classes == k).any():
                print(f"  - {name}: {int((classes == k).sum())}")
    else:
        print("\n(không có thư mục samples/, bỏ qua thử ảnh)")

    print("\nOK: gói đã sẵn sàng. Chạy tiếp:")
    print("  python predict.py --source samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
