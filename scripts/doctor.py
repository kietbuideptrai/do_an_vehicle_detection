"""Kiểm tra nhanh môi trường, dataset và weights trước khi train/demo.

Chạy:
    python scripts/doctor.py
    make doctor

Mã trả về 0 nếu mọi thứ bắt buộc đều sẵn sàng, 1 nếu thiếu.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def ok(cond: bool) -> str:
    return "OK  " if cond else "THIẾU"


def main() -> int:
    print(f"Thư mục dự án : {ROOT}")
    print(f"Python        : {sys.version.split()[0]}")

    # --- Thư viện ---
    print("\n--- Thư viện ---")
    required = ["torch", "torchvision", "ultralytics", "cv2", "numpy", "dotenv", "yaml"]
    missing = []
    for name in required:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            missing.append(name)
            print(f"  [{ok(False)}] {name:12s} ({exc.__class__.__name__})")
            continue
        version = getattr(mod, "__version__", "?")
        print(f"  [{ok(True)}] {name:12s} {version}")

    try:
        import torch

        print(f"  CUDA khả dụng  : {torch.cuda.is_available()}")
    except Exception:  # noqa: BLE001
        pass

    # --- Cấu hình ---
    from vehicle_detection.config import CLASS_NAMES, CONFIG

    print("\n--- Cấu hình ---")
    print(f"  classes        : {list(CLASS_NAMES)}")
    device_text = CONFIG.device or "auto"
    try:
        from ultralytics.utils.torch_utils import select_device

        device_text += f" -> {select_device(CONFIG.device, verbose=False)}"
    except Exception:  # noqa: BLE001
        pass
    print(f"  device         : {device_text}")
    print(f"  imgsz          : {CONFIG.imgsz}")
    print(f"  ROBOFLOW key   : {'có' if CONFIG.api_key else 'CHƯA CÓ (chỉ cần khi tải dataset)'}")
    print(f"  workspace/proj : {CONFIG.workspace}/{CONFIG.dataset} v{CONFIG.version}")

    # --- Dataset ---
    print("\n--- Dataset ---")
    data_yaml = None
    try:
        data_yaml = CONFIG.find_data_yaml()
        print(f"  [{ok(True)}] data.yaml: {data_yaml.relative_to(ROOT)}")
        import yaml

        meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        base = Path(meta.get("path", data_yaml.parent))
        if not base.is_absolute():
            base = (data_yaml.parent / base).resolve()
        for split in ("train", "val", "test"):
            rel = meta.get(split)
            if not rel:
                continue
            img_dir = base / rel
            count = len(list(img_dir.glob("*"))) if img_dir.is_dir() else 0
            print(f"      {split:5s}: {count:5d} ảnh  ({img_dir})")
    except FileNotFoundError as exc:
        data_yaml = None
        print(f"  [{ok(False)}] {exc}")

    # --- Weights ---
    print("\n--- Weights ---")
    yolo_w = CONFIG.trained_weights
    print(f"  [{ok(yolo_w.exists())}] YOLOv8 đã train : {yolo_w.relative_to(ROOT)}")
    custom_w = ROOT / "customnet" / "weights" / "CustomNet_UA-DETRAC_best.pt"
    print(f"  [{ok(custom_w.exists())}] CustomNet       : {custom_w.relative_to(ROOT)}")

    # --- Kết luận ---
    print("\n--- Kết luận ---")
    if missing:
        print(f"  Còn thiếu thư viện: {', '.join(missing)}")
        print("  Chạy: make setup (CPU) hoặc make setup-gpu (GPU NVIDIA)")
        return 1
    if data_yaml is None:
        print("  Chưa có dataset → chạy: make data && make split")
        print("  (muốn demo ngay thì không cần dataset: make demo)")
    if not yolo_w.exists():
        print("  Chưa có weights tự train → demo sẽ dùng YOLOv8n COCO.")
        print("  Train: make train-smoke  (nhanh) hoặc make train-full (đầy đủ)")
    print("  Sẵn sàng chạy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
