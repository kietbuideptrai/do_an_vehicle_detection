"""Test cấu hình: tên lớp, thứ tự lớp, tìm data.yaml."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vehicle_detection.config import CLASS_COLORS, CLASS_NAMES, COCO_TO_PROJECT, CONFIG  # noqa: E402


def test_class_names_match_roboflow_v3_order() -> None:
    """Thứ tự lớp phải khớp data.yaml do Roboflow v3 export."""
    assert CLASS_NAMES == ("bus", "car", "microbus", "motorbike", "pickup-van", "truck")


def test_every_class_has_color() -> None:
    assert set(CLASS_COLORS) == set(CLASS_NAMES)


def test_coco_mapping_points_to_known_classes() -> None:
    for coco_id, name in COCO_TO_PROJECT.items():
        assert isinstance(coco_id, int)
        assert name in CLASS_NAMES


def test_find_data_yaml_prefers_explicit_path(tmp_path: Path) -> None:
    yaml_file = tmp_path / "data.yaml"
    yaml_file.write_text("nc: 1\nnames: [car]\n", encoding="utf-8")
    assert CONFIG.find_data_yaml(yaml_file) == yaml_file


def test_find_data_yaml_raises_when_missing() -> None:
    missing = ROOT / "data" / "__khong_ton_tai__" / "data.yaml"
    try:
        CONFIG.find_data_yaml(missing)
    except FileNotFoundError:
        return
    raise AssertionError("Phải ném FileNotFoundError")
