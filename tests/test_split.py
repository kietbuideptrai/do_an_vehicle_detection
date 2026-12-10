"""Test logic chia dataset: phân bổ đúng tỉ lệ, không trùng lặp, không mất ảnh."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from split_dataset import distribute, find_train_dir  # noqa: E402


def test_distribute_keeps_total() -> None:
    for n in (0, 1, 3, 10, 97, 1000):
        parts = distribute(n, [0.8, 0.1, 0.1])
        assert sum(parts) == n


def test_distribute_follows_ratio() -> None:
    parts = distribute(1000, [0.8, 0.1, 0.1])
    assert parts == [800, 100, 100]


def test_distribute_puts_remainder_in_largest_share() -> None:
    parts = distribute(10, [0.8, 0.1, 0.1])
    assert sum(parts) == 10
    assert parts[0] >= parts[1] and parts[0] >= parts[2]


def test_stratified_split_is_a_partition() -> None:
    """Mô phỏng cách chia: mỗi ảnh vào đúng 1 split, không trùng, không mất."""
    rng = random.Random(0)
    images = [f"img_{i}.jpg" for i in range(500)]
    rng.shuffle(images)

    groups: dict[str, list[str]] = {"co_truck": images[:50], "binh_thuong": images[50:]}
    ratios = [0.8, 0.1, 0.1]
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for items in groups.values():
        counts = distribute(len(items), ratios)
        cursor = 0
        for split, n in zip(("train", "val", "test"), counts):
            splits[split].extend(items[cursor:cursor + n])
            cursor += n

    all_items = splits["train"] + splits["val"] + splits["test"]
    assert sorted(all_items) == sorted(images)
    assert len(splits["val"]) >= 5


def test_find_train_dir_prefers_dest(tmp_path: Path) -> None:
    """Roboflow tải thẳng vào thư mục đích -> chọn dest/train, không chọn subset."""
    dest = tmp_path / "dataset"
    (dest / "train" / "images").mkdir(parents=True)
    (tmp_path / "data" / "subset" / "train" / "images").mkdir(parents=True)
    assert find_train_dir(tmp_path, None, dest) == dest / "train"


def test_find_train_dir_ignores_subset(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    (tmp_path / "data" / "subset" / "train" / "images").mkdir(parents=True)
    other = tmp_path / "data" / "vehicle-detection-by9xs-3" / "train" / "images"
    other.mkdir(parents=True)
    assert find_train_dir(tmp_path, None, dest) == other.parent


def test_find_train_dir_accepts_dataset_root(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    (root / "train" / "images").mkdir(parents=True)
    assert find_train_dir(tmp_path, str(root), tmp_path / "out") == root / "train"


def test_find_train_dir_accepts_train_dir(tmp_path: Path) -> None:
    train = tmp_path / "raw" / "train"
    (train / "images").mkdir(parents=True)
    assert find_train_dir(tmp_path, str(train), tmp_path / "out") == train
