"""Tương thích tạm thời cho job nền đang chờ train xong.

Script thật: ``yolov8/save_run.py``. File này sẽ được xóa sau khi chuỗi job nền
(train → eval → đổi tên → lưu bằng chứng) hoàn tất.
"""

from pathlib import Path
import runpy

TARGET = Path(__file__).resolve().parents[1] / "yolov8" / "save_run.py"
runpy.run_path(str(TARGET), run_name="__main__")
