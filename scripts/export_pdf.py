"""Xuất notebook đã execute sang HTML rồi PDF (dùng Edge/Chrome headless).

Cách dùng:
    python scripts/export_pdf.py notebooks/vehicle_detection_compare.ipynb

Yêu cầu: notebook đã có output (chạy nbconvert --execute trước), và máy có
Microsoft Edge hoặc Google Chrome.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BROWSERS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]


def find_browser() -> Path:
    for candidate in BROWSERS:
        if candidate.exists():
            return candidate
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise RuntimeError("Không tìm thấy Edge/Chrome để xuất PDF.")


def main() -> None:
    notebook = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "vehicle_detection_compare.ipynb"
    notebook = notebook.resolve()
    if not notebook.exists():
        raise FileNotFoundError(notebook)

    html = notebook.with_suffix(".html")
    pdf = notebook.with_suffix(".pdf")

    print("1/3 Xuất HTML ...")
    subprocess.run(
        [sys.executable, "-m", "nbconvert", "--to", "html", "--output", html.name, str(notebook)],
        check=True,
        cwd=str(notebook.parent),
    )

    browser = find_browser()
    print(f"2/3 In PDF bằng {browser.name} ...")
    profile_dir = Path(tempfile.mkdtemp(prefix="nbpdf_"))
    if pdf.exists():
        pdf.unlink()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-crash-reporter",
        f"--user-data-dir={profile_dir}",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=20000",
        f"--print-to-pdf={pdf}",
        html.as_uri(),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        print("   (quá 180s, dừng trình duyệt và kiểm tra PDF đã ghi)")
    finally:
        if proc.poll() is None:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        shutil.rmtree(profile_dir, ignore_errors=True)

    if not pdf.exists() or pdf.stat().st_size < 100_000:
        raise RuntimeError("Edge/Chrome không tạo được PDF (hoặc file quá nhỏ).")
    print(f"3/3 Xong: {pdf} ({pdf.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
