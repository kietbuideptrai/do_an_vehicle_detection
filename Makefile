PY      := .venv/bin/python
UV      ?= uv
DATA    := data/vehicle-detection-by9xs-3
WEIGHTS := outputs/vehicle_yolov8n/weights/best.pt
NAME    ?= vehicle_yolov8n

.DEFAULT_GOAL := help

.PHONY: help setup doctor sample demo demo-input video track app \
        data data-detrac split subset train-smoke train-full watch eval-test eval export \
        test notebooks notebook-custom report clean eval-report save-run

help: ## In danh sách lệnh
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- môi trường
setup: ## Tạo .venv (Python 3.12) + cài torch CPU và toàn bộ thư viện
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PY) --index-url https://download.pytorch.org/whl/cpu torch torchvision
	$(UV) pip install --python $(PY) -r requirements.txt
	$(UV) pip install --python $(PY) pytest
	$(UV) pip install --python $(PY) --no-deps -e .
	@echo "\nXong. Kích hoạt bằng: source .venv/bin/activate"

doctor: ## Kiểm tra môi trường, dataset và weights
	$(PY) scripts/doctor.py

# ---------------------------------------------------------------- dữ liệu
data: ## Tải dataset Roboflow (cần ROBOFLOW_API_KEY trong .env)
	$(PY) -m vehicle_detection.cli download-data

data-detrac: ## Tải + chuẩn hoá UA-DETRAC (cho CustomNet, vài GB)
	$(PY) scripts/prepare_data.py

split: ## Chia dataset Roboflow thành train/val/test (stratified)
	$(PY) scripts/split_dataset.py
	@echo "data.yaml: $(DATA)/data.yaml"

subset: ## Tạo subset 300/60 ảnh để train thử nhanh
	$(PY) -m vehicle_detection.cli subset

# ---------------------------------------------------------------- huấn luyện
train-smoke: ## Train thử 3 epoch trên subset (~2 phút CPU)
	$(PY) -m vehicle_detection.cli train --data data/subset/data.yaml \
		--epochs 3 --batch 8 --imgsz 640 --name smoke --workers 4

train-full: ## Train thật 40 epoch trên toàn dataset (CPU ~9h, nên chạy qua đêm)
	$(PY) -m vehicle_detection.cli train --data $(DATA)/data.yaml \
		--epochs 40 --batch 16 --imgsz 640 --name vehicle_yolov8n \
		--patience 15 --workers 4

train-custom: ## Train CustomNet (CNN tự viết) trên UA-DETRAC
	$(PY) scripts/train_custom.py

watch: ## Theo dõi tiến độ train realtime (results.csv + log)
	$(PY) scripts/watch_training.py

# ---------------------------------------------------------------- đánh giá
eval-test: ## Đánh giá weights mới nhất trên tập test
	$(PY) -m vehicle_detection.cli eval --split test

eval: ## Đánh giá trên tập val
	$(PY) -m vehicle_detection.cli eval --split val

eval-report: ## Đánh giá test + xuất CSV/JSON metric theo lớp vào outputs/eval/
	$(PY) scripts/eval_report.py --split test

save-run: ## Lưu bằng chứng train (CSV, log sạch, biểu đồ) vào docs/experiments/
	$(PY) scripts/save_run.py --name $(NAME) --force

export: ## Export weights sang ONNX
	$(PY) -m vehicle_detection.cli export

# ---------------------------------------------------------------- demo
sample: ## Tải ảnh mẫu về assets/
	$(PY) scripts/download_sample.py

demo: sample ## Chạy thử nhận dạng 1 ảnh mẫu
	$(PY) -m vehicle_detection.cli detect --source assets/sample_traffic.jpg --save-json

demo-input: sample ## Tạo video mẫu từ ảnh (cần ffmpeg)
	ffmpeg -y -loglevel error -loop 1 -framerate 20 -i assets/sample_traffic.jpg -t 6 \
		-vf "zoompan=z='min(zoom+0.0015,1.25)':d=1:s=810x1080:fps=20" \
		-c:v mpeg4 -q:v 5 -pix_fmt yuv420p assets/demo_input.mp4

video: demo-input ## Nhận dạng video headless
	$(PY) -m vehicle_detection.cli video --source assets/demo_input.mp4 \
		--save outputs/videos/demo_detected.mp4 --stride 2

track: demo-input ## Nhận dạng video + ByteTrack (đếm xe không trùng)
	$(PY) -m vehicle_detection.cli video --source assets/demo_input.mp4 \
		--save outputs/videos/demo_tracked.mp4 --track

app: ## Mở giao diện Gradio (http://127.0.0.1:7860)
	$(PY) -m vehicle_detection.app

# ---------------------------------------------------------------- báo cáo
notebooks: ## Sinh lại notebook so sánh YOLOv8n vs YOLO11n
	$(PY) scripts/build_notebook.py

notebook-custom: ## Sinh lại notebook CustomNet
	$(PY) scripts/build_custom_notebook.py

report: ## Xuất PDF từ notebook (dùng sau khi đã execute)
	$(PY) scripts/export_pdf.py notebooks/vehicle_detection_compare.ipynb
	$(PY) scripts/export_pdf.py notebooks/custom_detector_from_scratch.ipynb

# ---------------------------------------------------------------- khác
test: ## Chạy unit test
	$(PY) -m pytest -q

clean: ## Xoá subset, ảnh/video mẫu và outputs sinh ra (giữ weights)
	rm -rf data/subset assets/sample_traffic.jpg assets/sample_motorbike.jpg \
		assets/*.mp4 outputs/images outputs/videos outputs/smoke .pytest_cache
