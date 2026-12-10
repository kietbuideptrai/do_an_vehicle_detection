PY      := .venv/bin/python
UV      ?= uv
DATA    := data/vehicle-detection-by9xs-3
NAME    ?= vehicle_yolov8n
WEIGHTS ?= outputs/$(NAME)/weights/best.pt
RUNS    ?= vehicle_yolov8n v8s_640 yolo11s_640 v8n_scratch
BATCH_S ?= 8

.DEFAULT_GOAL := help

.PHONY: help setup setup-gpu doctor sample demo demo-input video track app \
        data data-detrac split subset train-smoke train-full watch eval-test eval export \
        exp-v8s exp-yolo11s exp-scratch eval-runs custom-demo \
        test notebooks notebook-custom report clean eval-report save-run

help: ## In danh sách lệnh
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- môi trường
setup: ## Tạo .venv (Python 3.12) + cài torch CPU và toàn bộ thư viện
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PY) --index-url https://download.pytorch.org/whl/cpu torch torchvision
	$(UV) pip install --python $(PY) -r requirements.txt
	$(UV) pip install --python $(PY) pytest
	$(UV) pip install --python $(PY) --no-deps -e .
	@echo "\nXong. Kích hoạt bằng: source .venv/bin/activate"

setup-gpu: ## Tạo .venv với torch CUDA (cho máy có GPU NVIDIA)
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PY) --index-url https://download.pytorch.org/whl/cu126 torch torchvision
	$(UV) pip install --python $(PY) -r requirements.txt
	$(UV) pip install --python $(PY) pytest
	$(UV) pip install --python $(PY) --no-deps -e .
	@echo "\nXong. Kiểm tra: $(PY) -c 'import torch; print(torch.cuda.is_available())'"

doctor: ## Kiểm tra môi trường, dataset và weights
	$(PY) scripts/doctor.py

# ---------------------------------------------------------------- dữ liệu
data: ## Tải dataset Roboflow (cần ROBOFLOW_API_KEY trong .env)
	$(PY) -m vehicle_detection.cli download-data

data-detrac: ## Tải + chuẩn hoá UA-DETRAC (cho CustomNet, vài GB)
	$(PY) customnet/prepare_data.py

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
	$(PY) customnet/train.py

# ---------------------------------------------------------------- thí nghiệm nhóm
# Mỗi người chạy MỘT lệnh trên máy có GPU. Chi tiết: experiments/README.md
# BATCH_S=8 an toàn cho GPU 4 GB (RTX 2050); GPU ≥6 GB có thể dùng BATCH_S=16.
exp-v8s: ## [TN A] YOLOv8s @640 — mô hình to hơn có đáng không?
	$(PY) -m vehicle_detection.cli train --data $(DATA)/data.yaml \
		--model yolov8s.pt --epochs 40 --batch $(BATCH_S) --imgsz 640 \
		--name v8s_640 --patience 15 --workers 4

exp-yolo11s: ## [TN B] YOLO11s @640 — kiến trúc mới hơn, cùng cỡ với YOLOv8s
	$(PY) -m vehicle_detection.cli train --data $(DATA)/data.yaml \
		--model yolo11s.pt --epochs 40 --batch $(BATCH_S) --imgsz 640 \
		--name yolo11s_640 --patience 15 --workers 4

exp-scratch: ## [TN C] YOLOv8n từ đầu, không pretrained — đo giá trị transfer learning
	$(PY) -m vehicle_detection.cli train --data $(DATA)/data.yaml \
		--model yolov8n.yaml --epochs 40 --batch 16 --imgsz 640 \
		--name v8n_scratch --patience 15 --workers 4

watch: ## Theo dõi tiến độ train realtime (NAME=<run> để xem lần train khác)
	$(PY) yolov8/watch.py $(if $(filter command line,$(origin NAME)),--name $(NAME))

# ---------------------------------------------------------------- đánh giá
eval-test: ## Đánh giá weights mới nhất trên tập test
	$(PY) -m vehicle_detection.cli eval --split test

eval: ## Đánh giá trên tập val
	$(PY) -m vehicle_detection.cli eval --split val

eval-report: ## Đánh giá test + xuất CSV/JSON metric theo lớp vào outputs/eval/<run>/
	$(PY) yolov8/eval.py --split test --weights $(WEIGHTS)

eval-runs: ## Eval + lưu bằng chứng cho mọi lần train đã có weights (dùng khi tổng hợp báo cáo)
	@for run in $(RUNS); do \
		if [ -f outputs/$$run/weights/best.pt ]; then \
			echo "== $$run =="; \
			$(PY) yolov8/eval.py --split test \
				--weights outputs/$$run/weights/best.pt || exit 1; \
			$(PY) yolov8/save_run.py --name $$run --force || exit 1; \
		else \
			echo "== $$run: chưa có best.pt, bỏ qua =="; \
		fi; \
	done

save-run: ## Lưu bằng chứng train (CSV, log sạch, biểu đồ) vào docs/experiments/
	$(PY) yolov8/save_run.py --name $(NAME) --force

export: ## Export weights sang ONNX
	$(PY) -m vehicle_detection.cli export

# ---------------------------------------------------------------- demo
sample: ## Tải ảnh mẫu về assets/
	$(PY) scripts/download_sample.py

demo: sample ## Chạy thử nhận dạng 1 ảnh mẫu
	$(PY) -m vehicle_detection.cli detect --source assets/sample_traffic.jpg --save-json

custom-demo: ## Chạy thử CustomNet (CNN tự train) trên ảnh mẫu
	$(PY) customnet/predict.py --source customnet/samples --out outputs/custom_demo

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
