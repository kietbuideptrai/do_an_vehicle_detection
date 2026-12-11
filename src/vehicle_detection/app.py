"""Giao diện Gradio: ảnh, webcam (snapshot) và video."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np

from .config import CLASS_NAMES, CONFIG
from .detector import Detection, DetectionResult, VehicleDetector, to_rgb
from .video_io import make_playable

_detectors: dict[str, Any] = {}

CUSTOMNET_LABEL = "customnet (tự train, from scratch)"
CUSTOMNET_WEIGHTS = CONFIG.project_root / "customnet" / "weights" / "CustomNet_UA-DETRAC_best.pt"
CUSTOMNET_DEFAULT_NAMES = ("car", "bus", "truck", "van")
CUSTOMNET_COLORS = {
    "car": (0, 220, 60),
    "bus": (0, 165, 255),
    "truck": (255, 200, 0),
    "van": (230, 80, 220),
}


def _scan_weight_files() -> list[str]:
    roots = [CONFIG.output_dir, CONFIG.project_root / "experiments"]
    found: list[str] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.pt")):
            # Bỏ qua file cache/tải về của ultralytics không phải weights train của đồ án.
            if path.name in {"yolov8n.pt", "yolo11n.pt", "yolov8s.pt", "yolo11s.pt"} and root == CONFIG.output_dir:
                # vẫn cho phép nếu người dùng cố tình đặt ở outputs gốc
                pass
            p = str(path)
            if p not in seen:
                seen.add(p)
                found.append(p)
    # Ưu tiên best.pt đã train của baseline nếu có.
    if CONFIG.trained_weights.exists():
        p = str(CONFIG.trained_weights)
        if p in found:
            found.remove(p)
        found.insert(0, p)
    return found


def _model_choices() -> list[str]:
    choices = ["auto (ưu tiên weights đã train)", "yolov8n.pt (COCO pretrained)"]
    for p in _scan_weight_files():
        choices.append(p)
    if CUSTOMNET_WEIGHTS.exists():
        choices.append(CUSTOMNET_LABEL)
    # Giữ lựa chọn cũ tương thích.
    return choices


class CustomNetAdapter:
    """Adapter để dùng CustomNet (tự train, UA-DETRAC) với cùng interface demo."""

    def __init__(self, weights: str | Path | None = None, conf: float = 0.25, device: str = "") -> None:
        self.weights = str(weights or CUSTOMNET_WEIGHTS)
        self.conf = float(conf)
        self.iou = 0.5
        self.imgsz = 640
        self.device = device or ("cuda" if self._cuda_available() else "cpu")
        self._model = None
        self._ckpt: dict[str, Any] = {}

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        root = str(CONFIG.project_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from customnet.custom_net import load_model

        self._model, self._ckpt = load_model(self.weights, device=self.device)

    @property
    def class_names(self) -> list[str]:
        names = self._ckpt.get("names") if isinstance(self._ckpt, dict) else None
        return [str(n) for n in names] if names else list(CUSTOMNET_DEFAULT_NAMES)

    def info(self) -> dict[str, Any]:
        try:
            self._ensure_loaded()
            names = self.class_names
        except Exception as exc:
            names = list(CUSTOMNET_DEFAULT_NAMES)
            return {
                "backend": "customnet",
                "weights": self.weights,
                "error": str(exc),
                "classes": names,
                "conf": self.conf,
                "imgsz": self.imgsz,
                "device": self.device,
                "note": "CustomNet là model tự train from scratch. Bộ lớp/names lấy theo checkpoint.",
            }
        return {
            "backend": "customnet",
            "weights": self.weights,
            "classes": names,
            "conf": self.conf,
            "nms_iou": self.iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "note": "Model tự train from scratch (UA-DETRAC 4 lớp). Không dùng ByteTrack/COCO fallback.",
        }

    def predict(self, source: Any, conf: float | None = None, iou: float | None = None) -> DetectionResult:
        self._ensure_loaded()
        conf = self.conf if conf is None else float(conf)
        nms_iou = self.iou if iou is None else float(iou)
        from customnet.custom_net import predict_image

        if isinstance(source, (str, Path)):
            image = cv2.imread(str(source))
            source_name = str(source)
        else:
            image = source
            source_name = "camera/frame"
        if image is None:
            raise ValueError(f"Không đọc được ảnh/video từ nguồn: {source}")

        boxes, scores, classes = predict_image(
            self._model,
            image,
            device=self.device,
            conf_thresh=conf,
            nms_iou=nms_iou,
            imgsz=self.imgsz,
        )
        names = self.class_names
        detections: list[Detection] = []
        for box, score, cls_id in zip(boxes, scores, classes):
            cls = int(cls_id)
            name = names[cls] if 0 <= cls < len(names) else str(cls)
            x1, y1, x2, y2 = (int(round(v)) for v in box.tolist())
            detections.append(Detection(name, float(score), (x1, y1, x2, y2), None))

        annotated = image.copy()
        self._draw(annotated, detections)
        counts = {name: 0 for name in names}
        for det in detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return DetectionResult(annotated=annotated, detections=detections, counts=counts, source=source_name)

    @staticmethod
    def _draw(image: np.ndarray, detections: list[Detection]) -> None:
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = CUSTOMNET_COLORS.get(det.class_name, (0, 255, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(th + baseline + 4, y1)
            cv2.rectangle(image, (x1, label_y - th - baseline - 4), (x1 + tw + 6, label_y + 2), color, -1)
            cv2.putText(image, label, (x1 + 3, label_y - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    def track_stream(self, source: Any, conf: float | None = None, iou: float | None = None):
        raise NotImplementedError("CustomNet demo hiện chưa hỗ trợ tracking ByteTrack (chỉ hỗ trợ YOLO/Ultralytics).")


def _normalize_model_choice(model_choice: str) -> str:
    choice = (model_choice or "").strip()
    aliases = {
        "": "auto",
        "auto": "auto",
        "auto (ưu tiên weights đã train)": "auto",
        "yolov8n.pt (COCO)": "yolov8n.pt",
        "yolov8n.pt (COCO pretrained)": "yolov8n.pt",
        CUSTOMNET_LABEL: "customnet",
        "customnet": "customnet",
    }
    return aliases.get(choice, choice)


def _looks_like_customnet_choice(choice: str) -> bool:
    c = choice.strip().lower()
    if c == "customnet":
        return True
    name = Path(choice).name.lower()
    if "customnet" in name:
        return True
    try:
        return Path(choice).expanduser().resolve() == CUSTOMNET_WEIGHTS.resolve()
    except Exception:
        return False


def _get_detector(model_choice: str):
    key = _normalize_model_choice(model_choice)
    if key not in _detectors:
        if _looks_like_customnet_choice(key):
            weights = CUSTOMNET_WEIGHTS if key == "customnet" else key
            _detectors[key] = CustomNetAdapter(weights)
        else:
            preferred = None if key == "auto" else key
            _detectors[key] = VehicleDetector(preferred)
    return _detectors[key]


def _friendly_error(exc: Exception) -> dict[str, Any]:
    msg = str(exc)
    hint = None
    lower = msg.lower()
    if "customnet" in lower or "thiếu khóa 'model'" in lower:
        hint = "Chọn file weights CustomNet đúng định dạng (.pt có khóa 'model'), hoặc dùng model YOLO."
    elif "not exist" in lower or "no such file" in lower:
        hint = "Kiểm tra đường dẫn weights có tồn tại không."
    elif "ultralytics" in lower or "yolo" in lower:
        hint = "File weights có thể không tương thích YOLO/Ultralytics. Thử chọn yolov8n.pt (COCO)."
    payload = {"error": msg}
    if hint:
        payload["hint"] = hint
    return payload


def predict_image(image: Any, model_choice: str, conf: float, iou: float) -> tuple[Any, dict[str, Any]]:
    if image is None:
        return None, {"error": "Chưa có ảnh đầu vào"}
    try:
        detector = _get_detector(model_choice)
        detector.conf, detector.iou = float(conf), float(iou)
        frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        result = detector.predict(frame_bgr)
        payload = result.payload()
        payload["model"] = _normalize_model_choice(model_choice)
        payload["backend"] = getattr(detector, "info", lambda: {})().get("backend", "yolo")
        return to_rgb(result.annotated), payload
    except Exception as exc:
        return None, _friendly_error(exc)


def detector_to_payload(counts: dict[str, int], seen: dict[str, set[str]]) -> dict[str, Any]:
    unique_counts = {name: len(ids) for name, ids in seen.items() if ids}
    return {
        "total": sum(counts.values()),
        "counts": counts,
        "total_unique": sum(unique_counts.values()),
        "unique_counts": unique_counts,
        "tracking": True,
    }


def predict_video(
    video_path: str | None,
    model_choice: str,
    conf: float,
    iou: float,
    stride: int,
    use_tracking: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    if not video_path:
        return None, {"error": "Chưa có video đầu vào"}

    try:
        detector = _get_detector(model_choice)
        detector.conf, detector.iou = float(conf), float(iou)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, {"error": f"Không mở được video: {video_path}"}

        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if width == 0 or height == 0:
            return None, {"error": "Video không có khung hình hợp lệ"}

        output_dir = CONFIG.output_dir / "videos"
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"detected_{int(time.time())}.mp4"
        raw_path = out_path.with_name(f"{out_path.stem}_raw.mp4")
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        frame_idx = 0
        counts: dict[str, int] = {}
        seen: dict[str, set[str]] = {}
        last_payload: dict[str, Any] = {"error": "Không xử lý được khung hình nào"}
        stride = max(1, int(stride))

        try:
            if use_tracking:
                if not hasattr(detector, "track_stream") or _normalize_model_choice(model_choice) == "customnet":
                    return None, {"error": "Tracking (ByteTrack) hiện chỉ hỗ trợ model YOLO/Ultralytics. Hãy tắt tracking hoặc chọn model YOLO."}
                for frame, dets in detector.track_stream(video_path, conf=conf, iou=iou):
                    writer.write(frame)
                    frame_idx += 1
                    for order, det in enumerate(dets):
                        counts[det.class_name] = counts.get(det.class_name, 0) + 1
                        key = f"id{det.track_id}" if det.track_id is not None else f"f{frame_idx}_{order}"
                        seen.setdefault(det.class_name, set()).add(key)
                    last_payload = detector_to_payload(counts, seen)
            else:
                cap = cv2.VideoCapture(video_path)
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_idx % stride == 0:
                        result = detector.predict(frame)
                        last_payload = result.payload()
                        for name, count in (result.counts or {}).items():
                            counts[name] = counts.get(name, 0) + int(count)
                        frame = result.annotated
                    writer.write(frame)
                    frame_idx += 1
                cap.release()
                # Với chế độ không tracking, giữ payload frame cuối + tổng tích lũy để dễ hiểu.
                if "counts" in last_payload:
                    last_payload["counts_last_frame"] = last_payload.get("counts", {})
                    last_payload["counts_accumulated"] = counts
        finally:
            writer.release()

        make_playable(raw_path, out_path)
        last_payload["frames"] = frame_idx
        last_payload["output"] = str(out_path)
        last_payload["model"] = _normalize_model_choice(model_choice)
        last_payload["backend"] = getattr(detector, "info", lambda: {})().get("backend", "yolo")
        if use_tracking:
            last_payload["tracking"] = True
        return str(out_path), last_payload
    except Exception as exc:
        return None, _friendly_error(exc)


def _refresh_choices() -> dict[str, Any]:
    return gr.update(choices=_model_choices())


def _resolve_model_choice(dropdown_value: str, manual_path: str) -> str:
    manual = (manual_path or "").strip()
    if manual:
        return manual
    return dropdown_value or "auto"


def _model_info(model_choice: str, manual_path: str) -> dict[str, Any]:
    choice = _resolve_model_choice(model_choice, manual_path)
    try:
        detector = _get_detector(choice)
        info = detector.info()
        info["selected"] = _normalize_model_choice(choice)
        info["input"] = choice
        return info
    except Exception as exc:
        return {"selected": choice, "error": str(exc), **_friendly_error(exc)}


def predict_image_ui(image: Any, model_choice: str, manual_path: str, conf: float, iou: float):
    return predict_image(image, _resolve_model_choice(model_choice, manual_path), conf, iou)


def predict_video_ui(video_path: str | None, model_choice: str, manual_path: str, conf: float, iou: float, stride: int, use_tracking: bool):
    return predict_video(video_path, _resolve_model_choice(model_choice, manual_path), conf, iou, stride, use_tracking)


def build_app() -> gr.Blocks:
    choices = _model_choices()
    examples = [[str(CONFIG.sample_image)]] if CONFIG.sample_image.exists() else None

    with gr.Blocks(title="Vehicle Detection Demo") as demo:
        gr.Markdown(
            "# Nhận dạng phương tiện giao thông\n"
            "Demo đồ án Máy học — YOLO (Roboflow 6 lớp) + CustomNet (UA-DETRAC 4 lớp, tự train).\n\n"
            "- **YOLO/Ultralytics**: hỗ trợ `auto`, COCO pretrained, hoặc file `.pt` tự train (kể cả trong `outputs/` và `experiments/`).\n"
            "- **CustomNet**: model tự viết from scratch (`customnet/weights/CustomNet_UA-DETRAC_best.pt`), chỉ hỗ trợ ảnh/video detect (không ByteTrack).\n"
            "- Có thể nhập đường dẫn weights thủ công nếu model chưa xuất hiện trong danh sách."
        )

        with gr.Tabs():
            with gr.TabItem("Ảnh / Webcam"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            label="Ảnh hoặc webcam", type="numpy", sources=["upload", "webcam"], height=360
                        )
                        model_image = gr.Dropdown(choices=choices, value=choices[0], label="Model")
                        manual_model_image = gr.Textbox(
                            label="Đường dẫn weights thủ công (tuỳ chọn)",
                            placeholder="VD: outputs/vehicle_yolov8n/weights/best.pt hoặc customnet/weights/CustomNet_UA-DETRAC_best.pt",
                        )
                        with gr.Row():
                            refresh_image = gr.Button("Làm mới danh sách model")
                            info_image = gr.Button("Xem thông tin model")
                        conf_image = gr.Slider(0.05, 0.9, CONFIG.conf, step=0.05, label="Ngưỡng conf")
                        iou_image = gr.Slider(0.1, 0.9, CONFIG.iou, step=0.05, label="Ngưỡng IoU")
                        btn_image = gr.Button("Nhận dạng", variant="primary")
                    with gr.Column(scale=1):
                        image_output = gr.Image(label="Kết quả", type="numpy", height=360)
                        stats_image = gr.JSON(label="Thống kê & detections")
                if examples:
                    gr.Examples(examples=examples, inputs=image_input, label="Ảnh mẫu")
                btn_image.click(
                    predict_image_ui,
                    inputs=[image_input, model_image, manual_model_image, conf_image, iou_image],
                    outputs=[image_output, stats_image],
                )

            with gr.TabItem("Video"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(label="Video đầu vào")
                        model_video = gr.Dropdown(choices=choices, value=choices[0], label="Model")
                        manual_model_video = gr.Textbox(
                            label="Đường dẫn weights thủ công (tuỳ chọn)",
                            placeholder="Để trống để dùng model đã chọn ở dropdown",
                        )
                        with gr.Row():
                            refresh_video = gr.Button("Làm mới danh sách model")
                            info_video = gr.Button("Xem thông tin model")
                        conf_video = gr.Slider(0.05, 0.9, CONFIG.conf, step=0.05, label="Ngưỡng conf")
                        iou_video = gr.Slider(0.1, 0.9, CONFIG.iou, step=0.05, label="Ngưỡng IoU")
                        stride_video = gr.Slider(1, 10, 3, step=1, label="Nhận dạng mỗi N frame")
                        track_video = gr.Checkbox(
                            value=False,
                            label="Bật tracking — đếm xe không trùng (ByteTrack, chỉ YOLO)",
                            info="Bật thì sẽ gán ID cho từng xe và bỏ qua stride. Không dùng cho CustomNet.",
                        )
                        btn_video = gr.Button("Xử lý video", variant="primary")
                    with gr.Column(scale=1):
                        video_output = gr.Video(label="Video kết quả")
                        stats_video = gr.JSON(label="Thống kê")
                btn_video.click(
                    predict_video_ui,
                    inputs=[video_input, model_video, manual_model_video, conf_video, iou_video, stride_video, track_video],
                    outputs=[video_output, stats_video],
                )

        with gr.Accordion("Thông tin model đang chọn", open=False):
            model_info_json = gr.JSON(value=_model_info(choices[0], ""), label="Model info")

        refresh_image.click(_refresh_choices, outputs=model_image).then(
            _model_info, inputs=[model_image, manual_model_image], outputs=model_info_json
        )
        refresh_video.click(_refresh_choices, outputs=model_video).then(
            _model_info, inputs=[model_video, manual_model_video], outputs=model_info_json
        )
        info_image.click(_model_info, inputs=[model_image, manual_model_image], outputs=model_info_json)
        info_video.click(_model_info, inputs=[model_video, manual_model_video], outputs=model_info_json)
        model_image.change(_model_info, inputs=[model_image, manual_model_image], outputs=model_info_json)
        model_video.change(_model_info, inputs=[model_video, manual_model_video], outputs=model_info_json)
        manual_model_image.change(_model_info, inputs=[model_image, manual_model_image], outputs=model_info_json)
        manual_model_video.change(_model_info, inputs=[model_video, manual_model_video], outputs=model_info_json)

    return demo


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False) -> None:
    app = build_app()
    app.launch(server_name=host, server_port=port, share=share, theme=gr.themes.Soft())


def main() -> None:
    launch()


if __name__ == "__main__":
    main()
