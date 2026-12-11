"""CustomNet — kiến trúc và suy luận (bản standalone, không cần YOLO).

Mô hình do đồ án tự thiết kế và huấn luyện từ đầu trên UA-DETRAC:
    - anchor-free, một mức đặc trưng stride 8
    - head dự đoán heatmap 4 lớp + width/height + offset
    - decode bằng max-pool 3x3 + NMS

File này chỉ chứa phần cần cho suy luận, không phụ thuộc dataset
và không import ultralytics.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms

# Mặc định UA-DETRAC (4 lớp) để tương thích ngược; checkpoint tự train có thể mang `names` riêng.
DEFAULT_CLASS_NAMES = ["car", "bus", "truck", "van"]
CLASS_NAMES = list(DEFAULT_CLASS_NAMES)
NUM_CLASSES = len(DEFAULT_CLASS_NAMES)
DEFAULT_WIDTH = (32, 64, 128, 192)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STRIDE = 8


def conv_bn(in_c: int, out_c: int, k: int = 3, s: int = 1) -> nn.Sequential:
    p = k // 2
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, s, p, bias=False),
        nn.BatchNorm2d(out_c),
        nn.SiLU(inplace=True),
    )


class CustomDetector(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, width=DEFAULT_WIDTH):
        super().__init__()
        c1, c2, c3, c4 = width
        self.stem = nn.Sequential(conv_bn(3, c1, 3, 2), conv_bn(c1, c1))
        self.down1 = nn.Sequential(conv_bn(c1, c2, 3, 2), conv_bn(c2, c2))
        self.down2 = nn.Sequential(conv_bn(c2, c3, 3, 2), conv_bn(c3, c3))
        self.neck = nn.Sequential(conv_bn(c3, c4), conv_bn(c4, c4))
        self.head = nn.Sequential(conv_bn(c4, c4), nn.Conv2d(c4, num_classes + 4, 1))
        self.stride = STRIDE
        self.num_classes = num_classes
        self._init_weights()

    def _init_weights(self) -> None:
        # Trọng số thực tế được nạp từ checkpoint; hàm này chỉ để khởi tạo hợp lệ.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.constant_(self.head[-1].bias[: self.num_classes], -2.19)
        nn.init.zeros_(self.head[-1].bias[self.num_classes :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.neck(x)
        return self.head(x)


def load_model(weights: str | Path, device: str = "cpu"):
    """Nạp checkpoint CustomNet. Trả về (model, checkpoint)."""
    try:
        ckpt = torch.load(weights, map_location=device, weights_only=False)
    except TypeError:  # torch cũ chưa có tham số weights_only
        ckpt = torch.load(weights, map_location=device)

    if "model" not in ckpt:
        raise RuntimeError(
            "File trọng số không đúng định dạng CustomNet (thiếu khóa 'model')."
        )

    names = ckpt.get("names", DEFAULT_CLASS_NAMES)
    width = tuple(ckpt.get("width", DEFAULT_WIDTH))
    model = CustomDetector(num_classes=len(names), width=width)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


def load_image(path: str | Path) -> np.ndarray:
    """Đọc ảnh BGR, hỗ trợ đường dẫn Unicode trên Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Không đọc được ảnh: {path}")
    return img


def save_image(path: str | Path, img: np.ndarray) -> None:
    """Ghi ảnh, hỗ trợ đường dẫn Unicode trên Windows."""
    path = Path(path)
    ext = path.suffix if path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"Không ghi được ảnh: {path}")
    buf.tofile(str(path))


def preprocess_image(img: np.ndarray, imgsz: int = 640) -> torch.Tensor:
    """BGR HxWx3 -> tensor 1x3ximgszximgsz (RGB, ImageNet mean/std).

    Lưu ý: mô hình được train bằng cách resize thẳng về 640x640
    (không letterbox), nên suy luận phải làm giống hệt.
    """
    resized = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous()


@torch.no_grad()
def decode_predictions(pred: torch.Tensor, conf_thresh: float = 0.05, topk: int = 100, nms_iou: float = 0.5):
    """pred: (C+4, H, W) -> boxes (N,4) theo pixel ảnh đầu vào, scores, classes."""
    c = pred.shape[0] - 4
    hm = pred[:c].sigmoid()
    wh = pred[c : c + 2]
    off = pred[c + 2 :]

    hmax = F.max_pool2d(hm.unsqueeze(0), 3, 1, 1)[0]
    peaks = (hm == hmax) & (hm > conf_thresh)
    idx = torch.nonzero(peaks, as_tuple=False)
    if idx.numel() == 0:
        return (
            torch.zeros((0, 4), device=pred.device),
            torch.zeros((0,), device=pred.device),
            torch.zeros((0,), dtype=torch.long, device=pred.device),
        )

    cls, iy, ix = idx[:, 0], idx[:, 1], idx[:, 2]
    scores = hm[cls, iy, ix]
    bw = wh[0, iy, ix] * float(STRIDE)
    bh = wh[1, iy, ix] * float(STRIDE)
    cx = (ix.float() + off[0, iy, ix]) * float(STRIDE)
    cy = (iy.float() + off[1, iy, ix]) * float(STRIDE)
    boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)

    out_b, out_s, out_c = [], [], []
    for k in range(c):
        m = cls == k
        if m.sum() == 0:
            continue
        b, s = boxes[m], scores[m]
        keep = nms(b, s, nms_iou)[:topk]
        out_b.append(b[keep])
        out_s.append(s[keep])
        out_c.append(torch.full((len(keep),), k, dtype=torch.long, device=pred.device))

    if not out_b:
        return (
            torch.zeros((0, 4), device=pred.device),
            torch.zeros((0,), device=pred.device),
            torch.zeros((0,), dtype=torch.long, device=pred.device),
        )

    boxes = torch.cat(out_b)
    scores = torch.cat(out_s)
    classes = torch.cat(out_c)
    order = scores.argsort(descending=True)[:topk]
    return boxes[order], scores[order], classes[order]


def predict_image(model, img: np.ndarray, device: str = "cpu", conf_thresh: float = 0.25,
                  nms_iou: float = 0.5, imgsz: int = 640):
    """Chạy 1 ảnh BGR, trả về boxes/scores/classes theo pixel của ảnh gốc."""
    h, w = img.shape[:2]
    x = preprocess_image(img, imgsz).to(device)
    pred = model(x)[0]
    boxes, scores, classes = decode_predictions(pred, conf_thresh=conf_thresh, nms_iou=nms_iou)

    boxes = boxes.cpu().numpy().copy()
    if len(boxes):
        boxes[:, [0, 2]] *= w / imgsz
        boxes[:, [1, 3]] *= h / imgsz
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)

    return boxes, scores.cpu().numpy(), classes.cpu().numpy()


# Màu mặc định cho 4 lớp UA-DETRAC; dataset khác sẽ tự sinh màu theo class id.
COLORS = {
    0: (60, 220, 60),    # car  - xanh lá
    1: (0, 165, 255),    # bus  - cam
    2: (255, 200, 0),    # truck - xanh lơ
    3: (230, 80, 220),   # van  - tím
}


def _color_for_class(cls: int):
    if cls in COLORS:
        return COLORS[cls]
    # deterministic color for unseen class ids
    rng = np.random.default_rng(cls * 9973 + 17)
    c = rng.integers(60, 256, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def draw_boxes(img: np.ndarray, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
               names=None, thickness: int | None = None) -> np.ndarray:
    out = img.copy()
    names = names or CLASS_NAMES
    h, w = out.shape[:2]
    if thickness is None:
        thickness = max(2, round(min(w, h) / 320))
    scale = max(0.45, min(w, h) / 1000)
    for box, score, cls in zip(boxes, scores, classes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = _color_for_class(int(cls))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{names[int(cls)]} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thickness - 1))
        ty = max(th + base + 2, y1)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 2, ty), color, -1)
        cv2.putText(out, label, (x1 + 1, ty - base - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (20, 20, 20), max(1, thickness - 1), cv2.LINE_AA)
    return out
