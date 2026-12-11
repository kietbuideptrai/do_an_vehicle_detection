"""CustomNet — detector CNN tự viết cho bài toán 4 lớp phương tiện (UA-DETRAC).

Thiết kế anchor-free, một mức đặc trưng (stride 8), không dùng bất kỳ trọng số
pretrained nào:

    ảnh 640x640
      -> backbone CNN 3 stage (32/64/128 kênh, downsample 8 lần)
      -> neck 192 kênh
      -> head dự đoán heatmap 4 lớp + width/height + offset

Mỗi vật thể được gán vào ô chứa tâm của nó; heatmap dùng Gaussian target và
focal loss (CornerNet), kích thước dùng L1, offset dùng L1. Suy luận dùng
max-pooling 3x3 để tìm peak + NMS theo từng lớp.

File này được dùng theo 2 cách:
  - import như một module (các hàm/class ở cấp cao nhất);
  - sinh notebook bằng scripts/build_custom_notebook.py (tách cell theo dấu `# %%`).
"""

import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import nms

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # khi chạy trong notebook
    ROOT = Path.cwd()
    if not (ROOT / "data" / "ua-detrac").is_dir() and (ROOT.parent / "data" / "ua-detrac").is_dir():
        ROOT = ROOT.parent

# Mặc định giữ tương thích UA-DETRAC; có thể truyền dataset khác (vd Roboflow 6 lớp).
DATA = ROOT / "data" / "ua-detrac"
DEFAULT_CLASS_NAMES = ["car", "bus", "truck", "van"]
CLASS_NAMES = list(DEFAULT_CLASS_NAMES)
NUM_CLASSES = len(CLASS_NAMES)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _parse_simple_yaml_names(path: Path) -> list[str] | None:
    """Đọc `names` từ data.yaml đơn giản (không phụ thuộc PyYAML)."""
    names: dict[int, str] = {}
    list_names: list[str] = []
    in_names = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line.startswith(" ") and stripped.endswith(":"):
            in_names = stripped == "names:"
            continue
        if not in_names:
            continue
        if stripped.startswith("- "):
            list_names.append(stripped[2:].strip().strip("'\""))
            continue
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            if k.isdigit():
                names[int(k)] = v.strip().strip("'\"")
    if names:
        return [names[i] for i in sorted(names)]
    return list_names or None


def resolve_dataset(data: str | Path | None = None) -> tuple[Path, list[str]]:
    """Trả về (data_dir, class_names) từ đường dẫn dataset hoặc data.yaml.

    Hỗ trợ:
    - None -> data/ua-detrac (mặc định cũ)
    - đường dẫn tới thư mục dataset có images/labels và (tuỳ chọn) data.yaml
    - đường dẫn tới data.yaml
    """
    if data is None:
        data_dir = DATA
    else:
        data_dir = Path(data).expanduser()
        if not data_dir.is_absolute():
            # cho phép truyền tương đối từ cwd hoặc từ repo root
            cand = (Path.cwd() / data_dir)
            cand2 = (ROOT / data_dir)
            if cand.exists():
                data_dir = cand
            elif cand2.exists():
                data_dir = cand2
            else:
                data_dir = cand

    names = list(DEFAULT_CLASS_NAMES)
    if data_dir.is_file() and data_dir.suffix in {".yaml", ".yml"}:
        yaml_path = data_dir
        data_dir = yaml_path.parent
        parsed = _parse_simple_yaml_names(yaml_path)
        if parsed:
            names = parsed
        return data_dir, names

    yaml_path = data_dir / "data.yaml"
    if yaml_path.exists():
        parsed = _parse_simple_yaml_names(yaml_path)
        if parsed:
            names = parsed
    return data_dir, names


# %% [markdown]
# ## 1. Dữ liệu
#
# Ảnh đã ở 640x640, nhãn YOLO chuẩn hoá. Hàm `build_targets` biến nhãn thành
# heatmap 4 lớp + kích thước + offset tại tâm vật thể.

# %%
class VehicleDataset(Dataset):
    """Đọc ảnh + nhãn YOLO, augment nhẹ (flip, màu, scale/pad/crop)."""

    def __init__(self, split: str, imgsz: int = 640, augment: bool = False, data_dir: str | Path | None = None):
        base = Path(data_dir) if data_dir is not None else DATA
        # Hỗ trợ cả 2 layout: <base>/images/<split> (UA-DETRAC) và <base>/<split>/images (Roboflow)
        img_candidates = [base / "images" / split, base / split / "images", base / split]
        lbl_candidates = [base / "labels" / split, base / split / "labels", base / "labels"]
        self.img_dir = next((p for p in img_candidates if p.exists()), img_candidates[0])
        self.lbl_dir = next((p for p in lbl_candidates if p.exists()), lbl_candidates[0])
        exts = {"*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"}
        paths = []
        for ext in exts:
            paths.extend(self.img_dir.glob(ext))
            paths.extend(self.img_dir.glob(ext.upper()))
        self.paths = sorted(set(paths))
        self.imgsz = imgsz
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def _read_labels(self, img_w: int, img_h: int, path: Path):
        boxes, labels = [], []
        lbl = self.lbl_dir / f"{path.stem}.txt"
        if not lbl.exists():
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, x, y, w, h = parts
            x, y, w, h = map(float, (x, y, w, h))
            boxes.append(
                [
                    (x - w / 2) * img_w,
                    (y - h / 2) * img_h,
                    (x + w / 2) * img_w,
                    (y + h / 2) * img_h,
                ]
            )
            labels.append(int(cls))
        return np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(labels, np.int64)

    def _augment(self, img, boxes, labels):
        h, w = img.shape[:2]

        if random.random() < 0.5:
            img = img[:, ::-1]
            boxes = boxes.copy()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        if random.random() < 0.7:
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if random.random() < 0.7:
            s = random.uniform(0.8, 1.25)
            nw, nh = int(round(w * s)), int(round(h * s))
            img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            boxes2 = boxes * s
            if nw <= w and nh <= h:
                canvas = np.full((h, w, 3), 114, np.uint8)
                ox = random.randint(0, w - nw)
                oy = random.randint(0, h - nh)
                canvas[oy : oy + nh, ox : ox + nw] = img2
                boxes2 = boxes2 + np.array([ox, oy, ox, oy], np.float32)
            else:
                ox = random.randint(0, max(0, nw - w))
                oy = random.randint(0, max(0, nh - h))
                canvas = img2[oy : oy + h, ox : ox + w]
                boxes2 = boxes2 - np.array([ox, oy, ox, oy], np.float32)
            img = canvas
            boxes = boxes2

        boxes = boxes.copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        keep = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        return img, boxes[keep], labels[keep]

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        # cv2.imread không đọc được đường dẫn Unicode trên Windows, dùng imdecode.
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Không đọc được ảnh: {path}")
        h, w = img.shape[:2]
        boxes, labels = self._read_labels(w, h, path)

        if self.augment and len(boxes):
            img, boxes, labels = self._augment(img, boxes, labels)

        if (w, h) != (self.imgsz, self.imgsz):
            sx, sy = self.imgsz / w, self.imgsz / h
            img = cv2.resize(img, (self.imgsz, self.imgsz))
            boxes = boxes * np.array([sx, sy, sx, sy], np.float32)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1)).contiguous()

        return (
            img,
            torch.from_numpy(boxes),
            torch.from_numpy(labels.astype(np.int64)),
        )


def collate_fn(batch):
    images, boxes, labels = zip(*batch)
    return torch.stack(images), list(boxes), list(labels)


def build_targets(boxes, labels, out_h, out_w, stride, num_classes, device):
    """Tạo heatmap Gaussian, wh và offset cho một ảnh (tính trên CPU rồi chuyển GPU)."""
    hm = np.zeros((num_classes, out_h, out_w), dtype=np.float32)
    wh = np.zeros((2, out_h, out_w), dtype=np.float32)
    off = np.zeros((2, out_h, out_w), dtype=np.float32)
    mask = np.zeros((out_h, out_w), dtype=bool)

    for box, cls in zip(boxes, labels):
        x1, y1, x2, y2 = [float(v) for v in box]
        cx = (x1 + x2) / 2.0 / stride
        cy = (y1 + y2) / 2.0 / stride
        bw = (x2 - x1) / stride
        bh = (y2 - y1) / stride
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < out_w and 0 <= iy < out_h):
            continue

        sigma = max(1.0, min(bw, bh) / 6.0)
        radius = max(1, int(3 * sigma))
        x0, x1i = max(0, ix - radius), min(out_w, ix + radius + 1)
        y0, y1i = max(0, iy - radius), min(out_h, iy + radius + 1)
        xs = np.arange(x0, x1i, dtype=np.float32)
        ys = np.arange(y0, y1i, dtype=np.float32)
        gauss = np.exp(
            -((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2) / (2 * sigma * sigma)
        )
        region = hm[cls, y0:y1i, x0:x1i]
        np.maximum(region, gauss, out=region)

        hm[cls, iy, ix] = 1.0
        wh[0, iy, ix] = bw
        wh[1, iy, ix] = bh
        off[0, iy, ix] = cx - ix
        off[1, iy, ix] = cy - iy
        mask[iy, ix] = True

    return (
        torch.from_numpy(hm).to(device, non_blocking=True),
        torch.from_numpy(wh).to(device, non_blocking=True),
        torch.from_numpy(off).to(device, non_blocking=True),
        torch.from_numpy(mask).to(device, non_blocking=True),
    )


# %% [markdown]
# ## 2. Kiến trúc CustomNet
#
# Backbone 3 stage + neck + head 1x1. Toàn bộ trọng số khởi tạo ngẫu nhiên
# (Kaiming), **không nạp pretrained**.

# %%
def conv_bn(in_c: int, out_c: int, k: int = 3, s: int = 1) -> nn.Sequential:
    p = k // 2
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, s, p, bias=False),
        nn.BatchNorm2d(out_c),
        nn.SiLU(inplace=True),
    )


class CustomDetector(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, width=(32, 64, 128, 192)):
        super().__init__()
        c1, c2, c3, c4 = width
        self.stem = nn.Sequential(conv_bn(3, c1, 3, 2), conv_bn(c1, c1))
        self.down1 = nn.Sequential(conv_bn(c1, c2, 3, 2), conv_bn(c2, c2))
        self.down2 = nn.Sequential(conv_bn(c2, c3, 3, 2), conv_bn(c3, c3))
        self.neck = nn.Sequential(conv_bn(c3, c4), conv_bn(c4, c4))
        self.head = nn.Sequential(conv_bn(c4, c4), nn.Conv2d(c4, num_classes + 4, 1))
        self.stride = 8
        self.num_classes = num_classes
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # heatmap ban đầu thiên về 0.1 (ổn định focal loss)
        nn.init.constant_(self.head[-1].bias[: self.num_classes], -2.19)
        nn.init.zeros_(self.head[-1].bias[self.num_classes :])

    def forward(self, x):
        x = self.stem(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.neck(x)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# %% [markdown]
# ## 3. Loss, decode và mAP
#
# - Heatmap: focal loss kiểu CornerNet (giảm mất cân bằng foreground/background).
# - Kích thước + offset: L1 tại đúng ô tâm.
# - mAP: 101-point interpolation, IoU 0.5:0.05:0.95 (giống COCO/YOLO).

# %%
def detection_loss(pred, boxes_list, labels_list, device):
    """pred: (B, C+4, H, W). Trả về loss tổng + 3 thành phần."""
    pred = pred.float()  # focal loss cộng dồn dễ tràn fp16 -> tính bằng fp32
    b, c, h, w = pred.shape
    num_classes = c - 4
    stride = 8
    hm_pred = pred[:, :num_classes]
    wh_pred = pred[:, num_classes : num_classes + 2]
    off_pred = pred[:, num_classes + 2 :]

    hms, whs, offs, masks = [], [], [], []
    for i in range(b):
        hm, wh, off, mask = build_targets(
            boxes_list[i], labels_list[i], h, w, stride, num_classes, device
        )
        hms.append(hm)
        whs.append(wh)
        offs.append(off)
        masks.append(mask)

    hm_t = torch.stack(hms)
    wh_t = torch.stack(whs)
    off_t = torch.stack(offs)
    mask = torch.stack(masks).unsqueeze(1).float()

    p = hm_pred.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = hm_t.eq(1).float()
    neg = hm_t.lt(1).float()
    pos_loss = -((1 - p) ** 2) * torch.log(p) * pos
    neg_loss = -((1 - hm_t) ** 4) * (p**2) * torch.log(1 - p) * neg
    num_pos = pos.sum().clamp(min=1.0)
    hm_loss = (pos_loss.sum() + neg_loss.sum()) / num_pos

    wh_loss = (F.l1_loss(wh_pred, wh_t, reduction="none") * mask).sum() / (2 * num_pos)
    off_loss = (F.l1_loss(off_pred, off_t, reduction="none") * mask).sum() / (2 * num_pos)
    total = hm_loss + 1.0 * wh_loss + 0.1 * off_loss
    return total, hm_loss.detach(), wh_loss.detach(), off_loss.detach()


@torch.no_grad()
def decode_predictions(pred, conf_thresh=0.05, topk=100, nms_iou=0.5):
    """pred: (C+4, H, W) -> boxes (N,4) pixel, scores (N,), classes (N,)."""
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
    bw = wh[0, iy, ix] * 8.0
    bh = wh[1, iy, ix] * 8.0
    cx = (ix.float() + off[0, iy, ix]) * 8.0
    cy = (iy.float() + off[1, iy, ix]) * 8.0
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


def box_iou_np(a, b):
    """a: (4,), b: (M,4) -> (M,) IoU."""
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2])
    y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def compute_ap(recall, precision):
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    grid = np.linspace(0, 1, 101)
    return float(np.mean(np.interp(grid, mrec, mpre)))


def _collect_predictions(model, loader, device, conf_thresh, topk):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for images, boxes, labels in loader:
            out = model(images.to(device, non_blocking=True))
            for i in range(len(images)):
                b, s, c = decode_predictions(out[i], conf_thresh=conf_thresh, topk=topk)
                preds.append((b.cpu().numpy(), s.cpu().numpy(), c.cpu().numpy()))
                gts.append((boxes[i].numpy(), labels[i].numpy()))
    return preds, gts


def _ap_for_class(preds, gts, cls, iou_thr):
    entries = []
    for img, (b, s, c) in enumerate(preds):
        m = c == cls
        for box, score in zip(b[m], s[m]):
            entries.append((float(score), img, box))
    entries.sort(key=lambda x: -x[0])

    npos = int(sum(int((lab == cls).sum()) for _, lab in gts))
    if npos == 0:
        return float("nan")

    matched = [np.zeros(len(g[0]), dtype=bool) for g in gts]
    tp = np.zeros(len(entries), dtype=np.float32)
    fp = np.zeros(len(entries), dtype=np.float32)
    for k, (_, img, box) in enumerate(entries):
        gb, gl = gts[img]
        m = gl == cls
        if m.sum() == 0:
            fp[k] = 1
            continue
        ious = box_iou_np(box, gb[m])
        j = int(ious.argmax())
        gi = int(np.where(m)[0][j])
        if ious[j] >= iou_thr and not matched[img][gi]:
            tp[k] = 1
            matched[img][gi] = True
        else:
            fp[k] = 1

    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    recall = tp_c / npos
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    return compute_ap(recall, precision)


def pr_curve(preds, gts, cls, iou_thr=0.5):
    """Trả về (recall, precision) để vẽ đường cong PR."""
    entries = []
    for img, (b, s, c) in enumerate(preds):
        m = c == cls
        for box, score in zip(b[m], s[m]):
            entries.append((float(score), img, box))
    entries.sort(key=lambda x: -x[0])
    npos = int(sum(int((lab == cls).sum()) for _, lab in gts))
    if npos == 0 or not entries:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0])

    matched = [np.zeros(len(g[0]), dtype=bool) for g in gts]
    tp = np.zeros(len(entries), dtype=np.float32)
    fp = np.zeros(len(entries), dtype=np.float32)
    for k, (_, img, box) in enumerate(entries):
        gb, gl = gts[img]
        m = gl == cls
        if m.sum() == 0:
            fp[k] = 1
            continue
        ious = box_iou_np(box, gb[m])
        j = int(ious.argmax())
        gi = int(np.where(m)[0][j])
        if ious[j] >= iou_thr and not matched[img][gi]:
            tp[k] = 1
            matched[img][gi] = True
        else:
            fp[k] = 1
    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    return tp_c / npos, tp_c / np.maximum(tp_c + fp_c, 1e-9)


def confusion_matrix(preds, gts, conf_thresh=0.25, iou_thr=0.5, num_classes: int | None = None):
    """Ma trận nhầm lẫn (num_classes+1)x(num_classes+1): lớp + background."""
    n = (NUM_CLASSES if num_classes is None else num_classes) + 1
    cm = np.zeros((n, n), dtype=np.int64)
    for img, (b, s, c) in enumerate(preds):
        gb, gl = gts[img]
        used = np.zeros(len(gb), dtype=bool)
        for k in np.argsort(-s):
            if s[k] < conf_thresh:
                break
            m = gl == c[k]
            if m.sum() == 0:
                cm[NUM_CLASSES, c[k]] += 1
                continue
            ious = box_iou_np(b[k], gb[m])
            j = int(ious.argmax())
            gi = int(np.where(m)[0][j])
            if ious[j] >= iou_thr and not used[gi]:
                cm[gl[gi], c[k]] += 1
                used[gi] = True
            else:
                cm[n - 1, c[k]] += 1
        for gi in range(len(gb)):
            if not used[gi]:
                cm[gl[gi], n - 1] += 1
    return cm


def evaluate(model, loader, device, conf_thresh=0.05, topk=100, iou_thrs=(0.5,), class_names=None):
    """Trả về dict: mAP@50, mAP@50-95, P/R/F1 tại conf 0.25, AP từng lớp."""
    names = list(CLASS_NAMES) if class_names is None else list(class_names)
    num_classes = len(names)
    preds, gts = _collect_predictions(model, loader, device, conf_thresh, topk)
    valid = [c for c in range(num_classes) if any((lab == c).any() for _, lab in gts)]

    aps = np.full((num_classes, len(iou_thrs)), np.nan, dtype=np.float32)
    for cls in valid:
        for ti, thr in enumerate(iou_thrs):
            aps[cls, ti] = _ap_for_class(preds, gts, cls, thr)

    map50 = float(np.nanmean(aps[valid, 0])) if valid else 0.0
    map5095 = float(np.nanmean(aps[valid])) if valid else 0.0

    # P/R/F1 tại conf 0.25, IoU 0.5 (dùng cho bảng so sánh)
    tp = fp = 0
    npos = 0
    for img, (b, s, c) in enumerate(preds):
        gb, gl = gts[img]
        npos += len(gl)
        order = np.argsort(-s)
        used = np.zeros(len(gb), dtype=bool)
        for k in order:
            if s[k] < 0.25:
                break
            m = gl == c[k]
            if m.sum() == 0:
                fp += 1
                continue
            ious = box_iou_np(b[k], gb[m])
            j = int(ious.argmax())
            gi = int(np.where(m)[0][j])
            if ious[j] >= 0.5 and not used[gi]:
                tp += 1
                used[gi] = True
            else:
                fp += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(npos, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    return {
        "mAP@50": map50,
        "mAP@50-95": map5095,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ap_per_class": {names[c]: float(aps[c, 0]) for c in valid},
        "aps": aps,
        "preds": preds,
        "gts": gts,
    }


# %% [markdown]
# ## 4. Huấn luyện
#
# AdamW + cosine schedule + AMP. Đánh giá val mỗi epoch bằng mAP@50 để chọn
# checkpoint; lưu `best.pt` theo mAP@50-95 (đánh giá đầy đủ ở epoch cuối).

# %%
def train_model(
    name: str,
    width,
    epochs: int = 60,
    batch_size: int = 8,
    lr: float = 2e-3,
    device: str | None = None,
    out_dir: Path | None = None,
    seed: int = 0,
    patience: int = 12,
    log_fn=print,
    data: str | Path | None = None,
    class_names: list[str] | None = None,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir, names = resolve_dataset(data)
    if class_names:
        names = list(class_names)

    out_dir = Path(out_dir) if out_dir else ROOT / "outputs" / "custom" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = VehicleDataset("train", augment=True, data_dir=data_dir)
    val_ds = VehicleDataset("val", augment=False, data_dir=data_dir)
    if len(train_ds) == 0:
        raise RuntimeError(
            f"Không thấy dữ liệu trong {data_dir}. "
            "Với UA-DETRAC chạy `python customnet/prepare_data.py`. "
            "Với Roboflow chạy `make data && make split` rồi truyền --data data/<dataset>/data.yaml."
        )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
        pin_memory=True, collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=True, collate_fn=collate_fn,
    )

    model = CustomDetector(num_classes=len(names), width=width).to(device)
    n_params = count_parameters(model)
    log_fn(
        f"[{name}] tham số: {n_params:,} | classes: {len(names)} {names} | "
        f"train: {len(train_ds)} | val: {len(val_ds)} | data: {data_dir}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_map = -1.0
    bad_epochs = 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running = np.zeros(3, dtype=np.float64)
        n_batches = 0
        for images, boxes, labels in train_loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                pred = model(images)
                loss, l_hm, l_wh, l_off = detection_loss(pred, boxes, labels, device)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            running += [float(loss.detach()), float(l_hm), float(l_wh)]
            n_batches += 1

        sched.step()
        running /= max(n_batches, 1)

        # mAP@50 trên val để theo dõi; mAP@50-95 đầy đủ chỉ ở epoch cuối.
        val = evaluate(model, val_loader, device, iou_thrs=(0.5,), class_names=names)
        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "loss": running[0],
            "loss_hm": running[1],
            "loss_wh": running[2],
            "val_mAP50": val["mAP@50"],
            "val_precision": val["precision"],
            "val_recall": val["recall"],
            "minutes": dt / 60,
        }
        history.append(row)
        log_fn(
            f"[{name}] epoch {epoch:03d}/{epochs} | loss {running[0]:.4f} "
            f"(hm {running[1]:.3f}, wh {running[2]:.3f}) | "
            f"val mAP@50 {val['mAP@50']:.4f} | {dt/60:.1f} phút"
        )

        if val["mAP@50"] > best_map + 1e-4:
            best_map = val["mAP@50"]
            bad_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "width": list(width),
                    "epoch": epoch,
                    "val_mAP50": best_map,
                    "names": names,
                    "num_classes": len(names),
                    "data_dir": str(data_dir),
                },
                out_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log_fn(f"[{name}] early stop tại epoch {epoch} (không cải thiện {patience} epoch)")
                break

    epochs_run = len(history)

    # Đánh giá đầy đủ checkpoint tốt nhất trên val
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    val_full = evaluate(model, val_loader, device, iou_thrs=np.arange(0.5, 1.0, 0.05), class_names=names)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    meta = {
        "name": name,
        "width": list(width),
        "params": n_params,
        "epochs": epochs,
        "epochs_run": epochs_run,
        "batch_size": batch_size,
        "lr": lr,
        "best_epoch": ckpt["epoch"],
        "val_mAP50": val_full["mAP@50"],
        "val_mAP50-95": val_full["mAP@50-95"],
        "train_minutes": round((time.perf_counter() - t0) / 60, 2),
        "data_dir": str(data_dir),
        "class_names": names,
        "num_classes": len(names),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log_fn(
        f"[{name}] XONG | best epoch {ckpt['epoch']} | val mAP@50 {val_full['mAP@50']:.4f} "
        f"| val mAP@50-95 {val_full['mAP@50-95']:.4f} | {meta['train_minutes']:.1f} phút"
    )
    return model, meta, history
