"""CenterNet (Objects as Points): ResNet-18 + DCNv2 modeli, hedefler, kayıp, çözme ve tahmin.

    python -m src.detection.centernet --image <görüntü> --out <çizim.jpg> [--weights best.pt]

--weights verilmezse COCO ağırlığıyla çalışır: eğitimden önce kurulumun doğru olduğunu görmek için.
Katman adları MMDetection'ın centernet_resnet18_dcnv2 modeliyle aynıdır; COCO ağırlığı bire bir yüklenir,
eksik ya da fazla katman varsa hata verilir. DCNv2 için torchvision kullanılır, ek derleme gerekmez.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import BasicBlock
from torchvision.ops import batched_nms, deform_conv2d

from src.common.config import load_config

STRIDE = 4
MEAN, STD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)
COCO_SHOWN = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


# ---------------------------------------------------------------- model
class DCNv2(nn.Module):
    """Kaymaları ve maskeyi kendisi üreten 3x3 deforme evrişim."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c_out, c_in, 3, 3))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.conv_offset = nn.Conv2d(c_in, 27, 3, padding=1)  # 18 kayma + 9 maske
        nn.init.zeros_(self.conv_offset.weight)
        nn.init.zeros_(self.conv_offset.bias)

    def forward(self, x):
        out = self.conv_offset(x)
        return deform_conv2d(x, out[:, :18], self.weight, padding=1, mask=out[:, 18:].sigmoid())


class ConvBN(nn.Module):
    def __init__(self, conv: nn.Module, channels: int):
        super().__init__()
        self.conv, self.bn = conv, nn.BatchNorm2d(channels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        c_in = 64
        for i, c in enumerate((64, 128, 256, 512), 1):
            s = 1 if i == 1 else 2
            down = None if s == 1 else nn.Sequential(nn.Conv2d(c_in, c, 1, s, bias=False), nn.BatchNorm2d(c))
            setattr(self, f"layer{i}", nn.Sequential(BasicBlock(c_in, c, s, down), BasicBlock(c, c)))
            c_in = c

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x)), inplace=True), 3, 2, 1)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


def _head(c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, c_out, 1))


class CenterNet(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = ResNet18()
        layers, c_in = [], 512
        for c in (256, 128, 64):
            layers += [ConvBN(DCNv2(c_in, c), c),
                       ConvBN(nn.ConvTranspose2d(c, c, 4, 2, 1, bias=False), c)]
            c_in = c
        self.neck = nn.ModuleDict({"deconv_layers": nn.Sequential(*layers)})
        self.bbox_head = nn.ModuleDict({"heatmap_head": _head(num_classes), "wh_head": _head(2),
                                        "offset_head": _head(2)})
        nn.init.constant_(self.bbox_head["heatmap_head"][-1].bias, -2.19)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images):
        """images: (B,3,H,W) RGB, 0-255. Çıktı: ısı haritası (logit), genişlik/yükseklik, kayma."""
        x = (images.float() - self.mean) / self.std
        x = self.neck["deconv_layers"](self.backbone(x))
        h = self.bbox_head
        return h["heatmap_head"](x), h["wh_head"](x), h["offset_head"](x)


def coco_state(url: str) -> dict:
    ckpt = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True, weights_only=True)
    return ckpt["state_dict"]


def load_coco(model: CenterNet, state: dict, class_index: list[int] | None = None) -> None:
    """COCO ağırlığını yükler. class_index: her hedef sınıf için kopyalanacak COCO sınıfı."""
    state = dict(state)
    if class_index is not None:
        for k in ("weight", "bias"):
            name = f"bbox_head.heatmap_head.2.{k}"
            state[name] = state[name][class_index].clone()
    model.load_state_dict(state, strict=True)


# ---------------------------------------------------------------- hedefler ve kayıp
def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> int:
    """Köşeleri bu yarıçap içinde kayan kutunun gerçek kutuyla IoU'su en az min_overlap kalır."""
    s, p, o = h + w, h * w, min_overlap
    # Üç durum: bir köşe içeri biri dışarı; ikisi içeri; ikisi dışarı
    r1 = (s - math.sqrt(s * s - 4 * p * (1 - o) / (1 + o))) / 2
    r2 = (s - math.sqrt(s * s - 4 * p * (1 - o))) / 4
    r3 = (-o * s + math.sqrt((o * s) ** 2 + 4 * o * (1 - o) * p)) / (4 * o)
    return max(0, int(min(r1, r2, r3)))


def draw_gaussian(heat: np.ndarray, cx: int, cy: int, r: int) -> None:
    sigma = (2 * r + 1) / 6
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(x * x + y * y) / (2 * sigma * sigma)).astype(np.float32)
    H, W = heat.shape
    x0, x1, y0, y1 = max(0, cx - r), min(W, cx + r + 1), max(0, cy - r), min(H, cy + r + 1)
    np.maximum(heat[y0:y1, x0:x1], g[y0 - cy + r:y1 - cy + r, x0 - cx + r:x1 - cx + r], out=heat[y0:y1, x0:x1])


def encode(boxes: np.ndarray, classes: np.ndarray, num_classes: int, height: int, width: int) -> dict:
    """xyxy piksel kutuları -> ısı haritası, boyut, kayma ve merkez maskesi (1/4 çözünürlük)."""
    H, W = height // STRIDE, width // STRIDE
    heat = np.zeros((num_classes, H, W), np.float32)
    wh, off = np.zeros((2, H, W), np.float32), np.zeros((2, H, W), np.float32)
    mask = np.zeros((1, H, W), np.float32)
    for (x1, y1, x2, y2), c in zip(boxes / STRIDE, classes):
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix, iy = int(cx), int(cy)
        if w <= 0 or h <= 0 or not (0 <= ix < W and 0 <= iy < H):
            continue
        draw_gaussian(heat[int(c)], ix, iy, gaussian_radius(math.ceil(h), math.ceil(w)))
        wh[:, iy, ix] = w, h
        off[:, iy, ix] = cx - ix, cy - iy
        mask[0, iy, ix] = 1
    return {"heat": heat, "wh": wh, "off": off, "mask": mask}


def centernet_loss(outputs, target: dict, wh_weight: float, offset_weight: float) -> tuple[torch.Tensor, dict]:
    logits, wh, off = (o.float() for o in outputs)
    gt = target["heat"]
    pos = gt.eq(1).float()
    p = logits.sigmoid()
    log_p, log_not_p = F.logsigmoid(logits), F.logsigmoid(-logits)
    n_pos = pos.sum().clamp(min=1)
    heat = -(pos * (1 - p) ** 2 * log_p + (1 - pos) * (1 - gt) ** 4 * p ** 2 * log_not_p).sum() / n_pos
    n_box = target["mask"].sum().clamp(min=1)
    l_wh = ((wh - target["wh"]).abs() * target["mask"]).sum() / n_box
    l_off = ((off - target["off"]).abs() * target["mask"]).sum() / n_box
    total = heat + wh_weight * l_wh + offset_weight * l_off
    return total, {"heat": heat.detach(), "wh": l_wh.detach(), "off": l_off.detach()}


def decode(outputs, topk: int = 300) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Yerel tepe noktalarından kutular: (B,K,4) xyxy girdi pikseli, (B,K) puan, (B,K) sınıf."""
    logits, wh, off = (o.float() for o in outputs)
    heat = logits.sigmoid()
    heat = heat * (F.max_pool2d(heat, 3, 1, 1) == heat)
    B, C, H, W = heat.shape
    scores, idx = heat.view(B, -1).topk(min(topk, C * H * W))
    cls, cell = idx // (H * W), idx % (H * W)
    take = cell.unsqueeze(1).expand(-1, 2, -1)
    wh, off = wh.view(B, 2, -1).gather(2, take), off.view(B, 2, -1).gather(2, take)
    centre = torch.stack([(cell % W).float(), (cell // W).float()], 1) + off
    boxes = torch.cat([centre - wh / 2, centre + wh / 2], 1).transpose(1, 2) * STRIDE
    return boxes, scores, cls


# ---------------------------------------------------------------- tahmin
def letterbox(img: np.ndarray, imgsz: int) -> tuple[np.ndarray, float]:
    """Uzun kenarı imgsz yapar, sağdan ve alttan 32'nin katına tamamlar."""
    import cv2
    h, w = img.shape[:2]
    s = imgsz / max(h, w)
    nh, nw = round(h * s), round(w * s)
    out = np.zeros((math.ceil(nh / 32) * 32, math.ceil(nw / 32) * 32, 3), np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out, s


@torch.no_grad()
def predict_image(model: CenterNet, rgb: np.ndarray, imgsz: int, conf: float, iou: float, max_det: int = 300):
    """Tek görüntü -> (xyxy özgün piksel, puan, sınıf); puana göre azalan."""
    device = next(model.parameters()).device
    x, s = letterbox(rgb, imgsz)
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        out = model(x)
    boxes, scores, cls = (t[0] for t in decode(out, max_det))
    boxes = boxes / s
    h, w = rgb.shape[:2]
    boxes = torch.stack([boxes[:, 0].clamp(0, w), boxes[:, 1].clamp(0, h),
                         boxes[:, 2].clamp(0, w), boxes[:, 3].clamp(0, h)], 1)
    keep = (scores >= conf) & (boxes[:, 2] - boxes[:, 0] > 0) & (boxes[:, 3] - boxes[:, 1] > 0)
    boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    k = batched_nms(boxes, scores, cls, iou)
    return boxes[k], scores[k], cls[k]


class CenterNetDetector:
    """ultralytics YOLO.predict ile aynı biçimde sonuç verir; takip ayar kodu iki modeli de kullanabilir."""

    def __init__(self, weights: str | Path, device: str | None = None):
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        self.names = ckpt["names"]
        self.model = CenterNet(len(self.names))
        self.model.load_state_dict(ckpt["model"])
        self.model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()

    def predict(self, source, conf=0.25, iou=0.7, imgsz=960, max_det=300, stream=False, verbose=False):
        """source: görüntü, video, kare klasörü ya da BGR dizi (ultralytics gibi). Her kare için .boxes (xyxy, conf, cls) ve .orig_shape."""
        results = self._results(source, conf, iou, imgsz, max_det)
        return results if stream else list(results)

    def _results(self, source, conf, iou, imgsz, max_det):
        frames = [source[..., ::-1].copy()] if isinstance(source, np.ndarray) else read_frames(Path(source))
        for rgb in frames:
            b, s, c = predict_image(self.model, rgb, imgsz, conf, iou, max_det)
            yield SimpleNamespace(boxes=SimpleNamespace(xyxy=b, conf=s, cls=c), orig_shape=rgb.shape[:2])


def read_rgb(path: Path) -> np.ndarray:
    import cv2
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_frames(source: Path):
    import cv2
    if source.is_dir():
        yield from map(read_rgb, sorted(p for p in source.iterdir() if p.suffix.lower() in (".jpg", ".png")))
    elif source.suffix.lower() in (".jpg", ".jpeg", ".png"):
        yield read_rgb(source)
    else:
        cap = cv2.VideoCapture(str(source))
        while (ok_frame := cap.read())[0]:
            yield cv2.cvtColor(ok_frame[1], cv2.COLOR_BGR2RGB)
        cap.release()


def is_centernet(weights: str | Path) -> bool:
    return "centernet" in str(weights).lower()


def load_detector(weights: str | Path):
    """Ağırlık yolunda 'centernet' geçiyorsa CenterNet, yoksa YOLO."""
    if is_centernet(weights):
        return CenterNetDetector(weights)
    from ultralytics import YOLO
    return YOLO(str(weights))


def main(argv=None) -> int:
    import collections

    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/centernet.yaml")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--weights", help="verilmezse COCO ağırlığı")
    ap.add_argument("--conf", type=float, default=0.3)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.weights:
        det = CenterNetDetector(args.weights)
        model, names = det.model, dict(enumerate(det.names))
    else:
        model, names = CenterNet(80), COCO_SHOWN
        load_coco(model, coco_state(cfg["pretrained"]["url"]))
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    rgb = read_rgb(args.image)
    boxes, scores, cls = predict_image(model, rgb, cfg["train"]["imgsz"], args.conf, 0.7)
    img, counts = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), collections.Counter()
    for b, s, c in zip(boxes.round().int().tolist(), scores.tolist(), cls.tolist()):
        if c not in names:
            continue
        counts[names[c]] += 1
        cv2.rectangle(img, b[:2], b[2:], (0, 200, 255), 2)
        cv2.putText(img, f"{names[c]} {s:.2f}", (b[0], b[1] - 3), 0, 0.5, (0, 200, 255), 1)
    cv2.imwrite(str(args.out), img)
    print("Bulunanlar:", dict(counts), "->", args.out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
