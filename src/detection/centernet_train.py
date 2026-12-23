"""CenterNet'i VisDrone üzerinde ince ayarlar (COCO ağırlığından).

    python -m src.detection.centernet_train --config configs/centernet.yaml \
        [--epochs 1 --limit-train 200 --limit-val 20 --name deneme]

Önce: python -m src.detection.visdrone_to_yolo --config configs/detection.yaml --splits train val
Aynı komut yeniden çalıştırılırsa son tamamlanan epoch'tan sürer (yerelde yoksa Drive kopyasından).
Çıktı: <out_dir>/<name>/ best.pt (doğrulama mAP'si en yüksek epoch, EMA ağırlığı), son_a.pt / son_b.pt
(sırayla yazılır, biri bozulursa öteki kalır), results.csv, ayar.json
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.config import load_config
from src.detection.centernet import (CenterNet, centernet_loss, coco_state, encode, load_coco, predict_image,
                                     read_rgb)
from src.detection.centernet_compare import coco_ground_truth, coco_rows, score

CHECKPOINTS = ("son_a.pt", "son_b.pt")


def read_labels(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [list(map(float, ln.split())) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    a = np.array(rows, np.float32).reshape(-1, 5)
    c, wh = a[:, 1:3] * (w, h), a[:, 3:5] * (w, h)
    return np.concatenate([c - wh / 2, c + wh / 2], 1), a[:, 0].astype(int)


def crop_boxes(boxes: np.ndarray, classes: np.ndarray, width: int, height: int, min_px: float = 2.0):
    """Merkezi pencerede kalan kutular, pencereye kırpılmış olarak."""
    if not len(boxes):
        return boxes, classes
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    keep = ((centre >= 0) & (centre < (width, height))).all(1)
    boxes = np.clip(boxes[keep], 0, (width, height, width, height)).astype(np.float32)
    big = (boxes[:, 2:] - boxes[:, :2] >= min_px).all(1)
    return boxes[big], classes[keep][big]


class VisDroneCenter(Dataset):
    """Rastgele ölçek + kırpma + yatay çevirme + renk oynaması; hedefler 1/4 çözünürlükte."""

    def __init__(self, data_dir: Path, num_classes: int, tr: dict, limit: int | None = None):
        paths = sorted((data_dir / "images" / "train").glob("*.jpg"))
        if limit:
            paths = random.Random(tr["seed"]).sample(paths, min(limit, len(paths)))
        self.paths, self.labels = paths, data_dir / "labels" / "train"
        self.num_classes, self.tr = num_classes, tr

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2
        tr, p = self.tr, self.paths[i]
        H, W = tr["crop"]
        img = read_rgb(p)
        h, w = img.shape[:2]
        boxes, classes = read_labels(self.labels / f"{p.stem}.txt", w, h)
        s = tr["imgsz"] / max(h, w) * random.uniform(*tr["scale"])
        # Görüntü pencereden büyükse içinden kırpılır, küçükse pencerenin içinde rastgele yere konur.
        tx, ty = random.uniform(*sorted((0, W - w * s))), random.uniform(*sorted((0, H - h * s)))
        flip = random.random() < tr["flip"]
        # OpenCV piksel merkezlerini, kutular piksel kenarlarını sayar; yarım piksellik fark burada giderilir.
        sx, ox = (-s, W - tx - (s + 1) / 2) if flip else (s, tx + (s - 1) / 2)
        img = cv2.warpAffine(img, np.array([[sx, 0, ox], [0, s, ty + (s - 1) / 2]], np.float32), (W, H),
                             flags=cv2.INTER_LINEAR)
        boxes = boxes * s + np.array([tx, ty, tx, ty], np.float32)
        if flip:
            boxes = np.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], 1)
        boxes, classes = crop_boxes(boxes, classes, W, H)
        if tr["color"]:
            b, c, d = (1 + random.uniform(-tr["color"], tr["color"]) for _ in range(3))
            x = img.astype(np.float32)
            grey = x.mean(2, keepdims=True)
            x = ((x - grey) * d + grey - x.mean()) * c + x.mean() * b
            img = np.clip(x, 0, 255).astype(np.uint8)
        t = {k: torch.from_numpy(v) for k, v in encode(boxes, classes, self.num_classes, H, W).items()}
        return torch.from_numpy(img).permute(2, 0, 1).contiguous(), t


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def lr_factor(step: int, total: int, warmup: int, floor: float = 0.01) -> float:
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return floor + (1 - floor) * (1 + math.cos(math.pi * min(1.0, t))) / 2


@torch.no_grad()
def update_ema(ema, model, step: int, decay: float) -> None:
    d = decay * (1 - math.exp(-(step + 1) / 500))  # başta hızlı uyum sağlar
    src = model.state_dict()
    for k, v in ema.state_dict().items():
        if v.dtype.is_floating_point:
            v.lerp_(src[k], 1 - d)
        else:
            v.copy_(src[k])


def newest_checkpoint(dirs: list[Path]) -> dict | None:
    """En ileri epoch'lu okunabilir kayıt; yarım yazılmış dosya atlanır."""
    best = None
    for p in (d / n for d in dirs for n in CHECKPOINTS):
        if not p.exists():
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=True)
        except Exception as e:
            print(f"UYARI: {p} okunamadı, atlanıyor ({type(e).__name__})")
            continue
        if best is None or ck["epoch"] > best["epoch"]:
            best = ck
    return best


def mirror(run: Path, root: str | None, name: str, files: list[str]) -> None:
    """Drive bağlıysa dosyaları kopyalar. Drive hatası eğitimi durdurmaz."""
    if not root:
        return
    if not Path(root).parent.exists():
        print(f"UYARI: {Path(root).parent} yok, sonuçlar Drive'a KOPYALANMADI. Drive bağlı mı, ekip klasörünün "
              "kısayolu 'Drive'ım' içinde mi?", flush=True)
        return
    try:
        dst = Path(root) / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            if (run / f).exists():
                shutil.copyfile(run / f, dst / f)
    except OSError as e:
        print(f"UYARI: Drive'a kopyalanamadı: {e}", flush=True)


def save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def validate(model, gt: dict, paths: list[Path], imgsz: int, pr: dict) -> dict:
    model.eval()
    preds = []
    for i, p in enumerate(paths):
        preds += coco_rows(i, *predict_image(model, read_rgb(p), imgsz, pr["conf"], pr["iou"], pr["max_det"]))
    return score(gt, preds)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/centernet.yaml")
    for k, t in (("epochs", int), ("batch", int), ("lr", float), ("workers", int), ("name", str)):
        ap.add_argument(f"--{k}", type=t, help="config'teki değeri geçersiz kılar")
    ap.add_argument("--limit-train", type=int, help="hızlı deneme: bu kadar eğitim karesi")
    ap.add_argument("--limit-val", type=int)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    det_cfg = load_config(cfg["detection"])
    tr, pr = cfg["train"], cfg["predict"]
    for k in ("epochs", "batch", "lr", "workers", "name"):
        if getattr(args, k) is not None:
            tr[k] = getattr(args, k)
    names = [c["name"] for c in det_cfg["classes"]]
    data_dir = Path(det_cfg["convert"]["out_dir"])
    run = Path(tr["out_dir"]) / tr["name"]
    run.mkdir(parents=True, exist_ok=True)
    settings = {"train": {k: v for k, v in tr.items() if k not in ("out_dir", "mirror_dir", "workers")},
                "predict": pr, "names": names, "limit_train": args.limit_train, "limit_val": args.limit_val}

    random.seed(tr["seed"])
    np.random.seed(tr["seed"])
    torch.manual_seed(tr["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = VisDroneCenter(data_dir, len(names), tr, args.limit_train)
    gt, val_paths = coco_ground_truth(data_dir, names)
    if args.limit_val:
        val_paths = val_paths[::max(1, len(val_paths) // args.limit_val)][:args.limit_val]
        keep = {p.name for p in val_paths}
        old = [im["id"] for im in gt["images"] if im["file_name"] in keep]
        new_id = {o: n for n, o in enumerate(old)}
        gt["images"] = [{**im, "id": new_id[im["id"]]} for im in gt["images"] if im["id"] in new_id]
        gt["annotations"] = [{**a, "image_id": new_id[a["image_id"]]} for a in gt["annotations"]
                             if a["image_id"] in new_id]
    print(f"{len(data)} eğitim karesi, {len(val_paths)} doğrulama karesi, cihaz: {device}", flush=True)
    loader = DataLoader(data, tr["batch"], shuffle=True, drop_last=len(data) > tr["batch"],
                        num_workers=tr["workers"], pin_memory=device.type == "cuda", worker_init_fn=seed_worker)

    model = CenterNet(len(names)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    start, best, history = 0, -1.0, []
    mirror_run = [Path(tr["mirror_dir"]) / tr["name"]] if tr.get("mirror_dir") else []
    ck = newest_checkpoint([run, *mirror_run])
    if ck:
        if ck["settings"] != settings:
            raise SystemExit(f"{run} başka ayarlarla başlatılmış. Aynı ayarları ya da yeni bir --name kullanın.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        if not (run / "best.pt").exists() and mirror_run and (mirror_run[0] / "best.pt").exists():
            shutil.copyfile(mirror_run[0] / "best.pt", run / "best.pt")
        print(f"Kaldığı yerden: {start}/{tr['epochs']} epoch bitmiş", flush=True)
    else:
        index = [cfg["pretrained"]["coco_index"][n] for n in names]
        load_coco(model, coco_state(cfg["pretrained"]["url"]), index)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if ck:
        ema.load_state_dict(ck["ema"])
    (run / "ayar.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

    total = tr["epochs"] * len(loader)
    for epoch in range(start, tr["epochs"]):
        torch.manual_seed(tr["seed"] + epoch)  # devam eden eğitim her epoch'ta aynı karıştırmayı kullanır
        model.train()
        t0, sums, n_ok = time.time(), {}, 0
        for i, (images, target) in enumerate(loader):
            step = epoch * len(loader) + i
            for g in opt.param_groups:
                g["lr"] = tr["lr"] * lr_factor(step, total, tr["warmup_steps"])
            images = images.to(device, non_blocking=True)
            target = {k: v.to(device, non_blocking=True) for k, v in target.items()}
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(images)
            loss, parts = centernet_loss(out, target, tr["wh_weight"], tr["offset_weight"])
            if not torch.isfinite(loss):
                raise SystemExit(f"Kayıp sonsuz/NaN oldu (epoch {epoch + 1}, adım {i}); öğrenme hızını düşürün.")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            update_ema(ema, model, step, tr["ema"])
            for k, v in {"loss": loss.detach(), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n_ok += 1
            if i % 50 == 0:
                print(f"  epoch {epoch + 1} {i}/{len(loader)} kayıp={sums['loss'] / n_ok:.3f} "
                      f"{(time.time() - t0) / n_ok:.2f} sn/adım", flush=True)
        t_train = time.time() - t0
        m = validate(ema, gt, val_paths, tr["imgsz"], pr)
        row = {"epoch": epoch + 1, **{k: round(v / n_ok, 4) for k, v in sums.items()},
               "map50_95": round(m["mAP_50_95"], 4), "map50": round(m["AP50"], 4),
               "train_s": round(t_train), "val_s": round(time.time() - t0 - t_train)}
        history.append(row)
        print(row, flush=True)
        changed = ["results.csv", "ayar.json"]
        if m["mAP_50_95"] > best:
            best = m["mAP_50_95"]
            save({"model": ema.state_dict(), "names": names, "epoch": epoch + 1, "map50_95": best}, run / "best.pt")
            changed.append("best.pt")
        last = CHECKPOINTS[epoch % 2]
        save({"epoch": epoch + 1, "model": model.state_dict(), "ema": ema.state_dict(),
              "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "best": best, "history": history,
              "settings": settings}, run / last)
        with open(run / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        mirror(run, tr.get("mirror_dir"), tr["name"], changed + [last])
    top = max(history, key=lambda r: r["map50_95"])
    print(f"BİTTİ. En iyi epoch {top['epoch']}: mAP50-95={top['map50_95']} mAP50={top['map50']} -> {run}", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
