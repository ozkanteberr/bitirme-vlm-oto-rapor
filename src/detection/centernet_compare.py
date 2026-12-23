"""Tespit modellerini aynı doğrulama karelerinde ve aynı kodla (src.eval.structured) puanlar.

    python -m src.detection.centernet_compare --config configs/centernet.yaml --out <klasör> \
        --models centernet=<best.pt> yolo11m=<best.pt>

Çıktı: gercek.json (COCO), tahmin_<ad>.json, tespit_modelleri.csv (sınıf başına), tespit_modelleri.json
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
from pathlib import Path

from src.common.config import load_config
from src.eval.structured import detection_metrics


def coco_ground_truth(data_dir: Path, names: list[str], split: str = "val") -> tuple[dict, list[Path]]:
    """YOLO etiketleri -> COCO sözlüğü. image_id görüntü sırası, category_id = sınıf no + 1."""
    from PIL import Image
    paths = sorted((data_dir / "images" / split).glob("*.jpg"))
    images, anns = [], []
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            w, h = im.size
        images.append({"id": i, "file_name": p.name, "width": w, "height": h})
        for line in (data_dir / "labels" / split / f"{p.stem}.txt").read_text(encoding="utf-8").splitlines():
            c, cx, cy, bw, bh = line.split()
            bw, bh = float(bw) * w, float(bh) * h
            box = [float(cx) * w - bw / 2, float(cy) * h - bh / 2, bw, bh]
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(c) + 1, "bbox": box,
                         "area": bw * bh, "iscrowd": 0})
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
    return {"images": images, "annotations": anns, "categories": cats}, paths


def coco_rows(image_id: int, boxes, scores, classes) -> list[dict]:
    """xyxy tensörleri -> COCO tahmin satırları (xywh)."""
    out = []
    for (x1, y1, x2, y2), s, c in zip(boxes.tolist(), scores.tolist(), classes.tolist()):
        x1, y1 = max(0.0, x1), max(0.0, y1)
        if x2 > x1 and y2 > y1:
            out.append({"image_id": image_id, "category_id": int(c) + 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(s)})
    return out


def score(gt: dict, preds: list[dict]) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return detection_metrics(gt, preds)


def score_classes(gt: dict, preds: list[dict]) -> list[dict]:
    rows = [{"class": "tum", **score(gt, preds)}]
    for cat in gt["categories"]:
        sub = {**gt, "categories": [cat],
               "annotations": [a for a in gt["annotations"] if a["category_id"] == cat["id"]]}
        if sub["annotations"]:  # doğrulamada hiç örneği olmayan sınıfın puanı yoktur
            rows.append({"class": cat["name"],
                         **score(sub, [p for p in preds if p["category_id"] == cat["id"]])})
    return rows


def main(argv=None) -> int:
    from src.detection.centernet import load_detector
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/centernet.yaml")
    ap.add_argument("--models", nargs="+", required=True, metavar="AD=AĞIRLIK")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    det_cfg = load_config(cfg["detection"])
    pr, imgsz = cfg["predict"], cfg["train"]["imgsz"]
    gt, paths = coco_ground_truth(Path(det_cfg["convert"]["out_dir"]), [c["name"] for c in det_cfg["classes"]])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gercek.json").write_text(json.dumps(gt), encoding="utf-8")

    rows = []
    for item in args.models:
        name, weights = item.split("=", 1)
        det, preds = load_detector(weights), []
        for i, p in enumerate(paths):
            for r in det.predict(source=str(p), stream=True, conf=pr["conf"], iou=pr["iou"], imgsz=imgsz,
                                 max_det=pr["max_det"], verbose=False):
                preds += coco_rows(i, r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
        (args.out / f"tahmin_{name}.json").write_text(json.dumps(preds), encoding="utf-8")
        for r in score_classes(gt, preds):
            rows.append({"model": name, "class": r["class"], "map50_95": round(r["mAP_50_95"], 4),
                         "map50": round(r["AP50"], 4)})
            print(f"{name:12s} {r['class']:16s} mAP50-95={r['mAP_50_95']:.3f}  mAP50={r['AP50']:.3f}")
    with open(args.out / "tespit_modelleri.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "tespit_modelleri.json").write_text(json.dumps(
        {"models": args.models, "imgsz": imgsz, "predict": pr, "n_images": len(paths), "rows": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
