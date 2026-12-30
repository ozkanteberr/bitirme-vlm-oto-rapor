"""Görüntü üzerinde tespit -> evidence.json (detections + counts, method='detection').

    python -m src.detection.infer --config configs/detection.yaml --source img.jpg \
        --id P0003 --dataset vrsbench --out outputs/ev/P0003.json [--merge mevcut.json]

Uydu görüntüsünde --config configs/detection_uydu.yaml (hazır DOTA modeli), İHA görüntüsünde configs/detection.yaml.
--merge verilirse mevcut evidence dosyasına (ör. betimleme modülünün çıktısı) detection
modülü, detections ve counts eklenir; diğer alanlara dokunulmaz.
Saf fonksiyonlar (make_detection, counts_from_detections) takip modülü ve testler tarafından da kullanılır.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import sys
from pathlib import Path

from src.common.config import load_config
from src.evidence.schema import bbox_to_region, validate_evidence


def clip_bbox(bbox, width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    x1, y1 = min(max(x1, 0.0), width - 1.0), min(max(y1, 0.0), height - 1.0)
    x2, y2 = min(max(x2, x1 + 1.0), float(width)), min(max(y2, y1 + 1.0), float(height))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def make_detection(det_id: str, cls: str, cls_tr: str, score: float, bbox, width: int, height: int,
                   frame: int | None = None, fps: float | None = None,
                   track_id: str | None = None) -> dict:
    bb = clip_bbox(bbox, width, height)
    d = {"det_id": det_id, "class": cls, "class_tr": cls_tr,
         "score": round(min(max(float(score), 0.0), 1.0), 4),
         "bbox": bb, "region": bbox_to_region(bb, width, height)}
    if frame is not None:
        d["frame"] = int(frame)
        if fps:
            d["time_s"] = round(frame / fps, 3)
    if track_id is not None:
        d["track_id"] = track_id
    return d


def counts_from_detections(dets: list[dict], threshold: float) -> list[dict]:
    """Görüntü için sınıf başına sayım: güveni eşiğin üstündeki tespitler."""
    by_cls = collections.defaultdict(collections.Counter)
    tr = {}
    for d in dets:
        if d["score"] >= threshold:
            by_cls[d["class"]][d["region"]] += 1
            tr[d["class"]] = d.get("class_tr")
    out = []
    for cls in sorted(by_cls):
        c = {"class": cls, "count": sum(by_cls[cls].values()), "method": "detection",
             "score_threshold": threshold, "by_region": dict(sorted(by_cls[cls].items()))}
        if tr.get(cls):
            c["class_tr"] = tr[cls]
        out.append(c)
    return out


def module_entry(name: str, model: str, version: str, config: str) -> dict:
    return {"name": name, "model": model, "version": version, "config": config,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def merge_into(ev: dict, module: dict, **blocks) -> dict:
    """Aynı adlı modül kaydını değiştirir, verilen blokları (detections, counts, ...) yazar."""
    ev["modules"] = [m for m in ev.get("modules", []) if m["name"] != module["name"]] + [module]
    for k, v in blocks.items():
        if v is not None:
            ev[k] = v
    return ev


def model_name(weights: str | Path, default: str) -> str:
    """Kanıt dosyasına yazılan model adı (configs/report.yaml > detector_classes ile aynı olmalı)."""
    return "centernet-r18-visdrone" if "centernet" in str(weights).lower() else default


def result_boxes(r, inf: dict, names: list[str]):
    """Modelin kutuları. Eğik kutu üreten modelde (oriented: true) kutuyu çevreleyen düz kutu alınır."""
    obb = getattr(r, "obb", None)
    if bool(inf.get("oriented")) != (obb is not None):
        raise ValueError("Ağırlık ile ayar dosyası uyuşmuyor: uydu görüntüsünde configs/detection_uydu.yaml, "
                         "İHA görüntüsünde configs/detection.yaml kendi ağırlığıyla kullanılır")
    if obb is None:
        return r.boxes
    if [str(n) for _, n in sorted(r.names.items())] != names:
        raise ValueError("Modelin sınıfları ayar dosyasındaki sırayla aynı değil")
    return obb


def run_detector(model, image_path: str, cfg: dict) -> tuple[list[dict], int, int]:
    names, names_tr = [c["name"] for c in cfg["classes"]], [c["name_tr"] for c in cfg["classes"]]
    inf = cfg["infer"]
    r = model.predict(image_path, conf=inf["conf"], iou=inf["iou"], imgsz=inf["imgsz"], verbose=False)[0]
    h, w = r.orig_shape
    boxes = result_boxes(r, inf, names)
    dets = []
    for i, (xyxy, conf, c) in enumerate(zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())):
        if int(c) >= len(names):  # ağırlık bu sınıf listesiyle eğitilmemiş (ör. COCO modeli)
            continue
        dets.append(make_detection(f"d{i}", names[int(c)], names_tr[int(c)], conf, xyxy, w, h))
    return dets, w, h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/detection.yaml")
    ap.add_argument("--source", required=True, help="görüntü dosyası")
    ap.add_argument("--id", help="örnek kimliği (varsayılan: dosya adı)")
    ap.add_argument("--dataset", default="other")
    ap.add_argument("--weights", help="config'teki infer.weights yerine")
    ap.add_argument("--merge", help="eklenecek mevcut evidence.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from src.detection.centernet import load_detector

    cfg = load_config(args.config)
    weights = args.weights or cfg["infer"]["weights"]
    dets, w, h = run_detector(load_detector(weights), args.source, cfg)

    if args.merge:
        ev = json.loads(Path(args.merge).read_text(encoding="utf-8"))
    else:
        ev = {"schema_version": "0.1",
              "source": {"id": args.id or Path(args.source).name, "dataset": args.dataset,
                         "media_type": "image", "path": args.source, "width": w, "height": h},
              "modules": []}
    merge_into(ev, module_entry("detection", model_name(weights, cfg["infer"]["model_name"]), Path(weights).name, args.config),
               detections=dets, counts=counts_from_detections(dets, cfg["infer"]["count_score_threshold"]))

    errs = validate_evidence(ev)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(dets)} tespit -> {args.out}", "(GEÇERLİ)" if not errs else f"(HATALI: {errs})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
