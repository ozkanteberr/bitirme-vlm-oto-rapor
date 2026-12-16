"""Ortak değerlendirme: COCO bbox mAP, sınıf eşleşmeli MOT IDF1/MOTA ve sayım MAE.

Bu adaptörler ham VisDrone dönüştürücüsü değildir; değerlendirmeye hazır veri ister.
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import math
from pathlib import Path

from src.captioning.dataset import ROOT, digest
from src.common.config import load_config
from src.common.io import read_jsonl


def counts_mae(predictions, references, classes):
    def index(rows):
        result = {}
        for row in rows:
            if row["id"] in result:
                raise ValueError("Tekrarlanan sayım kimliği")
            counts = row["counts"]
            if set(counts) - set(classes) or any(type(n) is not int or n < 0 for n in counts.values()):
                raise ValueError("Sayım sınıfı/değeri geçersiz")
            result[row["id"]] = counts
        return result
    pred, refs = index(predictions), index(references)
    if not refs or set(pred) != set(refs) or not classes or len(classes) != len(set(classes)):
        raise ValueError("Sayım örnekleri/sınıfları eksik veya eşleşmiyor")
    by_class = {c: sum(abs(pred[sid].get(c, 0) - refs[sid].get(c, 0)) for sid in refs) / len(refs)
                for c in classes}
    return {"MAE": sum(by_class.values()) / len(classes), "per_class_MAE": by_class,
            "total_count_MAE": sum(abs(sum(pred[sid].values()) - sum(refs[sid].values())) for sid in refs) / len(refs),
            "n_samples": len(refs), "classes": classes, "missing_class_policy": "zero"}


def tracking_metrics(predictions, references, min_iou):
    import motmetrics as mm
    import numpy as np
    if not 0 < min_iou <= 1:
        raise ValueError("min_iou (0,1] aralığında olmalı")

    def index(rows):
        result = {}
        for row in rows:
            key = (row["sequence"], row["frame"])
            if key in result or type(row["frame"]) is not int or row["frame"] < 0:
                raise ValueError("Tekrarlanan/geçersiz MOT karesi")
            seen = set()
            for obj in row["objects"]:
                if obj["id"] in seen:
                    raise ValueError("Karede tekrarlanan track kimliği")
                seen.add(obj["id"])
                bbox = obj["bbox"]
                if (len(bbox) != 4 or any(not math.isfinite(v) or v < 0 for v in bbox)
                        or bbox[2] <= bbox[0] or bbox[3] <= bbox[1] or not obj["class"]):
                    raise ValueError("Geçersiz MOT kutusu/sınıfı")
            result[key] = row["objects"]
        return result
    pred, refs = index(predictions), index(references)
    if not refs or set(pred) != set(refs) or not any(refs.values()):
        raise ValueError("MOT için tüm kareler (boş olanlar dahil) iki tarafta da bulunmalı; GT nesnesi gerekli")
    accumulators, names = [], []
    for sequence in sorted({seq for seq, _ in refs}):
        acc = mm.MOTAccumulator(auto_id=True)
        gt_ids, pred_ids = {}, {}
        for key in sorted(k for k in refs if k[0] == sequence):
            gt, pr = refs[key], pred[key]
            for objects, mapping in ((gt, gt_ids), (pr, pred_ids)):
                for obj in objects:
                    # Aynı track id sınıf değiştirirse de kimlik aynı kalır; eşleşmede sınıf kapısı var.
                    mapping.setdefault(str(obj["id"]), len(mapping))
            distance = np.full((len(gt), len(pr)), np.nan)
            for i, g in enumerate(gt):
                for j, p in enumerate(pr):
                    if g["class"] != p["class"]:
                        continue
                    a, b = g["bbox"], p["bbox"]
                    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
                    iou = intersection / union
                    if iou >= min_iou:
                        distance[i, j] = 1 - iou
            acc.update([gt_ids[str(o["id"])] for o in gt], [pred_ids[str(o["id"])] for o in pr], distance)
        accumulators.append(acc)
        names.append(sequence)
    metrics = ["idf1", "mota", "num_switches", "num_misses", "num_false_positives", "num_objects"]
    result = mm.metrics.create().compute_many(accumulators, names=names, metrics=metrics, generate_overall=True)
    return {"overall": {k: float(v) for k, v in result.loc["OVERALL"].items()},
            "per_sequence": {name: {k: float(v) if math.isfinite(v) else None for k, v in result.loc[name].items()}
                             for name in names}, "min_iou": min_iou, "class_matching": "exact",
            "scale": "IDF1 raw 0..1; MOTA raw, may be negative"}


def detection_metrics(ground_truth, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO()
    gt.dataset = copy.deepcopy(ground_truth)
    gt.dataset.setdefault("info", {})
    gt.createIndex()
    if not gt.imgs or not gt.anns:
        raise ValueError("COCO GT görüntü ve anotasyon içermeli")
    for row in predictions:
        bbox = row["bbox"]
        if (row["image_id"] not in gt.imgs or row["category_id"] not in gt.cats or len(bbox) != 4
                or any(not math.isfinite(v) for v in bbox) or min(bbox) < 0 or min(bbox[2:]) <= 0
                or not math.isfinite(row["score"]) or not 0 <= row["score"] <= 1):
            raise ValueError("Geçersiz COCO tahmini (bbox xywh, geçerli kimlik ve skor gerekli)")
    if predictions:
        dt = gt.loadRes(copy.deepcopy(predictions))
    else:
        dt = COCO()
        dt.dataset = {"images": copy.deepcopy(gt.dataset["images"]),
                      "categories": copy.deepcopy(gt.dataset["categories"]), "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {"mAP_50_95": float(evaluator.stats[0]), "AP50": float(evaluator.stats[1]),
            "AP75": float(evaluator.stats[2]), "n_images": len(gt.imgs), "scale": "0..1; COCO bbox protocol"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("detection", "tracking", "counting"))
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--references", required=True, type=Path)
    ap.add_argument("--config", default=str(ROOT / "configs/structured_evaluation.yaml"))
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    cfg = load_config(a.config)
    if a.mode == "detection":
        output = detection_metrics(json.loads(a.references.read_text(encoding="utf-8")), json.loads(a.predictions.read_text(encoding="utf-8")))
    else:
        pred, refs = list(read_jsonl(a.predictions)), list(read_jsonl(a.references))
        output = (tracking_metrics(pred, refs, **cfg["tracking"]) if a.mode == "tracking" else
                  counts_mae(pred, refs, **cfg["counting"]))
    output.update(config=cfg, input_sha256={str(p): digest(p) for p in (a.predictions, a.references)},
                  protocol_note="Değerlendirmeye hazır COCO/MOT/JSONL girdileri; ham VisDrone ignore-region dönüşümü bu araçta yapılmaz.",
                  versions={p: importlib.metadata.version(p) for p in ("numpy", "pycocotools", "motmetrics")})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
