"""VisDrone2019-MOT val üzerinde takip ve sayım değerlendirmesi.

    python -m src.tracking.evaluate --config configs/tracking.yaml [--sequences uav0000086_00000_v ...]

Her dizi için takip çalıştırılır; çıktı klasörüne (eval.out_dir/<tarih>/) yazılır:
    evidence/<dizi>.json   evidence.json (rapor üreteci ve gold_40 için)
    mot/<dizi>.txt         VisDrone/MOT biçiminde tahminler
    metrics.json           MOTA, IDF1, MOTP, ID değişimi; sayım MAE (dizi x sınıf)
    metrics.csv            dizi başına özet (tez tablosu için)

Metrikler:
  * MOTA / IDF1: sınıfa duyarlı (her sınıf ayrı eşleştirilir, sonra toplanır), IoU >= eval.iou_threshold.
    VisDrone'daki 'yok sayılan bölge' (kategori 0) ile büyük ölçüde örtüşen tahminler atılır.
  * Sayım MAE: her (dizi, sınıf) için |tahmin edilen iz sayısı - gerçek benzersiz nesne sayısı|.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from src.common.config import load_config
from src.detection.visdrone_to_yolo import HOLDOUT_FILE, holdout_sequences
from src.detection.visdrone import (Box, class_maps, ensure_extracted, keep_box, list_sequences,
                                    read_annotations)
from src.tracking.track import Obs, build_evidence, run_tracker, source_info


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def ioa(pred: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Tahmin kutusunun ne kadarı yok sayılan bölgenin içinde (pred alanına oranla)."""
    if len(pred) == 0 or len(regions) == 0:
        return np.zeros(len(pred))
    x1 = np.maximum(pred[:, None, 0], regions[None, :, 0])
    y1 = np.maximum(pred[:, None, 1], regions[None, :, 1])
    x2 = np.minimum(pred[:, None, 2], regions[None, :, 2])
    y2 = np.minimum(pred[:, None, 3], regions[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = np.maximum((pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1]), 1e-9)
    return (inter / area[:, None]).max(axis=1)


def xyxy(b: Box) -> list[float]:
    return [b.left, b.top, b.left + b.width, b.top + b.height]


def gt_counts(gt: list[Box], vis2yolo: dict[int, int]) -> collections.Counter:
    """Sınıf başına benzersiz gerçek nesne sayısı (yolo sınıf no -> sayı)."""
    ids = collections.defaultdict(set)
    for b in gt:
        if keep_box(b, vis2yolo):
            ids[vis2yolo[b.category]].add(b.target_id)
    return collections.Counter({c: len(s) for c, s in ids.items()})


def accumulate_sequence(gt: list[Box], obs: list[Obs], vis2yolo: dict[int, int], iou_thr: float):
    """Bir dizi için sınıf başına motmetrics biriktiricisi (takipçinin tüm izleriyle)."""
    import motmetrics as mm

    ignore = collections.defaultdict(list)
    gt_by = collections.defaultdict(lambda: collections.defaultdict(list))
    for b in gt:
        f = b.frame - 1  # VisDrone kareleri 1'den, takipçi 0'dan başlar
        if b.category == 0:
            ignore[f].append(xyxy(b))
        elif keep_box(b, vis2yolo):
            gt_by[vis2yolo[b.category]][f].append((b.target_id, xyxy(b)))
    pr_by = collections.defaultdict(lambda: collections.defaultdict(list))
    for o in obs:
        if o.track_id is None:
            continue
        pr_by[o.cls][o.frame].append((o.track_id, list(o.bbox)))

    accs = {}
    for cls in sorted(set(gt_by) | set(pr_by)):
        acc = mm.MOTAccumulator(auto_id=False)
        frames = sorted(set(gt_by[cls]) | set(pr_by[cls]))
        for f in frames:
            g = gt_by[cls].get(f, [])
            p = pr_by[cls].get(f, [])
            if p and ignore.get(f):
                keep = ioa(np.array([x[1] for x in p]), np.array(ignore[f])) < 0.5
                p = [x for x, k in zip(p, keep) if k]
            ga = np.array([x[1] for x in g]).reshape(-1, 4)
            pa = np.array([x[1] for x in p]).reshape(-1, 4)
            dist = 1 - iou_matrix(ga, pa)
            dist[dist > 1 - iou_thr] = np.nan
            acc.update([x[0] for x in g], [x[0] for x in p], dist, frameid=f)
        accs[cls] = acc
    return accs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tracking.yaml")
    ap.add_argument("--sequences", nargs="*", help="yalnızca bu diziler (hızlı deneme)")
    ap.add_argument("--ilk", type=int, help="yalnızca ilk N dizi (hızlı deneme)")
    ap.add_argument("--weights")
    ap.add_argument("--tag", help="çıktı klasörü adına eklenir (ör. aynı gün iki farklı ağırlık)")
    ap.add_argument("--imgsz", type=int, help="config'teki imgsz'yi geçersiz kılar (model başka boyutta eğitildiyse)")
    args = ap.parse_args(argv)

    import motmetrics as mm
    from ultralytics import YOLO

    cfg = load_config(args.config)
    det_cfg = load_config(cfg["detection"])
    paths = load_config(cfg["paths"])
    if args.weights:
        det_cfg["infer"]["weights"] = args.weights
    if args.imgsz:
        cfg["imgsz"] = args.imgsz
    vis2yolo, names, names_tr = class_maps(det_cfg["classes"])
    ev_cfg = cfg["eval"]
    split_name = ev_cfg["split"]
    try:
        split_dir = ensure_extracted(paths, split_name, ev_cfg["extract_dir"])
        default_seqs = list_sequences(split_dir)
    except (FileNotFoundError, OSError):
        # Resmî val yoksa tespit eğitiminde train'den ayrılan diziler kullanılır (eğitimde görülmediler)
        # Liste dosyası başka bir Colab makinesinde kaldıysa aynı seçim (seed 42) yeniden hesaplanır.
        split_dir = ensure_extracted(paths, "train", ev_cfg["extract_dir"])
        hold_file = Path(det_cfg["convert"]["out_dir"]) / HOLDOUT_FILE
        if hold_file.exists():
            default_seqs = hold_file.read_text(encoding="utf-8").split()
        else:
            default_seqs = holdout_sequences(list_sequences(split_dir), det_cfg["convert"].get("holdout_val", 6))
        split_name = "train"
        print(f"UYARI: VisDrone {ev_cfg['split']} yok -> train'den ayrılmış {len(default_seqs)} dizi: {default_seqs}")
    seqs = (args.sequences or default_seqs)[: args.ilk]

    out = Path(ev_cfg["out_dir"]) / f"{dt.date.today():%Y-%m-%d}_{Path(cfg['tracker']).stem}"
    if args.tag:
        out = out.with_name(f"{out.name}_{args.tag}")
    (out / "evidence").mkdir(parents=True, exist_ok=True)
    (out / "mot").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out / Path(args.config).name)

    all_accs, acc_names, count_rows = [], [], []
    for seq in seqs:
        src = split_dir / "sequences" / seq
        model = YOLO(det_cfg["infer"]["weights"])  # her dizide takipçi sıfırdan başlasın
        obs = run_tracker(model, src, cfg)
        info = source_info(src, cfg["fps_default"])
        gt = read_annotations(split_dir / "annotations" / f"{seq}.txt")

        ev = build_evidence(obs, info, cfg, det_cfg, source_id=seq, dataset="visdrone_mot",
                            path=f"VisDrone-MOT/{split_name}/sequences/{seq}", config_path=args.config)
        (out / "evidence" / f"{seq}.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")

        with open(out / "mot" / f"{seq}.txt", "w", encoding="utf-8") as f:
            for o in obs:
                if o.track_id is None:
                    continue
                x1, y1, x2, y2 = o.bbox
                f.write(f"{o.frame + 1},{o.track_id},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},"
                        f"{o.score:.4f},{det_cfg['classes'][o.cls]['visdrone_id']},-1,-1\n")

        for cls, acc in accumulate_sequence(gt, obs, vis2yolo, ev_cfg["iou_threshold"]).items():
            all_accs.append(acc)
            acc_names.append(f"{seq}/{names[cls]}")

        gtc = gt_counts(gt, vis2yolo)
        prc = collections.Counter(names.index(t["class"]) for t in ev["tracks"])
        for cls in sorted(set(gtc) | set(prc)):
            count_rows.append({"sequence": seq, "class": names[cls], "gt": gtc[cls], "pred": prc[cls],
                               "abs_err": abs(gtc[cls] - prc[cls])})
        print(f"{seq}: {len(ev['tracks'])} iz sayıldı, gerçek {sum(gtc.values())} nesne")

    mh = mm.metrics.create()
    cols = ["mota", "idf1", "motp", "num_switches", "num_false_positives", "num_misses", "mostly_tracked"]
    summary = mh.compute_many(all_accs, metrics=cols, names=acc_names, generate_overall=True)
    overall = summary.loc["OVERALL"].to_dict()

    abs_errs = [r["abs_err"] for r in count_rows]
    metrics = {
        "split": split_name, "sequences": seqs, "tracker": cfg["tracker"],
        "weights": det_cfg["infer"]["weights"],
        "mot_overall": {k: float(v) for k, v in overall.items()},
        "count_mae": float(np.mean(abs_errs)) if abs_errs else None,
        "count_rows": count_rows,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    summary.to_csv(out / "metrics.csv")
    with open(out / "counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(count_rows[0]) if count_rows else ["sequence"])
        w.writeheader()
        w.writerows(count_rows)

    print(f"\nMOTA={overall['mota']:.3f}  IDF1={overall['idf1']:.3f}  ID değişimi={int(overall['num_switches'])}"
          f"  sayım MAE={metrics['count_mae']:.2f}")
    print("Çıktı:", out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
