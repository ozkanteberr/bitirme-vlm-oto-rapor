"""Takip ve sayım parametre araması: ultralytics varsayılanları yerine denenip seçilen değerler.

    python -m src.tracking.tune --config configs/tracking.yaml

Yöntem
  1. Tespit eğitiminde train'den ayrılan diziler (detektör bunları görmedi) ikiye bölünür:
     yarısı AYAR, yarısı TEST (seed 42). Seçim yalnızca AYAR dizilerinde yapılır; TEST dizilerinde
     seçilen ayar ve ultralytics varsayılanı birer kez ölçülür.
  2. Detektör her dizide bir kez, düşük eşikle (tune.det_conf) çalıştırılır ve tespitler önbelleğe alınır
     (NMS IoU adayları için ayrı ayrı). ByteTrack bu tespitler üzerinde çevrimdışı çalıştırılır;
     model.track ile aynı takipçi sınıfı (ultralytics BYTETracker) kullanılır.
  3. Kademeli ızgara (her kademe bir öncekinin en iyisiyle devam eder), ölçüt tune.objective (IDF1):
       kademe 1: track_high_thresh x track_low_thresh x new_track_thresh
       kademe 2: track_buffer x match_thresh x fuse_score
       kademe 3: NMS IoU
       kademe 4 (sayım): min_track_frames x count_score_threshold, ölçüt sayım MAE
Çıktı: <eval.out_dir>/<tarih>_ayar/
    arama_takip.csv, arama_sayim.csv, bytetrack_ayarli.yaml, metrics.json (seçim + TEST'te ayarlı/varsayılan)
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import inspect
import itertools
import json
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.common.config import load_config
from src.detection.visdrone import class_maps, ensure_extracted, list_sequences, read_annotations
from src.detection.visdrone_to_yolo import HOLDOUT_FILE, holdout_sequences
from src.tracking.evaluate import accumulate_sequence, gt_counts
from src.tracking.track import Obs, build_tracks, source_info

TRACKER_KEYS = ("track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer", "match_thresh",
                "fuse_score")


class Dets:
    """BYTETracker'ın beklediği Results benzeri nesne (conf, cls, xywh; mantıksal dizinleme)."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx):
        return Dets(self.xyxy[idx], self.conf[idx], self.cls[idx])


def split_tune_test(seqs: list[str], fraction: float, seed: int = 42) -> tuple[list[str], list[str]]:
    seqs = sorted(seqs)
    n = max(1, min(len(seqs) - 1, round(len(seqs) * fraction)))
    tune = sorted(random.Random(seed).sample(seqs, n))
    return tune, [s for s in seqs if s not in tune]


def detect_sequence(model, src: Path, conf: float, iou: float, imgsz: int) -> list[Dets]:
    """Dizinin her karesi için tespitler (kare sırası model.track ile aynı)."""
    out = []
    for r in model.predict(source=str(src), stream=True, conf=conf, iou=iou, imgsz=imgsz, verbose=False):
        b = r.boxes
        out.append(Dets(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                        b.cls.cpu().numpy().astype(np.float32)))
    return out


def make_tracker(params: dict, fps: float):
    from ultralytics.trackers.byte_tracker import BYTETracker
    args = SimpleNamespace(tracker_type="bytetrack", **{k: params[k] for k in TRACKER_KEYS})
    if "frame_rate" in inspect.signature(BYTETracker.__init__).parameters:  # eski sürümler
        return BYTETracker(args, frame_rate=int(fps))
    return BYTETracker(args)


def run_offline(frames: list[Dets], params: dict, fps: float, n_classes: int) -> list[Obs]:
    """Önbellekteki tespitler üzerinde ByteTrack. params['conf'] model.track'teki ön eşiğe karşılık gelir."""
    tracker = make_tracker(params, fps)
    obs = []
    for f, d in enumerate(frames):
        d = d[d.conf >= params["conf"]]
        out = tracker.update(d)
        for row in out if len(out) else []:
            x1, y1, x2, y2, tid, score, c = row[:7]
            if int(c) < n_classes:
                obs.append(Obs(f, int(tid), int(c), float(score), (float(x1), float(y1), float(x2), float(y2))))
    return obs


def mot_scores(seq_obs: dict[str, list[Obs]], gts: dict, vis2yolo: dict, iou_thr: float) -> dict:
    import motmetrics as mm
    accs, names = [], []
    for seq, obs in seq_obs.items():
        for cls, acc in accumulate_sequence(gts[seq], obs, vis2yolo, iou_thr).items():
            accs.append(acc)
            names.append(f"{seq}/{cls}")
    s = mm.metrics.create().compute_many(accs, metrics=["mota", "idf1", "num_switches"], names=names,
                                         generate_overall=True).loc["OVERALL"]
    return {"mota": round(float(s["mota"]), 4), "idf1": round(float(s["idf1"]), 4),
            "num_switches": int(s["num_switches"])}


def count_mae(seq_obs: dict, gts: dict, infos: dict, vis2yolo: dict, names, names_tr,
              min_frames: int, score_thr: float) -> float:
    errs = []
    for seq, obs in seq_obs.items():
        info = infos[seq]
        tracks, _ = build_tracks(obs, names, names_tr, info["width"], info["height"], info["fps"],
                                 min_frames, score_thr)
        prc = collections.Counter(names.index(t["class"]) for t in tracks)
        gtc = gt_counts(gts[seq], vis2yolo)
        errs += [abs(gtc[c] - prc[c]) for c in set(gtc) | set(prc)]
    return round(float(np.mean(errs)), 4) if errs else 0.0


def edge_warnings(chosen: dict, space: dict) -> list[str]:
    """Seçilen değer ızgaranın ucundaysa uyarı: asıl en iyi değer ızgaranın dışında olabilir."""
    out = []
    for k, vals in space.items():
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(nums) > 1 and chosen.get(k) in (min(nums), max(nums)):
            out.append(f"UYARI: {k}={chosen[k]} ızgaranın ucunda {sorted(nums)}; ızgarayı bu yöne genişletin")
    return out


def grid(space: dict) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, v)) for v in itertools.product(*(space[k] for k in keys))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tracking.yaml")
    ap.add_argument("--weights")
    ap.add_argument("--sequences", nargs="*", help="ayrılan diziler yerine bunlar (hızlı deneme)")
    ap.add_argument("--tag", help="çıktı klasörü adına eklenir (ör. aynı gün iki farklı ağırlık)")
    args = ap.parse_args(argv)

    from src.detection.centernet import load_detector

    cfg = load_config(args.config)
    det_cfg = load_config(cfg["detection"])
    paths = load_config(cfg["paths"])
    tcfg, ev_cfg = cfg["tune"], cfg["eval"]
    weights = args.weights or det_cfg["infer"]["weights"]
    vis2yolo, names, names_tr = class_maps(det_cfg["classes"])

    split_dir = ensure_extracted(paths, "train", ev_cfg["extract_dir"])
    hold_file = Path(det_cfg["convert"]["out_dir"]) / HOLDOUT_FILE
    seqs = args.sequences or (hold_file.read_text(encoding="utf-8").split() if hold_file.exists() else
                              holdout_sequences(list_sequences(split_dir), det_cfg["convert"].get("holdout_val", 6)))
    tune_seqs, test_seqs = split_tune_test(seqs, tcfg["tune_fraction"])
    print(f"AYAR dizileri: {tune_seqs}\nTEST dizileri: {test_seqs}")

    out = Path(ev_cfg["out_dir"]) / f"{dt.date.today():%Y-%m-%d}_ayar{'_' + args.tag if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out / Path(args.config).name)

    model = load_detector(weights)  # YOLO ya da CenterNet
    gts, infos, cache = {}, {}, collections.defaultdict(dict)  # cache[nms_iou][seq] = [Dets]
    for seq in seqs:
        src = split_dir / "sequences" / seq
        gts[seq] = read_annotations(split_dir / "annotations" / f"{seq}.txt")
        infos[seq] = source_info(src, cfg["fps_default"])
    for nms in tcfg["nms_iou"]:
        for seq in seqs:
            cache[nms][seq] = detect_sequence(model, split_dir / "sequences" / seq, tcfg["det_conf"], nms,
                                              cfg["imgsz"])
        print(f"tespit önbelleği hazır: NMS IoU={nms}")

    obj, iou_thr = tcfg["objective"], ev_cfg["iou_threshold"]

    def track_all(params: dict, nms: float, which: list[str]) -> dict[str, list[Obs]]:
        return {s: run_offline(cache[nms][s], params, infos[s]["fps"], len(names)) for s in which}

    rows = []

    def try_params(stage: str, params: dict, nms: float) -> dict:
        sc = mot_scores(track_all(params, nms, tune_seqs), gts, vis2yolo, iou_thr)
        row = {"kademe": stage, "nms_iou": nms, **{k: params[k] for k in ("conf",) + TRACKER_KEYS}, **sc}
        rows.append(row)
        print(f"  {stage} {row}")
        return row

    best = dict(tcfg["default"])
    nms_best = best.pop("nms_iou")
    for stage, space in (("1", tcfg["stage1"]), ("2", tcfg["stage2"])):
        cands = []
        for g in grid(space):
            p = {**best, **g}
            p["conf"] = min(p["track_low_thresh"], p["track_high_thresh"])  # ikinci eşleştirme kutuları alsın
            cands.append((try_params(stage, p, nms_best), p))
        best = max(cands, key=lambda x: (x[0][obj], x[0]["mota"]))[1]
    cands = [(try_params("3", best, n), n) for n in tcfg["nms_iou"]]
    nms_best = max(cands, key=lambda x: (x[0][obj], x[0]["mota"]))[1]
    with open(out / "arama_takip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    tuned_obs = track_all(best, nms_best, tune_seqs)
    crow = []
    for g in grid(tcfg["count"]):
        mae = count_mae(tuned_obs, gts, infos, vis2yolo, names, names_tr, g["min_track_frames"],
                        g["count_score_threshold"])
        crow.append({**g, "count_mae": mae})
    with open(out / "arama_sayim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(crow[0]))
        w.writeheader()
        w.writerows(crow)
    cbest = min(crow, key=lambda r: (r["count_mae"], -r["min_track_frames"]))
    selected = {**best, "nms_iou": nms_best, "min_track_frames": cbest["min_track_frames"],
                "count_score_threshold": cbest["count_score_threshold"]}
    print("Seçilen ayar:", selected)
    warns = edge_warnings(selected, {**tcfg["stage1"], **tcfg["stage2"], "nms_iou": tcfg["nms_iou"],
                                     **tcfg["count"]})
    for w_ in warns:
        print(w_)

    def report(p: dict, which: list[str]) -> dict:
        q = {k: v for k, v in p.items() if k != "nms_iou"}
        so = track_all(q, p["nms_iou"], which)
        return {**mot_scores(so, gts, vis2yolo, iou_thr),
                "count_mae": count_mae(so, gts, infos, vis2yolo, names, names_tr, p["min_track_frames"],
                                       p["count_score_threshold"])}

    dflt = dict(tcfg["default"])
    metrics = {"weights": weights, "objective": obj, "tune_sequences": tune_seqs, "test_sequences": test_seqs,
               "selected": selected, "default": dflt, "edge_warnings": warns,
               "tune": {"ayarli": report(selected, tune_seqs), "varsayilan": report(dflt, tune_seqs)},
               "test": {"ayarli": report(selected, test_seqs), "varsayilan": report(dflt, test_seqs)}}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_lines = ["# src/tracking/tune.py ile AYAR dizilerinde seçildi (IDF1)", "tracker_type: bytetrack"]
    yaml_lines += [f"{k}: {str(selected[k]).lower() if isinstance(selected[k], bool) else selected[k]}"
                   for k in TRACKER_KEYS]
    (out / "bytetrack_ayarli.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print("\n            MOTA    IDF1   ID değ.  sayım MAE   (TEST dizileri)")
    for k in ("varsayilan", "ayarli"):
        m = metrics["test"][k]
        print(f"{k:11s} {m['mota']:.3f}  {m['idf1']:.3f}  {m['num_switches']:6d}   {m['count_mae']:.2f}")
    print("tracking.yaml için: conf =", selected["conf"], "iou =", nms_best, "min_track_frames =",
          selected["min_track_frames"], "count_score_threshold =", selected["count_score_threshold"])
    print("Çıktı:", out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
