"""Takip ve sayım parametre araması: varsayılanlar yerine denenip seçilen değerler; istenirse üç takipçi yan yana.

    python -m src.tracking.tune --config configs/tracking.yaml                                   # yalnızca ByteTrack
    python -m src.tracking.tune --weights <best.pt> --trackers bytetrack botsort sort --tag yeni   # E3 ve E7

Yöntem
  1. Tespit eğitiminde train'den ayrılan diziler (detektör bunları görmedi) ikiye bölünür:
     yarısı AYAR, yarısı TEST (seed 42). Seçim yalnızca AYAR dizilerinde yapılır; TEST dizilerinde
     seçilen ayar ve ultralytics varsayılanı birer kez ölçülür.
  2. Detektör her dizide bir kez, düşük eşikle (tune.det_conf) çalıştırılır ve tespitler saklanır (NMS IoU adayları
     için ayrı ayrı). Bütün takipçiler aynı tespitler üzerinde çalışır. ByteTrack ve BoT-SORT, model.track ile aynı
     ultralytics sınıflarıdır; SORT src/tracking/sort.py içindedir.
  3. BoT-SORT kamera hareketini karelerden hesaplar. Hareket kutulara bağlı olmadığı için dizi başına bir kez
     hesaplanıp saklanır; sonuç, kareleri her denemede yeniden okumakla aynıdır (tests/test_trackers.py).
  4. Kademeli ızgara (her kademe bir öncekinin en iyisiyle devam eder), ölçüt tune.objective (IDF1):
       ByteTrack, BoT-SORT: (1) track_high_thresh x track_low_thresh x new_track_thresh
                            (2) track_buffer x match_thresh x fuse_score
       SORT:                (1) conf x min_hits   (2) max_age x iou_threshold
       hepsi:               (3) NMS IoU   (4, sayım) min_track_frames x count_score_threshold, ölçüt sayım MAE
  5. Birden fazla takipçi verilirse hangisinin kullanılacağı da yalnızca AYAR dizilerinde seçilir (choose).
Çıktı: <eval.out_dir>/<tarih>_ayar[_<tag>]/
    arama_takip_<takipçi>.csv, arama_sayim_<takipçi>.csv, <takipçi>_ayarli.yaml, ozet.csv,
    metrics.json (her takipçide seçim, AYAR ve TEST'te ayarlı/varsayılan; kullanılacak takipçi)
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
import time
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
KEYS = {"bytetrack": TRACKER_KEYS, "botsort": TRACKER_KEYS, "sort": ("max_age", "min_hits", "iou_threshold")}
LABELS = {"bytetrack": "ByteTrack", "botsort": "BoT-SORT", "sort": "SORT"}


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


def camera_warps(source: Path, method: str) -> list[np.ndarray]:
    """Kareden kareye kamera hareketi (2x3), ultralytics'in BoT-SORT'ta kullandığı hesapla."""
    from ultralytics.trackers.utils.gmc import GMC

    from src.detection.centernet import read_frames
    if method in ("orb", "sift"):
        raise ValueError(f"{method} tespit kutularını da kullanır, önceden hesaplanamaz")
    gmc, out = GMC(method=method), []
    for rgb in read_frames(Path(source)):
        try:
            out.append(gmc.apply(rgb[..., ::-1].copy()))
        except Exception as error:  # ultralytics de bu durumda hareketi yok sayar
            print(f"UYARI: {source} kare {len(out)}: kamera hareketi hesaplanamadı ({error})")
            out.append(np.eye(2, 3))
    return out


class SavedMotion:
    """BoT-SORT'un kamera hareketi hesabının yerine geçer: önceden hesaplanan değerleri sırayla verir."""
    method = "kayitli"

    def __init__(self, warps: list[np.ndarray]):
        self.warps, self.used = warps, 0

    def apply(self, *_):
        self.used += 1
        return self.warps[self.used - 1]


def make_tracker(params: dict, fps: float):
    kind = params.get("tracker_type", "bytetrack")
    if kind == "sort":
        from src.tracking.sort import Sort
        return Sort(**{k: params[k] for k in KEYS["sort"]})
    if kind == "botsort":
        from ultralytics.trackers.bot_sort import BOTSORT as Tracker
        if params["with_reid"]:
            raise ValueError("Görünüm modeli (with_reid) kayıtlı tespitlerle çalışmaz")
        extra = ("gmc_method", "proximity_thresh", "appearance_thresh", "with_reid")
    elif kind == "bytetrack":
        from ultralytics.trackers.byte_tracker import BYTETracker as Tracker
        extra = ()
    else:
        raise ValueError(f"Bilinmeyen takipçi: {kind}; seçenekler: {', '.join(KEYS)}")
    args = SimpleNamespace(tracker_type=kind, **{k: params[k] for k in (*TRACKER_KEYS, *extra)})
    if "frame_rate" in inspect.signature(Tracker.__init__).parameters:  # eski sürümler
        return Tracker(args, frame_rate=int(fps))
    return Tracker(args)


def run_offline(frames: list[Dets], params: dict, fps: float, n_classes: int, motion: list | None = None) -> list[Obs]:
    """Kayıtlı tespitler üzerinde takip. params['conf'] model.track'teki ön eşiğe karşılık gelir.
    motion: BoT-SORT için camera_warps çıktısı."""
    tracker, extra = make_tracker(params, fps), ()
    if params.get("tracker_type") == "botsort":
        if motion is None or len(motion) != len(frames):
            raise ValueError("BoT-SORT için her karenin kamera hareketi gerekli")
        tracker.gmc = SavedMotion(motion)
        extra = (np.zeros((2, 2, 3), np.uint8),)  # kütüphane görüntü verilmezse hareketi atlar; içeriği kullanılmaz
    obs = []
    for f, d in enumerate(frames):
        d = d[d.conf >= params["conf"]]
        out = tracker.update(d, *extra)
        for row in out if len(out) else []:
            x1, y1, x2, y2, tid, score, c = row[:7]
            if int(c) < n_classes:
                obs.append(Obs(f, int(tid), int(c), float(score), (float(x1), float(y1), float(x2), float(y2))))
    if extra and tracker.gmc.used != len(frames):
        raise RuntimeError("BoT-SORT kamera hareketini her karede kullanmadı; ultralytics sürümü değişmiş olabilir")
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


def tracker_space(tcfg: dict, name: str) -> dict:
    """Takipçinin varsayılanı, sabitleri ve ızgarası. tune.trackers.<ad> altında yazılmayanlar ortak değerlerdir."""
    own = tcfg.get("trackers", {}).get(name, {})
    out = {k: own.get(k, tcfg[k]) for k in ("default", "stage1", "stage2")}
    out["fixed"] = {"tracker_type": name, **own.get("fixed", {})}
    return out


class Bench:
    """Bütün takipçilerin aynı tespitler, aynı kamera hareketi ve aynı puanlama ile ölçüldüğü yer."""

    def __init__(self, cache, motion, gts, infos, classes, iou_thr: float):
        self.cache, self.motion, self.gts, self.infos, self.iou_thr = cache, motion, gts, infos, iou_thr
        self.vis2yolo, self.names, self.names_tr = classes

    def track(self, params: dict, nms: float, which: list[str]) -> dict[str, list[Obs]]:
        return {s: run_offline(self.cache[nms][s], params, self.infos[s]["fps"], len(self.names), self.motion.get(s))
                for s in which}

    def scores(self, obs: dict) -> dict:
        return mot_scores(obs, self.gts, self.vis2yolo, self.iou_thr)

    def mae(self, obs: dict, p: dict) -> float:
        return count_mae(obs, self.gts, self.infos, self.vis2yolo, self.names, self.names_tr,
                         p["min_track_frames"], p["count_score_threshold"])

    def report(self, p: dict, which: list[str]) -> dict:
        start = time.perf_counter()
        obs = self.track(p, p["nms_iou"], which)
        ms = 1000 * (time.perf_counter() - start) / sum(len(self.cache[p["nms_iou"]][s]) for s in which)
        return {**self.scores(obs), "count_mae": self.mae(obs, p), "takip_ms": round(ms, 2),
                "idf1_dizi": {s: self.scores({s: o})["idf1"] for s, o in obs.items()}}


def search(name: str, tcfg: dict, bench: Bench, seqs: list[str]) -> tuple[dict, list[dict], list[dict], list[str]]:
    """Bir takipçinin araması, yalnızca seqs (AYAR) dizilerinde: (seçilen, takip satırları, sayım satırları, uyarılar)."""
    sp, obj, rows = tracker_space(tcfg, name), tcfg["objective"], []

    def try_params(stage: str, params: dict, nms: float) -> dict:
        row = {"kademe": stage, "nms_iou": nms, **{k: params[k] for k in ("conf",) + KEYS[name]},
               **bench.scores(bench.track(params, nms, seqs))}
        rows.append(row)
        print(f"  {name} {stage} {row}", flush=True)
        return row

    best = {**sp["fixed"], **sp["default"]}
    nms_best = best.pop("nms_iou")
    for stage in ("1", "2"):
        cands = []
        for g in grid(sp[f"stage{stage}"]):
            p = {**best, **g}
            if "track_low_thresh" in p:
                p["conf"] = min(p["track_low_thresh"], p["track_high_thresh"])  # ikinci eşleştirme kutuları alsın
            cands.append((try_params(stage, p, nms_best), p))
        best = max(cands, key=lambda x: (x[0][obj], x[0]["mota"]))[1]
    cands = [(try_params("3", best, n), n) for n in tcfg["nms_iou"]]
    nms_best = max(cands, key=lambda x: (x[0][obj], x[0]["mota"]))[1]

    tuned = bench.track(best, nms_best, seqs)
    counts = [{**g, "count_mae": bench.mae(tuned, g)} for g in grid(tcfg["count"])]
    cbest = min(counts, key=lambda r: (r["count_mae"], -r["min_track_frames"]))
    selected = {**best, "nms_iou": nms_best, "min_track_frames": cbest["min_track_frames"],
                "count_score_threshold": cbest["count_score_threshold"]}
    warns = edge_warnings(selected, {**sp["stage1"], **sp["stage2"], "nms_iou": tcfg["nms_iou"], **tcfg["count"]})
    return selected, rows, counts, warns


def choose(tuned: dict[str, dict], current: str = "bytetrack") -> str:
    """Kullanılacak takipçi; tuned: takipçi -> ayarlı hâlinin AYAR dizilerindeki sonucu (Bench.report).
    Bugünkünün yerine öteki ancak IDF1'i toplamda ve dizilerin yarısından çoğunda daha yüksekse geçer."""
    if current not in tuned:
        return max(tuned, key=lambda n: (tuned[n]["idf1"], tuned[n]["mota"]))
    base, passed = tuned[current], [current]
    for name, m in tuned.items():
        wins = sum(m["idf1_dizi"][s] > v for s, v in base["idf1_dizi"].items())
        if m["idf1"] > base["idf1"] and 2 * wins > len(base["idf1_dizi"]):
            passed.append(name)
    return max(passed, key=lambda n: (tuned[n]["idf1"], tuned[n]["mota"]))


def tracker_yaml(name: str, selected: dict, fixed: dict) -> str:
    """model.track'in ve src.tracking.track'in okuyacağı ayar dosyası."""
    show = lambda v: str(v).lower() if isinstance(v, bool) else v
    lines = ["# src/tracking/tune.py ile AYAR dizilerinde seçildi (IDF1)"]
    lines += [f"{k}: {show(v)}" for k, v in {**fixed, **{k: selected[k] for k in KEYS[name]}}.items()]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tracking.yaml")
    ap.add_argument("--weights")
    ap.add_argument("--trackers", nargs="+", choices=tuple(KEYS), default=["bytetrack"])
    ap.add_argument("--imgsz", type=int, help="model başka boyutta eğitildiyse config'teki imgsz yerine")
    ap.add_argument("--sequences", nargs="*", help="ayrılan diziler yerine bunlar (hızlı deneme)")
    ap.add_argument("--tag", help="çıktı klasörü adına eklenir (ör. aynı gün iki farklı ağırlık)")
    args = ap.parse_args(argv)

    from src.detection.centernet import load_detector

    cfg = load_config(args.config)
    det_cfg = load_config(cfg["detection"])
    paths = load_config(cfg["paths"])
    tcfg, ev_cfg = cfg["tune"], cfg["eval"]
    weights = args.weights or det_cfg["infer"]["weights"]
    imgsz = args.imgsz or cfg["imgsz"]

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
            cache[nms][seq] = detect_sequence(model, split_dir / "sequences" / seq, tcfg["det_conf"], nms, imgsz)
        print(f"tespit önbelleği hazır: NMS IoU={nms}")

    motion, motion_ms = {}, 0.0
    if "botsort" in args.trackers:
        start = time.perf_counter()
        method = tracker_space(tcfg, "botsort")["fixed"]["gmc_method"]
        motion = {seq: camera_warps(split_dir / "sequences" / seq, method) for seq in seqs}
        motion_ms = 1000 * (time.perf_counter() - start) / sum(map(len, motion.values()))
        print(f"kamera hareketi hazır: kare başına {motion_ms:.1f} ms (kareyi okumak dahil)")

    bench = Bench(cache, motion, gts, infos, class_maps(det_cfg["classes"]), ev_cfg["iou_threshold"])
    results = {}
    for name in args.trackers:
        selected, rows, counts, warns = search(name, tcfg, bench, tune_seqs)
        write_csv(out / f"arama_takip_{name}.csv", rows)
        write_csv(out / f"arama_sayim_{name}.csv", counts)
        sp = tracker_space(tcfg, name)
        (out / f"{name}_ayarli.yaml").write_text(tracker_yaml(name, selected, sp["fixed"]), encoding="utf-8")
        results[name] = {"selected": selected, "default": {**sp["fixed"], **sp["default"]}, "edge_warnings": warns}
        print(f"{LABELS[name]} için seçilen ayar: {selected}", *warns, sep="\n")
    for m in results.values():
        m["tune"] = {"ayarli": bench.report(m["selected"], tune_seqs), "varsayilan": bench.report(m["default"], tune_seqs)}
    chosen = choose({n: m["tune"]["ayarli"] for n, m in results.items()})  # TEST dizileri ölçülmeden
    for m in results.values():
        m["test"] = {"ayarli": bench.report(m["selected"], test_seqs), "varsayilan": bench.report(m["default"], test_seqs)}
    metrics = {"weights": weights, "imgsz": imgsz, "objective": tcfg["objective"], "tune_sequences": tune_seqs,
               "test_sequences": test_seqs, "motion_ms": round(motion_ms, 2), "chosen": chosen, "trackers": results}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = [{"kume": part.upper(), "takipci": LABELS[n], "ayar": kind,
                **{k: v for k, v in m[part][kind].items() if k != "idf1_dizi"}}
               for part in ("tune", "test") for n, m in results.items() for kind in ("varsayilan", "ayarli")]
    write_csv(out / "ozet.csv", summary)

    print("\nKüme  Takipçi    Ayar         MOTA    IDF1   ID değ.  sayım MAE")
    for x in summary:
        print(f"{'AYAR' if x['kume'] == 'TUNE' else 'TEST'}  {x['takipci']:9s}  {x['ayar']:10s}  {x['mota']:.3f}   "
              f"{x['idf1']:.3f}  {x['num_switches']:6d}   {x['count_mae']:.2f}")
    best = results[chosen]["selected"]
    print(f"\nKullanılacak takipçi (AYAR dizilerine göre): {LABELS[chosen]}")
    print("tracking.yaml için: conf =", best["conf"], "iou =", best["nms_iou"], "imgsz =", imgsz, "min_track_frames =",
          best["min_track_frames"], "count_score_threshold =", best["count_score_threshold"])
    print("Çıktı:", out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
