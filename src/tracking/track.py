"""Video / kare klasörü üzerinde tespit + ByteTrack takibi -> evidence.json
(detections örnekleri, tracks, counts method='tracking').

    python -m src.tracking.track --config configs/tracking.yaml \
        --source /content/data/visdrone_mot/.../sequences/uav0000086_00000_v \
        --dataset visdrone_mot --out outputs/ev/uav0000086_00000_v.json [--merge mevcut.json]

Sayım kuralı: her iz bir nesnedir (aynı araç kareler boyunca bir kez sayılır). Çok kısa
(min_track_frames altı) veya düşük güvenli (ortalama < count_score_threshold) izler
titreşim/yanlış tespit sayılır, ne tracks'e ne counts'a girer. Bölgeye göre sayımda izin
ilk görüldüğü bölge (start_region) kullanılır.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from src.common.config import load_config
from src.detection.infer import make_detection, merge_into, model_name, module_entry
from src.detection.visdrone import class_maps
from src.evidence.schema import bbox_to_region, validate_evidence
from src.tracking.camera import camera_path, net_shift

# Kamera hareketi çıkarıldıktan sonra "yer değiştirdi" demek için: en az bu kadar nesne boyu ve görüntü köşegeninin
# bu payı. "Yerinde kaldı" demek için en az bu kadar saniye görülmeli. configs/tracking.yaml > motion geçersiz kılar.
MOTION = {"min_lengths": 1.0, "min_diag": 0.05, "min_still_s": 1.0}


@dataclass(frozen=True)
class Obs:
    """Bir karede bir tespit. track_id takipçinin verdiği kimlik (yoksa None)."""
    frame: int          # 0'dan başlar
    track_id: int | None
    cls: int
    score: float
    bbox: tuple[float, float, float, float]


def build_tracks(obs: list[Obs], names: list[str], names_tr: list[str], width: int, height: int,
                 fps: float, min_frames: int, score_threshold: float,
                 keys: dict[int, str] | None = None, camera: list | None = None,
                 motion: dict | None = None) -> tuple[list[dict], dict[int, str]]:
    """Kare gözlemlerinden evidence 'tracks' listesi. İz sınıfı çoğunluk oyu ile seçilir.
    Döndürür: (izler, takipçi kimliği -> 't<k>' eşlemesi; yalnızca kabul edilen izler).
    keys: önceki çağrıda verilen adlar. Video ilerledikçe yeniden hesaplanırken nesnenin adı değişmesin diye
    burada saklanır; yeni nesneler sıradaki adı alır (src/report/stream.py).
    camera: kareden kareye kamera hareketi (camera_path). Verilirse izlere 'moved' ve 'net_shift' yazılır."""
    by_id = collections.defaultdict(list)
    for o in obs:
        if o.track_id is not None:
            by_id[o.track_id].append(o)

    tracks, id_map = [], {}
    for tid in sorted(by_id):
        os_ = sorted(by_id[tid], key=lambda o: o.frame)
        frames = sorted({o.frame for o in os_})
        mean_score = sum(o.score for o in os_) / len(os_)
        if len(frames) < min_frames or mean_score < score_threshold:
            continue
        cls = collections.Counter(o.cls for o in os_).most_common(1)[0][0]
        regions = [bbox_to_region(o.bbox, width, height) for o in os_]
        visited = list(dict.fromkeys(regions))  # sırayı koruyarak tekilleştir
        key = f"t{len(tracks) + 1}" if keys is None else keys.setdefault(tid, f"t{len(keys) + 1}")
        id_map[tid] = key
        t = {"track_id": key, "class": names[cls], "class_tr": names_tr[cls],
             "first_frame": frames[0], "last_frame": frames[-1],
             "start_s": round(frames[0] / fps, 3), "end_s": round(frames[-1] / fps, 3),
             "n_frames": len(frames), "mean_score": round(mean_score, 4),
             "start_region": regions[0], "end_region": regions[-1]}
        if len(visited) > 1:
            t["regions_visited"] = visited
        if camera and frames[-1] < len(camera):
            lim = {**MOTION, **(motion or {})}
            shift, size = net_shift([(o.frame, o.bbox) for o in os_], camera, width, height)
            t["net_shift"] = round(shift / size, 2)
            if shift >= lim["min_lengths"] * size and shift >= lim["min_diag"] * (width ** 2 + height ** 2) ** 0.5:
                t["moved"] = True
            elif (frames[-1] - frames[0]) / fps >= lim["min_still_s"]:  # çok kısa görünene "duruyor" denmez
                t["moved"] = False
        tracks.append(t)
    return tracks, id_map


def counts_from_tracks(tracks: list[dict], threshold: float) -> list[dict]:
    by_cls = collections.defaultdict(collections.Counter)
    tr = {}
    for t in tracks:
        by_cls[t["class"]][t["start_region"]] += 1
        tr[t["class"]] = t.get("class_tr")
    out = []
    for cls in sorted(by_cls):
        c = {"class": cls, "count": sum(by_cls[cls].values()), "method": "tracking",
             "score_threshold": threshold, "by_region": dict(sorted(by_cls[cls].items()))}
        if tr.get(cls):
            c["class_tr"] = tr[cls]
        out.append(c)
    return out


def sample_detections(obs: list[Obs], id_map: dict[int, str], names: list[str], names_tr: list[str],
                      width: int, height: int, fps: float, stride: int) -> list[dict]:
    """Her stride karede bir karenin tüm tespitleri (evidence dosyası küçük kalsın)."""
    out = []
    for o in obs:
        if o.frame % stride:
            continue
        out.append(make_detection(f"f{o.frame}-{len(out)}", names[o.cls], names_tr[o.cls], o.score,
                                  o.bbox, width, height, frame=o.frame, fps=fps,
                                  track_id=id_map.get(o.track_id)))
    return out


# ---------------------------------------------------------------- model çalıştırma
def source_info(source: str | Path, fps_default: float) -> dict:
    """Video dosyası veya kare klasörü için width, height, fps, n_frames."""
    import cv2
    p = Path(source)
    if p.is_dir():
        frames = sorted(p.glob("*.jpg")) + sorted(p.glob("*.png"))
        if not frames:
            raise FileNotFoundError(f"{p} içinde kare yok")
        h, w = cv2.imread(str(frames[0])).shape[:2]
        return {"width": w, "height": h, "fps": float(fps_default), "n_frames": len(frames)}
    cap = cv2.VideoCapture(str(p))
    info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or fps_default),
            "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return info


def run_tracker(model, source: str | Path, cfg: dict, fps: float = 30.0, n_classes: int = 10) -> list[Obs]:
    own = load_config(cfg["tracker"]) if Path(cfg["tracker"]).is_file() else {}  # dosya yoksa ultralytics'in kendi ayarı
    if not hasattr(model, "track") or own.get("tracker_type") == "sort":
        # CenterNet'in .track komutu, ultralytics'in SORT'u yok: takipçi tespitlerin üzerinde çalıştırılır
        from src.tracking.tune import camera_warps, detect_sequence, run_offline
        if not own:
            raise ValueError(f"Takipçi ayar dosyası bulunamadı: {cfg['tracker']}")
        motion = camera_warps(Path(source), own["gmc_method"]) if own["tracker_type"] == "botsort" else None
        return run_offline(detect_sequence(model, Path(source), cfg["conf"], cfg["iou"], cfg["imgsz"]),
                           {**own, "conf": cfg["conf"]}, fps, n_classes, motion)
    obs = []
    results = model.track(source=str(source), stream=True, persist=True, tracker=cfg["tracker"],
                          conf=cfg["conf"], iou=cfg["iou"], imgsz=cfg["imgsz"], verbose=False)
    for frame, r in enumerate(results):
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
        for xyxy, conf, c, tid in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.int().tolist(), ids):
            obs.append(Obs(frame, tid, c, float(conf), tuple(xyxy)))
    return obs


def build_evidence(obs: list[Obs], info: dict, cfg: dict, det_cfg: dict, *, source_id: str,
                   dataset: str, path: str, config_path: str, base: dict | None = None,
                   keys: dict[int, str] | None = None, camera: list | None = None) -> dict:
    _, names, names_tr = class_maps(det_cfg["classes"])
    obs = [o for o in obs if o.cls < len(names)]  # sınıf listesinde olmayan model sınıflarını at
    W, H, fps = info["width"], info["height"], info["fps"]
    n_frames = max(info["n_frames"], max((o.frame for o in obs), default=-1) + 1)
    tracks, id_map = build_tracks(obs, names, names_tr, W, H, fps,
                                  cfg["min_track_frames"], cfg["count_score_threshold"], keys, camera, cfg.get("motion"))
    dets = sample_detections(obs, id_map, names, names_tr, W, H, fps, cfg["evidence_det_stride"])

    ev = base or {"schema_version": "0.1",
                  "source": {"id": source_id, "dataset": dataset, "media_type": "video", "path": path,
                             "width": W, "height": H, "fps": fps, "n_frames": n_frames,
                             "duration_s": round(n_frames / fps, 3)},
                  "modules": []}
    weights = Path(det_cfg["infer"]["weights"]).name
    name = model_name(det_cfg["infer"]["weights"], det_cfg["infer"]["model_name"])
    merge_into(ev, module_entry("detection", name, weights, cfg["detection"]),
               detections=dets)
    tracker = Path(cfg["tracker"]).stem
    source = "src/tracking/sort.py" if tracker.startswith("sort") else "ultralytics"
    merge_into(ev, module_entry("tracking", tracker, source, config_path),
               tracks=tracks, counts=counts_from_tracks(tracks, cfg["count_score_threshold"]))
    limits = [f"{cfg['min_track_frames']} kareden kısa"] if cfg["min_track_frames"] > 1 else []
    if cfg["count_score_threshold"] > 0:
        limits.append(f"ortalama güveni {cfg['count_score_threshold']:g} altındaki".replace(".", ","))
    if limits:
        warn = " veya ".join(limits).capitalize() + " izler sayılmadı."
        ev["warnings"] = [w for w in ev.get("warnings", []) if w != warn] + [warn]
    return ev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tracking.yaml")
    ap.add_argument("--source", required=True, help="video dosyası veya kare klasörü")
    ap.add_argument("--id")
    ap.add_argument("--dataset", default="other")
    ap.add_argument("--weights")
    ap.add_argument("--merge")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from src.detection.centernet import load_detector

    cfg = load_config(args.config)
    det_cfg = load_config(cfg["detection"])
    if weights := args.weights or cfg.get("weights"):
        det_cfg["infer"]["weights"] = weights
    info = source_info(args.source, cfg["fps_default"])
    obs = run_tracker(load_detector(det_cfg["infer"]["weights"]), args.source, cfg, info["fps"], len(det_cfg["classes"]))
    base = json.loads(Path(args.merge).read_text(encoding="utf-8")) if args.merge else None
    ev = build_evidence(obs, info, cfg, det_cfg, source_id=args.id or Path(args.source).stem,
                        dataset=args.dataset, path=args.source, config_path=args.config, base=base,
                        camera=camera_path(args.source))
    errs = validate_evidence(ev)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = ", ".join(f"{c['class_tr']}={c['count']}" for c in ev["counts"]) or "nesne yok"
    print(f"{len(ev['tracks'])} iz ({summary}) -> {args.out}", "(GEÇERLİ)" if not errs else f"(HATALI: {errs})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
