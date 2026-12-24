"""Videoda takipsiz tespit: S4 sürümünün kanıt dosyası.

    python -m src.detection.video --source video.mp4 --merge <kanit>/S3/x.json --out <kanit>/S4/x.json

S4, S5 dosyasından izler silinerek ÜRETİLMEZ: ultralytics takip sırasında ize bağlanamayan tespitleri
sonuçtan çıkarıyor, yani S5'teki kutular takipten geçmiş olanlardır. Burada aynı ağırlık, aynı ayarlar
(configs/tracking.yaml: conf, iou, imgsz) ve aynı kare aralığı kullanılır; tek fark takibin olmamasıdır.
Video için sayı yazılmaz: aynı nesne her karede yeniden bulunduğundan rapor üretici sayıyı BELİRSİZ bırakır.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.common.config import load_config
from src.detection.infer import make_detection, merge_into, model_name, module_entry
from src.detection.visdrone import class_maps
from src.evidence.schema import validate_evidence


def sampled_frames(source: str | Path, stride: int):
    """(kare numarası, görüntü): track.py ile aynı kareler (0, stride, 2*stride, ...)."""
    import cv2
    p = Path(source)
    if p.is_dir():
        for i, f in enumerate(sorted(p.glob("*.jpg")) + sorted(p.glob("*.png"))):
            if i % stride == 0:
                yield i, cv2.imread(str(f))
        return
    cap, i = cv2.VideoCapture(str(p)), 0
    try:
        while cap.grab():
            if i % stride == 0:
                ok, image = cap.retrieve()
                if ok:
                    yield i, image
            i += 1
    finally:
        cap.release()


def detect_video(model, source: str | Path, cfg: dict, classes: dict, fps: float) -> list[dict]:
    _, names, names_tr = class_maps(classes)
    out = []
    for frame, image in sampled_frames(source, cfg["evidence_det_stride"]):
        h, w = image.shape[:2]
        b = model.predict(image, conf=cfg["conf"], iou=cfg["iou"], imgsz=cfg["imgsz"], verbose=False)[0].boxes
        for xyxy, score, c in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
            if int(c) < len(names):
                out.append(make_detection(f"f{frame}-{len(out)}", names[int(c)], names_tr[int(c)], score, xyxy,
                                          w, h, frame=frame, fps=fps))
    return out


def build_evidence(dets: list[dict], base: dict, det_cfg: dict, config_path: str) -> dict:
    if base["source"]["media_type"] != "video":
        raise ValueError("Bu komut yalnızca video içindir; görüntü için src.detection.infer kullanın")
    if base.get("tracks") or any(m["name"] == "tracking" for m in base["modules"]):
        raise ValueError("Verilen dosyada takip sonucu var; S4 için S3 dosyasını (betimleme + olay) verin")
    inf = det_cfg["infer"]
    return merge_into(base, module_entry("detection", model_name(inf["weights"], inf["model_name"]), Path(inf["weights"]).name, config_path),
                      detections=dets)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Videoda takipsiz tespit (S4).")
    ap.add_argument("--config", default="configs/tracking.yaml")
    ap.add_argument("--source", required=True, help="video dosyası veya kare klasörü")
    ap.add_argument("--weights")
    ap.add_argument("--merge", required=True, help="S3 kanıt dosyası (betimleme + olay)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from src.detection.centernet import load_detector

    cfg = load_config(a.config)
    det_cfg = load_config(cfg["detection"])
    if weights := a.weights or cfg.get("weights"):
        det_cfg["infer"]["weights"] = weights
    base = json.loads(Path(a.merge).read_text(encoding="utf-8"))
    ev = build_evidence([], base, det_cfg, a.config)  # model yüklenmeden önce girdi denetlenir
    ev["detections"] = detect_video(load_detector(det_cfg["infer"]["weights"]), a.source, cfg, det_cfg["classes"],
                                    ev["source"]["fps"])
    errs = validate_evidence(ev)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(ev['detections'])} tespit -> {a.out}", "(GEÇERLİ)" if not errs else f"(HATALI: {errs})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
