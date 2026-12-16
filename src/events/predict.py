"""Tek video için olay sınıfı -> evidence.json 'event' bloğu.

    python -m src.events.predict --config configs/events.yaml --video v.mp4 \
        --model <out_dir>/<tarih>_<clip>_ayar/classifier.joblib --out ev.json [--merge mevcut.json]

--merge verilmezse yalnızca source + modules + event içeren yeni bir evidence dosyası yazılır
(width/height/fps videodan okunur).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.common.config import load_config
from src.detection.infer import merge_into, module_entry
from src.events.common import ClipEncoder, event_block, pool_frames
from src.evidence.schema import validate_evidence


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/events.yaml")
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True, help="train.py çıktısı classifier.joblib")
    ap.add_argument("--id")
    ap.add_argument("--dataset", default="other")
    ap.add_argument("--merge")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import joblib

    from src.tracking.track import source_info

    cfg = load_config(args.config)
    bundle = joblib.load(args.model)
    enc = ClipEncoder(bundle["clip_model"])
    frames = enc.video_frames(args.video, bundle["n_frames"])
    if frames is None:
        print("Video okunamadı:", args.video)
        return 1
    feat = pool_frames(frames, bundle["n_frames"], bundle.get("pooling", "mean"))
    probs = bundle["clf"].predict_proba(feat[None])[0]
    event = event_block(probs, bundle["classes"], cfg["classes"], cfg["top_k"])

    if args.merge:
        ev = json.loads(Path(args.merge).read_text(encoding="utf-8"))
    else:
        info = source_info(args.video, 30)
        ev = {"schema_version": "0.1",
              "source": {"id": args.id or Path(args.video).name, "dataset": args.dataset, "media_type": "video",
                         "path": args.video, "width": info["width"], "height": info["height"], "fps": info["fps"],
                         "n_frames": max(info["n_frames"], 1),
                         "duration_s": round(info["n_frames"] / info["fps"], 3)},
              "modules": []}
    model_name = "clip-" + bundle["clip_model"].split("/")[-1].replace("clip-", "") + "-linear"
    merge_into(ev, module_entry("events", model_name, Path(args.model).parent.name, args.config), event=event)

    errs = validate_evidence(ev)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{event['label_tr']} ({event['score']:.2f}) -> {args.out}", "(GEÇERLİ)" if not errs else f"(HATALI: {errs})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
