"""YOLO'yu VisDrone üzerinde ince ayarlar (ultralytics).

    python -m src.detection.train --config configs/detection.yaml [--epochs 5]

Önce: python -m src.detection.visdrone_to_yolo --config configs/detection.yaml
Çıktı: <train.project>/<train.name>/weights/best.pt (+ ultralytics'in grafik ve metrikleri)
Kullanılan config dosyası çıktı klasörüne kopyalanır (çalışma kuralı 7).
Yarıda kesilirse --resume ile last.pt'den devam eder.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from src.common.config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/detection.yaml")
    ap.add_argument("--epochs", type=int, help="config'teki değeri geçersiz kılar (hızlı deneme)")
    ap.add_argument("--resume", action="store_true")
    # Ayar araması (src.detection.tune) için; verilmezse config'teki değer / ultralytics varsayılanı.
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--optimizer", help="ör. SGD; 'auto' lr0'ı yok sayar")
    ap.add_argument("--lr0", type=float)
    ap.add_argument("--close-mosaic", type=int, help="son kaç epoch'ta mosaic kapalı (ultralytics varsayılanı 10)")
    ap.add_argument("--name", help="çıktı klasörü adı (train.name yerine)")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    cfg = load_config(args.config)
    tr = cfg["train"]
    for k in ("imgsz", "batch", "name"):
        if getattr(args, k):
            tr[k] = getattr(args, k)
    extra = {k: getattr(args, k) for k in ("optimizer", "lr0", "close_mosaic") if getattr(args, k) is not None}
    run_dir = Path(tr["project"]) / tr["name"]

    if args.resume:
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(tr["model"])
        model.train(
            data=str(Path(cfg["convert"]["out_dir"]) / "data.yaml"),
            epochs=args.epochs or tr["epochs"], imgsz=tr["imgsz"], batch=tr["batch"],
            patience=tr["patience"], workers=tr["workers"],
            project=tr["project"], name=tr["name"], exist_ok=True, seed=42, **extra,
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, run_dir / Path(args.config).name)

    metrics = model.val(data=str(Path(cfg["convert"]["out_dir"]) / "data.yaml"),
                        imgsz=tr["imgsz"], batch=tr["batch"], split="val")
    print(f"val mAP50-95={metrics.box.map:.4f}  mAP50={metrics.box.map50:.4f}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
