"""YOLO tespit eğitimi için küçük, aşamalı hiperparametre araması.

    python -m src.detection.tune --config configs/detection.yaml [--epochs 10]

Neden aşamalı: her eğitim ~1 saat; tam ızgara (3 lr x 2 imgsz) yerine
  1. aşama: imgsz 960'ta öğrenme hızı (lr0) taranır,
  2. aşama: en iyi lr0 ile imgsz 1280 denenir.
Optimizer açıkça AdamW: ultralytics 'auto' iken lr0'ı yok sayar ve bu veri boyunda
AdamW lr0 = 0.002*5/(4+nc) ≈ 0.0007 seçer; 0.0007 bu yüzden "varsayılan" adaydır.
Tüm adaylar aynı epoch bütçesiyle eğitilir (adil karşılaştırma). Mosaic artırımı ilk yarıda açık,
son yarıda kapalı (close_mosaic = epochs/2): 20 epoch'luk eğitimdeki oranın aynısı; ultralytics
varsayılanı (10) 10 epoch'ta mosaic'i hiç açmaz. Seçim ölçütü: en iyi
epoch'un val mAP50-95'i. Takip/sayım üzerindeki etki notebook'ta ayrıca ölçülür.

Colab kopsa da tekrar çalıştırılabilir: bitmiş eğitimler atlanır, yarım kalan last.pt'den sürer.
Çıktı: <train.project>/ayar_arama/tespit_ayar_arama.csv ve secim.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from src.common.config import load_config
from src.detection.compare import summarize_training
from src.detection.train import main as train_main

LR_ADAYLARI = [0.0003, 0.0007, 0.002]   # 0.0007 ≈ ultralytics 'auto' (AdamW)
IMGSZ_ADAYLARI = [960, 1280]


def run_name(imgsz: int, lr0: float) -> str:
    return f"ayar_i{imgsz}_lr{lr0:g}".replace(".", "p")


def run_state(run_dir: Path, epochs: int) -> str:
    """'bitti' | 'yarim' | 'yok'"""
    res = run_dir / "results.csv"
    if res.exists() and summarize_training(res).get("epochs_run", 0) >= epochs:
        return "bitti"
    if (run_dir / "weights" / "last.pt").exists():
        return "yarim"
    return "yok"


def pick_best(rows: list[dict]) -> dict:
    return max(rows, key=lambda r: r["best_map50_95"])


def train_one(config: str, project: Path, imgsz: int, lr0: float, epochs: int, batch: int | None) -> dict:
    name = run_name(imgsz, lr0)
    run_dir = project / name
    state = run_state(run_dir, epochs)
    print(f"\n=== {name}: {state} ===", flush=True)
    if state != "bitti":
        argv = ["--config", config, "--name", name]
        if state == "yarim":
            argv.append("--resume")
        else:
            argv += ["--epochs", str(epochs), "--imgsz", str(imgsz), "--optimizer", "AdamW", "--lr0", str(lr0),
                     "--close-mosaic", str(epochs // 2)]
            if batch:
                argv += ["--batch", str(batch)]
        train_main(argv)
    info = summarize_training(run_dir / "results.csv")
    return {"run": name, "imgsz": imgsz, "lr0": lr0, **info}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/detection.yaml")
    ap.add_argument("--epochs", type=int, default=10, help="her aday için epoch bütçesi")
    ap.add_argument("--batch-1280", type=int, help="1280'de bellek yetmezse (ör. 4)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    project = Path(cfg["train"]["project"])
    out = project / "ayar_arama"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for lr0 in LR_ADAYLARI:
        rows.append({"asama": 1, **train_one(args.config, project, IMGSZ_ADAYLARI[0], lr0, args.epochs, None)})
    best_lr = pick_best(rows)["lr0"]
    print(f"\n1. aşama en iyi lr0 = {best_lr}", flush=True)

    for imgsz in IMGSZ_ADAYLARI[1:]:
        rows.append({"asama": 2, **train_one(args.config, project, imgsz, best_lr, args.epochs, args.batch_1280)})
    best = pick_best(rows)

    cols = ["asama", "run", "imgsz", "lr0", "epochs_run", "best_epoch", "best_map50_95", "best_map50", "train_minutes"]
    with open(out / "tespit_ayar_arama.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / "secim.json").write_text(json.dumps({"en_iyi": best, "epochs": args.epochs, "tum": rows},
                                               ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nAday                      imgsz   lr0      en iyi ep  mAP50-95  dk")
    for r in rows:
        mark = " <-" if r is best else ""
        print(f"  {r['run']:<24}{r['imgsz']:>5}  {r['lr0']:<8g}{r.get('best_epoch', '-'):>8}  "
              f"{r['best_map50_95']:.4f}  {r.get('train_minutes')}{mark}")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
