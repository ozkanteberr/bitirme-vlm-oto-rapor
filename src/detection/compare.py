"""İki (ya da daha çok) tespit eğitimini aynı doğrulama verisinde karşılaştırır.

    python -m src.detection.compare --config configs/detection.yaml \
        --runs <eğitim_klasörü_1> <eğitim_klasörü_2> [--out <klasör>]

Her eğitim klasöründen:
  - results.csv -> kaç epoch koştuğu, en iyi epoch ve o epoch'un mAP değerleri
  - weights/best.pt -> aynı val verisi ve aynı ayarlarla (imgsz, batch) yeniden doğrulama;
    genel ve sınıf başına mAP50 / mAP50-95
Çıktı: <out>/tespit_karsilastirma.csv (sınıf başına, uzun biçim) ve <out>/tespit_karsilastirma.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from src.common.config import load_config

MAP_COL = "metrics/mAP50-95(B)"
MAP50_COL = "metrics/mAP50(B)"


def summarize_training(results_csv: Path) -> dict:
    """ultralytics results.csv -> koşulan epoch sayısı ve mAP50-95'e göre en iyi epoch."""
    with open(results_csv, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    if not rows:
        return {"epochs_run": 0}
    best = max(rows, key=lambda r: float(r[MAP_COL]))
    return {
        "epochs_run": len(rows),
        "best_epoch": int(float(best["epoch"])),
        "best_map50_95": float(best[MAP_COL]),
        "best_map50": float(best[MAP50_COL]),
        "train_minutes": round(float(rows[-1]["time"]) / 60, 1) if "time" in rows[-1] else None,
    }


def run_imgsz(run: Path, default: int) -> int:
    """Eğitimin kendi args.yaml'ındaki imgsz (her model eğitildiği boyutta doğrulanır)."""
    args_yaml = run / "args.yaml"
    if not args_yaml.exists():
        return default
    import yaml

    return int((yaml.safe_load(args_yaml.read_text(encoding="utf-8")) or {}).get("imgsz", default))


def validate(weights: Path, data_yaml: Path, names: list[str], imgsz: int, batch: int, out_dir: Path, tag: str):
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(data_yaml), imgsz=imgsz, batch=batch, split="val",
                               project=str(out_dir), name=f"val_{tag}", exist_ok=True, plots=False, verbose=False)
    rows = [{"model": tag, "class": "tum", "map50": float(m.box.map50), "map50_95": float(m.box.map)}]
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        rows.append({"model": tag, "class": names[int(c)], "map50": float(ap50), "map50_95": float(ap)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/detection.yaml")
    ap.add_argument("--runs", nargs="+", required=True, help="eğitim klasörleri (içinde weights/best.pt)")
    ap.add_argument("--out", help="varsayılan: <train.project>/karsilastirma")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tr = cfg["train"]
    names = [c["name"] for c in cfg["classes"]]
    data_yaml = Path(cfg["convert"]["out_dir"]) / "data.yaml"
    out = Path(args.out or Path(tr["project"]) / "karsilastirma")
    out.mkdir(parents=True, exist_ok=True)

    summary, rows = {}, []
    for run in map(Path, args.runs):
        tag = run.name
        info = summarize_training(run / "results.csv") if (run / "results.csv").exists() else {}
        imgsz = run_imgsz(run, tr["imgsz"])
        val_rows = validate(run / "weights" / "best.pt", data_yaml, names, imgsz, tr["batch"], out, tag)
        info["imgsz"] = imgsz
        info["val_map50"] = val_rows[0]["map50"]
        info["val_map50_95"] = val_rows[0]["map50_95"]
        summary[tag] = info
        rows += val_rows

    with open(out / "tespit_karsilastirma.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "class", "map50", "map50_95"])
        w.writeheader()
        w.writerows(rows)
    (out / "tespit_karsilastirma.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nEğitim özeti")
    for tag, info in summary.items():
        print(f"  {tag}: {info}")
    print("\nSınıf başına mAP50-95 (aynı val verisi)")
    tags = list(summary)
    classes = list(dict.fromkeys(r["class"] for r in rows))
    by = {(r["model"], r["class"]): r["map50_95"] for r in rows}
    print(f"  {'sınıf':<16}" + "".join(f"{t[:22]:>24}" for t in tags))
    for c in classes:
        print(f"  {c:<16}" + "".join(f"{by.get((t, c), float('nan')):>24.3f}" for t in tags))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
