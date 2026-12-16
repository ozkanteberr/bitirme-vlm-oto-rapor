"""Aynı veri ve SentencePiece ile donmuş/ince ayarlı eğitim sonuçlarını yan yana kaydeder."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from src.captioning.batch import atomic_json
from src.captioning.dataset import digest


def compare(frozen: Path, finetune: Path):
    first, second = [json.loads((p / "training_summary.json").read_text(encoding="utf-8")) for p in (frozen, finetune)]
    if first["stage"] != "frozen" or second["stage"] != "finetune" or not first["complete"] or not second["complete"]:
        raise ValueError("Her iki eğitim aşaması tamamlanmış olmalı")
    if any(first[k] != second[k] for k in ("train_sha256", "val_sha256", "tokenizer_sha256")):
        raise ValueError("Karşılaştırma aynı veri ve tokenizer ile yapılmalı")
    if second["source_checkpoint_sha256"] != first["best_checkpoint_sha256"]:
        raise ValueError("İnce ayar bu donmuş modelden başlamamış")
    rows = []
    for path, summary in ((frozen, first), (finetune, second)):
        if digest(path / "best.pt") != summary["best_checkpoint_sha256"]:
            raise ValueError("En iyi checkpoint değiştirilmiş")
        value = summary["best_validation_loss"]
        rows.append({"stage": summary["stage"], "best_epoch": summary["best_epoch"],
                     "completed_epochs": summary["completed_epochs"], "validation_token_cross_entropy": value,
                     "validation_perplexity": math.exp(value), "checkpoint_sha256": summary["best_checkpoint_sha256"]})
    return {"rows": rows, "tokenizer_sha256": first["tokenizer_sha256"],
            "note": "Kaynak TRAIN içinden ayrılan doğrulama kaybıdır; test betimleme metriği değildir."}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--finetune", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    result = compare(a.frozen, a.finetune)
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / "comparison.json", result)
    with (a.out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
