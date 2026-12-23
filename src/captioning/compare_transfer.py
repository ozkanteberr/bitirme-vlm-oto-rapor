"""Sıfırdan ve aktarımla eğitilen CapERA modellerini aynı doğrulama verisinde yan yana koyar.

    python -m src.captioning.compare_transfer --scratch <deney_sifirdan> --transfer <deney_vrs> --out <klasör>

Her iki klasör de run_baseline çıktısıdır (frozen/ ve layer4_finetune/ içerir).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from src.captioning.batch import atomic_json
from src.captioning.dataset import digest

STAGES = ("frozen", "layer4_finetune")


def compare(scratch: Path, transfer: Path):
    rows, shared = [], None
    for start, root, mode in (("sıfırdan", scratch, "tokenizer_only"), ("VRSBench ağırlıkları", transfer, "weights")):
        for stage in STAGES:
            folder = root / stage
            summary = json.loads((folder / "training_summary.json").read_text(encoding="utf-8"))
            if not summary["complete"]:
                raise ValueError(f"Eğitim tamamlanmamış: {folder}")
            if summary.get("transfer", {}).get("mode") != mode:
                raise ValueError(f"{folder}: beklenen başlangıç '{mode}' değil")
            if digest(folder / "best.pt") != summary["best_checkpoint_sha256"]:
                raise ValueError(f"En iyi checkpoint değiştirilmiş: {folder}")
            key = {k: summary[k] for k in ("train_sha256", "val_sha256", "tokenizer_sha256")}
            key["donor"] = summary["transfer"]["checkpoint_sha256"]
            if shared is None:
                shared = key
            elif shared != key:
                raise ValueError("Koşular aynı veri, tokenizer ve kaynak modelle yapılmalı")
            loss = summary["best_validation_loss"]
            rows.append({"start": start, "stage": stage, "best_epoch": summary["best_epoch"],
                         "completed_epochs": summary["completed_epochs"], "validation_token_cross_entropy": loss,
                         "validation_perplexity": math.exp(loss), "checkpoint_sha256": summary["best_checkpoint_sha256"]})
    return {"rows": rows, **shared,
            "note": "CapERA TRAIN içinden ayrılan doğrulama kaybıdır; test betimleme metriği değildir."}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--transfer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    result = compare(a.scratch, a.transfer)
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / "comparison_transfer.json", result)
    with (a.out / "comparison_transfer.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
