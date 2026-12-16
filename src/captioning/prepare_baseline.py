"""Çeviri sıfır-istek kontrolü; yalnızca TRAIN açıklamalarından SentencePiece ve uzunluk raporu."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, digest, read_ids
from src.captioning.tokenizer import SentencePieceTokenizer, corpus_hash, length_report
from src.captioning.training_data import split_records, training_references
from src.common.config import load_config
from src.common.io import read_jsonl
from src.data.translate import RETRY_FLAGS, text_key


def verified_text_splits(dataset, paths, ids, translations, cfg):
    refs = training_references(dataset, paths, ids)
    cache = {row["key"]: row for row in read_jsonl(translations)}
    texts = list(dict.fromkeys(text for group in refs.values() for text in group))
    todo = [text for text in texts if text_key(text) not in cache
            or not cache[text_key(text)].get("tr", "").strip()
            or RETRY_FLAGS & set(cache[text_key(text)].get("flags", []))]
    status = {"dataset": dataset, "unique_references": len(texts), "planned_new_requests": len(todo), "api_called": False}
    if todo:
        return status, None, None
    rows = [{"id": "train/" + sid if dataset == "capera" else sid, "dataset": dataset,
             "refs_tr": [cache[text_key(text)]["tr"] for text in group]} for sid, group in sorted(refs.items())]
    train, val = split_records(rows, cfg["validation_fraction"], cfg["seed"])
    return status, train, val


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("vrsbench", "capera"), required=True)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--translations", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/baseline.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    cfg, paths = load_config(a.config), load_config(a.paths)
    status, train, val = verified_text_splits(a.dataset, paths, read_ids(a.ids) if a.ids else None, a.translations, cfg)
    print(json.dumps(status, ensure_ascii=False), flush=True)
    if status["planned_new_requests"]:
        print("DURDU: yeni çeviri isteği sıfır olmalı. Çeviri/eğitim başlatılmadı.")
        return 2
    if a.dry_run:
        return 0
    provenance = {"train_corpus_sha256": corpus_hash(train), "validation_corpus_sha256": corpus_hash(val),
                  "training_ids": [row["id"] for row in train], "validation_ids": [row["id"] for row in val],
                  "translations_sha256": digest(a.translations), "ids_sha256": digest(a.ids) if a.ids else None,
                  "seed": cfg["seed"], "validation_fraction": cfg["validation_fraction"],
                  "settings": cfg["tokenizer"]}
    if a.out.exists():
        if not a.resume:
            raise FileExistsError("Tokenizer dizini var; --resume veya yeni --out seçin")
        old = json.loads((a.out / "tokenizer.json").read_text(encoding="utf-8"))
        if old["provenance"] != provenance:
            raise ValueError("Tokenizer verisi veya ayarları değişmiş")
        tokenizer = SentencePieceTokenizer((a.out / "tokenizer.model").read_bytes(), provenance)
        if tokenizer.sha256 != old["sha256"]:
            raise ValueError("Tokenizer dosyası değişmiş")
    else:
        tokenizer = SentencePieceTokenizer.train((text for row in train for text in row["refs_tr"]),
                                                  cfg["tokenizer"], provenance)
        a.out.mkdir(parents=True)
        (a.out / "tokenizer.model").write_bytes(tokenizer.model_proto)
        atomic_json(a.out / "tokenizer.json", {"type": "sentencepiece", "sha256": tokenizer.sha256,
                                               "vocab_size": tokenizer.vocab_size, "provenance": provenance})
    report = {"train": length_report(tokenizer, train, max_fraction=cfg["tokenizer"]["max_truncation_fraction"]),
              "validation": length_report(tokenizer, val, max_fraction=cfg["tokenizer"]["max_truncation_fraction"]),
              "selection_basis": "train_only", "tokenizer_sha256": tokenizer.sha256}
    atomic_json(a.out / "lengths.json", report)
    print(json.dumps({"train": report["train"], "validation": report["validation"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
