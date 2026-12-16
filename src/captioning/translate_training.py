"""TRAIN referanslarını mevcut ortak çeviri hattıyla Türkçeye çevirir.

Değerlendirme çevirilerinden ayrı önbellek kullanın. Toplu ücretli çağrı yalnızca CLI çalıştırılınca yapılır.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.captioning.dataset import ROOT, read_ids
from src.captioning.training_data import training_references
from src.common.config import load_config
from src.common.io import read_jsonl
from src.data.translate import RETRY_FLAGS, text_key, translate_all
from src.evren.client import EvrenClient, is_peak


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", choices=("vrsbench", "capera"), required=True)
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--config", default=str(ROOT / "configs/translation.yaml"))
    ap.add_argument("--evren-config", default=str(ROOT / "configs/evren.yaml"))
    ap.add_argument("--out", type=Path, required=True, help="Bu veri setinin TRAIN translations.jsonl dosyası")
    ap.add_argument("--ids", type=Path, help="Yalnızca bu listedeki eğitim örnekleri (ör. data/subsets/vrs_train_5000.txt)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-complete", action="store_true", help="Yeni istek varsa kod 2 ile dur; API çağırma")
    ap.add_argument("--yes-peak", action="store_true")
    a = ap.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        raise ValueError("limit pozitif olmalı")
    refs = training_references(a.dataset, load_config(a.paths), read_ids(a.ids) if a.ids else None)
    texts = list(dict.fromkeys(text for captions in refs.values() for text in captions))
    previous = {row["key"]: row for row in read_jsonl(a.out)}
    todo = [text for text in texts if (text_key(text) not in previous
            or RETRY_FLAGS & set(previous[text_key(text)].get("flags", []))
            or not previous[text_key(text)].get("tr", "").strip())]
    if a.limit is not None:
        todo = todo[:a.limit]
    print(json.dumps({"dataset": a.dataset, "source_split": "train", "unique_references": len(texts),
                      "planned_new_requests": len(todo), "dry_run": a.dry_run}))
    if a.require_complete and todo:
        print("DURDU: planned_new_requests sıfır değil; API çağrısı yapılmadı.")
        return 2
    if a.dry_run or not todo:
        return 0
    if is_peak() and len(todo) > 50 and not a.yes_peak:
        print("Hafta içi 09–18: x2 fiyat. Akşam/hafta sonu çalıştırın veya --yes-peak verin.")
        return 2
    cfg, evren = load_config(a.config), load_config(a.evren_config)
    glossary = load_config(ROOT / cfg["glossary"])
    a.out.parent.mkdir(parents=True, exist_ok=True)

    async def execute():
        client = EvrenClient.from_config(a.evren_config)
        try:
            await translate_all(todo, client, evren["models"][cfg["model_key"]], cfg, glossary, a.out)
            print("Kullanım:", client.usage)
        finally:
            await client.aclose()
    asyncio.run(execute())
    final = {row["key"]: row for row in read_jsonl(a.out)}
    complete = all(text_key(text) in final and final[text_key(text)].get("tr", "").strip()
                   and not RETRY_FLAGS & set(final[text_key(text)].get("flags", [])) for text in todo)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
