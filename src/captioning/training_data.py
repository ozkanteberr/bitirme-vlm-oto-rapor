"""Yalnızca kaynak TRAIN bölümünden Türkçe denetimli eğitim manifestleri üretir.

Çeviri yoksa İngilizceye sessiz dönüş yapılmaz. --dry-run eksik çeviri sayısını gösterir.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.captioning.dataset import ROOT, digest, read_ids, resolve_media
from src.common.config import load_config
from src.common.io import read_jsonl
from src.data.translate import _clean, text_key


def training_references(dataset, paths, ids=None):
    """ids verilirse yalnızca bu eğitim örnekleri (ör. data/subsets/vrs_train_5000.txt)."""
    ds = paths["datasets"][dataset]
    data = json.loads(Path(ds["captions_train"]).read_text(encoding="utf-8"))
    refs = {}
    if dataset == "vrsbench":
        for item in data:
            conversation = item["conversations"]
            if "[caption]" not in conversation[0]["value"]:
                continue  # VQA ve referring görevleri eğitim betimlemesi değildir
            captions = [_clean(turn["value"]) for turn in conversation if turn["from"] == "gpt"]
            if captions:
                refs.setdefault(item["image"], []).extend(captions)
        heldout = {r["image_id"] for r in json.loads(Path(ds["captions_eval"]).read_text(encoding="utf-8"))}
    else:
        refs = {r["video_id"]: [_clean(text) for text in r["annotation"]["English_caption"]]
                for r in data["ERA_caption"]}
        heldout = {r["video_id"] for r in json.loads(Path(ds["captions_test"]).read_text(encoding="utf-8"))["ERA_caption"]}
    overlap = set(refs) & heldout
    if overlap and dataset == "vrsbench":
        raise ValueError(f"Kaynak TRAIN ile değerlendirme bölümü çakışıyor: {sorted(overlap)[:3]}")
    if ids is not None:
        unknown = set(ids) - refs.keys()
        if unknown:
            raise ValueError(f"Kaynak TRAIN'de olmayan {len(unknown)} kimlik, ör. {sorted(unknown)[:3]}")
        refs = {sid: refs[sid] for sid in ids}
    return {sid: list(dict.fromkeys(texts)) for sid, texts in refs.items()}


def split_records(rows, fraction, seed):
    if not 0 < fraction < 1 or len(rows) < 2:
        raise ValueError("En az iki kaynak örnek ve 0<validation_fraction<1 gerekir")
    ids = sorted(row["id"] for row in rows)
    if len(ids) != len(set(ids)):
        raise ValueError("Tekrarlanan kaynak örneği")
    n = max(1, min(len(ids) - 1, round(len(ids) * fraction)))
    val = set(random.Random(seed).sample(ids, n))
    return ([row for row in rows if row["id"] not in val], [row for row in rows if row["id"] in val])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", choices=("vrsbench", "capera"), required=True)
    ap.add_argument("--media-root", type=Path, help="Varsa açılmış eğitim medyası; yoksa ZIP'ten yerel önbelleğe çıkarılır")
    ap.add_argument("--translations", type=Path, required=True, help="TRAIN İngilizce cümlelerinin translations.jsonl önbelleği")
    ap.add_argument("--config", default=str(ROOT / "configs/baseline.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", type=Path, help="Yalnızca bu listedeki eğitim örnekleri (ör. data/subsets/vrs_train_5000.txt)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Var olan manifesti doğrula; kayıp yerel medyayı yeniden hazırla")
    a = ap.parse_args(argv)
    cfg, paths = load_config(a.config), load_config(a.paths)
    refs = training_references(a.dataset, paths, read_ids(a.ids) if a.ids else None)
    translations = {row["key"]: row for row in read_jsonl(a.translations)}
    missing = {text_key(text): text for texts in refs.values() for text in texts
               if (text_key(text) not in translations or not translations[text_key(text)].get("tr", "").strip()
                   or {"boş", "kesildi"} & set(translations[text_key(text)].get("flags", [])))}
    print(json.dumps({"dataset": a.dataset, "source_train_samples": len(refs), "missing_unique_translations": len(missing)},
                     ensure_ascii=False))
    if a.dry_run:
        return 0
    if a.out.exists() and not a.resume:
        raise FileExistsError(a.out)
    if missing:
        raise ValueError("Eğitim referanslarının Türkçe çevirisi eksik. Eval çevirileri eğitim için kullanılamaz.")
    archive_key = "images_train_zip" if a.dataset == "vrsbench" else "videos_zip"
    splits = paths["datasets"][a.dataset].get("media_splits", {}).get("train") if a.dataset == "capera" else None
    if a.dataset == "capera" and not splits:
        raise ValueError("CapERA için media_splits.train gerekli")
    media, media_provenance = resolve_media(sorted(refs), Path(paths["datasets"][a.dataset][archive_key]),
                                           Path(paths["local_cache"]) / "captioning" / a.dataset, a.media_root,
                                           split_components=splits)
    rows = [{"id": "train/" + sid if a.dataset == "capera" else sid, "dataset": a.dataset,
             "media_type": "image" if a.dataset == "vrsbench" else "video",
             "path": str(media[sid]), "source_split": "train",
             "refs_tr": [translations[text_key(text)]["tr"] for text in texts]} for sid, texts in sorted(refs.items())]
    train, val = split_records(rows, cfg["validation_fraction"], cfg["seed"])
    ds = paths["datasets"][a.dataset]
    provenance = {"dataset": a.dataset, "source_split": "train", "seed": cfg["seed"],
                  "validation_fraction": cfg["validation_fraction"], "train": len(train), "validation": len(val),
                  "ids_file": str(a.ids) if a.ids else None, "ids_sha256": digest(a.ids) if a.ids else None,
                  "source_sha256": digest(ds["captions_train"]), "translations_sha256": digest(a.translations),
                  "media": media_provenance}
    if a.out.exists():
        for name, records in (("train", train), ("validation", val)):
            if list(read_jsonl(a.out / f"{name}.jsonl")) != records:
                raise ValueError("Eğitim manifesti değişmiş; mevcut deneyin üzerine yazılmadı")
        previous = json.loads((a.out / "provenance.json").read_text(encoding="utf-8"))
        # Colab yerel kopyası ve Drive'daki ZIP aynı SHA'ya sahipse konumu değişebilir.
        # Manifest yolları, arşiv içeriği ve diğer tüm kaynak özetleri yine eşleşmelidir.
        for value in (previous, provenance):
            if "archive_sha256" in value["media"]:
                value["media"].pop("archive", None)
        if previous != provenance:
            raise ValueError("Eğitim verisi veya çeviri kaynağı değişmiş")
        print("Eğitim/doğrulama manifestleri doğrulandı; yerel medya hazır.")
        return 0
    a.out.mkdir(parents=True)
    for name, records in (("train", train), ("validation", val)):
        with (a.out / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (a.out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
