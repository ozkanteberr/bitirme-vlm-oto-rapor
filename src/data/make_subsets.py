"""Değerlendirme alt kümelerini dondurur.

Yalnızca betimleme JSON'larını okur; görüntü/video gerekmez.

    python -m src.data.make_subsets                       # Colab (Drive yolları)
    DATA_ROOT=C:/.../data_local python -m src.data.make_subsets   # yerelde

Çıktı (repoya girer):
    data/subsets/vrs_eval_500.txt, capera_eval_200.txt, rsicd_eval_300.txt, gold_40.txt
    data/subsets/manifest.json   -> seed, kaynak dosyaların SHA-256 özeti, sayılar, sınıf dağılımları

    data/subsets/vrs_train_5000.txt  (eğitim örneklemi)

Dosyalar zaten varsa üzerine YAZMAZ (alt kümeler bir kez dondurulur); yalnızca eksik olanı ekler. Bilerek yeniden
üretmek için --force verin ve nedenini commit mesajına yazın.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from src.common.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- kimlik listelerini okuma
def vrsbench_ids(path) -> list[str]:
    data = json.load(open(path, encoding="utf-8"))
    return sorted({x["image_id"] for x in data if x.get("type", "caption") == "caption"})


def vrsbench_train_captions(path) -> dict[str, str]:
    """VRSBench_train.json'da betimleme, tespit ve soru-cevap kayıtları karışıktır; yalnızca [caption] alınır.
    Aynı görüntü iki kez geçerse (2 görüntü) ilk betimleme kullanılır."""
    out: dict[str, str] = {}
    for x in json.load(open(path, encoding="utf-8")):
        human, answer = x["conversations"][:2]
        if "[caption]" in human["value"]:
            out.setdefault(x["image"], answer["value"])
    return out


def vrsbench_source(image_id: str) -> str:
    """VRSBench görüntüleri iki kaynaktan gelir: P ile başlayanlar DOTA, sayısal olanlar DIOR."""
    return "DOTA" if image_id.startswith("P") else "DIOR"


def capera_ids(path) -> list[str]:
    data = json.load(open(path, encoding="utf-8"))["ERA_caption"]
    return sorted(x["video_id"] for x in data)


def capera_class(video_id: str) -> str:
    return re.sub(r"_\d+\.mp4$", "", video_id)


def rsicd_ids(path, split: str) -> list[str]:
    data = json.load(open(path, encoding="utf-8"))["images"]
    return sorted(x["filename"] for x in data if x["split"] == split)


# ---------------------------------------------------------------- örnekleme
def sample_stratified(ids: list[str], key, n: int, rng: random.Random, equal: bool) -> list[str]:
    """equal=True: her gruptan eşit sayıda; False: grup büyüklüğüyle orantılı."""
    groups = collections.defaultdict(list)
    for i in ids:
        groups[key(i)].append(i)
    names = sorted(groups)
    if equal:
        per, extra = divmod(n, len(names))
        quota = {g: per + (1 if k < extra else 0) for k, g in enumerate(names)}
    else:
        quota = {g: round(n * len(groups[g]) / len(ids)) for g in names}
        quota[names[-1]] += n - sum(quota.values())  # yuvarlama farkını kapat
    out = []
    for g in names:
        if quota[g] > len(groups[g]):
            raise ValueError(f"'{g}' grubunda {len(groups[g])} örnek var, {quota[g]} isteniyor")
        out += rng.sample(groups[g], quota[g])
    return sorted(out)


def build(cfg_subsets: dict, paths: dict) -> tuple[dict[str, list[str]], dict]:
    seed = cfg_subsets["seed"]
    S = cfg_subsets["subsets"]
    ds = paths["datasets"]
    out, info = {}, {}

    # Her alt küme kendi rng'sini kullanır: birine dokunmak diğerlerini değiştirmez.
    c = S["vrs_eval_500"]
    ids = vrsbench_ids(ds["vrsbench"]["captions_eval"])
    out["vrs_eval_500"] = sample_stratified(ids, vrsbench_source, c["n"], random.Random(f"{seed}-vrs"), equal=False)
    info["vrs_eval_500"] = {"source_file": ds["vrsbench"]["captions_eval"], "population": len(ids),
                            "by_group": dict(collections.Counter(map(vrsbench_source, out["vrs_eval_500"])))}

    c = S["capera_eval_200"]
    ids = capera_ids(ds["capera"]["captions_test"])
    out["capera_eval_200"] = sample_stratified(ids, capera_class, c["n"], random.Random(f"{seed}-capera"), equal=True)
    info["capera_eval_200"] = {"source_file": ds["capera"]["captions_test"], "population": len(ids),
                               "by_group": dict(sorted(collections.Counter(map(capera_class, out["capera_eval_200"])).items()))}

    c = S["rsicd_eval_300"]
    ids = rsicd_ids(ds["rsicd"]["captions"], c["split"])
    out["rsicd_eval_300"] = sorted(random.Random(f"{seed}-rsicd").sample(ids, c["n"]))
    info["rsicd_eval_300"] = {"source_file": ds["rsicd"]["captions"], "population": len(ids)}

    # gold: VRSBench'ten kaynak başına eşit, CapERA'dan her biri farklı sınıftan
    g = S["gold_40"]["from"]
    rng = random.Random(f"{seed}-gold")
    gold_vrs = sample_stratified(out["vrs_eval_500"], vrsbench_source, g["vrs_eval_500"], rng, equal=True)
    by_cls = collections.defaultdict(list)
    for v in out["capera_eval_200"]:
        by_cls[capera_class(v)].append(v)
    classes = rng.sample(sorted(by_cls), g["capera_eval_200"])
    gold_cap = sorted(rng.choice(sorted(by_cls[k])) for k in classes)
    visdrone = g.get("visdrone_val", [])  # elle seçilen dizilerin adları
    out["gold_40"] = ([f"vrsbench/{i}" for i in gold_vrs] + [f"capera/{i}" for i in gold_cap]
                      + [f"visdrone_mot/{i}.mp4" for i in visdrone])
    info["gold_40"] = {"note": f"VisDrone val'den {len(visdrone)} dizi elle seçildi (README, 1 Ocak 2027'de eklendi)",
                       "capera_classes": sorted(classes)}

    if c := S.get("vrs_train_5000"):
        src = ds["vrsbench"]["captions_train"]
        ids = sorted(vrsbench_train_captions(src))
        # Görüntüler büyük görüntülerden kesilmiş (P0003_0002 -> P0003): değerlendirmeyle ortak olan elenir.
        parent = lambda i: i.split("_")[0]
        held = {parent(i) for i in vrsbench_ids(ds["vrsbench"]["captions_eval"])}
        free = [i for i in ids if parent(i) not in held]
        out["vrs_train_5000"] = sample_stratified(free, vrsbench_source, c["n"], random.Random(f"{seed}-vrs-train"), equal=True)
        info["vrs_train_5000"] = {"source_file": src, "population": len(ids), "eval_overlap_removed": len(ids) - len(free),
                                  "by_group": dict(collections.Counter(map(vrsbench_source, out["vrs_train_5000"])))}

    for k in info:
        info[k]["n"] = len(out[k])
    return out, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "subsets.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs" / "paths.yaml"))
    ap.add_argument("--out", default=None, help="Varsayılan: paths.yaml > subsets_dir")
    ap.add_argument("--force", action="store_true", help="Var olan alt kümelerin üzerine yaz")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    paths = load_config(a.paths)
    out_dir = Path(a.out) if a.out else ROOT / paths["subsets_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    subsets, info = build(cfg, paths)
    existing = [k for k in subsets if (out_dir / f"{k}.txt").exists()]
    old = {}
    if existing and not a.force:
        print(f"Zaten dondurulmuş, dokunulmadı: {existing}. Üzerine yazmak için --force (nedenini commit'e yazın).")
        if len(existing) == len(subsets):
            return 1
        subsets = {k: v for k, v in subsets.items() if k not in existing}  # yalnızca yeni eklenenler
        info = {k: v for k, v in info.items() if k in subsets}
        if (out_dir / "manifest.json").exists():
            old = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

    for name, ids in subsets.items():
        (out_dir / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")
    sources = {}
    for k, v in info.items():
        if "source_file" in v:
            p = v.pop("source_file")
            sources[Path(p).name] = sha256(p)
            v["source"] = Path(p).name
    for v in info.values():
        v["created"] = dt.date.today().isoformat()
    manifest = {"seed": cfg["seed"], "created": old.get("created", dt.date.today().isoformat()),
                "source_sha256": {**old.get("source_sha256", {}), **sources},
                "subsets": {**old.get("subsets", {}), **info}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    for name, ids in subsets.items():
        print(f"{name:16s} {len(ids):4d} örnek -> {out_dir / (name + '.txt')}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
