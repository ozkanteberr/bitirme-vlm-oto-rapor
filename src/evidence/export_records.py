"""Toplu çıkarım kayıtlarından S1/S2 kanıt dosyalarını çıkarır ve betimlemenin değişmediğini denetler (Ç9).

    # S1: infer_baseline çıktısı, S2: batch çıktısı
    python -m src.evidence.export_records export --run <koşu> --system S2 --out <kanit>/S2 [--ids liste.txt]
    # Görüntü ve videolar ayrı koşulardaysa ikisi tek klasöre yazılır:
    python -m src.evidence.export_records export --run <görüntü koşusu> <video koşusu> --system S1 --out <kanit>/S1 --ids data/subsets/gold_40.txt
    # S3, S4, S5 üretildikten sonra: betimleme S2 ile birebir aynı mı?
    python -m src.evidence.export_records check --reference <kanit>/S2 <kanit>/S3 <kanit>/S4 <kanit>/S5

Dosya adı örnek kimliğinin uzantısız hâlidir (ör. Fire_001.json); olay/tespit/takip betikleri bu dosyayı
--merge ile alır ve içindeki source.id korunur.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.evidence.schema import validate_evidence

S1_MODELS = ("resnet18-transformer", "resnet50-transformer")
SYSTEM_MODEL = {"S1": lambda model: model in S1_MODELS, "S2": lambda model: model not in S1_MODELS}
MANIFEST = "_kanit_listesi.json"


def caption_sha(evidence):
    return hashlib.sha256(json.dumps(evidence["caption"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_runs(runs):
    """Koşuların kayıtları ve her örneğin geldiği koşu; aynı örnek iki koşuda varsa hangisinin geçerli olduğu bilinemez."""
    records, origin = {}, {}
    for run in runs:
        found = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "records").glob("*.json"))]
        if not found:
            raise ValueError(f"Kayıt bulunamadı: {run / 'records'}")
        for record in found:
            sid = record["id"]
            if sid in records:
                raise ValueError(f"{sid} iki koşuda da var: {origin[sid]}, {run}")
            records[sid], origin[sid] = record, run
    return records, origin


def plain_id(sid, records):
    """gold_40 kimliğindeki veri seti ekini çıkarır (capera/Fire_026.mp4); ek, kaydın veri setiyle aynı olmalı."""
    dataset, _, name = sid.partition("/")
    return name if name in records and records[name]["evidence"]["source"]["dataset"] == dataset else sid


def export(runs, system: str, out: Path, ids=None):
    runs = [runs] if isinstance(runs, Path) else list(runs)
    records, origin = read_runs(runs)
    wanted = [plain_id(sid, records) for sid in ids] if ids is not None else sorted(records)
    missing = [sid for sid in wanted if sid not in records]
    if missing:
        raise ValueError(f"{len(missing)} örneğin kaydı yok, ör. {missing[:3]}")
    names = {}
    for sid in wanted:
        evidence, name = records[sid]["evidence"], Path(sid).stem + ".json"
        errors = validate_evidence(evidence)
        models = [m["model"] for m in evidence["modules"]]
        if errors:
            raise ValueError(f"{sid}: {errors}")
        if evidence["source"]["id"] != sid or evidence["caption"]["text_tr"] != records[sid]["text_tr"]:
            raise ValueError(f"{sid}: kayıt ile kanıt uyuşmuyor")
        if len(models) != 1 or not SYSTEM_MODEL[system](models[0]):
            raise ValueError(f"{sid}: {system} için beklenmeyen model {models}")
        if name in names:
            raise ValueError(f"Aynı dosya adına düşen iki örnek: {names[name]}, {sid}")
        names[name] = sid
    if out.exists():
        raise FileExistsError(f"{out} var; S2 betimlemeleri sonradan değişmemeli, yeni klasör seçin")
    out.mkdir(parents=True)
    listing = {"system": system, "runs": [str(run) for run in runs], "samples": {}}
    for name, sid in names.items():
        evidence = records[sid]["evidence"]
        (out / name).write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        listing["samples"][sid] = {"file": name, "run": str(origin[sid]), "caption_sha256": caption_sha(evidence)}
    (out / MANIFEST).write_text(json.dumps(listing, ensure_ascii=False, indent=2), encoding="utf-8")
    return listing


def check(reference: Path, others):
    listing = json.loads((reference / MANIFEST).read_text(encoding="utf-8"))["samples"]
    problems = []
    for folder in (reference, *others):
        for sid, info in listing.items():
            path = folder / info["file"]
            if not path.exists():
                problems.append(f"{path}: dosya yok")
                continue
            evidence = json.loads(path.read_text(encoding="utf-8"))
            errors = validate_evidence(evidence)
            if errors:
                problems.append(f"{path}: {errors[0]}")
            if evidence["source"]["id"] != sid:
                problems.append(f"{path}: kimlik '{evidence['source']['id']}', beklenen '{sid}'")
            if "caption" not in evidence or caption_sha(evidence) != info["caption_sha256"]:
                problems.append(f"{path}: betimleme S2 ile aynı değil")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", type=Path, required=True, nargs="+", help="records/ içeren koşu klasörü; birden çok verilebilir")
    e.add_argument("--system", choices=SYSTEM_MODEL, required=True)
    e.add_argument("--ids", type=Path, help="Üzerinde anlaşılan örnek listesi; yoksa bütün kayıtlar")
    e.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--reference", type=Path, required=True, help="S2 klasörü")
    c.add_argument("others", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.command == "export":
        ids = [x for x in a.ids.read_text(encoding="utf-8").splitlines() if x.strip()] if a.ids else None
        listing = export(a.run, a.system, a.out, ids)
        print(f"{a.system}: {len(listing['samples'])} kanıt dosyası geçerli ve yazıldı: {a.out}")
        return 0
    problems = check(a.reference, a.others)
    print("\n".join(problems) if problems else "Bütün dosyalar geçerli; betimlemeler S2 ile birebir aynı.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
