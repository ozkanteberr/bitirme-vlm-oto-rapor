"""Rapor videoları (S2–S5) için ayrıntılı istem seçimi: yalnızca CapERA TRAIN videoları, önceden yazılmış kural (Ç17).

    # 1. Kredi harcamadan denetle: videolar, istemler, tahmini token
    python -m src.captioning.report_trial run --configs configs/captioning_rapor_{a,b,c}.yaml --out <klasör> --dry-run
    # 2. Üret; isaretleme.csv (istem adı gizli) ve kareler/ yazılır
    python -m src.captioning.report_trial run --configs configs/captioning_rapor_{a,b,c}.yaml --out <klasör>
    # 3. Tablo doldurulduktan sonra kuralı uygula
    python -m src.captioning.report_trial choose --out <klasör>

Kural: (1) Üç denemede tamamlanamayan veya Markdown üreten istem elenir. (2) Ortancası 3 cümleden veya 20 kelimeden kısa
istem ayrıntılı sayılmaz, elenir. (3) Kalanlardan 20 videodaki toplam uydurma sayısı en az olan seçilir. (4) En aza en çok
2 hata uzaklıktaki istemler eşit sayılır; aralarından önceki cümleye bağlı cümlesi en az olan, yine eşitse hatası az olan
alınır. Metin benzerliği puanı kullanılmaz: CapERA referansları tek kısa cümledir ve kısa metni ödüllendirir.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from src.captioning import batch
from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, read_ids, resolve_media
from src.captioning.prompt_trial import describe, run_until_complete, words
from src.common.config import load_config
from src.common.io import read_jsonl
from src.common.text import tr_lower
from src.eval.hallucination import ERRORS, FIELDS, read_sheet, write_csv
from src.evren.client import is_peak
from src.report.r1 import _FOLLOWS, sentences

MIN_SENTENCES, MIN_WORDS, TIE = 3, 20, 2
TOKENS_PER_VIDEO = 2551 + 100  # 200 CapERA videosunda ölçülen giriş; çıkış için üst tahmin


def pick_videos(ids, n, seed):
    """gold_40 ile aynı adı taşıyanlar atlanır: TRAIN'de başka videodur, ama karıştırılmaya açıktır."""
    listed = (ROOT / "data/subsets/gold_40.txt").read_text(encoding="utf-8").split()
    gold = {g.partition("/")[2] for g in listed}
    return sorted(random.Random(f"{seed}-rapor").sample(sorted(set(ids) - gold), n))


def style(texts):
    """Rapor her cümleyi ayrı denetler; cümleler rapor üreticinin kendi ayırıcısıyla sayılır."""
    split = [sentences(t) for t in texts]
    return {"median_sentences": statistics.median(map(len, split)) if split else 0, "sentences": sum(map(len, split)),
            "dependent": sum(bool(_FOLLOWS.match(tr_lower(s))) for parts in split for s in parts[1:])}


def rejected(row):
    if not row["complete"]:
        return "tamamlanamadı"
    if row["markdown"]:
        return "Markdown üretti"
    if row["median_sentences"] < MIN_SENTENCES or row["median_words"] < MIN_WORDS:
        return "yeterince ayrıntılı değil"
    return None


def choose(rows):
    left = [r for r in rows if not rejected(r)]
    if not left:
        return None
    least = min(r["errors"] for r in left)
    return min((r for r in left if r["errors"] <= least + TIE), key=lambda r: (r["dependent"], r["errors"]))["prompt_id"]


def contact_sheet(video: Path, dest: Path, columns=4, rows=2, width=480):
    """İşaretleyenin bakacağı sekiz kare, videonun başından sonuna eşit aralıkla."""
    import cv2
    import numpy as np
    capture, frames = cv2.VideoCapture(str(video)), []
    while (read := capture.read())[0]:
        frames.append(read[1])
    capture.release()
    if not frames:
        raise ValueError(f"Kare okunamadı: {video}")
    n = columns * rows
    height = round(width * frames[0].shape[0] / frames[0].shape[1])
    tiles = [cv2.resize(frames[round(i * (len(frames) - 1) / (n - 1))], (width, height)) for i in range(n)]
    sheet = np.vstack([np.hstack(tiles[r * columns:(r + 1) * columns]) for r in range(rows)])
    if not cv2.imwrite(str(dest), sheet):
        raise OSError(f"Yazılamadı: {dest}")


def blind_rows(texts, seed):
    """texts: {istem: {video: metin}}. İstem adı görünmesin diye satırlar karışık sırada ve kodla yazılır."""
    pairs = [(pid, sid) for pid in sorted(texts) for sid in sorted(texts[pid])]
    random.Random(f"{seed}-sira").shuffle(pairs)
    rows, key = [], {}
    for i, (pid, sid) in enumerate(pairs, 1):
        code = f"k{i:03d}"
        key[code] = {"prompt_id": pid, "id": sid}
        rows.append({"id": code, "veri": "capera", "dosya": sid, "betimleme": texts[pid][sid]})
    return rows, key


def generate(a):
    if is_peak() and not (a.dry_run or a.yes_peak):
        print("Hafta içi 09–18: x2 fiyat. Akşam/hafta sonu çalıştırın veya --yes-peak verin.")
        return 2
    paths = load_config(a.paths)
    capera, configs = paths["datasets"]["capera"], {load_config(c)["prompt_id"]: c for c in a.configs}
    if len(configs) != len(a.configs):
        raise ValueError("Aynı prompt_id iki ayar dosyasında")
    ids = pick_videos(read_ids(ROOT / "data/subsets/capera_train_1473.txt"), a.n, a.seed)
    media, source = resolve_media(ids, Path(capera["videos_zip"]), Path(paths["local_cache"]) / "captioning/capera",
                                  split_components=capera["media_splits"]["train"])
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "media.jsonl"
    content = "".join(json.dumps({"id": f"train/{i}", "dataset": "capera", "media_type": "video",
                                  "path": str(media[i])}, ensure_ascii=False) + "\n" for i in ids)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != content:
        raise ValueError("Örneklem değişmiş; yeni --out kullanın")
    manifest.write_text(content, encoding="utf-8")
    atomic_json(a.out / "medya_kaynagi.json", source)  # her videonun ZIP içindeki yolu: TRAIN klasörü buradan görülür
    if a.dry_run:
        for config in configs.values():
            batch.main(["--manifest", str(manifest), "--config", str(config), "--out", str(a.out / "dry"), "--dry-run"])
        requests = len(configs) * a.n
        tokens = f"{requests * TOKENS_PER_VIDEO:,}".replace(",", ".")
        print(f"{requests} istek, yaklaşık {tokens} token (yeniden denemeler hariç)")
        return 0
    results, texts = [], {}
    for prompt_id, config in configs.items():
        out = a.out / prompt_id
        summary, failed = run_until_complete(["--manifest", str(manifest), "--config", str(config)], out, 3)
        texts[prompt_id] = {r["id"]: r["text_tr"] for r in read_jsonl(out / "predictions.jsonl")}
        found = list(texts[prompt_id].values())
        row = {"prompt_id": prompt_id, "config": str(config), "complete": summary["complete"], "failed_first_pass": failed,
               **describe(found, MIN_WORDS), **style(found)}
        row.pop("length_gap")  # bu kuralda hedef uzunluk yok
        results.append({**row, "rejected": rejected(row)})
    atomic_json(a.out / "istemler.json", {"n": a.n, "seed": a.seed, "rule": rule(), "results": results})
    # Elenen istem işaretlenmez: sonucu değiştirmez, işaretleyenin işini artırır.
    rows, key = blind_rows({r["prompt_id"]: texts[r["prompt_id"]] for r in results if not r["rejected"]}, a.seed)
    sheets = a.out / "kareler"
    sheets.mkdir(exist_ok=True)
    for sid in ids:
        contact_sheet(media[sid], sheets / f"{Path(sid).stem}.jpg")
    if not (a.out / "isaretleme.csv").exists():  # doldurulmuş tablo ezilmez
        write_csv(a.out / "isaretleme.csv", rows, FIELDS)
        atomic_json(a.out / "anahtar.json", key)
    print(json.dumps(results, ensure_ascii=False, indent=1))
    return 0


def rule():
    return __doc__.split("Kural: ")[1].strip()


def decide(a):
    report = json.loads((a.out / "istemler.json").read_text(encoding="utf-8"))
    key = json.loads((a.out / "anahtar.json").read_text(encoding="utf-8"))
    sheet = read_sheet(a.sheet or a.out / "isaretleme.csv")
    if sheet.keys() != key.keys():
        raise ValueError("Tablo ile anahtar aynı satırları içermiyor")
    for row in report["results"]:
        marks = [sheet[c] for c, k in key.items() if k["prompt_id"] == row["prompt_id"]]
        row["errors"] = sum(m[e] for m in marks for e in ERRORS) if marks else None
        row["captions_with_error"] = sum(any(m[e] for e in ERRORS) for m in marks) if marks else None
        row["by_type"] = {e: sum(m[e] for m in marks) for e in ERRORS} if marks else None
        row["errors_per_sentence"] = row["errors"] / row["sentences"] if marks else None
    report.update(annotator=a.annotator, selected=choose(report["results"]))
    atomic_json(a.out / "istem_secimi.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["selected"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--configs", type=Path, nargs="+", required=True)
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    r.add_argument("--dry-run", action="store_true", help="İstekleri hazırla, EVREN'e gönderme")
    r.add_argument("--yes-peak", action="store_true", help="Hafta içi 09–18 (x2 fiyat) çalıştırmaya izin ver")
    c = sub.add_parser("choose")
    c.add_argument("--sheet", type=Path)
    c.add_argument("--annotator", required=True, help="Tabloyu kim doldurdu (insan mı, yapay zekâ mı); sonuca yazılır")
    for p in (r, c):
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return generate(a) if a.command == "run" else decide(a)


if __name__ == "__main__":
    raise SystemExit(main())
