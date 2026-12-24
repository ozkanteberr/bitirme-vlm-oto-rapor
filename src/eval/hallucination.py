"""Uydurma bilgi incelemesi: örnek seçimi, işaretleme tablosu ve özet (Ç8).

    python -m src.eval.hallucination sample --run <vrs_vlm>:50 --run <capera_vlm>:25 --out <klasör>
    # isaretleme_1.csv ve isaretleme_2.csv iki kişi tarafından birbirinden habersiz doldurulur
    python -m src.eval.hallucination summarize <klasör>/isaretleme_1.csv [<klasör>/isaretleme_2.csv] --out <klasör>/ozet

Her hata sütununa o betimlemedeki hata SAYISI yazılır (yoksa 0). Boş hücre "incelenmedi" demektir ve kabul edilmez.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

ERRORS = {"olmayan_nesne": "Olmayan nesne", "yanlis_sayi": "Yanlış sayı", "yanlis_konum": "Yanlış konum",
          "yanlis_hareket": "Yanlış hareket", "gorulemez_bilgi": "Görülemeyecek bilgi (yer adı, tarih, amaç)"}
FIXED = ["id", "veri", "dosya", "betimleme"]
FIELDS = FIXED + list(ERRORS) + ["hatali_ifade", "not"]


def select(run: Path, n: int, seed: int):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if not summary["complete"]:
        raise ValueError(f"Koşu tamamlanmamış, seçim yanlı olur: {run}")
    media = {r["id"]: r for r in json.loads((run / "experiment.json").read_text(encoding="utf-8"))["manifest"]}
    texts = {}
    for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        texts[row["id"]] = row["text_tr"]
    dataset = next(iter(media.values()))["dataset"]
    ids = sorted(random.Random(f"{seed}-{dataset}-hata").sample(sorted(texts), n))
    return [{"id": sid, "veri": dataset, "dosya": media[sid]["path"], "betimleme": texts[sid]} for sid in ids]


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:  # Excel Türkçe karakterleri tanısın
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";", restval="")
        writer.writeheader()
        writer.writerows(rows)


def read_sheet(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["id"]: row for row in csv.DictReader(stream, delimiter=";")}
    if not rows:
        raise ValueError(f"Boş tablo: {path}")
    for sid, row in rows.items():
        for key in ERRORS:
            value = (row.get(key) or "").strip()
            if not value.isdigit():
                raise ValueError(f"{path.name} / {sid} / {key}: 0 veya pozitif tam sayı olmalı, '{value}' yazılmış")
            row[key] = int(value)
        if any(row[k] for k in ERRORS) and not (row.get("hatali_ifade") or "").strip():
            raise ValueError(f"{path.name} / {sid}: hata işaretli ama hatali_ifade boş")
    return rows


def kappa(a, b):
    """İki kişinin var/yok işaretleri için Cohen kappa; ikisi de tek değer kullandıysa tanımsızdır."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((sum(x == v for x in a) / n) * (sum(y == v for y in b) / n) for v in (True, False))
    return None if expected == 1 else (observed - expected) / (1 - expected)


def wilson(k, n, z=1.96):
    """k/n oranının %95 Wilson güven aralığı; küçük örneklemde de 0–1 dışına taşmaz."""
    p, d = k / n, 1 + z * z / n
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    mid = p + z * z / (2 * n)
    return [max(0.0, (mid - half) / d), min(1.0, (mid + half) / d)]


def summarize(first, second=None, examples=2):
    if second is not None and first.keys() != second.keys():
        raise ValueError("İki tablo aynı örnekleri içermeli")
    datasets = sorted({r["veri"] for r in first.values()})
    table = []
    for key, label in ERRORS.items():
        hit = [r for r in first.values() if r[key]]
        row = {"key": key, "label": label, "errors": sum(r[key] for r in hit), "captions": len(hit),
               "by_dataset": {d: sum(r["veri"] == d for r in hit) for d in datasets},
               "examples": [{"id": r["id"], "text": r["hatali_ifade"]} for r in hit[:examples]]}
        if second is not None:
            a, b = [bool(first[s][key]) for s in first], [bool(second[s][key]) for s in first]
            row["agreement"] = sum(x == y for x, y in zip(a, b)) / len(a)
            row["kappa"] = kappa(a, b)
        table.append(row)
    wrong = {}
    for d in datasets:
        rows = [r for r in first.values() if r["veri"] == d]
        k = sum(any(r[e] for e in ERRORS) for r in rows)
        sentences = sum(len(re.findall(r"[.!?](?:\s|$)", r.get("betimleme", ""))) for r in rows)
        errors = sum(r[e] for r in rows for e in ERRORS)
        wrong[d] = {"captions": k, "n": len(rows), "ci95": wilson(k, len(rows)),
                    "errors_per_sentence": errors / sentences if sentences else None}
    clean = sum(not any(r[k] for k in ERRORS) for r in first.values())
    return {"n": len(first), "n_by_dataset": {d: sum(r["veri"] == d for r in first.values()) for d in datasets},
            "captions_without_error": clean, "with_error": wrong, "two_annotators": second is not None, "errors": table}


def markdown(result):
    comma = lambda x: "–" if x is None else f"{x:.2f}".replace(".", ",")
    datasets, two = list(result["n_by_dataset"]), result["two_annotators"]
    head = ["Hata türü", "Hata sayısı", "Hatalı betimleme"] + [f"{d} (n={result['n_by_dataset'][d]})" for d in datasets]
    head += ["Uyum", "Kappa"] if two else []
    lines = ["| " + " | ".join(head + ["Örnekler"]) + " |", "|" + "---|" * (len(head) + 1)]
    for r in result["errors"]:
        cells = [r["label"], r["errors"], f"{r['captions']}/{result['n']}"] + [r["by_dataset"][d] for d in datasets]
        cells += [comma(r["agreement"]), comma(r["kappa"])] if two else []
        shown = "<br>".join(f"{e['id']}: {e['text']}".replace("|", "/") for e in r["examples"]) or "–"
        lines.append("| " + " | ".join(map(str, cells + [shown])) + " |")
    lines += ["", f"Hiç hata işaretlenmeyen betimleme: {result['captions_without_error']}/{result['n']}."]
    for d, w in result["with_error"].items():
        low, high = (f"{100 * x:.0f}" for x in w["ci95"])
        lines.append(f"{d}: en az bir hatası olan {w['captions']}/{w['n']} (%95 güven aralığı %{low}–{high}); "
                     f"cümle başına {comma(w['errors_per_sentence'])} hata.")
    if two:
        lines.append("Sayılar birinci kişinin işaretleridir; uyum ve kappa hatanın var/yok işaretine göredir.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--run", action="append", required=True, help="koşu_klasörü:örnek_sayısı")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("summarize")
    m.add_argument("sheets", type=Path, nargs="+")
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == "sample":
        rows = []
        for spec in a.run:
            folder, _, n = spec.rpartition(":")
            rows += select(Path(folder), int(n), a.seed)
        a.out.mkdir(parents=True, exist_ok=True)
        for k in (1, 2):
            write_csv(a.out / f"isaretleme_{k}.csv", rows, FIELDS)
        print(f"{len(rows)} örnek seçildi; iki boş tablo yazıldı: {a.out}")
        return 0
    if len(a.sheets) > 2:
        raise ValueError("En fazla iki tablo")
    result = summarize(*map(read_sheet, a.sheets))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "hata_ozeti.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    text = markdown(result)
    (a.out / "hata_ozeti.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
