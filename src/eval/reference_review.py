"""Eski düzeltme önerilerinin yeni referans dosyasında hâlâ geçerli olup olmadığını listeler (Ç1, 5. adım).

    python -m src.eval.reference_review --review review_summary.json --old <eski refs_tr.jsonl> \\
        --new <onaylı vrs_eval_500.jsonl> --out oneriler.md

Referans dosyasını değiştirmez; Özkan'a gönderilecek listeyi üretir.
"""
from __future__ import annotations

import argparse
import difflib
import unicodedata
import json
from pathlib import Path

from src.eval.captions import indexed

APPLIED, VALID, PARTIAL, CHANGED = "uygulanmış", "hâlâ geçerli", "kısmen geçerli", "metin değişmiş, elle bak"


def words(text):
    return unicodedata.normalize("NFC", text).split()


def faulty_fragments(old, correction, context=1):
    """Önerinin değiştirdiği yerlerin eski hâli, bir komşu kelimeyle birlikte."""
    a, b = words(old), words(correction)
    out = []
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append(" ".join(a[max(0, i1 - context):i2 + context]))
    return out


def classify(old, correction, new):
    old, correction, new = (" ".join(words(t)) for t in (old, correction, new))
    if new == correction:
        return APPLIED, []
    fragments = faulty_fragments(old, correction)
    padded = f" {new} "
    remaining = [f for f in fragments if f" {f} " in padded]
    if remaining:
        return (VALID if len(remaining) == len(fragments) else PARTIAL), remaining
    return CHANGED, []


def review(records, old, new):
    rows = []
    for record in records:
        if record["status"] == "E" or not record["correction"]:
            continue
        sid = record["image_id"]
        if sid not in new:
            raise ValueError(f"Yeni referansta örnek yok: {sid}")
        status, remaining = classify(old[sid]["refs_tr"][0], record["correction"], new[sid]["refs_tr"][0])
        rows.append({"id": sid, "tur": record["category"], "durum": status, "kalan": remaining,
                     "oneri": record["correction"], "yeni": new[sid]["refs_tr"][0], "not": record["note"]})
    return rows


def markdown(rows, changed, total):
    order = [VALID, PARTIAL, CHANGED, APPLIED]
    counts = {name: sum(r["durum"] == name for r in rows) for name in order}
    lines = ["# Düzeltme önerilerinin yeni referanstaki durumu", "",
             f"{total} referansın {changed} tanesi eski dosyadan farklı. "
             + ", ".join(f"{name}: {counts[name]}" for name in order) + ".", ""]
    for row in sorted(rows, key=lambda r: (order.index(r["durum"]), r["id"])):
        lines += [f"## {row['id']} · {row['durum']} ({row['tur']})", ""]
        if row["durum"] != APPLIED:
            lines += [f"- Yeni dosyadaki metin: {row['yeni']}"]
            lines += [f"- Hâlâ duran ifade: \"{f}\"" for f in row["kalan"]]
            lines += [f"- Öneri: {row['oneri']}", f"- Neden: {row['not']}"]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--review", type=Path, required=True, help="review_summary.json (review_records alanı)")
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    old, new = indexed(a.old), indexed(a.new)
    if old.keys() != new.keys():
        raise ValueError(f"Eski ve yeni dosyanın örnekleri farklı: {len(old.keys() ^ new.keys())} kimlik")
    rows = review(json.loads(a.review.read_text(encoding="utf-8"))["review_records"], old, new)
    changed = sum(words(" ".join(old[k]["refs_tr"])) != words(" ".join(new[k]["refs_tr"])) for k in old)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(markdown(rows, changed, len(old)), encoding="utf-8")
    print(json.dumps({"degisen_referans": changed,
                      "oneriler": {s: sum(r["durum"] == s for r in rows) for s in (VALID, PARTIAL, CHANGED, APPLIED)}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
