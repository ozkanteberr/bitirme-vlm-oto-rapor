"""Betimleme puanlarının neyi ölçtüğünü gösteren denetimler (API ve GPU gerektirmez).

    python -m src.eval.caption_controls --references vrs_eval_500.jsonl --out <klasör> \\
        --run "ResNet donmuş=<...>/predictions.jsonl" --run "Qwen3-VL-30B=<...>/predictions.jsonl"

1. Karıştırma: metinler yanlış görüntülerle eşleştirilip yeniden puanlanır. Puanın bu durumda kalan kısmı
   görüntüden değil, referansların ortak üslubundan (kalıp cümleler) gelir.
2. Ana nesne: referansta geçen nesne/yer türlerinin metinde anılıp anılmadığı (mikro kesinlik, duyarlılık, F1).
   Kural tabanlıdır; referansın atladığı doğru nesneler yanlış sayılır. İnsan incelemesinin yerini tutmaz.
3. Birden çok model verilirse ana nesne F1 farklarının %95 güven aralığı: aynı örnekler iki model için birlikte
   yeniden örneklenir (eşleştirilmiş bootstrap). Aralık sıfırı içeriyorsa fark örneklem oynamasından ayırt edilemez.
4. --train-translations verilirse: metinlerin kaçı bir eğitim cümlesiyle harfi harfine aynı (ezber göstergesi).
   Karşılaştırma değeri olarak aynı oran referans cümleleri için de verilir. Örnek başına birden çok referans varsa
   ilk cümleler ayrıca sayılır: CapERA'da yalnızca ilk cümleyi insan yazmıştır, öteki dördü ondan otomatik türetilmiştir.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from itertools import combinations
from pathlib import Path

import numpy as np

from src.captioning.batch import atomic_json
from src.common.config import load_config
from src.common.io import read_jsonl
from src.common.text import tr_lower
from src.eval.captions import ROOT, digest, indexed, score_captions

# VRSBench'in nesne ve sahne türleri. Eş anlamlılar iki tarafa da aynı uygulanır; çok genel sözcükler
# (bina, yol, ağaç, alan) ayırt edici olmadığı için listede yoktur.
CONCEPTS = {
    "uçak": r"uçak|uçağ", "helikopter": r"helikopter", "havalimanı": r"hava ?alan|havaliman|\bapron|uçak pist",
    "gemi/tekne": r"\bgemi|\btekne|\byat(?:lar|ı|\b)", "liman": r"\bliman|iskele|rıhtım|marina|\bdok",
    "köprü": r"köprü", "üst geçit": r"üst ?geçi|viyadük", "döner kavşak": r"döner kavşa|dönel kavşa|göbekli kavşa",
    "depolama tankı": r"\btank|\bsilo", "tenis kortu": r"tenis", "basketbol sahası": r"basketbol",
    "beyzbol sahası": r"beyzbol|baseball|softbol", "futbol sahası": r"futbol", "atletizm pisti": r"atletizm|koşu pist",
    "golf sahası": r"\bgolf", "stadyum": r"stadyum|\bstat\b", "yüzme havuzu": r"yüzme havuz|\bhavuz",
    "tren istasyonu": r"\btren|demiryolu|demir yolu|\bray(?:lar|ı|\b)", "gişe": r"gişe", "baraj": r"baraj",
    "rüzgâr türbini": r"türbin", "baca": r"\bbaca", "otopark": r"otopark|park alan|park yer",
    "taşıt": r"taşıt|\baraç|\barac|otomobil|\baraba|kamyon|otobüs|minibüs",
}
PATTERNS = {name: re.compile(pattern) for name, pattern in CONCEPTS.items()}


def concepts(text):
    low = tr_lower(text)
    return {name for name, pattern in PATTERNS.items() if pattern.search(low)}


def derangement(n, seed):
    """Hiçbir metnin kendi görüntüsünde kalmadığı sabit bir eşleştirme."""
    if n < 2:
        raise ValueError("Karıştırma için en az iki örnek gerekir")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    target = [0] * n
    for a, b in zip(order, order[1:] + order[:1]):
        target[a] = b
    return target


def object_counts(texts, references):
    """Örnek başına (doğru, fazla, atlanan) nesne türü sayısı."""
    rows = []
    for text, refs in zip(texts, references):
        said, true = concepts(text), concepts(" ".join(refs))
        rows.append((len(said & true), len(said - true), len(true - said)))
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def f1_difference(first, second, samples=10_000, seed=42):
    """first − second mikro F1 farkı ve eşleştirilmiş bootstrap ile %95 aralığı (örnek başına sayımlardan)."""
    if len(first) != len(second) or not len(first):
        raise ValueError("İki modelin sayımları aynı örnekler için ve boş olmamalı")

    def f1(total):
        denominator = 2 * total[..., 0] + total[..., 1] + total[..., 2]
        return np.where(denominator > 0, 2 * total[..., 0] / np.maximum(denominator, 1), 0.0)

    rng, n = np.random.default_rng(seed), len(first)
    # Her satır, n örneğin yerine koyarak seçildiği bir çekilişte her örneğin kaç kez geldiğidir.
    weights = rng.multinomial(n, np.full(n, 1 / n), size=samples)
    low, high = np.percentile(f1(weights @ first) - f1(weights @ second), [2.5, 97.5])
    return {"difference": float(f1(first.sum(0)) - f1(second.sum(0))), "ci95": [float(low), float(high)],
            "samples": samples, "seed": seed}


def object_scores(texts, references):
    tp, fp, fn = map(int, object_counts(texts, references).sum(0))
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def controls(texts, references, cfg, seed=42):
    order = derangement(len(texts), seed)
    shuffled = [texts[i] for i in order]
    return {"n": len(texts), "real": score_captions(texts, references, cfg)["scores"],
            "shuffled": score_captions(shuffled, references, cfg)["scores"],
            "objects_real": object_scores(texts, references), "objects_shuffled": object_scores(shuffled, references)}


def markdown(results, differences=(), copied=None):
    comma = lambda x, d: f"{x:.{d}f}".replace(".", ",")
    lines = ["| Model | Ölçü | Doğru görüntü | Yanlış görüntü | Karıştırınca kalan |", "|---|---|---:|---:|---:|"]
    for name, r in results.items():
        rows = [(m, r["real"][m], r["shuffled"][m], d) for m, d in (("BLEU-4", 2), ("ROUGE-L", 3), ("CIDEr", 3), ("chrF", 2))]
        rows.append(("Ana nesne F1", r["objects_real"]["f1"], r["objects_shuffled"]["f1"], 3))
        lines += [f"| {name} | {m} | {comma(a, d)} | {comma(b, d)} | {'–' if not a else '%' + comma(100 * b / a, 0)} |"
                  for m, a, b, d in rows]
    lines += ["", "| Model | Ana nesne kesinlik | duyarlılık | F1 |", "|---|---:|---:|---:|"]
    lines += [f"| {n} | " + " | ".join(comma(r["objects_real"][k], 3) for k in ("precision", "recall", "f1")) + " |"
              for n, r in results.items()]
    if differences:
        lines += ["", "| Karşılaştırma | Ana nesne F1 farkı | %95 güven aralığı |", "|---|---:|---:|"]
        lines += [f"| {d['first']} − {d['second']} | {comma(d['difference'], 3)} | "
                  f"{comma(d['ci95'][0], 3)} – {comma(d['ci95'][1], 3)} |" for d in differences]
    if copied:
        lines += ["", "| Model | Eğitim cümlesiyle birebir aynı | Farklı metin |", "|---|---:|---:|"]
        lines += [f"| {n} | {c['copied']}/{c['n']} (%{comma(100 * c['copied'] / c['n'], 1)}) | {c['distinct']} |" for n, c in copied.items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="model=predictions.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=10_000, help="güven aralığı için yeniden örnekleme sayısı")
    ap.add_argument("--train-translations", type=Path, help="eğitim çevirileri (satır başına 'tr' alanı)")
    a = ap.parse_args(argv)
    cfg = load_config(ROOT / "configs/evaluation.yaml")
    cfg["metrics"] = [m for m in cfg["metrics"] if m != "bertscore"]  # hızlı, indirme gerektirmez
    refs, results, counts, inputs = indexed(a.references), {}, {}, {str(a.references): digest(a.references)}
    train, copied = None, {}
    if a.train_translations:
        train = {row["tr"].strip() for row in read_jsonl(a.train_translations)}
        inputs[str(a.train_translations)] = digest(a.train_translations)
    ids = sorted(refs)
    for spec in a.run:
        name, _, path = spec.partition("=")
        pred = indexed(Path(path))
        if pred.keys() != refs.keys():
            raise ValueError(f"{name}: tahmin ve referans örnekleri aynı değil")
        inputs[path] = digest(Path(path))
        texts, references = [pred[i]["text_tr"] for i in ids], [refs[i]["refs_tr"] for i in ids]
        results[name], counts[name] = controls(texts, references, cfg, a.seed), object_counts(texts, references)
        if train is not None:
            copied[name] = {"n": len(texts), "copied": sum(t.strip() in train for t in texts), "distinct": len(set(texts))}
    if train is not None:
        groups = {"Referans cümleleri": [t for row in refs.values() for t in row["refs_tr"]]}
        if any(len(row["refs_tr"]) > 1 for row in refs.values()):
            groups["Referans cümleleri (yalnızca ilk)"] = [row["refs_tr"][0] for row in refs.values()]
        for name, texts in groups.items():
            copied[name] = {"n": len(texts), "copied": sum(t.strip() in train for t in texts), "distinct": len(set(texts))}
    differences = [{"first": y, "second": x, **f1_difference(counts[y], counts[x], a.bootstrap, a.seed)}
                   for x, y in combinations(counts, 2)]
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / "denetimler.json", {"seed": a.seed, "input_sha256": inputs, "concepts": CONCEPTS, "results": results,
                                            "f1_differences": differences, "training_copies": copied})
    text = markdown(results, differences, copied)
    (a.out / "denetimler.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
