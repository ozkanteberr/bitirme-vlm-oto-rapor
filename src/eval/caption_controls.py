"""Betimleme puanlarının neyi ölçtüğünü gösteren iki denetim (API ve GPU gerektirmez).

    python -m src.eval.caption_controls --references vrs_eval_500.jsonl --out <klasör> \\
        --run "ResNet donmuş=<...>/predictions.jsonl" --run "Qwen3-VL-30B=<...>/predictions.jsonl"

1. Karıştırma: metinler yanlış görüntülerle eşleştirilip yeniden puanlanır. Puanın bu durumda kalan kısmı
   görüntüden değil, referansların ortak üslubundan (kalıp cümleler) gelir.
2. Ana nesne: referansta geçen nesne/yer türlerinin metinde anılıp anılmadığı (mikro kesinlik, duyarlılık, F1).
   Kural tabanlıdır; referansın atladığı doğru nesneler yanlış sayılır. İnsan incelemesinin yerini tutmaz.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from src.captioning.batch import atomic_json
from src.common.config import load_config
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


def object_scores(texts, references):
    tp = fp = fn = 0
    for text, refs in zip(texts, references):
        said, true = concepts(text), concepts(" ".join(refs))
        tp, fp, fn = tp + len(said & true), fp + len(said - true), fn + len(true - said)
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def controls(texts, references, cfg, seed=42):
    order = derangement(len(texts), seed)
    shuffled = [texts[i] for i in order]
    return {"n": len(texts), "real": score_captions(texts, references, cfg)["scores"],
            "shuffled": score_captions(shuffled, references, cfg)["scores"],
            "objects_real": object_scores(texts, references), "objects_shuffled": object_scores(shuffled, references)}


def markdown(results):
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
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="model=predictions.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    cfg = load_config(ROOT / "configs/evaluation.yaml")
    cfg["metrics"] = [m for m in cfg["metrics"] if m != "bertscore"]  # hızlı, indirme gerektirmez
    refs, results, inputs = indexed(a.references), {}, {str(a.references): digest(a.references)}
    ids = sorted(refs)
    for spec in a.run:
        name, _, path = spec.partition("=")
        pred = indexed(Path(path))
        if pred.keys() != refs.keys():
            raise ValueError(f"{name}: tahmin ve referans örnekleri aynı değil")
        inputs[path] = digest(Path(path))
        results[name] = controls([pred[i]["text_tr"] for i in ids], [refs[i]["refs_tr"] for i in ids], cfg, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / "denetimler.json", {"seed": a.seed, "input_sha256": inputs, "concepts": CONCEPTS, "results": results})
    text = markdown(results)
    (a.out / "denetimler.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
