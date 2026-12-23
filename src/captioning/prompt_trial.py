"""Büyük model için istem seçimi: yalnızca kaynak TRAIN görüntüleriyle, önceden yazılmış kurala göre.

    python -m src.captioning.prompt_trial --data <baseline>/data/validation.jsonl --out <klasör> \\
        --configs configs/captioning.yaml configs/captioning_kisa_a.yaml configs/captioning_kisa_b.yaml

Kural: Markdown üreten, tamamlanamayan veya ortanca uzunluğu referans ortancasından %25'ten fazla sapan istem
elenir; kalanlardan BERTScore-F1'i en yüksek olan seçilir. Değerlendirme görüntüleri kullanılamaz.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from src.captioning import batch
from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, read_ids, resolve_media
from src.common.config import load_config
from src.common.io import read_jsonl

MAX_LENGTH_GAP = 0.25
MARKDOWN = re.compile(r"\*\*|^\s*(?:[-*•#]|\d+[.)])\s", re.M)


def words(text):
    return len(text.split())


def sample_rows(rows, n, seed):
    rows = list(rows)
    heldout = set(read_ids(ROOT / "data/subsets/vrs_eval_500.txt"))
    if any(r["source_split"] != "train" or r["dataset"] != "vrsbench" or r["id"] in heldout for r in rows):
        raise ValueError("İstem denemesi yalnızca VRSBench kaynak TRAIN görüntüleriyle yapılır")
    return sorted(random.Random(f"{seed}-istem").sample(rows, n), key=lambda r: r["id"])


def describe(texts, reference_median):
    lengths = [words(t) for t in texts]
    median = statistics.median(lengths) if lengths else 0
    return {"n": len(texts), "median_words": median, "max_words": max(lengths, default=0),
            "length_gap": abs(median - reference_median) / reference_median,
            "markdown": sum(bool(MARKDOWN.search(t)) for t in texts)}


def choose(results):
    eligible = [r for r in results if r["complete"] and not r["markdown"] and r["length_gap"] <= MAX_LENGTH_GAP]
    return max(eligible, key=lambda r: r["scores"]["BERTScore-F1"])["prompt_id"] if eligible else None


def run_until_complete(args, out: Path, attempts):
    """Kesilen yanıtlar yeniden istenir; tamamlanan örnekler yeniden ücretlendirilmez."""
    first = 0
    for k in range(attempts):
        batch.main(args + ["--out", str(out)] + (["--resume"] if out.exists() else []))
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        if k == 0:
            first = summary["failed"]
        if summary["complete"]:
            break
    return summary, first


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--configs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    a = ap.parse_args(argv)
    from src.eval.captions import score_captions
    paths, rows = load_config(a.paths), sample_rows(read_jsonl(a.data), a.n, a.seed)
    media, _ = resolve_media([r["id"] for r in rows], Path(paths["datasets"]["vrsbench"]["images_train_zip"]),
                             Path(paths["local_cache"]) / "captioning/vrsbench")
    refs = {r["id"]: r["refs_tr"] for r in rows}
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "media.jsonl"
    # Referans manifestte yer almaz: istemlere sızmaz.
    content = "".join(json.dumps({"id": r["id"], "dataset": "vrsbench", "media_type": "image",
                                  "path": str(media[r["id"]])}, ensure_ascii=False) + "\n" for r in rows)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != content:
        raise ValueError("Örneklem değişmiş; yeni --out kullanın")
    manifest.write_text(content, encoding="utf-8")
    reference_median = statistics.median(words(t) for texts in refs.values() for t in texts)
    results = []
    for config in a.configs:
        prompt_id = load_config(config)["prompt_id"]
        out = a.out / prompt_id
        summary, truncated = run_until_complete(["--manifest", str(manifest), "--config", str(config)], out, a.attempts)
        texts = {r["id"]: r["text_tr"] for r in read_jsonl(out / "predictions.jsonl")}
        ids = sorted(texts)
        scores = score_captions([texts[i] for i in ids], [refs[i] for i in ids], load_config(ROOT / "configs/evaluation.yaml"))["scores"]
        results.append({"prompt_id": prompt_id, "config": str(config), "complete": summary["complete"],
                        "failed_first_pass": truncated, **describe(list(texts.values()), reference_median), "scores": scores})
    report = {"n": a.n, "seed": a.seed, "source_split": "train", "reference_median_words": reference_median,
              "rule": __doc__.split("Kural: ")[1].strip(), "results": results, "selected": choose(results)}
    atomic_json(a.out / "istem_secimi.json", report)
    print(f"Referans ortancası: {reference_median} kelime")
    for r in results:
        print(f"{r['prompt_id']}: tamam={r['complete']} ilk_turda_kesilen={r['failed_first_pass']} ortanca={r['median_words']} "
              f"en_uzun={r['max_words']} markdown={r['markdown']} "
              + " ".join(f"{k}={r['scores'][k]:.3f}" for k in ("BLEU-4", "ROUGE-L", "CIDEr", "chrF", "BERTScore-F1")))
    print("SEÇİLEN:", report["selected"] or "yok; hiçbir istem kurala uymadı")
    return 0 if report["selected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
