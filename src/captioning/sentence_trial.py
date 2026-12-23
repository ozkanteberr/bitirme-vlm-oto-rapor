"""Tek cümlelik istem seçimi: yalnızca CapERA TRAIN videoları, önceden yazılmış uzunluk kuralı.

Türkçe TRAIN referansı olmadığından hedef uzunluk = CapERA TRAIN İngilizce ortancası x (VRSBench TRAIN
çevirilerinde Türkçe/İngilizce kelime oranı). RSICD görüntüsü kullanılmaz; seçilen istem oraya aynen uygulanır.
Kural: tamamlanmamış, Markdown'lı veya birden çok cümleli yanıt üreten ya da ortancası hedeften %25'ten fazla
sapan istem elenir; kalanlardan hedefe en yakın olan (eşitlikte daha kısa olan) seçilir.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, resolve_media
from src.captioning.prompt_trial import MAX_LENGTH_GAP, describe, run_until_complete, words
from src.common.config import load_config
from src.common.io import read_jsonl


def sentences(text):
    return len([s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s])


def target_words(english, pairs):
    """pairs: (İngilizce, Türkçe) çeviri çiftleri."""
    ratio = sum(words(tr) for _, tr in pairs) / sum(words(en) for en, _ in pairs)
    return statistics.median(map(words, english)) * ratio, ratio


def choose(results):
    ok = [r for r in results if r["complete"] and not r["markdown"] and not r["multi_sentence"]
          and r["length_gap"] <= MAX_LENGTH_GAP]
    return min(ok, key=lambda r: (r["length_gap"], r["median_words"]))["prompt_id"] if ok else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--translations", type=Path, required=True, help="VRSBench TRAIN çevirileri (yalnızca uzunluk oranı)")
    ap.add_argument("--configs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    a = ap.parse_args(argv)
    paths = load_config(a.paths)
    capera = paths["datasets"]["capera"]
    source = {r["video_id"]: r["annotation"]["English_caption"]
              for r in json.loads(Path(capera["captions_train"]).read_text(encoding="utf-8"))["ERA_caption"]}
    target, ratio = target_words([t for texts in source.values() for t in texts],
                                 [(r["en"], r["tr"]) for r in read_jsonl(a.translations)])
    ids = sorted(random.Random(f"{a.seed}-cumle").sample(sorted(source), a.n))
    media, _ = resolve_media(ids, Path(capera["videos_zip"]), Path(paths["local_cache"]) / "captioning/capera",
                             split_components=capera["media_splits"]["train"])
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "media.jsonl"
    manifest.write_text("".join(json.dumps({"id": f"train/{i}", "dataset": "capera", "media_type": "video",
                                            "path": str(media[i])}, ensure_ascii=False) + "\n" for i in ids), encoding="utf-8")
    results = []
    for config in a.configs:
        prompt_id = load_config(config)["prompt_id"]
        out = a.out / prompt_id
        summary, failed = run_until_complete(["--manifest", str(manifest), "--config", str(config)], out, 3)
        texts = [r["text_tr"] for r in read_jsonl(out / "predictions.jsonl")]
        results.append({"prompt_id": prompt_id, "config": str(config), "complete": summary["complete"], "failed_first_pass": failed,
                        "multi_sentence": sum(sentences(t) > 1 for t in texts), **describe(texts, target)})
    report = {"n": a.n, "seed": a.seed, "target_words": target, "tr_en_ratio": ratio, "rule": __doc__.split("Kural: ")[1].strip(),
              "results": results, "selected": choose(results)}
    atomic_json(a.out / "istem_secimi.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["selected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
