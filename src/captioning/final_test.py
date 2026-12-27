"""Seçimi bitmiş ResNet-50 modellerini üç test kümesinde bir kez ölçer; eski ResNet-18 ve Qwen ile karşılaştırır.

    python -m src.captioning.final_test --outputs <Drive>/outputs --work /content/son_test --out <Drive klasörü>

Kümeler, eski modellerin kayıtlı metinleri ve yapılacak karşılaştırmalar configs/final_test.yaml içindedir.
Yeni modeller: VRSBench ve RSICD'de sabit ResNet-50 (ikinci aşama); CapERA'da kuralın seçtiği "sifirdan" ve ek
karşılaştırma olarak "goruntu" (ikisi de ikinci aşama). Her biri üç tohumla ölçülür.

Kurallar (test puanları görülmeden önce yazıldı):
1. Test puanı hiçbir seçimi değiştirmez. "goruntu" daha iyi çıksa da seçilen CapERA modeli "sifirdan" kalır.
2. Aday cümle sayısı doğrulama verisinde seçilendir ve bütün yeni modellerde aynıdır.
3. Asıl ölçü ana nesne F1'dir. Üç tohumun sayımları örnek başına toplanır; farkın %95 güven aralığı aynı örnekler
   birlikte yeniden örneklenerek bulunur. Aralık sıfırı içeriyorsa "ayırt edilemedi" yazılır.
4. Yeni modelde üç tohumun ortalaması ve tohumlar tek tek verilir; en iyi tohum seçilip yazılmaz.
5. Yarıda kesilen veya boş kalan yanıt boş metin sayılır.
6. Eski modellerin metinleri yeniden üretilmez; aynı referans, ölçü ve kodla yeniden puanlanır.

Üretilen metinler --out altında saklanır; aynı komut yarıda kalan işi sürdürür, biten metni yeniden üretmez.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.captioning.batch import atomic_json
from src.captioning.capera_trial import load_image_models
from src.captioning.dataset import ROOT, digest, prepare_subset, read_ids
from src.captioning.decode_trial import generate
from src.captioning.hyper_search import CONFIRM_SEEDS, mean
from src.common.config import load_config
from src.common.io import read_jsonl
from src.eval.caption_controls import derangement, f1_difference, object_counts, object_scores
from src.eval.captions import align, indexed, normalized, score_captions

VIDEO_MODELS = ("sifirdan", "goruntu")  # seçilen, ek karşılaştırma


def find_models(folders):
    """{model: {tohum: (ağırlık, özet)}} ve aday sayısı; kayıtlı kararlarla uyuşmazsa durur."""
    encoder, number, _, image_models, beams = load_image_models(folders)
    video = json.loads((folders.capera / "capera.json").read_text(encoding="utf-8"))
    if (video["encoder"], video["number"], video["seeds"], video["beams_from_vrsbench"]) != (
            encoder, number, list(CONFIRM_SEEDS), beams):
        raise ValueError("CapERA eğitimi bu seçimlere ait değil")
    if (video["decision"]["selected"], video["decision"]["stages"]["sifirdan"]) != ("sifirdan", "ikinci"):
        raise ValueError("CapERA kararı beklenenden farklı; test bu karar için yazıldı")
    found = {"goruntu_modeli": image_models}
    for start in VIDEO_MODELS:
        found[start] = {}
        for seed, loss in zip(CONFIRM_SEEDS, video["losses"][start]["ikinci"], strict=True):
            path = folders.capera / "egitimler" / f"{encoder}_{start}_ikinci_tohum{seed}" / "best.pt"
            summary = json.loads((path.parent / "training_summary.json").read_text(encoding="utf-8"))
            sha = digest(path)
            if (summary["best_checkpoint_sha256"], summary["best_validation_loss"]) != (sha, loss):
                raise ValueError(f"{path}: ağırlık kayıtlı sonuçla uyuşmuyor")
            found[start][seed] = (path, sha)
    return found, beams


def load_set(outputs, name, spec, subsets_dir):
    """Referanslar ve eski modellerin metinleri; eksik, fazla veya değişmiş dosyada durur."""
    path = outputs / spec["references"]
    if not digest(path).startswith(spec["references_sha256"]):
        raise ValueError(f"{path}: referans dosyası beklenen sürüm değil")
    ids_file = subsets_dir / f"{name}.txt"
    expected, references, saved = read_ids(ids_file), indexed(path), {}
    for model, file in spec["saved"].items():
        ids, saved[model], refs, _ = align(indexed(outputs / file), references, expected)
    known = [*spec["saved"], *spec["new"]]
    if any(model not in known for pair in spec["comparisons"] for model in pair):
        raise ValueError(f"{name}: karşılaştırmada tanımsız model")
    train = {normalized(row["tr"]) for row in read_jsonl(outputs / spec["train_translations"])}
    return {"ids": ids, "ids_sha256": digest(ids_file), "references": refs, "saved": saved, "train": train}


def bert_f1(texts, references, cfg):
    """Boş metnin BERTScore'u sıfır sayılır."""
    pairs = [(t, r) for t, r in zip(texts, references, strict=True) if t]
    if not pairs:
        return 0.0
    scores = score_captions(*map(list, zip(*pairs)), {**cfg, "metrics": ["bertscore"]})["scores"]
    return scores["BERTScore-F1"] * len(pairs) / len(texts)


def measure(texts, references, train, cfg):
    fast = {**cfg, "metrics": [m for m in cfg["metrics"] if m != "bertscore"]}
    shuffled = [texts[i] for i in derangement(len(texts), 42)]  # metinler yanlış görüntülerle eşleştirilir
    scores = score_captions(texts, references, fast)["scores"]
    return {"f1": object_scores(texts, references)["f1"], **{k: scores[k] for k in ("BLEU-4", "ROUGE-L", "CIDEr", "chrF")},
            "BERTScore-F1": bert_f1(texts, references, cfg), "f1_shuffled": object_scores(shuffled, references)["f1"],
            "CIDEr_shuffled": score_captions(shuffled, references, {**cfg, "metrics": ["cider"]})["scores"]["CIDEr"],
            "copied": sum(t in train for t in texts) / len(texts), "distinct": len(set(texts)),
            "words": mean([len(t.split()) for t in texts]), "empty": sum(not t for t in texts)}


def verdict(test):
    low, high = test["ci95"]
    return "daha yüksek" if low > 0 else "daha düşük" if high < 0 else "ayırt edilemedi"


def compare_set(data, runs, pairs, cfg, samples=10_000):
    """runs[model]: metin listeleri (eski modellerde bir, yenilerde tohum başına bir)."""
    references = data["references"]
    rows, counts = {}, {}
    for model, texts in runs.items():
        per_run = [measure(t, references, data["train"], cfg) for t in texts]
        rows[model] = {"runs": per_run, "mean": {k: mean([r[k] for r in per_run]) for k in per_run[0]}}
        counts[model] = sum(object_counts(t, references) for t in texts)
    tests = []
    for first, second in pairs:
        test = f1_difference(counts[first], counts[second], samples)
        tests.append({"first": first, "second": second, **test, "verdict": verdict(test)})
    return {"n": len(references), "models": rows, "f1_differences": tests}


def table(result):
    comma = lambda x, d: f"{x:.{d}f}".replace(".", ",")
    columns = (("f1", 3), ("BLEU-4", 2), ("ROUGE-L", 3), ("CIDEr", 3), ("chrF", 2), ("BERTScore-F1", 3))
    seeds = " / ".join(map(str, result["seeds"]))
    lines = [f"Yeni modeller {result['beams']} aday cümleyle; değerleri tohum {seeds} ortalamasıdır. Eski modeller tek "
             "eğitim ve tek adaydır."]
    for data in result["sets"].values():
        lines += ["", f"### {data['title']}", "",
                  "| Model | Ana nesne F1 | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | F1, tohum tohum |",
                  "|---|" + "---:|" * 6 + "---|"]
        for name, row in data["models"].items():
            each = " / ".join(comma(r["f1"], 3) for r in row["runs"]) if len(row["runs"]) > 1 else "–"
            lines.append(f"| {name} | " + " | ".join(comma(row["mean"][k], d) for k, d in columns) + f" | {each} |")
        lines += ["", "| Model | F1, yanlış görüntü | CIDEr, yanlış görüntü | Eğitim cümlesiyle aynı | Farklı metin | Sözcük | Boş |",
                  "|---|" + "---:|" * 6]
        for name, row in data["models"].items():
            m = row["mean"]
            lines.append(f"| {name} | {comma(m['f1_shuffled'], 3)} | {comma(m['CIDEr_shuffled'], 3)} | "
                         f"%{comma(100 * m['copied'], 1)} | {comma(m['distinct'], 0)} | {comma(m['words'], 1)} | "
                         f"{comma(m['empty'], 1)} |")
        lines += ["", "| Karşılaştırma | Ana nesne F1 farkı | %95 güven aralığı | Sonuç |", "|---|---:|---:|---|"]
        lines += [f"| {t['first']} − {t['second']} | {comma(t['difference'], 3)} | {comma(t['ci95'][0], 3)} / "
                  f"{comma(t['ci95'][1], 3)} | {t['verdict']} |" for t in data["f1_differences"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, required=True, help="Drive outputs klasörü")
    ap.add_argument("--work", type=Path, required=True, help="Yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/final_test.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--check", action="store_true", help="Yalnızca girdileri denetle; test metni üretme")
    a = ap.parse_args(argv)
    plan, paths = load_config(a.config), load_config(a.paths)
    evaluation = load_config(ROOT / "configs/evaluation.yaml")
    # Bütün girdiler, tek bir test metni üretilmeden önce denetlenir.
    models, beams = find_models(argparse.Namespace(**{k: a.outputs / v for k, v in plan["folders"].items()}))
    sets = {name: load_set(a.outputs, name, spec, ROOT / paths["subsets_dir"]) for name, spec in plan["sets"].items()}
    print(f"Girdiler doğrulandı: {len(models) * len(CONFIRM_SEEDS)} ağırlık, {beams} aday, "
          + ", ".join(f"{name} ({len(data['ids'])})" for name, data in sets.items()), flush=True)
    if a.check:
        return 0
    result = {"seeds": list(CONFIRM_SEEDS), "beams": beams, "plan": plan, "sets": {},
              "weights": {f"{m}_tohum{s}": sha for m, found in models.items() for s, (_, sha) in found.items()},
              "note": "Test puanı; hiçbir seçimi değiştirmez."}
    for name, spec in plan["sets"].items():
        data = sets[name]
        jobs = {(label, seed): f"{name}_{model}_tohum{seed}" for label, model in spec["new"].items() for seed in CONFIRM_SEEDS}
        manifest = a.work / f"{name}.jsonl"
        if any(not (a.out / "denemeler" / f"{job}.json").exists() for job in jobs.values()):
            print(f"Dosyalar hazırlanıyor: {name}", flush=True)
            rows, _ = prepare_subset(name, paths)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        runs = {label: [texts] for label, texts in data["saved"].items()}
        for (label, seed), job in jobs.items():
            found = generate(a, job, manifest, data["ids_sha256"], models[spec["new"][label]][seed], beams, "test_ids")
            if found.keys() != set(data["ids"]):
                raise ValueError(f"{job}: üretilen metinler test kümesiyle uyuşmuyor")
            runs.setdefault(label, []).append([normalized(found[i]) for i in data["ids"]])
        print(f"Puanlanıyor: {name}", flush=True)
        result["sets"][name] = {"title": spec["title"], **compare_set(data, runs, spec["comparisons"], evaluation)}
    atomic_json(a.out / "son_test.json", result)
    (a.out / "son_test.md").write_text(table(result), encoding="utf-8")
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
