"""İki modele doğrulama görüntüleri için cümle yazdırır; aday cümle sayısını ve modeli seçer.

    python -m src.captioning.decode_trial --data <eski deney>/data --layer4 <Drive>/resnet_layer4 \
        --blocks <Drive>/resnet_bolumler --work /content/cumle --out <Drive klasörü>

Modeller: sabit (ikinci aşamada yalnızca metin bölümü eğitildi) ve layer4 (son ResNet bölümü de eğitildi).
Her biri üç tohumla, 1, 3 ve 5 aday cümleyle 500 doğrulama görüntüsünü anlatır (18 deneme).

Kurallar (sonuçlardan önce yazıldı). Ölçü ana nesne F1'dir; üç tohumun sayımları görüntü başına toplanır, fark
için %95 güven aralığı aynı görüntüler birlikte yeniden örneklenerek bulunur:
1. Aday sayısı, her model için ayrı: 3 veya 5 aday, tek adaya göre farkının güven aralığı tümüyle sıfırın
   üstündeyse geçerlidir. Geçerliler içinde F1'i en yüksek olan alınır; geçerli yoksa tek aday kalır.
2. Model, her biri kendi aday sayısıyla: layer4 − sabit farkının güven aralığı tümüyle sıfırın üstündeyse layer4
   seçilir. Değilse sabit seçilir; çünkü daha sadedir ve doğrulama kaybı üç tohumda da daha düşüktür.
3. Yarıda kesilen veya boş kalan yanıt boş metin sayılır; o görüntüdeki nesneler atlanmış olur.
BLEU, CIDEr, chrF ve ROUGE-L yalnızca bilgi içindir, seçimi değiştirmez. Test kümelerine bakılmaz.

Biten denemeler atlanır; aynı komut yarıda kalan işi sürdürür.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.captioning import infer_baseline
from src.captioning.batch import atomic_json
from src.captioning.blocks_trial import FIXED_WEIGHTS
from src.captioning.dataset import ROOT, digest, read_manifest
from src.captioning.hyper_search import CONFIRM_SEEDS, mean
from src.captioning.train import check_splits
from src.common.config import load_config
from src.common.io import read_jsonl
from src.eval.caption_controls import f1_difference, object_counts, object_scores
from src.eval.captions import score_captions

MODELS, BEAMS = ("sabit", "layer4"), (1, 3, 5)


def find_weights(a, validation_sha):
    """Ağırlıkların kayıtlı sonuçlara ve bu doğrulama kümesine ait olduğunu denetler."""
    blocks = json.loads((a.blocks / "bolumler.json").read_text(encoding="utf-8"))
    if blocks["seeds"] != list(CONFIRM_SEEDS):
        raise ValueError("Tohumlar beklenenden farklı")
    folders = {"sabit": a.blocks / FIXED_WEIGHTS / f"{blocks['encoder']}_sabit_tohum",
               "layer4": a.layer4 / "secilen" / f"{blocks['encoder']}_{blocks['rate']}_tohum"}
    found = {}
    for model, prefix in folders.items():
        for seed, loss in zip(CONFIRM_SEEDS, blocks["losses"][model], strict=True):
            path = Path(f"{prefix}{seed}") / "best.pt"
            summary = json.loads((path.parent / "training_summary.json").read_text(encoding="utf-8"))
            sha = digest(path)
            if (summary["best_checkpoint_sha256"], summary["best_validation_loss"], summary["val_sha256"]) != (
                    sha, loss, validation_sha):
                raise ValueError(f"{path}: ağırlık kayıtlı sonuçla veya doğrulama kümesiyle uyuşmuyor")
            found[model, seed] = (path, sha)
    return found


def generate(a, name, manifest, validation_sha, weights, beams):
    """Bir modelin bütün cümlelerini üretir: {görüntü kimliği: metin}; kesilen veya boş yanıt boş metindir."""
    path, sha = weights
    identity = {"checkpoint_sha256": sha, "validation_sha256": validation_sha, "beams": beams}
    record = a.out / "denemeler" / f"{name}.json"
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError(f"{record}: kayıtlı ağırlık, veri veya aday sayısı farklı; yeni --out seçin")
        return saved["texts"]
    folder = a.work / name
    if folder.exists() and not (folder / "experiment.json").exists():
        shutil.rmtree(folder)  # --work altında, başlarken kesilmiş kendi denememiz
    print(f"Deneme: {name}", flush=True)
    infer_baseline.main(["--manifest", str(manifest), "--checkpoint", str(path), "--beams", str(beams),
                         "--out", str(folder)] + (["--resume"] if folder.exists() else []))
    failures = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["failures"]
    other = [f for f in failures if f["error"] != "ValueError"]  # ValueError: kesilen veya boş yanıt
    if other:
        raise RuntimeError(f"{name}: {len(other)} görüntü işlenemedi, ör. {other[0]}")
    texts = {row["id"]: row["text_tr"] for row in read_jsonl(folder / "predictions.jsonl")}
    texts.update({f["id"]: "" for f in failures})
    record.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(record, {"identity": identity, "texts": texts})
    return texts


def decide(counts, samples=10_000):
    """counts[model][aday]: görüntü başına (doğru, fazla, atlanan) nesne sayıları, üç tohumun toplamı."""
    def f1(rows):
        tp, fp, fn = rows.sum(0)
        return float(2 * tp / max(1, 2 * tp + fp + fn))

    beams, beam_tests = {}, {}
    for model, runs in counts.items():
        beam_tests[model] = {n: f1_difference(runs[n], runs[1], samples) for n in runs if n != 1}
        valid = [n for n, test in beam_tests[model].items() if test["ci95"][0] > 0]
        beams[model] = max(valid, key=lambda n: f1(runs[n])) if valid else 1
    test = f1_difference(counts["layer4"][beams["layer4"]], counts["sabit"][beams["sabit"]], samples)
    return {"beams": beams, "beam_vs_single": beam_tests, "layer4_vs_sabit": test,
            "selected": "layer4" if test["ci95"][0] > 0 else "sabit"}


def table(result):
    seeds, d = result["seeds"], result["decision"]
    lines = [f"| Model | Aday | {' | '.join(f'F1, tohum {s}' for s in seeds)} | F1 ortalama | BLEU-4 | CIDEr | chrF | ROUGE-L "
             "| Sözcük | Farklı metin | Kesilen |", "|---|" + "---:|" * (len(seeds) + 9)]
    for row in result["rows"]:
        lines.append(f"| {row['model']} | {row['beams']} | " + " | ".join(f"{v:.3f}" for v in [*row["f1"], mean(row["f1"])])
                     + f" | {row['BLEU-4']:.2f} | {row['CIDEr']:.3f} | {row['chrF']:.2f} | {row['ROUGE-L']:.3f}"
                     f" | {row['words']:.1f} | {row['distinct']:.0f} | {row['cut']:.1f} |")
    lines += ["", "| Karşılaştırma | Ana nesne F1 farkı | %95 güven aralığı |", "|---|---:|---:|"]
    tests = [(f"{m}: {n} aday − 1 aday", t) for m, runs in d["beam_vs_single"].items() for n, t in runs.items()]
    tests.append((f"layer4 ({d['beams']['layer4']} aday) − sabit ({d['beams']['sabit']} aday)", d["layer4_vs_sabit"]))
    lines += [f"| {name} | {t['difference']:.3f} | {t['ci95'][0]:.3f} / {t['ci95'][1]:.3f} |" for name, t in tests]
    return "\n".join([*lines, "", f"Kurala göre seçilen: {d['selected']}, {d['beams'][d['selected']]} aday"]) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="train.jsonl ve validation.jsonl klasörü")
    ap.add_argument("--layer4", type=Path, required=True, help="Tamamlanmış layer4_trial çıktısı")
    ap.add_argument("--blocks", type=Path, required=True, help="Tamamlanmış blocks_trial çıktısı")
    ap.add_argument("--work", type=Path, required=True, help="Yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    validation = a.data / "validation.jsonl"
    rows, validation_sha = read_manifest(validation), digest(validation)
    check_splits(read_manifest(a.data / "train.jsonl"), rows)  # test örneği karışmışsa durur
    weights = find_weights(a, validation_sha)
    a.work.mkdir(parents=True, exist_ok=True)
    manifest = a.work / "goruntuler.jsonl"  # referanslar üretime verilmez
    manifest.write_text("".join(json.dumps({k: r[k] for k in ("id", "dataset", "media_type", "path")}, ensure_ascii=False) + "\n"
                                for r in rows), encoding="utf-8")
    references = [r["refs_tr"] for r in rows]
    cfg = load_config(ROOT / "configs/evaluation.yaml")
    cfg["metrics"] = [m for m in cfg["metrics"] if m != "bertscore"]  # indirme gerektirmez
    texts = {}
    for seed in CONFIRM_SEEDS:  # yarım kalan işte de bütün seçenekler yan yana görülür
        for model in MODELS:
            for beams in BEAMS:
                found = generate(a, f"{model}_tohum{seed}_aday{beams}", manifest, validation_sha, weights[model, seed], beams)
                texts[model, beams, seed] = [found[r["id"]] for r in rows]
    counts, table_rows = {m: {} for m in MODELS}, []
    for model in MODELS:
        for beams in BEAMS:
            runs = [texts[model, beams, seed] for seed in CONFIRM_SEEDS]
            counts[model][beams] = sum(object_counts(run, references) for run in runs)
            scores = [score_captions(run, references, cfg)["scores"] for run in runs]
            table_rows.append({"model": model, "beams": beams, "f1": [object_scores(run, references)["f1"] for run in runs],
                               **{k: mean([s[k] for s in scores]) for k in ("BLEU-4", "CIDEr", "chrF", "ROUGE-L")},
                               "words": mean([mean([len(t.split()) for t in run]) for run in runs]),
                               "distinct": mean([len(set(run)) for run in runs]),
                               "cut": mean([sum(not t for t in run) for run in runs])})
    result = {"seeds": list(CONFIRM_SEEDS), "n_images": len(rows), "rows": table_rows, "decision": decide(counts),
              "note": "Eğitim verisinden ayrılan doğrulama görüntüleri; test puanı değildir."}
    atomic_json(a.out / "cumle.json", result)
    (a.out / "cumle.md").write_text(table(result), encoding="utf-8")
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
