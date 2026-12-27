"""Seçilen ResNet-50 ayarıyla CapERA video modelini eğitir; başlangıç ağırlığını ve aşamayı seçer.

    python -m src.captioning.capera_trial --data <CapERA verisi> --search <Drive>/resnet_ayar_arama \
        --blocks <Drive>/resnet_bolumler --decode <Drive>/resnet_cumle --feature-cache /content/ozellik \
        --work /content/capera --out <Drive klasörü>

İki başlangıç, üç tohumla ve iki aşamayla karşılaştırılır (12 eğitim):
    sifirdan   metin bölümü rastgele başlar
    goruntu    decode_trial'da seçilen VRSBench modelinin (sabit ResNet-50) aynı tohumlu ağırlığından başlar
İkisinde de ResNet ImageNet ağırlığıyla sabittir ve parçalayıcı VRSBench'inkidir; yalnızca metin bölümünün
başlangıcı farklıdır. Ayarlar VRSBench aramasından gelir, videoda yeniden aranmaz. İkinci aşama ilk aşamanın en iyi
ağırlığından küçük hızla sürer.

Kurallar (sonuçlardan önce yazıldı). Ölçü, CapERA eğitim videolarından ayrılan doğrulama kaybıdır. "Daha iyi",
ortalama kazancın iki tarafın tohumlar arasındaki en büyük oynamasından fazla olmasıdır:
1. Aşama, her başlangıç için ayrı: ikinci aşama ilk aşamadan daha iyiyse alınır, değilse ilk aşama kalır.
2. Başlangıç, her biri kendi aşamasıyla: goruntu daha iyiyse seçilir, değilse daha sade olan sifirdan seçilir.
Test kümelerine bakılmaz.

Biten her eğitimin ağırlığı --out altına yazılır; aynı komut yarıda kalan işi sürdürür.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import shutil
from pathlib import Path

import yaml

from src.captioning import train
from src.captioning.batch import atomic_json
from src.captioning.blocks_trial import FIXED_WEIGHTS, compare
from src.captioning.dataset import digest, read_manifest
from src.captioning.hyper_search import CONFIRM_SEEDS, mean
from src.captioning.layer4_trial import RATES, load_search

STARTS = {"sifirdan": "--tokenizer-checkpoint", "goruntu": "--warm-start"}
STAGES = {"ilk": "frozen", "ikinci": "finetune"}


def load_image_models(a):
    """Seçilen görüntü modelinin ayarı ve üç tohumun ağırlıkları; kayıtlı kararlarla uyuşmazsa durur."""
    encoder, number, config, _, _ = load_search(a.search)
    blocks = json.loads((a.blocks / "bolumler.json").read_text(encoding="utf-8"))
    decision = json.loads((a.decode / "cumle.json").read_text(encoding="utf-8"))["decision"]
    if (blocks["encoder"], blocks["number"], blocks["seeds"]) != (encoder, number, list(CONFIRM_SEEDS)):
        raise ValueError("Bölüm karşılaştırması bu aramaya ait değil")
    if decision["selected"] != "sabit":
        raise ValueError("Seçilen görüntü modeli sabit ResNet değil; bu deneme onun için yazıldı")
    config["fine_tune"].update({**RATES[blocks["rate"]], "trainable_blocks": []})
    donors = {}
    for seed, loss in zip(CONFIRM_SEEDS, blocks["losses"]["sabit"], strict=True):
        path = a.blocks / FIXED_WEIGHTS / f"{encoder}_sabit_tohum{seed}" / "best.pt"
        summary = json.loads((path.parent / "training_summary.json").read_text(encoding="utf-8"))
        sha = digest(path)
        if (summary["best_checkpoint_sha256"], summary["best_validation_loss"]) != (sha, loss):
            raise ValueError(f"{path}: ağırlık kayıtlı sonuçla uyuşmuyor")
        donors[seed] = (path, sha)
    return encoder, number, config, donors, decision["beams"]["sabit"]


def run_stage(a, name, config, stage, seed, source):
    """Bir eğitimi bitirip --out altına kopyalar. source: (ağırlık seçeneği, dosya, özet)."""
    option, path, sha = source
    saved, folder = a.out / "egitimler" / name, a.work / name
    expected = train.stage_config(config, STAGES[stage])
    expected["seed"] = seed
    if not saved.exists():
        if folder.exists() and not (folder / "last.pt").exists():
            shutil.rmtree(folder)  # --work altında, ilk tur bitmeden kesilmiş kendi denememiz
        settings = a.work / f"{name}.yaml"
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(f"Eğitim: {name}", flush=True)
        train.main(["--stage", STAGES[stage], "--config", str(settings), "--seed", str(seed), "--out", str(folder),
                    "--train-manifest", str(a.data / "train.jsonl"), "--val-manifest", str(a.data / "validation.jsonl"),
                    "--feature-cache", str(a.feature_cache), option, str(path)]
                   + (["--resume"] if folder.exists() else []))
        gc.collect()  # önceki eğitimin bellekteki video özellikleri (yaklaşık 4,7 GB) bırakılır
        partial = saved.with_name(f"{name}.partial")  # kopya yarıda kesilirse eğitim bitmiş sayılmaz
        shutil.copytree(folder, partial, ignore=shutil.ignore_patterns("last.pt"), dirs_exist_ok=True)
        partial.rename(saved)
    experiment = json.loads((saved / "experiment.json").read_text(encoding="utf-8"))
    summary = json.loads((saved / "training_summary.json").read_text(encoding="utf-8"))
    used = experiment["source_checkpoint_sha256"] if stage == "ikinci" else experiment["transfer"]["checkpoint_sha256"]
    if (experiment["config"], used, summary["train_sha256"], summary["val_sha256"]) != (
            expected, sha, digest(a.data / "train.jsonl"), digest(a.data / "validation.jsonl")):
        raise ValueError(f"{saved}: kayıtlı ayar, veri veya başlangıç ağırlığı farklı; yeni --out seçin")
    return saved / "best.pt", summary


def decide(losses):
    """losses[başlangıç][aşama]: aynı tohumların doğrulama kayıpları."""
    stage_tests = {start: compare(runs["ilk"], runs["ikinci"]) for start, runs in losses.items()}
    stages = {start: "ikinci" if test["better"] else "ilk" for start, test in stage_tests.items()}
    test = compare(*(losses[start][stages[start]] for start in ("sifirdan", "goruntu")))
    return {"stages": stages, "ikinci_vs_ilk": stage_tests, "goruntu_vs_sifirdan": test,
            "selected": "goruntu" if test["better"] else "sifirdan"}


def table(result):
    names = {"sifirdan": "sıfırdan", "goruntu": "VRSBench ağırlığından"}
    lines = [f"Model: {result['encoder']}, ayar {result['number']}, {result['n_train']} eğitim ve "
             f"{result['n_validation']} doğrulama videosu", "",
             f"| Başlangıç | Aşama | {' | '.join(f'Tohum {s}' for s in result['seeds'])} | Ortalama | En iyi turlar |",
             "|---|---|" + "---:|" * (len(result["seeds"]) + 2)]
    for start in STARTS:
        for stage in STAGES:
            values = result["losses"][start][stage]
            lines.append(f"| {names[start]} | {stage} | {' | '.join(f'{v:.4f}' for v in [*values, mean(values)])} | "
                         f"{', '.join(map(str, result['best_epochs'][start][stage]))} |")
    d = result["decision"]
    lines.append("")
    tests = [(f"{names[start]}: ikinci aşamanın ilk aşamaya göre", test) for start, test in d["ikinci_vs_ilk"].items()]
    tests.append((f"{names['goruntu']} ({d['stages']['goruntu']} aşama) başlamanın sıfırdan "
                  f"({d['stages']['sifirdan']} aşama) başlamaya göre", d["goruntu_vs_sifirdan"]))
    for text, c in tests:
        lines.append(f"{text} kazancı {c['gain']:.4f} (tohum oynaması {c['largest_seed_spread']:.4f}): "
                     f"{'gösterildi' if c['better'] else 'gösterilemedi'}; "
                     f"tohum tohum {', '.join(f'{g:.4f}' for g in c['gain_per_seed'])}")
    lines.append(f"Kurala göre seçilen: {names[d['selected']]}, {d['stages'][d['selected']]} aşama")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, text in (("data", "CapERA train.jsonl ve validation.jsonl klasörü"),
                       ("search", "Tamamlanmış hyper_search çıktısı"), ("blocks", "Tamamlanmış blocks_trial çıktısı"),
                       ("decode", "Tamamlanmış decode_trial çıktısı"),
                       ("feature-cache", "Yerel disk; video özellikleri yaklaşık 4,7 GB"),
                       ("work", "Yerel disk (Colab'da /content altında)"), ("out", "Drive klasörü")):
        ap.add_argument(f"--{name}", type=Path, required=True, help=text)
    a = ap.parse_args(argv)
    rows = {name: read_manifest(a.data / f"{name}.jsonl") for name in ("train", "validation")}
    if {row["dataset"] for split in rows.values() for row in split} != {"capera"}:
        raise ValueError("--data yalnızca CapERA videoları içermeli")
    train.check_splits(rows["train"], rows["validation"])  # test videosu karışmışsa durur
    encoder, number, config, donors, beams = load_image_models(a)
    done = {start: {stage: [] for stage in STAGES} for start in STARTS}
    for seed in CONFIRM_SEEDS:  # yarım kalan işte de iki başlangıç yan yana görülür
        for start, option in STARTS.items():
            source = (option, *donors[seed])
            for stage in STAGES:
                best, summary = run_stage(a, f"{encoder}_{start}_{stage}_tohum{seed}", copy.deepcopy(config), stage,
                                          seed, source)
                done[start][stage].append(summary)
                source = ("--init-checkpoint", best, summary["best_checkpoint_sha256"])
    if len({s["tokenizer_sha256"] for runs in done.values() for rows_ in runs.values() for s in rows_}) != 1:
        raise ValueError("Parçalayıcılar farklı; doğrulama kayıpları karşılaştırılamaz")
    pick = lambda key: {start: {stage: [s[key] for s in found] for stage, found in runs.items()}
                        for start, runs in done.items()}
    losses = pick("best_validation_loss")
    result = {"encoder": encoder, "number": number, "seeds": list(CONFIRM_SEEDS), "beams_from_vrsbench": beams,
              "n_train": len(rows["train"]), "n_validation": len(rows["validation"]), "losses": losses,
              "best_epochs": pick("best_epoch"), "decision": decide(losses),
              "note": "CapERA eğitim videolarından ayrılan doğrulama kaybı; test puanı değildir."}
    atomic_json(a.out / "capera.json", result)
    (a.out / "capera.md").write_text(table(result), encoding="utf-8")
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
