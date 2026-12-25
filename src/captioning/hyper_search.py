"""ResNet + Transformer için ayar araması (ilk aşama; ResNet sabit).

    python -m src.captioning.hyper_search --data <eski deney>/data --tokenizer-dir <eski deney>/tokenizer \
        --feature-cache /content/ozellik --work /content/arama --out <Drive klasörü>

1. Tarama: SPACE içinden rastgele seçilen aynı ayarlar iki kodlayıcıda da denenir (tohum 42). İlk deneme her
   zaman bugünkü ayardır.
2. Doğrulama: her kodlayıcının en düşük kayıplı üç ayarı ve bugünkü ayar, taramada kullanılmamış üç tohumla
   yeniden eğitilir. Böylece taramada şansla öne çıkan ayar elenir.
3. Seçim (kural sonuçlardan önce yazıldı): her kodlayıcıda yeni tohumların ortalama doğrulama kaybı en düşük ayar.
   İki kodlayıcı arasında encoder_trial.decide kuralı geçerlidir.

Test kümelerine bakılmaz. Ağırlıklar yerel klasörde kalır; Drive'a her denemenin özeti ve seçilen ayarın
ağırlıkları yazılır. Aynı komut yarıda kalan aramayı sürdürür.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import shutil
from pathlib import Path

import yaml

from src.captioning import train
from src.captioning.batch import atomic_json
from src.captioning.encoder_trial import CONFIGS, check_configs, decide
from src.common.config import load_config

# Aralıklar literatürdeki değerleri kapsar (README, "Literatürle karşılaştırma").
SPACE = {
    "learning_rate": [0.0001, 0.0003, 0.001],
    "dropout": [0.1, 0.3, 0.5],
    "num_layers": [2, 3, 4],
    "d_model": [256, 512],
    "batch_size": [16, 64],
    "label_smoothing": [0.0, 0.1],
    "schedule": ["constant", "warmup_linear"],
}
BASELINE = {"learning_rate": 0.0003, "dropout": 0.1, "num_layers": 3, "d_model": 256, "batch_size": 16,
            "label_smoothing": 0.0, "schedule": "constant"}
SEARCH_SEED, CONFIRM_SEEDS, TOP = 42, (43, 44, 45), 3
EPOCHS = 40  # üst sınır; düşük hız ve yüksek dropout 20 turda bitmeyebilir. Erken durdurma (4 tur) aynıdır.


def sample_trials(count):
    rng, trials = random.Random(SEARCH_SEED), [BASELINE]
    while len(trials) < count:
        trial = {name: rng.choice(values) for name, values in SPACE.items()}
        if trial not in trials:
            trials.append(trial)
    return trials


def trial_config(encoder, settings):
    cfg = copy.deepcopy(load_config(CONFIGS[encoder]))
    for name, value in settings.items():
        cfg["model" if name in ("dropout", "num_layers", "d_model") else "train"][name] = value
    cfg["model"]["dim_feedforward"] = 4 * settings["d_model"]
    cfg["train"]["epochs"] = EPOCHS
    return cfg


def run_trial(a, encoder, number, settings, seed, need_weights=False):
    """Denemeyi bir kez eğitir; özeti --out altında, ağırlıkları --work altında tutar.

    need_weights: özet var ama oturum kapandığı için ağırlık silinmişse yeniden eğitir."""
    name = f"{encoder}_ayar{number:02d}_tohum{seed}"
    record, folder = a.out / "denemeler" / f"{name}.json", a.work / name
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            raise ValueError(f"{record}: kayıtlı ayar farklı; yeni --out seçin")
        if not need_weights or (folder / "training_summary.json").exists():
            return saved
    if folder.exists() and not (folder / "last.pt").exists():
        shutil.rmtree(folder)  # --work altında, ilk tur bitmeden kesilmiş kendi denememiz
    config = a.work / f"{name}.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml.safe_dump(trial_config(encoder, settings), sort_keys=False), encoding="utf-8")
    print(f"Deneme: {name} {settings}", flush=True)
    train.main(["--stage", "frozen", "--config", str(config), "--seed", str(seed), "--out", str(folder),
                "--train-manifest", str(a.data / "train.jsonl"), "--val-manifest", str(a.data / "validation.jsonl"),
                "--tokenizer-dir", str(a.tokenizer_dir), "--feature-cache", str(a.feature_cache)]
               + (["--resume"] if folder.exists() else []))
    gc.collect()  # bellekteki özellikler (en çok 2 GB) sonraki denemeden önce bırakılsın
    summary = json.loads((folder / "training_summary.json").read_text(encoding="utf-8"))
    saved = {"encoder": encoder, "number": number, "seed": seed, "settings": settings,
             "validation_loss": summary["best_validation_loss"], "best_epoch": summary["best_epoch"],
             "completed_epochs": summary["completed_epochs"],
             "history": json.loads((folder / "history.json").read_text(encoding="utf-8"))}
    record.parent.mkdir(parents=True, exist_ok=True)
    if not record.exists():  # karar ilk kayda dayanır; yeniden eğitim onu değiştirmez
        atomic_json(record, saved)
    if seed == SEARCH_SEED:
        shutil.rmtree(folder)  # taramanın ağırlıkları kullanılmaz; yer açılır
    return saved


def finalists(scan):
    """En düşük kayıplı ayarlar ve bugünkü ayar (0)."""
    best = [r["number"] for r in sorted(scan, key=lambda r: r["validation_loss"])[:TOP]]
    return best + ([0] if 0 not in best else [])


def mean(values):
    return sum(values) / len(values)


def table(result):
    names = list(SPACE)
    lines = [f"| Kodlayıcı | No | {' | '.join(names)} | En iyi tur | Tarama kaybı | Üç yeni tohumun ortalaması |",
             "|---|---:|" + "---:|" * (len(names) + 3)]
    for r in sorted(result["scan"], key=lambda r: (r["encoder"], r["validation_loss"])):
        again = result["confirmed"][r["encoder"]].get(str(r["number"]))
        lines.append(f"| {r['encoder']} | {r['number']} | {' | '.join(str(r['settings'][n]) for n in names)} | "
                     f"{r['best_epoch']} | {r['validation_loss']:.4f} | {f'{mean(again):.4f}' if again else '–'} |")
    lines += [""] + [f"{e}: seçilen ayar {n}" for e, n in result["selected_settings"].items()]
    lines.append(f"Seçilen kodlayıcı: {result['encoder_decision']['selected']} "
                 f"(kazanç {result['encoder_decision']['gain_resnet50']:.4f}, tohum oynaması "
                 f"{result['encoder_decision']['largest_seed_spread']:.4f})")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("data", "tokenizer-dir", "feature-cache", "work", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=24, help="Kodlayıcı başına taranan ayar sayısı")
    a = ap.parse_args(argv)
    if a.trials <= TOP:
        raise ValueError(f"En az {TOP + 1} deneme gerekir")
    check_configs(CONFIGS)
    trials = sample_trials(a.trials)
    scan = [run_trial(a, encoder, number, settings, SEARCH_SEED)
            for number, settings in enumerate(trials) for encoder in CONFIGS]
    confirmed, selected, rows = {}, {}, []
    for encoder in CONFIGS:
        confirmed[encoder] = {
            str(number): [run_trial(a, encoder, number, trials[number], seed)["validation_loss"] for seed in CONFIRM_SEEDS]
            for number in finalists([r for r in scan if r["encoder"] == encoder])}
        selected[encoder] = int(min(confirmed[encoder], key=lambda n: mean(confirmed[encoder][n])))
        rows += [{"encoder": encoder, "validation_loss": v} for v in confirmed[encoder][str(selected[encoder])]]
    result = {"scan": scan, "confirmed": confirmed, "selected_settings": selected, "encoder_decision": decide(rows),
              "space": SPACE, "note": "Eğitim verisinden ayrılan doğrulama kaybı; test puanı değildir."}
    atomic_json(a.out / "arama.json", result)
    (a.out / "arama.md").write_text(table(result), encoding="utf-8")
    for encoder, number in selected.items():
        (a.out / f"secilen_{encoder}.yaml").write_text(
            yaml.safe_dump(trial_config(encoder, trials[number]), sort_keys=False), encoding="utf-8")
        for seed in CONFIRM_SEEDS:
            name = f"{encoder}_ayar{number:02d}_tohum{seed}"
            if not (a.out / "secilen" / name).exists():
                run_trial(a, encoder, number, trials[number], seed, need_weights=True)
                shutil.copytree(a.work / name, a.out / "secilen" / name, ignore=shutil.ignore_patterns("last.pt"))
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
