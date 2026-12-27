"""Ayar aramasında seçilen modelin son ResNet bölümünü (layer4) de eğitir (ikinci aşama).

    python -m src.captioning.layer4_trial --data <eski deney>/data --search <Drive>/resnet_ayar_arama \
        --work /content/layer4 --out <Drive klasörü>

Kodlayıcı ve ayar `arama.json` içinden okunur. Her eğitim, aynı tohumla biten ilk aşamanın ağırlığından başlar.
RATES içindeki üç hız çifti üç tohumla denenir. Görüntüler her turda ResNet'ten geçer, ekran kartı gerekir.

Seçme kuralı (sonuçlardan önce yazıldı): ortalama doğrulama kaybı en düşük hız çifti alınır. İlk aşamaya göre
kazancı, ikisinin tohumlar arasındaki en büyük oynamasından fazlaysa layer4 aşaması kullanılır; değilse model
ilk aşamadaki hâliyle kalır. Test kümelerine bakılmaz.

Ağırlıklar yerel klasörde kalır; Drive'a her denemenin özeti ve seçilen hızın ağırlıkları yazılır. Aynı komut
yarıda kalan işi sürdürür.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from functools import partial
from pathlib import Path

import yaml

from src.captioning import train
from src.captioning.batch import atomic_json
from src.captioning.dataset import digest
from src.captioning.hyper_search import CONFIRM_SEEDS, mean
from src.common.config import load_config

# İlki bugünkü ayardır. Eski üç eğitimde en iyi tur hep ilk turdu (hızlı ezber); diğer ikisi tek hızı değiştirir.
RATES = {
    "bugunku": {"encoder_learning_rate": 0.000003, "decoder_learning_rate": 0.00003},
    "yavas_metin": {"encoder_learning_rate": 0.000003, "decoder_learning_rate": 0.00001},
    "hizli_resnet": {"encoder_learning_rate": 0.00001, "decoder_learning_rate": 0.00003},
}


def decide(frozen, tuned):
    """frozen: ilk aşamanın kayıpları; tuned: {hız adı: aynı tohumların kayıpları}."""
    best = min(tuned, key=lambda name: mean(tuned[name]))
    spread = max(max(values) - min(values) for values in (frozen, tuned[best]))
    gain = mean(frozen) - mean(tuned[best])
    return {"best_rate": best, "gain": gain, "largest_seed_spread": spread,
            "selected": "layer4" if gain > spread else "frozen"}


def load_search(folder):
    """Aramada seçilen kodlayıcı, ayar, ilk aşamanın kayıpları ve ağırlıkları."""
    search = json.loads((folder / "arama.json").read_text(encoding="utf-8"))
    encoder = search["encoder_decision"]["selected"]
    number = search["selected_settings"][encoder]
    frozen = search["confirmed"][encoder][str(number)]
    if len(frozen) != len(CONFIRM_SEEDS):
        raise ValueError("Aramadaki tohum sayısı beklenenden farklı")
    sources = {seed: folder / "secilen" / f"{encoder}_ayar{number:02d}_tohum{seed}" / "best.pt" for seed in CONFIRM_SEEDS}
    return encoder, number, load_config(folder / f"secilen_{encoder}.yaml"), frozen, sources


def keep_weights(a, name, trial, folder="secilen"):
    """Denemenin ağırlığını --out altına kopyalar; oturum kapandığı için yoksa yeniden eğitir."""
    if not (a.out / folder / name).exists():
        trial(need_weights=True)
        shutil.copytree(a.work / name, a.out / folder / name, ignore=shutil.ignore_patterns("last.pt"))


def run_trial(a, name, config, rates, seed, source, need_weights=False):
    """Denemeyi bir kez eğitir. need_weights: özet var ama oturum kapandığı için ağırlık silinmişse yeniden eğitir."""
    record, folder = a.out / "denemeler" / f"{name}.json", a.work / name
    source_sha = digest(source)
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["rates"] != rates or saved["source_checkpoint_sha256"] != source_sha:
            raise ValueError(f"{record}: kayıtlı hız veya başlangıç ağırlığı farklı; yeni --out seçin")
        if not need_weights or (folder / "training_summary.json").exists():
            return saved
    if folder.exists() and not (folder / "last.pt").exists():
        shutil.rmtree(folder)  # --work altında, ilk tur bitmeden kesilmiş kendi denememiz
    cfg = copy.deepcopy(config)
    cfg["fine_tune"].update(rates)
    path = a.work / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Deneme: {name} {rates}", flush=True)
    train.main(["--stage", "finetune", "--config", str(path), "--seed", str(seed), "--out", str(folder),
                "--train-manifest", str(a.data / "train.jsonl"), "--val-manifest", str(a.data / "validation.jsonl"),
                "--init-checkpoint", str(source)] + (["--resume"] if folder.exists() else []))
    summary = json.loads((folder / "training_summary.json").read_text(encoding="utf-8"))
    saved = {"seed": seed, "rates": rates, "source_checkpoint_sha256": source_sha,
             "validation_loss": summary["best_validation_loss"], "best_epoch": summary["best_epoch"],
             "completed_epochs": summary["completed_epochs"],
             "history": json.loads((folder / "history.json").read_text(encoding="utf-8"))}
    if not record.exists():  # karar ilk kayda dayanır; yeniden eğitim onu değiştirmez
        record.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(record, saved)
    return saved


def table(result):
    lines = [f"Model: {result['encoder']}, ayar {result['number']}", "",
             f"| Aşama | ResNet hızı | Metin hızı | {' | '.join(f'Tohum {s}' for s in result['seeds'])} | Ortalama | En iyi turlar |",
             "|---|---:|---:|" + "---:|" * (len(result["seeds"]) + 2)]
    rows = [("ilk aşama", None, result["frozen"], "–")]
    rows += [(name, RATES[name], values, ", ".join(map(str, result["best_epochs"][name])))
             for name, values in result["tuned"].items()]
    for name, rates, values, epochs in rows:
        speeds = [f"{rates[k]:g}" for k in ("encoder_learning_rate", "decoder_learning_rate")] if rates else ["–", "–"]
        lines.append(f"| {name} | {' | '.join(speeds + [f'{v:.4f}' for v in values] + [f'{mean(values):.4f}'])} | {epochs} |")
    d = result["decision"]
    lines += ["", f"En iyi hız: {d['best_rate']} (kazanç {d['gain']:.4f}, tohum oynaması {d['largest_seed_spread']:.4f})",
              f"Kurala göre seçilen: {d['selected']}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="train.jsonl ve validation.jsonl klasörü")
    ap.add_argument("--search", type=Path, required=True, help="Tamamlanmış hyper_search çıktısı")
    ap.add_argument("--work", type=Path, required=True, help="Yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    encoder, number, config, frozen, sources = load_search(a.search)

    def trial(rate, seed, **kwargs):
        return run_trial(a, f"{encoder}_{rate}_tohum{seed}", config, RATES[rate], seed, sources[seed], **kwargs)

    done = {rate: [] for rate in RATES}
    for seed in CONFIRM_SEEDS:  # önce bütün hızlar aynı tohumla biter; yarım kalan işte de yan yana sonuç olur
        for rate in RATES:
            done[rate].append(trial(rate, seed))
    tuned = {rate: [r["validation_loss"] for r in rows] for rate, rows in done.items()}
    result = {"encoder": encoder, "number": number, "seeds": list(CONFIRM_SEEDS), "frozen": frozen, "tuned": tuned,
              "best_epochs": {rate: [r["best_epoch"] for r in rows] for rate, rows in done.items()},
              "rates": RATES, "decision": decide(frozen, tuned),
              "note": "Eğitim verisinden ayrılan doğrulama kaybı; test puanı değildir."}
    atomic_json(a.out / "layer4.json", result)
    (a.out / "layer4.md").write_text(table(result), encoding="utf-8")
    best = result["decision"]["best_rate"]
    for seed in CONFIRM_SEEDS:
        keep_weights(a, f"{encoder}_{best}_tohum{seed}", partial(trial, best, seed))
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
