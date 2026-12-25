"""ResNet-18 ile ResNet-50'yi aynı veri, parçalayıcı ve ayarlarla karşılaştırır (yalnızca ilk aşama).

    python -m src.captioning.encoder_trial --data <eski deney>/data --tokenizer-dir <eski deney>/tokenizer \
        --feature-cache /content/ozellik --out <yeni klasör>

Her kodlayıcı üç tohumla eğitilir; ResNet-18 de aynı koşullarda yeniden eğitilir. Yarıda kesilirse aynı komut
kaldığı yerden sürer. Test kümelerine bakılmaz.

Seçme kuralı (sonuçlardan önce yazıldı): ResNet-50, ortalama doğrulama kaybı daha düşükse VE fark, iki
kodlayıcının tohumlar arasındaki en büyük oynamasından fazlaysa seçilir. Aksi hâlde ResNet-18 kalır.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from src.captioning import train
from src.captioning.baseline import encoder_name
from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT
from src.common.config import load_config

CONFIGS = {"resnet18": ROOT / "configs/baseline.yaml", "resnet50": ROOT / "configs/baseline_resnet50.yaml"}


def check_configs(configs):
    """Kodlayıcı dışında bir ayar farklıysa sonuç kodlayıcıya bağlanamaz."""
    plain = []
    for name, path in configs.items():
        cfg = copy.deepcopy(load_config(path))
        if encoder_name(cfg) != name:
            raise ValueError(f"{path}: beklenen kodlayıcı {name}")
        cfg["model"].pop("encoder", None)
        plain.append(cfg)
    if any(cfg != plain[0] for cfg in plain):
        raise ValueError("Ayar dosyaları kodlayıcı dışında da farklı")


def decide(rows):
    losses = {name: [r["validation_loss"] for r in rows if r["encoder"] == name] for name in CONFIGS}
    mean = {name: sum(values) / len(values) for name, values in losses.items()}
    spread = max(max(values) - min(values) for values in losses.values())
    gain = mean["resnet18"] - mean["resnet50"]
    return {"mean_validation_loss": mean, "gain_resnet50": gain, "largest_seed_spread": spread,
            "selected": "resnet50" if gain > spread else "resnet18"}


def summarize(out, seeds):
    rows, shared = [], None
    for name in CONFIGS:
        for seed in seeds:
            folder = out / f"{name}_tohum{seed}"
            s = json.loads((folder / "training_summary.json").read_text(encoding="utf-8"))
            key = [s[k] for k in ("train_sha256", "val_sha256", "tokenizer_sha256")]
            if not s["complete"] or key != (shared or key):
                raise ValueError(f"{folder}: eğitim bitmemiş veya veri/parçalayıcı farklı")
            shared = key
            history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
            best = history[s["best_epoch"] - 1]
            rows.append({"encoder": name, "seed": seed, "best_epoch": s["best_epoch"],
                         "completed_epochs": s["completed_epochs"], "train_loss": best["train_loss"],
                         "validation_loss": s["best_validation_loss"]})
    return {"rows": rows, **decide(rows), "seeds": list(seeds),
            "note": "Eğitim verisinden ayrılan doğrulama kaybı; test puanı değildir."}


def table(result):
    lines = ["| Kodlayıcı | Tohum | En iyi tur | Biten tur | Eğitim kaybı | Doğrulama kaybı |", "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['encoder']} | {r['seed']} | {r['best_epoch']} | {r['completed_epochs']} | "
              f"{r['train_loss']:.3f} | {r['validation_loss']:.3f} |" for r in result["rows"]]
    lines += ["", *(f"Ortalama {name}: {value:.4f}" for name, value in result["mean_validation_loss"].items()),
              f"ResNet-50'nin kazancı: {result['gain_resnet50']:.4f}; tohumlar arası en büyük oynama: "
              f"{result['largest_seed_spread']:.4f}", f"Kurala göre seçilen: {result['selected']}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="train.jsonl ve validation.jsonl klasörü")
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--feature-cache", type=Path, required=True, help="Yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = ap.parse_args(argv)
    if len(set(a.seeds)) < 2:
        raise ValueError("Tohumlar arası oynamayı görmek için en az iki farklı tohum gerekir")
    check_configs(CONFIGS)
    for seed in a.seeds:  # önce iki kodlayıcı aynı tohumla biter; yarım kalan denemede de yan yana sonuç olur
        for name, config in CONFIGS.items():
            folder = a.out / f"{name}_tohum{seed}"
            if (folder / "training_summary.json").exists():
                continue
            if folder.exists() and not (folder / "last.pt").exists():
                # İlk tur bitmeden kesilmiş: yalnızca başlangıç kayıtları var. Başka dosya varsa rmdir hata verir.
                for leftover in ("experiment.json", "token_lengths.json", "tokenizer.model", "last.pt.partial"):
                    (folder / leftover).unlink(missing_ok=True)
                folder.rmdir()
            print(f"Eğitim: {name}, tohum {seed}", flush=True)
            args = ["--stage", "frozen", "--config", str(config), "--seed", str(seed), "--out", str(folder),
                    "--train-manifest", str(a.data / "train.jsonl"), "--val-manifest", str(a.data / "validation.jsonl"),
                    "--tokenizer-dir", str(a.tokenizer_dir), "--feature-cache", str(a.feature_cache)]
            train.main(args + (["--resume"] if (folder / "last.pt").exists() else []))
    result = summarize(a.out, a.seeds)
    atomic_json(a.out / "karsilastirma.json", result)
    (a.out / "karsilastirma.md").write_text(table(result), encoding="utf-8")
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
