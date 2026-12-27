"""İkinci aşamada ResNet'in ne kadarının eğitileceğini karşılaştırır.

    python -m src.captioning.blocks_trial --data <eski deney>/data --search <Drive>/resnet_ayar_arama \
        --layer4 <Drive>/resnet_layer4 --work /content/bolumler --out <Drive klasörü>

layer4_trial ile seçilen hız ve aynı üç başlangıç ağırlığı kullanılır; yalnızca açılan ResNet bölümü değişir:
    sabit          ResNet sabit kalır, yalnızca metin bölümü küçük hızla eğitilmeye devam eder
    layer4         layer4_trial sonucu (yeniden eğitilmez)
    layer3_layer4  son iki bölüm eğitilir

Kurallar (sonuçlardan önce yazıldı):
1. layer3_layer4, ortalama doğrulama kaybı layer4'ten düşükse ve fark ikisinin tohumlar arasındaki en büyük
   oynamasından fazlaysa seçilir; değilse layer4 kalır.
2. sabit yalnızca kazancın kaynağını gösterir, seçimi değiştirmez. layer4 ona göre aynı ölçüyle daha iyiyse
   ResNet'i eğitmenin katkısı gösterilmiştir; değilse katkı gösterilememiştir.
Test kümelerine bakılmaz. Aynı komut yarıda kalan işi sürdürür.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from src.captioning.batch import atomic_json
from src.captioning.hyper_search import mean
from src.captioning.layer4_trial import CONFIRM_SEEDS, keep_weights, load_search, run_trial

FIXED_WEIGHTS = "sabit_agirliklar"
BLOCKS = {"sabit": [], "layer3_layer4": ["layer3", "layer4"]}


def compare(old, new):
    """new'in old'a göre kazancı (kayıptaki düşüş) tohum oynamasını geçiyor mu?"""
    gain, spread = mean(old) - mean(new), max(max(v) - min(v) for v in (old, new))
    return {"gain": gain, "largest_seed_spread": spread, "better": gain > spread,
            "gain_per_seed": [x - y for x, y in zip(old, new, strict=True)]}


def decide(losses):
    deeper, encoder = compare(losses["layer4"], losses["layer3_layer4"]), compare(losses["sabit"], losses["layer4"])
    return {"selected": "layer3_layer4" if deeper["better"] else "layer4",
            "layer3_layer4_vs_layer4": deeper, "layer4_vs_sabit": encoder}


def table(result):
    lines = [f"Model: {result['encoder']}, ayar {result['number']}, hız: {result['rate']}", "",
             f"| İkinci aşamada eğitilen | {' | '.join(f'Tohum {s}' for s in result['seeds'])} | Ortalama | En iyi turlar |",
             "|---|" + "---:|" * (len(result["seeds"]) + 2)]
    names = {"ilk_asama": "(ikinci aşama yok)", "sabit": "yalnızca metin bölümü", "layer4": "metin + layer4",
             "layer3_layer4": "metin + layer3 + layer4"}
    for key, name in names.items():
        values, epochs = result["losses"][key], result["best_epochs"].get(key)
        lines.append(f"| {name} | {' | '.join(f'{v:.4f}' for v in [*values, mean(values)])} | "
                     f"{', '.join(map(str, epochs)) if epochs else '–'} |")
    lines.append("")
    d = result["decision"]
    for key, text in (("layer3_layer4_vs_layer4", "layer3 + layer4'ün layer4'e göre"),
                      ("layer4_vs_sabit", "layer4'ü eğitmenin sabit ResNet'e göre")):
        c = d[key]
        lines.append(f"{text} kazancı {c['gain']:.4f} (tohum oynaması {c['largest_seed_spread']:.4f}): "
                     f"{'gösterildi' if c['better'] else 'gösterilemedi'}; "
                     f"tohum tohum {', '.join(f'{g:.4f}' for g in c['gain_per_seed'])}")
    return "\n".join([*lines, f"Kurala göre seçilen: {d['selected']}"]) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="train.jsonl ve validation.jsonl klasörü")
    ap.add_argument("--search", type=Path, required=True, help="Tamamlanmış hyper_search çıktısı")
    ap.add_argument("--layer4", type=Path, required=True, help="Tamamlanmış layer4_trial çıktısı")
    ap.add_argument("--work", type=Path, required=True, help="Yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    encoder, number, config, frozen, sources = load_search(a.search)
    previous = json.loads((a.layer4 / "layer4.json").read_text(encoding="utf-8"))
    if (previous["encoder"], previous["number"], previous["seeds"], previous["frozen"]) != (
            encoder, number, list(CONFIRM_SEEDS), frozen):
        raise ValueError("layer4 sonucu bu aramaya ait değil")
    if previous["decision"]["selected"] != "layer4":
        raise ValueError("layer4 aşaması seçilmemiş; karşılaştırma için önce layer4_trial sonucu gerekir")
    rate = previous["decision"]["best_rate"]

    def trial(blocks, seed, **kwargs):
        settings = {**previous["rates"][rate], "trainable_blocks": BLOCKS[blocks]}
        return run_trial(a, f"{encoder}_{blocks}_tohum{seed}", config, settings, seed, sources[seed], **kwargs)

    done = {blocks: [] for blocks in BLOCKS}
    for seed in CONFIRM_SEEDS:
        for blocks in BLOCKS:
            done[blocks].append(trial(blocks, seed))
    losses = {"ilk_asama": frozen, "layer4": previous["tuned"][rate],
              **{k: [r["validation_loss"] for r in rows] for k, rows in done.items()}}
    result = {"encoder": encoder, "number": number, "seeds": list(CONFIRM_SEEDS), "rate": rate, "losses": losses,
              "best_epochs": {"layer4": previous["best_epochs"][rate],
                              **{k: [r["best_epoch"] for r in rows] for k, rows in done.items()}},
              "decision": decide(losses), "note": "Eğitim verisinden ayrılan doğrulama kaybı; test puanı değildir."}
    atomic_json(a.out / "bolumler.json", result)
    (a.out / "bolumler.md").write_text(table(result), encoding="utf-8")
    selected = result["decision"]["selected"]
    for seed in CONFIRM_SEEDS:
        if selected in BLOCKS:  # layer4 kalırsa ağırlıkları zaten --layer4 klasöründedir
            keep_weights(a, f"{encoder}_{selected}_tohum{seed}", partial(trial, selected, seed))
        # decode_trial sabit ResNet'i de cümle yazdırarak karşılaştırır.
        keep_weights(a, f"{encoder}_sabit_tohum{seed}", partial(trial, "sabit", seed), FIXED_WEIGHTS)
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
