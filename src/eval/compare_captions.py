"""Birden çok modelin metrics.json dosyasını tek tabloda birleştirir (Ç1, Ç2, Ç5, Ç6, Ç7).

    python -m src.eval.compare_captions --run "ResNet donmuş@VRSBench=a/metrics.json" \\
        --run "Qwen3-VL-30B@VRSBench=b/metrics.json" --run "Qwen3-VL-30B@RSICD=c/metrics.json" --out tablo

Aynı veri kümesindeki (@ sonrası) koşular aynı referans dosyası, aynı örnekler ve aynı metrik ayarlarıyla
ölçülmüş olmalıdır; değilse tablo üretilmez. Farklı veri kümelerinin puanları yan yana yazılır.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

METRICS = (("BLEU-4", 2), ("ROUGE-L", 3), ("CIDEr", 3), ("chrF", 2), ("BERTScore-F1", 3))


def parse_run(text):
    label, sep, path = text.partition("=")
    model, at, subset = label.rpartition("@")
    if not sep or not at or not model.strip() or not subset.strip():
        raise ValueError(f"Beklenen biçim 'model@veri=metrics.json': {text}")
    return model.strip(), subset.strip(), Path(path)


def build(runs):
    rows, protocol, seen = [], {}, set()
    for model, subset, path in runs:
        if (model, subset) in seen:
            raise ValueError(f"Aynı koşu iki kez verildi: {model}@{subset}")
        seen.add((model, subset))
        data = json.loads(path.read_text(encoding="utf-8"))
        # src.eval.captions sırası: tahminler, referanslar, kimlik listesi
        _, (ref_path, ref_sha), _ = data["input_sha256"].items()
        current = {"references_sha256": ref_sha, "ids": sorted(data["ids"]), "config": data["config"]}
        if subset not in protocol:
            protocol[subset] = {**current, "references": ref_path, "n": len(data["ids"]),
                                "complete": data["coverage"]["complete"]}
        for key, value in current.items():
            if protocol[subset][key] != value:
                names = {"references_sha256": "referans dosyası", "ids": "örnekler", "config": "metrik ayarları"}
                raise ValueError(f"{model}@{subset}: {names[key]} diğer koşularla aynı değil; karşılaştırılamaz")
        rows.append({"model": model, "veri": subset, "n": len(data["ids"]),
                     **{name: data["scores"].get(name) for name, _ in METRICS}})
    return rows, protocol


def markdown(rows, protocol):
    def cell(value, digits):
        return "–" if value is None else f"{value:.{digits}f}".replace(".", ",")
    lines = ["| Model | Veri | n | " + " | ".join(name for name, _ in METRICS) + " |",
             "|---|---|---:|" + "---:|" * len(METRICS)]
    for row in rows:
        lines.append(f"| {row['model']} | {row['veri']} | {row['n']} | "
                     + " | ".join(cell(row[name], digits) for name, digits in METRICS) + " |")
    lines += ["", "BLEU-4 ve chrF 0–100, diğerleri ham ölçektedir."]
    for subset, info in protocol.items():
        lines.append(f"{subset} referansı: `{Path(info['references']).name}` (SHA-256 `{info['references_sha256'][:12]}`)"
                     + ("" if info["complete"] else " — **kısmi ölçüm, tez sonucu değildir**") + ".")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="model@veri=metrics.json (tekrarlanabilir)")
    ap.add_argument("--out", type=Path, required=True, help="tablo.md ve tablo.csv'nin yazılacağı klasör")
    a = ap.parse_args(argv)
    rows, protocol = build([parse_run(text) for text in a.run])
    a.out.mkdir(parents=True, exist_ok=True)
    text = markdown(rows, protocol)
    (a.out / "tablo.md").write_text(text, encoding="utf-8")
    with (a.out / "tablo.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
