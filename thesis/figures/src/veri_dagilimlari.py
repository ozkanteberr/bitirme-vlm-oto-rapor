"""Tez 1.3 şekilleri: CapERA test sınıf dağılımı ve betimleme uzunlukları.

DATA_ROOT altındaki betimleme dosyalarını okur; figures/data'ya yalnızca sayımları, figures/out'a PNG yazar.
Kullanım: DATA_ROOT=... python thesis/figures/src/veri_dagilimlari.py
"""
import collections
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

FIG = Path(__file__).resolve().parents[1]
REPO = FIG.parents[1]
ROOT = Path(os.environ["DATA_ROOT"])
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
(FIG / "out").mkdir(exist_ok=True)


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write_csv(name, header, rows):
    with open(FIG / "data" / name, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


# 1) CapERA test: sınıf başına video
videos = load("CapERA/CapERA_DATASET_test.json")["ERA_caption"]
names = yaml.safe_load((REPO / "configs/events.yaml").read_text(encoding="utf-8"))["classes"]
counts = collections.Counter(v["video_id"].rsplit("_", 1)[0] for v in videos).most_common()
write_csv("capera_test_sinif_dagilimi.csv", ["sinif", "sinif_tr", "video"], [(k, names[k]["tr"], n) for k, n in counts])
fig, ax = plt.subplots(figsize=(5.9, 5.0))
labels = [names[k]["tr"] for k, _ in counts]
bars = ax.barh(labels, [n for _, n in counts], color="#3B6EA5", height=0.7)
ax.bar_label(bars, padding=3, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Video sayısı")
ax.tick_params(axis="y", length=0)
fig.savefig(FIG / "out/capera_test_sinif_dagilimi.png", dpi=600, bbox_inches="tight")

# 2) Betimleme uzunluğu (İngilizce, boşlukla ayrılan sözcük)
vrs = [x["ground_truth"] for x in load("VRSBench/VRSBench_EVAL_Cap.json")]
cap = [s for v in videos for s in v["annotation"]["English_caption"]]
rs = [s["raw"] for x in load("RSICD/dataset_rsicd.json")["images"] if x["split"] == "test" for s in x["sentences"]]
fig, ax = plt.subplots(figsize=(5.9, 3.1))
rows = []
for name, texts, color, style in [("CapERA (test)", cap, "#C8642B", "--"), ("RSICD (test)", rs, "#4C8C4A", ":"),
                                  ("VRSBench (değerlendirme)", vrs, "#3B6EA5", "-")]:
    lens = [len(t.split()) for t in texts]
    width = 2
    bins = collections.Counter(n // width * width for n in lens)
    xs = range(0, 112, width)
    ys = [100 * bins[x] / len(lens) for x in xs]
    rows += [(name, x, round(y, 3)) for x, y in zip(xs, ys)]
    ax.plot([x + width / 2 for x in xs], ys, style, color=color, lw=1.8, label=name)
    print(name, len(lens), round(sum(lens) / len(lens), 1), sorted(lens)[len(lens) // 2], "100+:", sum(n >= 112 for n in lens))
write_csv("betimleme_uzunlugu.csv", ["veri_seti", "sozcuk_alt_sinir", "yuzde"], rows)
ax.set(xlabel="Betimlemedeki sözcük sayısı", ylabel="Betimlemelerin oranı (%)", xlim=(0, 112), ylim=(0, None))
ax.legend(frameon=False)
fig.savefig(FIG / "out/betimleme_uzunlugu.png", dpi=600, bbox_inches="tight")
