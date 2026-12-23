"""Şekil: ayarlı olay sınıflandırıcısının sınıf başına F1 değerleri (CapERA test, 1.391 video).

Kullanım: python thesis/figures/src/olay_sinif_f1_ayarli.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

FIG = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
names = yaml.safe_load((FIG.parents[1] / "configs/events.yaml").read_text(encoding="utf-8"))["classes"]
m = json.loads((FIG / "data/olay_ayar_metrikler.json").read_text(encoding="utf-8"))["methods"]["clip_linear"]["test"]
rows = sorted(m["per_class_f1"].items(), key=lambda r: -r[1])
fig, ax = plt.subplots(figsize=(5.9, 5.0))
bars = ax.barh([names[k]["tr"] for k, _ in rows], [v for _, v in rows], color="#3B6EA5", height=0.7)
ax.bar_label(bars, [f"{v:.2f}".replace(".", ",") for _, v in rows], padding=3, fontsize=10)
ax.invert_yaxis()
ax.set(xlabel="F1", xlim=(0, 1.08))
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0,2", "0,4", "0,6", "0,8", "1"])
ax.tick_params(axis="y", length=0)
fig.savefig(FIG / "out/olay_sinif_f1_ayarli.png", dpi=600, bbox_inches="tight")
