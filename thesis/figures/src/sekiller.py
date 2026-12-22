"""Tez şekillerini thesis/figures/data/ altındaki verilerden üretir.

    python thesis/figures/src/sekiller.py            # hepsi
    python thesis/figures/src/sekiller.py olay_f1    # yalnızca biri

Çıktı: thesis/figures/out/<ad>.png (600 dpi) ve <ad>.svg (metin seçilebilir kalır).
Yazı tipi Times New Roman (yoksa benzer serif). Ondalık ayırıcı virgül.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "thesis" / "figures" / "data"
OUT = ROOT / "thesis" / "figures" / "out"

# Renk: kategorik ilk iki yuva (mavi = ayarlı / ana yöntem, turuncu = ikinci yöntem), gri = varsayılan
MAVI, TURUNCU, YESIL, MOR = "#257de0", "#f47230", "#008a17", "#6a4ce2"
GRI = "#a3a3a3"
METIN, METIN2, IZGARA = "#191919", "#666666", "#e5e5e5"
CM = 1 / 2.54
GENISLIK = 15.5 * CM   # A4, 2,5 cm kenar boşluğu

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "text.color": METIN, "axes.labelcolor": METIN, "xtick.color": METIN2, "ytick.color": METIN2,
    "axes.edgecolor": METIN2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
    "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def virgul(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def eksen_virgul(ax, eksen="y", nd=2):
    f = FuncFormatter(lambda v, _: virgul(v, nd))
    (ax.yaxis if eksen == "y" else ax.xaxis).set_major_formatter(f)


def kaydet(fig, ad: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{ad}.png", dpi=600)
    fig.savefig(OUT / f"{ad}.svg")
    plt.close(fig)
    print(f"-> {OUT / ad}.png / .svg")


def olay_tr_adlari() -> dict[str, str]:
    cfg = yaml.safe_load((ROOT / "configs" / "events.yaml").read_text(encoding="utf-8"))
    for v in cfg.values():
        if isinstance(v, dict) and "Baseball" in v and isinstance(v["Baseball"], dict):
            return {k: d["tr"] for k, d in v.items()}
    raise KeyError("configs/events.yaml içinde sınıf adları bulunamadı")


def bar_etiket(ax, bars, nd=3, fmt=None):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt(h) if fmt else virgul(h, nd), (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=METIN)


# --------------------------------------------------------------------------- olay

def olay_karisiklik():
    """Ayarlı CLIP+LR, CapERA test (1391 video): satıra göre normalize karışıklık matrisi."""
    with open(DATA / "olay_ayar_karisiklik_clip_linear.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    sinif = rows[0][1:]
    m = np.array([[int(x) for x in r[1:]] for r in rows[1:]], dtype=float)
    n = m.sum(axis=1, keepdims=True)
    p = m / np.where(n == 0, 1, n)
    tr = olay_tr_adlari()
    ad = [tr[s] for s in sinif]

    fig, ax = plt.subplots(figsize=(GENISLIK, GENISLIK * 0.92))
    im = ax.imshow(p, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(ad)), ad, rotation=90, fontsize=7)
    ax.set_yticks(range(len(ad)), [f"{a} ({int(k)})" for a, k in zip(ad, n.ravel())], fontsize=7)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf (test örneği sayısı)")
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(ad)):
        for j in range(len(ad)):
            if p[i, j] >= 0.05:
                ax.text(j, i, f"{p[i, j] * 100:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if p[i, j] >= 0.5 else METIN)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Satır içi oran (%)")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "25", "50", "75", "100"])
    cb.outline.set_visible(False)
    kaydet(fig, "olay_karisiklik")


def olay_f1():
    """Sınıf başına F1: ayarlı CLIP+LR ve ayarlı sıfır-atış (test)."""
    met = json.loads((DATA / "olay_ayar_metrikler.json").read_text(encoding="utf-8"))["methods"]
    lr = met["clip_linear"]["test"]["per_class_f1"]
    zs = met["clip_zero_shot"]["test"]["per_class_f1"]
    tr = olay_tr_adlari()
    sira = sorted(lr, key=lambda k: lr[k])
    y = np.arange(len(sira))
    h = 0.38

    fig, ax = plt.subplots(figsize=(GENISLIK, 15 * CM))
    ax.barh(y + h / 2, [lr[k] for k in sira], h, color=MAVI, label="CLIP + lojistik regresyon")
    ax.barh(y - h / 2, [zs[k] for k in sira], h, color=TURUNCU, label="CLIP sıfır-atış")
    ax.set_yticks(y, [tr[k] for k in sira])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (test)")
    eksen_virgul(ax, "x", 1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, borderaxespad=0.2)
    ax.margins(y=0.01)
    kaydet(fig, "olay_sinif_f1")


def olay_varsayilan_ayarli():
    """Varsayılan ve aramayla seçilen ayarlar: test doğruluğu ve makro-F1."""
    with open(DATA / "olay_ayar_ozet.csv", encoding="utf-8") as f:
        r = {row["yontem"]: row for row in csv.DictReader(f)}
    gruplar = [("CLIP + lojistik\nregresyon", "CLIP+LR"), ("CLIP\nsıfır-atış", "Sıfır-atış")]
    olcut = [("test_dogruluk", "Doğruluk"), ("test_makro_f1", "Makro-F1")]
    fig, axs = plt.subplots(1, 2, figsize=(GENISLIK, 6.2 * CM), sharey=True)
    x = np.arange(len(gruplar))
    w = 0.36
    for ax, (kol, baslik) in zip(axs, olcut):
        v = [float(r[f"{k} varsayılan"][kol]) for _, k in gruplar]
        a = [float(r[f"{k} ayarlı"][kol]) for _, k in gruplar]
        b1 = ax.bar(x - w / 2, v, w, color=GRI, label="Varsayılan ayar")
        b2 = ax.bar(x + w / 2, a, w, color=MAVI, label="Aramayla seçilen ayar")
        bar_etiket(ax, b1)
        bar_etiket(ax, b2)
        ax.set_xticks(x, [g for g, _ in gruplar])
        ax.set_title(baslik)
        ax.set_ylim(0.5, 0.9)
        ax.grid(axis="x", visible=False)
        eksen_virgul(ax, "y", 1)
    axs[0].set_ylabel("Test (1391 video)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    kaydet(fig, "olay_varsayilan_ayarli")


def olay_c_aramasi():
    """CLIP+LR araması, 5 katlı çapraz doğrulama makro-F1 (train).
    (a) seçilen kare sayısı ve havuzlamada C'nin etkisi; (b) her kare sayısı / havuzlama için en iyi C'deki değer."""
    sel = json.loads((DATA / "olay_ayar_metrikler.json").read_text(encoding="utf-8"))["selection"]["clip_linear"]
    with open(DATA / "olay_ayar_arama_linear.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["class_weight"] == sel["class_weight"]]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(GENISLIK, 6.5 * CM), gridspec_kw={"width_ratios": [1.6, 1]})
    pts = sorted((float(r["C"]), float(r["cv_macro_f1"])) for r in rows
                 if int(r["n_frames"]) == sel["n_frames"] and r["pooling"] == sel["pooling"])
    cs, f1 = zip(*pts)
    ax.plot(cs, f1, color=MAVI, lw=2, marker="o", ms=3.5)
    ax.plot([sel["C"]], [sel["cv_macro_f1"]], marker="o", ms=9, mfc="none", mec=METIN, mew=1.2)
    ax.annotate(f"seçilen C = {sel['C']:g}\nmakro-F1 = {virgul(sel['cv_macro_f1'], 3)}",
                (sel["C"], sel["cv_macro_f1"]), xytext=(-10, -34), textcoords="offset points",
                ha="right", fontsize=8.5, color=METIN, arrowprops=dict(arrowstyle="-", color=METIN2, lw=0.6))
    ax.set_xscale("log")
    ax.set_xlabel("C (log ölçek)")
    ax.set_ylabel("Makro-F1 (5 katlı ÇD)")
    ax.set_ylim(0, 1)
    ax.set_title(f"(a) {sel['n_frames']} kare, ortalama havuzlama", fontsize=9)
    eksen_virgul(ax, "y", 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))

    ks = sorted({int(r["n_frames"]) for r in rows})
    for pool, renk, ad, dx in [("mean", MAVI, "ortalama", -0.08), ("mean_max", TURUNCU, "ortalama + maks.", 0.08)]:
        best = [max(float(r["cv_macro_f1"]) for r in rows if int(r["n_frames"]) == k and r["pooling"] == pool)
                for k in ks]
        bx.plot(np.arange(len(ks)) + dx, best, color=renk, lw=0, marker="o", ms=6, label=ad)
    bx.set_xticks(range(len(ks)), [str(k) for k in ks])
    bx.set_xlabel("Video başına kare sayısı")
    bx.set_ylim(0.88, 0.94)
    bx.set_title("(b) her ayarın en iyi C değerinde", fontsize=9)
    eksen_virgul(bx, "y", 2)
    bx.grid(axis="x", visible=False)
    bx.legend(loc="lower right", fontsize=8, handletextpad=0.2)
    fig.tight_layout(w_pad=2)
    kaydet(fig, "olay_c_aramasi")


# -------------------------------------------------------------------------- takip

def takip_varsayilan_ayarli():
    """ByteTrack: ultralytics varsayılanı ve aramayla seçilen ayar, aramada kullanılmayan 3 TEST dizisi."""
    with open(DATA / "takip_ayar_ozet.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["kume"] == "TEST"]
    v = next(r for r in rows if "varsayılan" in r["ayar"])
    a = next(r for r in rows if "ayarlı" in r["ayar"])
    olcut = [("mota", "MOTA (↑)", 3), ("idf1", "IDF1 (↑)", 3), ("id_degisimi", "ID değişimi (↓)", 0),
             ("sayim_mae", "Sayım MAE (↓)", 2)]
    fig, axs = plt.subplots(1, 4, figsize=(GENISLIK, 5.6 * CM))
    for ax, (kol, baslik, nd) in zip(axs, olcut):
        vals = [float(v[kol]), float(a[kol])]
        bars = ax.bar([0, 1], vals, 0.62, color=[GRI, MAVI])
        bar_etiket(ax, bars, fmt=lambda h, nd=nd: virgul(h, nd) if nd else f"{h:.0f}")
        ax.set_title(baslik)
        ax.set_xticks([0, 1], ["Varsayılan", "Ayarlı"])
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="x", visible=False)
        if kol == "sayim_mae":
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        elif nd:
            eksen_virgul(ax, "y", 1)
    fig.tight_layout(w_pad=1.2)
    kaydet(fig, "takip_varsayilan_ayarli")


# ------------------------------------------------------------------------- tespit

TESPIT_TR = {"pedestrian": "yaya", "people": "insan", "bicycle": "bisiklet", "car": "otomobil",
             "van": "kamyonet", "truck": "kamyon", "tricycle": "üç tekerlekli", "bus": "otobüs",
             "motor": "motosiklet"}


def tespit_egitim_egrisi():
    """Doğrulama mAP50-95'in epoch'a göre değişimi: patience 5 (erken durdu) ve patience 20."""
    seri = {}
    with open(DATA / "tespit_egitim_egrisi.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seri.setdefault(r["egitim"], []).append((int(r["epoch"]), float(r["map50_95"])))
    stil = {"patience5": (GRI, "patience 5 (8. epoch'ta erken durdu)"),
            "patience20": (MAVI, "patience 20 (20 epoch)")}
    fig, ax = plt.subplots(figsize=(GENISLIK, 6.5 * CM))
    for ad, (renk, etiket) in stil.items():
        ep, m = zip(*sorted(seri[ad]))
        ax.plot(ep, m, color=renk, lw=2, marker="o", ms=3.5, label=etiket)
        i = int(np.argmax(m))
        ax.plot(ep[i], m[i], marker="o", ms=9, mfc="none", mec=renk, mew=1.3)
        ax.annotate(f"en iyi: {ep[i]}. epoch\n{virgul(m[i], 3)}", (ep[i], m[i]), xytext=(0, 10),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=METIN)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Doğrulama mAP50-95")
    ax.set_xticks(range(1, 21))
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0.19, 0.275)
    eksen_virgul(ax, "y", 2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left")
    kaydet(fig, "tespit_egitim_egrisi")


def tespit_sinif_map():
    """Sınıf başına mAP50-95: iki eğitimin en iyi ağırlığı aynı val verisinde."""
    with open(DATA / "tespit_sinif_map.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["sinif"] != "tum"]
    rows.sort(key=lambda r: float(r["map50_95_patience20"]), reverse=True)
    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(GENISLIK, 6.5 * CM))
    ax.bar(x - w / 2, [float(r["map50_95_patience5"]) for r in rows], w, color=GRI, label="patience 5 (ilk eğitim)")
    ax.bar(x + w / 2, [float(r["map50_95_patience20"]) for r in rows], w, color=MAVI, label="patience 20 (yeni eğitim)")
    ax.set_xticks(x, [TESPIT_TR[r["sinif"]] for r in rows], rotation=30, ha="right")
    ax.set_ylabel("mAP50-95 (doğrulama)")
    ax.set_ylim(0, 0.65)
    eksen_virgul(ax, "y", 1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    kaydet(fig, "tespit_sinif_map")


def takip_model_karsilastirma():
    """Aynı (aranmış) ByteTrack ayarlarıyla iki tespit modeli, ayrılmış 6 dizi."""
    with open(DATA / "takip_model_karsilastirma.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    olcut = [("mota", "MOTA (↑)", 3), ("idf1", "IDF1 (↑)", 3), ("id_degisimi", "ID değişimi (↓)", 0),
             ("sayim_mae", "Sayım MAE (↓)", 2)]
    fig, axs = plt.subplots(1, 4, figsize=(GENISLIK, 5.6 * CM))
    for ax, (kol, baslik, nd) in zip(axs, olcut):
        vals = [float(r[kol]) for r in rows]
        bars = ax.bar([0, 1], vals, 0.62, color=[GRI, MAVI])
        bar_etiket(ax, bars, fmt=lambda h, nd=nd: virgul(h, nd) if nd else f"{h:.0f}")
        ax.set_title(baslik)
        ax.set_xticks([0, 1], ["patience\n5", "patience\n20"])
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="x", visible=False)
        if kol in ("sayim_mae", "id_degisimi"):
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            eksen_virgul(ax, "y", 1)
    fig.tight_layout(w_pad=1.2)
    kaydet(fig, "takip_model_karsilastirma")


SEKILLER = {
    "tespit_egitim_egrisi": tespit_egitim_egrisi,
    "tespit_sinif_map": tespit_sinif_map,
    "takip_model_karsilastirma": takip_model_karsilastirma,
    "olay_karisiklik": olay_karisiklik,
    "olay_f1": olay_f1,
    "olay_varsayilan_ayarli": olay_varsayilan_ayarli,
    "olay_c_aramasi": olay_c_aramasi,
    "takip_varsayilan_ayarli": takip_varsayilan_ayarli,
}

if __name__ == "__main__":
    secim = sys.argv[1:] or list(SEKILLER)
    for s in secim:
        SEKILLER[s]()
