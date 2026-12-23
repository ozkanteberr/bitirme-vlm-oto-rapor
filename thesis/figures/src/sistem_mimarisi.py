"""Şekil 2.1: Önerilen sistemin genel mimarisi.

Kullanım:  python thesis/figures/src/sistem_mimarisi.py   ->  thesis/figures/out/sistem_mimarisi.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "out" / "sistem_mimarisi.png"
plt.rcParams["font.family"] = "Times New Roman"

W, H = 15.6, 15.7  # cm; tezde birebir bu genişlikte basılır
fig = plt.figure(figsize=(W / 2.54, H / 2.54))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
ax.axis("off")

INK, GRI = "#222222", "#666666"


def kutu(x, y, w, h, baslik, alt="", yuz="white", kenar=INK, kesik=False, punto=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=yuz, ec=kenar,
                                lw=1, ls=(0, (4, 2.5)) if kesik else "-"))
    n = alt.count("\n") + 1 if alt else 0
    ax.text(x + w / 2, y + h / 2 + 0.21 * n, baslik, ha="center", va="center", fontsize=punto,
            fontweight="bold", color=INK, linespacing=1.1)
    if alt:
        ax.text(x + w / 2, y + h / 2 - 0.27, alt, ha="center", va="center", fontsize=9, color=INK, linespacing=1.25)


def katman(y, h, ad, yuz):
    ax.add_patch(FancyBboxPatch((0.1, y), W - 0.2, h, boxstyle="round,pad=0,rounding_size=0.15", fc=yuz, ec="none"))
    ax.text(0.45, y + h / 2, ad, ha="center", va="center", rotation=90, fontsize=10, color=GRI, fontweight="bold")


def ok(*noktalar, kesik=False):
    xs, ys = zip(*noktalar)
    ls = (0, (4, 2.5)) if kesik else "-"
    ax.plot(xs[:-1], ys[:-1], color=INK, lw=1, ls=ls, solid_joinstyle="miter")
    ax.annotate("", xy=noktalar[-1], xytext=noktalar[-2],
                arrowprops=dict(arrowstyle="-|>", lw=1, color=INK, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=10))


# Girdi
kutu(2.3, 14.55, 4.6, 1.05, "Görüntü", "hava veya uydu")
kutu(8.7, 14.55, 4.6, 1.05, "Video", "kısa İHA kaydı")

# Algı katmanı
katman(10.3, 3.0, "ALGI KATMANI", "#E8F0F8")
bw, xs = 3.35, [0.85, 4.55, 8.25, 11.95]
mod = [("Betimleme", "görüntü-dil modeli\n→ Türkçe açıklama"),
       ("Nesne tespiti", "YOLO11m\n→ sınıf, kutu, bölge"),
       ("Takip ve sayım", "ByteTrack → izler\n(yalnızca video)"),
       ("Olay sınıflandırma", "CLIP → olay, skor\n(yalnızca video)")]
for x, (b, a) in zip(xs, mod):
    kutu(x, 10.6, bw, 1.85, b, a, punto=10)
# dağıtım hattı
orta = [x + bw / 2 for x in xs]
ax.plot([4.6, 4.6], [14.55, 14.0], color=INK, lw=1)
ax.plot([orta[0], 4.6], [14.0, 14.0], color=INK, lw=1)
ax.plot([4.6, orta[1] - 0.35], [14.0, 14.0], color=INK, lw=1)
for x in (orta[0], orta[1] - 0.35):
    ok((x, 14.0), (x, 12.45))
ax.plot([11.0, 11.0], [14.55, 13.7], color=INK, lw=1)
ax.plot([orta[0] + 0.7, orta[3]], [13.7, 13.7], color=INK, lw=1)
for x in (orta[0] + 0.7, orta[1] + 0.35, orta[2] - 0.6, orta[3]):
    ok((x, 13.7), (x, 12.45))
ok((xs[1] + bw, 11.55), (xs[2], 11.55))

# Kanıt dosyası
for x in orta:
    ok((x, 10.6), (x, 9.35))
kutu(0.4, 7.75, W - 0.8, 1.6, "Ortak kanıt dosyası (evidence.json)",
     "kaynak bilgisi · modül ve sürümler · betimleme · olay · tespitler · izler · sayılar · uyarılar\n"
     "kaydedilmeden önce biçim ve tutarlılık denetiminden geçer", yuz="#FFF4D6")

# Rapor katmanı
katman(2.75, 4.2, "RAPOR KATMANI", "#EAF4EA")
ok((W / 2, 7.75), (W / 2, 6.3))
kutu(3.9, 5.0, W - 7.8, 1.3, "Belirsizlik kuralları", "dayanağı yetersiz bilgi → BELİRSİZ ve gerekçesi")
ok((5.4, 5.0), (5.4, 4.45))
ok((10.2, 5.0), (10.2, 4.45))
kutu(2.2, 3.0, 5.4, 1.45, "R1: şablonlu rapor üretici", "aynı kanıttan her zaman\naynı rapor", punto=10)
kutu(8.0, 3.0, 5.4, 1.45, "R2: kanıta bağlı metin", "dil modeli kısa özet yazar,\nkanıta göre denetlenir", punto=10)

# Çıktı
ok((4.9, 3.0), (4.9, 1.5))
ok((10.7, 3.0), (10.7, 1.5))
kutu(2.2, 0.15, 11.2, 1.35, "Rapor taslağı",
     "yapılandırılmış kayıt (report.json) ve okunabilir Türkçe metin → analist denetimi")

fig.savefig(OUT, dpi=600)
print(OUT)
