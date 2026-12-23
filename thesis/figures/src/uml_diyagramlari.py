"""Bölüm 2.3 şekilleri: kullanım senaryosu, sınıf (veri modeli) ve sıralama diyagramları.

Kullanım: python thesis/figures/src/uml_diyagramlari.py   ->  thesis/figures/out/uml_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle

OUT = Path(__file__).resolve().parents[1] / "out"
plt.rcParams.update({"font.family": "Times New Roman"})
INK = "#222222"


def tuval(w, h, cm=15.6):
    fig = plt.figure(figsize=(cm / 2.54, cm / 2.54 * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def aktor(ax, x, y, ad):
    ax.add_patch(Ellipse((x, y + 1.0), 0.42, 0.42, fc="white", ec=INK, lw=1))
    for a, b in (((x, y + 0.79), (x, y + 0.2)), ((x - 0.38, y + 0.58), (x + 0.38, y + 0.58)),
                 ((x, y + 0.2), (x - 0.3, y - 0.25)), ((x, y + 0.2), (x + 0.3, y - 0.25))):
        ax.plot(*zip(a, b), color=INK, lw=1)
    ax.text(x, y - 0.42, ad, ha="center", va="top", fontsize=10, fontweight="bold", linespacing=1.05)


# 1) Kullanım senaryosu
fig, ax = tuval(15.6, 9.6)
ax.add_patch(Rectangle((3.3, 0.25), 9.0, 9.1, fc="#F4F7FA", ec=INK, lw=1))
ax.text(7.8, 8.98, "Otomatik rapor üretim sistemi", ha="center", va="center", fontsize=11, fontweight="bold")


def senaryo(x, y, ad, w=3.7):
    ax.add_patch(Ellipse((x, y), w, 1.12, fc="white", ec=INK, lw=1, zorder=3))
    ax.text(x, y, ad, ha="center", va="center", fontsize=9.5, linespacing=1.05, zorder=4)


senaryo(5.6, 7.9, "Görüntü veya\nvideo yükleme")
senaryo(5.6, 6.3, "Rapor taslağı\nüretme")
senaryo(5.6, 4.6, "İfadenin dayandığı\nkanıtı inceleme")
senaryo(5.6, 3.0, "Taslağı düzeltme\nve onaylama")
senaryo(10.0, 7.0, "Kanıt dosyası\noluşturma")
senaryo(10.0, 5.45, "Belirsiz bilgileri\nişaretleme")
senaryo(10.0, 3.6, "Raporu okuma")
senaryo(7.8, 1.25, "Sistem sürümlerini\nkarşılaştırma")
aktor(ax, 1.4, 5.2, "Görüntü\nanalisti")
for y in (7.9, 6.3, 4.6, 3.0):
    ax.plot([1.9, 3.78], [5.75, y], color=INK, lw=0.9)
aktor(ax, 14.1, 4.3, "Rapor\nokuyucusu")
ax.plot([13.6, 11.82], [4.85, 3.75], color=INK, lw=0.9)
aktor(ax, 14.1, 1.3, "Araştırmacı")
ax.plot([13.6, 9.65], [1.85, 1.25], color=INK, lw=0.9)
for (x1, y1), (x2, y2), dy in (((6.75, 6.75), (8.2, 7.2), 0.42), ((6.9, 5.9), (8.2, 5.3), -0.36)):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", ls="--", lw=0.9, color=INK))
    ax.text((x1 + x2) / 2 - 0.05, (y1 + y2) / 2 + dy, "«include»", ha="center", va="center", fontsize=8)
fig.savefig(OUT / "uml_kullanim.png", dpi=600)

# 2) Sınıf diyagramı (kanıt ve rapor veri modeli; alanlar schemas/ altındaki şemalardan)
fig, ax = tuval(15.6, 11.2)


def sinif(x, ust, w, ad, alanlar, yuz="white"):
    h = 0.6 + 0.4 * len(alanlar) + 0.15
    ax.add_patch(Rectangle((x, ust - h), w, h, fc="white", ec=INK, lw=1, zorder=3))
    ax.add_patch(Rectangle((x, ust - 0.6), w, 0.6, fc=yuz, ec=INK, lw=1, zorder=3))
    ax.text(x + w / 2, ust - 0.31, ad, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
    for i, a in enumerate(alanlar):
        ax.text(x + 0.14, ust - 0.84 - 0.4 * i, a, ha="left", va="center", fontsize=8.8, zorder=4)
    return x + w / 2, ust - h


def elmas(x, y, yon):
    d = {"alt": [(0, 0), (-0.11, -0.2), (0, -0.4), (0.11, -0.2)], "ust": [(0, 0), (-0.11, 0.2), (0, 0.4), (0.11, 0.2)],
         "sag": [(0, 0), (0.2, 0.11), (0.4, 0), (0.2, -0.11)]}[yon]
    ax.add_patch(Polygon([(x + a, y + b) for a, b in d], closed=True, fc=INK, ec=INK, zorder=5))


MAVI, YESIL, SARI = "#E8F0F8", "#EAF4EA", "#FFF4D6"
ust = 10.95
for x, w, ad, al in ((0.2, 3.5, "Kaynak", ["kimlik, veri seti, tür", "genişlik, yükseklik", "kare hızı, kare sayısı"]),
                     (4.1, 3.5, "Modül", ["ad", "model", "sürüm"]),
                     (8.0, 3.5, "Betimleme", ["Türkçe metin", "yönerge kimliği"]),
                     (11.9, 3.5, "Olay", ["sınıf, Türkçe ad", "skor", "olası üç sınıf"])):
    sinif(x, ust, w, ad, al, MAVI)
kx, _ = sinif(5.9, 7.7, 3.8, "Kanıt dosyası", ["şema sürümü", "uyarılar"], SARI)
ky = 7.7
hat = 8.5
for x, alt, carp in ((1.95, ust - 1.95, "1"), (5.85, ust - 1.95, "1..*"), (9.75, ust - 1.55, "0..1"), (13.65, ust - 1.95, "0..1")):
    ax.plot([x, x], [alt, hat], color=INK, lw=0.9)
    ax.text(x + 0.12, alt - 0.2, carp, fontsize=8.5, va="center")
ax.plot([1.95, 13.65], [hat, hat], color=INK, lw=0.9)
ax.plot([kx, kx], [hat, ky], color=INK, lw=0.9)
elmas(kx, ky, "ust")
alt_k = 7.7 - 1.55
for x, w, ad, al in ((0.2, 3.5, "Tespit", ["sınıf, kutu, skor", "bölge, kare, saniye", "iz kimliği"]),
                     (4.1, 3.5, "İz", ["sınıf, ortalama skor", "ilk ve son kare", "ilk ve son bölge"]),
                     (8.0, 3.5, "Sayım", ["sınıf, sayı", "yöntem", "skor sınırı"])):
    sinif(x, 4.95, w, ad, al, MAVI)
hat = 5.45
for x in (1.95, 5.85, 9.75):
    ax.plot([x, x], [4.95, hat], color=INK, lw=0.9)
    ax.text(x + 0.12, 5.15, "0..*", fontsize=8.5, va="center")
ax.plot([1.95, 9.75], [hat, hat], color=INK, lw=0.9)
ax.plot([kx, kx], [hat, alt_k], color=INK, lw=0.9)
elmas(kx, alt_k, "alt")
ax.plot([1.95, 1.95], [3.0, 2.55], color=INK, lw=0.9)
ax.plot([1.95, 5.85], [2.55, 2.55], color=INK, lw=0.9)
ax.plot([5.85, 5.85], [2.55, 3.0], color=INK, lw=0.9)
ax.text(2.07, 2.8, "0..*", fontsize=8.5, va="center")
ax.text(5.97, 2.8, "0..1", fontsize=8.5, va="center")
ax.text(3.9, 2.33, "aynı nesneye aittir", fontsize=8.5, ha="center", va="center", style="italic")
sinif(11.9, 7.7, 3.5, "Rapor", ["kaynak, modeller", "şablon sürümü", "uyarılar"], YESIL)
sinif(11.9, 4.35, 3.5, "İddia", ["soru (ne, nerede, ...)", "durum (BELİRSİZ vb.)", "Türkçe cümle, değer", "gerekçe"], YESIL)
ax.plot([13.65, 13.65], [5.75, 4.35], color=INK, lw=0.9)
elmas(13.65, 5.75, "alt")
ax.text(13.77, 4.58, "1..*", fontsize=8.5, va="center")
ax.annotate("", xy=(9.7, 6.95), xytext=(11.9, 6.95), arrowprops=dict(arrowstyle="->", ls="--", lw=0.9, color=INK))
ax.text(10.8, 7.17, "kanıttan üretilir", fontsize=8.5, ha="center", va="center", style="italic")
ax.plot([13.65, 13.65], [2.0, 1.5], color=INK, lw=0.9, ls="--")
ax.plot([13.65, 0.0 + 10.9], [1.5, 1.5], color=INK, lw=0.9, ls="--")
ax.annotate("", xy=(9.75, 3.0), xytext=(10.9, 1.5), arrowprops=dict(arrowstyle="->", ls="--", lw=0.9, color=INK))
ax.plot([10.9, 1.0], [1.5, 1.5], color=INK, lw=0.9, ls="--")
for x in (1.0, 6.8):
    ax.annotate("", xy=(x, 3.0), xytext=(x, 1.5), arrowprops=dict(arrowstyle="->", ls="--", lw=0.9, color=INK, shrinkA=0))
ax.text(7.4, 1.25, "dayandığı kanıt", fontsize=8.5, ha="center", va="center", style="italic")
ax.set_ylim(0.95, 11.2)
fig.set_size_inches(15.6 / 2.54, 10.25 / 2.54)
fig.savefig(OUT / "uml_sinif.png", dpi=600)

# 3) Sıralama diyagramı: videodan rapora
fig, ax = tuval(15.6, 10.6)
yasam = [("Analist", 1.0), ("Betimleme", 3.15), ("Olay\nsınıflandırma", 5.35), ("Tespit ve\ntakip", 7.5),
         ("Kanıt\ndosyası", 9.9), ("Rapor\nüretici (R1)", 12.1), ("Rapor", 14.6)]
for ad, x in yasam:
    ax.add_patch(Rectangle((x - 0.97, 9.45), 1.94, 0.95, fc=MAVI, ec=INK, lw=1))
    ax.text(x, 9.92, ad, ha="center", va="center", fontsize=9, fontweight="bold", linespacing=1.05)
    ax.plot([x, x], [9.45, 0.2], color="#888888", lw=0.8, ls=(0, (4, 3)), zorder=0)
X = {ad.replace("\n", " "): x for ad, x in yasam}


def mesaj(a, b, y, t, don=False, tx=None):
    ax.annotate("", xy=(X[b], y), xytext=(X[a], y), arrowprops=dict(
        arrowstyle="->" if don else "-|>", ls="--" if don else "-", lw=1, color=INK, shrinkA=0, shrinkB=0))
    ax.text(tx if tx is not None else (X[a] + X[b]) / 2, y + 0.2, t, ha="center", va="center", fontsize=9,
            bbox=dict(fc="white", ec="none", pad=0.6))


mesaj("Analist", "Betimleme", 8.75, "video")
mesaj("Analist", "Olay sınıflandırma", 8.15, "video", tx=4.2)
mesaj("Analist", "Tespit ve takip", 7.55, "video", tx=6.4)
mesaj("Betimleme", "Kanıt dosyası", 6.8, "Türkçe betimleme", tx=4.2 + 0.3)
mesaj("Olay sınıflandırma", "Kanıt dosyası", 6.15, "olay ve skor", tx=6.4)
mesaj("Tespit ve takip", "Kanıt dosyası", 5.5, "kutu, iz, sayı")


def kendine(ad, y, t):
    x = X[ad]
    ax.plot([x, x + 0.55, x + 0.55], [y, y, y - 0.38], color=INK, lw=1)
    ax.annotate("", xy=(x, y - 0.38), xytext=(x + 0.55, y - 0.38), arrowprops=dict(arrowstyle="-|>", lw=1, color=INK, shrinkA=0, shrinkB=0))
    ax.text(x + 0.68, y - 0.19, t, ha="left", va="center", fontsize=9, linespacing=1.05, bbox=dict(fc="white", ec="none", pad=0.6))


kendine("Kanıt dosyası", 4.95, "biçim ve tutarlılık\ndenetimi")
mesaj("Kanıt dosyası", "Rapor üretici (R1)", 4.0, "kanıtlar")
kendine("Rapor üretici (R1)", 3.45, "belirsizlik\nkuralları")
mesaj("Rapor üretici (R1)", "Rapor", 2.5, "iddialar, metin")
mesaj("Rapor", "Analist", 1.75, "rapor taslağı", don=True, tx=7.5)
mesaj("Analist", "Rapor", 0.95, "kanıta göre denetim ve düzeltme", tx=7.5)
fig.savefig(OUT / "uml_siralama.png", dpi=600)
