"""gold_40 referans raporları: yazım formu, görüntüler ve doldurulan formun denetimi.

    python -m src.eval.gold_form form    --out ../gold_40_form            # form.html üretir
    python -m src.eval.gold_form medya   --out ../gold_40_form            # yalnızca gereken dosyaları indirir
    python -m src.eval.gold_form kontrol gold_40_ozkan.json --out refs.jsonl

Dosya adları cevabı ele verdiği için (ör. Fire_026.mp4) formda G01, G02... kodları görünür.
Kodlar sabit seed ile üretilir; listeye sonradan VisDrone dizileri eklenince eski kodlar değişmez.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

from src.common.config import load_config
from src.events.common import norm_name
from src.evidence.schema import REGIONS

ROOT = Path(__file__).resolve().parents[2]
LISTE = ROOT / "data" / "subsets" / "gold_40.txt"
SABLON = Path(__file__).with_name("gold_form.html")
BOLGELER = [r for satir in REGIONS for r in satir]
SIRA = ["vrsbench", "capera", "visdrone_mot"]  # kod sırası
BELIRSIZ_OLAY = "belirlenemiyor"
KESINLIK = {"kesin", "yaklasik", "sayilamiyor"}
VRS_ZIP = "https://huggingface.co/datasets/xiang709/VRSBench/resolve/main/Images_val.zip"
DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


def kodlar(liste: Path = LISTE) -> dict[str, str]:
    """{"G01": "vrsbench/....png", ...}"""
    ids = [s.strip() for s in liste.read_text(encoding="utf-8").splitlines() if s.strip()]
    out: list[str] = []
    for ds in SIRA:
        grup = sorted(i for i in ids if i.split("/")[0] == ds)
        random.Random(42).shuffle(grup)
        out += grup
    if len(out) != len(ids):
        raise ValueError("gold_40 listesinde bilinmeyen veri seti var")
    return {f"G{n:02d}": i for n, i in enumerate(out, 1)}


def nesne_adlari() -> list[str]:
    """Formdaki nesne seçenekleri. 'yaya' insan içinde, küçük/büyük taşıt 'taşıt' içinde."""
    adlar = load_config(ROOT / "configs/classes_tr.yaml")["objects"].values()
    return sorted(set(adlar) - {"yaya", "küçük taşıt", "büyük taşıt"},
                  key=lambda s: s.translate(str.maketrans("çğıöşüâ", "cgiosua")))


def olaylar() -> dict[str, str]:
    return {k: v["tr"] for k, v in load_config(ROOT / "configs/events.yaml")["classes"].items()}


def form(out: Path) -> Path:
    ornekler = [{"kod": k, "dosya": f"medya/{k}{Path(i).suffix or '.mp4'}", "video": not i.startswith("vrsbench/")}
                for k, i in kodlar().items()]
    veri = {"ornekler": ornekler, "nesneler": nesne_adlari(), "bolgeler": BOLGELER,
            "olaylar": [*olaylar().items(), (BELIRSIZ_OLAY, "belirlenemiyor")]}
    html = SABLON.read_text(encoding="utf-8").replace(
        "/*VERI*/null", json.dumps(veri, ensure_ascii=False).replace("</", "<\\/"))
    out.mkdir(parents=True, exist_ok=True)
    yol = out / "form.html"
    yol.write_text(html, encoding="utf-8")
    return yol


class UzakDosya(io.RawIOBase):
    """HTTP Range ile okunan dosya: büyük zip'in tamamı inmeden içinden tek dosya alınır."""

    def __init__(self, url: str, blok: int = 1 << 20):
        self.url, self.blok, self.pos, self.onbellek = url, blok, 0, {}
        self.boyut = int(self._al(0, 0)[1].rsplit("/", 1)[1])

    def _al(self, a: int, b: int) -> tuple[bytes, str]:
        istek = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(istek, timeout=90) as r:
            if r.status != 206:
                raise OSError("sunucu parça parça okumaya izin vermedi (Drive kotası dolmuş olabilir)")
            return r.read(), r.headers["Content-Range"]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = {0: 0, 1: self.pos, 2: self.boyut}[w] + o
        return self.pos

    def read(self, n=-1):
        n = self.boyut - self.pos if n is None or n < 0 else min(n, self.boyut - self.pos)
        out = bytearray()
        while len(out) < n:
            i = self.pos // self.blok
            if i not in self.onbellek:
                if len(self.onbellek) >= 8:
                    self.onbellek.clear()
                self.onbellek[i] = self._al(i * self.blok, min((i + 1) * self.blok, self.boyut) - 1)[0]
            bas = self.pos - i * self.blok
            parca = self.onbellek[i][bas:bas + n - len(out)]
            out += parca
            self.pos += len(parca)
        return bytes(out)


def medya(out: Path) -> int:
    """Eksik görüntü/videoları indirir (VRSBench: Hugging Face, CapERA: ekibin Drive bağlantısı)."""
    hedef = out / "medya"
    hedef.mkdir(parents=True, exist_ok=True)
    capera = load_config(ROOT / "configs/drive_ids.yaml")["files"]["capera"][0]["id"]
    hata = 0
    for ds, url in (("vrsbench", VRS_ZIP), ("capera", DRIVE.format(capera))):
        eksik = {}
        for k, i in kodlar().items():
            yol = hedef / f"{k}{Path(i).suffix}"
            if i.startswith(ds + "/") and not yol.exists():
                eksik[norm_name(Path(i).name)] = yol
        if not eksik:
            continue
        with zipfile.ZipFile(UzakDosya(url)) as z:
            for m in z.infolist():
                # ERA'da Train ve Test klasörlerinde aynı adlı farklı videolar var: yalnızca Test.
                if m.is_dir() or (ds == "capera" and "/Test/" not in m.filename):
                    continue
                if yol := eksik.pop(norm_name(Path(m.filename).name), None):
                    gecici = yol.with_suffix(".part")
                    gecici.write_bytes(z.read(m))  # zipfile CRC'yi denetler
                    gecici.replace(yol)
                    print("indi:", yol.name)
        for yol in eksik.values():
            print("BULUNAMADI:", yol.name)
            hata = 1
    for k, i in kodlar().items():
        if i.startswith("visdrone_mot/") and not (hedef / f"{k}{Path(i).suffix}").exists():
            print(f"elle kopyala: outputs/gold_visdrone/{Path(i).name} -> medya/{k}{Path(i).suffix}")
    return hata


def denetle(belge: dict) -> tuple[dict[str, list[str]], list[str]]:
    """(örnek -> sorunlar, tamamlanmamış kodlar). Formdaki denetimle aynı kurallar."""
    ids, sorun, eksik = kodlar(), {}, []
    olay_adlari = {*olaylar(), BELIRSIZ_OLAY}
    for k in belge["kayitlar"]:
        if k not in ids:
            sorun[k] = ["bilinmeyen kod"]
    for k, i in ids.items():
        r = belge["kayitlar"].get(k)
        if not r or not r.get("tamam"):
            eksik.append(k)
            continue
        s, video = [], not i.startswith("vrsbench/")
        if not r.get("sahne", "").strip():
            s.append("sahne özeti boş")
        if video and r.get("olay") not in olay_adlari:
            s.append("olay seçilmemiş")
        for n, o in enumerate(r.get("nesneler", []), 1):
            if not o.get("ad", "").strip():
                s.append(f"{n}. nesnenin adı yok")
            if o.get("kesinlik") not in KESINLIK:
                s.append(f"{n}. nesnenin sayı türü geçersiz")
            elif o["kesinlik"] != "sayilamiyor" and not (isinstance(o.get("sayi"), int) and o["sayi"] > 0):
                s.append(f"{n}. nesnenin sayısı yok")
            if not o.get("bolgeler") or set(o["bolgeler"]) - set(BOLGELER):
                s.append(f"{n}. nesnenin bölgesi yok")
            if video:
                a, b = o.get("ilk_s"), o.get("son_s")
                if a is None or b is None or not 0 <= a <= b:
                    s.append(f"{n}. nesnenin ilk/son saniyesi eksik veya ters")
                m = o.get("ayni_anda")
                if o.get("kesinlik") == "kesin" and m is not None and m > (o.get("sayi") or 0):
                    s.append(f"{n}. nesnede aynı anda görülen sayı toplamdan büyük")
        if s:
            sorun[k] = s
    return sorun, eksik


def kontrol(yol: Path, out: Path | None) -> int:
    belge = json.loads(yol.read_text(encoding="utf-8"))
    sorun, eksik = denetle(belge)
    ids = kodlar()
    print(f"{belge.get('yazar') or '?'}: {len(ids) - len(eksik)}/{len(ids)} tamam, {len(sorun)} örnekte sorun")
    for k, s in sorun.items():
        print(f"  {k}: " + "; ".join(s))
    if eksik:
        print("  tamamlanmayan:", ", ".join(eksik))
    if out:
        with out.open("w", encoding="utf-8") as f:
            for k, i in ids.items():
                if k not in eksik and k not in sorun:
                    f.write(json.dumps({"id": i, "kod": k, "yazar": belge.get("yazar"), **belge["kayitlar"][k]},
                                       ensure_ascii=False) + "\n")
        print("yazıldı:", out)
    return 1 if sorun else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="komut", required=True)
    for ad in ("form", "medya"):
        alt.add_parser(ad).add_argument("--out", type=Path, required=True)
    k = alt.add_parser("kontrol")
    k.add_argument("dosya", type=Path)
    k.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.komut == "form":
        print(form(a.out))
        return 0
    return medya(a.out) if a.komut == "medya" else kontrol(a.dosya, a.out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
