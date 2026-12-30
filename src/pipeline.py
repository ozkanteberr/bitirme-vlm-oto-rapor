"""Bir görüntü veya videodan tek komutla Türkçe rapor.

    python -m src.pipeline --video v.mp4 --dataset capera --out outputs/ilk_rapor \
        --events-model <classifier.joblib> --weights <best.pt> [--tracking-config configs/tracking.yaml] [--r2]
    python -m src.pipeline --image g.png --dataset vrsbench --out outputs/ornek

Uydu görüntüsünde (vrsbench, rsicd) hazır DOTA modeli (configs/detection_uydu.yaml), ötekilerde --weights kullanılır.

Adımlar: betimleme -> olay (yalnızca video) -> takip (görüntüde tespit) -> rapor. Her adım bir öncekinin
kanıt dosyasına ekler: 1_betimleme.json, 2_olay.json, 3_takip.json. Sonuç: kanit.json ve rapor/.

- Bir adım çalışmazsa hat durmaz: o bilgi raporda BELİRSİZ kalır, nedeni uyarılara yazılır ve komut 2 ile biter.
- Aynı komut yeniden verilirse girdisi ve ayarı değişmeyen biten adımlar tekrarlanmaz (betimleme kredi harcar).
- --caption: hazır betimleme dosyası kullanılır. S2–S5 karşılaştırmasında betimleme aynı kalmalıdır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.evidence.schema import validate_evidence

ROOT = Path(__file__).resolve().parents[1]
UYDU = ("vrsbench", "rsicd")  # bu veri setlerinde uydu tespit modeli kullanılır
ADIMLAR = ("betimleme", "olay", "takip", "tespit")
BASLIK = {"betimleme": "Betimleme", "olay": "Olay sınıflandırma", "takip": "Takip ve sayım", "tespit": "Nesne tespiti"}


class Atla(Exception):
    """Adım bilerek çalıştırılmadı (dosyası verilmedi)."""


def dosya_ozeti(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def imza(module: str, args: list[str], files: list[Path]) -> str:
    """Komut ve okuduğu dosyalar aynıysa sonuç yeniden kullanılabilir."""
    icerik = [module, *args, *(dosya_ozeti(p) for p in files)]
    return hashlib.sha256(json.dumps(icerik).encode()).hexdigest()


def calistir(module: str, args: list[str], log: Path) -> None:
    """Modülü ayrı süreçte çalıştırır: ekran kartı belleği adımlar arasında boşalır."""
    r = subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    log.write_text(r.stdout, encoding="utf-8")
    if r.returncode:
        lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
        raise RuntimeError((lines[-1] if lines else f"çıkış kodu {r.returncode}")[:200])


def oku(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def yaz(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def gerekli(yol: str | None, ne: str) -> Path:
    if not yol:
        raise Atla(f"{ne} verilmedi")
    p = Path(yol)
    if not p.is_file():
        raise FileNotFoundError(f"{ne} bulunamadı: {p}")
    return p.resolve()


def komut(adim: str, a, kaynak: Path, onceki: Path | None, cikti: Path) -> tuple[str, list[str], list[Path]]:
    """(modül, bağımsız değişkenler, okunan dosyalar)"""
    ortak = ["--dataset", a.dataset, "--out", str(cikti)]
    ekle = ["--merge", str(onceki)] if onceki else ["--id", kaynak.name]
    onceki_dosya = [onceki] if onceki else []
    if adim == "betimleme":
        cfg = Path(a.caption_config).resolve()
        return ("src.captioning.infer", ["--video" if a.video else "--image", str(kaynak), "--config", str(cfg), *ortak],
                [kaynak, cfg])
    if adim == "olay":
        model = gerekli(a.events_model, "olay modeli (--events-model)")
        return "src.events.predict", ["--video", str(kaynak), "--model", str(model), *ekle, *ortak], [kaynak, model, *onceki_dosya]
    if adim == "tespit" and a.dataset in UYDU:  # ağırlık ayar dosyasında yazılı, --weights İHA modeli içindir
        cfg = ROOT / "configs/detection_uydu.yaml"
        return "src.detection.infer", ["--config", str(cfg), "--source", str(kaynak), *ekle, *ortak], [kaynak, cfg, *onceki_dosya]
    w = gerekli(a.weights, "tespit ağırlığı (--weights)")
    cfg = Path(a.tracking_config if adim == "takip" else ROOT / "configs/detection.yaml").resolve()
    return ("src.tracking.track" if adim == "takip" else "src.detection.infer",
            ["--config", str(cfg), "--source", str(kaynak), "--weights", str(w), *ekle, *ortak],
            [kaynak, w, cfg, *takipci_ayari(cfg), *onceki_dosya])


def takipci_ayari(cfg: Path) -> list[Path]:
    """tracking.yaml'ın gösterdiği takipçi dosyası (ör. configs/trackers/...); ultralytics'inkiyse dosya yoktur."""
    from src.common.config import load_config
    p = ROOT / str(load_config(cfg).get("tracker", ""))
    return [p] if p.is_file() else []


def hat(a, calistirici=calistir) -> tuple[dict | None, list[dict]]:
    """Adımları çalıştırır; (son kanıt, adım kayıtları) döndürür."""
    kaynak, out = Path(a.video or a.image).resolve(), Path(a.out).resolve()
    if not kaynak.is_file():
        raise FileNotFoundError(f"Girdi bulunamadı: {kaynak}")
    out.mkdir(parents=True, exist_ok=True)
    durum_yolu, girdi = out / "adimlar.json", dosya_ozeti(kaynak)
    eski = oku(durum_yolu) if durum_yolu.exists() else {"girdi_sha256": girdi, "adimlar": []}
    if eski["girdi_sha256"] != girdi:
        raise ValueError(f"{out} başka bir girdiyle kullanılmış; yeni bir --out seçin")
    eski_adim = {x["adim"]: x for x in eski["adimlar"]}
    onceki, kayitlar = None, []
    sira = ("betimleme", "olay", "takip") if a.video else ("betimleme", "tespit")
    for i, adim in enumerate(sira, 1):
        cikti, t0 = out / f"{i}_{adim}.json", time.time()
        kayit = {"adim": adim, "durum": "tamam", "neden": None}
        try:
            if adim in a.skip:
                raise Atla("--skip ile atlandı")
            if adim == "betimleme" and a.caption:
                hazir = gerekli(a.caption, "hazır betimleme (--caption)")
                if oku(hazir)["source"]["id"] != kaynak.name:
                    raise ValueError(f"hazır betimleme başka bir girdiye ait: {oku(hazir)['source']['id']}")
                shutil.copyfile(hazir, cikti)
                kayit.update(durum="hazır dosya", imza=dosya_ozeti(hazir))
            else:
                modul, args, dosyalar = komut(adim, a, kaynak, onceki, cikti)
                kayit["imza"] = imza(modul, args, dosyalar)
                if cikti.exists() and eski_adim.get(adim, {}).get("imza") == kayit["imza"]:
                    kayit["durum"] = "önceki sonuç"
                else:
                    if cikti.exists() and adim == "betimleme":  # kredi harcanmış sonuç ezilmez
                        raise ValueError(f"{cikti.name} başka ayarla üretilmiş; yeni bir --out seçin")
                    calistirici(modul, args, out / f"{i}_{adim}.log")
            if errs := validate_evidence(oku(cikti)):
                raise ValueError("geçersiz kanıt: " + "; ".join(errs))
            onceki = cikti
        except Atla as e:
            kayit.update(durum="atlandı", neden=str(e))
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            kayit.update(durum="hata", neden=str(e) or type(e).__name__)
            kayit.pop("imza", None)
        kayit["sure_s"] = round(time.time() - t0, 1)
        kayitlar.append(kayit)
        print(f"{BASLIK[adim]:<20} {kayit['durum']:<13} {kayit['sure_s']:>6} sn  {kayit['neden'] or ''}", flush=True)
        # Yarıda kesilirse biten adımlar kaybolmasın
        kalan = [x for x in eski["adimlar"] if x["adim"] not in {k["adim"] for k in kayitlar}]
        yaz(durum_yolu, {"girdi": kaynak.name, "girdi_sha256": girdi, "adimlar": kayitlar + kalan})
    if onceki is None:
        return None, kayitlar
    ev = oku(onceki)
    ev["warnings"] = ev.get("warnings", []) + [f"{BASLIK[k['adim']]} çalıştırılamadı." for k in kayitlar if k["durum"] == "hata"]
    yaz(out / "kanit.json", ev)
    return ev, kayitlar


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Görüntü veya videodan tek komutla Türkçe rapor.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video")
    g.add_argument("--image")
    ap.add_argument("--dataset", choices=("vrsbench", "capera", "visdrone_mot", "rsicd", "other"), default="other")
    ap.add_argument("--out", required=True)
    ap.add_argument("--caption", help="hazır betimleme kanıtı; verilirse API çağrılmaz")
    ap.add_argument("--caption-config", default=str(ROOT / "configs/captioning.yaml"))
    ap.add_argument("--events-model", help="olay sınıflandırıcısı (classifier.joblib)")
    ap.add_argument("--weights", help="tespit ağırlığı; yolunda 'centernet' geçiyorsa CenterNet, yoksa YOLO")
    ap.add_argument("--tracking-config", default=str(ROOT / "configs/tracking.yaml"))
    ap.add_argument("--skip", nargs="*", choices=ADIMLAR, default=[])
    ap.add_argument("--r2", action="store_true", help="modelin yazdığı denetlenmiş özeti de üret (kredi harcar)")
    a = ap.parse_args(argv)

    from src.common.config import load_config
    from src.report.r1 import build_report, report_name
    try:
        ev, kayitlar = hat(a)
    except (OSError, ValueError) as e:
        print(f"HATA: {e}")
        return 1
    if ev is None:
        print("Hiçbir adım çalışmadı, rapor üretilmedi.")
        return 1
    out = Path(a.out).resolve()
    rapor = out / "rapor"
    rapor.mkdir(exist_ok=True)
    rep = build_report(ev, load_config(ROOT / "configs/report.yaml"))
    ad = report_name(rep["source"])
    yaz(rapor / f"{ad}.json", rep)
    (rapor / f"{ad}.md").write_text(rep["text_tr"], encoding="utf-8")
    n = sum(c["status"] == "BELİRSİZ" for c in rep["claims"])
    print(f"Rapor: {rapor / (ad + '.md')} ({len(rep['claims'])} iddia, {n} belirsiz)")
    hata = any(k["durum"] == "hata" for k in kayitlar)
    if a.r2:
        try:
            calistir("src.report.r2", [str(out / "kanit.json"), "--out", str(rapor)], out / "r2.log")
            print("R2 özeti eklendi.")
        except RuntimeError as e:
            print(f"R2 üretilemedi: {e}")
            hata = True
    return 2 if hata else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
