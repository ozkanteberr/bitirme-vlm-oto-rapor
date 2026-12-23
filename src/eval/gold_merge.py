"""İki kişinin birbirinden habersiz doldurduğu referans formlarını karşılaştırır ve tek referansta birleştirir.

    python -m src.eval.gold_merge karsilastir gold_40_ozkan.json gold_40_eyup.json --out ../gold_40_form/uzlasma
    python -m src.eval.gold_merge tamamla gold_40_uzlasma.json --out refs.jsonl

karsilastir: uyum.md / uyum.json (iki kişinin ne kadar anlaştığı) ve uzlasma.json yazar.
    uzlasma.json formda "Yedeği aç" ile açılır. Anlaşılan bilgiler doludur; anlaşılmayan sayı, bölge, saniye ve
    olay boş bırakılır, iki kişinin yanıtı "Not" alanında yazar. Boş alan dolmadan örnek tamamlanamaz.
tamamla: iki kişinin birlikte bitirdiği dosyayı denetler, src.eval.systems'in okuduğu referans dosyasını yazar.

Uyum yalnızca bağımsız formlardan hesaplanır; görüşmeden sonraki dosyayla yeniden hesaplanmaz.
Bir kişinin yanıtı diğerininkinin yerine kendiliğinden seçilmez.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import sys
from pathlib import Path

from src.common.config import load_config
from src.common.text import tr_lower
from src.eval.gold_form import BOLGELER, denetle, kodlar, olaylar
from src.eval.human_eval import cohen_kappa
from src.eval.systems import Families
from src.report.lexicon import load_lexicon

ROOT = Path(__file__).resolve().parents[2]
SANIYE = 0.5  # ilk/son saniyede bu kadar fark aynı an sayılır; daha geniş aralık yazılır
UZLASMA = "uzlaşma"


def isaret(yazar: str) -> str:
    return f"[{yazar}]"


def oku(yol: Path) -> dict:
    belge = json.loads(yol.read_text(encoding="utf-8"))
    if belge.get("surum") != 1 or "kayitlar" not in belge:
        raise ValueError(f"{yol.name} bir form yedeği değil")
    if not belge.get("yazar", "").strip():
        raise ValueError(f"{yol.name}: yazar adı boş")
    return belge


def sayi_metni(n: dict) -> str:
    if n["kesinlik"] == "sayilamiyor":
        return "sayılamıyor"
    return ("yaklaşık " if n["kesinlik"] == "yaklasik" else "") + str(n["sayi"])


def esle(a: list[dict], b: list[dict], fam: Families) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]:
    """Nesne satırlarını eşler: önce aynı ad, sonra aynı aile (otomobil ile taşıt gibi)."""
    a, b, cift = list(a), list(b), []
    for anahtar in (lambda n: tr_lower(n["ad"]).strip(), lambda n: fam.of_gold(n["ad"])):
        for x in list(a):
            if y := next((y for y in b if anahtar(y) == anahtar(x)), None):
                cift.append((x, y))
                a = [n for n in a if n is not x]
                b = [n for n in b if n is not y]
    return cift, a, b


def sayi_birlestir(x: dict, y: dict, tol: float) -> tuple[int | None, str] | None:
    """Anlaşılan (sayı, kesinlik); anlaşma yoksa None. İki "yaklaşık" sayı yakınsa ortalaması alınır."""
    if x["kesinlik"] != y["kesinlik"]:
        return None
    if x["kesinlik"] == "sayilamiyor" or x["sayi"] == y["sayi"]:
        return x["sayi"], x["kesinlik"]
    if x["kesinlik"] == "yaklasik" and abs(x["sayi"] - y["sayi"]) <= tol * max(x["sayi"], y["sayi"]):
        return round((x["sayi"] + y["sayi"]) / 2), "yaklasik"
    return None


def nesne_birlestir(x: dict, y: dict, video: bool, tol: float, ya: str, yb: str) -> tuple[dict, list[str]]:
    n, fark = copy.deepcopy(x), []

    def not_et(ne, p, q):
        fark.append(f"{x['ad']}, {ne}: {ya} {p} / {yb} {q}")

    if tr_lower(x["ad"]).strip() != tr_lower(y["ad"]).strip():
        not_et("tür adı", x["ad"], y["ad"])
        n["ad"], n["diger"] = "", False
    if ortak := sayi_birlestir(x, y, tol):
        n["sayi"], n["kesinlik"] = ortak
    else:
        not_et("sayı", sayi_metni(x), sayi_metni(y))
        n["sayi"], n["kesinlik"] = None, "kesin"
    if set(x["bolgeler"]) != set(y["bolgeler"]):
        not_et("bölge", *(", ".join(r for r in BOLGELER if r in z["bolgeler"]) for z in (x, y)))
        n["bolgeler"] = []
    if bool(x.get("onemli")) != bool(y.get("onemli")):
        not_et("önemli mi", *("evet" if z.get("onemli") else "hayır" for z in (x, y)))
        n["onemli"] = False
    if video:
        for k, ad, sec in (("ilk_s", "ilk saniye", min), ("son_s", "son saniye", max)):
            if abs(x[k] - y[k]) <= SANIYE + 1e-9:
                n[k] = sec(x[k], y[k])
            else:
                not_et(ad, x[k], y[k])
                n[k] = None
        if x.get("ayni_anda") != y.get("ayni_anda"):
            not_et("aynı anda en çok", *(z.get("ayni_anda") or "boş" for z in (x, y)))
            n["ayni_anda"] = None
        if (x.get("hareket") or "").strip() != (y.get("hareket") or "").strip():
            not_et("hareket", *((z.get("hareket") or "").strip() or "boş" for z in (x, y)))
            n["hareket"] = ""
    return n, fark


def ornek_birlestir(x: dict, y: dict, video: bool, fam: Families, tol: float, ya: str, yb: str) -> tuple[dict, dict]:
    """(uzlaşma kaydı, ölçümler)"""
    fark, nesneler = [], []
    cift, yalniz_a, yalniz_b = esle(x["nesneler"], y["nesneler"], fam)
    for p, q in cift:
        n, f = nesne_birlestir(p, q, video, tol, ya, yb)
        nesneler.append(n)
        fark += f
    for tek, yazan in ((yalniz_a, ya), (yalniz_b, yb)):
        for n in tek:
            fark.append(f"{n['ad']}: yalnızca {yazan} yazdı ({sayi_metni(n)}). Kalacaksa sayıyı yaz, kalmayacaksa sil")
            nesneler.append({**copy.deepcopy(n), "sayi": None, "kesinlik": "kesin"})
    olay = x["olay"]
    if video and x["olay"] != y["olay"]:
        ad = {**olaylar(), "belirlenemiyor": "belirlenemiyor"}
        fark.append(f"Olay: {ya} {ad[x['olay']]} / {yb} {ad[y['olay']]}")
        olay = ""
    sahne = x["sahne"].strip()
    if sahne != y["sahne"].strip():
        sahne = f"{isaret(ya)} {sahne}\n{isaret(yb)} {y['sahne'].strip()}"

    def birlesim(alan, anahtar):
        out = []
        for r in x.get(alan, []) + y.get(alan, []):
            if tr_lower(r[anahtar]).strip() not in {tr_lower(o[anahtar]).strip() for o in out}:
                out.append(copy.deepcopy(r))
        return out

    kayit = {"sahne": sahne, "olay": olay, "nesneler": nesneler, "gozlemler": birlesim("gozlemler", "metin"),
             "belirsizler": birlesim("belirsizler", "konu"), "not": "\n".join(fark), "tamam": False}
    kesin = [(p["sayi"], q["sayi"]) for p, q in cift if p["kesinlik"] == q["kesinlik"] == "kesin"]
    olcum = {
        "eslesen": len(cift), "a": len(x["nesneler"]), "b": len(y["nesneler"]),
        "onemli_a": sum(bool(n.get("onemli")) for n in x["nesneler"]),
        "onemli_b": sum(bool(n.get("onemli")) for n in y["nesneler"]),
        "onemli_ortak": sum(bool(p.get("onemli") and q.get("onemli")) for p, q in cift),
        "sayi_anlasan": sum(sayi_birlestir(p, q, tol) is not None for p, q in cift),
        "kesin": kesin,
        "bolge": [len(set(p["bolgeler"]) & set(q["bolgeler"])) / len(set(p["bolgeler"]) | set(q["bolgeler"])) for p, q in cift],
        "saniye": [abs(p[k] - q[k]) for p, q in cift for k in ("ilk_s", "son_s")] if video else [],
        "olay": (x["olay"], y["olay"]) if video else None, "fark": len(fark)}
    return kayit, olcum


def ozet(olcumler: dict[str, dict]) -> dict:
    v = list(olcumler.values())
    top = lambda k: sum(o[k] for o in v)
    oran = lambda a, b: a / b if b else None
    kesin = [p for o in v for p in o["kesin"]]
    bolge = [p for o in v for p in o["bolge"]]
    saniye = [p for o in v for p in o["saniye"]]
    olay = [o["olay"] for o in v if o["olay"]]
    return {
        "ornek": len(v), "video": len(olay), "eslesen_nesne": top("eslesen"),
        "nesne_uyumu": oran(2 * top("eslesen"), top("a") + top("b")),
        "onemli_nesne_uyumu": oran(2 * top("onemli_ortak"), top("onemli_a") + top("onemli_b")),
        "sayi_uyumu": oran(top("sayi_anlasan"), top("eslesen")),
        "kesin_sayi_cifti": len(kesin),
        "kesin_sayi_ortalama_fark": statistics.mean(abs(a - b) for a, b in kesin) if kesin else None,
        "bolge_ortusmesi": statistics.mean(bolge) if bolge else None,
        "saniye_ortanca_fark": statistics.median(saniye) if saniye else None,
        "olay": cohen_kappa([a for a, _ in olay], [b for _, b in olay]) if olay else None}


def markdown(o: dict, ya: str, yb: str, atlanan: dict[str, str], olcumler: dict[str, dict]) -> str:
    y = lambda x: "–" if x is None else "%" + f"{100 * x:.1f}".replace(".", ",")
    s = lambda x: "–" if x is None else f"{x:.2f}".replace(".", ",")
    e = o["olay"] or {"agreement": None, "kappa": None}
    lines = [f"# Referans formlarında uyum: {ya} ve {yb}", "",
             f"{o['ornek']} örnek karşılaştırıldı ({o['video']} video).", "",
             "| Ölçü | Değer |", "|---|---:|",
             f"| Nesne türlerinde uyum (iki kişinin de yazdığı) | {y(o['nesne_uyumu'])} |",
             f"| Önemli işaretlenen nesnelerde uyum | {y(o['onemli_nesne_uyumu'])} |",
             f"| Ortak nesnelerde sayının uyması | {y(o['sayi_uyumu'])} |",
             f"| İkisi de “kesin” dediğinde sayıların ortalama farkı ({o['kesin_sayi_cifti']} çift) | {s(o['kesin_sayi_ortalama_fark'])} |",
             f"| Bölgelerin ortalama örtüşmesi | {y(o['bolge_ortusmesi'])} |",
             f"| İlk/son saniyede ortanca fark | {s(o['saniye_ortanca_fark'])} |",
             f"| Olayda aynı yanıt | {y(e['agreement'])} |", f"| Olayda Cohen κ | {s(e['kappa'])} |", "",
             "Sayılar görüşmeden önceki bağımsız formlardan hesaplandı. Sahne özetleri serbest metin olduğu için ölçülmedi.",
             "", "| Örnek | Konuşulacak fark |", "|---|---:|", *(f"| {k} | {m['fark']} |" for k, m in olcumler.items())]
    if atlanan:
        lines += ["", "Karşılaştırılmayan örnekler:", "", *(f"- {k}: {n}" for k, n in atlanan.items())]
    return "\n".join(lines) + "\n"


def karsilastir(a_yol: Path, b_yol: Path, out: Path) -> int:
    a, b = oku(a_yol), oku(b_yol)
    ya, yb = a["yazar"].strip(), b["yazar"].strip()
    if tr_lower(ya) == tr_lower(yb):
        raise ValueError(f"İki formun yazarı da {ya}; karşılaştırma iki ayrı kişinin formunu ister")
    if (hedef := out / "uzlasma.json").exists():
        raise FileExistsError(f"{hedef} var; üzerinde çalışılmış olabilir, yeni bir --out seçin")
    fam = Families(load_lexicon(str(ROOT / "configs/classes_tr.yaml")))
    tol = load_config(ROOT / "configs/system_evaluation.yaml")["approx_tolerance"]
    denetim = {ya: denetle(a), yb: denetle(b)}
    kayitlar, olcumler, atlanan = {}, {}, {}
    for k, i in kodlar().items():
        neden = [f"{y} tamamlamadı" if k in eksik else f"{y}: " + ", ".join(sorun[k])
                 for y, (sorun, eksik) in denetim.items() if k in eksik or k in sorun]
        if neden:
            atlanan[k] = "; ".join(neden)
            continue
        kayitlar[k], olcumler[k] = ornek_birlestir(a["kayitlar"][k], b["kayitlar"][k], not i.startswith("vrsbench/"),
                                                   fam, tol, ya, yb)
    if not kayitlar:
        raise ValueError("İki formda da tamamlanmış ortak örnek yok")
    o = ozet(olcumler)
    out.mkdir(parents=True, exist_ok=True)
    kaynak = {y: hashlib.sha256(p.read_bytes()).hexdigest() for y, p in ((ya, a_yol), (yb, b_yol))}
    (out / "uyum.json").write_text(json.dumps({"formlar_sha256": kaynak, "ozet": o, "ornekler": olcumler, "atlanan": atlanan},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    metin = markdown(o, ya, yb, atlanan, olcumler)
    (out / "uyum.md").write_text(metin, encoding="utf-8")
    hedef.write_text(json.dumps({"surum": 1, "yazar": UZLASMA, "yazarlar": [ya, yb], "kayitlar": kayitlar},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    print(metin)
    print(f"Uzlaşma dosyası: {hedef}\nFormda kendi yedeğinizi aldıktan sonra “Yedeği aç” ile açın.")
    return 0


def tamamla(yol: Path, out: Path) -> int:
    belge = oku(yol)
    if not belge.get("yazarlar"):
        raise ValueError(f"{yol.name} uzlaşma dosyası değil; önce karsilastir komutunu kullanın")
    sorun, eksik = denetle(belge)
    for k, r in belge["kayitlar"].items():
        if r.get("tamam") and any(isaret(y) in r["sahne"] for y in belge["yazarlar"]):
            sorun.setdefault(k, []).append("sahne özetinde iki metin duruyor, tek metne indirin")
    ids, n = kodlar(), 0
    with out.open("w", encoding="utf-8") as f:
        for k, i in ids.items():
            if k in sorun or k in eksik:
                continue
            kayit = {a: v for a, v in belge["kayitlar"][k].items() if a != "not"}
            f.write(json.dumps({"id": i, "kod": k, "yazar": UZLASMA, "yazarlar": belge["yazarlar"], **kayit}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n}/{len(ids)} örnek yazıldı: {out}")
    for k, s in sorun.items():
        print(f"  {k}: " + "; ".join(s))
    if eksik:
        print("  tamamlanmayan:", ", ".join(eksik))
    return 1 if sorun or eksik else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="İki referans formunu karşılaştırır ve birleştirir.")
    alt = ap.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("karsilastir")
    k.add_argument("a", type=Path)
    k.add_argument("b", type=Path)
    k.add_argument("--out", type=Path, required=True)
    t = alt.add_parser("tamamla")
    t.add_argument("dosya", type=Path)
    t.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        return karsilastir(a.a, a.b, a.out) if a.komut == "karsilastir" else tamamla(a.dosya, a.out)
    except (OSError, ValueError) as e:
        print(f"HATA: {e}")
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
