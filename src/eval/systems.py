"""S1–S5 sistem sürümlerini referans raporlarla karşılaştırır (araştırma soruları 1, 3 ve 4).

    python -m src.eval.systems --system S1=<kanit>/S1 --system S2=<kanit>/S2 ... --system S5=<kanit>/S5 \
        --gold refs.jsonl --out outputs/sistemler

--system : o sürümün kanıt dosyaları (evidence.json). Raporlar burada R1 ile üretilir; model çağrılmaz.
--gold   : python -m src.eval.gold_merge tamamla <uzlaşma>.json --out refs.jsonl çıktısı (tek kişinin formu için: gold_form kontrol).

Çıktılar (--out):
    raporlar/<sürüm>/      üretilen raporlar (src.eval.human_eval hazirla bu klasörleri alır)
    nesneler.csv           örnek ve nesne bazında ne oldu (hata incelemesi için)
    sonuc.json, tablo.md   sürümlerin sonuçları ve aralarındaki farklar

Ne ölçülür, ne ölçülmez:
- Nesneler ailelere ayrılır (otomobil, kamyon, "araç" -> taşıt). Referans "7 taşıt", sistem "5 otomobil,
  2 kamyonet" derse sayı doğrudur. Tür karışıklığı bu ölçümde görünmez.
- Yalnızca raporun BELİRLİ yazdığı bilgi sistemin iddiası sayılır. BELİRSİZ ne doğru ne yanlıştır, ayrı sayılır.
  Hiç sayı vermeyen sistemin hatası da olmaz; bu yüzden hata, sayı verme oranıyla birlikte okunmalıdır.
- Referansta olmayan nesne kesin hata değildir: referansı yazan kişi önemsiz bulup yazmamış olabilir.
- "Diğer gözlemler" ve sahne özetinin doğruluğu serbest metindir, insan değerlendirmesine kalır.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.config import load_config
from src.common.io import read_jsonl
from src.common.text import tr_lower
from src.eval.gold_form import BELIRSIZ_OLAY
from src.evidence.export_records import caption_sha
from src.report.lexicon import _COMPOUND, Lexicon, load_lexicon, norm_class
from src.report.r1 import build_report, report_name

ROOT = Path(__file__).resolve().parents[2]
# Sürümün içermesi gereken modüller. Olay ve takip yalnızca videoda çalışır.
MODULES = {"S1": {"captioning"}, "S2": {"captioning"}, "S3": {"captioning", "events"},
           "S4": {"captioning", "events", "detection"}, "S5": {"captioning", "events", "detection", "tracking"}}
SAME_CAPTION = ("S2", "S3", "S4", "S5")
PAIRS = (("S1", "S2"), ("S2", "S3"), ("S3", "S4"), ("S4", "S5"), ("S2", "S5"))

# ad -> (tablodaki başlık, yüzde mi, yüksek değer iyi mi; None: yönü yok)
METRICS = {
    "nesne_kapsami": ("Önemli nesnelerin raporda bulunma oranı", True, True),
    "referansta_olmayan": ("Rapor başına referansta olmayan nesne", False, False),
    "sayi_dogru": ("Sayısı doğru verilen nesne oranı", True, True),
    "sayi_yanlis": ("Sayısı yanlış verilen nesne oranı", True, False),
    "sayi_belirsiz": ("Sayısı BELİRSİZ yazılan nesne oranı", True, None),
    "sayi_verilmedi": ("Sayısı hiç verilmeyen nesne oranı", True, None),
    "sayi_hatasi": ("Verilen sayılarda ortalama hata (nesne)", False, False),
    "fazla_sayim": ("Videoda nesne türü başına fazladan sayılan nesne (BELİRSİZ yazılanlar dahil)", False, False),
    "ayni_anda_hatasi": ("Aynı anda görülen sayıda ortalama hata (nesne)", False, False),
    "bolge_uyumu": ("Bölge uyumu (kesişim / birleşim)", True, True),
    "zaman_hatasi": ("İlk ve son görülme anında ortalama hata (sn)", False, False),
    "olay_dogru": ("Olayı doğru yazılan video oranı", True, True),
    "olay_yanlis": ("Olayı yanlış yazılan video oranı", True, False),
}


# ---------------------------------------------------------------- nesne aileleri

# Nesnenin olmadığını söyleyen ifadeler: "hiçbir taşıt ...", "... araba bulunmayan otopark", "araç yok".
_NEG_BEFORE = re.compile(r"(?<!\w)hiç(?:bir)?\s+(?:\w+\s+){0,2}$")
_NEG_AFTER = re.compile(r"[^,;]{0,25}?(?<!\w)(?:yok(?:tur)?|(?:bulun|görül|görün)m(?:[uüı]yor|[ae]mak|[ae]mek|[ae]d[ıi]|[ae]y)\w*)(?!\w)")


def _plain(text: str) -> str:
    return tr_lower(text).replace("â", "a").strip()


def _variants(name: str) -> set[str]:
    """Sayı aramasında kullanılacak kökler: 'üst geçit' -> {'üst geçit', 'üst geçid'}."""
    w = re.sub(r"(?<=\w{3})s?[ıiuü]$", "", tr_lower(name)) if " " in name else tr_lower(name)
    return {w, w[:-1] + {"ç": "c", "k": "ğ", "t": "d", "p": "b"}.get(w[-1], w[-1])}


def _stem(name: str) -> str:
    """Türkçe ekler gelince değişen sonları kapsayan arama kalıbı: 'ağaç' -> 'ağa[cç]', 'üst geçit' -> 'üst geçi[dt]'."""
    s = _plain(name)
    if " " in s:  # ad tamlaması: "tenis kortu" -> "tenis kort"
        s = re.sub(r"(?<=\w{3})s?[ıiuü]$", "", s)
    soft = {"ç": "[cç]", "c": "[cç]", "k": "[kğ]", "t": "[dt]", "p": "[bp]"}
    return re.escape(s[:-1]) + soft.get(s[-1], re.escape(s[-1])) if s else s


class Families:
    """Sınıf adlarını, betimleme sözcüklerini ve formdaki adları ortak nesne ailelerine bağlar.

    Aileler configs/classes_tr.yaml > caption_terms'ten kurulur; rapor üreticinin betimleme ile
    tespiti karşılaştırırken kullandığı gruplarla aynıdır.
    """

    def __init__(self, lex: Lexicon):
        self.lex = lex
        groups: list[set[str]] = []
        for _, covers in lex.terms:
            hit = [g for g in groups if g & covers]
            groups = [g for g in groups if not g & covers] + [set(covers).union(*hit)]
        for cls, tr in lex.objects.items():  # listede olmayan sınıflar: aynı Türkçe ad, aynı aile
            if not any(cls in g for g in groups):
                same = next((g for g in groups if any(lex.objects.get(c) == tr for c in g)), None)
                if same is None:
                    groups.append({cls})
                else:
                    same.add(cls)
        names = set(lex.objects.values())
        self.by_class: dict[str, str] = {}
        for g in groups:
            words = [w for w, covers in lex.terms if covers <= g and w in names]
            widest = max((len(c) for w, c in lex.terms if w in words), default=0)
            best = [w for w, c in lex.terms if w in words and len(c) == widest]
            name = max(best, key=len) if best else lex.objects[sorted(g)[0]]
            self.by_class.update(dict.fromkeys(g, name))
        self.by_name = {tr: self.by_class[c] for c, tr in lex.objects.items()}
        patterns = {re.escape(w): self.by_class[min(covers)] for w, covers in lex.terms}
        for tr, fam in self.by_name.items():
            patterns.setdefault(_stem(tr), fam)
        # Rapor üretici yalnızca caption_terms'teki sayıları denetler; "iki üst geçit" de okurun gördüğü bir sayıdır.
        known = {w for w, _ in lex.terms}
        extra = {(w, frozenset([c])) for c, tr in lex.objects.items() for w in _variants(tr)
                 if not any(c in covers for _, covers in lex.terms) and w not in known}
        self.counter = copy.copy(lex)
        self.counter.terms = sorted([*lex.terms, *extra], key=lambda x: (-len(x[0]), x[0]))
        # Uzun ifade önce: "yüzme havuzu" bulununca içindeki sözcükler ayrıca aranmaz.
        self.patterns = [(self._compile(p), f) for p, f in sorted(patterns.items(), key=lambda x: -len(x[0]))]

    @staticmethod
    def _compile(stem: str) -> re.Pattern:
        # "aracılığıyla", "insansız", "insanlık", "kişisel" nesne bildirmez; "yaya geçidi" yaya değildir.
        return re.compile(rf"(?<!\w){stem}(?!ılığ|s[ıiuü]z|sel)(?:l[ae]r)?"
                          rf"(?:(?:[ıiuüaeynsdtm]|l[ae](?!r)|l[ıiuü](?!k))\w{{0,6}})?(?!\w){_COMPOUND}")

    def of_class(self, cls: str) -> str:
        return self.by_class.get(norm_class(cls), norm_class(cls))

    def mentions(self, text: str) -> set[str]:
        """Metinde var olduğu söylenen nesne aileleri. Nesnenin olmadığını söyleyen ifadeler sayılmaz."""
        found = set()
        for sent in re.split(r"(?<=[.!?;])\s+", _plain(text)):
            sent = re.sub(r"(?<!\w)yayan(?!\w)", "#", sent)  # "duman yayan baca" yaya değildir
            for pat, fam in self.patterns:
                hits = list(pat.finditer(sent))
                if any(not _NEG_BEFORE.search(sent[:m.start()]) and not _NEG_AFTER.match(sent[m.end():]) for m in hits):
                    found.add(fam)
                for m in hits:  # aynı yer daha kısa bir adla ikinci kez bulunmasın
                    sent = sent[:m.start()] + "#" * len(m.group(0)) + sent[m.end():]
        return found

    def counts(self, text: str) -> dict[str, int]:
        """Metindeki kesin sayılar, aile başına. "Solda iki, sağda üç uçak" -> 5.

        Aynı cümledeki sayılar toplanır. Sonraki cümleler çoğunlukla aynı nesneleri yeniden anlattığı
        için cümleler toplanmaz, en büyüğü alınır. "Her iki uçak", "bu iki uçak" yeni nesne bildirmez.
        """
        low, out = tr_lower(text), defaultdict(lambda: defaultdict(int))
        for m in self.counter.caption_counts(text):
            before = low[:m["pos"]]
            if not re.search(r"(?<!\w)(?:her|bu|şu|diğer)\s+$", before):
                sentence = len(re.findall(r"[.!?;]\s", before))
                out[self.by_class[min(m["covers"])]][sentence] += m["count"]
        return {f: max(by.values()) for f, by in out.items()}

    def of_gold(self, name: str) -> str:
        """Formdaki ad. "Diğer" ile yazılan ad sözlükte yoksa kendi başına bir ailedir."""
        name = tr_lower(name).strip()
        if name in self.by_name:
            return self.by_name[name]
        hit = self.mentions(name)
        return hit.pop() if len(hit) == 1 else name

    def says(self, text: str, family: str) -> bool:
        if family in self.mentions(text):
            return True
        if family in self.by_name.values():
            return False
        single = re.sub(r"l[ae]r[ıi]?$", "", family)
        return bool(self._compile(_stem(single)).search(_plain(text)))


# ---------------------------------------------------------------- rapor ve referansı ortak biçime getirme


def read_report(rep: dict, fam: Families) -> dict:
    """Raporun nesne ailesi başına söyledikleri ve olay bilgisi."""
    objs: dict[str, dict] = {}

    def get(f):
        return objs.setdefault(f, {"kesin": None, "ham": None, "belirsiz": False, "var": False, "kaynak": None,
                                   "ayni_anda": None, "bolgeler": set(), "ilk": None, "son": None})

    # Betimleme cümle cümle iddiadır; yalnızca BELİRLİ cümleler sistemin söylediği sayılır.
    scenes = [c for c in rep["claims"] if c["kind"] == "scene" and "caption" in (c.get("value") or {})]
    caption = " ".join(c["value"]["caption"] for c in scenes)
    stated = " ".join(c["value"]["caption"] for c in scenes if c["status"] == "BELİRLİ")
    event, peaks, counted, unverified = None, defaultdict(list), defaultdict(list), set()
    for c in rep["claims"]:
        sure, v = c["status"] == "BELİRLİ", c.get("value") or {}
        if c["kind"] == "event":
            event = {"label": v.get("label"), "belirsiz": not sure}
        elif c["kind"] == "count" and "caption_counts" in v:
            unverified |= set(fam.counts(c["text_tr"]))
        elif "class" not in c:
            continue
        elif c["kind"] == "count" and "count" in v:
            counted[fam.of_class(c["class"])].append((v["count"], sure))
        elif c["kind"] == "count" and not sure:
            pass  # düşük güvenli "aynı anda" sayısı raporda kesin bilgi değildir
        elif c["kind"] == "count":
            peaks[fam.of_class(c["class"])].append(v["max_in_frame"])
        elif sure:
            o = get(fam.of_class(c["class"]))
            o["var"] = True
            if c["kind"] == "location":
                o["bolgeler"] |= set(v["by_region"])
            elif c["kind"] == "time":
                o["ilk"] = v["start_s"] if o["ilk"] is None else min(o["ilk"], v["start_s"])
                o["son"] = v["end_s"] if o["son"] is None else max(o["son"], v["end_s"])

    for f, rows in counted.items():
        o, total = get(f), sum(n for n, _ in rows)
        o["ham"], o["kaynak"] = total, "model"
        if all(sure for _, sure in rows):
            o["kesin"] = total
            o["var"] = o["var"] or total > 0
        else:  # ailedeki bir türün sayısı belirsizse toplam da kesin değildir
            o["belirsiz"] = True
            o["var"] = o["var"] or any(sure and n for n, sure in rows)
    for f, ns in peaks.items():
        get(f)["var"] = True
        if len(ns) == 1:  # farklı türlerin en yüksek anları ayrı karelerde olabilir, toplanmaz
            objs[f]["ayni_anda"] = ns[0]

    numbers = fam.counts(caption)
    sure_numbers = fam.counts(stated)
    for f in fam.mentions(stated) | set(sure_numbers):
        get(f)["var"] = True
    for f, n in numbers.items():
        o = get(f)
        if o["kaynak"] is None:  # modülün sayısı varsa betimlemedeki sayı kullanılmaz
            o["ham"], o["kaynak"] = sure_numbers.get(f, n), "betimleme"
            if f in sure_numbers and f not in unverified:
                o["kesin"] = sure_numbers[f]
            else:
                o["belirsiz"] = True
    return {"nesneler": objs, "olay": event, "sahne": stated}


def read_gold(row: dict, fam: Families) -> dict:
    objs: dict[str, dict] = {}
    for n in row.get("nesneler", []):
        o = objs.setdefault(fam.of_gold(n["ad"]), {"adlar": [], "sayi": 0, "kesinlik": "kesin", "bolgeler": set(),
                                                   "onemli": False, "ilk": None, "son": None, "ayni_anda": None})
        o["adlar"].append(n["ad"])
        o["bolgeler"] |= set(n.get("bolgeler") or [])
        o["onemli"] |= bool(n.get("onemli"))
        o["ayni_anda"] = n.get("ayni_anda") if len(o["adlar"]) == 1 else None
        if n["kesinlik"] == "sayilamiyor" or o["sayi"] is None:
            o["sayi"], o["kesinlik"] = None, "sayilamiyor"
        else:
            o["sayi"] += n["sayi"]
            if n["kesinlik"] == "yaklasik":
                o["kesinlik"] = "yaklasik"
        for k, src, pick in (("ilk", "ilk_s", min), ("son", "son_s", max)):
            if n.get(src) is not None:
                o[k] = n[src] if o[k] is None else pick(o[k], n[src])
    texts = [row.get("sahne", ""), *(g.get("metin", "") for g in row.get("gozlemler", []))]
    return {"nesneler": objs, "olay": row.get("olay") or None, "metin": " . ".join(texts)}


# ---------------------------------------------------------------- bir örneğin puanlanması


def score_sample(rep: dict, gold: dict, fam: Families, tolerance: float) -> tuple[dict, list[dict]]:
    """({ölçü: (pay, payda)}, nesne satırları). Sistem sonucu, payların toplamı / paydaların toplamıdır."""
    r, video = read_report(rep, fam), rep["source"]["media_type"] == "video"
    m: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    rows = []

    def add(name, num, den=1):
        m[name][0] += num
        m[name][1] += den

    for f, g in gold["nesneler"].items():
        o = r["nesneler"].get(f) or {}
        present = bool(o.get("var")) or fam.says(r["sahne"], f)
        if g["onemli"]:
            add("nesne_kapsami", present)
        row = {"nesne": f, "referans_adlari": ", ".join(g["adlar"]), "onemli": g["onemli"], "raporda_var": present,
               "referans_sayi": g["sayi"], "referans_kesinlik": g["kesinlik"], "rapor_sayi": o.get("kesin"),
               "belirsiz_ham_sayi": o.get("ham") if o.get("belirsiz") else None, "sayi_kaynagi": o.get("kaynak")}
        if g["sayi"] is not None:
            # Videoda betimleme tek bir anı da anlatıyor olabilir: toplam ya da aynı anda görülen sayı kabul edilir.
            truth = [g["sayi"]]
            if video and o.get("kaynak") == "betimleme" and g["ayni_anda"] is not None:
                truth.append(g["ayni_anda"])
            allowed = tolerance if g["kesinlik"] == "yaklasik" else 0.0
            if o.get("kesin") is not None:
                err = min(abs(o["kesin"] - t) for t in truth)
                ok = any(abs(o["kesin"] - t) <= allowed * t for t in truth)
                row["durum"], row["hata"] = "doğru" if ok else "yanlış", err
                add("sayi_hatasi", err)
            else:
                row["durum"] = "belirsiz" if o.get("belirsiz") else "sayı yok"
            for name, state in (("sayi_dogru", "doğru"), ("sayi_yanlis", "yanlış"), ("sayi_belirsiz", "belirsiz"),
                                ("sayi_verilmedi", "sayı yok")):
                add(name, row["durum"] == state)
            if video and o.get("ham") is not None:
                row["fazla"] = max(0, o["ham"] - max(truth))
                add("fazla_sayim", row["fazla"])
        if video and o.get("ayni_anda") is not None and g["ayni_anda"] is not None:
            add("ayni_anda_hatasi", abs(o["ayni_anda"] - g["ayni_anda"]))
        if o.get("bolgeler") and g["bolgeler"]:
            row["bolge_uyumu"] = len(o["bolgeler"] & g["bolgeler"]) / len(o["bolgeler"] | g["bolgeler"])
            add("bolge_uyumu", row["bolge_uyumu"])
        for k in ("ilk", "son"):
            if o.get(k) is not None and g[k] is not None:
                row[f"{k}_hata_sn"] = round(abs(o[k] - g[k]), 2)
                add("zaman_hatasi", abs(o[k] - g[k]))
        rows.append(row)

    extra = sorted(f for f, o in r["nesneler"].items()
                   if o["var"] and f not in gold["nesneler"] and not fam.says(gold["metin"], f))
    add("referansta_olmayan", len(extra))
    rows += [{"nesne": f, "durum": "referansta yok", "raporda_var": True, "rapor_sayi": r["nesneler"][f]["kesin"]}
             for f in extra]

    if video and gold["olay"] and gold["olay"] != BELIRSIZ_OLAY:
        e = r["olay"] or {"label": None, "belirsiz": True}
        said = e["label"] is not None and not e["belirsiz"]
        same = e["label"] is not None and e["label"].lower() == gold["olay"].lower()
        add("olay_dogru", said and same)
        add("olay_yanlis", said and not same)
        rows.append({"nesne": "(olay)", "referans_adlari": gold["olay"], "raporda_var": said, "rapor_sayi": e["label"],
                     "durum": ("doğru" if same else "yanlış") if said else "belirsiz" if e["label"] else "olay yok"})
    return {k: tuple(v) for k, v in m.items()}, rows


# ---------------------------------------------------------------- sürümlerin sonucu ve farkları


def _table(scores: list[dict]) -> np.ndarray:
    """[örnek, ölçü, (pay, payda)]"""
    return np.array([[s.get(k, (0.0, 0.0)) for k in METRICS] for s in scores], dtype=float).reshape(-1, len(METRICS), 2)


def _ratio(t: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(t[..., 1] > 0, t[..., 0] / t[..., 1], np.nan)


def summarize(scores: list[dict]) -> dict:
    total = _table(scores).sum(axis=0)
    return {k: {"deger": None if np.isnan(v) else float(v), "n": int(n)}
            for k, v, n in zip(METRICS, _ratio(total), total[:, 1])}


def compare(a: list[dict], b: list[dict], n_boot: int, seed: int) -> dict:
    """b - a farkı ve örnekler yeniden çekilerek bulunan %95 aralığı. İki sürüm aynı örneklerde ölçülür."""
    ta, tb = _table(a), _table(b)
    idx = np.random.default_rng(seed).integers(0, len(ta), size=(n_boot, len(ta)))
    diff = _ratio(tb.sum(axis=0)) - _ratio(ta.sum(axis=0))
    boot = _ratio(tb[idx].sum(axis=1)) - _ratio(ta[idx].sum(axis=1))
    out = {}
    for i, k in enumerate(METRICS):
        ok = boot[~np.isnan(boot[:, i]), i]
        if np.isnan(diff[i]) or not len(ok):
            continue
        lo, hi = np.percentile(ok, [2.5, 97.5])
        out[k] = {"fark": float(diff[i]), "alt": float(lo), "ust": float(hi)}
    return out


# ---------------------------------------------------------------- dosyalar


def load_evidence(folder: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(folder.glob("*.json")):
        ev = json.loads(p.read_text(encoding="utf-8"))
        if "source" not in ev:  # _kanit_listesi.json
            continue
        key = f"{ev['source']['dataset']}/{ev['source']['id']}"
        if key in out:
            raise ValueError(f"{folder}: {key} iki kez var")
        out[key] = ev
    return out


def check_inputs(systems: dict[str, dict[str, dict]], ids: list[str]) -> None:
    """Sürümler aynı örnekleri, doğru modülleri ve (S2-S5) aynı betimlemeyi içermeli."""
    problems = []
    for name, evs in systems.items():
        if missing := [i for i in ids if i not in evs]:
            problems.append(f"{name}: {len(missing)} örneğin kanıt dosyası yok, ör. {missing[:3]}")
            continue
        for i in ids:
            want = MODULES.get(name)
            have = {m["name"] for m in evs[i]["modules"]}
            if want and evs[i]["source"]["media_type"] != "video":
                want = want - {"events", "tracking"}
            if want and have != want:
                problems.append(f"{name}: {i} modülleri {sorted(have)}, beklenen {sorted(want)}")
    same = [s for s in SAME_CAPTION if s in systems]
    if not problems:
        for i in ids:
            if len({caption_sha(systems[s][i]) for s in same}) > 1:
                problems.append(f"{i}: betimleme {', '.join(same)} arasında aynı değil")
    if problems:
        more = f"\n... ve {len(problems) - 10} sorun daha" if len(problems) > 10 else ""
        raise ValueError("Sürümler karşılaştırılamaz:\n" + "\n".join(problems[:10]) + more)


def _fmt(x: float | None, pct: bool, sign: bool = False) -> str:
    if x is None:
        return "–"
    text = f"{100 * x if pct else x:{'+' if sign else ''}.{1 if pct else 2}f}".replace(".", ",")
    return ("%" + text if not sign else text + " puan") if pct else text


def to_markdown(result: dict) -> str:
    lines = ["# Sistem sürümlerinin karşılaştırması", ""]
    for group, g in result["gruplar"].items():
        names = list(g["sonuc"])
        lines += [f"## {group} ({g['n_ornek']} örnek)", "", "| Ölçü | " + " | ".join(names) + " |",
                  "|---|" + "---|" * len(names)]
        for k, (title, pct, _) in METRICS.items():
            cells = [g["sonuc"][s][k] for s in names]
            if any(c["n"] for c in cells):
                lines.append(f"| {title} | " + " | ".join(
                    _fmt(c["deger"], pct) + (f" (n={c['n']})" if c["n"] else "") for c in cells) + " |")
        lines.append("")
        for pair, diffs in g["farklar"].items():
            clear = [(k, d) for k, d in diffs.items() if d["alt"] > 0 or d["ust"] < 0]
            lines.append(f"**{pair}:** " + ("; ".join(
                f"{METRICS[k][0]} "
                f"{_fmt(d['fark'], METRICS[k][1], True)} "
                f"[{_fmt(d['alt'], METRICS[k][1], True)}, {_fmt(d['ust'], METRICS[k][1], True)}]"
                for k, d in clear) if clear else "aralığı sıfırı içermeyen fark yok."))
            lines.append("")
    lines += ["n: ölçünün hesaplandığı nesne, video veya rapor sayısı; sürümler arasında değişebilir.",
              "Köşeli parantez: örnekler yeniden çekilerek bulunan %95 aralığı. Yalnızca sıfırı içermeyen farklar yazıldı; "
              "hepsi sonuc.json içinde. Çok sayıda fark birlikte bakıldığı için bir ikisi rastlantı olabilir."]
    return "\n".join(lines) + "\n"


def run(systems: dict[str, Path], gold_path: Path, out: Path, cfg: dict) -> dict:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} boş değil; eski sonuçların üzerine yazılmaz")
    report_cfg = load_config(ROOT / cfg["report_config"])
    lex = load_lexicon(str(ROOT / report_cfg["classes"]))
    fam = Families(lex)
    if not gold_path.exists():
        raise ValueError(f"{gold_path} bulunamadı")
    rows = list(read_jsonl(gold_path))
    gold = {r["id"]: read_gold(r, fam) for r in rows}
    if not gold or len(gold) != len(rows):
        raise ValueError("Referans dosyası boş veya aynı örnek iki kez var (iki yazarın formu birleştirilmemiş olabilir)")
    ids = sorted(gold)
    evidence = {s: load_evidence(Path(p)) for s, p in systems.items()}
    check_inputs(evidence, ids)

    scores: dict[str, dict[str, dict]] = {}
    details, media = [], {}
    for s, evs in evidence.items():
        folder = out / "raporlar" / s
        folder.mkdir(parents=True)
        scores[s] = {}
        for i in ids:
            rep = build_report(evs[i], report_cfg, lex)
            media[i] = rep["source"]["media_type"]
            stem = folder / report_name(rep["source"])
            Path(f"{stem}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            Path(f"{stem}.md").write_text(rep["text_tr"], encoding="utf-8")
            scores[s][i], found = score_sample(rep, gold[i], fam, cfg["approx_tolerance"])
            details += [{"surum": s, "ornek": i, **r} for r in found]

    groups = {"Bütün örnekler": ids, "Görüntüler": [i for i in ids if media[i] == "image"],
              "Videolar": [i for i in ids if media[i] == "video"]}
    result = {"config": cfg, "gold": str(gold_path), "systems": {s: str(p) for s, p in systems.items()}, "gruplar": {}}
    for title, members in groups.items():
        if not members or (title != "Bütün örnekler" and len(members) == len(ids)):
            continue
        per = {s: [scores[s][i] for i in members] for s in scores}
        result["gruplar"][title] = {
            "n_ornek": len(members), "sonuc": {s: summarize(v) for s, v in per.items()},
            "farklar": {f"{a} → {b}": compare(per[a], per[b], cfg["bootstrap"], cfg["seed"])
                        for a, b in PAIRS if a in per and b in per}}

    fields = ["surum", "ornek", "nesne", "referans_adlari", "onemli", "raporda_var", "durum", "referans_sayi",
              "referans_kesinlik", "rapor_sayi", "belirsiz_ham_sayi", "sayi_kaynagi", "hata", "fazla", "bolge_uyumu",
              "ilk_hata_sn", "son_hata_sn"]
    with open(out / "nesneler.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields, delimiter=";")
        w.writeheader()
        w.writerows(details)
    (out / "sonuc.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "tablo.md").write_text(to_markdown(result), encoding="utf-8")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sistem sürümlerini referans raporlarla karşılaştırır.")
    ap.add_argument("--system", action="append", required=True, metavar="AD=KLASÖR")
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "system_evaluation.yaml"))
    a = ap.parse_args(argv)
    systems = dict(x.split("=", 1) for x in a.system)
    if len(systems) != len(a.system):
        ap.error("aynı sürüm adı iki kez verildi")
    try:
        run({s: Path(p) for s, p in sorted(systems.items())}, a.gold, a.out, load_config(a.config))
    except ValueError as e:
        print("HATA ", e)
        return 1
    print((a.out / "tablo.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
