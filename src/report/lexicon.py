"""Sınıf adlarının Türkçesi ve betimleme metninden sayı çıkarma.

Betimlemedeki "üç uçak" ile tespitin bulduğu sayı buradan karşılaştırılır.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from src.common.text import tr_lower

ROOT = Path(__file__).resolve().parents[2]

NUMBERS = {w: i for i, w in enumerate(
    "iki üç dört beş altı yedi sekiz dokuz on".split(), start=2)}
NUMBERS.update({"yirmi": 20, "otuz": 30, "kırk": 40, "elli": 50})
for _tens, _base in (("on", 10), ("yirmi", 20), ("otuz", 30), ("kırk", 40)):
    for _w, _n in (("bir", 1), ("iki", 2), ("üç", 3), ("dört", 4), ("beş", 5),
                   ("altı", 6), ("yedi", 7), ("sekiz", 8), ("dokuz", 9)):
        NUMBERS[f"{_tens} {_w}"] = _base + _n

# Sayı ile isim arasına girebilen sözcükler ("iki büyük beyaz uçak").
_NEUTRAL = "adet|tane|belirgin|görünür|farklı|ayrı"
# Nesnelerin yalnızca bir kısmını anlatabilenler: "dört küçük saha" toplam saha sayısı olmayabilir.
_PARTIAL = ("büyük|küçük|orta|boy|boyutlu|uzun|beyaz|siyah|gri|mavi|kırmızı|sarı|yeşil|turuncu|kahverengi|"
            "renkli|açık|koyu|yuvarlak|paralel|polis|park|halinde|halindeki|etmiş|hâlinde")
_ADJ = f"{_NEUTRAL}|{_PARTIAL}"
# Yalın halde sonrasında gelince ismi başka bir şeye çeviren sözcükler ("otobüs durağı").
_COMPOUND = (r"(?!\s+(?:durağ|istasyonu|pisti(?!\w)|terminali|limanı|yolu(?!\w)|parkı|filosu|garajı|"
             r"şeridi|geçidi|trafiği|yarışı(?!y)))")
_NUM = "|".join(sorted(map(re.escape, NUMBERS), key=len, reverse=True)) + r"|\d+"
# Sayıdan önce bunlar varsa sayı kesin değildir: "yaklaşık on araç", "iki veya üç gemi", "yüz elli kişi".
_INEXACT = re.compile(rf"(?:yaklaşık|en az|en fazla|neredeyse|yüz|bin|(?<!\w)(?:bir|{_NUM})\s*(?:veya|ya da|ila|[-–,.]))\s*$")


def norm_class(name: str) -> str:
    return re.sub(r"[\s_-]+", " ", name).strip().lower()


class Lexicon:
    def __init__(self, cfg: dict):
        self.objects = {norm_class(k): v for k, v in cfg["objects"].items()}
        self.events = {k.lower(): v for k, v in cfg["events"].items()}
        self.no_event = cfg["no_event"].lower()
        # Uzun ifade önce: "küçük taşıt" bulununca aynı yer "taşıt" sayılmaz.
        self.terms = sorted(((w, frozenset(map(norm_class, t["covers"])))
                             for t in cfg["caption_terms"] for w in t["words"]),
                            key=lambda x: -len(x[0]))

    def object_tr(self, cls: str, given: str | None = None) -> str:
        return self.objects.get(norm_class(cls)) or given or cls

    def event_tr(self, label: str, given: str | None = None) -> str:
        return self.events.get(label.lower()) or given or label

    def caption_counts(self, text: str) -> list[dict]:
        """Metindeki kesin sayılı nesneler: [{"phrase", "count", "covers", "partial"}].

        Sayıdan sonra Türkçede isim tekil gelir; "iki yönde ilerleyen araçlar" gibi
        ifadeler bu yüzden eşleşmez. "bir" belirsizlik de bildirdiği için sayılmaz.
        """
        low = tr_lower(text)
        used, out = [], []
        for word, covers in self.terms:
            pat = (rf"(?<!\w)(?P<n>{_NUM})\s+(?P<adj>(?:(?:{_ADJ})\s+)*){re.escape(word)}"
                   rf"(?!l[ae]r)(?:[ıiuüaeynsdt]\w{{0,5}})?(?!\w){_COMPOUND}")
            for m in re.finditer(pat, low):
                if any(m.start() < e and s < m.end() for s, e in used):
                    continue
                used.append(m.span())
                if _INEXACT.search(low[:m.start()]):
                    continue
                n = m["n"]
                out.append({"phrase": m.group(0), "covers": covers, "pos": m.start(),
                            "partial": bool(re.search(rf"\b(?:{_PARTIAL})\b", m["adj"])),
                            "count": int(n) if n.isdigit() else NUMBERS[n]})
        return sorted(out, key=lambda x: x["pos"])


@lru_cache(maxsize=None)
def load_lexicon(path: str) -> Lexicon:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    events = yaml.safe_load((ROOT / cfg["events_config"]).read_text(encoding="utf-8"))["classes"]
    return Lexicon({**cfg, "events": {k: v["tr"] for k, v in events.items()}})
