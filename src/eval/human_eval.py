"""İnsan değerlendirmesi: sistem adları gizli formları hazırlar, dolu formlardan sonuçları hesaplar.

    # 1) Formları hazırla (her sistem için R1/R2 çıktılarının bulunduğu klasör)
    python -m src.eval.human_eval hazirla --system S2=outputs/s2 --system S5=outputs/s5 \
        --raters A B --out outputs/insan
    # 2) Dolu formlardan hesapla
    python -m src.eval.human_eval hesapla --dir outputs/insan --raters A B --out outputs/insan/sonuc.json

Çıktılar (--out):
    raporlar/<kod>.md      değerlendiricinin okuyacağı rapor (model adları çıkarılmış)
    iddialar_<kişi>.csv    her iddia bir satır: destekleniyor / çelişiyor / görselden değerlendirilemiyor
    raporlar_<kişi>.csv    her rapor bir satır: kapsam, tekrar bildirim, anlaşılırlık
    anahtar.json           kod -> sistem adı. Değerlendirme bitene kadar değerlendiricilere VERİLMEZ.

Uyum (Cohen kappa) yalnızca bağımsız ilk kararlardan hesaplanır. Sonradan görüşülerek düzeltilen
kararlar ayrı dosyada tutulur (iddialar_ortak.csv, raporlar_ortak.csv); varsa sistem sonuçları onlardan,
yoksa kişilerin kararlarının ortalamasından hesaplanır. Alanlar TÜBİTAK önerisindeki Ek 2 formuna göredir.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

KARAR = ("destekleniyor", "çelişiyor", "görselden değerlendirilemiyor")
ANLASILIR = ("açık", "kısmen açık", "yeniden düzenleme gerektirir")
IDDIA_ALAN = ["rapor_kodu", "örnek", "iddia_no", "tür", "kare", "iddia", "karar", "not"]
RAPOR_ALAN = ["rapor_kodu", "örnek", "referanstaki_gözlem", "raporda_olan_gözlem", "tekrar_bildirilen_nesne",
              "anlaşılırlık", "sorunlu_cümle_ve_neden"]
TUR = {"scene": "sahne", "event": "olay", "count": "sayı", "location": "konum", "time": "zaman", "motion": "hareket"}


# ---------------------------------------------------------------- uyum


def cohen_kappa(a: list[str], b: list[str]) -> dict:
    """İki kişinin aynı sıradaki kararları. Rastlantı uyumu 1 ise kappa tanımsızdır (None)."""
    if len(a) != len(b) or not a:
        raise ValueError("İki değerlendiricinin karar sayısı eşit ve sıfırdan büyük olmalı")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return {"n": n, "agreement": po, "expected": pe, "kappa": None if pe == 1 else (po - pe) / (1 - pe)}


# ---------------------------------------------------------------- formları hazırlama


def judged_items(rep: dict) -> list[dict]:
    """Değerlendirilecek ifadeler. BELİRSİZ satırlar bir şey iddia etmediği için puanlanmaz."""
    items = [{"no": c["claim_id"], "tür": TUR[c["kind"]], "text": c["text_tr"],
              "kare": "–".join(map(str, c["refs"].get("frames", [])))}
             for c in rep["claims"] if c["status"] == "BELİRLİ"]
    for i, s in enumerate(rep.get("narrative", {}).get("sentences", []), 1):
        items.append({"no": f"ö{i}", "tür": "özet", "text": s["text_tr"], "kare": ""})
    return items


def blind_text(text: str) -> str:
    """Raporun sonundaki model adlarını çıkarır."""
    return "\n".join(line for line in text.splitlines() if not line.startswith("Modeller:")).rstrip() + "\n"


def load_system(folder: str | Path) -> dict[str, dict]:
    out = {}
    for p in sorted(Path(folder).glob("report_*.json")):
        rep = json.loads(p.read_text(encoding="utf-8"))
        key = f"{rep['source']['dataset']}/{rep['source']['id']}"
        if key in out:
            raise ValueError(f"{folder}: {key} iki kez var (R1 ve R2 ayrı klasörlerde olmalı)")
        out[key] = rep
    if not out:
        raise ValueError(f"{folder}: report_*.json bulunamadı")
    return out


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "x", encoding="utf-8-sig", newline="") as f:  # Türkçe Excel ; ayırıcı bekler
        w = csv.DictWriter(f, fields, delimiter=";")
        w.writeheader()
        w.writerows(rows)


def prepare(systems: dict[str, str], raters: list[str], out: str | Path, seed: int = 42) -> dict:
    out = Path(out)
    if (out / "anahtar.json").exists():
        raise ValueError(f"{out} içinde hazırlanmış formlar var; üzerine yazılmaz")
    if len(raters) < 2 or len(set(raters)) != len(raters) or "ortak" in raters:
        raise ValueError("En az iki farklı değerlendirici gerekir ('ortak' adı ayrılmıştır)")
    reports = {name: load_system(folder) for name, folder in systems.items()}
    samples = {name: set(r) for name, r in reports.items()}
    every = set.union(*samples.values())
    for name, have in samples.items():
        if missing := every - have:
            raise ValueError(f"{name}: {len(missing)} örneğin raporu yok, ör. {sorted(missing)[:3]}")

    pairs = [(s, name) for s in sorted(every) for name in sorted(reports)]
    random.Random(seed).shuffle(pairs)
    (out / "raporlar").mkdir(parents=True, exist_ok=True)
    key, claims, rows = {}, [], []
    for i, (sample, name) in enumerate(pairs, 1):
        code, rep = f"R{i:03d}", reports[name][sample]
        items = judged_items(rep)
        unclear = sum(c["status"] == "BELİRSİZ" for c in rep["claims"])
        key[code] = {"system": name, "sample": sample, "n_items": len(items), "n_unclear": unclear}
        (out / "raporlar" / f"{code}.md").write_text(blind_text(rep["text_tr"]), encoding="utf-8")
        claims += [{"rapor_kodu": code, "örnek": sample, "iddia_no": x["no"], "tür": x["tür"], "kare": x["kare"],
                    "iddia": x["text"]} for x in items]
        rows.append({"rapor_kodu": code, "örnek": sample})
    for r in raters:
        _write(out / f"iddialar_{r}.csv", IDDIA_ALAN, claims)
        _write(out / f"raporlar_{r}.csv", RAPOR_ALAN, rows)
    (out / "anahtar.json").write_text(json.dumps({"seed": seed, "reports": key}, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    return key


# ---------------------------------------------------------------- hesaplama


def _read(path: Path, id_fields: tuple[str, ...]) -> dict[tuple, dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    out = {tuple(r[k] for k in id_fields): {k: (v or "").strip() for k, v in r.items() if k} for r in rows}
    if len(out) != len(rows):
        raise ValueError(f"{path.name}: tekrarlanan satır var")
    return out


def _choice(row: dict, field: str, allowed: tuple[str, ...], where: str) -> str:
    v = row[field].replace("I", "ı").replace("İ", "i").lower()
    if v not in allowed:
        raise ValueError(f"{where}: '{field}' alanı {' / '.join(allowed)} olmalı, bulunan: '{row[field]}'")
    return v


def _count(row: dict, field: str, where: str) -> int:
    if not row[field].isdigit():
        raise ValueError(f"{where}: '{field}' alanına sayı yazılmalı, bulunan: '{row[field]}'")
    return int(row[field])


def load_rater(folder: Path, rater: str, key: dict) -> tuple[dict, dict]:
    """Bir kişinin dolu formları. Boş ya da eksik satır varsa hangi satır olduğunu söyleyerek durur."""
    p1, p2 = folder / f"iddialar_{rater}.csv", folder / f"raporlar_{rater}.csv"
    claims = {k: {"karar": _choice(r, "karar", KARAR, f"{p1.name} {k[0]} {k[1]}"), "tür": r["tür"]}
              for k, r in _read(p1, ("rapor_kodu", "iddia_no")).items()}
    reports = {}
    for (code,), r in _read(p2, ("rapor_kodu",)).items():
        where = f"{p2.name} {code}"
        total, found = _count(r, "referanstaki_gözlem", where), _count(r, "raporda_olan_gözlem", where)
        if found > total:
            raise ValueError(f"{where}: raporda olan gözlem, referanstakinden fazla olamaz")
        reports[code] = {"total": total, "found": found, "repeated": _count(r, "tekrar_bildirilen_nesne", where),
                         "clarity": _choice(r, "anlaşılırlık", ANLASILIR, where)}
    if set(reports) != set(key) or Counter(c for c, _ in claims) != Counter(
            {c: v["n_items"] for c, v in key.items() if v["n_items"]}):
        raise ValueError(f"{rater}: form satırları hazırlanan formlarla aynı değil (satır silinmiş veya eklenmiş)")
    return claims, reports


def _share(values: list[str], allowed: tuple[str, ...]) -> dict:
    n = Counter(values)
    return {k: n[k] / len(values) if values else None for k in allowed}


def _summary(forms: list[tuple[dict, dict]], codes: set[str], key: dict) -> dict:
    """Bir sistemin sonucu. Birden fazla kişi varsa bütün kararlar birlikte sayılır."""
    decisions = [(v["tür"], v["karar"]) for claims, _ in forms for (c, _), v in claims.items() if c in codes]
    reps = [r[c] for _, r in forms for c in sorted(codes)]
    total = sum(r["total"] for r in reps)
    by_kind = defaultdict(list)
    for kind, d in decisions:
        by_kind[kind].append(d)
    items, unclear = sum(key[c]["n_items"] for c in codes), sum(key[c]["n_unclear"] for c in codes)
    # Özet cümleleri aynı bilgileri yeniden anlatır; doğruluk oranı yalnızca rapor maddelerinden hesaplanır.
    main = [d for kind, d in decisions if kind != "özet"]
    return {"n_reports": len(codes), "n_items": items, "n_unclear": unclear,
            "accuracy": _share(main, KARAR),
            "accuracy_by_kind": {k: {"n": len(v) // len(forms), **_share(v, KARAR)} for k, v in sorted(by_kind.items())},
            "coverage": sum(r["found"] for r in reps) / total if total else None,
            "repeated_per_report": sum(r["repeated"] for r in reps) / len(reps),
            "clarity": _share([r["clarity"] for r in reps], ANLASILIR)}


def compute(folder: str | Path, raters: list[str]) -> dict:
    folder = Path(folder)
    key = json.loads((folder / "anahtar.json").read_text(encoding="utf-8"))["reports"]
    if len(raters) < 2 or len(set(raters)) != len(raters):
        raise ValueError("Uyum için en az iki farklı değerlendirici gerekir")
    forms = {r: load_rater(folder, r, key) for r in raters}
    agreement = {}
    for a, b in combinations(raters, 2):
        (ca, ra), (cb, rb) = forms[a], forms[b]
        order, kinds = sorted(ca), defaultdict(list)
        for k in order:
            kinds[ca[k]["tür"]].append(k)
        agreement[f"{a}-{b}"] = {
            "claims": cohen_kappa([ca[k]["karar"] for k in order], [cb[k]["karar"] for k in order]),
            "claims_by_kind": {t: cohen_kappa([ca[k]["karar"] for k in ks], [cb[k]["karar"] for k in ks])
                               for t, ks in sorted(kinds.items())},
            "clarity": cohen_kappa([ra[c]["clarity"] for c in sorted(key)], [rb[c]["clarity"] for c in sorted(key)]),
            "disagreements": [{"rapor_kodu": k[0], "iddia_no": k[1], a: ca[k]["karar"], b: cb[k]["karar"]}
                              for k in order if ca[k]["karar"] != cb[k]["karar"]]}
    have = [(folder / f"{n}_ortak.csv").exists() for n in ("iddialar", "raporlar")]
    if any(have) and not all(have):
        raise ValueError("Ortak karar için iddialar_ortak.csv ve raporlar_ortak.csv birlikte bulunmalı")
    used = [load_rater(folder, "ortak", key)] if all(have) else list(forms.values())
    systems = defaultdict(set)
    for code, v in key.items():
        systems[v["system"]].add(code)
    return {"raters": raters, "scores_from": "ortak karar" if all(have) else "bağımsız kararların tümü",
            "agreement": agreement, "systems": {s: _summary(used, codes, key) for s, codes in sorted(systems.items())}}


def _p(x: float | None, pct: bool = True) -> str:
    return "—" if x is None else (f"%{100 * x:.1f}" if pct else f"{x:.2f}").replace(".", ",")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("hazirla", help="gizli kodlu boş formlar")
    a1.add_argument("--system", action="append", required=True, metavar="AD=KLASÖR")
    a1.add_argument("--raters", nargs="+", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--seed", type=int, default=42)
    a2 = sub.add_parser("hesapla", help="dolu formlardan uyum ve sistem sonuçları")
    a2.add_argument("--dir", required=True)
    a2.add_argument("--raters", nargs="+", required=True)
    a2.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "hazirla":
            systems = dict(s.split("=", 1) for s in a.system)
            if len(systems) != len(a.system):
                raise ValueError("Aynı sistem adı iki kez verildi")
            key = prepare(systems, a.raters, a.out, a.seed)
            print(f"{len(key)} rapor, {sum(v['n_items'] for v in key.values())} iddia; formlar: {a.out}")
            print("anahtar.json dosyasını değerlendiricilere vermeyin.")
            return 0
        res = compute(a.dir, a.raters)
    except (OSError, ValueError) as e:
        print("HATA:", e)
        return 1
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for pair, v in res["agreement"].items():
        c = v["claims"]
        print(f"{pair}: {c['n']} iddiada uyum {_p(c['agreement'])}, kappa {_p(c['kappa'], False)}; "
              f"{len(v['disagreements'])} uyuşmazlık")
    print(f"Sistem sonuçları ({res['scores_from']}):")
    for s, v in res["systems"].items():
        print(f"  {s}: desteklenen {_p(v['accuracy']['destekleniyor'])}, çelişen {_p(v['accuracy']['çelişiyor'])}, "
              f"kapsam {_p(v['coverage'])}, açık {_p(v['clarity']['açık'])}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
