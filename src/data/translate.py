"""Referans betimlemeleri EVREN (gemma-4-31b) ile İngilizceden Türkçeye çevirir.

    # 1) Ne kadar iş var? (API çağrısı yapmaz)
    python -m src.data.translate --dry-run
    # 2) Deneme: ilk 20 cümle
    python -m src.data.translate --limit 20
    # 3) Tamamı (akşam / hafta sonu: hafta içi 09-18 fiyat x2)
    python -m src.data.translate
    # Eğitim örneklemi (vrs_train_5000) için her komuta: --set train

Yerelde: DATA_ROOT=.../data_local ve --out .../translations
Çıktılar (--out, varsayılan outputs_root/translations; repoya GİRMEZ, lisanslı verinin türevi):
    translations.jsonl      her benzersiz İngilizce cümle için bir satır: en, tr, işaretler
    refs_tr/<altküme>.jsonl örnek başına İngilizce ve Türkçe referans listeleri (değerlendirme bunu okur)
    manual_check.csv        elle kontrol için örneklem (Excel'de açılır); dosya varsa üzerine yazılmaz

Kaldığı yerden devam eder: translations.jsonl'de olan cümleler tekrar çevrilmez.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

from src.common.config import load_config
from src.common.io import append_jsonl, read_jsonl
from src.data.make_subsets import vrsbench_train_captions

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- referansları okuma


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", s)  # RSICD: "airport ." -> "airport."


def load_references(subset: str, ids: list[str], ds: dict) -> dict[str, list[str]]:
    """Alt kümedeki her örnek için İngilizce referans betimlemeleri (sıra korunur)."""
    want = set(ids)
    if subset.startswith("vrs_train"):
        data = vrsbench_train_captions(ds["vrsbench"]["captions_train"])
        refs = {i: [_clean(t)] for i, t in data.items() if i in want}
    elif subset.startswith("vrs"):
        data = json.load(open(ds["vrsbench"]["captions_eval"], encoding="utf-8"))
        refs = {x["image_id"]: [_clean(x["ground_truth"])] for x in data if x["image_id"] in want}
    elif subset.startswith("capera"):
        data = json.load(open(ds["capera"]["captions_test"], encoding="utf-8"))["ERA_caption"]
        refs = {x["video_id"]: [_clean(c) for c in x["annotation"]["English_caption"]]
                for x in data if x["video_id"] in want}
    elif subset.startswith("rsicd"):
        data = json.load(open(ds["rsicd"]["captions"], encoding="utf-8"))["images"]
        refs = {x["filename"]: [_clean(s["raw"]) for s in x["sentences"]] for x in data if x["filename"] in want}
    else:
        raise ValueError(f"bilinmeyen alt küme: {subset}")
    missing = want - refs.keys()
    if missing:
        raise ValueError(f"{subset}: {len(missing)} örneğin betimlemesi bulunamadı, ör. {sorted(missing)[:3]}")
    return {i: refs[i] for i in ids}


def text_key(en: str) -> str:
    return hashlib.sha1(en.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- istem ve sözlük


def term_pattern(term: str) -> str:
    """Çoğul ve tireli yazımlar da eşleşir: vehicles, small-vehicle, top left."""
    body = r"[\s-]+".join(map(re.escape, re.split(r"[\s-]+", term.strip().lower())))
    return rf"\b{body}(?:s|es)?\b"


def glossary_for(text: str, glossary: dict[str, str]) -> dict[str, str]:
    """Metinde geçen terimler; uzun ifade önce eşleşir, kısa olan onun içinde tekrar sayılmaz."""
    low, hits = text.lower(), {}
    for en in sorted(glossary, key=len, reverse=True):
        pat = term_pattern(en)
        if re.search(pat, low):
            hits[en] = glossary[en]
            low = re.sub(pat, " ", low)
    return hits


def build_prompt(template: str, text: str, glossary: dict[str, str]) -> str:
    hits = glossary_for(text, glossary)
    g = ("Terim karşılıkları:\n" + "\n".join(f"- {k} = {v}" for k, v in hits.items()) + "\n") if hits else ""
    return template.format(glossary=g, text=text)


# ---------------------------------------------------------------- kalite kontrolleri

_EN_COMMON = set("the a an of and is are in on with to near there some many two three several "  # 'at' Türkçede de kelime
                 "building buildings road roads trees green area parked next large small".split())
RETRY_FLAGS = {"boş", "kesildi"}
_PREFIX = re.compile(r"^\s*(çeviri|türkçe|translation)\s*:\s*", re.I)


def postprocess(tr: str) -> str:
    tr = _PREFIX.sub("", tr.strip())
    return tr.strip().strip('"“”').strip()


def quality_flags(en: str, tr: str, chk: dict) -> list[str]:
    flags = []
    if not tr:
        return ["boş"]
    r = len(tr) / max(1, len(en))
    if r < chk["min_len_ratio"]:
        flags.append("kısa")
    if r > chk["max_len_ratio"]:
        flags.append("uzun")
    words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", tr.lower())
    if words and sum(w in _EN_COMMON for w in words) / len(words) > chk["max_english_ratio"]:
        flags.append("çevrilmemiş")
    if re.findall(r"\d+", en) != re.findall(r"\d+", tr):
        flags.append("sayı")
    return flags


# ---------------------------------------------------------------- çalıştırma


async def translate_all(texts: list[str], client, model: str, cfg: dict, glossary: dict, out_path: Path,
                        progress_every: int = 50) -> None:
    done = 0
    t0 = time.time()

    async def one(en: str):
        nonlocal done
        raw, finish = await client.chat(
            model, [{"role": "user", "content": build_prompt(cfg["prompt"], en, glossary)}],
            return_finish=True, temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
            extra_body=cfg.get("extra_body") or None)
        tr = postprocess(raw)
        flags = quality_flags(en, tr, cfg["checks"]) + (["kesildi"] if finish == "length" else [])
        append_jsonl(out_path, [{"key": text_key(en), "en": en, "tr": tr, "model": model, "flags": flags}])
        done += 1
        if done % progress_every == 0 or done == len(texts):
            print(f"  {done}/{len(texts)}  ({time.time() - t0:.0f} sn)", flush=True)

    results = await asyncio.gather(*(one(t) for t in texts), return_exceptions=True)
    errors = [r for r in results if isinstance(r, Exception)]
    if errors:
        print(f"{len(errors)} cümle çevrilemedi (ilk hata: {errors[0]!r}). Tekrar çalıştırınca yalnızca bunlar denenir.")
        msg = str(errors[0])
        if "403" in msg and "terms" in msg:
            print("ÇÖZÜM: EVREN arayüzünde LLM Çıkarım > Test Alanı'ndan kullanım şartlarını onaylayın.")
        elif "401" in msg:
            print("ÇÖZÜM: .env içindeki EVREN_API_KEY geçersiz veya süresi dolmuş.")
        elif "404" in msg:
            print("ÇÖZÜM: model adı yanlış ya da anahtarın bu modele erişimi yok (configs/evren.yaml).")


def write_outputs(subset_refs: dict[str, dict[str, list[str]]], out: Path, manual: dict) -> dict:
    tr = {r["key"]: r for r in read_jsonl(out / "translations.jsonl")}
    (out / "refs_tr").mkdir(exist_ok=True)
    stats = {}
    for name, refs in subset_refs.items():
        rows, missing = [], 0
        for sid, ens in refs.items():
            trs = [tr.get(text_key(e), {}).get("tr") for e in ens]
            missing += trs.count(None)
            rows.append({"id": sid, "refs_en": ens, "refs_tr": trs})
        p = out / "refs_tr" / f"{name}.jsonl"
        p.unlink(missing_ok=True)
        append_jsonl(p, rows)
        stats[name] = {"örnek": len(rows), "eksik_çeviri": missing}

    # elle kontrol: alt kümelerden eşit sayıda, işaretli olanlar öne
    rng = random.Random(manual["seed"])
    per, extra = divmod(manual["n"], max(1, len(subset_refs)))
    picked = []
    for i, (name, refs) in enumerate(subset_refs.items()):
        keys = sorted({text_key(e) for ens in refs.values() for e in ens if text_key(e) in tr})
        want = per + (1 if i < extra else 0)  # 100 = 34 + 33 + 33
        picked += [(name, k) for k in rng.sample(keys, min(want, len(keys)))]
    picked.sort(key=lambda x: (not tr[x[1]]["flags"], x[0]))
    path = out / manual.get("file", "manual_check.csv")
    if sum(st["eksik_çeviri"] for st in stats.values()):
        print(f"{path.name} çeviriler tamamlanınca oluşturulacak.")  # yarım kümeden örnek seçilmesin
    elif path.exists():
        print(f"{path.name} zaten var, üzerine yazılmadı (yeni tablo için dosyayı taşıyın).")
    else:
        _write_manual(path, picked, tr)
    flagged = sum(1 for k in {text_key(e) for refs in subset_refs.values() for ens in refs.values() for e in ens}
                  if tr.get(k, {}).get("flags"))
    stats["toplam"] = {"işaretli": flagged, "elle_kontrol": len(picked)}
    return stats


def _write_manual(path: Path, picked: list[tuple[str, str]], tr: dict) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")  # Türkçe Excel ; ayırıcı bekler
        w.writerow(["alt_küme", "anahtar", "ingilizce", "türkçe", "otomatik_işaret", "doğru_mu (E/H)", "düzeltme", "not"])
        for name, k in picked:
            r = tr[k]
            w.writerow([name, k, r["en"], r["tr"], ",".join(r["flags"]), "", "", ""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EN->TR referans çevirisi (EVREN)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "translation.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs" / "paths.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", default="eval", help="configs/translation.yaml > sets: eval veya train")
    ap.add_argument("--dry-run", action="store_true", help="API çağırmadan iş miktarını göster")
    ap.add_argument("--limit", type=int, default=None, help="yalnızca ilk N yeni cümleyi çevir (deneme)")
    ap.add_argument("--yes-peak", action="store_true", help="hafta içi 09-18 (x2 fiyat) uyarısını geç")
    ap.add_argument("--redo-terms", default=None,
                    help="virgülle ayrılmış terimler: bunları içeren cümleler yeniden çevrilir "
                         "(ör. sözlük güncellendikten sonra: --redo-terms square,unique)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    paths = load_config(a.paths)
    evren = load_config(ROOT / "configs" / "evren.yaml")
    model = evren["models"][cfg["model_key"]]
    glossary = load_config(ROOT / cfg["glossary"])
    out = Path(a.out) if a.out else Path(paths["outputs_root"]) / "translations"
    out.mkdir(parents=True, exist_ok=True)
    subsets_dir = ROOT / paths["subsets_dir"]

    subset_refs = {}
    for name in cfg["sets"][a.set]["inputs"]:
        ids = (subsets_dir / f"{name}.txt").read_text(encoding="utf-8").split()
        subset_refs[name] = load_references(name, ids, paths["datasets"])

    unique = list(dict.fromkeys(e for refs in subset_refs.values() for ens in refs.values() for e in ens))
    # boş ya da yarıda kesilmiş çeviriler bitmiş sayılmaz, tekrar denenir (son kayıt geçerlidir)
    last = {r["key"]: r for r in read_jsonl(out / "translations.jsonl")}
    done = {k for k, r in last.items() if not RETRY_FLAGS & set(r["flags"])}
    if a.redo_terms:
        pat = re.compile("|".join(term_pattern(t) for t in a.redo_terms.split(",") if t.strip()))
        redo = {text_key(e) for e in unique if pat.search(e.lower())}
        done -= redo
        print(f"--redo-terms: {len(redo)} cümle yeniden çevrilecek")
    todo = [e for e in unique if text_key(e) not in done]
    n_refs = sum(len(ens) for refs in subset_refs.values() for ens in refs.values())
    est_tokens = sum(len(build_prompt(cfg["prompt"], e, glossary)) // 3 + len(e) // 2 for e in todo)
    print(f"Referans: {n_refs}  benzersiz cümle: {len(unique)}  çevrilmiş: {len(unique) - len(todo)}  "
          f"kalan: {len(todo)}  (tahmini ~{est_tokens / 1e6:.2f} M token)")
    if a.limit is not None:
        todo = todo[: a.limit]

    if a.dry_run:
        return 0
    if todo:
        from src.evren.client import EvrenClient, is_peak
        if is_peak() and not a.yes_peak and (a.limit is None or a.limit > 50):
            print("Şu an hafta içi 09-18: EVREN fiyatı x2. Akşam/hafta sonu çalıştırın ya da --yes-peak verin.")
            return 2
        client = EvrenClient.from_config()
        print(f"{len(todo)} cümle çevriliyor: model={model}, en fazla {client._sem._value} eşzamanlı istek")
        asyncio.run(translate_all(todo, client, model, cfg, glossary, out / "translations.jsonl"))
        print("Kullanım:", client.usage)

    stats = write_outputs(subset_refs, out, cfg["sets"][a.set]["manual_check"])
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"Çıktılar: {out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
