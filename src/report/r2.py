"""R2: R1 raporuna, modelin yalnızca doğrulanmış iddialardan yazdığı kısa bir özet ekler.

Model görüntüyü görmez; girdisi R1'in BELİRLİ iddialarıdır. Her cümle dayandığı iddiaları
[c1, c3] biçiminde gösterir ve kodla denetlenir: sayı, konum, nesne, olay ve belirsizlik sözcükleri
dayanakta yoksa cümle rapora alınmaz. R1'in maddeleri ve belirsiz bilgiler raporda aynen kalır.

Denetimin sınırı: listelerde bulunmayan yeni bir sözcüğü veya yanlış kurulmuş bir ilişkiyi
yakalayamaz. Bu yüzden R2 çıktıları insan değerlendirmesinde ayrıca puanlanır.

Kullanım (API kredisi harcar; --dry-run yalnızca istemi yazdırır):
    python -m src.report.r2 schemas/examples/evidence_*.json --out outputs/rapor_r2 --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import glob
import json
import re
import sys
from pathlib import Path

from src.common.config import load_config
from src.common.text import tr_lower
from src.report.lexicon import NUMBERS, Lexicon, load_lexicon, norm_class
from src.report.r1 import ROOT, build_report
from src.report.schema import validate_report

_WORD_NUM = {**NUMBERS, "yüz": 100, "bin": 1000, "ikisi": 2, "üçü": 3, "dördü": 4, "beşi": 5,
             "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5}
_NUM_RE = re.compile(r"(?<![\w,.])\d+(?:[.,]\d+)?|(?<!\w)(?:"
                     + "|".join(sorted(map(re.escape, _WORD_NUM), key=len, reverse=True)) + r")(?!\w)")
_H = {"sol": r"sol(?:da|dan|a|u|un|unda|undan|una)?", "sağ": r"sağ(?:da|dan|a|ı|ın|ında|ından|ına)?"}
_V = {"üst": r"üst(?:te|ten|e|ü|ün|ünde|ünden|üne)?", "alt": r"alt(?:ta|tan|a|ı|ın|ında|ından|ına)?"}
_REGION_RE = re.compile(
    r"(?<!\w)(?:(?P<h>" + "|".join(_H.values()) + r")(?:[\s-]+(?P<v>" + "|".join(_V.values()) + r"))?"
    r"|(?P<v2>" + "|".join(_V.values()) + r")|(?P<m>merkez\w*|orta(?:da|dan|ya|sında|sından|sına)?))(?!\w)")
_CITE_RE = re.compile(r"\s*\[\s*(c\d+(?:\s*[,;]\s*c\d+)*)\s*\]\s*\.?\s*$")


def numbers(text: str) -> set[float]:
    """Metindeki sayılar. "bir" belirsizlik de bildirdiği için sayılmaz."""
    return {float(w.replace(",", ".")) if w[0].isdigit() else float(_WORD_NUM[w])
            for w in _NUM_RE.findall(tr_lower(text))}


def regions(text: str) -> list[str]:
    """Geçiş sırasıyla bölge adları: "sol üstten merkeze" -> ["sol-üst", "merkez"]."""
    out = []
    for m in _REGION_RE.finditer(tr_lower(text)):
        v = m["v"] or m["v2"]
        parts = [p for p in ("sol" if (m["h"] or "").startswith("sol") else "sağ" if m["h"] else None,
                             v and v[:3]) if p]
        out.append("-".join(parts) if parts else "merkez")
    return out


def _has(word: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}", text) is not None


def check_sentence(text: str, cited: list[dict], lex: Lexicon, guarded: list[str]) -> str | None:
    """Cümle dayandığı iddialarla uyuşmuyorsa nedenini, uyuşuyorsa None döndürür."""
    low, base = tr_lower(text), tr_lower(" ".join(c["text_tr"] for c in cited))
    if extra := numbers(text) - numbers(base):
        return "dayanakta olmayan sayı: " + ", ".join(f"{n:g}".replace(".", ",") for n in sorted(extra))
    said = regions(text)
    if extra := [r for r in said if r not in regions(base)]:
        return "dayanakta olmayan konum: " + ", ".join(dict.fromkeys(extra))
    # İki nesnenin konumu ya da zamanı aynı cümledeyse hangisinin hangisine ait olduğu denetlenemez.
    if len({c.get("class") for c in cited if c["kind"] in ("location", "time", "motion")}) > 1:
        return "tek cümlede birden fazla nesne türünün konumu veya zamanı var"
    # Takipte konum yalnızca ilk görülen yerdir; "0–5. saniyeler arasında merkezdeydi" denemez.
    if {"location", "time"} <= {c["kind"] for c in cited} and said and not _has("ilk", low):
        return "ilk görüldüğü yer, görülme süresinin tamamı için söylenmiş"
    moves = [(c["value"]["from"], c["value"]["to"]) for c in cited if c["kind"] == "motion" and "to" in c["value"]]
    # "soldan alta, sağdan sola": ikişer ikişer eşleşmeli. Aynı yolu izleyenler bir kez anılabilir.
    if len(moves) > 1 and len(said) in (2 * len(moves), 2 * len(set(moves))):
        if set(zip(said[::2], said[1::2])) != set(moves):
            return "hareketlerin başlangıç ve bitiş bölgeleri dayanakla uyuşmuyor"
    else:
        for a, b in moves:
            if a in said and b in said and said.index(a) > said.index(b):
                return f"hareketin yönü ters: {a} bölgeden {b} bölgeye olmalı"

    # nesneler: ya dayanaktaki sınıflardan biri ya da dayanak metninde geçen bir ad
    classes = {norm_class(c["class"]) for c in cited if "class" in c}
    names = list(lex.terms) + \
            [(tr_lower(tr), {cls}) for cls, tr in lex.objects.items()]
    seen: list[tuple[int, int]] = []
    for word, covers in sorted(names, key=lambda x: -len(x[0])):
        for m in re.finditer(rf"(?<!\w){re.escape(word)}", low):
            if any(m.start() < e and s < m.end() for s, e in seen):
                continue  # "tenis kortu" içindeki parçalar ayrıca denetlenmez
            same = [c for w, c in names if w == word]  # "uçak" hem plane hem airplane
            if any(classes & set(c) for c in same) or _has(word, base):
                seen.append(m.span())
            else:
                return f"dayanakta olmayan nesne: {word}"
    for name in map(tr_lower, lex.events.values()):
        if _has(name, low) and not _has(name, base) and not any(_has(name, w) for w, _ in names):
            return f"dayanakta olmayan olay: {name}"
    for w in guarded:
        if _has(w, low) and not _has(w, base):
            return f"dayanakta olmayan ifade: {w}"

    # sayı doğru nesneye mi bağlanmış?
    captions = [m for c in cited if c["kind"] == "scene" for m in lex.caption_counts(c["text_tr"])]
    for m in lex.caption_counts(text):
        mine = [c for c in cited if norm_class(c.get("class", "")) in m["covers"]]
        totals = [c["value"]["count"] for c in mine if "count" in c.get("value", {})]
        ok = {*totals, sum(totals)} | {k["count"] for k in captions if k["covers"] == m["covers"]}
        ok |= {n for c in mine for n in c.get("value", {}).get("by_region", {}).values()} if said else set()
        if m["count"] in ok:
            continue
        if m["count"] in {c["value"]["max_in_frame"] for c in mine if "max_in_frame" in c.get("value", {})}:
            if "aynı anda" in low:
                continue
            return f"\"{m['phrase']}\" aynı anda görülen sayıdır, bu belirtilmemiş"
        if m["count"] in {c["value"]["stationary"] for c in mine if "stationary" in c.get("value", {})} and "yerinde" in low:
            continue
        return f"\"{m['phrase']}\" dayanaktaki sayıyla uyuşmuyor"
    return None


def parse(answer: str) -> list[tuple[str, list[str]]]:
    """Model yanıtı -> [(cümle, dayanak numaraları)]. Numarası olmayan satırın listesi boştur."""
    out = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        m = _CITE_RE.search(line)
        ids = list(dict.fromkeys(re.findall(r"c\d+", m[1]))) if m else []
        body = (line[:m.start()] if m else line).strip()
        if body:
            out.append((body if body[-1] in ".!?" else body + ".", ids))
    return out


def check(answer: str, claims: list[dict], lex: Lexicon, r2: dict) -> tuple[list[dict], list[dict]]:
    """(kabul edilen cümleler, reddedilenler)."""
    known = {c["claim_id"]: c for c in claims if c["status"] == "BELİRLİ"}
    good, bad = [], []
    for text, ids in parse(answer):
        if not ids:
            why = "dayanak numarası yok"
        elif unknown := [i for i in ids if i not in known]:
            why = f"geçersiz dayanak: {', '.join(unknown)}"
        elif len(good) >= r2["max_sentences"]:
            why = "cümle sınırı aşıldı"
        else:
            why = check_sentence(text, [known[i] for i in ids], lex, r2["guarded_words"])
        if why:
            bad.append({"text_tr": text, "reason": why})
        else:
            good.append({"text_tr": text, "claim_ids": ids})
    return good, bad


def build_prompt(rep: dict, r2: dict) -> str:
    facts = [f"[{c['claim_id']}] {c['text_tr']}" for c in rep["claims"] if c["status"] == "BELİRLİ"]
    video = rep["source"]["media_type"] == "video"
    return r2["prompt"].format(medya="videosu" if video else "görüntüsü", video_kurali=r2["video_rule"] if video else "",
                               en_cok=r2["max_sentences"], bilgiler="\n".join(facts))


def _finish(rep: dict, good: list[dict], rejected: list[dict], model: str, prompt_id: str) -> dict:
    out = copy.deepcopy(rep)
    out["system"]["generator"] = "R2"
    if good:
        text = " ".join(s["text_tr"] for s in good)
    else:
        text = "Özet yazılamadı: kanıtla doğrulanan cümle yok. Aşağıdaki maddeler geçerlidir."
    out["narrative"] = {"text_tr": text, "model": model, "prompt_id": prompt_id,
                        "sentences": good, "rejected": rejected}
    head, tail = out["text_tr"].split("\n## ", 1)
    out["text_tr"] = f"{head}\n## Özet\n\n{text}\n\n## {tail}"
    return out


async def build_report_r2(ev: dict, cfg: dict, client, model: str, lex: Lexicon | None = None) -> dict:
    """R1 raporunu kurar, modele özet yazdırır, denetler. En çok cümlesi kabul edilen deneme kullanılır."""
    lex = lex or load_lexicon(str(ROOT / cfg["classes"]))
    r2, rep = cfg["r2"], build_report(ev, cfg, lex)
    best, rejected = [], []
    if any(c["status"] == "BELİRLİ" for c in rep["claims"]):
        messages = [{"role": "user", "content": build_prompt(rep, r2)}]
        for attempt in range(1, r2["max_attempts"] + 1):
            answer, finish = await client.chat(model, messages, return_finish=True, temperature=r2["temperature"],
                                               max_tokens=r2["max_tokens"], extra_body=r2["extra_body"])
            if finish == "length":  # yarım kalan son satır kullanılmaz
                answer = answer.rpartition("\n")[0]
            good, bad = check(answer, rep["claims"], lex, r2)
            rejected += [{"attempt": attempt, **b} for b in bad]
            if len(good) > len(best):
                best = good
            if good and not bad:
                best = good
                break
            notes = "\n".join(f"- {b['text_tr']} ({b['reason']})" for b in bad) or "- Kullanılabilir cümle yok."
            messages = messages[:1] + [{"role": "assistant", "content": answer or "-"}, {
                "role": "user", "content": f"Şu cümleler verilen bilgilerle uyuşmuyor:\n{notes}\n"
                                           "Özeti aynı kurallarla baştan yaz; yalnızca özeti ver."}]
    out = _finish(rep, best, rejected, model, r2["prompt_id"])
    if errs := validate_report(out, ev):
        raise RuntimeError("Üretilen rapor şemaya uymuyor (koddaki hata): " + "; ".join(errs))
    return out


async def _run(a, cfg) -> int:
    paths = [p for pat in a.evidence for p in (sorted(glob.glob(pat)) or [pat])]
    lex = load_lexicon(str(ROOT / cfg["classes"]))
    evs = [(p, json.loads(Path(p).read_text(encoding="utf-8"))) for p in paths]
    if a.dry_run:
        for p, ev in evs:
            print(f"--- {p}\n{build_prompt(build_report(ev, cfg, lex), cfg['r2'])}")
        return 0
    from src.evren.client import EvrenClient
    model = load_config(ROOT / "configs" / "evren.yaml")["models"][cfg["r2"]["model_key"]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    client, bad, written = EvrenClient.from_config(), 0, set()
    try:
        for p, ev in evs:
            try:
                rep = await build_report_r2(ev, cfg, client, model, lex)
                s = rep["source"]
                name = "report_r2_" + re.sub(r"[^\w.-]+", "_", f"{s['dataset']}_{s['id']}")
                if name in written:
                    raise ValueError(f"{s['id']} bu çalıştırmada ikinci kez geldi, ilk rapor korunuyor")
            except ValueError as e:
                print(f"HATA  {p}: {e}")
                bad += 1
                continue
            written.add(name)
            (out / f"{name}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            (out / f"{name}.md").write_text(rep["text_tr"], encoding="utf-8")
            n = rep["narrative"]
            print(f"TAMAM {name}: {len(n['sentences'])} cümle kabul, {len(n['rejected'])} ret")
        print("Kullanım:", client.usage)
    finally:
        await client.aclose()
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Kanıta bağlı kısa özet içeren Türkçe rapor (R2) üretir.")
    ap.add_argument("evidence", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "report.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="istemi yazdırır, API'ye istek göndermez")
    a = ap.parse_args(argv)
    return asyncio.run(_run(a, load_config(a.config)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
