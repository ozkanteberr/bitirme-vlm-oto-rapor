"""R1: evidence.json -> şablonla doldurulmuş Türkçe rapor.

Model çağırmaz, rastgelelik içermez: aynı kanıt her zaman aynı raporu verir.
Kanıtta olmayan ya da güvenilir bulunmayan bilgi "BELİRSİZ" yazılır; nedeni de belirtilir.

Kullanım:
    python -m src.report.r1 schemas/examples/*.json --out outputs/rapor_deneme
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.common.config import load_config
from src.common.text import tr_capitalize, tr_lower
from src.evidence.schema import REGIONS, validate_evidence
from src.report.lexicon import Lexicon, load_lexicon, norm_class
from src.report.schema import evidence_hash, validate_report

ROOT = Path(__file__).resolve().parents[2]
REGION_ORDER = [r for row in REGIONS for r in row]
CAPTION, MODEL, SOURCE = "metinsel_aciklama", "model_tespiti", "kaynak_bilgisi"


def _num(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


# Cümle sonu: noktalama + boşluk + büyük harf ("4.5 m" ve "3. kat" bölünmez; rakamla başlayan cümle öncekinde kalır).
_SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ"“])')
# Önceki cümledeki nesneleri anlatan cümle başları. Önceki cümle belirsizse bunlar da tek başına anlamlı değildir.
_FOLLOWS = re.compile(r"(?:bu(?! görüntü| video| sahne| kare)|bunlar\w*|bunun|onlar\w*|onun|biri(?:si|nin|nde|ne|ni|nci\w*)?|"
                      r"diğer\w*|öbür\w*|ilk\w*|ikinci\w*|üçüncü\w*|her iki\w*|her bir\w*|hepsi\w*|tümü\w*|tamamı\w*|"
                      r"söz konusu)(?!\w)")


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE.split(text.strip()) if s]


def _regions_text(counter: dict) -> str:
    return ", ".join(f"{r} bölgede {counter[r]}" for r in REGION_ORDER if counter.get(r))


class _Builder:
    def __init__(self, ev: dict, cfg: dict, lex: Lexicon):
        self.ev, self.cfg, self.lex = ev, cfg, lex
        self.thr = cfg["thresholds"]
        self.video = ev["source"]["media_type"] == "video"
        self.modules = {m["name"] for m in ev["modules"]}
        self.known = self._detector_classes()
        # Sınıf -> güven sınırı (None: model bu sınıfta hiçbir puanda yeterince güvenilir değil)
        self.min_scores: dict[str, float | None] = {}
        for m in ev["modules"]:
            if m["name"] == "detection":
                self.min_scores |= {norm_class(c): t for c, t in cfg.get("detector_min_score", {}).get(m["model"], {}).items()}
        self.claims: list[dict] = []

    def _detector_classes(self) -> set[str]:
        """Tespit modelinin tanıdığı sınıflar. Tanımadığı nesneyi bulamaması "yok" anlamına gelmez."""
        known = set()
        for m in self.ev["modules"]:
            if m["name"] == "detection":
                if m["model"] not in self.cfg["detector_classes"]:
                    raise ValueError(f"tespit modeli '{m['model']}' için sınıf listesi yok "
                                     "(configs/report.yaml > detector_classes)")
                known |= set(map(norm_class, self.cfg["detector_classes"][m["model"]]))
        return known

    def add(self, kind, question, text, basis, refs=None, reason=None, cls=None, value=None):
        c = {"claim_id": f"c{len(self.claims) + 1}", "kind": kind, "question": question}
        if cls:
            c["class"] = cls
        c["status"] = "BELİRSİZ" if reason else "BELİRLİ"
        if reason:
            c["reason"] = reason
            text = f"{text}: BELİRSİZ ({reason})."
        c["text_tr"] = text
        if value is not None:
            c["value"] = value
        c["basis"], c["refs"] = basis, refs or {}
        self.claims.append(c)

    def min_score(self, cls: str) -> float | None:
        return self.min_scores.get(norm_class(cls), self.thr["object_min_score"])

    # ---- sınıf başına dayanak ----
    def facts(self) -> list[dict]:
        """Her nesne sınıfı için sayı, dayanak tespit/izler ve varsa belirsizlik nedeni."""
        dets, tracks = defaultdict(list), defaultdict(list)
        for d in self.ev.get("detections", []):
            dets[d["class"]].append(d)
        for t in self.ev.get("tracks", []):
            tracks[t["class"]].append(t)
        given: dict[str, dict] = {}
        rank = {"tracking": 0, "detection": 1, "vlm": 2}
        for c in self.ev.get("counts", []):  # aynı sınıf iki yöntemle sayılmışsa güvenilir olanı al
            if c["class"] not in given or rank[c["method"]] < rank[given[c["class"]]["method"]]:
                given[c["class"]] = c

        out = []
        for cls in sorted(set(dets) | set(tracks) | set(given)):
            c = given.get(cls, {})
            cut = c.get("score_threshold", self.thr["object_min_score"])
            good = [d for d in dets[cls] if d["score"] >= cut]
            method = c.get("method") or ("tracking" if tracks[cls] else "detection")
            per_frame = Counter(d["frame"] for d in good) if self.video else {}
            peak = max(per_frame.items(), key=lambda kv: (kv[1], -kv[0]), default=None)
            if method == "tracking":
                support = tracks[cls]
                scores = [t["mean_score"] for t in support]
            else:
                support, scores = good, [d["score"] for d in good]
            count = c.get("count", len(support))
            if not count and not support and cls not in given:
                continue  # yalnızca eşik altı tespit var

            reason, low_reason = None, None
            limit = self.min_score(cls)
            if scores and limit is None:
                low_reason = "tespit modeli bu sınıfta doğrulama verisinde yeterince güvenilir bulunmadı"
            elif scores:
                low = sum(s < limit for s in scores)
                if low / len(scores) > self.thr["max_low_conf_share"]:
                    low_reason = f"{len(scores)} {'izin' if method == 'tracking' else 'tespitin'} {low} tanesi düşük güvenli"
            if method == "vlm" and not self.cfg["trust_vlm_counts"]:
                reason = f"sayı yalnızca görüntü-dil modelinin tahmini ({count}), tespitle doğrulanmadı"
            elif method == "detection" and self.video:
                reason = "nesne takibi yapılmadı, aynı nesne farklı karelerde yeniden sayılmış olabilir"
            elif method != "vlm" and len(support) != count:
                reason = f"bildirilen sayı {count}, dayanağı bulunan {'iz' if method == 'tracking' else 'tespit'} {len(support)}"
            else:
                reason = low_reason
            given_tr = c.get("class_tr") or next((x.get("class_tr") for x in dets[cls] + tracks[cls]), None)
            out.append({"class": cls, "tr": self.lex.object_tr(cls, given_tr), "count": count, "method": method,
                        "dets": good, "tracks": tracks[cls], "peak": peak, "per_frame": per_frame, "reason": reason, "low": low_reason})
        return sorted(out, key=lambda f: (-f["count"], f["tr"], f["class"]))

    def caption_conflicts(self, facts: list[dict]) -> tuple[dict[int, list[str]], dict[str, str], list[tuple]]:
        """Betimlemedeki kesin sayılar tespitle uyuşmuyorsa: (cümle sırası -> nedenler, sınıf -> neden).
        Üçüncü değer: tespitin denetleyemediği sayılar ve nedeni; bunlar ne çelişki ne doğrulama sayılır.
        Modelin tanımadığı nesneler ile güvenilir bulamadığı (güven sınırı null) sınıflar böyledir."""
        scene, by_class, unchecked = defaultdict(list), {}, []
        if "caption" not in self.ev or "detection" not in self.modules:
            return scene, by_class, unchecked
        groups = defaultdict(list)
        for i, sentence in enumerate(sentences(self.ev["caption"]["text_tr"])):
            for m in self.lex.caption_counts(sentence):
                groups[m["covers"]].append({**m, "sentence": i})
        for covers, mentions in groups.items():
            if not covers & self.known:
                if not any(norm_class(f["class"]) in covers for f in facts):
                    unchecked.append((mentions, "tespit modeli bu nesneyi tanımıyor, sayı doğrulanamadı"))
                continue
            hit = [f for f in facts if norm_class(f["class"]) in covers and f["method"] != "vlm"]
            total = sum(f["count"] for f in hit)
            ok = {total}
            if self.video:  # videoda betimleme tek bir anı da anlatıyor olabilir
                frames = Counter()
                for f in hit:
                    frames.update(f["per_frame"])
                ok |= set(frames.values())
            # "Solda iki, sağda üç uçak": tek tek ya da toplamı tutuyorsa çelişki yok.
            # "Dört küçük saha" ise bir alt grup olabilir; yalnızca toplamı aşarsa çelişkidir.
            exact = [m["count"] for m in mentions if not m["partial"]]
            said = sum(m["count"] for m in mentions)
            agrees = said in ok or any(n in ok for n in exact) or (not exact and said <= max(ok))
            # Model bu nesnelerin bir türünü sık kaçırıyorsa betimlemedeki fazla sayı ondan olabilir: çelişki denmez.
            # Güvenilir sınıflarda bulunan, betimlemede denenden çoksa çelişki kalır.
            weak = any(self.min_score(c) is None for c in covers & self.known)
            solid = sum(f["count"] for f in hit if self.min_score(f["class"]) is not None)
            if not agrees and weak and said >= solid:
                unchecked.append((mentions, "tespit modeli bu nesneyi yeterince güvenilir bulamıyor, sayı doğrulanamadı"))
            elif not agrees:
                m = {"phrase": "\" ve \"".join(m["phrase"] for m in mentions)}
                found = f"tespitte {total}" if total else "tespitte yok"
                for i in sorted({x["sentence"] for x in mentions}):
                    scene[i].append(f"betimlemede \"{m['phrase']}\" geçiyor, {found}")
                for f in hit:
                    by_class.setdefault(f["class"], f"betimlemede \"{m['phrase']}\" geçiyor, {found}")
        return scene, by_class, unchecked

    # ---- iddialar ----
    def build(self) -> list[dict]:
        facts = self.facts()
        scene_reasons, conflicts, unchecked = self.caption_conflicts(facts)
        self.scene(scene_reasons)
        if self.video:
            self.event()
        self.objects(facts, conflicts)
        for mentions, reason in unchecked:
            phrases = "\" ve \"".join(m["phrase"] for m in mentions)
            self.add("count", "kaç", f"Betimlemedeki \"{phrases}\" sayısı", [CAPTION], {"blocks": ["caption"]},
                     reason=reason,
                     value={"caption_counts": [m["count"] for m in mentions]})
        return self.claims

    def scene(self, reasons):
        cap = self.ev.get("caption")
        if not cap:
            self.add("scene", "ne", "Sahne özeti", [], reason="betimleme yok")
            return
        # Her cümle ayrı iddiadır: birindeki yanlış sayı ötekileri belirsiz yapmaz.
        unsure_before = False
        for i, text in enumerate(sentences(cap["text_tr"])):
            why = reasons.get(i, [])
            if not why and unsure_before and _FOLLOWS.match(tr_lower(text)):
                why = ["belirsiz olan önceki cümleye bağlı"]
            unsure_before = bool(why)
            self.add("scene", "ne", text.rstrip(".") if why else text, [CAPTION], {"blocks": ["caption"]},
                     reason="; ".join(why) or None, value={"caption": text})

    def event(self):
        e = self.ev.get("event")
        if not e:
            self.add("event", "ne", "Olay", [], reason="olay sınıflandırma sonucu yok")
            return
        name = self.lex.event_tr(e["label"], e.get("label_tr"))
        others = [k for k in e.get("top_k", []) if k["label"] != e["label"]]
        second = max(others, key=lambda k: k["score"], default=None)
        reason = None
        if e["score"] < self.thr["event_min_score"]:
            reason = f"en olası sınıf \"{name}\", skor {_num(e['score'], 2)}"
        elif second and e["score"] - second["score"] < self.thr["event_min_margin"]:
            reason = f"\"{name}\" ile \"{self.lex.event_tr(second['label'])}\" skorları birbirine çok yakın"
        if reason:
            text = "Olay"
        elif e["label"].lower() == self.lex.no_event:
            text = f"Belirgin bir olay görülmüyor (skor {_num(e['score'], 2)})."
        else:
            text = f"Olay: {name} (skor {_num(e['score'], 2)})."
        self.add("event", "ne", text, [MODEL], {"blocks": ["event"]}, reason=reason,
                 value={"label": e["label"], "score": e["score"]})

    def objects(self, facts, conflicts):
        if not facts:
            if "detection" in self.modules:
                self.add("count", "kaç", "Tespit modelinin tanıdığı nesnelerden eşik üstünde bulunan yok.", [MODEL], value={"count": 0})
            else:
                self.add("count", "kaç", "Nesneler ve sayıları", [], reason="nesne tespiti yapılmadı")
            return
        for f in facts:
            self.count(f, conflicts.get(f["class"]))
            if f["method"] == "vlm" or not (f["dets"] or f["tracks"]):
                if f["count"]:
                    self.add("location", "nerede", f"{tr_capitalize(f['tr'])} konumu", [], cls=f["class"],
                             reason="konum veren tespit yok")
                continue
            self.location(f)
            if self.video:
                self.time(f)
                self.motion(f)

    def count(self, f, conflict):
        name, n = tr_capitalize(f["tr"]), f["count"]
        refs = {"track_ids": [t["track_id"] for t in f["tracks"]]} if f["method"] == "tracking" \
            else {"det_ids": [d["det_id"] for d in f["dets"]]}
        if any(c["class"] == f["class"] for c in self.ev.get("counts", [])):
            refs["blocks"] = ["counts"]
        value = {"count": n, "method": f["method"]}
        basis = [CAPTION] if f["method"] == "vlm" else [MODEL]
        reason = f["reason"] or conflict
        if reason:
            text = f"{name} sayısı"
        elif not n:
            text = f"{name} tespit edilmedi."
        elif f["method"] == "tracking":
            text = f"{name}: video boyunca {n} farklı nesne."
        else:
            text = f"{name}: {n} adet."
        self.add("count", "kaç", text, basis, refs, reason=reason, cls=f["class"], value=value)
        if f["peak"]:  # takip sayısından ayrı: tek karede görülen en yüksek sayı
            frame, k = f["peak"]
            # Sayı düşük güvenliyse aynı tespitlere dayanan bu bilgi de, konum ve zaman da kesin verilmez.
            self.add("count", "kaç", f"{name}, aynı anda görülen en yüksek sayı" if f["low"] else
                     f"{name}: incelenen karelerde aynı anda en çok {k} adet (kare {frame}).", [MODEL],
                     {"det_ids": [d["det_id"] for d in f["dets"] if d["frame"] == frame], "frames": [frame, frame]},
                     reason=f["low"], cls=f["class"], value={"max_in_frame": k, "frame": frame})

    def location(self, f):
        name = tr_capitalize(f["tr"])
        best = sorted(f["dets"], key=lambda d: -d["score"])[:self.cfg["max_boxes_per_claim"]]
        refs = {"boxes": [{k: d[k] for k in ("det_id", "bbox", "frame") if k in d} for d in best]}
        if f["tracks"]:
            by = Counter(t["start_region"] for t in f["tracks"])
            text = f"{name} konumu (ilk görüldüğü yer): {_regions_text(by)}."
            refs["track_ids"] = [t["track_id"] for t in f["tracks"]]
        elif self.video:
            frame = f["peak"][0]
            shown = [d for d in f["dets"] if d["frame"] == frame]
            by = Counter(d["region"] for d in shown)
            text = f"{name} konumu (kare {frame}): {_regions_text(by)}."
            refs = {"boxes": [b for b in refs["boxes"] if b["frame"] == frame],
                    "det_ids": [d["det_id"] for d in shown], "frames": [frame, frame]}
        else:
            by = Counter(d["region"] for d in f["dets"])
            text = f"{name} konumu: {_regions_text(by)}."
            refs["det_ids"] = [d["det_id"] for d in f["dets"]]
        self.add("location", "nerede", f"{name} konumu" if f["low"] else text, [MODEL], refs, reason=f["low"], cls=f["class"],
                 value={"by_region": dict(by)})

    def time(self, f):
        name, fps = tr_capitalize(f["tr"]), self.ev["source"]["fps"]
        if f["tracks"]:
            a = min(f["tracks"], key=lambda t: t["first_frame"])
            b = max(f["tracks"], key=lambda t: t["last_frame"])
            f0, f1, s0, s1 = a["first_frame"], b["last_frame"], a["start_s"], b["end_s"]
            refs = {"track_ids": sorted({a["track_id"], b["track_id"]})}
        else:
            a, b = min(f["dets"], key=lambda d: d["frame"]), max(f["dets"], key=lambda d: d["frame"])
            f0, f1 = a["frame"], b["frame"]
            s0, s1 = a.get("time_s", f0 / fps), b.get("time_s", f1 / fps)
            refs = {"det_ids": sorted({a["det_id"], b["det_id"]})}
        refs["frames"] = [f0, f1]
        tol = self.thr["time_tolerance_s"]
        ok = abs(s0 - f0 / fps) <= tol and abs(s1 - f1 / fps) <= tol
        reason = f["low"] if ok else "saniye bilgisi kare numarası ve kare hızıyla uyuşmuyor"
        # İlk ve son görülme bildirilir; arada hiç kaybolmadığı iddia edilmez.
        self.add("time", "ne zaman",
                 f"{name}: ilk {_num(s0)}. saniyede, son {_num(s1)}. saniyede görüldü (kare {f0}–{f1})." if not reason
                 else f"{name} görülme zamanı (kare {f0}–{f1})",
                 [MODEL, SOURCE], refs, cls=f["class"],
                 reason=reason,
                 value={"start_s": s0, "end_s": s1, "first_frame": f0, "last_frame": f1})

    def motion(self, f):
        limit = self.min_score(f["class"])
        sure = [t for t in f["tracks"] if limit is not None and t["mean_score"] >= limit]
        still = [t["track_id"] for t in sure if t.get("moved") is False]
        if still:
            self.add("motion", "nerede", f"{tr_capitalize(f['tr'])}: {len(still)} nesne görüldüğü sürece yerinde kaldı "
                     f"({', '.join(still)}).", [MODEL], {"track_ids": still}, cls=f["class"], value={"stationary": len(still)})
        # "moved" yoksa kamera ölçülememiştir; bölge değişimi olduğu gibi bildirilir ve altına not düşülür.
        moved = [t for t in sure if t["start_region"] != t["end_region"]
                 and t.get("moved", "net_shift" not in t)]
        moved.sort(key=lambda t: (-(t["last_frame"] - t["first_frame"]), t["track_id"]))
        for t in moved[:self.cfg["max_motions_per_class"]]:
            self.add("motion", "nerede",
                     f"{tr_capitalize(f['tr'])} (iz {t['track_id']}): görüntüde {t['start_region']} bölgeden "
                     f"{t['end_region']} bölgeye geçti ({_num(t['start_s'])}–{_num(t['end_s'])} sn).",
                     [MODEL], {"track_ids": [t["track_id"]], "frames": [t["first_frame"], t["last_frame"]]},
                     cls=f["class"], value={"from": t["start_region"], "to": t["end_region"]})


def _render(ev: dict, claims: list[dict], version: str) -> str:
    s = ev["source"]
    video = s["media_type"] == "video"
    size = f"{s['width']}×{s['height']} piksel"
    if video:
        size += f", {_num(s['duration_s'])} sn, {s['n_frames']} kare, saniyede {s['fps']:g} kare"
    lines = [f"# Rapor: {s['id']}", "",
             f"**Kaynak:** {s['dataset']}, {'video' if video else 'görüntü'}, {size}", ""]

    def section(title, kinds, empty=None):
        rows = [c for c in claims if c["kind"] in kinds and c["status"] == "BELİRLİ"]
        if not rows:
            rows_txt = [empty or "BELİRSİZ (ayrıntı: Belirsiz bilgiler)"]
        elif title == "Sahne özeti":
            rows_txt = [" ".join(c["text_tr"] for c in rows)]
        else:
            rows_txt = [f"- {c['text_tr']}" for c in rows]
        lines.extend([f"## {title}", "", *rows_txt, ""])

    section("Sahne özeti", {"scene"})
    if video:
        section("Olay", {"event"})
    section("Nesneler", {"count", "location", "time", "motion"})
    unclear = [c for c in claims if c["status"] == "BELİRSİZ"]
    lines += ["## Belirsiz bilgiler", "", *([f"- {c['text_tr']}" for c in unclear] or ["Yok."]), ""]
    if ev.get("warnings"):
        lines += ["## Uyarılar", "", *[f"- {w}" for w in ev["warnings"]], ""]
    notes = ["Konumlar görüntünün 3×3 bölünmesine göredir; coğrafi yön belirtmez."]
    if any(c["kind"] == "motion" for c in claims):
        notes.append("Hareket bilgisi kamera hareketi hesaba katılarak verildi; bölgeler görüntü içindedir."
                     if any("net_shift" in t for t in ev.get("tracks", [])) else
                     "Yer değiştirmeler görüntü içindedir; kameranın hareketinden de kaynaklanabilir.")
    mods = ", ".join(f"{m['name']}: {m['model']}" + (f" ({m['version']})" if m.get("version") else "")
                     for m in ev["modules"])
    lines += ["---", "", *notes, "", f"Modeller: {mods}. Şablon: {version}."]
    return "\n".join(lines) + "\n"


def build_report(ev: dict, cfg: dict, lex: Lexicon | None = None) -> dict:
    """Geçerli bir kanıt sözlüğünden rapor sözlüğü üretir. Kanıt bozuksa ValueError."""
    if errs := validate_evidence(ev):
        raise ValueError("Geçersiz kanıt: " + "; ".join(errs))
    lex = lex or load_lexicon(str(ROOT / cfg["classes"]))
    builder = _Builder(ev, cfg, lex)
    claims, used = builder.build(), builder.min_scores
    rep = {
        "schema_version": "0.1",
        "source": ev["source"],
        "system": {"generator": "R1", "template_version": cfg["template_version"],
                   "evidence_sha256": evidence_hash(ev), "thresholds": {**cfg["thresholds"], **({"detector_min_score": used} if used else {})},
                   "modules": ev["modules"]},
        "claims": claims,
        "warnings": ev.get("warnings", []),
        "text_tr": _render(ev, claims, cfg["template_version"]),
    }
    if errs := validate_report(rep, ev):
        raise RuntimeError("Üretilen rapor şemaya uymuyor (koddaki hata): " + "; ".join(errs))
    return rep


def report_name(source: dict) -> str:
    """Rapor dosyasının uzantısız adı."""
    return "report_" + re.sub(r"[^\w.-]+", "_", f"{source['dataset']}_{source['id']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="evidence.json dosyalarından şablonlu Türkçe rapor üretir.")
    ap.add_argument("evidence", nargs="+")
    ap.add_argument("--out", required=True, help="report_*.json ve report_*.md dosyalarının yazılacağı klasör")
    ap.add_argument("--config", default=str(ROOT / "configs" / "report.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [p for pat in a.evidence for p in (sorted(glob.glob(pat)) or [pat])]  # PowerShell * açmaz
    bad, written = 0, set()
    for p in paths:
        try:
            rep = build_report(json.loads(Path(p).read_text(encoding="utf-8")), cfg)
            s = rep["source"]
            name = report_name(s)
            if name in written:
                raise ValueError(f"{s['id']} bu çalıştırmada ikinci kez geldi, ilk rapor korunuyor")
        except (OSError, ValueError) as e:
            print(f"HATA  {p}: {e}")
            bad += 1
            continue
        written.add(name)
        (out / f"{name}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / f"{name}.md").write_text(rep["text_tr"], encoding="utf-8")
        n = sum(c["status"] == "BELİRSİZ" for c in rep["claims"])
        print(f"TAMAM {name}: {len(rep['claims'])} iddia, {n} belirsiz")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
