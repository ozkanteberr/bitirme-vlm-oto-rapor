"""report.json doğrulama.

    errors = validate_report(report, evidence)   # boş liste = geçerli
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "report.schema.json"


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))


def evidence_hash(ev: dict) -> str:
    return hashlib.sha256(json.dumps(ev, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def validate_report(rep: dict, ev: dict | None = None) -> list[str]:
    """Şema kontrolü; kanıt verilirse dayanakların gerçekten kanıtta bulunduğu da denetlenir."""
    errors = [f"{'/'.join(map(str, e.absolute_path)) or '(kök)'}: {e.message}"
              for e in _validator().iter_errors(rep)]
    if errors:
        return errors

    ids = [c["claim_id"] for c in rep["claims"]]
    if len(ids) != len(set(ids)):
        errors.append("claims: claim_id tekrar ediyor")
    for c in rep["claims"]:
        if c["text_tr"] not in rep["text_tr"]:
            errors.append(f"{c['claim_id']}: iddia metni raporda yok")
    if nar := rep.get("narrative"):
        ok = {c["claim_id"] for c in rep["claims"] if c["status"] == "BELİRLİ"}
        if nar["text_tr"] not in rep["text_tr"]:
            errors.append("narrative: özet metni raporda yok")
        for s in nar.get("sentences", []):
            if bad := [i for i in s["claim_ids"] if i not in ok]:
                errors.append(f"narrative: {', '.join(bad)} BELİRLİ bir iddia değil")
    if ev is None:
        return errors

    if rep["source"] != ev["source"]:
        errors.append("source: kanıt dosyasıyla aynı değil")
    if rep["system"]["evidence_sha256"] != evidence_hash(ev):
        errors.append("system: rapor bu kanıt dosyasından üretilmemiş")
    boxes = {d["det_id"]: d["bbox"] for d in ev.get("detections", [])}
    tracks = {t["track_id"] for t in ev.get("tracks", [])}
    for c in rep["claims"]:
        r, cid = c["refs"], c["claim_id"]
        errors += [f"{cid}: '{b}' kanıtta yok" for b in r.get("blocks", []) if b not in ev]
        errors += [f"{cid}: det_id '{d}' kanıtta yok" for d in r.get("det_ids", []) if d not in boxes]
        errors += [f"{cid}: track_id '{t}' kanıtta yok" for t in r.get("track_ids", []) if t not in tracks]
        errors += [f"{cid}: kutu {b['det_id']} kanıttakiyle aynı değil"
                   for b in r.get("boxes", []) if boxes.get(b["det_id"]) != b["bbox"]]
    return errors
