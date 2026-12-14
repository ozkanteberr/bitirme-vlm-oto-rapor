"""evidence.json doğrulama ve yardımcılar.

Kullanım:
    from src.evidence.schema import validate_evidence, bbox_to_region
    errors = validate_evidence(ev)      # boş liste = geçerli
    bbox_to_region([10, 10, 50, 50], width=512, height=512)  # -> "sol-üst"

Komut satırı:
    python -m src.evidence.schema dosya1.json dosya2.json ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "evidence.schema.json"

# 3x3 ızgara: satır (üst, orta, alt) x sütun (sol, orta, sağ)
REGIONS = [
    ["sol-üst", "üst", "sağ-üst"],
    ["sol", "merkez", "sağ"],
    ["sol-alt", "alt", "sağ-alt"],
]

_validator = None


def _get_validator() -> Draft202012Validator:
    global _validator
    if _validator is None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        _validator = Draft202012Validator(schema)
    return _validator


def bbox_to_region(bbox, width: int, height: int) -> str:
    """Kutunun merkezinin 3x3 ızgarada düştüğü bölge."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    col = min(int(3 * cx / width), 2)
    row = min(int(3 * cy / height), 2)
    return REGIONS[max(row, 0)][max(col, 0)]


def validate_evidence(ev: dict) -> list[str]:
    """Şema kontrolü + şemanın ifade edemediği tutarlılık kontrolleri.
    Hata mesajlarının listesini döndürür (boşsa dosya geçerli)."""
    errors = [
        f"{'/'.join(map(str, e.absolute_path)) or '(kök)'}: {e.message}"
        for e in _get_validator().iter_errors(ev)
    ]
    if errors:
        return errors  # yapı bozuksa aşağıdaki kontroller anlamsız

    src = ev["source"]
    W, H = src["width"], src["height"]
    is_video = src["media_type"] == "video"
    n_frames = src.get("n_frames")
    track_ids = {t["track_id"] for t in ev.get("tracks", [])}
    module_names = {m["name"] for m in ev["modules"]}

    # Her içerik bloğunu üreten modül listede olmalı
    for block, module in [("caption", "captioning"), ("event", "events"),
                          ("detections", "detection"), ("tracks", "tracking")]:
        if ev.get(block) and module not in module_names:
            errors.append(f"{block}: '{module}' modülü modules listesinde yok")

    if not is_video:
        for key in ("event", "tracks"):
            if ev.get(key):
                errors.append(f"{key}: yalnızca video için kullanılabilir")

    for i, d in enumerate(ev.get("detections", [])):
        x1, y1, x2, y2 = d["bbox"]
        if not (x1 < x2 <= W and y1 < y2 <= H):
            errors.append(f"detections/{i}: bbox görüntü dışında veya ters ({d['bbox']}, {W}x{H})")
        elif d["region"] != bbox_to_region(d["bbox"], W, H):
            errors.append(f"detections/{i}: region '{d['region']}' ama bbox merkezi "
                          f"'{bbox_to_region(d['bbox'], W, H)}' bölgesinde")
        if is_video and "frame" not in d:
            errors.append(f"detections/{i}: videoda frame alanı zorunlu")
        if n_frames is not None and d.get("frame", 0) >= n_frames:
            errors.append(f"detections/{i}: frame {d['frame']} >= n_frames {n_frames}")
        if d.get("track_id") and d["track_id"] not in track_ids:
            errors.append(f"detections/{i}: track_id '{d['track_id']}' tracks içinde yok")

    for i, t in enumerate(ev.get("tracks", [])):
        if t["first_frame"] > t["last_frame"] or t["start_s"] > t["end_s"]:
            errors.append(f"tracks/{i}: başlangıç bitişten sonra")
        if n_frames is not None and t["last_frame"] >= n_frames:
            errors.append(f"tracks/{i}: last_frame {t['last_frame']} >= n_frames {n_frames}")

    for i, c in enumerate(ev.get("counts", [])):
        if c["method"] == "tracking":
            n = sum(1 for t in ev.get("tracks", []) if t["class"] == c["class"])
            if n != c["count"]:
                errors.append(f"counts/{i}: '{c['class']}' sayısı {c['count']} ama {n} iz var")
        if c["method"] == "tracking" and not is_video:
            errors.append(f"counts/{i}: tracking yöntemi yalnızca videoda")
        if "by_region" in c and sum(c["by_region"].values()) != c["count"]:
            errors.append(f"counts/{i}: by_region toplamı count ile tutmuyor")

    return errors


def main(paths: list[str]) -> int:
    bad = 0
    for p in paths:
        errs = validate_evidence(json.loads(Path(p).read_text(encoding="utf-8")))
        print(f"{'GEÇERLİ' if not errs else 'HATALI '}  {p}")
        for e in errs:
            print("   -", e)
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
