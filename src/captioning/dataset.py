"""Dondurulmuş kimlikler için yalnızca gerekli görüntü/videoları hazırlar.

Referans metinleri çıkarım manifestine alınmaz. ZIP'in tamamı Drive'a açılmaz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
import zlib
from pathlib import Path

from src.common.config import load_config
from src.common.io import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
SUBSETS = {"vrs_eval_500": ("vrsbench", "image", "images_val_zip"),
           "capera_eval_200": ("capera", "video", "videos_zip"),
           "rsicd_eval_300": ("rsicd", "image", "images_zip")}


def digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ids(path: str | Path) -> list[str]:
    ids = Path(path).read_text(encoding="utf-8").splitlines()
    if not ids or any(not x.strip() or x != Path(x).name or "\\" in x for x in ids):
        raise ValueError("Kimlik listesi boş veya geçersiz dosya adı içeriyor")
    if len(ids) != len(set(ids)):
        raise ValueError("Tekrarlanan örnek kimliği")
    return ids


def read_manifest(path: str | Path) -> list[dict]:
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError("Manifest boş veya bulunamadı")
    seen = set()
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise ValueError("Manifestte eksik veya tekrarlanan kimlik")
        seen.add(row["id"])
        if row.get("media_type") not in ("image", "video"):
            raise ValueError("media_type image/video olmalı")
        if row.get("dataset") not in {v[0] for v in SUBSETS.values()} | {"other", "visdrone_mot"}:
            raise ValueError("Bilinmeyen dataset")
        p = Path(row["path"])
        # Göreli yollar manifestin dizinine göredir; çalışma dizinine değil.
        row["path"] = str((Path(path).resolve().parent / p).resolve())
    return rows


def prepare_subset(subset: str, paths: dict, *, media_root: Path | None = None,
                   limit: int | None = None) -> tuple[list[dict], dict]:
    dataset, kind, archive_key = SUBSETS[subset]
    ids_file = ROOT / paths["subsets_dir"] / f"{subset}.txt"
    ids = read_ids(ids_file)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit pozitif olmalı")
        ids = ids[:limit]
    splits = paths["datasets"][dataset].get("media_splits", {}).get("test") if dataset == "capera" else None
    if dataset == "capera" and not splits:
        raise ValueError("CapERA için paths.yaml > media_splits.test gerekli")
    found, provenance = resolve_media(ids, Path(paths["datasets"][dataset][archive_key]),
                                      Path(paths["local_cache"]) / "captioning" / dataset, media_root,
                                      split_components=splits)
    provenance.update(subset=subset, subset_sha256=digest(ids_file), expected=len(ids))
    return [{"id": sid, "dataset": dataset, "media_type": kind, "path": str(found[sid])}
            for sid in ids], provenance


def file_crc(path):
    crc = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            crc = zlib.crc32(chunk, crc)
    return crc


def media_name(value):
    # Özgün ERA'da "Baseball_001 .mp4", CapERA JSON'da "Baseball_001.mp4".
    # Yalnızca uzantı önündeki boşluk düzeltilir; çakışmalar yine hatadır.
    return re.sub(r"\s+(?=\.[^.]+$)", "", Path(value).name)


def resolve_media(ids, archive: Path, cache_root: Path, media_root: Path | None = None, *, split_components=None):
    if any(sid != Path(sid).name or "\\" in sid for sid in ids):
        raise ValueError("Güvensiz medya kimliği")
    found, provenance = {}, {}
    wanted = set(ids)
    normalize = lambda value: value.lower().replace(" ", "_").replace("-", "_")
    def matching_split(parts):
        return not split_components or bool(set(map(normalize, parts)) & set(map(normalize, split_components)))
    if split_components:
        provenance["split_components"] = split_components
    if media_root is not None:
        for p in sorted(media_root.rglob("*")):
            name = media_name(p)
            if p.is_file() and name in wanted and matching_split(p.parts[:-1]):
                if name in found:
                    raise ValueError(f"Belirsiz medya adı (birden fazla eşleşme): {name}")
                found[name] = p.resolve()
        missing = set(ids) - found.keys()
        if missing:
            raise FileNotFoundError(f"{len(missing)} medya bulunamadı: {sorted(missing)[:3]}")
        provenance["media_root"] = str(media_root.resolve())
    else:
        # Arşiv SHA'sı: aynı isimde yenilenen ZIP eski önbelleği kullanamaz.
        archive_sha = digest(archive)
        cache = cache_root / archive_sha
        if split_components:
            cache /= hashlib.sha256(json.dumps(sorted(split_components)).encode()).hexdigest()[:12]
        provenance.update(archive=str(archive), archive_sha256=archive_sha)
        with zipfile.ZipFile(archive) as z:
            members = {}
            for info in z.infolist():
                name = media_name(info.filename)
                if name in wanted and not info.is_dir() and matching_split(Path(info.filename).parts[:-1]):
                    if name in members:
                        raise ValueError(f"ZIP içinde belirsiz medya adı: {name}")
                    members[name] = info
            missing = set(ids) - members.keys()
            if missing:
                raise FileNotFoundError(f"ZIP içinde {len(missing)} medya eksik: {sorted(missing)[:3]}")
            cache.mkdir(parents=True, exist_ok=True)
            provenance["archive_members"] = {sid: members[sid].filename for sid in ids}
            for sid in ids:
                info = members[sid]
                dest = cache / sid  # arşivdeki dizin adları kullanılmaz (zip-slip önlenir)
                # Boyut + CRC aynı boyuttaki bozulmaları da yakalar.
                if not dest.exists() or dest.stat().st_size != info.file_size or file_crc(dest) != info.CRC:
                    temp = dest.with_suffix(dest.suffix + ".partial")
                    try:
                        with z.open(info) as src, temp.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        temp.replace(dest)
                    finally:
                        temp.unlink(missing_ok=True)
                found[sid] = dest.resolve()
    return found, provenance


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subset", choices=SUBSETS, required=True)
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--media-root", type=Path, help="ZIP yerine önceden açılmış medya dizini")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    rows, provenance = prepare_subset(a.subset, load_config(a.paths), media_root=a.media_root, limit=a.limit)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    a.out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"{len(rows)} medya hazır: {a.out}")


if __name__ == "__main__":
    main()
