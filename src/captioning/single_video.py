"""CapERA TEST bölümünden tek videoyu çıkarır ve ilk rapor için uygunluğunu denetler (Ç3). API çağırmaz.

    python -m src.captioning.single_video --id TrafficCollision_034.mp4 --out <klasör>
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.captioning.dataset import ROOT, read_ids, resolve_media
from src.common.config import load_config
from src.evren.media import video_info


def extract(sid: str, paths: dict, limits: dict, out: Path):
    if sid in read_ids(ROOT / "data/subsets/capera_eval_200.txt"):
        raise ValueError(f"{sid} değerlendirme kümesinde; ilk rapor için başka video seçin")
    capera = paths["datasets"]["capera"]
    # Aynı ad eğitimde de var: yalnızca Test klasörü kabul edilir.
    found, provenance = resolve_media([sid], Path(capera["videos_zip"]), Path(paths["local_cache"]) / "captioning/capera",
                                      split_components=capera["media_splits"]["test"])
    info, size = video_info(found[sid]), Path(found[sid]).stat().st_size
    problems = [text for bad, text in (
        (info["duration_s"] > limits["max_video_duration_s"], f"süre {info['duration_s']:.1f} sn"),
        (size > limits["max_video_bytes"], f"boyut {size} bayt"),
        (info["width"] * info["height"] > limits["max_video_pixels"], f"{info['width']}x{info['height']} piksel")) if bad]
    if problems:
        raise ValueError(f"{sid} EVREN sınırını aşıyor: " + ", ".join(problems))
    out.mkdir(parents=True, exist_ok=True)
    dest = out / sid
    if not dest.exists():
        shutil.copyfile(found[sid], dest)
    report = {"id": sid, "bytes": size, "archive_member": provenance["archive_members"][sid],
              **{k: info[k] for k in ("width", "height", "fps", "n_frames", "duration_s")}}
    (out / "video_bilgisi.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", required=True)
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--config", default=str(ROOT / "configs/captioning.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    dest, report = extract(a.id, load_config(a.paths), load_config(a.config)["media"], a.out)
    print(json.dumps(report, ensure_ascii=False))
    print(f"Uygun: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
