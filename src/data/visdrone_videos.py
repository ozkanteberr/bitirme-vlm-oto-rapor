"""VisDrone-MOT kare klasörlerini inceler ve seçilen dizileri mp4'e çevirir (gold_40 için 5 dizi).

    python -m src.data.visdrone_videos incele --out <klasör>                      # tablo + örnek kareler
    python -m src.data.visdrone_videos cevir --ids <dizi> [<dizi> ...] --out <Drive>/outputs/gold_visdrone

Betimleme ve olay kodu yalnızca video okur; takip ve tespit özgün karelerle çalışır. Bu yüzden videoda kare atlanmaz,
boyut değişmez ve kare hızı configs/tracking.yaml `fps_default` ile aynıdır: yoksa rapordaki saniyeler tutmaz.
Videonun genişliği veya yüksekliği tekse H.264 gereği sağa/alta bir piksel siyah kenar eklenir (kutular kaymaz).
İnceleme yalnızca insan etiketlerini ve kareleri kullanır; hiçbir modelin sonucuna bakmaz.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from src.common.config import load_config
from src.detection.visdrone import class_maps, ensure_extracted, keep_box, read_annotations


def frame_files(folder: Path) -> list[Path]:
    """Kareler 0000001.jpg'den başlayıp aralıksız gitmeli; eksik kare zaman bilgisini kaydırır."""
    files = sorted(Path(folder).glob("*.jpg"))
    if not files or [f.stem for f in files] != [f"{i:07d}" for i in range(1, len(files) + 1)]:
        raise ValueError(f"{folder}: kare yok veya numaralarda boşluk var")
    return files


def describe(split_dir: Path, seq: str, vis2yolo: dict, names_tr: list[str], fps: float) -> dict:
    files = frame_files(split_dir / "sequences" / seq)
    height, width = cv2.imread(str(files[0])).shape[:2]
    light = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE).mean() for f in files[::max(1, len(files) // 10)]]
    boxes = [b for b in read_annotations(split_dir / "annotations" / f"{seq}.txt") if keep_box(b, vis2yolo)]
    kinds = {b.target_id: names_tr[vis2yolo[b.category]] for b in boxes}
    return {"sequence": seq, "frames": len(files), "seconds": round(len(files) / fps, 1), "width": width, "height": height,
            "brightness": round(float(np.mean(light)), 1), "objects_per_frame": round(len(boxes) / len(files), 1),
            "median_box_height": statistics.median(b.height for b in boxes) if boxes else None,
            "unique_objects": {k: list(kinds.values()).count(k) for k in names_tr if k in kinds.values()}}


def contact_sheet(files: list[Path], out: Path, columns: int = 4, width: int = 640) -> None:
    """Dizinin başından sonuna eşit aralıklı kareler, yan yana."""
    picks = [cv2.imread(str(files[i])) for i in np.linspace(0, len(files) - 1, columns).round().astype(int)]
    cv2.imwrite(str(out), np.hstack([cv2.resize(p, (width, round(p.shape[0] * width / p.shape[1]))) for p in picks]))


def read_back(path: Path) -> dict:
    """Videoyu rapor hattıyla aynı okuyucuyla baştan sona çözer; kap bilgisindeki kare sayısına güvenmez."""
    cap, n, shape = cv2.VideoCapture(str(path)), 0, None
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n, shape = n + 1, frame.shape
    cap.release()
    return {"frames": n, "fps": fps, "height": shape[0] if shape else 0, "width": shape[1] if shape else 0}


def convert(folder: Path, out: Path, fps: float) -> dict:
    files = frame_files(folder)
    height, width = cv2.imread(str(files[0])).shape[:2]
    temp = out.with_name(out.stem + ".partial.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "1",
                    "-i", str(Path(folder) / "%07d.jpg"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                    "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)], check=True)
    got = read_back(temp)
    want = {"frames": len(files), "fps": fps, "height": height + height % 2, "width": width + width % 2}
    if any(abs(got[k] - want[k]) > 1e-3 for k in want):
        raise ValueError(f"{out.name}: video özgün diziyle uyuşmuyor, beklenen {want}, okunan {got}")
    temp.replace(out)
    return {**got, "source_width": width, "source_height": height, "bytes": out.stat().st_size}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["incele", "cevir"])
    ap.add_argument("--ids", nargs="+", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="configs/tracking.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    split_dir = ensure_extracted(load_config(cfg["paths"]), "val", cfg["eval"]["extract_dir"])
    sequences = sorted(p.name for p in (split_dir / "sequences").iterdir() if p.is_dir())
    if a.command == "cevir" and (not a.ids or set(a.ids) - set(sequences)):
        ap.error(f"--ids şunlardan seçilmeli: {', '.join(sequences)}")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "incele":
        vis2yolo, _, names_tr = class_maps(load_config(cfg["detection"])["classes"])
        rows = [describe(split_dir, s, vis2yolo, names_tr, cfg["fps_default"]) for s in sequences]
        for s in sequences:
            contact_sheet(frame_files(split_dir / "sequences" / s), a.out / f"{s}.jpg")
        (a.out / "diziler.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
        return 0
    result = {}
    for s in a.ids:
        result[s] = convert(split_dir / "sequences" / s, a.out / f"{s}.mp4", cfg["fps_default"])
        print(s, result[s])
    (a.out / "videolar.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
