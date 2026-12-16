"""VisDrone2019-MOT dizilerini YOLO (ultralytics) eğitim veri setine çevirir.

    python -m src.detection.visdrone_to_yolo --config configs/detection.yaml

Çıktı (configs/detection.yaml -> convert.out_dir):
    images/<split>/<dizi>_<kare>.jpg   (asıl kareye sembolik bağ; disk kopyası yok)
    labels/<split>/<dizi>_<kare>.txt   (YOLO etiketleri)
    data.yaml                          (ultralytics veri tanımı)
    stats.json                         (split başına kare / kutu / sınıf sayıları)

Ardışık kareler neredeyse aynı olduğundan her N. kare alınır (convert.frame_stride).
Ultralytics etiket yolunu görüntü yolundaki 'images' -> 'labels' değişimiyle bulur;
bu yüzden sembolik bağın kendi yolu kullanılır, hedefi değil.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

from src.common.config import load_config
from src.detection.visdrone import (class_maps, ensure_extracted, frame_path, keep_box,
                                    list_sequences, read_annotations, to_yolo_line)


HOLDOUT_FILE = "holdout_val_sequences.txt"


def holdout_sequences(seqs: list[str], n: int, seed: int = 42) -> list[str]:
    """Train dizilerinden doğrulama için sabit (seed=42) n dizi. Aynı girdi -> hep aynı seçim."""
    import random
    return sorted(random.Random(seed).sample(sorted(seqs), min(n, len(seqs))))


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):  # Windows'ta yetki yoksa kopyala
        shutil.copy2(src, dst)


def convert_split(split_dir: Path, out_dir: Path, split: str, vis2yolo: dict, stride: int,
                  max_occlusion: int, min_box_px: int, sequences: list[str] | None = None) -> dict:
    """sequences verilirse yalnızca bu diziler dönüştürülür (train'den ayrılan doğrulama için)."""
    img_dir, lbl_dir = out_dir / "images" / split, out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    stats = {"sequences": 0, "frames": 0, "boxes": 0, "per_class": collections.Counter()}

    for seq in (sequences if sequences is not None else list_sequences(split_dir)):
        by_frame = collections.defaultdict(list)
        for b in read_annotations(split_dir / "annotations" / f"{seq}.txt"):
            if keep_box(b, vis2yolo, max_occlusion, min_box_px):
                by_frame[b.frame].append(b)
        frames = sorted(int(p.stem) for p in (split_dir / "sequences" / seq).glob("*.jpg"))
        if not frames:
            continue
        w, h = image_size(frame_path(split_dir, seq, frames[0]))
        stats["sequences"] += 1
        for f in frames[::stride]:
            name = f"{seq}_{f:07d}"
            link_or_copy(frame_path(split_dir, seq, f), img_dir / f"{name}.jpg")
            lines = [to_yolo_line(b, vis2yolo[b.category], w, h) for b in by_frame.get(f, [])]
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            stats["frames"] += 1
            stats["boxes"] += len(lines)
            for b in by_frame.get(f, []):
                stats["per_class"][vis2yolo[b.category]] += 1
    stats["per_class"] = dict(sorted(stats["per_class"].items()))
    return stats


def write_data_yaml(out_dir: Path, names: list[str]) -> Path:
    p = out_dir / "data.yaml"
    p.write_text(yaml.safe_dump({
        "path": str(out_dir), "train": "images/train", "val": "images/val",
        "names": {i: n for i, n in enumerate(names)},
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/detection.yaml")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    paths = load_config(cfg["paths"])
    conv = cfg["convert"]
    vis2yolo, names, _ = class_maps(cfg["classes"])
    out_dir = Path(conv["out_dir"])

    # Resmî val zip'i yoksa (ör. Drive indirme kotası) train'den sabit diziler doğrulamaya ayrılır.
    plan = {s: (s, None) for s in args.splits}
    if "val" in args.splits:
        try:
            ensure_extracted(paths, "val", conv["extract_dir"])
        except (FileNotFoundError, OSError):
            train_dir = ensure_extracted(paths, "train", conv["extract_dir"])
            hold = holdout_sequences(list_sequences(train_dir), conv.get("holdout_val", 6))
            all_train = [s for s in list_sequences(train_dir) if s not in hold]
            plan = {"train": ("train", all_train), "val": ("train", hold)}
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / HOLDOUT_FILE).write_text("\n".join(hold) + "\n", encoding="utf-8")
            print(f"UYARI: VisDrone val zip'i yok -> train'den {len(hold)} dizi doğrulamaya ayrıldı: {hold}")

    all_stats = {}
    for split in args.splits:
        src_split, seqs = plan[split]
        split_dir = ensure_extracted(paths, src_split, conv["extract_dir"])
        stride = conv["frame_stride"].get(split, 1)
        print(f"[{split}] {split_dir} (her {stride}. kare)")
        st = convert_split(split_dir, out_dir, split, vis2yolo, stride,
                           conv.get("max_occlusion", 2), conv.get("min_box_px", 2), sequences=seqs)
        if seqs is not None:
            st["source"] = f"{src_split} (ayrılmış diziler)"
        st["per_class"] = {names[k]: v for k, v in st["per_class"].items()}
        all_stats[split] = st
        print(f"  {st['sequences']} dizi, {st['frames']} kare, {st['boxes']} kutu")

    write_data_yaml(out_dir, names)
    (out_dir / "stats.json").write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("data.yaml:", out_dir / "data.yaml")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
