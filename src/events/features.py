"""CapERA videoları için CLIP özelliklerini çıkarır ve önbelleğe yazar.

    python -m src.events.features --config configs/events.yaml --split train
    python -m src.events.features --config configs/events.yaml --split test

Çıktı: <out_dir>/features/<clip_model>_<split>_k<n_frames>.npz  (ids, labels, feats)
Videolar tek tek işlenir; yarıda kesilirse ara dosyadan (.partial.npz) devam eder.
Bölünme CapERA'nın kendi train/test JSON'larından alınır (1.473 / 1.391 video).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.common.config import load_config
from src.events.common import ClipEncoder, ensure_extracted, video_class


def _json_ids(path: str | Path) -> list[str]:
    data = json.load(open(path, encoding="utf-8"))["ERA_caption"]
    return sorted(x["video_id"] for x in data)


def split_ids(paths: dict, split: str, all_videos: list[str] | None = None) -> list[str]:
    """CapERA bölünmesi. train JSON'ı yoksa train = zip'teki tüm videolar - test JSON'ındakiler
    (CapERA'nın train/test bölünmesi tam olarak budur: 1.473 + 1.391 = 2.864)."""
    cap = paths["datasets"]["capera"]
    key = {"train": "captions_train", "test": "captions_test"}[split]
    if Path(cap[key]).exists():
        return _json_ids(cap[key])
    if split == "train" and all_videos is not None and Path(cap["captions_test"]).exists():
        test = {Path(v).name.replace(" ", "") for v in _json_ids(cap["captions_test"])}
        print(f"UYARI: {cap[key]} yok; train = zip'teki videolar - test ({len(test)})")
        return sorted(v for v in all_videos if v not in test)
    raise FileNotFoundError(cap[key])


def feature_path(cfg: dict, split: str) -> Path:
    tag = cfg["clip_model"].split("/")[-1]
    return Path(cfg["out_dir"]) / "features" / f"{tag}_{split}_k{cfg['n_frames']}.npz"


def load_features(path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return list(z["ids"]), list(z["labels"]), z["feats"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/events.yaml")
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--limit", type=int, help="yalnızca ilk N video (hızlı deneme)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    paths = load_config(cfg["paths"])
    out = feature_path(cfg, args.split)
    if out.exists() and not args.limit:
        print("Zaten var:", out)
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npz")

    index = ensure_extracted(paths["datasets"]["capera"]["videos_zip"], cfg["extract_dir"])
    ids = split_ids(paths, args.split, sorted(index))[: args.limit]
    done_ids, feats = [], []
    if partial.exists():
        d_ids, _, d_feats = load_features(partial)
        done_ids, feats = d_ids, list(d_feats)
    done = set(done_ids)

    enc = ClipEncoder(cfg["clip_model"])
    missing = []
    for i, vid in enumerate(tqdm([v for v in ids if v not in done], desc=args.split)):
        path = index.get(Path(vid).name.replace(" ", ""))
        f = enc.video(path, cfg["n_frames"]) if path else None
        if f is None:
            missing.append(vid)
            continue
        done_ids.append(vid)
        feats.append(f)
        if (i + 1) % 200 == 0:
            np.savez(partial, ids=np.array(done_ids), labels=np.array([video_class(v) for v in done_ids]),
                     feats=np.stack(feats))

    target = out if not args.limit else out.with_name(out.stem + f"_limit{args.limit}.npz")
    np.savez(target, ids=np.array(done_ids), labels=np.array([video_class(v) for v in done_ids]),
             feats=np.stack(feats))
    partial.unlink(missing_ok=True)
    print(f"{len(done_ids)} video -> {target}")
    if missing:
        print(f"UYARI: {len(missing)} video bulunamadı/okunamadı, ör. {missing[:5]}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
