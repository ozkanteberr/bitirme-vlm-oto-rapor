"""CapERA videoları için CLIP özelliklerini çıkarır ve önbelleğe yazar.

    python -m src.events.features --config configs/events.yaml --split train
    python -m src.events.features --config configs/events.yaml --split test

Çıktı: <out_dir>/features/<clip_model>_<split>_k<n_frames>.npz  (ids, labels, feats)
--per-frame ile her karenin özelliği ayrı saklanır (parametre araması: src/events/tune.py).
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
from src.events.common import ClipEncoder, ensure_extracted, video_class, video_key


def _json_ids(path: str | Path) -> list[str]:
    data = json.load(open(path, encoding="utf-8"))["ERA_caption"]
    return sorted(x["video_id"] for x in data)


def split_ids(paths: dict, split: str, index: dict[str, Path] | None = None) -> list[str]:
    """CapERA bölünmesinin video adları. CapERA'nın train/test'i ERA zip'indeki Videos/Train ve
    Videos/Test klasörleriyle aynıdır (1.473 + 1.391). JSON yoksa zip'teki klasörden alınır."""
    cap = paths["datasets"]["capera"]
    key = {"train": "captions_train", "test": "captions_test"}[split]
    if Path(cap[key]).exists():
        return _json_ids(cap[key])
    if index is not None:
        names = sorted(k.split("/", 1)[1] for k in index if k.startswith(f"{split}/"))
        if names:
            print(f"UYARI: {cap[key]} yok; {split} = zip'teki Videos/{split.title()} klasörü ({len(names)} video)")
            return names
    raise FileNotFoundError(cap[key])


def feature_path(cfg: dict, split: str, per_frame: bool = False) -> Path:
    """Ortalama özellik: <clip>_<split>_k<n>.npz (feats: N x D).
    Kare başı özellik (parametre araması için): <clip>_<split>_k<n>_kare.npz (feats: N x n x D, float16)."""
    tag = cfg["clip_model"].split("/")[-1]
    k = cfg["tune"]["n_frames_max"] if per_frame else cfg["n_frames"]
    return Path(cfg["out_dir"]) / "features" / f"{tag}_{split}_k{k}{'_kare' if per_frame else ''}.npz"


def load_features(path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return list(z["ids"]), list(z["labels"]), z["feats"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/events.yaml")
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--limit", type=int, help="yalnızca ilk N video (hızlı deneme)")
    ap.add_argument("--per-frame", action="store_true",
                    help="kare başı özellikleri tune.n_frames_max kareyle kaydet (tune.py için)")
    ap.add_argument("--clip-model", help="config'teki clip_model yerine (ör. openai/clip-vit-large-patch14)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cfg["clip_model"] = args.clip_model or cfg["clip_model"]
    paths = load_config(cfg["paths"])
    out = feature_path(cfg, args.split, args.per_frame)
    if out.exists() and not args.limit:
        print("Zaten var:", out)
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npz")

    index = ensure_extracted(paths["datasets"]["capera"]["videos_zip"], cfg["extract_dir"])
    ids = split_ids(paths, args.split, index)[: args.limit]
    done_ids, feats = [], []
    if partial.exists():
        d_ids, _, d_feats = load_features(partial)
        done_ids, feats = d_ids, list(d_feats)
    done = set(done_ids)

    enc = ClipEncoder(cfg["clip_model"])
    missing = []
    for i, vid in enumerate(tqdm([v for v in ids if v not in done], desc=args.split)):
        path = index.get(video_key(args.split, vid))
        if not path:
            f = None
        elif args.per_frame:
            f = enc.video_frames(path, cfg["tune"]["n_frames_max"])
            f = None if f is None else f.astype(np.float16)
        else:
            f = enc.video(path, cfg["n_frames"])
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
