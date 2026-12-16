"""ResNet18 + Transformer karşılaştırmasını TRAIN içinden ayrılmış doğrulamayla eğitir."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.captioning.baseline import CaptionModel, Vocabulary, collate, load_frames, tokens
from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, digest, read_manifest
from src.common.config import load_config


def check_splits(train, val):
    def keys(rows):
        for row in rows:
            if row.get("source_split") != "train" or row["dataset"] not in ("vrsbench", "capera"):
                raise ValueError("Karşılaştırma yalnızca VRSBench/CapERA kaynak TRAIN verisiyle eğitilir")
            if row["dataset"] == "capera" and not row["id"].startswith("train/"):
                raise ValueError("CapERA eğitim kimliği train/<video_id> olmalı; test ile dosya adları tekrar eder")
            refs = row.get("refs_tr")
            if not isinstance(refs, list) or not refs or any(not isinstance(text, str) or not text.strip() for text in refs):
                raise ValueError("Türkçe eğitim referansı eksik")
        return {(row["dataset"], row["id"]) for row in rows}
    a, b = keys(train), keys(val)
    if a & b or {r["path"] for r in train} & {r["path"] for r in val}:
        raise ValueError("TRAIN/doğrulama örnekleri çakışıyor")
    # Dondurulmuş test listeleri yanlışlıkla source_split=train etiketlense de engellenir.
    for dataset, subset in (("vrsbench", "vrs_eval_500"), ("capera", "capera_eval_200")):
        heldout = set((ROOT / "data/subsets" / f"{subset}.txt").read_text(encoding="utf-8").splitlines())
        if any(ds == dataset and sid in heldout for ds, sid in a | b):
            raise ValueError("Dondurulmuş değerlendirme örneği eğitime karışmış")


class CaptionDataset(Dataset):
    def __init__(self, rows, vocabulary, cfg):
        self.rows = [(row, text) for row in rows for text in row["refs_tr"]]
        self.vocabulary, self.cfg = vocabulary, cfg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, text = self.rows[index]
        return (load_frames(row["path"], row["media_type"], self.cfg),
                self.vocabulary.encode(text, self.cfg["model"]["max_tokens"]))


def select_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def epoch_loss(model, loader, device, optimizer=None, grad_clip=1.0):
    model.train(optimizer is not None)
    total_loss, total_tokens = 0.0, 0
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    with torch.set_grad_enabled(optimizer is not None):
        for frames, valid, ids in loader:
            frames, valid, ids = frames.to(device), valid.to(device), ids.to(device)
            logits = model(frames, valid, ids[:, :-1])
            labels = ids[:, 1:]
            count = int(labels.ne(0).sum())
            loss = criterion(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            if not bool(torch.isfinite(loss)):
                raise ValueError("Eğitim kaybı sonlu değil")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += float(loss.detach())
            total_tokens += count
    if total_tokens == 0:
        raise ValueError("Boş eğitim/doğrulama yükleyicisi")
    return total_loss / total_tokens


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-manifest", required=True, type=Path)
    ap.add_argument("--val-manifest", required=True, type=Path)
    ap.add_argument("--config", default=str(ROOT / "configs/baseline.yaml"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--resume", action="store_true", help="Aynı ayar/veriyle last.pt'den devam")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    train, val = read_manifest(a.train_manifest), read_manifest(a.val_manifest)
    check_splits(train, val)
    identity = {"config": cfg, "train_sha256": digest(a.train_manifest), "val_sha256": digest(a.val_manifest),
                "media_sha256": [{"dataset": row["dataset"], "id": row["id"], "sha256": digest(row["path"])}
                                 for row in train + val]}
    checkpoint = None
    if a.out.exists():
        if not a.resume:
            raise FileExistsError("Eğitim dizini var; yeni --out seçin veya --resume kullanın")
        checkpoint = torch.load(a.out / "last.pt", map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Eğitim ayarları veya manifestler değişmiş")
    device = select_device(cfg["train"]["device"])
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    vocabulary = Vocabulary(checkpoint["vocabulary"]) if checkpoint else Vocabulary.build(
        (text for row in train for text in row["refs_tr"]), cfg["data"]["min_frequency"], cfg["data"]["max_vocab"])
    model = CaptionModel(len(vocabulary.words), cfg, load_pretrained=checkpoint is None).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=cfg["train"]["learning_rate"], weight_decay=cfg["train"]["weight_decay"])
    start, best, stale, history = 0, float("inf"), 0, []
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best, stale, history = (checkpoint[k] for k in ("epoch", "best", "stale", "history"))
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / "experiment.json", {**identity, "device": str(device), "vocabulary_size": len(vocabulary.words),
                                           "torch_version": str(torch.__version__),
                                           "truncated_train_captions": sum(len(tokens(text)) > cfg["model"]["max_tokens"] - 2
                                                                           for row in train for text in row["refs_tr"])})
    for epoch in range(start, cfg["train"]["epochs"]):
        if stale >= cfg["train"]["patience"]:
            break
        torch.manual_seed(cfg["seed"] + epoch)
        random.seed(cfg["seed"] + epoch)
        generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
        def loader(rows, shuffle):
            return DataLoader(CaptionDataset(rows, vocabulary, cfg), batch_size=cfg["train"]["batch_size"],
                              shuffle=shuffle, collate_fn=collate, generator=generator,
                              num_workers=cfg["train"]["workers"])
        training_loss = epoch_loss(model, loader(train, True), device, optimizer, cfg["train"]["grad_clip"])
        validation_loss = epoch_loss(model, loader(val, False), device)
        improved = validation_loss < best
        best, stale = (validation_loss, 0) if improved else (best, stale + 1)
        history.append({"epoch": epoch + 1, "train_loss": training_loss, "validation_loss": validation_loss})
        print(json.dumps(history[-1]), flush=True)
        state = {"identity": identity, "config": cfg, "vocabulary": vocabulary.words,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch + 1, "best": best, "stale": stale, "history": history}
        temp = a.out / "last.pt.partial"
        torch.save(state, temp)
        temp.replace(a.out / "last.pt")
        if improved:
            temp = a.out / "best.pt.partial"
            torch.save(state, temp)
            temp.replace(a.out / "best.pt")
        atomic_json(a.out / "history.json", history)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
