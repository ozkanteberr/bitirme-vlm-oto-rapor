"""ResNet + Transformer karşılaştırmasını TRAIN içinden ayrılmış doğrulamayla eğitir."""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.captioning.baseline import CaptionModel, collate, load_frames
from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, digest, read_manifest
from src.captioning.feature_cache import FeatureCache
from src.common.config import load_config
from src.captioning.tokenizer import SentencePieceTokenizer, corpus_hash, from_checkpoint, length_report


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
    def __init__(self, rows, vocabulary, cfg, frame_cache=None, features=None):
        self.rows = [(row, text) for row in rows for text in row["refs_tr"]]
        self.vocabulary, self.cfg, self.frame_cache, self.features = vocabulary, cfg, frame_cache, features

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, text = self.rows[index]
        visual = (self.features.load(row) if self.features else
                  load_frames(row["path"], row["media_type"], self.cfg, cache_dir=self.frame_cache))
        return visual, self.vocabulary.encode(text, self.cfg["model"]["max_tokens"])


def select_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def schedule_scale(cfg, step, steps_per_epoch):
    """Öğrenme hızının çarpanı. Ayarda `schedule` yoksa hız sabittir (eski deneyler)."""
    schedule = cfg["train"].get("schedule", "constant")
    if schedule == "constant":
        return 1.0
    if schedule != "warmup_linear":
        raise ValueError(f"Bilinmeyen öğrenme hızı planı: {schedule}")
    total = cfg["train"]["epochs"] * steps_per_epoch
    warmup = max(1, round(0.1 * total))
    return (step + 1) / warmup if step < warmup else max(0.0, (total - step) / max(1, total - warmup))


def epoch_loss(model, loader, device, optimizer=None, grad_clip=1.0, precomputed=False, label_smoothing=0.0,
               before_step=None):
    model.train(optimizer is not None)
    total_loss, total_tokens = 0.0, 0
    # Yumuşatma yalnızca eğitimde kullanılır; doğrulama kaybı bütün ayarlarda aynı biçimde ölçülür.
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0, reduction="sum",
                                          label_smoothing=label_smoothing if optimizer is not None else 0.0)
    with torch.set_grad_enabled(optimizer is not None):
        for step, (frames, valid, ids) in enumerate(loader):
            frames, valid, ids = frames.to(device), valid.to(device), ids.to(device)
            logits = model(frames, valid, ids[:, :-1], precomputed)
            labels = ids[:, 1:]
            count = int(labels.ne(0).sum())
            loss = criterion(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            if not bool(torch.isfinite(loss)):
                raise ValueError("Eğitim kaybı sonlu değil")
            if optimizer is not None:
                if before_step:
                    before_step(step)
                optimizer.zero_grad(set_to_none=True)
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += float(loss.detach())
            total_tokens += count
    if total_tokens == 0:
        raise ValueError("Boş eğitim/doğrulama yükleyicisi")
    return total_loss / total_tokens


# İkinci aşamada açılabilecek ResNet bölümleri. Boş liste: ResNet sabit kalır, yalnızca metin bölümü sürer.
FINE_TUNE_BLOCKS = ([], ["layer4"], ["layer3", "layer4"])


def stage_config(cfg, stage):
    cfg = copy.deepcopy(cfg)
    if stage == "frozen":
        cfg["model"].update(freeze_encoder=True, encoder_trainable_blocks=[])
    else:
        fine = cfg["fine_tune"]
        blocks = fine["trainable_blocks"]
        if blocks not in FINE_TUNE_BLOCKS:
            raise ValueError(f"İkinci aşamada açılabilecek ResNet bölümleri: {FINE_TUNE_BLOCKS}")
        if not 0 < fine["encoder_learning_rate"] < fine["decoder_learning_rate"] < cfg["train"]["learning_rate"]:
            raise ValueError("İnce ayar LR: 0 < encoder < decoder < ilk aşama LR olmalı")
        cfg["model"].update(freeze_encoder=not blocks, encoder_trainable_blocks=blocks)
        cfg["train"].update(epochs=fine["epochs"], learning_rate=fine["decoder_learning_rate"], patience=fine["patience"])
    return cfg


def make_optimizer(model, cfg):
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    decoder = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"name": "decoder", "params": decoder, "lr": cfg["train"]["learning_rate"]}]
    if encoder:
        groups.append({"name": "_".join(["encoder", *model.trainable_blocks]), "params": encoder, "lr": cfg["fine_tune"]["encoder_learning_rate"]})
    return torch.optim.AdamW(groups, weight_decay=cfg["train"]["weight_decay"])


def validate_warm_start(source, identity):
    if source.get("stage") != "frozen" or "tokenizer" not in source:
        raise ValueError("İnce ayar önce SentencePiece ile eğitilmiş donmuş aşamanın best.pt dosyasından başlamalı")
    previous = source["identity"]
    for key in ("train_sha256", "val_sha256", "media_sha256"):
        if previous[key] != identity[key]:
            raise ValueError("İnce ayar ve ilk aşama aynı eğitim/doğrulama verisini kullanmalı")
    old, new = copy.deepcopy(source["config"]), copy.deepcopy(identity["config"])
    for value in (old, new):
        for key in ("freeze_encoder", "encoder_trainable_blocks"):
            value["model"].pop(key, None)
    if any(old[key] != new[key] for key in ("model", "data", "tokenizer", "seed", "validation_fraction")):
        raise ValueError("İnce ayarda mimari, tokenizer, veri ayarı veya bölünme değiştirilemez")


def load_completed_best(path):
    """Yalnızca tamamlanmış bir eğitimin değişmemiş best.pt dosyasını açar."""
    sha = digest(path)
    completion = json.loads((path.parent / "training_summary.json").read_text(encoding="utf-8"))
    if not completion["complete"] or completion["best_checkpoint_sha256"] != sha:
        raise ValueError("Kaynak eğitim tamamlanmamış veya seçilen dosya best.pt değil")
    return torch.load(path, map_location="cpu", weights_only=True), sha


def validate_transfer(source, cfg, rows):
    """Başka veri setinde eğitilmiş ağırlık/tokenizer: mimari aynı, veri seti farklı olmalı."""
    if "tokenizer" not in source:
        raise ValueError("Aktarım SentencePiece ile eğitilmiş bir best.pt gerektirir")
    old, new = copy.deepcopy(source["config"]), copy.deepcopy(cfg)
    for value in (old, new):
        for key in ("freeze_encoder", "encoder_trainable_blocks"):
            value["model"].pop(key, None)
    if any(old[key] != new[key] for key in ("model", "data", "tokenizer")):
        raise ValueError("Aktarımda mimari, görüntü ön işlemesi veya tokenizer ayarı değiştirilemez")
    if {m["dataset"] for m in source["identity"]["media_sha256"]} & {row["dataset"] for row in rows}:
        raise ValueError("Aktarım farklı veri setleri içindir; aynı veride --stage finetune kullanın")


def spread_visual_positions(model, cfg):
    """Tek karelik eğitimde yalnızca ilk karenin konum vektörleri öğrenilir; diğer kareler rastgele kalır.

    Video eğitimine geçerken ilk karenin uzamsal konumları bütün karelere kopyalanır. Kareler arası
    fark video eğitiminde öğrenilir."""
    per_frame = (cfg["data"]["image_size"] // 32) ** 2
    with torch.no_grad():
        weight = model.visual_position.weight
        weight.copy_(weight[:per_frame].repeat(cfg["model"]["max_frames"], 1))


def unknown_piece_rate(tokenizer, rows):
    pieces = [piece for row in rows for text in row["refs_tr"] for piece in tokenizer.pieces(text)]
    return sum(piece == 3 for piece in pieces) / max(1, len(pieces))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-manifest", required=True, type=Path)
    ap.add_argument("--val-manifest", required=True, type=Path)
    ap.add_argument("--config", default=str(ROOT / "configs/baseline.yaml"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--resume", action="store_true", help="Aynı ayar/veriyle last.pt'den devam")
    ap.add_argument("--stage", choices=("frozen", "finetune"), default="frozen")
    ap.add_argument("--init-checkpoint", type=Path, help="İkinci aşama: tamamlanmış donmuş eğitimin best.pt dosyası")
    ap.add_argument("--tokenizer-dir", type=Path, help="prepare_baseline tarafından TRAIN'den eğitilmiş tokenizer dizini")
    ap.add_argument("--warm-start", type=Path,
                    help="İlk aşama: başka veri setinde eğitilmiş best.pt (ör. VRSBench); ağırlık ve tokenizer alınır")
    ap.add_argument("--tokenizer-checkpoint", type=Path,
                    help="İlk aşama: yalnızca tokenizer bu best.pt dosyasından; ağırlıklar sıfırdan (denetim koşusu)")
    ap.add_argument("--frame-cache", type=Path,
                    help="Küçültülmüş video karelerinin yerel önbelleği; sonucu değiştirmez, yalnızca hızlandırır")
    ap.add_argument("--feature-cache", type=Path,
                    help="Yalnızca ResNet sabitken: özelliklerini bir kez hesaplayıp yerel klasörde saklar; "
                         "ekran kartı olmadan da eğitilebilir")
    ap.add_argument("--seed", type=int, help="Ayar dosyasındaki tohum yerine (aynı ayarı tekrarlamak için)")
    a = ap.parse_args(argv)
    transfer_path = a.warm_start or a.tokenizer_checkpoint
    if transfer_path and (a.stage != "frozen" or a.tokenizer_dir or (a.warm_start and a.tokenizer_checkpoint)):
        raise ValueError("--warm-start / --tokenizer-checkpoint tek başına ve yalnızca ilk aşamada kullanılır")
    cfg = stage_config(load_config(a.config), a.stage)
    if a.feature_cache and cfg["model"]["encoder_trainable_blocks"]:
        raise ValueError("--feature-cache yalnızca ResNet sabitken kullanılır (ilk aşama veya trainable_blocks: [])")
    if a.seed is not None:
        cfg["seed"] = a.seed
    train, val = read_manifest(a.train_manifest), read_manifest(a.val_manifest)
    check_splits(train, val)
    checkpoint = None
    if a.out.exists():
        if not a.resume:
            raise FileExistsError("Eğitim dizini var; yeni --out seçin veya --resume kullanın")
        checkpoint = torch.load(a.out / "last.pt", map_location="cpu", weights_only=True)
    source = None
    source_sha = None
    if a.init_checkpoint:
        if a.stage != "finetune" or a.init_checkpoint.resolve().parent == a.out.resolve():
            raise ValueError("İlk aşamanın çıktısı ayrı tutulmalı; --init-checkpoint yalnızca ince ayar içindir")
        source, source_sha = load_completed_best(a.init_checkpoint)
    elif a.stage == "finetune":
        if not checkpoint:
            raise ValueError("İnce ayar için --init-checkpoint gerekli")
        source_sha = checkpoint["identity"]["source_checkpoint_sha256"]
    identity = {"config": cfg, "stage": a.stage, "source_checkpoint_sha256": source_sha,
                "train_sha256": digest(a.train_manifest), "val_sha256": digest(a.val_manifest),
                "media_sha256": [{"dataset": row["dataset"], "id": row["id"], "sha256": digest(row["path"])}
                                 for row in train + val]}
    transfer = None
    if transfer_path:
        donor, donor_sha = load_completed_best(transfer_path)
        validate_transfer(donor, cfg, train + val)
        transfer = {"mode": "weights" if a.warm_start else "tokenizer_only", "checkpoint_sha256": donor_sha,
                    "tokenizer_sha256": donor["tokenizer"]["sha256"]}
        if a.warm_start:
            transfer["visual_position"] = "repeat_first_frame"
    elif a.stage == "finetune":
        transfer = (source or checkpoint)["identity"].get("transfer")
    if transfer:  # eski deneylerin kimliği değişmesin diye yalnızca aktarımda yazılır
        identity["transfer"] = transfer
    if checkpoint:
        if checkpoint["identity"] != identity:
            raise ValueError("Eğitim ayarları veya manifestler değişmiş")
    if source:
        validate_warm_start(source, identity)
    device = select_device(cfg["train"]["device"])
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if checkpoint or source or transfer:
        tokenizer = from_checkpoint(checkpoint or source or donor)
        if not isinstance(tokenizer, SentencePieceTokenizer):
            raise ValueError("Yeni eğitim SentencePiece checkpoint'i gerektirir; eski kelime modeliyle devam edilemez")
    elif a.tokenizer_dir:
        metadata = json.loads((a.tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
        tokenizer = SentencePieceTokenizer((a.tokenizer_dir / "tokenizer.model").read_bytes(), metadata["provenance"])
        if tokenizer.sha256 != metadata["sha256"]:
            raise ValueError("Tokenizer özeti uyuşmuyor")
    else:
        tokenizer = SentencePieceTokenizer.train((text for row in train for text in row["refs_tr"]), cfg["tokenizer"],
                       {"train_corpus_sha256": corpus_hash(train), "validation_corpus_sha256": corpus_hash(val),
                        "settings": cfg["tokenizer"]})
    if transfer:
        # Tokenizer bilerek başka TRAIN verisinden gelir; bütünlüğü kaynak özetiyle denetlenir.
        if tokenizer.sha256 != transfer["tokenizer_sha256"] or tokenizer.provenance.get("settings") != cfg["tokenizer"]:
            raise ValueError("Tokenizer aktarımın kaynağıyla uyuşmuyor")
    elif (tokenizer.provenance.get("train_corpus_sha256") != corpus_hash(train)
            or tokenizer.provenance.get("validation_corpus_sha256") != corpus_hash(val)
            or tokenizer.provenance.get("settings") != cfg["tokenizer"]):
        raise ValueError("Tokenizer bu TRAIN/doğrulama bölünmesine ait değil")
    limit = cfg["model"]["max_tokens"]
    lengths = {name: length_report(tokenizer, rows, candidates=(96, 128, 192, 256, 320, 384, 512, limit),
                                  max_fraction=cfg["tokenizer"]["max_truncation_fraction"])
               for name, rows in (("train", train), ("validation", val))}
    if transfer:
        for name, rows in (("train", train), ("validation", val)):
            lengths[name]["unknown_piece_fraction"] = unknown_piece_rate(tokenizer, rows)
        print(json.dumps({"unknown_piece_fraction": {k: v["unknown_piece_fraction"] for k, v in lengths.items()}}), flush=True)
    if lengths["train"]["limits"][str(limit)]["fraction"] > cfg["tokenizer"]["max_truncation_fraction"]:
        raise ValueError(f"max_tokens={limit} çok kısa; TRAIN önerisi: {lengths['train']['recommended_max_tokens']}")
    model = CaptionModel(tokenizer.vocab_size, cfg, load_pretrained=not (checkpoint or source or a.warm_start)).to(device)
    if source:
        model.load_state_dict(source["model"])
    elif a.warm_start and not checkpoint:
        model.load_state_dict(donor["model"])
        spread_visual_positions(model, cfg)
    optimizer = make_optimizer(model, cfg)
    base_rates = [group["lr"] for group in optimizer.param_groups]
    start, best, stale, history = 0, float("inf"), 0, []
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best, stale, history = (checkpoint[k] for k in ("epoch", "best", "stale", "history"))
    features = None
    if a.feature_cache:
        features = FeatureCache(a.feature_cache, model, cfg,
                                {row["path"]: item["sha256"] for row, item in zip(train + val, identity["media_sha256"])})
        features.build(train + val, model, device, a.frame_cache)
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / "experiment.json", {**identity, "device": str(device), "feature_cache": bool(features), "vocabulary_size": tokenizer.vocab_size,
                                           "tokenizer_sha256": tokenizer.sha256,
                                           "torch_version": str(torch.__version__),
                                           "parameter_groups": [{"name": g["name"], "lr": g["lr"],
                                                                 "n_parameters": sum(p.numel() for p in g["params"])}
                                                                for g in optimizer.param_groups]})
    atomic_json(a.out / "token_lengths.json", lengths)
    (a.out / "tokenizer.model").write_bytes(tokenizer.model_proto)
    for epoch in range(start, cfg["train"]["epochs"]):
        if stale >= cfg["train"]["patience"]:
            break
        torch.manual_seed(cfg["seed"] + epoch)
        random.seed(cfg["seed"] + epoch)
        generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
        def loader(rows, shuffle):
            return DataLoader(CaptionDataset(rows, tokenizer, cfg, a.frame_cache, features), batch_size=cfg["train"]["batch_size"],
                              shuffle=shuffle, collate_fn=collate, generator=generator,
                              num_workers=0 if features else cfg["train"]["workers"])  # özellikler zaten bellekte
        training = loader(train, True)

        def set_rate(step):
            scale = schedule_scale(cfg, epoch * len(training) + step, len(training))
            for group, rate in zip(optimizer.param_groups, base_rates):
                group["lr"] = rate * scale
        training_loss = epoch_loss(model, training, device, optimizer, cfg["train"]["grad_clip"],
                                   precomputed=bool(features), label_smoothing=cfg["train"].get("label_smoothing", 0.0),
                                   before_step=set_rate)
        validation_loss = epoch_loss(model, loader(val, False), device, precomputed=bool(features))
        improved = validation_loss < best
        best, stale = (validation_loss, 0) if improved else (best, stale + 1)
        history.append({"epoch": epoch + 1, "train_loss": training_loss, "validation_loss": validation_loss})
        print(json.dumps(history[-1]), flush=True)
        state = {"identity": identity, "config": cfg, "stage": a.stage, "tokenizer": tokenizer.state(),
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
    best_state = torch.load(a.out / "best.pt", map_location="cpu", weights_only=True)
    atomic_json(a.out / "training_summary.json", {"complete": True, "stage": a.stage,
                "completed_epochs": len(history), "best_epoch": best_state["epoch"],
                "best_validation_loss": best, "tokenizer_sha256": tokenizer.sha256,
                "source_checkpoint_sha256": source_sha, "best_checkpoint_sha256": digest(a.out / "best.pt"),
                "train_sha256": identity["train_sha256"], "val_sha256": identity["val_sha256"],
                **({"transfer": transfer} if transfer else {})})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
