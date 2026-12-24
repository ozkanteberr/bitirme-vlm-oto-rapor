"""Küçük görüntü-dil modelini Türkçe betimlemelerle QLoRA yöntemiyle ince ayarlar (Ç6).

    # Küçük deneme: 100 örnek
    python -m src.captioning.qlora --data <deney>/data --out <klasör>/deneme --limit-train 100 --limit-val 20 --epochs 1
    # Öğrenme hızı seçimi (yalnızca doğrulama kaybı), sonra asıl eğitim
    python -m src.captioning.qlora --data <deney>/data --out <klasör>/arama --search
    python -m src.captioning.qlora --data <deney>/data --out <klasör>/egitim --learning-rate <seçilen>

Kesilirse aynı komut --resume ile kaldığı güncellemeden sürer.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from src.captioning import vlm
from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, digest, read_manifest
from src.captioning.train import check_splits
from src.common.config import load_config


def pairs(rows):
    return [(row, text) for row in rows for text in row["refs_tr"]]


def subset(rows, n, seed):
    if n is None or n >= len(rows):
        return rows
    if n < 1:
        raise ValueError("Örnek sınırı pozitif olmalı")
    return sorted(random.Random(seed).sample(rows, n), key=lambda r: r["id"])


def schedule(update, total, warmup):
    """Doğrusal ısınma, sonra kosinüsle sıfıra."""
    if update < warmup:
        return (update + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (update - warmup) / max(1, total - warmup)))


def attach_lora(model, cfg):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if cfg["model"]["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                             target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name or "visual" in name for name in trainable):
        raise ValueError("Yalnızca dil katmanlarının LoRA ağırlıkları eğitilmeli")
    for p in trainable.values():  # float16 hesapta da güncellemeler float32'de tutulur
        p.data = p.data.float()
    return model, trainable


class Run:
    def __init__(self, model, processor, trainable, cfg, prompt):
        self.model, self.processor, self.trainable, self.cfg, self.prompt = model, processor, trainable, cfg, prompt
        self.device, self.dtype = next(model.parameters()).device, vlm.compute_dtype()

    def loss(self, row, text):
        batch = vlm.to_device(vlm.training_example(self.processor, row["path"], self.prompt, text, self.cfg), self.device)
        n = int(batch["labels"].ne(-100).sum())
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            value = self.model(**batch, use_cache=False).loss
        if not bool(torch.isfinite(value)):
            raise ValueError(f"Kayıp sonlu değil: {row['id']}")
        return value, n

    @torch.no_grad()
    def validate(self, rows):
        self.model.eval()
        total = tokens = 0
        for row, text in pairs(rows):
            value, n = self.loss(row, text)
            total, tokens = total + float(value) * n, tokens + n
        return total / tokens


def lora_state(trainable):
    return {name: p.detach().cpu().clone() for name, p in trainable.items()}


def save_torch(state, path):
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    temp.replace(path)


def train(run: Run, train_rows, val_rows, out: Path, identity, *, resume=False):
    cfg, model = run.cfg, run.model
    t, samples = cfg["train"], pairs(train_rows)
    per_epoch = math.ceil(len(samples) / t["gradient_accumulation"])
    total, warmup = per_epoch * t["epochs"], max(1, round(per_epoch * t["epochs"] * t["warmup_fraction"]))
    params = list(run.trainable.values())
    optimizer = torch.optim.AdamW(params, lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler(run.device.type, enabled=run.dtype == torch.float16)
    state = {"update": 0, "sum": 0.0, "tokens": 0, "best": float("inf"), "best_epoch": None, "history": []}
    last = out / "last.pt"
    if out.exists():
        if not resume:
            raise FileExistsError("Eğitim klasörü var; --resume veya yeni --out kullanın")
        if json.loads((out / "experiment.json").read_text(encoding="utf-8"))["identity"] != identity:
            raise ValueError("Model, veri veya ayarlar değişmiş; bu eğitim sürdürülemez")
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, p in run.trainable.items():
                    p.copy_(saved["lora"][name])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            state = saved["state"]
    else:
        out.mkdir(parents=True)
        atomic_json(out / "experiment.json", {"identity": identity, "updates": total,
                    "trainable_parameters": sum(p.numel() for p in params), "compute_dtype": str(run.dtype),
                    "versions": {"torch": str(torch.__version__), **versions()}})

    def checkpoint():
        save_torch({"lora": lora_state(run.trainable), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, last)

    if state["update"] == 0 and not state["history"]:
        # Eğitimden önceki kayıp: "ince ayar kaybı düşürdü mü?" sorusunun dayanağı. Seçime katılmaz.
        state["history"].append({"epoch": 0, "train_loss": None, "validation_loss": run.validate(val_rows)})
        print(json.dumps(state["history"][-1]), flush=True)
        atomic_json(out / "history.json", state["history"])

    while state["update"] < total:
        epoch, position = divmod(state["update"], per_epoch)
        order = list(range(len(samples)))
        random.Random(f"{cfg['seed']}-{epoch}").shuffle(order)
        k = t["gradient_accumulation"]
        for index in range(position, per_epoch):
            model.train()
            torch.manual_seed(cfg["seed"] * 100_003 + state["update"])  # sürdürülen koşuda dropout da aynı
            chunk = [samples[i] for i in order[index * k:(index + 1) * k]]
            for group in optimizer.param_groups:
                group["lr"] = t["learning_rate"] * schedule(state["update"], total, warmup)
            optimizer.zero_grad(set_to_none=True)
            for row, text in chunk:
                value, n = run.loss(row, text)
                scaler.scale(value / len(chunk)).backward()
                state["sum"] += float(value.detach()) * n
                state["tokens"] += n
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            state["update"] += 1
            if state["update"] % t["save_every_updates"] == 0 and index + 1 < per_epoch:
                checkpoint()
                print(json.dumps({"update": state["update"], "total": total,
                                  "train_loss": state["sum"] / state["tokens"]}), flush=True)
        validation = run.validate(val_rows)
        state["history"].append({"epoch": epoch + 1, "train_loss": state["sum"] / state["tokens"],
                                 "validation_loss": validation})
        state["sum"], state["tokens"] = 0.0, 0
        print(json.dumps(state["history"][-1]), flush=True)
        if validation < state["best"]:
            state["best"], state["best_epoch"] = validation, epoch + 1
            model.save_pretrained(out / "best")  # yalnızca LoRA ağırlıkları
        checkpoint()
        atomic_json(out / "history.json", state["history"])
    # Tur 0 yazmayan eski sürümden sürdürülen koşuda eğitimden önceki kayıp bilinmez; 1. turun kaybı onun yerine geçmez.
    initial = next((h["validation_loss"] for h in state["history"] if h["epoch"] == 0), None)
    summary = {"complete": True, "best_epoch": state["best_epoch"], "best_validation_loss": state["best"],
               "initial_validation_loss": initial,
               "learning_rate": t["learning_rate"], "adapter_sha256": adapter_digest(out / "best")}
    atomic_json(out / "training_summary.json", summary)
    return summary


def adapter_digest(folder: Path):
    return digest(folder / "adapter_model.safetensors")


def versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in ("transformers", "peft", "bitsandbytes"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="train.jsonl ve validation.jsonl klasörü")
    ap.add_argument("--config", default=str(ROOT / "configs/qlora.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-val", type=int)
    ap.add_argument("--search", action="store_true", help="configs/qlora.yaml > search: öğrenme hızlarını karşılaştır")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.search and (a.learning_rate or a.epochs or a.limit_train):
        raise ValueError("--search kendi ayarlarını kullanır")
    if a.search:
        cfg["train"]["epochs"], a.limit_train = cfg["search"]["epochs"], cfg["search"]["train_samples"]
        if len(set(cfg["search"]["learning_rates"])) < 2:
            raise ValueError("Arama için en az iki farklı öğrenme hızı gerekli")
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    if a.learning_rate:
        cfg["train"]["learning_rate"] = a.learning_rate
    manifests = {name: a.data / f"{name}.jsonl" for name in ("train", "validation")}
    train_rows, val_rows = (read_manifest(p) for p in manifests.values())
    check_splits(train_rows, val_rows)
    if any(row["media_type"] != "image" for row in train_rows + val_rows):
        raise ValueError("Bu eğitim yalnızca görüntü içindir")
    train_rows = subset(train_rows, a.limit_train, cfg["seed"])
    val_rows = subset(val_rows, a.limit_val, cfg["seed"])
    prompt_id, prompt = vlm.load_prompt(cfg)
    rates = cfg["search"]["learning_rates"] if a.search else [cfg["train"]["learning_rate"]]
    results = []
    for rate in rates:
        out = a.out / f"lr_{rate:g}" if a.search else a.out
        if a.search and (out / "training_summary.json").exists() and a.resume:
            results.append(json.loads((out / "training_summary.json").read_text(encoding="utf-8")))
            continue
        cfg["train"]["learning_rate"] = rate
        torch.manual_seed(cfg["seed"])  # her hız aynı LoRA başlangıcından
        model, processor, commit = vlm.load_model(cfg)
        model, trainable = attach_lora(model, cfg)
        identity = {"config": json.loads(json.dumps(cfg)), "model_commit": commit, "prompt_id": prompt_id, "prompt": prompt,
                    "train_sha256": digest(manifests["train"]), "val_sha256": digest(manifests["validation"]),
                    "train_ids": [r["id"] for r in train_rows], "val_ids": [r["id"] for r in val_rows]}
        results.append(train(Run(model, processor, trainable, cfg, prompt), train_rows, val_rows, out, identity,
                             resume=a.resume))
        del model, trainable
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if a.search:
        best = min(results, key=lambda r: r["best_validation_loss"])
        atomic_json(a.out / "search.json", {"selected_learning_rate": best["learning_rate"], "runs": results,
                    "selection": "en düşük doğrulama kaybı", "train_samples": len(train_rows), "validation_samples": len(val_rows)})
        print(f"Seçilen öğrenme hızı: {best['learning_rate']:g} (doğrulama kaybı {best['best_validation_loss']:.4f})")
    else:
        print(json.dumps(results[0], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
