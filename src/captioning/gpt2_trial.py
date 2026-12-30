"""Sabit ResNet-50'nin özelliklerini hazır Türkçe GPT-2'ye bağlar, eğitir ve seçilen ResNet-50 ile karşılaştırır (Ç12).

    python -m src.captioning.gpt2_trial dene --data <deney>/data --feature-cache /content/ozellik --work /content/gpt2 --out <Drive>/gpt2
    python -m src.captioning.gpt2_trial ara  ...   # 3 öğrenme hızı, tohum 42; yalnızca doğrulama kaybı
    python -m src.captioning.gpt2_trial egit ...   # seçilen hız, tohum 43, 44, 45
    python -m src.captioning.gpt2_trial olc  ... --outputs <Drive>/outputs   # test, bir kez

ResNet görüntü başına 49 bölge için 2.048'lik özellik verir. Tek bir doğrusal katman bunları GPT-2'nin 768'lik girişine
çevirir; 49 vektör cümlenin önüne konur. ResNet değişmez, GPT-2 ve doğrusal katman birlikte eğitilir.

GPT-2'nin başlangıç, bitiş ve dolgu işareti aynı kimliktir (0). Bu yüzden dolgu kimliğe göre değil uzunluğa göre ayrılır;
gerçek bitiş işareti kayıpta kalır, yoksa model cümleyi bitirmeyi öğrenemez.

Biten eğitimler ve metinler atlanır. Yarım kalan eğitim baştan başlar.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from torch import nn

from src.captioning.baseline import CaptionModel
from src.captioning.batch import atomic_json
from src.captioning.dataset import ROOT, digest, prepare_subset, read_ids, read_manifest
from src.captioning.feature_cache import FeatureCache
from src.captioning.final_test import compare_set, table
from src.captioning.train import check_splits, select_device
from src.common.config import load_config
from src.common.io import read_jsonl
from src.eval.captions import indexed, normalized

IGNORE = -100
OLD, NEW = "ResNet-50 (seçilen)", "ResNet-50 + hazır Türkçe GPT-2"


class PrefixCaptioner(nn.Module):
    def __init__(self, language_model, feature_size=2048):
        super().__init__()
        self.lm = language_model
        self.project = nn.Linear(feature_size, language_model.config.n_embd)

    def logits(self, features, ids, mask):
        """features: (b, bölge, özellik); ids: (b, uzunluk). Metnin her konumu ve bitişi için bir sonraki parçanın puanı."""
        visual = self.project(features)
        inputs = torch.cat([visual, self.lm.get_input_embeddings()(ids)], dim=1)
        full = torch.cat([mask.new_ones(visual.shape[:2]), mask], dim=1)
        # Son görüntü bölgesi ilk sözcüğü, her sözcük kendinden sonrakini tahmin eder.
        return self.lm(inputs_embeds=inputs, attention_mask=full, use_cache=False).logits[:, visual.shape[1] - 1:]

    def loss(self, features, labels):
        mask = labels.ne(IGNORE)
        ids = labels.masked_fill(~mask, 0)
        logits = self.logits(features, ids, mask.long())[:, :-1]
        return nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1),
                                           ignore_index=IGNORE, reduction="sum"), int(mask.sum())

    @torch.no_grad()
    def beam_search(self, features, beams, eos, max_new_tokens):
        """CaptionModel.beam_search ile aynı yöntem: parça başına ortalama olasılığı en yüksek bitmiş aday.

        Bitiş işareti gelmezse None döner."""
        if features.shape[0] != 1 or beams < 1:
            raise ValueError("Aday araması tek örnek ve en az bir aday ister")
        self.eval()
        ids = torch.zeros((1, 0), dtype=torch.long, device=features.device)
        scores, finished = torch.zeros(1, device=features.device), []
        for _ in range(max_new_tokens):
            logits = self.logits(features.expand(len(ids), -1, -1), ids, torch.ones_like(ids))[:, -1].float()
            total = scores[:, None] + logits.log_softmax(-1)
            values, flat = total.flatten().topk(min(beams - len(finished), total.numel()))
            ids = torch.cat([ids[flat // logits.shape[1]], (flat % logits.shape[1])[:, None]], dim=1)
            ended = ids[:, -1].eq(eos)
            finished += [(float(v) / ids.shape[1], row[:-1]) for v, row in zip(values[ended], ids[ended])]
            ids, scores = ids[~ended], values[~ended]
            if len(finished) >= beams or not len(ids):
                break
        return max(finished, key=lambda item: item[0])[1] if finished else None


def encode(tokenizer, text, limit):
    ids = tokenizer(normalized(text), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(ids) > limit:
        raise ValueError(f"Metin {len(ids)} parça, sınır {limit}; metin kesilmez")
    return ids


def make_labels(sequences):
    labels = torch.full((len(sequences), max(map(len, sequences))), IGNORE, dtype=torch.long)
    for i, ids in enumerate(sequences):
        labels[i, :len(ids)] = torch.tensor(ids)
    return labels


def load_language_model(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name, revision = cfg["model"]["id"], cfg["model"]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32)
    if tokenizer.eos_token_id is None or tokenizer.eos_token_id != model.config.eos_token_id:
        raise ValueError("Parçalayıcının ve modelin bitiş işareti farklı")
    return model, tokenizer, getattr(model.config, "_commit_hash", None)


class Features:
    """Sabit ResNet-50 özellikleri: (bölge, 2048). Görüntü başına bir kez hesaplanır."""
    def __init__(self, a, cfg):
        self.image_cfg = load_config(ROOT / cfg["image_config"])
        self.root, self.device, self.encoder, self.cache = a.feature_cache, a.device, None, None

    def prepare(self, rows):
        if self.encoder is None:
            self.encoder = CaptionModel(4, self.image_cfg).to(self.device)  # yalnızca kodlayıcısı kullanılır
        sha = {row["path"]: digest(row["path"]) for row in rows}
        if self.cache is None:
            self.cache = FeatureCache(self.root, self.encoder, self.image_cfg, sha)
        self.cache.media_sha.update(sha)
        self.cache.build(rows, self.encoder, self.device)

    def __call__(self, row):
        frames = self.cache.load(row)  # (1, 2048, 7, 7)
        return frames.flatten(2).permute(0, 2, 1).reshape(-1, frames.shape[1])


def batches(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def run_epoch(model, samples, features, size, device, optimizer=None, scaler=None, grad_clip=1.0, before_step=None):
    total = tokens = 0
    model.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for chunk in batches(samples, size):
            visual = torch.stack([features(row) for row, _ in chunk]).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                value, n = model.loss(visual, make_labels([ids for _, ids in chunk]).to(device))
            if not bool(torch.isfinite(value)):
                raise ValueError("Kayıp sonlu değil")
            if optimizer is not None:
                before_step()
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(value / n).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            total, tokens = total + float(value.detach()), tokens + n
    return total / tokens  # parça başına ortalama


def train_run(a, cfg, name, rate, seed, data, features):
    """Bir eğitim; en iyi turun ağırlığı ve özeti --out/egitimler/<ad> altına bir kez yazılır."""
    folder, t = a.out / "egitimler" / name, cfg["train"]
    train_rows, val_rows, shas = data
    settings = {"config": {k: cfg[k] for k in ("image_config", "model", "train")}, "learning_rate": rate, "seed": seed,
                **shas, "train_samples": len(train_rows), "validation_samples": len(val_rows)}
    if (folder / "ozet.json").exists():
        saved = json.loads((folder / "ozet.json").read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            raise ValueError(f"{folder}: kayıtlı ayar veya veri farklı")
        return saved
    print(f"\n=== {name}: GPT-2 hızı {rate:g}, tohum {seed} ===", flush=True)
    torch.manual_seed(seed)
    lm, tokenizer, commit = load_language_model(cfg)
    model = PrefixCaptioner(lm).to(a.device)
    limit = cfg["model"]["max_new_tokens"]
    samples, validation = ([(row, encode(tokenizer, text, limit)) for row in rows for text in row["refs_tr"]]
                           for rows in (train_rows, val_rows))
    optimizer = torch.optim.AdamW([{"params": model.lm.parameters(), "lr": rate},
                                   {"params": model.project.parameters(), "lr": t["projection_learning_rate"]}],
                                  weight_decay=t["weight_decay"])
    targets, step = [g["lr"] for g in optimizer.param_groups], 0
    scaler = torch.amp.GradScaler(a.device.type, enabled=a.device.type == "cuda")

    def warm():
        nonlocal step
        step += 1
        for group, target in zip(optimizer.param_groups, targets):
            group["lr"] = target * min(1.0, step / t["warmup_updates"])

    history = [{"epoch": 0, "train_loss": None,
                "validation_loss": run_epoch(model, validation, features, t["batch_size"], a.device)}]
    print(json.dumps(history[-1]), flush=True)
    work, best, best_epoch = a.work / name, math.inf, 0
    shutil.rmtree(work, ignore_errors=True)  # --work altında, yarım kalmış kendi eğitimimiz
    work.mkdir(parents=True)
    for epoch in range(1, t["epochs"] + 1):
        begin, order = time.perf_counter(), list(samples)
        random.Random(f"{seed}-{epoch}").shuffle(order)
        loss = run_epoch(model, order, features, t["batch_size"], a.device, optimizer, scaler, t["grad_clip"], warm)
        history.append({"epoch": epoch, "train_loss": loss,
                        "validation_loss": run_epoch(model, validation, features, t["batch_size"], a.device),
                        "minutes": round((time.perf_counter() - begin) / 60, 2)})
        print(json.dumps(history[-1]), flush=True)
        if history[-1]["validation_loss"] < best:
            best, best_epoch = history[-1]["validation_loss"], epoch
            torch.save(model.state_dict(), work / "best.pt")
        elif epoch - best_epoch >= t["patience"]:
            break
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "best.pt", folder / "best.partial")
    (folder / "best.partial").replace(folder / "best.pt")
    summary = {"settings": settings, "model_commit": commit, "validation_loss": best, "best_epoch": best_epoch,
               "initial_validation_loss": history[0]["validation_loss"], "history": history,
               "checkpoint_sha256": digest(folder / "best.pt")}
    atomic_json(folder / "ozet.json", summary)  # en son yazılır: özet varsa ağırlık da tamdır
    shutil.rmtree(work)
    return summary


def load_trained(a, cfg, name, summary):
    path = a.out / "egitimler" / name / "best.pt"
    if digest(path) != summary["checkpoint_sha256"]:
        raise ValueError(f"{path}: ağırlık kayıtlı özetle uyuşmuyor")
    lm, tokenizer, commit = load_language_model(cfg)
    if commit != summary["model_commit"]:
        raise ValueError("GPT-2'nin sürümü eğitimdekinden farklı")
    model = PrefixCaptioner(lm)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(a.device).eval(), tokenizer


def write_texts(a, cfg, model, tokenizer, rows, features):
    """{kimlik: metin}; bitmeyen yanıt boş metindir (final_test'teki kural)."""
    texts = {}
    for number, row in enumerate(rows, 1):
        ids = model.beam_search(features(row)[None].to(a.device), cfg["final"]["beams"], tokenizer.eos_token_id,
                                cfg["model"]["max_new_tokens"])
        texts[row["id"]] = "" if ids is None else normalized(tokenizer.decode(ids, skip_special_tokens=True))
        if number % 50 == 0 or number == len(rows):
            print(f"Metin: {number}/{len(rows)}", flush=True)
    return texts


def load_data(a, features, limit=None):
    paths = {name: a.data / f"{name}.jsonl" for name in ("train", "validation")}
    train, val = (read_manifest(p) for p in paths.values())
    check_splits(train, val)
    if any(row["media_type"] != "image" for row in train + val):
        raise ValueError("Bu eğitim yalnızca görüntü içindir")
    if limit:
        train, val = random.Random(42).sample(train, limit), random.Random(42).sample(val, max(1, limit // 5))
    features.prepare(train + val)
    return train, val, {f"{name}_sha256": digest(p) for name, p in paths.items()}


def run_name(rate, seed):
    return f"hiz{rate:g}_tohum{seed}"


def smoke(a, cfg, features):
    """100 örnek, 20 tur: kayıp düşüyor mu, model cümleyi bitiriyor mu, yeniden yüklenince aynı metni veriyor mu?

    Isınma asıl eğitimdekiyle aynıdır; kısa ısınma modeli bozuyor (README). Sonuç hiçbir seçime girmez."""
    a.out = a.out / "deneme_100_isinma"
    cfg = {**cfg, "train": {**cfg["train"], "patience": cfg["train"]["epochs"]}}
    train, val, shas = load_data(a, features, limit=100)
    rate, seed = cfg["search"]["learning_rates"][0], cfg["search"]["seed"]
    name = run_name(rate, seed)
    summary = train_run(a, cfg, name, rate, seed, (train, val, shas), features)
    first, second = (write_texts(a, cfg, *load_trained(a, cfg, name, summary), val[:3], features) for _ in range(2))
    model, tokenizer = load_trained(a, cfg, name, summary)
    again = run_epoch(model, [(r, encode(tokenizer, t, cfg["model"]["max_new_tokens"])) for r in val for t in r["refs_tr"]],
                      features, cfg["train"]["batch_size"], a.device)
    if summary["validation_loss"] >= summary["initial_validation_loss"]:
        raise RuntimeError("Kayıp düşmedi; asıl eğitime geçmeyin")
    if first != second or abs(again - summary["validation_loss"]) > 1e-3:
        raise RuntimeError("Yeniden yüklenen model aynı sonucu vermedi")
    print(json.dumps(first, ensure_ascii=False, indent=1))
    if not any(first.values()):
        raise RuntimeError("Model hiçbir cümleyi bitiremedi; asıl eğitime geçmeyin")
    refs = [normalized(t) for r in train + val for t in r["refs_tr"]]
    lost = [t for t in refs if normalized(tokenizer.decode(encode(tokenizer, t, cfg["model"]["max_new_tokens"])[:-1],
                                                           skip_special_tokens=True)) != t]
    print(f"Parçalayıcıdan aynen geri gelmeyen metin: {len(lost)}/{len(refs)}" + (f", ör. {lost[0]}" if lost else ""))
    print(f"Deneme tamam: kayıp {summary['initial_validation_loss']:.3f} -> {summary['validation_loss']:.3f}, "
          "yeniden yüklenen model aynı metinleri veriyor.")


def search(a, cfg, features):
    s, data = cfg["search"], load_data(a, features)
    runs = {rate: train_run(a, cfg, run_name(rate, s["seed"]), rate, s["seed"], data, features) for rate in s["learning_rates"]}
    best = min(runs, key=lambda rate: runs[rate]["validation_loss"])
    result = {"selected_learning_rate": best, "seed": s["seed"], "selection": "en düşük doğrulama kaybı",
              "runs": [{"learning_rate": r, "validation_loss": x["validation_loss"], "best_epoch": x["best_epoch"],
                        "initial_validation_loss": x["initial_validation_loss"]} for r, x in runs.items()]}
    atomic_json(a.out / "arama.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))


def selected_rate(a, cfg):
    path = a.out / "arama.json"
    if not path.exists():
        raise SystemExit("Önce öğrenme hızı seçimi gerekli: gpt2_trial ara")
    return json.loads(path.read_text(encoding="utf-8"))["selected_learning_rate"]


def confirm(a, cfg, features):
    rate, data = selected_rate(a, cfg), load_data(a, features)
    for seed in cfg["final"]["seeds"]:
        summary = train_run(a, cfg, run_name(rate, seed), rate, seed, data, features)
        print(f"tohum {seed}: doğrulama kaybı {summary['validation_loss']:.4f}, en iyi tur {summary['best_epoch']}", flush=True)


def final_measure(a, cfg, features):
    final, rate = cfg["final"], selected_rate(a, cfg)
    summaries = {}
    for seed in final["seeds"]:  # üç eğitim de bitmeden tek bir test metni üretilmez
        path = a.out / "egitimler" / run_name(rate, seed) / "ozet.json"
        if not path.exists():
            raise SystemExit(f"Tohum {seed} eğitimi bitmemiş: gpt2_trial egit")
        summaries[seed] = json.loads(path.read_text(encoding="utf-8"))
    if len({s["model_commit"] for s in summaries.values()}) != 1:
        raise ValueError("Eğitimler farklı GPT-2 sürümleriyle yapılmış")
    paths, evaluation = load_config(ROOT / "configs/paths.yaml"), load_config(ROOT / "configs/evaluation.yaml")
    old = json.loads((a.outputs / final["resnet_test"] / "son_test.json").read_text(encoding="utf-8"))
    if (old["seeds"], old["beams"]) != (final["seeds"], final["beams"]):
        raise ValueError("ResNet-50'nin tohumları veya aday sayısı farklı")
    result = {"seeds": final["seeds"], "beams": final["beams"], "learning_rate": rate, "sets": {},
              "weights": {str(s): x["checkpoint_sha256"] for s, x in summaries.items()},
              "note": "Test puanı; hiçbir seçimi değiştirmez."}
    for name, spec in final["sets"].items():
        ids = read_ids(ROOT / paths["subsets_dir"] / f"{name}.txt")
        path = a.outputs / spec["references"]
        if not digest(path).startswith(spec["references_sha256"]):
            raise ValueError(f"{path}: referans dosyası beklenen sürüm değil")
        references = indexed(path)
        data = {"references": [[normalized(r) for r in references[i]["refs_tr"]] for i in ids],
                "train": {normalized(row["tr"]) for row in read_jsonl(a.outputs / spec["train_translations"])}}
        runs, rows = {OLD: [], NEW: []}, None
        for seed in final["seeds"]:
            saved = json.loads((a.outputs / final["resnet_test"] / "denemeler" / f"{name}_goruntu_modeli_tohum{seed}.json")
                               .read_text(encoding="utf-8"))["texts"]
            record = a.out / "test" / f"{name}_tohum{seed}.json"
            identity = {"checkpoint_sha256": summaries[seed]["checkpoint_sha256"], "beams": final["beams"],
                        "ids_sha256": digest(ROOT / paths["subsets_dir"] / f"{name}.txt")}
            if record.exists():
                stored = json.loads(record.read_text(encoding="utf-8"))
                if stored["identity"] != identity:
                    raise ValueError(f"{record}: başka bir ağırlığa ait")
                texts = stored["texts"]
            else:
                if rows is None:
                    rows, _ = prepare_subset(name, paths)
                    features.prepare(rows)
                print(f"\n{name}, tohum {seed}", flush=True)
                texts = write_texts(a, cfg, *load_trained(a, cfg, run_name(rate, seed), summaries[seed]), rows, features)
                record.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(record, {"identity": identity, "texts": texts})
            if saved.keys() != set(ids) or texts.keys() != set(ids):
                raise ValueError(f"{name}: metinler test kümesiyle uyuşmuyor")
            runs[OLD].append([normalized(saved[i]) for i in ids])
            runs[NEW].append([normalized(texts[i]) for i in ids])
        result["sets"][name] = {"title": spec["title"], **compare_set(data, runs, [[NEW, OLD]], evaluation)}
        # Kayıtlı metinler ve ölçü kodu değişmediyse ResNet-50 önceki son testteki puanını aynen almalı.
        before = old["sets"][name]["models"]["ResNet-50 (yeni)"]["mean"]["f1"]
        if abs(result["sets"][name]["models"][OLD]["mean"]["f1"] - before) > 1e-9:
            raise ValueError(f"{name}: ResNet-50'nin puanı son testtekiyle aynı değil")
    text = table(result).split("\n", 1)[1]
    text = (f"İki model de {final['beams']} aday cümleyle ve tohum {' / '.join(map(str, final['seeds']))} ile; değerler "
            f"üç tohumun ortalamasıdır. GPT-2 hızı {rate:g}.\n") + text
    atomic_json(a.out / "son_test.json", result)
    (a.out / "son_test.md").write_text(text, encoding="utf-8")
    print("\n" + text)


STAGES = {"dene": smoke, "ara": search, "egit": confirm, "olc": final_measure}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--data", type=Path, required=True, help="train.jsonl ve validation.jsonl klasörü")
    ap.add_argument("--feature-cache", type=Path, required=True, help="Yerel disk")
    ap.add_argument("--work", type=Path, required=True, help="Yerel disk")
    ap.add_argument("--out", type=Path, required=True, help="Kalıcı klasör (Drive)")
    ap.add_argument("--outputs", type=Path, help="Drive outputs klasörü; yalnızca olc için")
    ap.add_argument("--config", default=str(ROOT / "configs/gpt2.yaml"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.stage == "olc" and a.outputs is None:
        ap.error("olc için --outputs gerekli")
    a.device = torch.device(select_device(a.device))
    cfg = load_config(a.config)
    if len(cfg["search"]["learning_rates"]) + len(cfg["final"]["seeds"]) > 6:
        raise ValueError("Bu deneme en çok 6 eğitimdir")
    STAGES[a.stage](a, cfg, Features(a, cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
