"""Yerel görüntü-dil modeli: yükleme, istem ve eğitim örneği hazırlama (Ç6 ortak kodu)."""
from __future__ import annotations

from pathlib import Path

import torch

from src.captioning.dataset import ROOT
from src.common.config import load_config


def load_prompt(cfg):
    """Büyük modelin 500 VRSBench ölçümündeki istem; karşılaştırmada istem farkı olmasın."""
    captioning = load_config(ROOT / cfg["prompt_config"])
    return captioning["prompt_id"], captioning["prompt"].strip()


def compute_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16  # T4: float16


def load_model(cfg, adapter: Path | None = None):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    m, dtype = cfg["model"], compute_dtype()
    options = {"revision": m["revision"], "dtype": dtype}
    if torch.cuda.is_available():
        options["device_map"] = {"": 0}
    if m["load_in_4bit"]:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForImageTextToText.from_pretrained(m["id"], **options)
    processor = AutoProcessor.from_pretrained(m["id"], revision=m["revision"])
    commit = getattr(model.config, "_commit_hash", None) or m["revision"]
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    return model, processor, commit


def fit_pixels(image, minimum, maximum):
    """İşlemci sürümlerinin piksel ayarı adlarından bağımsız kalmak için boyut burada sınırlanır."""
    w, h = image.size
    scale = (maximum / (w * h)) ** 0.5 if w * h > maximum else (minimum / (w * h)) ** 0.5 if w * h < minimum else 1
    return image if scale == 1 else image.resize((max(1, round(w * scale)), max(1, round(h * scale))))


def encode_prompt(processor, path, prompt, cfg):
    from PIL import Image
    with Image.open(path) as image:
        image = fit_pixels(image.convert("RGB"), cfg["model"]["min_pixels"], cfg["model"]["max_pixels"])
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return dict(processor(text=[text], images=[image], return_tensors="pt"))


def end_token(processor):
    value = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if value is None or value == processor.tokenizer.unk_token_id:
        raise ValueError("Tokenizer'da <|im_end|> yok")
    return value


def training_example(processor, path, prompt, caption, cfg):
    """Kayıp yalnızca betimleme ve bitiş belirtecinde hesaplanır; istem ve görüntü belirteçleri -100'dür.

    Betimleme kesilmez; kesilmiş hedef modele yarım cümle öğretir."""
    batch = encode_prompt(processor, path, prompt, cfg)
    answer = processor.tokenizer(caption, add_special_tokens=False)["input_ids"] + [end_token(processor)]
    answer = torch.tensor([answer], dtype=batch["input_ids"].dtype)
    prompt_shape = batch["input_ids"].shape
    for key, value in list(batch.items()):
        if value.shape == prompt_shape:  # attention_mask ve sürüme göre değişen belirteç türü alanları
            tail = answer if key == "input_ids" else torch.ones_like(answer) if key == "attention_mask" else torch.zeros_like(answer)
            batch[key] = torch.cat([value, tail.to(value.dtype)], dim=1)
    batch["labels"] = torch.cat([torch.full(prompt_shape, -100, dtype=torch.long), answer.long()], dim=1)
    return batch


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}
