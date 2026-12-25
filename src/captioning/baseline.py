"""ResNet (18 veya 50) + nedensel Transformer çözücü: görüntü ve örneklenmiş video kareleri."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn

SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
ENCODERS = ("resnet18", "resnet50")


def encoder_name(cfg):
    """Ayarda `model.encoder` yoksa ResNet-18: eski ayarlar ve checkpoint'ler aynı anlama gelir."""
    name = cfg["model"].get("encoder", "resnet18")
    if name not in ENCODERS:
        raise ValueError(f"Bilinmeyen görüntü kodlayıcı: {name}; seçenekler: {', '.join(ENCODERS)}")
    return name


def tokens(text):
    text = unicodedata.normalize("NFC", text).translate(str.maketrans("Iİ", "ıi")).lower()
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


class Vocabulary:
    """Eski checkpoint'leri okumak için; yeni eğitim SentencePiece kullanır."""
    def __init__(self, words):
        if words[:4] != SPECIAL or len(words) != len(set(words)):
            raise ValueError("Geçersiz sözlük")
        self.words = words
        self.index = {word: i for i, word in enumerate(words)}

    @property
    def vocab_size(self):
        return len(self.words)

    @classmethod
    def build(cls, captions, min_frequency, max_vocab):
        if min_frequency < 1 or max_vocab < len(SPECIAL):
            raise ValueError("min_frequency>=1, max_vocab>=4 olmalı")
        counts = collections.Counter(word for text in captions for word in tokens(text))
        ordered = sorted((word for word in counts if counts[word] >= min_frequency and word not in SPECIAL),
                         key=lambda word: (-counts[word], word))
        return cls(SPECIAL + ordered[:max(0, max_vocab - len(SPECIAL))])

    def encode(self, text, max_tokens):
        return [1] + [self.index.get(word, 3) for word in tokens(text)[:max_tokens - 2]] + [2]

    def decode(self, values):
        words = []
        for value in values:
            if value == 2:
                break
            if value >= 4:
                words.append(self.words[value])
        return re.sub(r"\s+([.,;:!?])", r"\1", " ".join(words))


def _cache_file(path, cfg, cache_dir):
    stat = Path(path).stat()
    key = json.dumps([str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns,
                      cfg["data"]["image_size"], cfg["model"]["max_frames"]])
    return Path(cache_dir) / (hashlib.sha256(key.encode()).hexdigest() + ".npy")


def _video_frames(path, max_frames):
    """İlk ve son kareyi kapsayan eşit aralıklı RGB kareler.

    Bazı ERA videolarının başlığındaki kare sayısı çözülebilen kareden fazladır ve son kare okunamaz. O zaman video
    baştan sona çözülür, konumlar gerçek kare sayısına göre yeniden hesaplanır. Fark %10'u geçerse video bozuktur."""
    import cv2
    from src.evren.media import video_info
    total = video_info(path)["n_frames"]

    def positions(count):
        n = min(count, max_frames)
        return [round(i * (count - 1) / max(1, n - 1)) for i in range(n)]

    capture = cv2.VideoCapture(str(path))
    try:
        frames = []
        for index in positions(total):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            return frames
    finally:
        capture.release()
    capture, decoded = cv2.VideoCapture(str(path)), []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            decoded.append(frame)
    finally:
        capture.release()
    if len(decoded) < 0.9 * total:
        raise ValueError(f"Video bozuk: {Path(path).name}, {total} kareden {len(decoded)} tanesi çözüldü")
    return [cv2.cvtColor(decoded[i], cv2.COLOR_BGR2RGB) for i in positions(len(decoded))]


def load_frames(path, media_type, cfg, cache_dir=None):
    """Eşit aralıklı kareler; görüntü tek kare. Tüm girdiler aynı uzamsal dönüşümden geçer.

    cache_dir verilirse videonun küçültülmüş 8 bitlik kareleri saklanır: aynı video her betimleme ve
    her epoch için yeniden çözülmez. Değerler önbelleksiz okumayla birebir aynıdır."""
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    resize = transforms.Resize((cfg["data"]["image_size"], cfg["data"]["image_size"]),
                               interpolation=InterpolationMode.BILINEAR)
    to_tensor = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize(cfg["data"]["mean"], cfg["data"]["std"])])
    if media_type == "image":
        with Image.open(path) as image:
            return to_tensor(resize(image.convert("RGB"))).unsqueeze(0)
    cached = _cache_file(path, cfg, cache_dir) if cache_dir else None
    if cached and cached.exists():
        return torch.stack([to_tensor(frame) for frame in np.load(cached)])
    frames = [np.array(resize(Image.fromarray(frame))) for frame in _video_frames(path, cfg["model"]["max_frames"])]
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        # Birden çok yükleyici aynı videoyu yazabilir; her biri kendi geçici dosyasını kullanır.
        temp = cached.with_name(f"{cached.stem}.{os.getpid()}.partial")
        with temp.open("wb") as stream:
            np.save(stream, np.stack(frames))
        temp.replace(cached)
    return torch.stack([to_tensor(frame) for frame in frames])


class CaptionModel(nn.Module):
    def __init__(self, vocab_size, cfg, *, load_pretrained=True):
        super().__init__()
        from torchvision import models
        m = cfg["model"]
        if cfg["data"]["image_size"] % 32 or m["max_tokens"] < 3 or m["max_frames"] < 1:
            raise ValueError("image_size 32'nin katı, max_tokens>=3 ve max_frames>=1 olmalı")
        # İki kodlayıcı da ImageNet V1 ağırlığıyla başlar; V2 başka bir eğitim tarifidir ve karşılaştırmayı bozar.
        resnet = getattr(models, encoder_name(cfg))(weights="IMAGENET1K_V1" if m["pretrained"] and load_pretrained else None)
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])
        blocks = m.get("encoder_trainable_blocks", [] if m["freeze_encoder"] else ["all"])
        if set(blocks) - {"all", "layer1", "layer2", "layer3", "layer4"}:
            raise ValueError("Bilinmeyen ResNet eğitim bloğu")
        if m["freeze_encoder"] and blocks:
            raise ValueError("Donmuş kodlayıcıda eğitim bloğu açılamaz")
        self.encoder_blocks = {name: self.encoder[index] for name, index in
                               (("layer1", 4), ("layer2", 5), ("layer3", 6), ("layer4", 7))}
        self.trainable_blocks = blocks
        self.frozen = not blocks
        self.freeze_batch_norm = m.get("freeze_batch_norm", True)
        self.encoder.requires_grad_(False)
        for name in blocks:
            (self.encoder if name == "all" else self.encoder_blocks[name]).requires_grad_(True)
        self.project = nn.Linear(resnet.fc.in_features, m["d_model"])  # ResNet-18: 512, ResNet-50: 2048
        n_positions = (cfg["data"]["image_size"] // 32) ** 2 * m["max_frames"]
        self.visual_position = nn.Embedding(n_positions, m["d_model"])
        self.embedding = nn.Embedding(vocab_size, m["d_model"], padding_idx=0)
        self.text_position = nn.Embedding(m["max_tokens"], m["d_model"])
        layer = nn.TransformerDecoderLayer(m["d_model"], m["nhead"], m["dim_feedforward"],
                                           m["dropout"], batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, m["num_layers"])
        # TransformerDecoder kopyalarının başlangıç ağırlıkları ayrı örneklenir.
        for decoder_layer in self.decoder.layers:
            for p in decoder_layer.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        self.output = nn.Linear(m["d_model"], vocab_size)
        self.max_tokens = m["max_tokens"]

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        if mode:
            for name in self.trainable_blocks:
                (self.encoder if name == "all" else self.encoder_blocks[name]).train(True)
            if self.freeze_batch_norm:
                for module in self.encoder.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
        return self

    def encode(self, frames, valid_frames, precomputed=False):
        """precomputed: `frames` görüntü değil, sabit kodlayıcının önceden hesaplanmış özellikleridir."""
        b, t, c, h, w = frames.shape
        features = frames.reshape(b * t, c, h, w)
        if not precomputed:
            features = self.encoder(features)
        _, channels, height, width = features.shape
        memory = features.reshape(b, t, channels, height * width).permute(0, 1, 3, 2).reshape(b, -1, channels)
        memory = self.project(memory)
        memory = memory + self.visual_position(torch.arange(memory.shape[1], device=frames.device))[None]
        mask = (~valid_frames).repeat_interleave(height * width, dim=1)
        return memory, mask

    def decode(self, ids, memory, memory_mask):
        positions = torch.arange(ids.shape[1], device=ids.device)
        target = self.embedding(ids) + self.text_position(positions)[None]
        causal = torch.triu(torch.ones((ids.shape[1], ids.shape[1]), device=ids.device, dtype=torch.bool), diagonal=1)
        hidden = self.decoder(target, memory, tgt_mask=causal, tgt_key_padding_mask=ids.eq(0),
                              memory_key_padding_mask=memory_mask)
        return self.output(hidden)

    def forward(self, frames, valid_frames, ids, precomputed=False):
        return self.decode(ids, *self.encode(frames, valid_frames, precomputed))

    @torch.no_grad()
    def generate(self, frames, valid_frames):
        self.eval()
        memory, mask = self.encode(frames, valid_frames)
        ids = torch.ones((frames.shape[0], 1), device=frames.device, dtype=torch.long)
        ended = torch.zeros(frames.shape[0], device=frames.device, dtype=torch.bool)
        for _ in range(self.max_tokens - 1):
            logits = self.decode(ids, memory, mask)[:, -1].clone()
            logits[:, :2] = float("-inf")  # pad/bos yeniden üretilmez
            next_id = logits.argmax(-1)
            next_id = torch.where(ended, torch.full_like(next_id, 2), next_id)
            ids = torch.cat([ids, next_id[:, None]], dim=1)
            ended |= next_id.eq(2)
            if bool(ended.all()):
                break
        return ids

    @torch.no_grad()
    def beam_search(self, frames, valid_frames, beams):
        """Tek örnek için `beams` aday cümleyi birlikte izler; sözcük başına ortalama olasılığı en yüksek olanı verir.

        beams=1, generate ile aynı sonucu verir. Bitmeyen aday yalnızca hiçbiri bitmediyse döner."""
        if frames.shape[0] != 1 or beams < 1:
            raise ValueError("Aday araması tek örnek ve en az bir aday ister")
        self.eval()
        memory, mask = self.encode(frames, valid_frames)
        ids, scores, finished = torch.ones((1, 1), device=frames.device, dtype=torch.long), torch.zeros(1, device=frames.device), []
        for _ in range(self.max_tokens - 1):
            n = ids.shape[0]
            logits = self.decode(ids, memory.expand(n, -1, -1), mask.expand(n, -1))[:, -1].clone()
            logits[:, :2] = float("-inf")
            total = scores[:, None] + logits.log_softmax(-1)
            values, flat = total.flatten().topk(min(beams - len(finished), total.numel()))
            ids = torch.cat([ids[flat // logits.shape[1]], (flat % logits.shape[1])[:, None]], dim=1)
            ended = ids[:, -1].eq(2)
            finished += [(float(v) / (ids.shape[1] - 1), row[None]) for v, row in zip(values[ended], ids[ended])]
            ids, scores = ids[~ended], values[~ended]
            if len(finished) >= beams or not len(ids):
                break
        if not finished:
            return ids[scores.argmax()][None]
        return max(finished, key=lambda item: item[0])[1]


def collate(samples):
    frames, texts = zip(*samples)
    b, t = len(frames), max(frame.shape[0] for frame in frames)
    padded = frames[0].new_zeros((b, t, *frames[0].shape[1:]))
    valid = torch.zeros((b, t), dtype=torch.bool)
    ids = torch.zeros((b, max(map(len, texts))), dtype=torch.long)
    for i, (frame, text) in enumerate(samples):
        padded[i, :len(frame)] = frame
        valid[i, :len(frame)] = True
        ids[i, :len(text)] = torch.tensor(text)
    return padded, valid, ids
