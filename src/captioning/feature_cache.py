"""Sabit görüntü kodlayıcının özelliklerini diskte saklar.

İlk aşamada (ve ikinci aşamada ResNet açılmadıysa) ResNet hiç değişmez, görüntüler de rastgele değiştirilmez;
aynı görüntü her turda aynı özelliği verir. Özellik bir kez hesaplanınca geriye yalnızca küçük Transformer'ın
eğitimi kalır, ekran kartı gerekmez. Dosyalar yerel diskte durmalı (ResNet-50 ile 5.000 görüntü yaklaşık 2 GB,
8 kareli 1.473 video yaklaşık 4,7 GB); repoya veya Drive'a konmaz.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.captioning.baseline import encoder_name, load_frames


def encoder_fingerprint(model, cfg):
    """Özelliği belirleyen her şey: kodlayıcı ağırlıkları, görüntü boyutu, normalleştirme, kare sayısı."""
    value = hashlib.sha256(json.dumps([encoder_name(cfg), cfg["data"]["image_size"], cfg["data"]["mean"],
                                       cfg["data"]["std"], cfg["model"]["max_frames"]]).encode())
    for name, tensor in model.encoder.state_dict().items():
        value.update(name.encode())
        value.update(tensor.detach().cpu().numpy().tobytes())
    return value.hexdigest()


class FeatureCache:
    def __init__(self, root, model, cfg, media_sha):
        if not model.frozen:
            raise ValueError("Özellik önbelleği yalnızca sabit kodlayıcıyla kullanılır")
        self.cfg, self.media_sha, self.memory = cfg, media_sha, {}
        self.folder = Path(root) / f"{encoder_name(cfg)}_{encoder_fingerprint(model, cfg)[:16]}"

    def path(self, row):
        return self.folder / f"{self.media_sha[row['path']]}.npy"

    def load(self, row):
        path = self.path(row)
        if path not in self.memory:  # ilk turdan sonra diskten okunmaz (boyutlar dosya başında)
            self.memory[path] = torch.from_numpy(np.load(path))
        return self.memory[path]

    @torch.no_grad()
    def build(self, rows, model, device, frame_cache=None):
        missing = list({self.path(row): row for row in rows if not self.path(row).exists()}.items())
        self.folder.mkdir(parents=True, exist_ok=True)
        model.eval()
        for number, (path, row) in enumerate(missing, 1):
            frames = load_frames(row["path"], row["media_type"], self.cfg, cache_dir=frame_cache)
            temp = path.with_name(f"{path.stem}.{os.getpid()}.partial")
            with temp.open("wb") as stream:
                np.save(stream, model.encoder(frames.to(device)).cpu().numpy())
            temp.replace(path)
            if number % 500 == 0 or number == len(missing):
                print(f"Özellik: {number}/{len(missing)}", flush=True)
