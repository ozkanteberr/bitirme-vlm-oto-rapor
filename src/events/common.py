"""Olay sınıflandırma ortak parçaları: kare örnekleme, CLIP kodlayıcı, evidence 'event' bloğu."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np


def video_class(video_id: str) -> str:
    """'TrafficCollision_012.mp4' -> 'TrafficCollision' (CapERA adlandırması)."""
    return re.sub(r"_\d+(\.mp4)?$", "", Path(video_id).name)


def sample_frame_indices(n_total: int, k: int) -> list[int]:
    """n_total kareden k tanesini eşit aralıkla seçer (her parçanın ortası)."""
    if n_total <= 0:
        return []
    k = min(k, n_total)
    return [int((i + 0.5) * n_total / k) for i in range(k)]


def read_frames(video_path: str | Path, k: int) -> list:
    """Videodan k kare (RGB, PIL.Image). Okunamayan kareler atlanır."""
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in sample_frame_indices(n, k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


POOLINGS = ("mean", "mean_max", "mean_diff")


def pool_frames(frames: np.ndarray, k: int, pooling: str = "mean") -> np.ndarray:
    """Kare başı özelliklerden (..., K, D) video özelliği.

    K karelik örneklemden k tanesi eşit aralıkla alınır (sample_frame_indices(16, 8) = 1, 3, ..., 15,
    yani 16 karenin içinden 8 karelik eşit aralıklı örneklem). pooling:
      mean     : karelerin ortalaması (yeniden normalize)  -> D boyut
      mean_max : ortalama ve eleman bazında maksimum yan yana -> 2D boyut
      mean_diff: ortalama ve art arda gelen kareler arasındaki mutlak farkın ortalaması yan yana -> 2D boyut (hareket)
    """
    sub = frames[..., sample_frame_indices(frames.shape[-2], k), :].astype(np.float32)
    mean = l2norm(sub.mean(axis=-2))
    if pooling == "mean":
        return mean
    if pooling == "mean_max":
        return np.concatenate([mean, l2norm(sub.max(axis=-2))], axis=-1)
    if pooling == "mean_diff":
        if sub.shape[-2] < 2:
            raise ValueError("mean_diff için en az 2 kare gerekir")
        return np.concatenate([mean, l2norm(np.abs(np.diff(sub, axis=-2)).mean(axis=-2))], axis=-1)
    raise ValueError(f"bilinmeyen pooling: {pooling}")


def _as_tensor(f):
    """transformers 5.x get_*_features bir çıktı nesnesi döndürür; 4.x doğrudan tensör."""
    return f if hasattr(f, "float") else f.pooler_output


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class ClipEncoder:
    """Donmuş CLIP (transformers). Görüntü ve metin için L2-normalize özellik verir."""

    def __init__(self, model_name: str, device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)
        self.dtype = dtype

    def images(self, imgs: list, batch_size: int = 64) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                px = self.proc(images=imgs[i:i + batch_size], return_tensors="pt")["pixel_values"]
                f = self.model.get_image_features(pixel_values=px.to(self.device, self.dtype))
                out.append(_as_tensor(f).float().cpu().numpy())
        return l2norm(np.concatenate(out)) if out else np.zeros((0, self.model.config.projection_dim))

    def texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            tok = self.proc(text=texts, return_tensors="pt", padding=True).to(self.device)
            f = self.model.get_text_features(**tok)
        return l2norm(_as_tensor(f).float().cpu().numpy())

    def video(self, video_path: str | Path, k: int) -> np.ndarray | None:
        """Video özelliği: k karenin özelliklerinin ortalaması (yeniden normalize)."""
        frames = read_frames(video_path, k)
        if not frames:
            return None
        return l2norm(self.images(frames).mean(axis=0))

    def video_frames(self, video_path: str | Path, k: int) -> np.ndarray | None:
        """Kare başı özellikler (k, D). Videoda k'dan az kare okunursa kareler tekrarlanarak k'ya tamamlanır."""
        frames = read_frames(video_path, k)
        if not frames:
            return None
        f = self.images(frames)
        if len(f) < k:
            f = f[np.linspace(0, len(f) - 1, k).round().astype(int)]
        return f


def event_block(probs: np.ndarray, classes: list[str], class_cfg: dict, top_k: int = 3) -> dict:
    """Olasılık vektöründen evidence.json 'event' bloğu."""
    order = np.argsort(-probs)[:top_k]
    best = classes[order[0]]
    return {"label": best, "label_tr": class_cfg[best]["tr"], "score": round(float(probs[order[0]]), 4),
            "top_k": [{"label": classes[i], "score": round(float(probs[i]), 4)} for i in order]}


def norm_name(name: str) -> str:
    """'Baseball_001 .mp4' -> 'Baseball_001.mp4' (ERA zip'teki adlarda uzantıdan önce boşluk var)."""
    return Path(name).name.replace(" ", "")


def video_key(split: str, name: str) -> str:
    """Video dizini anahtarı. ERA'da Train ve Test klasörlerinde AYNI adlı farklı videolar var
    (ör. Videos/Train/Baseball/Baseball_001.mp4 ve Videos/Test/Baseball/Baseball_001.mp4),
    bu yüzden yalnızca dosya adı yetmez; bölünme de anahtara girer."""
    return f"{split.lower()}/{norm_name(name)}"


_TRAIN_DIRS = {"train", "training", "tra"}  # ERA zip'inde train klasörünün adı "Videos/Tra"


def _split_of(path: Path) -> str:
    parts = {p.lower() for p in path.parts[:-1]}
    return "test" if "test" in parts else "train" if parts & _TRAIN_DIRS else ""


def build_index(extract_dir: Path) -> dict[str, Path]:
    return {video_key(_split_of(p.relative_to(extract_dir)), p.name): p for p in extract_dir.rglob("*.mp4")}


def ensure_extracted(zip_path: str | Path, extract_dir: str | Path) -> dict[str, Path]:
    """ERA_Dataset.zip'ten yalnızca videoları (.mp4) bir kez açar; 'train/Ad.mp4' / 'test/Ad.mp4' -> yol.
    Zip'teki tek kare görüntüleri kullanılmadığı için açılmaz (disk ve süre tasarrufu)."""
    extract_dir = Path(extract_dir)
    index = build_index(extract_dir) if extract_dir.exists() else {}
    if not index:
        print(f"Açılıyor (yalnızca .mp4): {zip_path} -> {extract_dir}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir, members=[m for m in z.namelist() if m.lower().endswith(".mp4")])
        index = build_index(extract_dir)
    return index
