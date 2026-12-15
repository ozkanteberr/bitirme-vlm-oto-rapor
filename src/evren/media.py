"""Yerel görüntü/video doğrulama ve çok kipli API içerik blokları."""
from __future__ import annotations

import base64
import io
import math
from pathlib import Path


def _read(path: str | Path, max_bytes: int | None) -> bytes:
    path = Path(path)
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes pozitif olmalı")
    with path.open("rb") as stream:
        data = stream.read() if max_bytes is None else stream.read(max_bytes + 1)
    if not data:
        raise ValueError(f"Boş dosya: {path.name}")
    if max_bytes is not None and len(data) > max_bytes:
        raise ValueError(f"{path.name}: yerel dosya boyutu sınırı aşıldı ({max_bytes} bayt)")
    return data


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def image_part(path: str | Path, *, max_bytes: int | None = None) -> dict:
    from PIL import Image
    data = _read(path, max_bytes)
    with Image.open(io.BytesIO(data)) as image:
        mime = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(image.format)
        if mime is None or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Tek kareli JPEG, PNG veya WEBP görüntüsü gerekli")
        image.verify()
    return {"type": "image_url", "image_url": {"url": _data_url(data, mime)}}


def video_info(path: str | Path) -> dict:
    import cv2
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Video açılamadı: {path.name}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        values = [capture.get(k) for k in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH,
                                          cv2.CAP_PROP_FRAME_HEIGHT)]
        if not all(math.isfinite(v) and v > 0 for v in [fps, *values]):
            raise ValueError("Videonun FPS, kare sayısı veya boyut bilgisi okunamadı")
        frames, width, height = map(int, values)
        return {"width": width, "height": height, "fps": fps,
                "n_frames": frames, "duration_s": frames / fps}
    finally:
        capture.release()


def video_part(path: str | Path, *, max_bytes: int | None = None,
               max_duration_s: float | None = None, max_pixels: int | None = None) -> dict:
    path = Path(path)
    mime = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
            ".avi": "video/x-msvideo"}.get(path.suffix.lower())
    if mime is None:
        raise ValueError("MP4, WEBM, MOV veya AVI video gerekli")
    info = video_info(path)
    if max_pixels is not None:
        if max_pixels <= 0:
            raise ValueError("max_pixels pozitif olmalı")
        if info["width"] * info["height"] > max_pixels:
            raise ValueError(f"Video {info['width']}x{info['height']} piksel; belirlenen sınır {max_pixels} piksel")
    if max_duration_s is not None:
        if not math.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError("max_duration_s sonlu ve pozitif olmalı")
        if info["duration_s"] > max_duration_s:
            raise ValueError(f"Video {info['duration_s']:.3f} sn; belirlenen sınır {max_duration_s} sn")
    return {"type": "video_url", "video_url": {"url": _data_url(_read(path, max_bytes), mime)}}


def sample_video(path: str | Path, *, max_frames: int, max_edge: int, jpeg_quality: int) -> tuple:
    """Sabit FPS videoda ilk/son kareyi kapsayan eşit aralıklı örnekleme.

    Zamanlar kare_indeksi / fps'ten hesaplanır; değişken FPS için kesin PTS değildir.
    """
    import cv2
    if max_frames < 1 or max_edge < 1 or not 1 <= jpeg_quality <= 100:
        raise ValueError("Kare sayısı/boyutu pozitif, JPEG kalitesi 1-100 olmalı")
    info = video_info(path)
    count = min(max_frames, info["n_frames"])
    indices = ([0] if count == 1 else
               [round(i * (info["n_frames"] - 1) / (count - 1)) for i in range(count)])
    content, sampled = [], []
    capture = cv2.VideoCapture(str(path))
    try:
        for index in indices:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Videoda {index}. kareye gidilemedi")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Videonun {index}. karesi çözülemedi")
            height, width = frame.shape[:2]
            scale = min(1.0, max_edge / max(width, height))
            if scale < 1:
                frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if not ok:
                raise ValueError(f"{index}. kare JPEG'e dönüştürülemedi")
            time_s = index / info["fps"]
            content.extend([{"type": "text", "text": f"Kare {index}; video zamanı yaklaşık {time_s:.3f} saniye."},
                            {"type": "image_url", "image_url": {"url": _data_url(encoded.tobytes(), "image/jpeg")}}])
            sampled.append({"frame": index, "time_s": time_s})
    finally:
        capture.release()
    return content, {**info, "sampled_frames": sampled, "time_basis": "frame_index/fps"}
