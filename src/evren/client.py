"""EVREN LLM/VLM API için küçük, ortak istemci (OpenAI uyumlu uç nokta).

Kurallar (configs/evren.yaml):
  * en fazla 8 eşzamanlı istek (asyncio.Semaphore)
  * 429 yanıtında Retry-After başlığı kadar bekle; diğer geçici hatalarda üstel bekleme
  * anahtar ve adres ortam değişkeninden / Colab Secrets'tan okunur, koda yazılmaz

Kullanım:
    client = EvrenClient.from_config()
    text = await client.chat("gemma-4-31b", [{"role": "user", "content": "..."}])

Görsel yardımcıları yalnızca yerel dosyaları base64 olarak gönderir; veriyi başka bir yere yüklemez.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import random
from pathlib import Path
from zoneinfo import ZoneInfo

from src.common.config import load_config
from src.common.secrets import get_secret

ROOT = Path(__file__).resolve().parents[2]
PEAK_HOURS = range(9, 18)  # hafta içi 09:00-18:00 fiyat x2


def is_peak(now: dt.datetime | None = None) -> bool:
    # Colab UTC çalışır; fiyat dilimi Türkiye saatine göredir.
    now = now or dt.datetime.now(ZoneInfo("Europe/Istanbul"))
    return now.weekday() < 5 and now.hour in PEAK_HOURS


class EvrenClient:
    def __init__(self, base_url: str, api_key: str, max_concurrency: int = 8,
                 max_attempts: int = 6, _client=None):
        if max_concurrency > 8:
            raise ValueError("EVREN hesap başına en fazla 8 eşzamanlı isteğe izin veriyor")
        if _client is None:
            from openai import AsyncOpenAI
            _client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=120)
        self._client = _client
        self._sem = asyncio.Semaphore(max_concurrency)
        self.max_attempts = max_attempts
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}

    @classmethod
    def from_config(cls, path: str | Path = ROOT / "configs" / "evren.yaml") -> "EvrenClient":
        cfg = load_config(path)
        return cls(base_url=get_secret(cfg["base_url_env"]), api_key=get_secret(cfg["api_key_env"]),
                   max_concurrency=cfg["max_concurrency"], max_attempts=cfg["retry"]["max_attempts"])

    async def chat(self, model: str, messages: list[dict], return_finish: bool = False, **kw):
        """Yanıt metnini döndürür; return_finish=True ise (metin, finish_reason).
        finish_reason == "length" yanıtın max_tokens'ta kesildiğini gösterir."""
        r = await self._request(self._client.chat.completions.create, model=model, messages=messages, **kw)
        self.usage["requests"] += 1
        if getattr(r, "usage", None):
            self.usage["prompt_tokens"] += r.usage.prompt_tokens or 0
            self.usage["completion_tokens"] += r.usage.completion_tokens or 0
        text = (r.choices[0].message.content or "").strip()
        return (text, getattr(r.choices[0], "finish_reason", None)) if return_finish else text

    async def model_info(self, model: str) -> dict:
        """GET /v1/models/{model}: sağlayıcının ek sınır/yetenek alanlarını da korur.

        Sabit bir video süresi varsayılmaz; dönen model kartı değerlendirilmelidir.
        """
        result = await self._request(self._client.models.retrieve, model)
        return result.model_dump(mode="json")

    async def chat_image(self, model: str, image: str | Path, prompt: str,
                         *, max_bytes: int | None = None, **kw):
        from src.evren.media import image_part
        content = [{"type": "text", "text": prompt}, image_part(image, max_bytes=max_bytes)]
        return await self.chat(model, [{"role": "user", "content": content}], **kw)

    async def chat_video(self, model: str, video: str | Path, prompt: str,
                         *, max_bytes: int | None = None, max_duration_s: float | None = None,
                         max_pixels: int | None = None, **kw):
        """Tek ham video: video_url + base64 (vLLM uyumlu uzantı).

        EVREN qwen3-vl-30b ile 2026-12-15'te MP4/base64 canlı denemesi doğrulandı.
        Güncel sınırlar model_info ile sorgulanıp aşağıdaki yerel sınırlara aktarılır.
        Hata olursa sessizce kare moduna geçmez; deneyin yöntemi korunur.
        """
        from src.evren.media import video_part
        content = [{"type": "text", "text": prompt},
                   video_part(video, max_bytes=max_bytes, max_duration_s=max_duration_s,
                              max_pixels=max_pixels)]
        return await self.chat(model, [{"role": "user", "content": content}], **kw)

    async def chat_video_frames(self, model: str, video: str | Path, prompt: str,
                                *, max_frames: int, max_edge: int, jpeg_quality: int, **kw):
        """Video boyunca örneklenen kareleri, özgün kare/zaman bilgileriyle gönderir."""
        from src.evren.media import sample_video
        content, metadata = sample_video(video, max_frames=max_frames, max_edge=max_edge,
                                         jpeg_quality=jpeg_quality)
        text = await self.chat(model, [{"role": "user", "content": [
            {"type": "text", "text": prompt}, *content]}], **kw)
        return text, metadata

    async def aclose(self):
        await self._client.close()

    async def _request(self, operation, *args, **kw):
        from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
        async with self._sem:
            for attempt in range(1, self.max_attempts + 1):
                try:
                    return await operation(*args, **kw)
                except RateLimitError as e:
                    if attempt == self.max_attempts:
                        raise
                    await asyncio.sleep(_retry_after(e, attempt))
                except (APIConnectionError, APITimeoutError) as e:
                    if attempt == self.max_attempts:
                        raise
                    await asyncio.sleep(_backoff(attempt))
                except APIStatusError as e:
                    if e.status_code < 500 or attempt == self.max_attempts:
                        raise  # 4xx (yanlış model adı, anahtar vb.) tekrar denenmez
                    await asyncio.sleep(_backoff(attempt))
        raise RuntimeError("ulaşılmaz")


def _backoff(attempt: int) -> float:
    return min(60.0, 2 ** attempt) + random.random()


def _retry_after(err, attempt: int) -> float:
    try:
        return float(err.response.headers.get("retry-after")) + 0.5
    except (AttributeError, TypeError, ValueError):
        return _backoff(attempt)
