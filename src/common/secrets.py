"""Gizli anahtarları güvenli biçimde okur. Anahtar asla koda veya repoya yazılmaz.

Sıra: 1) ortam değişkeni / .env dosyası  2) Colab Secrets (google.colab.userdata)
"""
from __future__ import annotations

import os


def get_secret(name: str) -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    value = os.environ.get(name)
    if value:
        return value
    try:
        from google.colab import userdata  # type: ignore
        value = userdata.get(name)
        if value:
            return value
    except Exception:
        pass
    raise RuntimeError(
        f"{name} bulunamadı. Yerelde .env dosyasına, Colab'da Secrets bölümüne ekleyin."
    )
