"""JSONL okuma/yazma yardımcıları. API ve model çıktıları satır satır JSONL'e yazılır;
iş yarıda kesilirse kaldığı yerden devam edilebilir."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        return
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done_ids(path: str | Path, key: str = "id") -> set:
    """Daha önce işlenmiş örneklerin kimlikleri (kaldığı yerden devam için)."""
    return {r[key] for r in read_jsonl(path) if key in r}
