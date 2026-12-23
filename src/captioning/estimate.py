"""Deneme koşusunun token kullanımından tam koşuyu tahmin eder (Ç2, 3. adım).

    python -m src.captioning.estimate --run <deneme>/vlm --total 500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def estimate(run: Path, total: int):
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
    for path in sorted(run.glob("session_*.json")):  # kesilip sürdürülen denemenin bütün oturumları
        for key, value in json.loads(path.read_text(encoding="utf-8"))["usage_this_session"].items():
            usage[key] += value
    n = sum(1 for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    if not n or not usage["requests"]:
        raise ValueError("Deneme koşusunda tamamlanmış istek yok")
    return {"pilot_n": n, "pilot": usage, "total_n": total,
            "estimated": {key: round(value / n * total) for key, value in usage.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--total", type=int, required=True)
    a = ap.parse_args(argv)
    result = estimate(a.run, a.total)
    e = result["estimated"]
    fmt = lambda x: f"{x:,}".replace(",", ".")
    print(json.dumps(result, ensure_ascii=False))
    print(f"Ekibe: {result['pilot_n']} örnekten tahmin: {a.total} örnek için yaklaşık {fmt(e['prompt_tokens'])} giriş + "
          f"{fmt(e['completion_tokens'])} çıkış token. Hafta içi 09–18 arasında fiyat iki katı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
