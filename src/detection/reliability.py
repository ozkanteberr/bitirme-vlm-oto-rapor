"""Tespit puanının hangi değerden sonra güvenilir olduğunu sınıf sınıf ölçer.

    python -m src.detection.reliability --gt gercek.json --pred tahmin_centernet.json --model centernet-r18-visdrone

Girdi: src.detection.centernet_compare çıktıları (COCO biçimi, eğitimde kullanılmayan doğrulama kareleri).
Modellerin puanları farklı dağılır: YOLO için uygun olan 0,50 sınırı başka modelde anlamsız olabilir.
Kural (sonuca bakmadan önce sabit): puanı sınırın üstünde olan tespitlerin en az %80'i doğru olmalı (IoU 0,5) ve
bu, daha yüksek sınırlarda da bozulmamalı; en az 20 tespit gerekir. Koşulu sağlayan en küçük sınır seçilir.
Hiçbir sınır sağlamıyorsa sınıf için null yazılır: rapor o sınıfı hiçbir zaman kesin bildirmez.

Çıktı configs/report.yaml > detector_min_score içine konur.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TARGET, MIN_N = 0.80, 20
GRID = [round(0.20 + 0.05 * i, 2) for i in range(15)]  # 0,20–0,90


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """COCO kutuları (x, y, genişlik, yükseklik)."""
    a, b = a[:, None], b[None]
    side = lambda k: np.clip(np.minimum(a[..., k] + a[..., k + 2], b[..., k] + b[..., k + 2]) - np.maximum(a[..., k], b[..., k]), 0, None)
    inter = side(0) * side(1)
    return inter / (a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter)


def matches(gt: dict, preds: list[dict], iou: float = 0.5) -> dict[int, list[tuple[float, bool]]]:
    """Sınıf -> [(puan, doğru mu)]. Yüksek puanlı tespit önce eşleşir; bir nesne bir kez sayılır."""
    truth, found, out = defaultdict(list), defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        truth[a["image_id"], a["category_id"]].append(a["bbox"])
    for p in preds:
        found[p["image_id"], p["category_id"]].append((p["score"], p["bbox"]))
    for key, rows in found.items():
        rows.sort(key=lambda r: -r[0])
        m = iou_matrix(np.array([b for _, b in rows], float), np.array(truth[key], float)) if key in truth else None
        used = set()
        for i, (score, _) in enumerate(rows):
            hit = None if m is None else next((j for j in np.argsort(-m[i]) if m[i, j] >= iou and j not in used), None)
            if hit is not None:
                used.add(hit)
            out[key[1]].append((score, hit is not None))
    return out


def table(rows: list[tuple[float, bool]]) -> dict[float, tuple[float, int]]:
    """sınır -> (doğruluk, tespit sayısı)"""
    s, ok = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    return {t: (float(ok[s >= t].mean()), int((s >= t).sum())) for t in GRID if (s >= t).any()}


def choose(rows: list[tuple[float, bool]]) -> float | None:
    usable = [(t, p) for t, (p, n) in table(rows).items() if n >= MIN_N] if rows else []
    good = [t for i, (t, _) in enumerate(usable) if all(p >= TARGET for _, p in usable[i:])]
    return min(good, default=None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sınıf başına güven sınırı seçer.")
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--model", required=True, help="configs/report.yaml > detector_classes içindeki ad")
    a = ap.parse_args(argv)
    gt, preds = (json.loads(p.read_text(encoding="utf-8")) for p in (a.gt, a.pred))
    found = matches(gt, preds)
    print(f"# {len(gt['images'])} doğrulama karesi, {len(gt['annotations'])} nesne; hedef %{100 * TARGET:.0f}")
    print(f"  {a.model}:")
    for c in gt["categories"]:
        rows = found.get(c["id"], [])
        t = choose(rows)
        if t is None:
            best = max(((p, n, k) for k, (p, n) in table(rows).items() if n >= MIN_N), default=None) if rows else None
            note = f"en iyi %{100 * best[0]:.0f}, puan >= {best[2]:.2f}, {best[1]} tespit" if best else "yeterli tespit yok"
        else:
            p, n = table(rows)[t]
            note = f"%{100 * p:.0f} doğru, {n} tespit"
        print(f"    {c['name']}: {'null' if t is None else f'{t:.2f}'}   # {note}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
