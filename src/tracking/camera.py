"""Kameranın görüntüyü ne kadar kaydırdığını ölçer; duran nesne kamera yüzünden "hareket etti" sayılmasın.

Ardışık karelerde köşe noktaları izlenir, çoğunluğun uyduğu kayma + dönme + yakınlaşma kameranındır (RANSAC).
Araçlar azınlıkta kaldığı için sonucu bozmaz. Görüntünün çoğunu hareketli nesneler kaplarsa ya da sahne aniden
değişirse uyan nokta azalır; o zaman None döner ve rapor kamera ayrımı yapmaz.
Sınırı: küçük hatalar uzun videoda birikir ve derinlik farkı (ör. yakındaki direk) tam giderilemez.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WIDTH = 640            # hız için bu genişliğe küçültülür
MIN_POINTS, MIN_SHARE = 30, 0.25


def step(prev: np.ndarray, cur: np.ndarray) -> np.ndarray | None:
    """Önceki karenin noktalarını bu kareye taşıyan 3x3 dönüşüm (gri görüntüler)."""
    import cv2
    p = cv2.goodFeaturesToTrack(prev, 600, 0.01, 8)
    if p is None or len(p) < MIN_POINTS:
        return None
    q, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p, None)
    ok = status.ravel() == 1
    if ok.sum() < MIN_POINTS:
        return None
    m, inside = cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if m is None or inside.sum() < MIN_POINTS or inside.mean() < MIN_SHARE:
        return None
    return np.vstack([m, [0, 0, 1]])


def camera_path(source: str | Path) -> list[np.ndarray] | None:
    """Her kare için ilk kareden o kareye dönüşüm; güvenilir ölçülemiyorsa None."""
    import cv2

    from src.detection.centernet import read_frames
    path, prev, scale = [np.eye(3)], None, 1.0
    for rgb in read_frames(Path(source)):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        scale = min(1.0, WIDTH / gray.shape[1])
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if prev is not None:
            m = step(prev, gray)
            if m is None:
                return None
            path.append(m @ path[-1])
        prev = gray
    if prev is None:
        return None
    s = np.diag([scale, scale, 1.0])
    return [np.linalg.inv(s) @ m @ s for m in path]


def net_shift(boxes: list[tuple[int, tuple]], path: list[np.ndarray], width: int, height: int) -> tuple[float, float]:
    """(kamera çıkarıldıktan sonraki kayma, nesnenin boyu), piksel. boxes: kare sırasıyla (kare, x1y1x2y2).

    Kenarda kesilen kutunun ortası kayar; tamamı görünen ilk ve son kutu varsa onlar kullanılır.
    """
    whole = [b for b in boxes if b[1][0] > 2 and b[1][1] > 2 and b[1][2] < width - 2 and b[1][3] < height - 2]
    used = whole if len(whole) >= 2 else boxes
    (f0, a), (f1, b) = used[0], used[-1]
    centre = lambda r: np.array([(r[0] + r[2]) / 2, (r[1] + r[3]) / 2, 1.0])
    expected = path[f1] @ np.linalg.inv(path[f0]) @ centre(a)
    size = float(np.median([max(r[2] - r[0], r[3] - r[1]) for _, r in used]))
    return float(np.linalg.norm(centre(b)[:2] - expected[:2])), size
