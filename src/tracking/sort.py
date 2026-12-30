"""SORT takipçisi (Bewley ve ark., 2016, "Simple Online and Realtime Tracking").

Her nesnenin yeri sabit hız varsayan bir Kalman süzgeciyle tahmin edilir; tahminler yeni kutularla IoU üzerinden
Macar yöntemiyle eşleştirilir. Görünüm ve kamera hareketi kullanılmaz. Makaledeki tarife göre burada yazıldı; yazarların
GPL-3.0 lisanslı kodundan satır alınmadı. Makalede verilmeyen gürültü değerleri o kodun kullandığı değerlerdir.

Ayarlar
  max_age        eşleşmeyen izin kaç kare bekletileceği
  min_hits       yeni izin bildirilmesi için, ilk görülmeden sonra art arda kaç karede eşleşmesi gerektiği
  iou_threshold  eşleşme sayılmak için en az örtüşme
Eşleşme sınıfa bakmaz (ultralytics'teki ByteTrack ve BoT-SORT gibi); kutuya son eşleşen tespitin sınıfı yazılır.
"""
from __future__ import annotations

import numpy as np

from src.tracking.evaluate import iou_matrix

# Durum: merkez x, merkez y, alan, en/boy oranı ve ilk üçünün hızı. Oran sabit kabul edilir.
F = np.eye(7)
F[[0, 1, 2], [4, 5, 6]] = 1
H = np.eye(4, 7)
Q = np.diag([1, 1, 1, 1, .01, .01, .0001])
R = np.diag([1., 1, 10, 10])
P0 = np.diag([10., 10, 10, 10, 1e4, 1e4, 1e4])


def to_state(xyxy: np.ndarray) -> np.ndarray:
    w, h = xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]
    return np.stack([xyxy[:, 0] + w / 2, xyxy[:, 1] + h / 2, w * h, w / h], axis=1)


def to_xyxy(state: np.ndarray) -> np.ndarray:
    x, y, area, ratio = state[:, :4].T
    w = np.sqrt(area * ratio)
    h = area / w
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


class Sort:
    def __init__(self, max_age: int = 1, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age, self.min_hits, self.iou_threshold = max_age, min_hits, iou_threshold
        self.frame = self.last_id = 0
        self.x, self.P = np.zeros((0, 7)), np.zeros((0, 7, 7))
        # iz başına: kimlik, art arda eşleşme, son eşleşmeden beri geçen kare; son tespitin güveni ve sınıfı
        self.info = np.zeros((0, 3), int)
        self.last = np.zeros((0, 2))

    def _keep(self, mask: np.ndarray) -> None:
        self.x, self.P, self.info, self.last = self.x[mask], self.P[mask], self.info[mask], self.last[mask]

    def _predict(self) -> None:
        self.x[self.x[:, 2] + self.x[:, 6] <= 0, 6] = 0  # alan eksiye inmesin
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + Q
        self.info[self.info[:, 2] > 0, 1] = 0
        self.info[:, 2] += 1
        self._keep(np.isfinite(self.x).all(axis=1) & (self.x[:, 2] > 0) & (self.x[:, 3] > 0))

    def _correct(self, t: np.ndarray, z: np.ndarray) -> None:
        P = self.P[t]
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        self.x[t] += (K @ (z - self.x[t] @ H.T)[..., None])[..., 0]
        self.P[t] = (np.eye(7) - K @ H) @ P

    def update(self, dets) -> np.ndarray:
        """dets: .xyxy, .conf, .cls. Döner: (N, 7) x1, y1, x2, y2, kimlik, güven, sınıf; yalnızca bu karede görülenler."""
        from scipy.optimize import linear_sum_assignment
        self.frame += 1
        self._predict()
        box = np.asarray(dets.xyxy, float).reshape(-1, 4)
        ok = (box[:, 2] > box[:, 0]) & (box[:, 3] > box[:, 1])
        box, last = box[ok], np.stack([dets.conf, dets.cls], axis=1)[ok].astype(float)
        iou = iou_matrix(to_xyxy(self.x), box)
        t, d = linear_sum_assignment(iou, maximize=True)
        good = iou[t, d] >= self.iou_threshold
        t, d = t[good], d[good]
        if len(t):
            self._correct(t, to_state(box[d]))
            self.info[t, 1] += 1
            self.info[t, 2] = 0
            self.last[t] = last[d]
        new = np.setdiff1d(np.arange(len(box)), d)
        ids = self.last_id + 1 + np.arange(len(new))
        self.last_id += len(new)
        self.x = np.vstack([self.x, np.hstack([to_state(box[new]), np.zeros((len(new), 3))])])
        self.P = np.concatenate([self.P, np.repeat(P0[None], len(new), axis=0)])
        self.info = np.vstack([self.info, np.stack([ids, 0 * ids, 0 * ids], axis=1)])
        self.last = np.vstack([self.last, last[new]])
        self._keep((self.info[:, 2] <= self.max_age) & (self.x[:, 2] > 0) & (self.x[:, 3] > 0))
        seen = (self.info[:, 2] == 0) & ((self.info[:, 1] >= self.min_hits) | (self.frame <= self.min_hits))
        return np.hstack([to_xyxy(self.x[seen]), self.info[seen, :1], self.last[seen]])
