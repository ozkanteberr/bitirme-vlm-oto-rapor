"""Video ilerledikçe güncellenen rapor (tezde G13).

    python -m src.report.stream --video v.mp4 --weights <best.pt> --every 2 --out outputs/guncel \
        [--base <betimleme ve olay kanıtı>.json]

Takip videoda bir kez çalışır. Her --every saniyede, yalnızca o ana kadarki karelerden kanıt ve R1 raporu üretilir;
önceki rapora göre yeni olan bilgiler gunluk.md'ye eklenir. Bildirilmiş bir nesne yeniden "yeni" diye bildirilmez.

- ByteTrack kareleri sırayla işler ve geleceğe bakmaz. Bu yüzden bir andaki ara sonuç, video o anda kesilseydi
  alınacak sonuçla aynıdır (testle denetlenir).
- --base videonun tamamından çıkarılmış betimleme ve olaydır. Ara raporlara konursa henüz görülmemiş
  karelerin bilgisi sızar; bu yüzden yalnızca son rapora eklenir. Ara raporlarda ikisi BELİRSİZ kalır.
- Önceki bilgi değişirse (iz düştü, sınıfı değişti, sayı belirsizleşti) sessizce silinmez, "Düzeltme" diye yazılır.

Çıktı: gunluk.md, gunluk.json, ara/<saniye>.json (kanıt), guncel_rapor.md ve guncel_rapor.json (son hâli)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

from src.common.config import load_config
from src.common.text import tr_capitalize
from src.evidence.schema import validate_evidence
from src.report.r1 import _num, _regions_text, build_report
from src.tracking.track import Obs, build_evidence

ROOT = Path(__file__).resolve().parents[2]


def checkpoints(n_frames: int, fps: float, every_s: float) -> list[int]:
    """Ara raporların kare sınırları (o kareden öncesi görülmüştür). Son sınır videonun sonudur."""
    step = max(1, round(every_s * fps))
    return [*range(step, n_frames, step), n_frames]


def snapshots(obs: list[Obs], info: dict, cfg: dict, det_cfg: dict, every_s: float, *, source_id: str, dataset: str,
              path: str, config_path: str, base: dict | None = None, camera: list | None = None):
    """(görülen kare sayısı, kanıt) dizisi. Nesne adları (t1, t2...) bütün ara sonuçlarda aynıdır."""
    keys: dict[int, str] = {}
    n_frames = max(info["n_frames"], max((o.frame for o in obs), default=-1) + 1)
    ends = checkpoints(n_frames, info["fps"], every_s)
    for end in ends:
        last = end == ends[-1]
        ev = build_evidence([o for o in obs if o.frame < end], {**info, "n_frames": end}, cfg, det_cfg,
                            source_id=source_id, dataset=dataset, path=path, config_path=config_path,
                            base=copy.deepcopy(base) if last and base else None, keys=keys, camera=camera)
        if errs := validate_evidence(ev):
            raise ValueError(f"{end}. karedeki kanıt geçersiz: " + "; ".join(errs))
        yield end, ev


class Log:
    """Raporlar arasındaki yeni bilgiler. Hangi nesnenin bildirildiğini hatırlar."""

    def __init__(self):
        self.tracks: dict[str, dict] = {}       # şu an raporda olan izler
        self.announced: set[str] = set()        # daha önce "yeni" diye bildirilenler
        self.moves: set[tuple[str, str]] = set()
        self.unsure: dict[str, bool] = {}       # sınıf -> sayısı BELİRSİZ mi
        self.said: set[str] = set()             # bildirilen sahne ve olay bilgisi

    def update(self, ev: dict, rep: dict) -> list[dict]:
        """[{"tür": yeni | düzeltme | hareket | bilgi, "metin": ...}]"""
        out = []

        def add(kind, text):
            out.append({"tür": kind, "metin": text})

        now = {t["track_id"]: t for t in ev.get("tracks", [])}
        tr = {t["class"]: t["class_tr"] for t in [*self.tracks.values(), *now.values()]}
        for k, t in self.tracks.items():
            if k not in now:
                add("düzeltme", f"{tr_capitalize(t['class_tr'])} (iz {k}) artık sayılmıyor: izin ortalama güveni sınırın altına indi.")
            elif now[k]["class"] != t["class"]:
                add("düzeltme", f"İz {k} {t['class_tr']} değil, {now[k]['class_tr']} olarak düzeltildi.")
        for k in sorted(self.announced & set(now) - set(self.tracks)):
            add("düzeltme", f"{tr_capitalize(now[k]['class_tr'])} (iz {k}) yeniden sayılıyor.")

        before, after = (Counter(t["class"] for t in d.values()) for d in (self.tracks, now))
        reasons = {c["class"]: c.get("reason") for c in rep["claims"]
                   if c["kind"] == "count" and "class" in c and "count" in (c.get("value") or {})}
        for cls in sorted(tr):
            name, n, reason = tr_capitalize(tr[cls]), after[cls], reasons.get(cls) if after[cls] else None
            fresh = [t for k, t in now.items() if t["class"] == cls and k not in self.announced]
            total = (f"{before[cls]} → {n}" if before[cls] not in (0, n) else str(n)) + (f", BELİRSİZ ({reason})" if reason else "")
            if fresh:
                add("yeni", f"{name}: {len(fresh)} yeni nesne ({', '.join(t['track_id'] for t in fresh)}), "
                            f"{_regions_text(Counter(t['start_region'] for t in fresh))}. Toplam {total}.")
            elif n != before[cls]:
                add("düzeltme", f"{name} sayısı {before[cls]} → {n}" + (f", BELİRSİZ ({reason})." if reason else "."))
            elif n and bool(reason) != self.unsure.get(cls, False):
                add("düzeltme", f"{name} sayısı ({n}) " + (f"BELİRSİZ oldu: {reason}." if reason else "kesinleşti."))
            self.unsure[cls] = bool(reason)

        for c in rep["claims"]:
            if c["kind"] == "motion" and "to" in c["value"]:
                move = (c["refs"]["track_ids"][0], c["value"]["to"])
                if move not in self.moves:
                    self.moves.add(move)
                    add("hareket", c["text_tr"])
        for kind, prefix in (("scene", "Sahne: "), ("event", "")):
            text = " ".join(c["text_tr"] for c in rep["claims"] if c["kind"] == kind and c["status"] == "BELİRLİ")
            if text and text not in self.said:
                self.said.add(text)
                add("bilgi", prefix + text)
        self.announced |= set(now)
        self.tracks = now
        return out


def markdown(source_id: str, steps: list[dict]) -> str:
    lines = [f"# Güncelleme günlüğü: {source_id}", ""]
    for s in steps:
        lines += [f"## {_num(s['baslangic_s'])}–{_num(s['bitis_s'])} sn", ""]
        lines += [f"- {'**Düzeltme.** ' if c['tür'] == 'düzeltme' else ''}{c['metin']}" for c in s["degisiklikler"]] or \
                 ["Yeni bilgi yok."]
        lines.append("")
    return "\n".join(lines)


def run(snaps, fps: float, report_cfg: dict, out: Path) -> list[dict]:
    """Ara kanıtlardan raporları ve günlüğü yazar. Dosyalar her adımda yenilenir; yarıda kesilse de okunabilir."""
    (out / "ara").mkdir(parents=True, exist_ok=True)
    log, steps, start = Log(), [], 0.0
    for end, ev in snaps:
        rep = build_report(ev, report_cfg)
        steps.append({"baslangic_s": round(start, 2), "bitis_s": round(end / fps, 2), "kare": end,
                      "degisiklikler": log.update(ev, rep)})
        start = end / fps
        for path, obj in ((out / "ara" / f"{end / fps:07.2f}.json", ev), (out / "guncel_rapor.json", rep),
                          (out / "gunluk.json", steps)):
            path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "guncel_rapor.md").write_text(rep["text_tr"], encoding="utf-8")
        (out / "gunluk.md").write_text(markdown(ev["source"]["id"], steps), encoding="utf-8")
    return steps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Video ilerledikçe güncellenen rapor.")
    ap.add_argument("--video", required=True, help="video dosyası veya kare klasörü")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--every", type=float, default=2.0, help="kaç saniyede bir güncellensin")
    ap.add_argument("--base", type=Path, help="betimleme ve olay kanıtı; yalnızca son rapora eklenir")
    ap.add_argument("--dataset", default="other")
    ap.add_argument("--config", default="configs/tracking.yaml")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.every <= 0:
        ap.error("--every sıfırdan büyük olmalı")
    if (a.out / "gunluk.md").exists():
        ap.error(f"{a.out} içinde günlük var; yeni bir --out seçin")

    from src.detection.centernet import load_detector
    from src.tracking.camera import camera_path
    from src.tracking.track import run_tracker, source_info
    base = json.loads(a.base.read_text(encoding="utf-8")) if a.base else None
    if base and base["source"]["id"] != Path(a.video).name:
        ap.error(f"--base başka bir videoya ait: {base['source']['id']}")
    cfg = load_config(a.config)
    det_cfg = load_config(cfg["detection"])
    det_cfg["infer"]["weights"] = a.weights
    info = source_info(a.video, cfg["fps_default"])
    obs = run_tracker(load_detector(a.weights), a.video, cfg, info["fps"], len(det_cfg["classes"]))
    steps = run(snapshots(obs, info, cfg, det_cfg, a.every, source_id=Path(a.video).name, dataset=a.dataset,
                          path=a.video, config_path=a.config, base=base, camera=camera_path(a.video)),
                info["fps"], load_config(ROOT / "configs/report.yaml"), a.out)
    print((a.out / "gunluk.md").read_text(encoding="utf-8"))
    print(f"{len(steps)} güncelleme -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
