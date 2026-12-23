import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.common.config import load_config
from src.detection.visdrone import class_maps
from src.report import stream
from src.report.r1 import build_report
from src.tracking.track import Obs, build_evidence

ROOT = Path(__file__).resolve().parents[1]
DET = load_config(ROOT / "configs/detection.yaml")
TRK = {**load_config(ROOT / "configs/tracking.yaml"), "min_track_frames": 5, "count_score_threshold": 0.4, "evidence_det_stride": 10}
REP = load_config(ROOT / "configs/report.yaml")
_, NAMES, _ = class_maps(DET["classes"])
CAR, VAN, PED = (NAMES.index(n) for n in ("car", "van", "pedestrian"))
INFO = {"width": 300, "height": 300, "fps": 10.0, "n_frames": 60}
ARGS = dict(source_id="v.mp4", dataset="other", path="v.mp4", config_path="c")


def track(tid, cls, frames, score=0.9, x=20, y=20):
    s = score if callable(score) else (lambda f: score)
    return [Obs(f, tid, cls, s(f), (x, y, x + 20, y + 20)) for f in frames]


def run(obs, every=2.0, base=None):
    log, out = stream.Log(), []
    for end, ev in stream.snapshots(obs, INFO, TRK, DET, every, base=base, **ARGS):
        out.append((end, ev, log.update(ev, build_report(ev, REP))))
    return out


def texts(step, kind=None):
    return [c["metin"] for c in step[2] if kind in (None, c["tür"])]


def test_checkpoints_cover_the_video_once():
    assert stream.checkpoints(60, 10, 2) == [20, 40, 60]
    assert stream.checkpoints(65, 10, 2) == [20, 40, 60, 65]
    assert stream.checkpoints(5, 10, 2) == [5]


def test_each_object_is_announced_once():
    obs = track(1, CAR, range(0, 60)) + track(2, CAR, range(25, 60), x=200) + track(3, PED, range(0, 12), y=200)
    steps = run(obs)
    new = [t for s in steps for t in texts(s, "yeni")]
    assert len(new) == 3 and "Toplam 1 → 2" in new[-1] and "sağ-üst" in new[-1]
    assert steps[2][2] == []                                   # son 2 saniyede yeni bilgi yok
    assert not any(texts(s, "düzeltme") for s in steps)


def test_names_do_not_change_between_reports():
    """Takipçi kimliği küçük olan nesne sayım sınırını daha geç geçse de önceki nesnenin adını almaz."""
    obs = track(1, CAR, range(17, 60)) + track(2, CAR, range(0, 60), x=200)
    first, second, _ = (s[1]["tracks"] for s in run(obs))
    assert [t["track_id"] for t in first] == ["t1"] and first[0]["start_region"] == "sağ-üst"
    assert {t["track_id"]: t["start_region"] for t in second} == {"t1": "sağ-üst", "t2": "sol-üst"}
    dets = [d for d in run(obs)[1][1]["detections"] if d["region"] == "sağ-üst"]
    assert {d["track_id"] for d in dets} == {"t1"}


def test_last_report_matches_the_ordinary_report():
    obs = track(2, CAR, range(0, 60), x=200) + track(5, PED, range(10, 60), y=200)
    last = run(obs)[-1][1]
    plain = build_evidence(obs, INFO, TRK, DET, **ARGS)
    assert last["tracks"] == plain["tracks"] and last["counts"] == plain["counts"] and last["source"] == plain["source"]


def test_partial_report_equals_report_of_a_cut_video():
    """Gerçek ByteTrack: ara sonuç, video o anda kesilseydi alınacak sonuçla aynı olmalı."""
    pytest.importorskip("ultralytics")
    from src.tracking.tune import Dets, run_offline
    rng, frames = random.Random(3), []
    for f in range(60):
        rows = [(10 + 3 * f, 50, .9, CAR), (250 - 3 * f, 60, .8, CAR), (100, 200 + f % 3, .55, PED), (rng.random() * 250, 100, .5, VAN)]
        rows = [r for r in rows if rng.random() > .15]          # kaçırılan kareler
        frames.append(Dets(np.array([[x, y, x + 30, y + 30] for x, y, *_ in rows], np.float32).reshape(-1, 4),
                           np.array([r[2] for r in rows], np.float32), np.array([r[3] for r in rows], np.float32)))
    params = {**load_config(ROOT / TRK["tracker"]), "conf": .05}
    whole = run_offline(frames, params, 10.0, len(NAMES))
    for end in (20, 40):
        cut = run_offline(frames[:end], params, 10.0, len(NAMES))
        remap = {}                                             # kimlik sayacı süreç boyunca artar; sırayla eşlenir
        a, b = ([(o.frame, m.setdefault(o.track_id, len(m)), o.cls, o.bbox) for o in part]
                for part, m in ((cut, remap), ([o for o in whole if o.frame < end], {})))
        assert a and a == b


def test_caption_and_event_appear_only_at_the_end():
    base = {"schema_version": "0.1", "source": {"id": "v.mp4", "dataset": "other", "media_type": "video", **INFO, "duration_s": 6.0},
            "modules": [{"name": "captioning", "model": "m"}, {"name": "events", "model": "m"}],
            "caption": {"text_tr": "Bir yolda yangın var.", "prompt_id": "p"},
            "event": {"label": "Fire", "label_tr": "yangın", "score": .9, "top_k": [{"label": "Fire", "score": .9}]}}
    before = json.dumps(base)
    steps = run(track(1, CAR, range(60)), base=base)
    assert all("caption" not in s[1] and "event" not in s[1] for s in steps[:-1])
    assert not any("angın" in t for s in steps[:-1] for t in texts(s))
    assert sum("angın" in t for t in texts(steps[-1], "bilgi")) == 2 and json.dumps(base) == before


def test_corrections_are_reported_not_hidden():
    fading = track(1, CAR, range(0, 60), score=lambda f: .9 if f < 20 else .1)
    steps = run(fading + track(2, PED, range(0, 60), y=200))
    assert "Otomobil: 1 yeni nesne (t1)" in " ".join(texts(steps[0]))
    later = texts(steps[1], "düzeltme") + texts(steps[2], "düzeltme")
    assert any("(iz t1) artık sayılmıyor" in t for t in later) and any("Otomobil sayısı 1 → 0" in t for t in later)

    changed = [Obs(f, 1, CAR if f < 20 else VAN, .9, (20, 20, 40, 40)) for f in range(60)]
    all_ = [t for s in run(changed) for t in texts(s)]
    assert any("İz t1 otomobil değil, kamyonet olarak düzeltildi." in t for t in all_)
    assert sum("yeni nesne" in t for t in all_) == 1           # sınıfı düzelen nesne yeni nesne değildir


def test_files_and_real_command(tmp_path, capsys):
    cv2, torch = pytest.importorskip("cv2"), pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from src.detection.centernet import CenterNet
    video, weights, out = tmp_path / "v.mp4", tmp_path / "centernet.pt", tmp_path / "o"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for _ in range(9):
        w.write(np.zeros((96, 160, 3), np.uint8))
    w.release()
    torch.save({"model": CenterNet(len(NAMES)).state_dict(), "names": NAMES}, weights)
    argv = ["--video", str(video), "--weights", str(weights), "--every", "0.5", "--out", str(out), "--config", str(ROOT / "configs/tracking.yaml")]
    assert stream.main(argv) == 0
    assert sorted(p.name for p in (out / "ara").iterdir()) == ["0000.50.json", "0000.90.json"]
    assert len(json.loads((out / "gunluk.json").read_text(encoding="utf-8"))) == 2 and (out / "guncel_rapor.md").exists()
    with pytest.raises(SystemExit):                            # önceki günlük ezilmez
        stream.main(argv)
