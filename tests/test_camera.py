from pathlib import Path

import numpy as np
import pytest

from src.common.config import load_config
from src.detection.visdrone import class_maps
from src.evidence.schema import validate_evidence
from src.report.r1 import build_report
from src.report.r2 import check
from src.report.lexicon import load_lexicon
from src.tracking import camera
from src.tracking.track import Obs, build_evidence

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]
DET, REP = load_config(ROOT / "configs/detection.yaml"), load_config(ROOT / "configs/report.yaml")
TRK = {**load_config(ROOT / "configs/tracking.yaml"), "min_track_frames": 1, "count_score_threshold": 0.0}
CAR = class_maps(DET["classes"])[1].index("car")
W, H, FPS, N = 320, 240, 10.0, 24


def world():
    """Dokulu zemin; kamera bunun üzerinde kayar ve yakınlaşır."""
    g = np.random.default_rng(0).integers(0, 255, (60, 80), np.uint8)
    return cv2.GaussianBlur(cv2.resize(g, (640, 480), interpolation=cv2.INTER_CUBIC), (0, 0), 1)


def shot(f):
    z = 1 + .01 * f
    return np.array([[z, 0, -(40 + 4 * f)], [0, z, -(60 + 1 * f)], [0, 0, 1.0]])   # zemin -> kare


def place(f, x, y, size=30):
    p, q = (shot(f) @ np.array([x, y, 1.0]))[:2], (shot(f) @ np.array([x + size, y + size, 1.0]))[:2]
    return (*p, *q)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    d = tmp_path_factory.mktemp("kareler")
    base = world()
    for f in range(N):
        g = base.copy()
        cv2.rectangle(g, (100 + 5 * f, 120), (130 + 5 * f, 150), 255, -1)           # giden araç
        cv2.rectangle(g, (255, 180), (285, 210), 0, -1)                             # duran araç
        cv2.imwrite(str(d / f"{f:04d}.png"), cv2.warpPerspective(g, shot(f), (W, H)))
    return d


def observations():
    obs = [Obs(f, 1, CAR, .9, place(f, 100 + 5 * f, 120)) for f in range(N)]
    obs += [Obs(f, 2, CAR, .9, place(f, 255, 180)) for f in range(N)]
    return obs + [Obs(f, 3, CAR, .9, place(f, 160, 100)) for f in range(4)]           # yalnızca 0,3 sn görünür


def evidence(path):
    return build_evidence(observations(), {"width": W, "height": H, "fps": FPS, "n_frames": N}, TRK, DET,
                          source_id="v", dataset="other", path="v", config_path="c", camera=path)


def test_camera_path_follows_the_ground(video):
    path = camera.camera_path(video)
    assert len(path) == N and np.allclose(path[0], np.eye(3))
    truth = shot(N - 1) @ np.linalg.inv(shot(0))
    for p in ([60, 60, 1], [250, 180, 1]):
        assert np.linalg.norm((path[-1] @ p - truth @ p)[:2]) < 3


def test_still_and_moving_objects_are_separated(video):
    ev = evidence(camera.camera_path(video))
    assert validate_evidence(ev) == []
    moving, still, brief = ev["tracks"]
    assert moving["moved"] is True and moving["net_shift"] > 2
    assert still["moved"] is False and still["net_shift"] < .3
    assert still["start_region"] != still["end_region"]            # görüntüde bölge değiştirdi, yerde değil
    assert "moved" not in brief                                    # kısa görünene "duruyor" denmez

    rep = build_report(ev, REP)
    motions = [c for c in rep["claims"] if c["kind"] == "motion"]
    assert {t for c in motions if "to" in c["value"] for t in c["refs"]["track_ids"]} <= {"t1"}
    kept = next(c for c in motions if "stationary" in c["value"])
    assert kept["refs"]["track_ids"] == ["t2"] and "yerinde kaldı" in kept["text_tr"]
    assert "kamera hareketi hesaba katılarak" in rep["text_tr"]


def test_without_camera_the_old_behaviour_is_kept():
    ev = evidence(None)
    assert not any("moved" in t or "net_shift" in t for t in ev["tracks"])
    rep = build_report(ev, REP)
    assert any(c["refs"]["track_ids"] == ["t2"] for c in rep["claims"] if c["kind"] == "motion")
    assert "kameranın hareketinden de kaynaklanabilir" in rep["text_tr"]


def test_scene_cut_is_not_measured(video, tmp_path):
    for f in range(3):
        cv2.imwrite(str(tmp_path / f"{f}.png"), cv2.imread(str(video / f"{f:04d}.png")))
    cv2.imwrite(str(tmp_path / "3.png"), np.random.default_rng(1).integers(0, 255, (H, W, 3), np.uint8))
    assert camera.camera_path(tmp_path) is None
    flat = tmp_path / "duz"
    flat.mkdir()
    for f in range(2):
        cv2.imwrite(str(flat / f"{f}.png"), np.full((H, W, 3), 90, np.uint8))
    assert camera.camera_path(flat) is None


def test_cut_box_at_the_edge_does_not_look_like_motion():
    path = [np.eye(3)] * 3
    boxes = [(0, (50, 50, 90, 70)), (1, (50, 50, 90, 70)), (2, (0, 50, 20, 70))]
    assert camera.net_shift(boxes, path, 320, 240)[0] == 0


def test_summary_may_use_the_still_count_only_as_such(video):
    claims = build_report(evidence(camera.camera_path(video)), REP)["claims"]
    c = next(c for c in claims if "stationary" in (c.get("value") or {}))
    lex = load_lexicon(str(ROOT / "configs/classes_tr.yaml"))
    ok, _ = check(f"1 otomobil yerinde kaldı. [{c['claim_id']}]", claims, lex, REP["r2"])
    _, bad = check(f"Videoda 1 otomobil var. [{c['claim_id']}]", claims, lex, REP["r2"])
    assert ok and bad
