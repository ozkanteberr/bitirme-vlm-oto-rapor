from pathlib import Path

import numpy as np

from src.common.config import load_config
from src.detection.visdrone import Box, class_maps
from src.evidence.schema import validate_evidence
from src.tracking.evaluate import gt_counts, ioa, iou_matrix
from src.tracking.track import Obs, build_evidence, build_tracks

ROOT = Path(__file__).resolve().parents[1]
DET = load_config(ROOT / "configs" / "detection.yaml")
TRK = load_config(ROOT / "configs" / "tracking.yaml")
VIS2YOLO, NAMES, NAMES_TR = class_maps(DET["classes"])
CAR, PED = NAMES.index("car"), NAMES.index("pedestrian")
INFO = {"width": 300, "height": 300, "fps": 30.0, "n_frames": 60}


def synthetic_obs():
    obs = []
    for f in range(60):
        x = 10 + 4 * f   # araç soldan sağa geçer
        obs.append(Obs(f, 7, CAR, 0.9, (x, 140, x + 20, 160)))
        obs.append(Obs(f, 9, PED, 0.8, (20, 250, 30, 270)))
    obs += [Obs(f, 11, CAR, 0.9, (200, 20, 220, 40)) for f in range(5)]   # kısa iz: sayılmaz
    obs += [Obs(f, 12, CAR, 0.2, (200, 200, 220, 220)) for f in range(40)]  # düşük güven: sayılmaz
    obs.append(Obs(3, None, CAR, 0.4, (0, 0, 5, 5)))                        # kimliksiz tespit
    return obs


def test_build_tracks_filters_and_regions():
    tracks, id_map = build_tracks(synthetic_obs(), NAMES, NAMES_TR, 300, 300, 30.0,
                                  min_frames=15, score_threshold=0.5)
    assert set(id_map) == {7, 9}
    car = next(t for t in tracks if t["class"] == "car")
    assert car["start_region"] == "sol" and car["end_region"] == "sağ"
    assert car["regions_visited"] == ["sol", "merkez", "sağ"]
    assert car["first_frame"] == 0 and car["last_frame"] == 59 and car["end_s"] == round(59 / 30, 3)


def test_tracking_evidence_valid():
    ev = build_evidence(synthetic_obs(), INFO, TRK, DET, source_id="seq", dataset="visdrone_mot",
                        path="p", config_path="configs/tracking.yaml")
    assert validate_evidence(ev) == []
    counts = {c["class"]: c["count"] for c in ev["counts"]}
    assert counts == {"car": 1, "pedestrian": 1}
    assert {d["frame"] for d in ev["detections"]} == {0, 30}
    assert ev["source"]["duration_s"] == 2.0


def test_iou_and_ioa():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])
    assert np.allclose(ioa(a, np.array([[0, 0, 5, 10]], float)), [0.5])


def test_gt_counts_unique_ids():
    gt = [Box(f, 1, 0, 0, 10, 10, 1, 4, 0, 0) for f in range(1, 4)] + \
         [Box(1, 2, 0, 0, 10, 10, 1, 4, 0, 0), Box(1, 3, 0, 0, 10, 10, 1, 1, 0, 0),
          Box(1, 4, 0, 0, 10, 10, 0, 4, 0, 0)]  # score 0: sayılmaz
    c = gt_counts(gt, VIS2YOLO)
    assert c[CAR] == 2 and c[PED] == 1


def test_split_tune_test_disjoint_and_deterministic():
    from src.tracking.tune import split_tune_test
    seqs = [f"s{i}" for i in range(6)]
    a, b = split_tune_test(seqs, 0.5)
    assert (a, b) == split_tune_test(list(reversed(seqs)), 0.5)
    assert len(a) == 3 and not set(a) & set(b) and sorted(a + b) == seqs


def test_edge_warnings_flags_grid_ends_only():
    from src.tracking.tune import edge_warnings
    space = {"a": [0.1, 0.2, 0.3], "b": [1, 5, 9], "fuse_score": [True, False]}
    w = edge_warnings({"a": 0.3, "b": 5, "fuse_score": True}, space)
    assert len(w) == 1 and "a=0.3" in w[0]


def test_offline_bytetrack_keeps_one_id_for_moving_box():
    from src.tracking.tune import Dets, run_offline
    frames = []
    for f in range(40):
        x = 10 + 2 * f
        conf = 0.15 if f % 5 == 0 else 0.9  # ara sıra düşük güven: ikinci eşleştirme yakalamalı
        frames.append(Dets(np.array([[x, 50, x + 30, 80]], np.float32), np.array([conf], np.float32),
                           np.array([CAR], np.float32)))
    params = dict(TRK["tune"]["default"], conf=0.1)
    obs = run_offline(frames, params, 30.0, len(NAMES))
    assert len({o.track_id for o in obs}) == 1
    assert len(obs) >= 35 and all(o.cls == CAR for o in obs)
