from pathlib import Path

import numpy as np

from src.common.config import load_config
from src.detection.infer import merge_into
from src.events.common import event_block, sample_frame_indices, softmax, video_class
from src.evidence.schema import validate_evidence

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "events.yaml")
CLASSES = sorted(CFG["classes"])


def test_classes_match_frozen_subset():
    subset = (ROOT / "data" / "subsets" / "capera_eval_200.txt").read_text(encoding="utf-8").split()
    assert {video_class(v) for v in subset} == set(CLASSES)
    assert len(CLASSES) == 25
    assert all(CFG["classes"][c]["tr"] and CFG["classes"][c]["en"] for c in CLASSES)


def test_video_class():
    assert video_class("TrafficCollision_012.mp4") == "TrafficCollision"
    assert video_class("NonEvent_3") == "NonEvent"


def test_index_keeps_train_and_test_apart(tmp_path):
    """ERA'da Train ve Test klasörlerinde aynı adlı farklı videolar var; karışmamalı."""
    from src.events.common import build_index, video_key
    from src.events.features import split_ids
    for split in ["Tra", "Test"]:  # gerçek zip'te train klasörünün adı "Tra"
        d = tmp_path / "Videos" / split / "Baseball"
        d.mkdir(parents=True)
        (d / "Baseball_001 .mp4").write_bytes(b"Train" if split == "Tra" else b"Test")
    (tmp_path / "Videos" / "Tra" / "Baseball" / "Baseball_009 .mp4").write_bytes(b"x")
    idx = build_index(tmp_path)
    assert idx[video_key("train", "Baseball_001.mp4")].read_bytes() == b"Train"
    assert idx[video_key("test", "Baseball_001.mp4")].read_bytes() == b"Test"
    paths = {"datasets": {"capera": {"captions_train": str(tmp_path / "yok.json"),
                                     "captions_test": str(tmp_path / "yok2.json")}}}
    assert split_ids(paths, "train", idx) == ["Baseball_001.mp4", "Baseball_009.mp4"]
    assert split_ids(paths, "test", idx) == ["Baseball_001.mp4"]


def test_sample_frame_indices():
    assert sample_frame_indices(120, 8) == [7, 22, 37, 52, 67, 82, 97, 112]
    assert sample_frame_indices(3, 8) == [0, 1, 2]
    assert sample_frame_indices(0, 8) == []


def test_event_block_valid_evidence():
    logits = np.zeros(25)
    logits[CLASSES.index("Fire")] = 5
    logits[CLASSES.index("Flood")] = 3
    ev_block = event_block(softmax(logits), CLASSES, CFG["classes"], top_k=3)
    assert ev_block["label"] == "Fire" and ev_block["label_tr"] == "yangın"
    assert [x["label"] for x in ev_block["top_k"]][:2] == ["Fire", "Flood"]
    ev = {"schema_version": "0.1",
          "source": {"id": "Fire_001.mp4", "dataset": "capera", "media_type": "video", "width": 640,
                     "height": 640, "fps": 24, "n_frames": 120, "duration_s": 5.0},
          "modules": []}
    merge_into(ev, {"name": "events", "model": "clip-vit-base-patch16-linear"}, event=ev_block)
    assert validate_evidence(ev) == []


def test_pool_frames_subsamples_evenly_and_pools():
    from src.events.common import pool_frames
    F = np.zeros((2, 16, 4), np.float32)
    F[:, :, 0] = 1.0
    F[:, 1::2, 1] = 1.0  # yalnızca 8'li örneklemin karelerinde (1, 3, ..., 15)
    m8 = pool_frames(F, 8, "mean")
    assert m8.shape == (2, 4) and np.allclose(m8[0], [2 ** -0.5, 2 ** -0.5, 0, 0])
    assert sample_frame_indices(16, 8) == list(range(1, 16, 2))
    assert pool_frames(F, 4, "mean_max").shape == (2, 8)
    assert np.allclose(np.linalg.norm(pool_frames(F, 16, "mean"), axis=-1), 1)
