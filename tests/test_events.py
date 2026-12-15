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
