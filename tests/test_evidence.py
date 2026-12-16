import copy
import json
from pathlib import Path

import pytest

from src.evidence.schema import bbox_to_region, validate_evidence

EX = Path(__file__).resolve().parents[1] / "schemas" / "examples"


def load(name):
    return json.loads((EX / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["evidence_image.json", "evidence_video.json", "evidence_belirsiz.json"])
def test_examples_valid(name):
    assert validate_evidence(load(name)) == []


def test_regions():
    assert bbox_to_region([0, 0, 10, 10], 300, 300) == "sol-üst"
    assert bbox_to_region([140, 140, 160, 160], 300, 300) == "merkez"
    assert bbox_to_region([290, 290, 300, 300], 300, 300) == "sağ-alt"


def test_missing_required():
    ev = load("evidence_image.json")
    del ev["source"]["width"]
    assert validate_evidence(ev)


def test_bad_region():
    ev = load("evidence_image.json")
    ev["detections"][0]["region"] = "sağ-alt"
    assert any("region" in e for e in validate_evidence(ev))


def test_count_mismatch_with_tracks():
    ev = load("evidence_video.json")
    ev["counts"][0]["count"] = 5
    ev["counts"][0]["by_region"] = {"merkez": 5}
    assert any("iz var" in e for e in validate_evidence(ev))


def test_tracks_not_allowed_on_image():
    ev = load("evidence_image.json")
    ev["tracks"] = copy.deepcopy(load("evidence_video.json")["tracks"])
    ev["modules"].append({"name": "tracking", "model": "bytetrack"})
    assert any("yalnızca video" in e for e in validate_evidence(ev))


def test_video_requires_fps():
    ev = load("evidence_video.json")
    del ev["source"]["fps"]
    assert validate_evidence(ev)
