from types import SimpleNamespace

import numpy as np
import pytest

from src import pipeline
from src.common.config import load_config
from src.detection.infer import run_detector
from src.detection.satellite_eval import CONFIG, boxes, group, limits, match, reported, select, split_sources, summary, truth
from src.report.lexicon import load_lexicon

CFG = load_config(CONFIG)
NAMES = [c["name"] for c in CFG["classes"]]


class Fake:
    def __init__(self, obb=True, names=NAMES):
        b = SimpleNamespace(xyxy=np.array([[10., 10., 60., 40.]]), conf=np.array([.9]), cls=np.array([0.]))
        self.r = SimpleNamespace(orig_shape=(512, 512), names=dict(enumerate(names)), boxes=None if obb else b, obb=b if obb else None)

    def predict(self, *a, **k):
        return [self.r]


def test_oriented_boxes_become_plain_detections():
    dets, w, h = run_detector(Fake(), "x.png", CFG)
    assert (w, h) == (512, 512) and dets[0]["class"] == "plane" and dets[0]["class_tr"] == "uçak"
    assert dets[0]["bbox"] == [10, 10, 60, 40] and dets[0]["region"] == "sol-üst"


def test_wrong_weights_are_rejected():
    with pytest.raises(ValueError, match="uyuşmuyor"):
        run_detector(Fake(obb=False), "x.png", CFG)
    with pytest.raises(ValueError, match="uyuşmuyor"):
        run_detector(Fake(), "x.png", load_config("configs/detection.yaml"))
    with pytest.raises(ValueError, match="sırayla"):
        run_detector(Fake(names=NAMES[::-1]), "x.png", CFG)


def test_config_matches_report_names():
    rep = load_config("configs/report.yaml")
    lex = load_lexicon("configs/classes_tr.yaml")
    assert rep["detector_classes"][CFG["infer"]["model_name"]] == NAMES
    assert all(lex.object_tr(c["name"]) == c["name_tr"] for c in CFG["classes"])


def test_pipeline_uses_satellite_model_only_for_satellite_images(tmp_path):
    w = tmp_path / "best.pt"
    w.write_bytes(b"x")
    a = SimpleNamespace(dataset="vrsbench", weights=str(w), video=None, tracking_config="configs/tracking.yaml")
    img = tmp_path / "P1.png"
    args = pipeline.komut("tespit", a, img, None, tmp_path / "o.json")[1]
    assert any(x.endswith("detection_uydu.yaml") for x in args) and "--weights" not in args
    a.dataset = "other"
    args = pipeline.komut("tespit", a, img, None, tmp_path / "o.json")[1]
    assert any(x.endswith("detection.yaml") for x in args) and str(w) in args


def qa(q, a):
    return {"question": q, "answer": a}


def test_truth_uses_only_whole_image_counts():
    ann = {"qa_pairs": [qa("How many planes are visible in the image?", "Three"), qa("How many ships are visible along the pier?", "5"),
                        qa("Are there any bridges visible in the image?", "No"), qa("How many small vehicles are visible?", "Multiple"),
                        qa("How many tennis courts can be seen?", "2"), qa("How many tennis-courts are there in the image?", "3"),
                        qa("Are there any harbors?", "Yes"), qa("How many baseball fields are present in the image?", "1.")]}
    assert truth(ann) == {"plane": 3, "bridge": 0, "baseball diamond": 1}


def test_groups_and_split_keep_sources_together():
    assert [group(x) for x in ("P2805_0001", "P2806_0001", "05871_0000")] == ["DOTA v1", "DOTA v2 eki", "DIOR"]
    ids = [f"P{s:04d}_{k:04d}" for s in range(20) for k in range(3)]
    s = split_sources(ids)
    assert all(len({s[i] for i in ids if i.startswith(p)}) == 1 for p in {i[:5] for i in ids})
    assert sum(v == "ayar" for v in s.values()) == 30


def test_boxes_are_clipped_and_vehicle_is_both_kinds():
    b = boxes({"objects": [{"obj_cls": "airplane", "obj_corner": [-.1, .2, .5, .2, .5, .4, -.1, .4]}, {"obj_cls": "windmill", "obj_corner": [0] * 8}]})
    assert list(b) == ["plane"] and b["plane"][0] == pytest.approx([0, .2, .5, .2])
    preds = {"a": [["small vehicle", .9, [0, 0, .1, .1]], ["large vehicle", .3, [.5, .5, .1, .1]]]}
    s = summary([("a", "vehicle", 1)], preds, {"a": {"vehicle": [[0, 0, .1, .1]]}}, .5, {"vehicle": (.5, "")}, {"vehicle": 2})
    assert s["tam_isabet"] == 1 and s["en_sik_sayi"] == 0 and s["kutu_bulma"] == 1 and s["kesin_dogru"] == 1


def test_selection_limits_and_reporting():
    box = [0, 0, .1, .1]
    pairs = [(f"i{k}", "plane", 1) for k in range(25)]
    good = {i: [["plane", .6, box]] for i, _, _ in pairs}
    bad = {i: [] for i, _, _ in pairs}
    assert select(pairs, {512: bad, 768: good, 1024: good})[:2] == (768, .6)
    lab = {i: {"plane": [box]} for i, _, _ in pairs}
    assert limits(pairs, good, lab, .55)["plane"][0] == .2
    none = [(i, c, 0) for i, c, _ in pairs]  # hiç uçak olmayan görüntülerde bulunan uçaklar yanlış sayılır
    assert limits(none, good, {i: {} for i, _, _ in none}, .55)["plane"][0] is None
    assert reported([.9, .6, .3], .5, .5) == 2 and reported([.9], .5, None) is None and reported([.55, .55], .5, .6) is None


def test_loose_box_around_rotated_object_still_matches():
    small, big, far = [.4, .4, .2, .2], [.3, .3, .4, .4], [.8, .8, .1, .1]
    assert match([small], [(.9, big), (.8, far)]) == [(.9, True), (.8, False)]
    assert match([small], [(.9, small), (.8, big)]) == [(.9, True), (.8, False)]  # bir nesne iki kez sayılmaz


def test_class_with_missing_objects_is_not_reported_as_certain():
    a, b = [0, 0, .1, .1], [.5, .5, .1, .1]
    pairs = [(f"i{k}", "ship", 2) for k in range(25)]
    preds = {i: [["ship", .9, a]] for i, _, _ in pairs}  # her görüntüde iki gemiden biri bulunuyor
    t, note = limits(pairs, preds, {i: {"ship": [a, b]} for i, _, _ in pairs}, .55)["ship"]
    assert t is None and "0/25" in note
