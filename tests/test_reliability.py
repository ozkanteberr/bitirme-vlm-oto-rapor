import json
from pathlib import Path

from src.common.config import load_config
from src.detection import reliability as r

ROOT = Path(__file__).resolve().parents[1]


def test_each_object_is_matched_once_and_best_score_first():
    gt = {"annotations": [{"image_id": 0, "category_id": 1, "bbox": [0, 0, 10, 10]}]}
    preds = [{"image_id": 0, "category_id": 1, "bbox": [1, 0, 10, 10], "score": s} for s in (.5, .9)]
    preds += [{"image_id": 0, "category_id": 1, "bbox": [50, 50, 10, 10], "score": .8},
              {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": .7}]
    assert r.matches(gt, preds)[1] == [(.9, True), (.8, False), (.5, False), (.7, False)]


def test_limit_rule():
    good, bad = [(.62, True)] * 30, [(.42, False)] * 30
    assert r.choose(good + bad) == .45                          # %80'i sağlayan en küçük sınır
    assert r.choose(good) == .2 and r.choose(bad) is None and r.choose([]) is None
    assert r.choose([(.9, True)] * 19) is None                 # örnek sayısı yetersiz
    # Yüksek puanda güvenilirlik düşüyorsa düşük sınır seçilmez
    assert r.choose([(.3, True)] * 200 + [(.6, False)] * 25) is None


def test_config_covers_every_class_of_the_model():
    cfg = load_config(ROOT / "configs/report.yaml")
    for model, limits in cfg["detector_min_score"].items():
        assert set(limits) == set(cfg["detector_classes"][model])


def test_command(tmp_path, capsys):
    gt = {"images": [{"id": 0}], "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "bus"}],
          "annotations": [{"image_id": 0, "category_id": 1, "bbox": [20 * i, 0, 10, 10]} for i in range(25)]}
    preds = [{"image_id": 0, "category_id": 1, "bbox": a["bbox"], "score": .5} for a in gt["annotations"]]
    for name, obj in (("g", gt), ("p", preds)):
        (tmp_path / name).write_text(json.dumps(obj), encoding="utf-8")
    assert r.main(["--gt", str(tmp_path / "g"), "--pred", str(tmp_path / "p"), "--model", "m"]) == 0
    out = capsys.readouterr().out
    assert "car: 0.20" in out and "bus: null" in out
