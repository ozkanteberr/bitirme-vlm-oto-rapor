import copy
import sys
from types import SimpleNamespace

import pytest

from src.captioning.dataset import ROOT
from src.common.config import load_config
from src.eval.captions import UnicodeTokenizer, align, score_captions
from src.eval.structured import counts_mae, detection_metrics, tracking_metrics


def test_alignment_is_by_id_and_covers_all_references():
    pred = {"b": {"text_tr": "ikinci"}, "a": {"text_tr": "birinci"}}
    refs = {"a": {"refs_tr": ["bir", "birinci"]}, "b": {"refs_tr": ["ikinci"]}}
    ids, hypotheses, groups, coverage = align(pred, refs, ["a", "b"])
    assert ids == ["a", "b"] and hypotheses == ["birinci", "ikinci"]
    assert groups == [["bir", "birinci"], ["ikinci"]] and coverage["complete"]
    with pytest.raises(ValueError, match="Eksik eşleşme"):
        align({"a": pred["a"]}, refs, ["a", "b"])
    assert align({"a": pred["a"]}, refs, ["a", "b"], allow_partial=True)[3]["fraction"] == 0.5
    refs["a"]["refs_tr"] = [None]
    with pytest.raises(ValueError, match="referans"):
        align(pred, refs, ["a", "b"])


def test_turkish_multi_reference_metrics_do_not_drop_diacritics():
    assert UnicodeTokenizer().tokenize("İHA IŞIK çığ öğle şerit") == ["iha", "ışık", "çığ", "öğle", "şerit"]
    cfg = load_config(ROOT / "configs/evaluation.yaml")
    cfg["metrics"] = ["bleu", "chrf", "rouge_l", "cider"]
    hyp = ["İki küçük araç sağ şeritte duruyor.", "Üç büyük bina merkezde yer alıyor."]
    refs = [["Farklı bir referans.", hyp[0]], [hyp[1]]]
    result = score_captions(hyp, refs, cfg)
    assert result["scores"]["BLEU-4"] == pytest.approx(100)
    assert result["scores"]["chrF"] == pytest.approx(100)
    assert result["scores"]["ROUGE-L"] == pytest.approx(1)
    assert result["scores"]["CIDEr"] > 0
    bad = score_captions(["Çığ ışık öğle", "Sağ şerit boş"], refs, cfg)
    assert bad["scores"]["ROUGE-L"] < result["scores"]["ROUGE-L"]


def test_bertscore_receives_turkish_model_and_all_references(monkeypatch):
    torch = pytest.importorskip("torch")
    def fake(hyp, refs, **kwargs):
        assert refs == [["bir", "iki"], ["üç"]]
        assert kwargs["model_type"] == "dbmdz/bert-base-turkish-cased"
        assert kwargs["return_hash"]
        return (torch.tensor([0.5, 0.7]),) * 3, "test-hash"
    monkeypatch.setitem(sys.modules, "bert_score", SimpleNamespace(score=fake))
    cfg = load_config(ROOT / "configs/evaluation.yaml")
    cfg["metrics"] = ["bertscore"]
    result = score_captions(["a", "b"], [["bir", "iki"], ["üç"]], cfg)
    assert result["scores"]["BERTScore-F1"] == pytest.approx(0.6)
    assert result["signatures"]["BERTScore"] == "test-hash"


def test_counting_mae_includes_false_positive_class_and_missing_samples():
    pred = [{"id": "a", "counts": {"car": 4, "bus": 2}}]
    refs = [{"id": "a", "counts": {"car": 2}}]
    result = counts_mae(pred, refs, ["car", "bus"])
    assert result["MAE"] == 2 and result["total_count_MAE"] == 4
    with pytest.raises(ValueError):
        counts_mae([], refs, ["car", "bus"])


def test_mot_metrics_id_switch_and_class_gate():
    refs = [{"sequence": "s", "frame": frame, "objects": [{"id": 1, "class": "car", "bbox": [0, 0, 10, 10]}]}
            for frame in range(3)]
    perfect = tracking_metrics(refs, refs, 0.5)
    assert perfect["overall"]["idf1"] == perfect["overall"]["mota"] == 1
    switched = copy.deepcopy(refs)
    switched[-1]["objects"][0]["id"] = 2
    result = tracking_metrics(switched, refs, 0.5)
    assert result["overall"]["num_switches"] == 1
    assert result["overall"]["idf1"] < 1 and result["overall"]["mota"] < 1
    wrong = copy.deepcopy(refs)
    for row in wrong:
        row["objects"][0]["class"] = "bus"
    assert tracking_metrics(wrong, refs, 0.5)["overall"]["idf1"] == 0


def test_coco_perfect_and_empty_predictions():
    gt = {"images": [{"id": 1, "width": 32, "height": 32}], "categories": [{"id": 1, "name": "car"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10],
                           "area": 100, "iscrowd": 0}]}
    pred = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 1}]
    assert detection_metrics(gt, pred)["mAP_50_95"] == pytest.approx(1)
    assert detection_metrics(gt, [])["mAP_50_95"] == 0
