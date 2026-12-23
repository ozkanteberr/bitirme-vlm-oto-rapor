"""Karıştırma ve ana nesne denetimleri."""
import pytest

from src.eval import caption_controls as cc


def test_derangement_moves_every_item():
    for n in (2, 5, 500):
        order = cc.derangement(n, 42)
        assert sorted(order) == list(range(n)) and all(i != j for i, j in enumerate(order))
    with pytest.raises(ValueError):
        cc.derangement(1, 42)


def test_concepts_handle_synonyms_and_near_misses():
    assert cc.concepts("Bir baseball sahası ve apron") == {"beyzbol sahası", "havalimanı"}
    assert cc.concepts("Karaya doğru uzanan arazi") == set()  # "araç", "ray" sanılmaz
    assert cc.concepts("Aracın yanında demiryolu") == {"taşıt", "tren istasyonu"}


def test_object_scores():
    s = cc.object_scores(["İki tenis kortu ve köprü"], [["Bir tenis kortu ve otopark"]])
    assert s == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_template_text_keeps_score_when_shuffled():
    cfg = {**cc.load_config(cc.ROOT / "configs/evaluation.yaml")}
    cfg["metrics"] = ["bleu"]
    refs = [[f"Kaynaktan alınan görüntü burada bir {w} alanını göstermektedir"] for w in ("tenis", "köprü", "baraj", "gemi")]
    result = cc.controls(["Kaynaktan alınan görüntü burada bir şehir alanını göstermektedir"] * 4, refs, cfg)
    assert result["real"]["BLEU-4"] == pytest.approx(result["shuffled"]["BLEU-4"]) and result["real"]["BLEU-4"] > 20
