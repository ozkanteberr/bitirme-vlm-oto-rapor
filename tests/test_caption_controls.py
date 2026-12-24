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


def test_f1_difference_is_paired_and_reproducible():
    refs = [["Bir tenis kortu"], ["Bir köprü"], ["Bir liman"], ["Bir baraj"]] * 25
    good = cc.object_counts([r[0] for r in refs], refs)
    bad = cc.object_counts(["Bir tenis kortu"] * 100, refs)
    d = cc.f1_difference(good, bad, samples=2000)
    assert d["difference"] == pytest.approx(0.75) and d["ci95"][0] < 0.75 < d["ci95"][1] and d["ci95"][0] > 0.5
    assert d == cc.f1_difference(good, bad, samples=2000)
    same = cc.f1_difference(good, good, samples=200)
    assert same["difference"] == 0 and same["ci95"] == [0, 0]  # aynı çekiliş iki modele birlikte uygulanır
    with pytest.raises(ValueError):
        cc.f1_difference(good, bad[:-1])


def test_main_reports_training_copies(tmp_path):
    import json
    dump = lambda name, rows: (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    dump("refs.jsonl", [{"id": "a", "refs_tr": ["bir köprü"]}, {"id": "b", "refs_tr": ["bir liman"]}])
    dump("p.jsonl", [{"id": "a", "text_tr": "bir köprü"}, {"id": "b", "text_tr": "yeni cümle"}])
    dump("train.jsonl", [{"key": "1", "tr": "bir köprü"}])
    assert cc.main(["--references", str(tmp_path / "refs.jsonl"), "--run", f"M={tmp_path / 'p.jsonl'}", "--bootstrap", "10",
                    "--train-translations", str(tmp_path / "train.jsonl"), "--out", str(tmp_path / "o")]) == 0
    saved = json.loads((tmp_path / "o/denetimler.json").read_text(encoding="utf-8"))
    assert saved["training_copies"] == {"M": {"n": 2, "copied": 1, "distinct": 2},
                                         "Referans cümleleri": {"n": 2, "copied": 1, "distinct": 2}}


def test_first_references_counted_separately(tmp_path):
    import json
    dump = lambda name, rows: (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    dump("refs.jsonl", [{"id": "a", "refs_tr": ["bir köprü", "bir liman"]}, {"id": "b", "refs_tr": ["bir baraj", "bir liman"]}])
    dump("p.jsonl", [{"id": "a", "text_tr": "bir köprü"}, {"id": "b", "text_tr": "yeni cümle"}])
    dump("train.jsonl", [{"key": "1", "tr": "bir liman"}, {"key": "2", "tr": "bir baraj"}])
    assert cc.main(["--references", str(tmp_path / "refs.jsonl"), "--run", f"M={tmp_path / 'p.jsonl'}", "--bootstrap", "10",
                    "--train-translations", str(tmp_path / "train.jsonl"), "--out", str(tmp_path / "o")]) == 0
    copies = json.loads((tmp_path / "o/denetimler.json").read_text(encoding="utf-8"))["training_copies"]
    assert copies["Referans cümleleri"] == {"n": 4, "copied": 3, "distinct": 3}
    assert copies["Referans cümleleri (yalnızca ilk)"] == {"n": 2, "copied": 1, "distinct": 2}
