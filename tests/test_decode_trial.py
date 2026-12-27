import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning import decode_trial
from src.captioning.dataset import digest
from src.captioning.train import main as train_main
from tests.test_resnet50 import experiment  # noqa: F401  (küçük deney düzeneği)


def runs(*correct):
    """Her aday sayısı için 200 görüntü; ilk `correct` tanesinde nesne doğru bulunur, kalanında atlanır."""
    return {n: np.array([(1, 0, 0) if i < c else (0, 0, 1) for i in range(200)]) for n, c in zip((1, 3, 5), correct)}


def test_rules():
    d = decode_trial.decide({"sabit": runs(100, 140, 160), "layer4": runs(100, 101, 102)}, 2000)
    assert d["beams"] == {"sabit": 5, "layer4": 1} and d["selected"] == "sabit"
    d = decode_trial.decide({"sabit": runs(100, 100, 60), "layer4": runs(150, 150, 150)}, 2000)
    assert d["beams"] == {"sabit": 1, "layer4": 1} and d["selected"] == "layer4"
    assert decode_trial.decide({"sabit": runs(100, 100, 100), "layer4": runs(101, 101, 101)}, 2000)["selected"] == "sabit"


def test_trial_generates_scores_and_resumes(experiment, monkeypatch):  # noqa: F811
    root, data, tok, configs = experiment
    monkeypatch.setattr(decode_trial, "CONFIRM_SEEDS", (43, 44))
    monkeypatch.setattr(decode_trial, "BEAMS", (1, 3))
    layer4, blocks, work, out = root / "layer4", root / "bolumler", root / "is", root / "cikti"
    losses = {"sabit": [], "layer4": []}
    for seed in (43, 44):
        first = layer4 / "secilen" / f"resnet50_bugunku_tohum{seed}"
        assert train_main(["--train-manifest", str(data / "train.jsonl"), "--val-manifest", str(data / "validation.jsonl"),
                           "--tokenizer-dir", str(tok), "--config", str(configs["resnet50"]), "--seed", str(seed),
                           "--feature-cache", str(root / "cache"), "--out", str(first)]) == 0
        shutil.copytree(first, blocks / "sabit_agirliklar" / f"resnet50_sabit_tohum{seed}")
        for model in losses:
            losses[model].append(json.loads((first / "training_summary.json").read_text())["best_validation_loss"])
    (blocks / "bolumler.json").write_text(json.dumps(
        {"encoder": "resnet50", "rate": "bugunku", "seeds": [43, 44], "losses": losses}), encoding="utf-8")
    args = ["--data", str(data), "--layer4", str(layer4), "--blocks", str(blocks), "--work", str(work), "--out", str(out)]
    assert decode_trial.main(args) == 0
    result = json.loads((out / "cumle.json").read_text(encoding="utf-8"))
    assert [(r["model"], r["beams"]) for r in result["rows"]] == [("sabit", 1), ("sabit", 3), ("layer4", 1), ("layer4", 3)]
    assert result["decision"]["selected"] == "sabit"  # iki model aynı ağırlık: fark yok
    assert result["n_images"] == 1 and len(list((out / "denemeler").iterdir())) == 8
    assert "refs_tr" not in (work / "goruntuler.jsonl").read_text(encoding="utf-8")
    before = (out / "cumle.md").read_text(encoding="utf-8")
    shutil.rmtree(work)  # oturum kapandı: biten denemeler yeniden üretilmez
    monkeypatch.setattr(decode_trial.infer_baseline, "main", lambda argv: pytest.fail("yeniden üretildi"))
    assert decode_trial.main(args) == 0
    assert (out / "cumle.md").read_text(encoding="utf-8") == before
    losses["sabit"][0] += 1
    (blocks / "bolumler.json").write_text(json.dumps(
        {"encoder": "resnet50", "rate": "bugunku", "seeds": [43, 44], "losses": losses}), encoding="utf-8")
    with pytest.raises(ValueError, match="uyuşmuyor"):
        decode_trial.main(args)


@pytest.mark.parametrize("error, accepted", [("ValueError", True), ("FileNotFoundError", False)])
def test_cut_answers_count_as_empty_but_real_errors_stop(tmp_path, monkeypatch, error, accepted):
    def infer(argv):
        folder = tmp_path / "is/ad"
        folder.mkdir(parents=True)
        (folder / "predictions.jsonl").write_text('{"id": "a", "text_tr": "bir köprü"}\n', encoding="utf-8")
        (folder / "summary.json").write_text(json.dumps({"failures": [{"id": "b", "error": error}]}))
        return 1

    monkeypatch.setattr(decode_trial.infer_baseline, "main", infer)
    a = type("A", (), {"out": tmp_path / "cikti", "work": tmp_path / "is"})
    call = lambda: decode_trial.generate(a, "ad", "m.jsonl", "v", ("best.pt", "s"), 3)
    if accepted:
        assert call() == {"a": "bir köprü", "b": ""}
    else:
        with pytest.raises(RuntimeError, match="işlenemedi"):
            call()
        assert not (tmp_path / "cikti").exists()


def test_empty_text_can_be_scored():
    cfg = decode_trial.load_config(decode_trial.ROOT / "configs/evaluation.yaml")
    cfg["metrics"] = ["bleu", "rouge_l", "cider", "chrf"]
    scores = decode_trial.score_captions(["bir köprü var", ""], [["bir köprü var"], ["bir liman var"]], cfg)["scores"]
    assert all(np.isfinite(v) for v in scores.values())
