import json
import shutil

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning import hyper_search, layer4_trial
from src.captioning.dataset import ROOT
from src.captioning.train import stage_config
from src.common.config import load_config
from tests.test_resnet50 import experiment  # noqa: F401  (küçük deney düzeneği)


def test_rates_are_valid_and_start_with_current_settings():
    cfg = load_config(ROOT / "configs/baseline_resnet50.yaml")
    first = next(iter(layer4_trial.RATES.values()))
    assert first == {k: cfg["fine_tune"][k] for k in first}
    for rates in layer4_trial.RATES.values():
        cfg["fine_tune"].update(rates)
        assert stage_config(cfg, "finetune")["train"]["learning_rate"] == rates["decoder_learning_rate"]


def test_layer4_is_kept_only_when_gain_exceeds_seed_spread():
    frozen = [2.77, 2.78, 2.77]
    good = layer4_trial.decide(frozen, {"a": [2.70, 2.71, 2.70], "b": [2.76, 2.76, 2.76]})
    assert (good["best_rate"], good["selected"]) == ("a", "layer4")
    assert layer4_trial.decide(frozen, {"a": [2.765, 2.775, 2.765]})["selected"] == "frozen"  # fark oynamadan küçük
    assert layer4_trial.decide(frozen, {"a": [2.90, 2.90, 2.90]})["selected"] == "frozen"


def test_trial_starts_from_search_result_and_resumes(experiment, monkeypatch):  # noqa: F811
    root, data, tok, configs = experiment
    base = {**hyper_search.BASELINE, "num_layers": 1, "d_model": 16, "batch_size": 2}
    for name, value in {"CONFIGS": configs, "TOP": 1, "EPOCHS": 1, "CONFIRM_SEEDS": (43, 44), "BASELINE": base,
                        "SPACE": {**{k: [v] for k, v in base.items()}, "learning_rate": [0.0003, 0.001]}}.items():
        monkeypatch.setattr(hyper_search, name, value)
    monkeypatch.setattr(layer4_trial, "CONFIRM_SEEDS", (43, 44))
    monkeypatch.setattr(layer4_trial, "RATES", dict(list(layer4_trial.RATES.items())[:2]))
    search, work, out = root / "arama", root / "is", root / "cikti"
    assert hyper_search.main(["--data", str(data), "--tokenizer-dir", str(tok), "--feature-cache", str(root / "cache"),
                              "--work", str(root / "w"), "--out", str(search), "--trials", "2"]) == 0
    args = ["--data", str(data), "--search", str(search), "--work", str(work), "--out", str(out)]
    assert layer4_trial.main(args) == 0
    result = json.loads((out / "layer4.json").read_text(encoding="utf-8"))
    found = json.loads((search / "arama.json").read_text(encoding="utf-8"))
    encoder = found["encoder_decision"]["selected"]
    assert result["encoder"] == encoder and result["number"] == found["selected_settings"][encoder]
    assert result["frozen"] == found["confirmed"][encoder][str(result["number"])]
    chosen = sorted(p.name for p in (out / "secilen").iterdir())
    assert chosen == [f"{encoder}_{result['decision']['best_rate']}_tohum{s}" for s in (43, 44)]
    summary = json.loads((out / "secilen" / chosen[0] / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "finetune" and not (out / "secilen" / chosen[0] / "last.pt").exists()
    before = (out / "layer4.md").read_text(encoding="utf-8")
    # Colab oturumu kapandı: yerel ağırlıklar ve seçilenlerden biri yok. Karar değişmeden tamamlanır.
    shutil.rmtree(work)
    shutil.rmtree(out / "secilen" / chosen[0])
    assert layer4_trial.main(args) == 0
    assert (out / "layer4.md").read_text(encoding="utf-8") == before
    assert [p.name for p in work.iterdir() if p.is_dir()] == [chosen[0]]
    # Başlangıç ağırlığı değişirse eski kayıt sessizce kullanılmaz.
    record = next((out / "denemeler").iterdir())
    saved = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps({**saved, "source_checkpoint_sha256": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="başlangıç ağırlığı"):
        layer4_trial.main(args)
