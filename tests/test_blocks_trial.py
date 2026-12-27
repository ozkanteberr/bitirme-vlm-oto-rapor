import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning import blocks_trial, layer4_trial
from src.captioning.baseline import CaptionModel
from src.captioning.train import main as train_main, make_optimizer, stage_config
from tests.test_resnet50 import experiment, tiny  # noqa: F401  (küçük deney düzeneği)


@pytest.mark.parametrize("blocks, opened", [([], set()), (["layer4"], {"7"}), (["layer3", "layer4"], {"6", "7"})])
def test_only_requested_blocks_change(blocks, opened):
    cfg = tiny()
    cfg["fine_tune"]["trainable_blocks"] = blocks
    cfg = stage_config(cfg, "finetune")
    model = CaptionModel(10, cfg).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = make_optimizer(model, cfg)
    assert [g["name"] for g in optimizer.param_groups] == ["decoder"] + (["encoder_" + "_".join(blocks)] if blocks else [])
    frames, valid = torch.rand(2, 1, 3, 32, 32), torch.ones((2, 1), dtype=torch.bool)
    model(frames, valid, torch.tensor([[1, 4, 5], [1, 6, 7]])).sum().backward()
    optimizer.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert {k.split(".")[1] for k in changed if k.startswith("encoder.")} == opened
    assert "output.weight" in changed  # metin bölümü üç durumda da eğitilir
    assert not any("running_" in k for k in changed)


def test_other_blocks_are_rejected():
    for blocks in (["layer3"], ["layer4", "layer3"], ["all"]):
        cfg = tiny()
        cfg["fine_tune"]["trainable_blocks"] = blocks
        with pytest.raises(ValueError, match="açılabilecek"):
            stage_config(cfg, "finetune")


def test_rules():
    base = {"sabit": [2.76, 2.76, 2.76], "layer4": [2.742, 2.739, 2.747]}
    good = blocks_trial.decide({**base, "layer3_layer4": [2.72, 2.72, 2.72]})
    assert good["selected"] == "layer3_layer4" and good["layer4_vs_sabit"]["better"]
    close = blocks_trial.decide({**base, "sabit": [2.745, 2.742, 2.750], "layer3_layer4": [2.740, 2.737, 2.745]})
    assert close["selected"] == "layer4" and not close["layer4_vs_sabit"]["better"]  # farklar oynamadan küçük
    assert close["layer4_vs_sabit"]["gain_per_seed"] == pytest.approx([0.003] * 3)


def test_trial_uses_layer4_result_and_resumes(experiment, monkeypatch):  # noqa: F811
    root, data, tok, configs = experiment
    monkeypatch.setattr(layer4_trial, "CONFIRM_SEEDS", (43, 44))
    monkeypatch.setattr(blocks_trial, "CONFIRM_SEEDS", (43, 44))
    search, previous, work, out = root / "arama", root / "layer4", root / "is", root / "cikti"
    frozen = []
    for seed in (43, 44):
        folder = search / "secilen" / f"resnet50_ayar09_tohum{seed}"
        assert train_main(["--train-manifest", str(data / "train.jsonl"), "--val-manifest", str(data / "validation.jsonl"),
                           "--tokenizer-dir", str(tok), "--config", str(configs["resnet50"]), "--seed", str(seed),
                           "--feature-cache", str(root / "cache"), "--out", str(folder)]) == 0
        frozen.append(json.loads((folder / "training_summary.json").read_text())["best_validation_loss"])
    shutil.copy(configs["resnet50"], search / "secilen_resnet50.yaml")
    (search / "arama.json").write_text(json.dumps({
        "encoder_decision": {"selected": "resnet50"}, "selected_settings": {"resnet50": 9},
        "confirmed": {"resnet50": {"9": frozen}}}), encoding="utf-8")
    previous.mkdir()
    # Yüksek layer4 kaybı, layer3 + layer4'ün seçildiği ve ağırlıkların kopyalandığı yolu da çalıştırır.
    earlier = {"encoder": "resnet50", "number": 9, "seeds": [43, 44], "frozen": frozen, "rates": layer4_trial.RATES,
               "tuned": {"bugunku": [99.0, 99.0]}, "best_epochs": {"bugunku": [1, 1]},
               "decision": {"selected": "layer4", "best_rate": "bugunku"}}
    (previous / "layer4.json").write_text(json.dumps(earlier), encoding="utf-8")
    args = ["--data", str(data), "--search", str(search), "--layer4", str(previous), "--work", str(work), "--out", str(out)]
    assert blocks_trial.main(args) == 0
    result = json.loads((out / "bolumler.json").read_text(encoding="utf-8"))
    assert result["losses"]["ilk_asama"] == frozen and result["decision"]["selected"] == "layer3_layer4"
    start = torch.load(search / "secilen/resnet50_ayar09_tohum43/best.pt", weights_only=True)["model"]
    changed = {}
    for blocks in blocks_trial.BLOCKS:
        end = torch.load(work / f"resnet50_{blocks}_tohum43/best.pt", weights_only=True)["model"]
        changed[blocks] = {k.split(".")[1] for k in end if k.startswith("encoder.") and not torch.equal(end[k], start[k])}
        assert not torch.equal(end["output.weight"], start["output.weight"])
    assert changed == {"sabit": set(), "layer3_layer4": {"6", "7"}}
    chosen = sorted(p.name for p in (out / "secilen").iterdir())
    assert chosen == ["resnet50_layer3_layer4_tohum43", "resnet50_layer3_layer4_tohum44"]
    assert len(list((out / blocks_trial.FIXED_WEIGHTS).glob("resnet50_sabit_tohum4[34]/best.pt"))) == 2
    before = (out / "bolumler.md").read_text(encoding="utf-8")
    shutil.rmtree(work)  # Colab oturumu kapandı; bitenler yeniden eğitilmez
    assert blocks_trial.main(args) == 0
    assert not work.exists() and (out / "bolumler.md").read_text(encoding="utf-8") == before
    for change, message in (({"number": 3}, "bu aramaya ait değil"),
                            ({"decision": {"selected": "frozen", "best_rate": "bugunku"}}, "seçilmemiş")):
        (previous / "layer4.json").write_text(json.dumps({**earlier, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            blocks_trial.main(args)
