import json

import pytest
import yaml
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning import encoder_trial
from src.captioning.baseline import CaptionModel, encoder_name
from src.captioning.dataset import ROOT
from src.captioning.prepare_baseline import corpus_hash
from src.captioning.tokenizer import SentencePieceTokenizer
from src.captioning.train import main as train_main, make_optimizer, stage_config, validate_warm_start
from src.common.config import load_config
from src.evidence.export_records import SYSTEM_MODEL


def tiny(name="baseline_resnet50"):
    cfg = load_config(ROOT / f"configs/{name}.yaml")
    cfg["model"].update(pretrained=False, d_model=16, nhead=2, num_layers=1, dim_feedforward=32, max_tokens=64,
                        max_frames=2)
    cfg["data"].update(image_size=32)
    cfg["tokenizer"].update(vocab_size=128)
    cfg["train"].update(epochs=2, batch_size=2, workers=0, device="cpu")
    cfg["fine_tune"].update(epochs=1)
    return cfg


@pytest.fixture
def experiment(tmp_path):
    """Küçük veri, parçalayıcı ve iki kodlayıcının ayar dosyaları."""
    torch.set_num_threads(1)
    data, tok, configs, corpora = tmp_path / "data", tmp_path / "tokenizer", {}, {}
    data.mkdir()
    tok.mkdir()
    for split, colors in (("train", ("red", "green", "white")), ("validation", ("blue",))):
        rows = []
        for color in colors:
            image = tmp_path / f"{color}.png"
            Image.new("RGB", (40, 32), color).save(image)
            rows.append({"id": image.name, "dataset": "vrsbench", "media_type": "image", "path": str(image),
                         "source_split": "train", "refs_tr": [f"Görüntüde {len(color)} araç görülüyor."]})
        corpora[split] = rows
        (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    settings = tiny()["tokenizer"]
    tokenizer = SentencePieceTokenizer.train([t for r in corpora["train"] for t in r["refs_tr"]], settings, {
        "train_corpus_sha256": corpus_hash(corpora["train"]),
        "validation_corpus_sha256": corpus_hash(corpora["validation"]), "settings": settings})
    (tok / "tokenizer.model").write_bytes(tokenizer.model_proto)
    (tok / "tokenizer.json").write_text(json.dumps({"sha256": tokenizer.sha256, "provenance": tokenizer.provenance}))
    for name, source in (("resnet18", "baseline"), ("resnet50", "baseline_resnet50")):
        configs[name] = tmp_path / f"{name}.yaml"
        configs[name].write_text(yaml.safe_dump(tiny(source)), encoding="utf-8")
    return tmp_path, data, tok, configs


def test_config_differs_only_in_encoder_and_old_config_means_resnet18():
    encoder_trial.check_configs(encoder_trial.CONFIGS)
    old = load_config(ROOT / "configs/baseline.yaml")
    assert "encoder" not in old["model"] and encoder_name(old) == "resnet18"  # eski checkpoint kimlikleri değişmesin
    old["model"]["encoder"] = "resnet34"
    with pytest.raises(ValueError, match="Bilinmeyen"):
        encoder_name(old)


def test_resnet50_shapes_and_only_layer4_opens():
    cfg = stage_config(tiny(), "finetune")
    model = CaptionModel(10, cfg).train()
    assert model.project.in_features == 2048 and len(model.encoder_blocks["layer3"]) == 6
    before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    optimizer = make_optimizer(model, cfg)
    frames, valid = torch.rand(2, 1, 3, 32, 32), torch.ones((2, 1), dtype=torch.bool)
    model(frames, valid, torch.tensor([[1, 4, 5], [1, 6, 7]])).sum().backward()
    optimizer.step()
    changed = {k.split(".")[0] for k, v in model.encoder.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {"7"}  # layer4
    assert model.generate(frames, valid).shape[0] == 2


def test_feature_cache_gives_same_training_as_images(experiment):
    root, data, tok, configs = experiment
    args = ["--train-manifest", str(data / "train.jsonl"), "--val-manifest", str(data / "validation.jsonl"),
            "--tokenizer-dir", str(tok), "--config", str(configs["resnet50"])]
    assert train_main(args + ["--out", str(root / "a")]) == 0
    assert train_main(args + ["--out", str(root / "b"), "--feature-cache", str(root / "cache")]) == 0
    a, b = [json.loads((root / n / "history.json").read_text()) for n in ("a", "b")]
    for x, y in zip(a, b, strict=True):
        assert x == pytest.approx(y, rel=1e-4)
    assert len(list((root / "cache").glob("resnet50_*/*.npy"))) == 4
    assert train_main(args + ["--out", str(root / "b"), "--feature-cache", str(root / "cache"), "--resume"]) == 0
    assert len(list((root / "cache").iterdir())) == 1  # sürdürmede aynı özellikler kullanılır
    with pytest.raises(ValueError, match="ResNet sabitken"):
        train_main(args + ["--stage", "finetune", "--out", str(root / "c"), "--feature-cache", str(root / "cache")])
    # İkinci aşama aynı kodlayıcıyla başlar, başka kodlayıcıyla başlamaz.
    fine = ["--stage", "finetune", "--init-checkpoint", str(root / "b/best.pt")]
    assert train_main(args + fine + ["--out", str(root / "d")]) == 0
    with pytest.raises(ValueError, match="mimari"):
        train_main(args[:-1] + [str(configs["resnet18"])] + fine + ["--out", str(root / "e")])


def test_encoder_trial_runs_resumes_and_reports(experiment, monkeypatch):
    root, data, tok, configs = experiment
    monkeypatch.setattr(encoder_trial, "CONFIGS", configs)
    out = root / "deneme"
    (out / "resnet18_tohum1").mkdir(parents=True)  # ilk tur bitmeden kesilmiş deneme
    (out / "resnet18_tohum1/experiment.json").write_text("{}")
    args = ["--data", str(data), "--tokenizer-dir", str(tok), "--feature-cache", str(root / "cache"),
            "--out", str(out), "--seeds", "1", "2"]
    assert encoder_trial.main(args) == 0
    result = json.loads((out / "karsilastirma.json").read_text(encoding="utf-8"))
    assert [(r["encoder"], r["seed"]) for r in result["rows"]] == [
        ("resnet18", 1), ("resnet18", 2), ("resnet50", 1), ("resnet50", 2)]
    assert result["rows"][0]["validation_loss"] != result["rows"][1]["validation_loss"]
    stamp = (out / "resnet50_tohum2/best.pt").stat().st_mtime_ns
    assert encoder_trial.main(args) == 0  # biten eğitim yeniden çalışmaz
    assert (out / "resnet50_tohum2/best.pt").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="iki farklı tohum"):
        encoder_trial.main(args[:-2] + ["1"])


def test_selection_rule():
    rows = lambda a, b: [{"encoder": n, "validation_loss": v} for n, vs in (("resnet18", a), ("resnet50", b)) for v in vs]
    assert encoder_trial.decide(rows([2.90, 2.91, 2.89], [2.80, 2.81, 2.79]))["selected"] == "resnet50"
    assert encoder_trial.decide(rows([2.90, 2.95, 2.89], [2.88, 2.90, 2.87]))["selected"] == "resnet18"  # fark oynamadan küçük
    assert encoder_trial.decide(rows([2.80, 2.80], [2.90, 2.90]))["selected"] == "resnet18"


def test_s1_accepts_both_encoders():
    for name in ("resnet18-transformer", "resnet50-transformer"):
        assert SYSTEM_MODEL["S1"](name) and not SYSTEM_MODEL["S2"](name)
    assert SYSTEM_MODEL["S2"]("qwen3-vl-30b-a3b")
