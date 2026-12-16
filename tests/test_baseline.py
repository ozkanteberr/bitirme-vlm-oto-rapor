import copy
import json

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning.baseline import CaptionModel, Vocabulary, collate
from src.captioning.dataset import ROOT
from src.captioning.train import check_splits, main
from src.captioning.training_data import split_records, training_references
from src.common.config import load_config
from src.captioning.tokenizer import from_checkpoint


def tiny_config():
    cfg = load_config(ROOT / "configs/baseline.yaml")
    cfg["model"].update(pretrained=False, d_model=16, nhead=2, num_layers=1, dim_feedforward=32,
                        dropout=0.0, max_tokens=32, max_frames=2)
    cfg["tokenizer"].update(vocab_size=64)
    cfg["fine_tune"].update(epochs=1)
    cfg["data"].update(image_size=32, min_frequency=1)
    cfg["train"].update(epochs=1, workers=0, batch_size=2, device="cpu")
    return cfg


def test_vocabulary_train_only_and_split_leakage():
    vocab = Vocabulary.build(["İki araç."], 1, 100)
    assert vocab.decode(vocab.encode("İki araç.", 10)) == "iki araç."
    assert 3 in vocab.encode("Görülmemiş kelime", 10)
    rows = [{"id": str(i), "path": str(i), "dataset": "vrsbench", "source_split": "train", "refs_tr": ["araç"]}
            for i in range(10)]
    train, val = split_records(rows, 0.2, 42)
    assert len(train) == 8 and len(val) == 2
    check_splits(train, val)
    with pytest.raises(ValueError, match="çakışıyor"):
        check_splits(train, train[:1])
    polluted = copy.deepcopy(val)
    polluted[0]["id"] = (ROOT / "data/subsets/vrs_eval_500.txt").read_text(encoding="utf-8").splitlines()[0]
    with pytest.raises(ValueError, match="değerlendirme"):
        check_splits(train, polluted)


def test_model_causal_mask_padding_and_frozen_encoder():
    torch.set_num_threads(1)
    model = CaptionModel(10, tiny_config()).train()
    assert not model.encoder.training
    assert not any(param.requires_grad for param in model.encoder.parameters())
    frames, valid, ids = collate([(torch.rand(1, 3, 32, 32), [1, 4, 2]),
                                 (torch.rand(2, 3, 32, 32), [1, 5, 6, 2])])
    assert valid.tolist() == [[True, False], [True, True]]
    model.eval()
    first = model(frames, valid, ids)
    changed = ids.clone()
    changed[:, -1] = 7
    second = model(frames, valid, changed)
    assert torch.allclose(first[:, :-1], second[:, :-1], atol=1e-5)
    first.sum().backward()
    assert model.project.weight.grad is not None
    assert all(p.grad is None for p in model.encoder.parameters())


def test_real_tiny_training_checkpoint_and_resume(tmp_path):
    torch.set_num_threads(1)
    import yaml
    cfg = tiny_config()
    config = tmp_path / "baseline.yaml"
    config.write_text(yaml.safe_dump(cfg))
    files = []
    for split, color in (("train", "red"), ("validation", "blue")):
        image = tmp_path / f"{split}.png"
        Image.new("RGB", (32, 32), color).save(image)
        row = {"id": image.name, "path": str(image), "dataset": "vrsbench", "media_type": "image",
               "source_split": "train", "refs_tr": ["İki araç görülüyor."]}
        manifest = tmp_path / f"{split}.jsonl"
        manifest.write_text(json.dumps(row) + "\n")
        files.append(manifest)
    args = ["--train-manifest", str(files[0]), "--val-manifest", str(files[1]),
            "--config", str(config), "--out", str(tmp_path / "run")]
    assert main(args) == 0
    checkpoint = torch.load(tmp_path / "run/best.pt", weights_only=True)
    assert checkpoint["epoch"] == 1 and checkpoint["history"][0]["validation_loss"] > 0
    assert main(args + ["--resume"]) == 0
    loaded = CaptionModel(from_checkpoint(checkpoint).vocab_size, cfg, load_pretrained=False)
    loaded.load_state_dict(checkpoint["model"])


def test_training_references_exclude_vqa_and_source_eval_overlap(tmp_path):
    train = tmp_path / "train.json"
    evaluation = tmp_path / "eval.json"
    item = lambda image, question, answer: {"image": image, "conversations": [
        {"from": "human", "value": question}, {"from": "gpt", "value": answer}]}
    train.write_text(json.dumps([item("a.png", "[caption] describe", "Two cars."),
                                 item("b.png", "[vqa] how many?", "Three.")]))
    evaluation.write_text(json.dumps([{"image_id": "z.png"}]))
    paths = {"datasets": {"vrsbench": {"captions_train": str(train), "captions_eval": str(evaluation)}}}
    assert training_references("vrsbench", paths) == {"a.png": ["Two cars."]}
    assert training_references("vrsbench", paths, ["a.png"]) == {"a.png": ["Two cars."]}
    with pytest.raises(ValueError, match="olmayan"):
        training_references("vrsbench", paths, ["yok.png"])
    evaluation.write_text(json.dumps([{"image_id": "a.png"}]))
    with pytest.raises(ValueError, match="çakışıyor"):
        training_references("vrsbench", paths)


def test_baseline_inference_keeps_schema_and_original_id(tmp_path, monkeypatch):
    from src.captioning.infer_baseline import main as infer
    from src.captioning.batch import record_path
    from src.evidence.schema import validate_evidence
    cfg = tiny_config()
    vocab = Vocabulary.build(["araç"], 1, 10)
    model = CaptionModel(len(vocab.words), cfg)
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": cfg, "vocabulary": vocab.words, "model": model.state_dict()}, checkpoint)
    image = tmp_path / "media.png"
    Image.new("RGB", (32, 32)).save(image)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"id": "original-id.png", "dataset": "vrsbench", "media_type": "image",
                                    "path": str(image)}) + "\n")
    monkeypatch.setattr(CaptionModel, "generate", lambda *args: torch.tensor([[1, vocab.index["araç"], 2]]))
    out = tmp_path / "inference"
    args = ["--manifest", str(manifest), "--checkpoint", str(checkpoint), "--device", "cpu", "--out", str(out)]
    assert infer(args) == 0
    saved = json.loads(record_path(out, "original-id.png").read_text(encoding="utf-8"))
    assert not validate_evidence(saved["evidence"])
    assert saved["text_tr"] == "araç" and saved["evidence"]["source"]["id"] == "original-id.png"
    assert infer(args + ["--resume"]) == 0
