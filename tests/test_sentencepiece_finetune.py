import copy
import json
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from src.captioning.baseline import CaptionModel
from src.captioning.dataset import ROOT, digest
from src.captioning.tokenizer import SentencePieceTokenizer, from_checkpoint, length_report
from src.captioning.train import main, make_optimizer, stage_config
from src.common.config import load_config


def config():
    cfg = load_config(ROOT / "configs/baseline.yaml")
    cfg["model"].update(pretrained=False, d_model=16, nhead=2, num_layers=1,
                        dim_feedforward=32, dropout=0, max_tokens=64, max_frames=2)
    cfg["data"].update(image_size=32)
    cfg["tokenizer"].update(vocab_size=128)
    cfg["train"].update(epochs=1, batch_size=2, workers=0, device="cpu")
    cfg["fine_tune"].update(epochs=1)
    return cfg


def test_sentencepiece_special_ids_roundtrip_and_no_validation_training():
    texts = ["İki küçük araç şeritte duruyor.", "Görüntüde üç büyük bina bulunuyor."]
    tokenizer = SentencePieceTokenizer.train(texts, config()["tokenizer"])
    assert tokenizer.encode(texts[0], 100)[0] == 1
    assert tokenizer.encode(texts[0], 100)[-1] == 2
    assert tokenizer.decode(tokenizer.encode(texts[0], 100)) == texts[0]
    assert 3 in tokenizer.pieces("ΩΩΩ")  # doğrulama karakteri TRAIN'de yok; öğrenilmedi
    recovered = from_checkpoint({"tokenizer": tokenizer.state()})
    assert recovered.sha256 == tokenizer.sha256
    assert recovered.decode(tokenizer.encode(texts[1], 100)) == texts[1]


def test_length_budget_includes_bos_eos():
    class Tokenizer:
        def pieces(self, text):
            return text.split()
    report = length_report(Tokenizer(), [{"refs_tr": [" ".join(["araç"] * 95)]}])
    assert report["max"] == 97
    assert report["limits"]["96"]["truncated"] == 1
    assert report["limits"]["128"]["truncated"] == 0


def test_only_layer4_updates_and_batch_norm_statistics_stay_frozen():
    torch.set_num_threads(1)
    cfg = stage_config(config(), "finetune")
    model = CaptionModel(10, cfg).train()
    assert not model.encoder_blocks["layer1"].training
    assert model.encoder_blocks["layer4"].training
    assert all(not m.training for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    early = model.encoder_blocks["layer1"][0].conv1.weight.detach().clone()
    late = model.encoder_blocks["layer4"][0].conv1.weight.detach().clone()
    means = model.encoder_blocks["layer4"][0].bn1.running_mean.detach().clone()
    optimizer = make_optimizer(model, cfg)
    assert [g["name"] for g in optimizer.param_groups] == ["decoder", "encoder_layer4"]
    assert optimizer.param_groups[1]["lr"] < optimizer.param_groups[0]["lr"]
    frames = torch.rand(2, 1, 3, 32, 32)
    valid = torch.ones((2, 1), dtype=torch.bool)
    loss = model(frames, valid, torch.tensor([[1, 4, 5], [1, 6, 7]])).sum()
    loss.backward()
    assert model.encoder_blocks["layer1"][0].conv1.weight.grad is None
    assert model.encoder_blocks["layer4"][0].conv1.weight.grad is not None
    optimizer.step()
    assert torch.equal(early, model.encoder_blocks["layer1"][0].conv1.weight)
    assert not torch.equal(late, model.encoder_blocks["layer4"][0].conv1.weight)
    assert torch.equal(means, model.encoder_blocks["layer4"][0].bn1.running_mean)


def test_two_stage_training_preserves_first_result_and_reuses_tokenizer(tmp_path):
    torch.set_num_threads(1)
    cfg = config()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    manifests = []
    for name, color in (("train", "red"), ("validation", "blue")):
        image = tmp_path / f"{name}.png"
        Image.new("RGB", (32, 32), color).save(image)
        row = {"id": image.name, "dataset": "vrsbench", "media_type": "image", "path": str(image),
               "source_split": "train", "refs_tr": ["İki araç görülüyor."]}
        manifest = tmp_path / f"{name}.jsonl"
        manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
        manifests.append(manifest)
    common = ["--train-manifest", str(manifests[0]), "--val-manifest", str(manifests[1]), "--config", str(config_path)]
    frozen, fine = tmp_path / "frozen", tmp_path / "finetune"
    assert main(common + ["--out", str(frozen)]) == 0
    first_hash = digest(frozen / "best.pt")
    args = common + ["--stage", "finetune", "--init-checkpoint", str(frozen / "best.pt"), "--out", str(fine)]
    assert main(args) == 0
    assert digest(frozen / "best.pt") == first_hash
    a, b = [torch.load(p / "best.pt", map_location="cpu", weights_only=True) for p in (frozen, fine)]
    assert a["tokenizer"]["sha256"] == b["tokenizer"]["sha256"]
    assert b["identity"]["source_checkpoint_sha256"] == first_hash
    assert b["config"]["model"]["encoder_trainable_blocks"] == ["layer4"]
    assert main(args + ["--resume"]) == 0
    from src.captioning.compare_baselines import compare
    comparison = compare(frozen, fine)
    assert len(comparison["rows"]) == 2 and comparison["tokenizer_sha256"] == a["tokenizer"]["sha256"]
    changed = copy.deepcopy(cfg)
    changed["model"]["max_tokens"] += 1
    config_path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="mimari"):
        main(common + ["--stage", "finetune", "--init-checkpoint", str(frozen / "best.pt"), "--out", str(tmp_path / "bad")])


def test_missing_translation_stops_pipeline_before_any_training_or_api(tmp_path, monkeypatch):
    from src.captioning.run_baseline import main as pipeline
    from src.data.translate import text_key
    from src.evren.client import EvrenClient
    train = tmp_path / "source_train.json"
    evaluation = tmp_path / "source_eval.json"
    train.write_text(json.dumps([{"image": sid, "conversations": [
        {"from": "human", "value": "[caption] describe"}, {"from": "gpt", "value": text}]}
        for sid, text in (("a.png", "One car."), ("b.png", "Two cars."))]), encoding="utf-8")
    evaluation.write_text(json.dumps([{"image_id": "z.png"}]))
    paths = tmp_path / "paths.yaml"
    paths.write_text(yaml.safe_dump({"datasets": {"vrsbench": {
        "captions_train": str(train), "captions_eval": str(evaluation)}}}))
    ids = tmp_path / "ids.txt"
    ids.write_text("a.png\nb.png\n")
    translations = tmp_path / "translations.jsonl"
    translations.write_text(json.dumps({"key": text_key("One car."), "tr": "Bir araç.", "flags": []}) + "\n")
    original = translations.read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError("Eksik çeviride API/tokenizer eğitimi başlamamalı")
    monkeypatch.setattr(EvrenClient, "from_config", forbidden)
    monkeypatch.setattr(SentencePieceTokenizer, "train", forbidden)
    out = tmp_path / "run"
    assert pipeline(["--ids", str(ids), "--translations", str(translations), "--paths", str(paths),
                     "--out", str(out)]) == 2
    assert not out.exists() and translations.read_bytes() == original


def test_training_manifest_resume_restores_local_media_without_overwriting(tmp_path):
    import io
    import zipfile
    from src.captioning.training_data import main as prepare_data
    from src.data.translate import text_key
    archive = tmp_path / "images.zip"
    picture = io.BytesIO()
    Image.new("RGB", (32, 32)).save(picture, format="PNG")
    with zipfile.ZipFile(archive, "w") as z:
        for sid in ("a.png", "b.png"):
            z.writestr("images/" + sid, picture.getvalue())
    source = tmp_path / "train.json"
    source.write_text(json.dumps([{"image": sid, "conversations": [
        {"from": "human", "value": "[caption] describe"}, {"from": "gpt", "value": text}]}
        for sid, text in (("a.png", "One car."), ("b.png", "Two cars."))]))
    evaluation = tmp_path / "eval.json"
    evaluation.write_text(json.dumps([{"image_id": "z.png"}]))
    paths = tmp_path / "paths.yaml"
    paths.write_text(yaml.safe_dump({"local_cache": str(tmp_path / "cache"), "datasets": {"vrsbench": {
        "captions_train": str(source), "captions_eval": str(evaluation), "images_train_zip": str(archive)}}}))
    translations = tmp_path / "translations.jsonl"
    translations.write_text(''.join(json.dumps({"key": text_key(text), "tr": "Araç.", "flags": []}) + "\n"
                                   for text in ("One car.", "Two cars.")))
    out = tmp_path / "data"
    args = ["--dataset", "vrsbench", "--paths", str(paths), "--translations", str(translations), "--out", str(out)]
    assert prepare_data(args) == 0
    manifest_hash = digest(out / "train.jsonl")
    media = Path(json.loads((out / "train.jsonl").read_text().splitlines()[0])["path"])
    media.unlink()
    assert prepare_data(args + ["--resume"]) == 0
    assert media.exists() and digest(out / "train.jsonl") == manifest_hash
    moved_archive = tmp_path / "drive-copy.zip"
    archive.rename(moved_archive)
    relocated = yaml.safe_load(paths.read_text())
    relocated["datasets"]["vrsbench"]["images_train_zip"] = str(moved_archive)
    paths.write_text(yaml.safe_dump(relocated))
    provenance_hash = digest(out / "provenance.json")
    assert prepare_data(args + ["--resume"]) == 0
    assert digest(out / "provenance.json") == provenance_hash
    assert digest(out / "train.jsonl") == manifest_hash
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="kaynağı değişmiş"):
        prepare_data(args + ["--resume"])
