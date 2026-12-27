import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning import capera_trial, layer4_trial
from src.captioning.train import main as train_main
from tests.test_capera_transfer import make_video
from tests.test_resnet50 import experiment  # noqa: F401  (küçük deney düzeneği)


def test_rules():
    image, scratch = {"ilk": [2.00, 2.01, 2.00], "ikinci": [1.95, 1.96, 1.95]}, {"ilk": [2.00, 2.01, 2.00], "ikinci": [1.995, 2.005, 1.995]}
    d = capera_trial.decide({"sifirdan": scratch, "goruntu": image})
    assert d["stages"] == {"sifirdan": "ilk", "goruntu": "ikinci"} and d["selected"] == "goruntu"
    assert d["goruntu_vs_sifirdan"]["gain"] == pytest.approx(0.05)  # her biri kendi aşamasıyla karşılaştırılır
    assert capera_trial.decide({"sifirdan": image, "goruntu": scratch})["selected"] == "sifirdan"
    assert capera_trial.decide({"sifirdan": image, "goruntu": image})["selected"] == "sifirdan"  # fark yoksa sade olan


@pytest.fixture
def trial(experiment, monkeypatch):  # noqa: F811
    root, data, tok, configs = experiment
    for module in (capera_trial, layer4_trial):
        monkeypatch.setattr(module, "CONFIRM_SEEDS", (43, 44))
    search, blocks, decode, capera = root / "arama", root / "bolumler", root / "cumle", root / "capera_veri"
    for folder in (search, blocks, decode, capera):
        folder.mkdir()
    losses = []
    for seed in (43, 44):
        folder = blocks / "sabit_agirliklar" / f"resnet50_sabit_tohum{seed}"
        assert train_main(["--train-manifest", str(data / "train.jsonl"), "--val-manifest", str(data / "validation.jsonl"),
                           "--tokenizer-dir", str(tok), "--config", str(configs["resnet50"]), "--seed", str(seed),
                           "--feature-cache", str(root / "cache"), "--out", str(folder)]) == 0
        losses.append(json.loads((folder / "training_summary.json").read_text())["best_validation_loss"])
    shutil.copy(configs["resnet50"], search / "secilen_resnet50.yaml")
    (search / "arama.json").write_text(json.dumps({
        "encoder_decision": {"selected": "resnet50"}, "selected_settings": {"resnet50": 9},
        "confirmed": {"resnet50": {"9": losses}}}), encoding="utf-8")
    (blocks / "bolumler.json").write_text(json.dumps({"encoder": "resnet50", "number": 9, "seeds": [43, 44],
                                                      "rate": "bugunku", "losses": {"sabit": losses}}), encoding="utf-8")
    (decode / "cumle.json").write_text(json.dumps({"decision": {"selected": "sabit", "beams": {"sabit": 5}}}))
    for split, numbers in (("train", (1, 2, 3)), ("validation", (4,))):
        rows = []
        for i in numbers:
            video = root / f"Tra/Fire_{i}.mp4"
            make_video(video, i)
            rows.append({"id": f"train/{video.name}", "dataset": "capera", "media_type": "video", "path": str(video),
                         "source_split": "train", "refs_tr": [f"Görüntüde {i} araç görülüyor.", "Araç görülüyor."]})
        (capera / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    args = [x for n, p in (("data", capera), ("search", search), ("blocks", blocks), ("decode", decode),
                           ("feature-cache", root / "video_ozellik"), ("work", root / "is"), ("out", root / "cikti"))
            for x in (f"--{n}", str(p))]
    return root, args


def test_trial_trains_both_starts_and_resumes(trial, monkeypatch):
    root, args = trial
    assert capera_trial.main(args) == 0
    out = root / "cikti"
    result = json.loads((out / "capera.json").read_text(encoding="utf-8"))
    assert (result["n_train"], result["n_validation"], result["beams_from_vrsbench"]) == (3, 1, 5)
    names = {f"resnet50_{start}_{stage}_tohum{seed}" for start in ("sifirdan", "goruntu")
             for stage in ("ilk", "ikinci") for seed in (43, 44)}
    assert {p.name for p in (out / "egitimler").iterdir()} == names
    load = lambda path: torch.load(path / "best.pt", weights_only=True)
    donor = load(root / "bolumler/sabit_agirliklar/resnet50_sabit_tohum43")
    for start, mode in (("goruntu", "weights"), ("sifirdan", "tokenizer_only")):
        for stage in ("ilk", "ikinci"):
            state = load(out / "egitimler" / f"resnet50_{start}_{stage}_tohum43")
            assert state["identity"]["transfer"]["mode"] == mode and state["config"]["seed"] == 43
            assert state["config"]["model"]["encoder_trainable_blocks"] == []
            assert state["tokenizer"]["sha256"] == donor["tokenizer"]["sha256"]
    # Görüntü modelinden başlayan eğitimde ResNet iki aşamada da kaynaktaki hâliyle kalır, metin bölümü değişir.
    end = load(out / "egitimler/resnet50_goruntu_ikinci_tohum43")["model"]
    assert all(torch.equal(end[k], v) for k, v in donor["model"].items() if k.startswith("encoder."))
    assert not torch.equal(end["output.weight"], donor["model"]["output.weight"])
    # Oturum kapandı: bitenler yeniden eğitilmez; yalnızca eksik olan tamamlanır.
    before = (out / "capera.md").read_text(encoding="utf-8")
    shutil.rmtree(root / "is")
    calls, real = [], capera_trial.train.main
    monkeypatch.setattr(capera_trial.train, "main", lambda argv: calls.append(argv) or real(argv))
    assert capera_trial.main(args) == 0
    assert not calls and (out / "capera.md").read_text(encoding="utf-8") == before
    shutil.rmtree(out / "egitimler/resnet50_goruntu_ikinci_tohum44")
    assert capera_trial.main(args) == 0
    assert len(calls) == 1 and calls[0][1] == "finetune"


def test_wrong_inputs_stop(trial):
    root, args = trial
    decision = root / "cumle/cumle.json"
    decision.write_text(json.dumps({"decision": {"selected": "layer4", "beams": {"sabit": 5}}}))
    with pytest.raises(ValueError, match="sabit ResNet değil"):
        capera_trial.main(args)
    decision.write_text(json.dumps({"decision": {"selected": "sabit", "beams": {"sabit": 5}}}))
    blocks = root / "bolumler/bolumler.json"
    saved = json.loads(blocks.read_text(encoding="utf-8"))
    saved["losses"]["sabit"][1] += 1
    blocks.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="uyuşmuyor"):
        capera_trial.main(args)
    with pytest.raises(ValueError, match="yalnızca CapERA"):
        capera_trial.main(["--data", str(root / "data"), *args[2:]])
    assert not (root / "cikti").exists()


def test_feature_cache_in_second_stage_matches_images(trial):
    """ResNet kapalıyken ikinci aşama, hazır özelliklerle ve karelerle aynı sonucu verir."""
    import yaml
    root, args = trial
    assert capera_trial.main(args) == 0
    capera, first = root / "capera_veri", root / "cikti/egitimler/resnet50_goruntu_ilk_tohum43"
    config = yaml.safe_load((root / "is/resnet50_goruntu_ikinci_tohum43.yaml").read_text(encoding="utf-8"))
    path = root / "ikinci.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert train_main(["--stage", "finetune", "--config", str(path), "--seed", "43", "--out", str(root / "karelerle"),
                       "--train-manifest", str(capera / "train.jsonl"), "--val-manifest", str(capera / "validation.jsonl"),
                       "--init-checkpoint", str(first / "best.pt")]) == 0
    cached = json.loads((root / "cikti/egitimler/resnet50_goruntu_ikinci_tohum43/history.json").read_text())
    for x, y in zip(cached, json.loads((root / "karelerle/history.json").read_text()), strict=True):
        assert x == pytest.approx(y, rel=1e-4)
