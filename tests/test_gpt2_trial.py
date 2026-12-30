import json

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")

from PIL import Image

from src.captioning import gpt2_trial as g
from src.captioning.dataset import ROOT, digest
from src.common.config import load_config
from tests.test_resnet50 import experiment, tiny  # noqa: F401

LETTERS = "\0" + "abcçdefgğhıijklmnoöprsştuüvyzGV0123456789 ."


class Letters:
    """Bitiş işareti de dolgu gibi 0 olan küçük parçalayıcı (hazır Türkçe GPT-2'deki durum)."""
    eos_token_id = 0

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [LETTERS.index(c) for c in text]}

    def decode(self, ids, skip_special_tokens):
        return "".join(LETTERS[int(i)] for i in ids if int(i))


def tiny_lm(cfg=None):
    config = transformers.GPT2Config(vocab_size=len(LETTERS), n_embd=16, n_layer=1, n_head=2, n_positions=128,
                                     bos_token_id=0, eos_token_id=0)
    return transformers.GPT2LMHeadModel(config), Letters(), "commit1"


def test_real_end_mark_stays_in_loss_and_padding_does_not():
    labels = g.make_labels([[5, 6, 0], [7, 0]])
    assert labels.tolist() == [[5, 6, 0], [7, 0, g.IGNORE]]  # dolgu da 0 olsaydı son bitiş işareti ayrılamazdı
    model = g.PrefixCaptioner(tiny_lm()[0], 8).eval()
    visual = torch.rand(2, 3, 8)
    both, n = model.loss(visual, labels)
    alone = [model.loss(visual[i:i + 1], g.make_labels([ids]))[0] for i, ids in enumerate(([5, 6, 0], [7, 0]))]
    assert n == 5 and float(both.detach()) == pytest.approx(float(sum(alone).detach()), abs=1e-4)


def test_each_position_predicts_next_piece_and_sees_image():
    model = g.PrefixCaptioner(tiny_lm()[0], 8).eval()
    visual, ids = torch.rand(1, 3, 8), torch.tensor([[5, 6, 7]])
    logits = model.logits(visual, ids, torch.ones_like(ids))
    assert logits.shape[1] == 4
    changed = model.logits(visual, torch.tensor([[5, 6, 9]]), torch.ones_like(ids))
    assert torch.allclose(logits[:, :3], changed[:, :3], atol=1e-5) and not torch.allclose(logits[:, 3], changed[:, 3])
    assert not torch.allclose(logits[:, 0], model.logits(visual + 1, ids, torch.ones_like(ids))[:, 0])


def test_beam_search_matches_exhaustive_score_and_reports_unfinished():
    torch.manual_seed(1)
    model = g.PrefixCaptioner(tiny_lm()[0], 8).eval()
    visual = torch.rand(1, 3, 8)

    def greedy():
        ids = torch.zeros((1, 0), dtype=torch.long)
        for _ in range(6):
            nxt = model.logits(visual, ids, torch.ones_like(ids))[:, -1].argmax(-1)
            if int(nxt) == 0:
                return ids[0].tolist()
            ids = torch.cat([ids, nxt[None]], 1)
        return None

    found = model.beam_search(visual, 1, 0, 6)
    assert (None if found is None else found.tolist()) == greedy()
    with torch.no_grad():
        model.lm.transformer.wte.weight[0] = 0  # bitiş işaretinin puanı hep 0
    assert model.beam_search(visual, 1, -1, 4) is None


def test_long_text_is_refused_not_cut():
    with pytest.raises(ValueError, match="kesilmez"):
        g.encode(Letters(), "a" * 10, 10)
    assert g.encode(Letters(), "ab", 3)[-1] == 0


def test_config_matches_task_limits_and_resnet_test():
    cfg, old = load_config(ROOT / "configs/gpt2.yaml"), load_config(ROOT / "configs/final_test.yaml")
    assert len(cfg["search"]["learning_rates"]) + len(cfg["final"]["seeds"]) == 6
    assert cfg["search"]["seed"] not in cfg["final"]["seeds"]
    image = load_config(ROOT / cfg["image_config"])
    assert image["model"]["encoder"] == "resnet50" and image["model"]["freeze_encoder"]
    for name, spec in cfg["final"]["sets"].items():
        assert {k: spec[k] for k in ("references", "references_sha256", "train_translations")} == {
            k: old["sets"][name][k] for k in ("references", "references_sha256", "train_translations")}


@pytest.fixture
def trial(experiment, tmp_path, monkeypatch):  # noqa: F811
    _, data, _, _ = experiment
    image_config, config = tmp_path / "goruntu.yaml", tmp_path / "gpt2.yaml"
    image_config.write_text(yaml.safe_dump(tiny()), encoding="utf-8")
    cfg = load_config(ROOT / "configs/gpt2.yaml")
    cfg["image_config"] = str(image_config)
    cfg["model"]["max_new_tokens"] = 64
    cfg["train"].update(epochs=2, batch_size=2, warmup_updates=1)
    cfg["final"].update(beams=2, seeds=[43, 44])
    monkeypatch.setattr(g, "load_language_model", tiny_lm)
    args = ["--data", str(data), "--feature-cache", str(tmp_path / "oz"), "--work", str(tmp_path / "is"),
            "--out", str(tmp_path / "drive"), "--config", str(config), "--device", "cpu"]

    def save():
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    save()
    return tmp_path, cfg, args, save


def test_whole_trial_runs_once_and_test_waits_for_three_trainings(trial, monkeypatch):
    root, cfg, args, save = trial
    out, outputs = root / "drive", root / "outputs"
    with pytest.raises(SystemExit, match="hızı seçimi"):
        g.main(["egit", *args])
    g.main(["ara", *args])
    chosen = json.loads((out / "arama.json").read_text(encoding="utf-8"))
    assert chosen["selected_learning_rate"] == min(chosen["runs"], key=lambda r: r["validation_loss"])["learning_rate"]
    with pytest.raises(SystemExit, match="bitmemiş"):
        g.main(["olc", *args, "--outputs", str(outputs)]) if (outputs.mkdir() or True) else None
    g.main(["egit", *args])
    summaries = sorted((out / "egitimler").glob("*/ozet.json"))
    assert len(summaries) == 5 and not list((root / "is").iterdir())
    before = [p.stat().st_mtime_ns for p in summaries]
    g.main(["ara", *args])
    g.main(["egit", *args])
    assert [p.stat().st_mtime_ns for p in summaries] == before  # biten eğitim yinelenmez

    # Test: iki küçük küme, ResNet-50'nin kayıtlı metinleri ve önceki puanı.
    subsets, rows = root / "subsets", {}
    subsets.mkdir()
    (outputs / "resnet_son_test/denemeler").mkdir(parents=True)
    old = {"seeds": [43, 44], "beams": 2, "sets": {}}
    for name, spec in cfg["final"]["sets"].items():
        ids = [f"{name}_{i}.png" for i in range(3)]
        for i, sid in enumerate(ids):
            Image.new("RGB", (40, 40), (60 * i, 9, 9)).save(root / sid)
        rows[name] = [{"id": sid, "dataset": "vrsbench", "media_type": "image", "path": str(root / sid)} for sid in ids]
        (subsets / f"{name}.txt").write_text("\n".join(ids), encoding="utf-8")
        for key, line in (("references", lambda s: {"id": s, "refs_tr": ["bir köprü var"]}), ("train_translations", lambda s: {"tr": s})):
            path = outputs / spec[key]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(line(s)) + "\n" for s in ids), encoding="utf-8")
        spec["references_sha256"] = digest(outputs / spec["references"])[:12]
        for seed in (43, 44):
            (outputs / f"resnet_son_test/denemeler/{name}_goruntu_modeli_tohum{seed}.json").write_text(
                json.dumps({"texts": dict.fromkeys(ids, "köprü")}), encoding="utf-8")
        old["sets"][name] = {"models": {"ResNet-50 (yeni)": {"mean": {"f1": 1.0}}}}
    (outputs / "resnet_son_test/son_test.json").write_text(json.dumps(old), encoding="utf-8")
    save()
    monkeypatch.setattr(g, "prepare_subset", lambda name, paths: (rows[name], {}))
    monkeypatch.setattr("src.captioning.final_test.bert_f1", lambda *a: 0.5)
    real = g.load_config
    monkeypatch.setattr(g, "load_config", lambda p: {**real(p), "subsets_dir": str(subsets)} if str(p).endswith("paths.yaml") else real(p))
    g.main(["olc", *args, "--outputs", str(outputs)])
    result = json.loads((out / "son_test.json").read_text(encoding="utf-8"))
    assert result["sets"]["vrs_eval_500"]["models"][g.OLD]["mean"]["f1"] == 1 and len(result["weights"]) == 2
    assert g.NEW in (out / "son_test.md").read_text(encoding="utf-8")
    monkeypatch.setattr(g, "write_texts", lambda *a: pytest.fail("biten metin yeniden üretildi"))
    g.main(["olc", *args, "--outputs", str(outputs)])
    old["sets"]["vrs_eval_500"]["models"]["ResNet-50 (yeni)"]["mean"]["f1"] = 0.9
    (outputs / "resnet_son_test/son_test.json").write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(ValueError, match="aynı değil"):
        g.main(["olc", *args, "--outputs", str(outputs)])


def test_changed_setting_does_not_reuse_training(trial):
    root, cfg, args, save = trial
    g.main(["ara", *args])
    cfg["train"]["weight_decay"] = 0.5
    save()
    with pytest.raises(ValueError, match="farklı"):
        g.main(["ara", *args])


def test_smoke_reloads_to_same_text(trial, capsys, monkeypatch):
    root, cfg, args, save = trial
    real = g.load_data
    monkeypatch.setattr(g, "load_data", lambda a, f, limit=None: real(a, f))
    cfg["search"]["learning_rates"] = [0.01]
    save()
    encoder = g.CaptionModel(4, tiny())  # sahte ResNet rastgele başlar; gerçekte olduğu gibi hep aynı kalsın
    monkeypatch.setattr(g, "CaptionModel", lambda *a: encoder)
    monkeypatch.setattr(g.PrefixCaptioner, "beam_search", lambda *a: None)
    with pytest.raises(RuntimeError, match="bitiremedi"):
        g.main(["dene", *args])
    monkeypatch.setattr(g.PrefixCaptioner, "beam_search", lambda *a: torch.tensor([1, 2]))
    g.main(["dene", *args])
    assert "Deneme tamam" in capsys.readouterr().out and (root / "drive/deneme_100_isinma").exists()
