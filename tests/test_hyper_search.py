import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning import hyper_search
from src.captioning.train import schedule_scale
from src.common.config import load_config
from src.captioning.dataset import ROOT
from tests.test_resnet50 import experiment  # noqa: F401  (küçük deney düzeneği)


def test_trials_are_fixed_unique_and_start_with_current_settings():
    trials = hyper_search.sample_trials(24)
    assert trials == hyper_search.sample_trials(24) and trials[0] == hyper_search.BASELINE
    assert len({json.dumps(t, sort_keys=True) for t in trials}) == 24
    for name, values in hyper_search.SPACE.items():
        assert {t[name] for t in trials} == set(values)  # her değer en az bir kez denenir
        section = "model" if name in ("dropout", "num_layers", "d_model") else "train"
        current = load_config(ROOT / "configs/baseline.yaml")[section]
        assert current.get(name, {"label_smoothing": 0.0, "schedule": "constant"}.get(name)) == hyper_search.BASELINE[name]


def test_schedule_warms_up_then_falls_and_default_is_constant():
    assert schedule_scale({"train": {"epochs": 10}}, 5, 10) == 1.0
    cfg = {"train": {"epochs": 10, "schedule": "warmup_linear"}}
    values = [schedule_scale(cfg, step, 10) for step in range(100)]
    assert values[0] == pytest.approx(0.1) and max(values) == 1.0 and values.index(1.0) == 9
    assert values[10:] == sorted(values[10:], reverse=True) and 0 < values[-1] < 0.02
    with pytest.raises(ValueError, match="Bilinmeyen"):
        schedule_scale({"train": {"epochs": 1, "schedule": "x"}}, 0, 1)


def test_label_smoothing_changes_training_loss_only():
    from src.captioning.train import epoch_loss

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.arange(6.0))

        def forward(self, frames, valid, ids, precomputed=False):
            return self.w.expand(*ids.shape, 6)
    batch = [(torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), torch.tensor([[1, 4, 5, 2]]))]
    losses = lambda s, train: epoch_loss(m := Fixed(), batch, "cpu", torch.optim.SGD(m.parameters(), 0.0) if train else None,
                                         label_smoothing=s)
    assert losses(0.1, True) != losses(0.0, True)
    assert losses(0.1, False) == losses(0.0, False) == losses(0.0, True)


def test_search_confirms_with_new_seeds_and_resumes(experiment, monkeypatch):  # noqa: F811
    root, data, tok, configs = experiment
    monkeypatch.setattr(hyper_search, "CONFIGS", configs)
    monkeypatch.setattr(hyper_search, "TOP", 1)
    monkeypatch.setattr(hyper_search, "EPOCHS", 1)
    monkeypatch.setattr(hyper_search, "CONFIRM_SEEDS", (43, 44))
    base = {**hyper_search.BASELINE, "num_layers": 1, "d_model": 16, "batch_size": 2}
    monkeypatch.setattr(hyper_search, "BASELINE", base)
    monkeypatch.setattr(hyper_search, "SPACE", {**{k: [v] for k, v in base.items()}, "learning_rate": [0.0003, 0.001],
                                                "schedule": ["constant", "warmup_linear"]})
    out, work = root / "out", root / "work"
    args = [x for n, p in (("data", data), ("tokenizer-dir", tok), ("feature-cache", root / "cache"), ("work", work),
                           ("out", out)) for x in (f"--{n}", str(p))] + ["--trials", "2"]
    assert hyper_search.main(args) == 0
    result = json.loads((out / "arama.json").read_text(encoding="utf-8"))
    assert len(result["scan"]) == 4 and all("0" in c for c in result["confirmed"].values())
    chosen = sorted(p.name for p in (out / "secilen").iterdir())
    assert len(chosen) == 4 and all((out / "secilen" / n / "best.pt").exists() for n in chosen)
    assert not (out / "secilen" / chosen[0] / "last.pt").exists()
    assert load_config(out / "secilen_resnet50.yaml")["model"]["encoder"] == "resnet50"
    before = (out / "arama.md").read_text(encoding="utf-8")
    # Colab oturumu kapandı: yerel ağırlıklar ve seçilenlerden biri yok. Kararlar değişmeden tamamlanır.
    shutil.rmtree(work)
    shutil.rmtree(out / "secilen" / chosen[0])
    assert hyper_search.main(args) == 0
    assert (out / "arama.md").read_text(encoding="utf-8") == before
    assert (out / "secilen" / chosen[0] / "best.pt").exists() and [p.name for p in work.glob("*_tohum*") if p.is_dir()] == [chosen[0]]
