"""QLoRA eğitim döngüsü, peft/transformers gerektirmeyen küçük bir taklit modelle."""
import copy
import json

import pytest
import torch

from src.captioning import qlora


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.weight, self.dropout = torch.nn.Parameter(torch.randn(4)), torch.nn.Dropout(0.3)

    def save_pretrained(self, folder):
        folder.mkdir(exist_ok=True)
        (folder / "adapter_model.safetensors").write_bytes(self.weight.detach().numpy().tobytes())


class FakeRun:
    validate = qlora.Run.validate

    def __init__(self):
        self.model, self.device, self.dtype = Model(), torch.device("cpu"), torch.float32
        self.trainable = {"weight": self.model.weight}
        self.cfg = {"seed": 42, "train": {"gradient_accumulation": 2, "epochs": 2, "learning_rate": 0.05, "weight_decay": 0.0,
                                          "warmup_fraction": 0.05, "grad_clip": 1.0, "save_every_updates": 1}}

    def loss(self, row, text):
        return ((self.model.dropout(self.model.weight) * torch.tensor(row["x"])).sum() - row["y"]).pow(2), 3


@pytest.fixture
def rows():
    values = torch.randn(10, 4, generator=torch.Generator().manual_seed(1))
    data = [{"id": str(i), "refs_tr": ["a"], "x": v.tolist(), "y": float(v.sum())} for i, v in enumerate(values)]
    return data[:6], data[6:]


def interrupt(monkeypatch, at, change=lambda state: state):
    original, calls = qlora.save_torch, []

    def save(state, path):
        original(change(copy.deepcopy(state)), path)
        calls.append(1)
        if len(calls) == at:
            raise KeyboardInterrupt
    monkeypatch.setattr(qlora, "save_torch", save)
    return original


@pytest.mark.parametrize("at", range(1, 6))
def test_resume_matches_uninterrupted(tmp_path, monkeypatch, rows, at):
    full = qlora.train(FakeRun(), *rows, tmp_path / "full", {})
    history = json.loads((tmp_path / "full/history.json").read_text())
    assert [h["epoch"] for h in history] == [0, 1, 2] and full["initial_validation_loss"] == history[0]["validation_loss"]
    original = interrupt(monkeypatch, at)
    with pytest.raises(KeyboardInterrupt):
        qlora.train(FakeRun(), *rows, tmp_path / "cut", {})
    monkeypatch.setattr(qlora, "save_torch", original)
    resumed = qlora.train(FakeRun(), *rows, tmp_path / "cut", {}, resume=True)
    assert resumed["best_validation_loss"] == pytest.approx(full["best_validation_loss"])
    assert resumed["initial_validation_loss"] == full["initial_validation_loss"]


def test_old_checkpoint_has_no_initial_loss(tmp_path, monkeypatch, rows):
    def old(state):  # eski sürüm tur 0'ı yazmıyordu
        state["state"]["history"] = []
        return state
    original = interrupt(monkeypatch, 1, old)
    with pytest.raises(KeyboardInterrupt):
        qlora.train(FakeRun(), *rows, tmp_path / "old", {})
    monkeypatch.setattr(qlora, "save_torch", original)
    assert qlora.train(FakeRun(), *rows, tmp_path / "old", {}, resume=True)["initial_validation_loss"] is None
