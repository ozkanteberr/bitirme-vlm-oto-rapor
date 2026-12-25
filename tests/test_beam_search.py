import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning.baseline import CaptionModel
from tests.test_resnet50 import tiny


def model_and_input(seed):
    torch.manual_seed(seed)
    cfg = tiny("baseline")
    cfg["model"]["max_tokens"] = 12
    return CaptionModel(9, cfg).eval(), torch.rand(1, 1, 3, 32, 32), torch.ones((1, 1), dtype=torch.bool)


def test_single_beam_equals_greedy():
    for seed in range(5):
        model, frames, valid = model_and_input(seed)
        assert torch.equal(model.beam_search(frames, valid, 1), model.generate(frames, valid))


def scripted(table):
    """Önceki sözcüklere göre olasılık veren sahte model."""
    model, frames, valid = model_and_input(0)

    def decode(ids, memory, mask):
        out = torch.full((len(ids), ids.shape[1], 9), -20.0)
        for i, row in enumerate(ids.tolist()):
            for token, p in table.get(tuple(row[1:]), {2: 1.0}).items():
                out[i, -1, token] = torch.tensor(p).log()
        return out
    model.decode = decode
    return model, frames, valid


def test_beam_finds_better_sentence_than_greedy():
    model, frames, valid = scripted({(): {4: 0.55, 5: 0.45}, (4,): {6: 0.3, 7: 0.3, 8: 0.3, 2: 0.1}, (5,): {6: 1.0}})
    assert model.generate(frames, valid)[0].tolist()[:2] == [1, 4]
    assert model.beam_search(frames, valid, 3)[0].tolist() == [1, 5, 6, 2]
    with pytest.raises(ValueError):
        model.beam_search(frames, valid, 0)


def test_unfinished_sentence_is_returned_without_end_mark():
    model, frames, valid = scripted({tuple([4] * n): {4: 1.0} for n in range(12)})
    out = model.beam_search(frames, valid, 1)[0].tolist()
    assert len(out) == 12 and 2 not in out  # infer_baseline bunu "kesildi" diye başarısız sayar
