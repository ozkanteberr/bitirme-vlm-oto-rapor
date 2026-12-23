"""İstem seçimi: kural, TRAIN şartı ve yeniden deneme (API yok)."""
import json

import pytest

from src.captioning import prompt_trial
from src.captioning.dataset import ROOT, read_ids
from src.common.config import load_config


def result(pid, score, **change):
    return {"prompt_id": pid, "complete": True, "markdown": 0, "length_gap": 0.1, "scores": {"BERTScore-F1": score}, **change}


def test_rule_filters_before_scoring():
    best = [result("uzun", 0.9, length_gap=3.0), result("liste", 0.8, markdown=1), result("eksik", 0.8, complete=False),
            result("a", 0.6), result("b", 0.7)]
    assert prompt_trial.choose(best) == "b"
    assert prompt_trial.choose(best[:3]) is None


def test_describe_detects_lists_and_length():
    d = prompt_trial.describe(["- **Yollar:** var", "Bir yol ve 3 bina var."], 4)
    assert d["markdown"] == 1 and d["max_words"] == 6
    assert prompt_trial.describe(["Alanda 2. sınıf yol - geniş - görülüyor."], 4)["markdown"] == 0


def test_evaluation_images_are_rejected():
    row = {"id": "x.png", "dataset": "vrsbench", "source_split": "train"}
    assert prompt_trial.sample_rows([row], 1, 42) == [row]
    for bad in ({"source_split": "test"}, {"id": read_ids(ROOT / "data/subsets/vrs_eval_500.txt")[0]}):
        with pytest.raises(ValueError, match="TRAIN"):
            prompt_trial.sample_rows([{**row, **bad}], 1, 42)


def test_truncated_answers_are_requested_again(tmp_path, monkeypatch):
    failures, calls = [2, 0], []
    def fake(args):
        calls.append("--resume" in args)
        out = tmp_path / "run"
        out.mkdir(exist_ok=True)
        n = failures.pop(0)
        (out / "summary.json").write_text(json.dumps({"complete": n == 0, "failed": n}))
    monkeypatch.setattr(prompt_trial.batch, "main", fake)
    summary, first = prompt_trial.run_until_complete([], tmp_path / "run", 3)
    assert summary["complete"] and first == 2 and calls == [False, True]


def test_short_prompts_differ_only_in_prompt_and_limit():
    base = load_config(ROOT / "configs/captioning.yaml")
    for name in "ab":
        cfg = load_config(ROOT / f"configs/captioning_kisa_{name}.yaml")
        assert {k for k in base if base[k] != cfg[k]} == {"max_tokens", "prompt_id", "prompt"}
