"""İskeletin çalıştığını doğrulayan basit testler."""
from pathlib import Path

from src.common.config import load_config
from src.common.io import append_jsonl, done_ids, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_configs_load():
    for name in ["paths", "subsets", "evren", "translation", "glossary_tr"]:
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        assert isinstance(cfg, dict) and cfg


def test_paths_resolve():
    cfg = load_config(ROOT / "configs" / "paths.yaml")
    assert "${" not in cfg["datasets"]["vrsbench"]["captions_eval"]


def test_evren_limits():
    cfg = load_config(ROOT / "configs" / "evren.yaml")
    assert cfg["max_concurrency"] <= 8


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "out.jsonl"
    append_jsonl(p, [{"id": "a", "text": "Bir havalimanı"}, {"id": "b"}])
    assert [r["id"] for r in read_jsonl(p)] == ["a", "b"]
    assert done_ids(p) == {"a", "b"}
