import asyncio
import copy
import json
import zipfile

import pytest
from PIL import Image

from src.captioning.batch import record_path, run_batch
from src.captioning.dataset import ROOT, prepare_subset, read_manifest, resolve_media
from src.common.config import load_config
from src.evidence.schema import validate_evidence


def configs():
    return (load_config(ROOT / "configs/captioning.yaml"), load_config(ROOT / "configs/evren.yaml"))


class FakeClient:
    def __init__(self, text="İki araç yolda duruyor.", finish="stop"):
        self.text, self.finish = text, finish
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}

    async def chat(self, model, messages, **kwargs):
        # Gerçek referans metinleri/tahminleri API istemine sızmamalı.
        assert "refs_tr" not in str(messages)
        self.usage["requests"] += 1
        self.usage["prompt_tokens"] += 10
        self.usage["completion_tokens"] += 3
        return self.text, self.finish


def test_zip_selective_extraction_and_corrupt_cache_recovery(tmp_path):
    archive = tmp_path / "media.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../../a.png", b"abc")
        z.writestr("dir/b.png", b"def")
    found, _ = resolve_media(["a.png"], archive, tmp_path / "cache")
    assert found["a.png"].read_bytes() == b"abc"
    assert not list((tmp_path / "cache").rglob("b.png"))
    assert not (tmp_path / "a.png").exists()
    found["a.png"].write_bytes(b"xyz")  # aynı boyutta bozulma
    resolve_media(["a.png"], archive, tmp_path / "cache")
    assert found["a.png"].read_bytes() == b"abc"
    with pytest.raises(ValueError, match="Güvensiz"):
        resolve_media(["../a.png"], archive, tmp_path / "cache")


def test_manifest_relative_paths_and_duplicate_ids(tmp_path):
    path = tmp_path / "manifest.jsonl"
    row = {"id": "a", "dataset": "vrsbench", "media_type": "image", "path": "a.png"}
    path.write_text(json.dumps(row) + "\n")
    assert read_manifest(path)[0]["path"] == str(tmp_path / "a.png")
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        read_manifest(path)


def test_capera_split_qualified_media_are_not_confused(tmp_path):
    archive = tmp_path / "era.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("Videos/Tra/Baseball_001 .mp4", b"train-video")
        z.writestr("Videos/Test/Baseball_001 .mp4", b"test-video")
    train, _ = resolve_media(["Baseball_001.mp4"], archive, tmp_path / "cache", split_components=["Tra"])
    test, _ = resolve_media(["Baseball_001.mp4"], archive, tmp_path / "cache", split_components=["Test"])
    assert train["Baseball_001.mp4"].read_bytes() == b"train-video"
    assert test["Baseball_001.mp4"].read_bytes() == b"test-video"
    assert train != test
    with pytest.raises(ValueError, match="belirsiz"):
        resolve_media(["Baseball_001.mp4"], archive, tmp_path / "cache")


def test_batch_resume_preserves_ids_and_rejects_changed_inputs(tmp_path):
    image = tmp_path / "media.png"
    Image.new("RGB", (32, 32), "red").save(image)
    rows = [{"id": "dataset-id.png", "dataset": "vrsbench", "media_type": "image", "path": str(image)}]
    cfg, evren = configs()
    client = FakeClient()
    out = tmp_path / "run"
    paths = {"data_root": str(tmp_path)}
    def run(**kwargs):
        return asyncio.run(run_batch(rows, cfg, evren, paths, out, client=client, **kwargs))
    assert run()["complete"]
    saved = json.loads(record_path(out, rows[0]["id"]).read_text())
    assert not validate_evidence(saved["evidence"])
    assert saved["evidence"]["source"]["id"] == "dataset-id.png"
    assert run(resume=True)["reused"] == 1
    assert client.usage["requests"] == 1
    changed = copy.deepcopy(cfg)
    changed["prompt"] += " değişiklik"
    with pytest.raises(ValueError, match="ayarlar değişmiş"):
        asyncio.run(run_batch(rows, changed, evren, paths, out, client=client, resume=True))
    Image.new("RGB", (32, 32), "blue").save(image)
    assert run(resume=True)["failed"] == 1
    assert client.usage["requests"] == 1
    assert (out / "predictions.jsonl").read_text() == ""


@pytest.mark.parametrize("text,finish", [("", "stop"), ("yarım yanıt", "length")])
def test_failed_caption_is_not_saved_as_complete(tmp_path, text, finish):
    image = tmp_path / "media.png"
    Image.new("RGB", (32, 32)).save(image)
    rows = [{"id": "a", "dataset": "other", "media_type": "image", "path": str(image)}]
    cfg, evren = configs()
    out = tmp_path / "run"
    summary = asyncio.run(run_batch(rows, cfg, evren, {"data_root": str(tmp_path)}, out,
                                    client=FakeClient(text, finish)))
    assert not summary["complete"] and summary["failed"] == 1
    assert not record_path(out, "a").exists()


def test_batch_dry_run_does_not_write_or_need_client(tmp_path):
    image = tmp_path / "media.png"
    Image.new("RGB", (32, 32)).save(image)
    cfg, evren = configs()
    out = tmp_path / "no-output"
    rows = [{"id": "a", "dataset": "other", "media_type": "image", "path": str(image)}]
    result = asyncio.run(run_batch(rows, cfg, evren, {}, out, dry_run=True))
    assert result == {"api_called": False, "planned": 1}
    assert not out.exists()
