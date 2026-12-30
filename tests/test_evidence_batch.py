import json
import shutil
from types import SimpleNamespace

import pytest

from src.evidence.batch import run
from src.evidence.export_records import MANIFEST, caption_sha, check


@pytest.fixture
def s2(tmp_path):
    folder, samples = tmp_path / "S2", {}
    folder.mkdir()
    for sid, kind in (("a.png", "image"), ("Fire_001.mp4", "video"), ("Fire_002.mp4", "video")):
        ev = {"schema_version": "0.1",
              "source": {"id": sid, "dataset": "capera" if kind == "video" else "vrsbench", "media_type": kind,
                         "width": 4, "height": 4, **({"fps": 25, "n_frames": 5, "duration_s": 0.2} if kind == "video" else {})},
              "modules": [{"name": "captioning", "model": "m"}], "caption": {"text_tr": f"metin {sid}"}}
        name = sid.rsplit(".", 1)[0] + ".json"
        (folder / name).write_text(json.dumps(ev), encoding="utf-8")
        samples[sid] = {"file": name, "caption_sha256": caption_sha(ev)}
    (folder / MANIFEST).write_text(json.dumps({"samples": samples}), encoding="utf-8")
    media = tmp_path / "Test klasoru"
    media.mkdir()
    (media / "Fire_001 .mp4").touch()  # ERA'daki gibi uzantıdan önce boşluk
    (media / "Fire_002.mp4").touch()
    return folder, media


def events(calls, fail=(), caption=None):
    def execute(command):
        media, source, out = command[1:]
        calls.append(media)
        if any(name in media for name in fail):
            return SimpleNamespace(returncode=1)
        ev = json.loads(open(source, encoding="utf-8").read())
        ev["event"] = {"label": "Fire", "score": 0.9}
        ev["modules"].append({"name": "events", "model": "clip"})
        if caption:
            ev["caption"]["text_tr"] = caption
        open(out, "w", encoding="utf-8").write(json.dumps(ev))
        return SimpleNamespace(returncode=0)
    return execute


CMD = "adim {media} {in} {out}"


def test_resume_after_failure_and_images_are_copied(s2, tmp_path):
    folder, media = s2
    out, calls = tmp_path / "S3", []
    counts, failed = run(folder, out, [media], CMD, execute=events(calls, fail=["Fire_002"]))
    assert counts == {"var": 0, "kopya": 1, "işlendi": 1} and list(failed) == ["Fire_002.mp4"]
    assert (out / "a.json").read_bytes() == (folder / "a.json").read_bytes()
    counts, failed = run(folder, out, [media], CMD, execute=events(calls))
    assert counts == {"var": 2, "kopya": 0, "işlendi": 1} and not failed
    assert len(calls) == 3  # biten video yeniden işlenmedi
    assert check(folder, [out]) == [] and not list(out.glob("*.part"))


def test_changed_caption_never_enters_folder(s2, tmp_path):
    folder, media = s2
    _, failed = run(folder, tmp_path / "S3", [media], CMD, execute=events([], caption="başka"))
    assert all("betimleme" in e for e in failed.values()) and len(failed) == 2
    assert not (tmp_path / "S3" / "Fire_001.json").exists()


def test_other_command_or_foreign_folder_is_refused(s2, tmp_path):
    folder, media = s2
    run(folder, tmp_path / "S3", [media], CMD, execute=events([]))
    with pytest.raises(ValueError, match="başka bir komutla"):
        run(folder, tmp_path / "S3", [media], "baska {media} {in} {out}", execute=events([]))
    with pytest.raises(FileExistsError):
        run(folder, media, [media], CMD, execute=events([]))


def test_ambiguous_or_missing_media_is_reported(s2, tmp_path):
    folder, media = s2
    shutil.copytree(media, tmp_path / "Tra")
    _, failed = run(folder, tmp_path / "S3", [media, tmp_path / "Tra"], CMD, execute=events([]))
    assert len(failed) == 2 and all("birden çok" in e for e in failed.values())
