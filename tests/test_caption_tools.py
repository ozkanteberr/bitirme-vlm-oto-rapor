"""Ç1/Ç5 tablo, Ç1 öneri denetimi, Ç8 hata sayımı ve Ç9 kanıt çıkarma araçları."""
import csv
import json
from pathlib import Path

import pytest

from src.captioning.batch import record_path
from src.captioning.infer import make_evidence
from src.eval import compare_captions, hallucination, reference_review
from src.evidence import export_records


def metrics(path, ref="r1", ids=("a", "b"), bleu=7.9):
    path.write_text(json.dumps({"scores": {"BLEU-4": bleu, "ROUGE-L": 0.27}, "ids": list(ids), "config": {"m": 1},
                                "coverage": {"complete": True},
                                "input_sha256": {"p.jsonl": "x", "x/refs.jsonl": ref, "ids.txt": "i"}}))
    return path


def test_table_requires_same_references(tmp_path):
    a, b, c = (metrics(tmp_path / n, r, bleu=s) for n, r, s in (("a", "r1", 7.85), ("b", "r1", 12), ("c", "r2", 3)))
    rows, protocol = compare_captions.build([("küçük", "VRSBench", a), ("büyük", "VRSBench", b), ("küçük", "RSICD", c)])
    text = compare_captions.markdown(rows, protocol)
    assert "| küçük | VRSBench | 2 | 7,85 | 0,270 | – |" in text and "RSICD referansı" in text
    with pytest.raises(ValueError, match="referans dosyası"):
        compare_captions.build([("küçük", "VRSBench", a), ("büyük", "VRSBench", c)])
    assert compare_captions.parse_run("Qwen3@VRSBench=/x=y/m.json")[2] == Path("/x=y/m.json")


def test_reference_proposals():
    old = "Köprüler karenin alt merkezin yakınında yer alır. Asfalt zemin boş."
    fix = "Köprüler karenin alt orta kısmında yer alır. Apron boş."
    assert reference_review.classify(old, fix, fix)[0] == "uygulanmış"
    assert reference_review.classify(old, fix, old)[0] == "hâlâ geçerli"
    status, left = reference_review.classify(old, fix, "Köprüler karenin alt orta kısmında yer alır. Asfalt zemin boş.")
    assert status == "kısmen geçerli" and len(left) == 1 and "Asfalt" in left[0]
    assert reference_review.classify(old, fix, "İki köprü alttadır. Apron boştur.")[0].startswith("metin değişmiş")


def make_run(root, ids, model="qwen3-vl-30b"):
    (root / "records").mkdir(parents=True)
    manifest = []
    for sid in ids:
        ev = make_evidence(Path(sid), "video", "capera", {"width": 64, "height": 48, "fps": 5.0, "n_frames": 10,
                           "duration_s": 2.0}, {"mode": "native"}, f"{sid} betimi", model, {"prompt_id": "p"}, "c", "r")
        record_path(root, sid).write_text(json.dumps({"id": sid, "text_tr": f"{sid} betimi", "evidence": ev}), encoding="utf-8")
        manifest.append({"id": sid, "dataset": "capera", "path": f"/m/{sid}"})
    (root / "experiment.json").write_text(json.dumps({"manifest": manifest}))
    (root / "summary.json").write_text(json.dumps({"complete": True}))
    (root / "predictions.jsonl").write_text("".join(json.dumps({"id": s, "text_tr": f"{s} betimi"}) + "\n" for s in ids))
    return root


def test_export_and_unchanged_caption_check(tmp_path):
    run = make_run(tmp_path / "run", ["Fire_001.mp4", "Fire_002.mp4"])
    s2, s3 = tmp_path / "S2", tmp_path / "S3"
    assert export_records.main(["export", "--run", str(run), "--system", "S2", "--out", str(s2)]) == 0
    with pytest.raises(ValueError, match="beklenmeyen model"):
        export_records.export(run, "S1", tmp_path / "S1")
    with pytest.raises(ValueError, match="kaydı yok"):
        export_records.export(run, "S2", tmp_path / "x", ["Fire_009.mp4"])
    s3.mkdir()
    for name in ("Fire_001.json", "Fire_002.json"):
        ev = json.loads((s2 / name).read_text(encoding="utf-8"))
        ev["warnings"].append("olay eklendi")  # başka alan değişebilir
        (s3 / name).write_text(json.dumps(ev), encoding="utf-8")
    assert export_records.main(["check", "--reference", str(s2), str(s3)]) == 0
    ev["caption"]["text_tr"] += "."
    (s3 / name).write_text(json.dumps(ev), encoding="utf-8")
    assert export_records.main(["check", "--reference", str(s2), str(s3)]) == 1



def test_export_joins_image_and_video_runs(tmp_path):
    images = make_run(tmp_path / "goruntu", ["Yol_1.png", "Yol_2.png"], "resnet50-transformer")
    videos = make_run(tmp_path / "video", ["Fire_001.mp4"], "resnet50-transformer")
    ids = tmp_path / "ids.txt"
    ids.write_text("capera/Yol_1.png\ncapera/Fire_001.mp4\n", encoding="utf-8")  # gold_40 biçimi: veri seti ekli
    out = tmp_path / "S1"
    assert export_records.main(["export", "--run", str(images), str(videos), "--system", "S1", "--ids", str(ids),
                                "--out", str(out)]) == 0
    assert {p.name for p in out.glob("*.json")} == {"Yol_1.json", "Fire_001.json", export_records.MANIFEST}
    listing = json.loads((out / export_records.MANIFEST).read_text(encoding="utf-8"))
    assert listing["samples"]["Fire_001.mp4"]["run"] == str(videos) and listing["runs"] == [str(images), str(videos)]
    with pytest.raises(ValueError, match="kaydı yok"):  # başka veri setinin eki sessizce atılmaz
        export_records.export([images, videos], "S1", tmp_path / "x", ["vrsbench/Fire_001.mp4"])
    again = make_run(tmp_path / "yeniden", ["Fire_001.mp4"], "resnet50-transformer")
    with pytest.raises(ValueError, match="iki koşuda da var"):
        export_records.export([videos, again], "S1", tmp_path / "y")
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


def test_error_review_roundtrip(tmp_path):
    run = make_run(tmp_path / "run", [f"Fire_{i:03d}.mp4" for i in range(10)])
    out = tmp_path / "inceleme"
    assert hallucination.main(["sample", "--run", f"{run}:4", "--out", str(out)]) == 0
    with pytest.raises(ValueError, match="tam sayı"):  # boş hücre sıfır sayılmaz
        hallucination.read_sheet(out / "isaretleme_1.csv")
    for k, wrong in ((1, {0, 1}), (2, {0})):
        path = out / f"isaretleme_{k}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter=";"))
        for i, row in enumerate(rows):
            row.update({e: 0 for e in hallucination.ERRORS})
            if i in wrong:
                row.update(yanlis_sayi=2, hatali_ifade="üç araç")
        path.unlink()
        hallucination.write_csv(path, rows, hallucination.FIELDS)
    result = hallucination.summarize(*(hallucination.read_sheet(out / f"isaretleme_{k}.csv") for k in (1, 2)))
    count = next(r for r in result["errors"] if r["key"] == "yanlis_sayi")
    assert (count["errors"], count["captions"], count["agreement"], count["kappa"]) == (4, 2, 0.75, 0.5)
    assert result["captions_without_error"] == 2 and len(count["examples"]) == 2


def test_peak_hours_use_turkish_time(monkeypatch):
    import datetime as dt
    from src.evren import client

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return dt.datetime(2026, 12, 23, 7, 0, tzinfo=dt.timezone.utc).astimezone(tz)  # TR 10:00, Colab 07:00
    monkeypatch.setattr(client.dt, "datetime", Clock)
    assert client.is_peak()


def test_token_estimate_sums_sessions(tmp_path):
    from src.captioning.estimate import estimate
    for k, n in enumerate((2, 3)):
        (tmp_path / f"session_{k}.json").write_text(json.dumps({"usage_this_session": {
            "prompt_tokens": 100 * n, "completion_tokens": 10 * n, "requests": n}}))
    (tmp_path / "predictions.jsonl").write_text("{}\n" * 5)
    assert estimate(tmp_path, 500)["estimated"] == {"prompt_tokens": 50000, "completion_tokens": 5000, "requests": 500}


def test_single_video_uses_test_split_and_limits(tmp_path):
    import zipfile
    import cv2
    import numpy as np
    from src.captioning.single_video import extract
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as z:
        for split, frames in (("Tra", 5), ("Test", 10)):
            p = tmp_path / f"{split}.mp4"
            w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
            [w.write(np.zeros((48, 64, 3), np.uint8)) for _ in range(frames)]
            w.release()
            z.write(p, f"Videos/{split}/Cycling/Cycling_021 .mp4")
    paths = {"local_cache": str(tmp_path / "c"), "datasets": {"capera": {"videos_zip": str(tmp_path / "e.zip"),
             "media_splits": {"test": ["Test"]}}}}
    limits = {"max_video_duration_s": 16, "max_video_bytes": 10**7, "max_video_pixels": 921600}
    dest, report = extract("Cycling_021.mp4", paths, limits, tmp_path / "out")
    assert dest.name == "Cycling_021.mp4" and report["n_frames"] == 10
    with pytest.raises(ValueError, match="sınırını aşıyor"):
        extract("Cycling_021.mp4", paths, {**limits, "max_video_duration_s": 1}, tmp_path / "out")
    with pytest.raises(ValueError, match="değerlendirme kümesinde"):
        extract("Baseball_004.mp4", paths, limits, tmp_path / "out")


def test_wilson_interval():
    low, high = hallucination.wilson(27, 50)
    assert round(low, 2) == 0.40 and round(high, 2) == 0.67
    assert hallucination.wilson(0, 10)[0] == 0
