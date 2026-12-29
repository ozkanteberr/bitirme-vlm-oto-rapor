"""Ç17: rapor videoları için istem seçimi (API yok)."""
import csv
import json
from pathlib import Path

import pytest

from src.captioning import report_trial as rt
from src.captioning.dataset import ROOT, read_ids
from src.common.config import load_config
from src.eval.hallucination import ERRORS, FIELDS, write_csv

CONFIGS = [ROOT / f"configs/captioning_rapor_{k}.yaml" for k in "abc"]


def row(pid, errors, **change):
    return {"prompt_id": pid, "complete": True, "markdown": 0, "median_sentences": 4, "median_words": 35,
            "dependent": 0, "errors": errors, **change}


def test_rule():
    bad = [row("yarim", 0, complete=False), row("liste", 0, markdown=1), row("kisa", 0, median_words=8),
           row("tek", 0, median_sentences=1)]
    assert rt.choose(bad) is None
    assert rt.choose([*bad, row("a", 9), row("b", 5)]) == "b"
    assert rt.choose([row("a", 5, dependent=6), row("b", 7, dependent=1)]) == "b"  # 2 hata: eşit sayılır
    assert rt.choose([row("a", 5, dependent=6), row("b", 8, dependent=1)]) == "a"
    assert rt.choose([row("a", 6), row("b", 5)]) == "b"


def test_dependent_sentences_use_report_rule():
    s = rt.style(["Yolda iki araç var. Bunlardan biri beyaz. Bu görüntü açık."])
    assert (s["sentences"], s["dependent"]) == (3, 1)


def test_videos_are_train_and_avoid_gold_names():
    train = read_ids(ROOT / "data/subsets/capera_train_1473.txt")
    ids = rt.pick_videos(train, 20, 42)
    gold = {g.split("/")[1] for g in (ROOT / "data/subsets/gold_40.txt").read_text(encoding="utf-8").split()}
    assert ids == rt.pick_videos(train, 20, 42) and len(set(ids)) == 20 and set(ids) <= set(train) and not set(ids) & gold


def test_candidates_differ_from_selected_image_prompt_only_in_prompt():
    base = load_config(ROOT / "configs/captioning_kisa_e.yaml")
    for path in CONFIGS:
        cfg = load_config(path)
        assert {k for k in base if base[k] != cfg[k]} == {"prompt_id", "prompt"} and base.keys() == cfg.keys()


def video(path):
    import cv2
    import numpy as np
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for i in range(12):
        out.write(np.full((48, 64, 3), i * 20, np.uint8))
    out.release()
    return path


@pytest.fixture
def trial(tmp_path, monkeypatch):
    clip = video(tmp_path / "v.mp4")
    monkeypatch.setattr(rt, "resolve_media", lambda ids, *_, **k: ({i: clip for i in ids}, {"split": k["split_components"]}))
    answers = {"caption_tr_rapor_a_v1": "Yolda araçlar var. " * 9, "caption_tr_rapor_b_v1": "- Yol var.\n- Araç var.",
               "caption_tr_rapor_c_v1": "Geniş yolda beyaz araç sola doğru gidiyor. " * 4}

    def fake(args, out, attempts):
        rows = [json.loads(x) for x in Path(args[1]).read_text(encoding="utf-8").splitlines()]
        out.mkdir(exist_ok=True)
        (out / "predictions.jsonl").write_text("".join(json.dumps({"id": r["id"], "text_tr": answers[out.name].strip()}) + "\n"
                                                       for r in rows), encoding="utf-8")
        return {"complete": True}, 0
    monkeypatch.setattr(rt, "run_until_complete", fake)
    return tmp_path / "out", ["run", "--configs", *map(str, CONFIGS), "--n", "3", "--out", str(tmp_path / "out")]


def test_peak_hours_stop_before_any_request(trial, monkeypatch):
    out, args = trial
    monkeypatch.setattr(rt, "is_peak", lambda: True)
    assert rt.main(args) == 2 and not out.exists()


def test_dry_run_sends_nothing(trial, monkeypatch, capsys):
    out, args = trial
    monkeypatch.setattr(rt, "is_peak", lambda: True)
    monkeypatch.setattr(rt.batch, "EvrenClient", None)  # istemci kurulursa hata verir
    assert rt.main([*args, "--dry-run"]) == 0
    assert "9 istek" in capsys.readouterr().out and not (out / "isaretleme.csv").exists()


def test_blind_sheet_then_choice(trial, monkeypatch):
    out, args = trial
    monkeypatch.setattr(rt, "is_peak", lambda: False)
    assert rt.main(args) == 0
    text = (out / "isaretleme.csv").read_text(encoding="utf-8-sig")
    assert "rapor_" not in text and len(list((out / "kareler").glob("*.jpg"))) == 3
    key = json.loads((out / "anahtar.json").read_text(encoding="utf-8"))
    assert len(key) == 6 and "caption_tr_rapor_b_v1" not in {k["prompt_id"] for k in key.values()}  # Markdown: elendi
    with pytest.raises(ValueError, match="tam sayı"):
        rt.main(["choose", "--out", str(out), "--annotator", "test"])
    rows = list(csv.DictReader(text.splitlines(), delimiter=";"))
    for r in rows:
        r.update({e: 0 for e in ERRORS})
        if key[r["id"]]["prompt_id"] == "caption_tr_rapor_a_v1":
            r.update(yanlis_sayi=1, hatali_ifade="araçlar")
    (out / "isaretleme.csv").unlink()
    write_csv(out / "isaretleme.csv", rows, FIELDS)
    assert rt.main(args) == 0  # yeniden çalıştırma doldurulmuş tabloyu ezmez
    assert rt.main(["choose", "--out", str(out), "--annotator", "test"]) == 0
    result = json.loads((out / "istem_secimi.json").read_text(encoding="utf-8"))
    assert result["selected"] == "caption_tr_rapor_c_v1" and result["annotator"] == "test"
    assert [r["errors"] for r in result["results"]] == [3, None, 0]
