import json
import os
import time
from collections import Counter

import pytest
import yaml
from test_version_trial import setup  # noqa: F401  (küçük modelli kurulum)

from src.common.config import load_config
from src.detection import hyper_trial as ht
from src.detection import version_trial as vt

CFG = load_config("configs/yolo_ayar.yaml")
BASE = load_config(CFG["base"])
VERSION_SCORES = {"yolo11m": [0.242, 0.231, 0.240], "yolo12m": [0.235, 0.236, 0.237], "yolo26m": [0.261, 0.264, 0.262]}


def put(folder, name, cfg, version, seed, score, sha="veri"):
    path = folder / "denemeler" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"identity": vt.make_identity(cfg, version, seed, sha), "map50_95": score}), encoding="utf-8")


def put_versions(folder, scores=VERSION_SCORES):
    for v, values in scores.items():
        for s, x in zip(BASE["seeds"], values, strict=True):
            put(folder, f"{v}_tohum{s}", BASE, v, s, x)


def put_trial(folder, version, trial, seed, score, **kw):
    put(folder, ht.run_name(version, trial, seed), ht.trial_config(BASE, CFG["trials"][trial]), version, seed, score, **kw)


@pytest.fixture
def drive(tmp_path):
    out, base = tmp_path / "yolo_ayar", tmp_path / "yolo_surum"
    put_versions(base)
    return out, base, ["--out", str(out), "--base-out", str(base)]


def test_shares_cover_every_run_once():
    people = {"ozkan", "cagatay", "eyup"}
    shares = {p: ht.search_runs(CFG, p) for p in people}
    assert {p: len(r) for p, r in shares.items()} == {"ozkan": 4, "cagatay": 2, "eyup": 4}
    assert Counter(r for x in shares.values() for r in x) == Counter(ht.search_runs(CFG))
    assert len(set(ht.search_runs(CFG))) == 10
    best = {"yolo26m": "olcek", "yolo11m": "mixup"}
    parts = [r for p in people for r in ht.confirm_runs(CFG, best, p)]
    assert sorted(parts) == sorted(ht.confirm_runs(CFG, best)) and len(set(parts)) == 4


def test_each_trial_changes_one_thing():
    for name, x in CFG["trials"].items():
        new = ht.trial_config(BASE, x)["train"]
        changed = {k for k in new if new[k] != BASE["train"].get(k)}
        assert changed == set(x["train"]) and (len(changed) == 1 or name == "musgd")
    assert CFG["trials"]["musgd"]["train"] == {"optimizer": "MuSGD", "lr0": 0.01}
    with pytest.raises(ValueError, match="Beklenmeyen"):
        ht.trial_config(BASE, {"train": {"lr": 0.1}})


def test_table_then_decision(drive):
    out, _, argv = drive
    runs = ht.search_runs(CFG)
    for i, (v, t, s) in enumerate(runs[:-1]):
        put_trial(out, v, t, s, 0.25 + i / 1000)
    with pytest.raises(SystemExit, match="henüz bitmedi"):
        ht.main(["tablo", *argv])
    put_trial(out, *runs[-1], 0.30)
    with pytest.raises(SystemExit, match="Önce aramanın tablosu"):
        ht.main(["karar", *argv])
    assert ht.main(["tablo", *argv]) == 0
    best = json.loads((out / "arama.json").read_text(encoding="utf-8"))["best"]
    assert best == {"yolo26m": "mixup", "yolo11m": "mixup"}
    assert "| Bugünkü ayar | – | 0.2610 | 0.2420 |" in (out / "arama.md").read_text(encoding="utf-8")

    for s, high, low in ((43, 0.290, 0.236), (44, 0.291, 0.238)):
        put_trial(out, "yolo26m", "mixup", s, high)
        put_trial(out, "yolo11m", "mixup", s, low)   # kazanç tohum oynamasının altında: bugünkü ayar kalır
    assert ht.main(["karar", *argv]) == 0
    d = json.loads((out / "karar.json").read_text(encoding="utf-8"))
    assert (d["version"], d["trial"]) == ("yolo26m", "mixup") and d["train"]["mixup"] == 0.1
    assert d["chosen_trials"]["yolo11m"] == "bugunku" and d["scores"]["yolo11m"] == [0.231, 0.240]


def test_baseline_stays_unless_other_is_better(drive):
    out, _, argv = drive
    put_versions(drive[1], {**VERSION_SCORES, "yolo26m": [0.250, 0.236, 0.243]})
    for v, t, s in ht.search_runs(CFG):
        put_trial(out, v, t, s, 0.2)
    ht.main(["tablo", *argv])
    for v in CFG["versions"]:
        for s in CFG["confirm_seeds"]:
            put_trial(out, v, "hiz_dusuk", s, 0.2)
    ht.main(["karar", *argv])
    d = json.loads((out / "karar.json").read_text(encoding="utf-8"))
    assert (d["version"], d["trial"], d["train"]) == ("yolo11m", "bugunku", BASE["train"])


def test_wrong_finalists_settings_or_data_stop(drive):
    out, base, argv = drive
    for v, t, s in ht.search_runs(CFG):
        put_trial(out, v, t, s, 0.25)
    put_trial(out, "yolo26m", "olcek", 42, 0.25, sha="baska")
    with pytest.raises(ValueError, match="aynı veriyle"):
        ht.main(["tablo", *argv])
    put(out, "yolo26m_olcek_tohum42", BASE, "yolo26m", 42, 0.25)
    with pytest.raises(ValueError, match="beklenenden farklı"):
        ht.main(["tablo", *argv])
    put_versions(base, {**VERSION_SCORES, "yolo12m": [0.3, 0.3, 0.3]})
    with pytest.raises(ValueError, match="ilk ikisi"):
        ht.main(["tablo", *argv])


def test_same_run_in_two_sessions_stops(tmp_path):
    from argparse import Namespace
    a = Namespace(out=tmp_path / "out", work=tmp_path / "is", devral=False)
    ht.check_not_busy(a, "x")
    mirror = a.out / "suren" / "x"
    mirror.mkdir(parents=True)
    (mirror / "kimlik.json").write_text("{}")
    with pytest.raises(SystemExit, match="--devral"):
        ht.check_not_busy(a, "x")
    ht.check_not_busy(Namespace(**{**vars(a), "devral": True}), "x")
    old = time.time() - 60 * (ht.BUSY_MINUTES + 1)
    os.utime(mirror / "kimlik.json", (old, old))
    ht.check_not_busy(a, "x")
    os.utime(mirror / "kimlik.json")
    (a.work / "x").mkdir(parents=True)  # aynı oturum
    ht.check_not_busy(a, "x")


def test_real_training_with_a_share(setup, tmp_path):  # noqa: F811
    """Çağatay'ın payı (MuSGD) küçük modellerle gerçekten eğitilir."""
    surum = tmp_path / "surum.yaml"
    base = load_config(surum)
    cfg = {**CFG, "base": str(surum)}
    ayar = tmp_path / "ayar.yaml"
    ayar.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out, base_out = tmp_path / "yolo_ayar", tmp_path / "yolo_surum"
    argv = ["ara", "--config", str(ayar), "--work", str(setup["work"]), "--out", str(out), "--base-out", str(base_out)]
    with pytest.raises(SystemExit):
        ht.main([*argv, "--kisi", "baskasi"])
    with pytest.raises(FileNotFoundError, match="kısayolu"):
        ht.main([*argv, "--kisi", "cagatay"])
    put(base_out, "yolo26m_tohum42", base, "yolo26m", 42, 0.1, sha="baska")
    with pytest.raises(ValueError, match="verisiyle aynı değil"):
        ht.main([*argv, "--kisi", "cagatay"])
    put(base_out, "yolo26m_tohum42", base, "yolo26m", 42, 0.1, sha=vt.data_fingerprint(setup["data"]))
    assert ht.main([*argv, "--kisi", "cagatay"]) == 0
    done = sorted(p.stem for p in (out / "denemeler").glob("*.json"))
    assert done == ["yolo11m_musgd_tohum42", "yolo26m_musgd_tohum42"]
    row = json.loads((out / "denemeler" / f"{done[1]}.json").read_text(encoding="utf-8"))
    assert row["identity"]["train"]["optimizer"] == "MuSGD" and row["identity"]["train"]["lr0"] == 0.01
    used = yaml.safe_load((setup["work"] / done[1] / "args.yaml").read_text(encoding="utf-8"))
    assert (used["optimizer"], used["lr0"], used["scale"], used["mixup"]) == ("MuSGD", 0.01, 0.5, 0.0)
