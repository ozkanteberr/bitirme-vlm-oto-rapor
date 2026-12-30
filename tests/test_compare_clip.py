import json

import joblib
import numpy as np
import pytest

from src.events import compare_clip as cc
from src.events.common import pool_frames
from src.events.features import feature_path


def test_motion_pooling_sees_order_that_mean_cannot():
    a, b = np.array([1., 0, 0]), np.array([0, 1., 0])
    slow, fast = np.stack([a, a, b, b]), np.stack([a, b, a, b])
    assert np.allclose(pool_frames(slow, 4), pool_frames(fast, 4))
    still = pool_frames(np.stack([a] * 4), 4, "mean_diff")
    assert still.shape == (6,) and not still[3:].any() and pool_frames(fast, 4, "mean_diff")[3:].any()
    with pytest.raises(ValueError):
        pool_frames(slow, 1, "mean_diff")


def test_bootstrap_and_rule():
    from sklearn.metrics import f1_score
    y = np.repeat(np.arange(4), 50)
    old = np.where(np.arange(200) % 3 == 0, (y + 1) % 4, y)
    assert cc.macro_f1(y, old, 4) == pytest.approx(f1_score(y, old, average="macro"))
    d = cc.paired_bootstrap(y, y, old, 4, rounds=200)
    assert d["makro_f1_aralik"][0] > 0 and cc.paired_bootstrap(y, old, old, 4, rounds=50)["makro_f1_aralik"] == [0, 0]
    zero = {"makro_f1_aralik": [-.1, .1]}
    assert cc.recommend({"a": .9, "b": .8}, {"a": d, "b": zero}) == "a"
    assert cc.recommend({"a": .8, "b": .9}, {"a": d, "b": zero}) is None  # çapraz doğrulamada geride kalan önerilmez


def test_whole_comparison_runs(tmp_path, monkeypatch, capsys):
    from sklearn.linear_model import LogisticRegression
    cfg = cc.load_config("configs/events.yaml")
    cfg.update(out_dir=str(tmp_path / "ev"))
    cfg["tune"] = {**cfg["tune"], "C": [1.0, 100.0], "n_frames": [2, 4], "cv_folds": 2, "n_frames_max": 4}
    monkeypatch.setattr(cc, "load_config", lambda p: cfg)
    classes, rng = sorted(cfg["classes"]), np.random.default_rng(0)
    for m, dim in zip(cc.MODELS, (32, 48)):
        centre = rng.normal(size=(25, dim))
        for split, n in (("train", 4), ("test", 2)):
            lab = np.repeat(np.arange(25), n)
            F = centre[lab][:, None] + rng.normal(size=(len(lab), 4, dim)) * .3
            path = feature_path({**cfg, "clip_model": m}, split, True)
            path.parent.mkdir(parents=True, exist_ok=True)
            order = rng.permutation(len(lab))  # dosyalardaki sıra farklı olabilir
            np.savez(path, ids=np.array([f"{classes[c]}_{i:03d}.mp4" for i, c in enumerate(lab)])[order],
                     labels=np.array(classes)[lab][order], feats=F[order])
            if m == cc.MODELS[0] and split == "train":
                clf = LogisticRegression().fit(pool_frames(F, 4), lab)
    joblib.dump({"clf": clf, "classes": classes, "clip_model": cc.MODELS[0], "n_frames": 4, "pooling": "mean"}, tmp_path / "c.joblib")
    assert cc.main(["--current", str(tmp_path / "c.joblib"), "--out", str(tmp_path / "o"), "--no-timing"]) == 0
    r = json.loads((tmp_path / "o/sonuc.json").read_text(encoding="utf-8"))
    assert set(r["test"]) == {"kullandığımız", *cc.MODELS} and r["test"][cc.MODELS[1]]["accuracy"] > .9
    assert "E12 TAMAM" in capsys.readouterr().out
