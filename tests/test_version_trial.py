import json
import shutil

import pytest
import yaml
from PIL import Image, ImageDraw

from src.common.config import load_config
from src.detection import version_trial as vt

pytest.importorskip("ultralytics")


@pytest.fixture
def setup(tmp_path):
    """Üç küçük (n boy, rastgele başlangıçlı) modelle uçtan uca kurulum; hiçbir şey indirilmez."""
    from ultralytics import YOLO
    data = tmp_path / "veri"
    for split, n in (("train", 4), ("val", 3)):
        (data / "images" / split).mkdir(parents=True)
        (data / "labels" / split).mkdir(parents=True)
        for i in range(n):
            im = Image.new("RGB", (64, 64))
            ImageDraw.Draw(im).rectangle([16, 16, 48, 48], fill="white")
            im.save(data / "images" / split / f"dizi{i}_0000001.jpg")
            (data / "labels" / split / f"dizi{i}_0000001.txt").write_text(f"{i % 2} 0.5 0.5 0.5 0.5\n")
    (data / "data.yaml").write_text(yaml.safe_dump({"path": str(data), "train": "images/train", "val": "images/val",
                                                    "names": {0: "car", 1: "bus"}}))
    (data / "stats.json").write_text(json.dumps({"train": {"sequences": 50}, "val": {"sequences": 6}}))
    detection = tmp_path / "detection.yaml"
    detection.write_text(yaml.safe_dump({"convert": {"out_dir": str(data)}, "classes": [{"name": "car"}, {"name": "bus"}]}))
    cfg = load_config("configs/yolo_surum.yaml")
    cfg.update(detection=str(detection), versions={"yolo11m": "yolo11n.pt", "yolo26m": "yolo26n.pt"}, seeds=[42])
    cfg["train"].update(epochs=2, patience=2, imgsz=64, batch=2, close_mosaic=1, workers=0)
    import ultralytics
    cfg["ultralytics"] = ultralytics.__version__
    config = tmp_path / "surum.yaml"
    config.write_text(yaml.safe_dump(cfg))
    start = tmp_path / "is" / "baslangic"
    start.mkdir(parents=True)
    for name in ("yolo11n", "yolo26n"):
        YOLO(f"{name}.yaml").save(start / f"{name}.pt")
    return {"args": ["--config", str(config), "--work", str(tmp_path / "is"), "--out", str(tmp_path / "cikti")],
            "out": tmp_path / "cikti", "work": tmp_path / "is", "data": data}


def test_end_to_end_resume_and_skip(setup, monkeypatch):
    out, name = setup["out"], "yolo11m_tohum42"
    real = vt.copy_atomic

    def stop_after_first_epoch(src, dst):
        real(src, dst)
        if dst == out / "suren" / name / "last.pt":
            raise KeyboardInterrupt

    monkeypatch.setattr(vt, "copy_atomic", stop_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        vt.main(setup["args"])
    monkeypatch.setattr(vt, "copy_atomic", real)
    shutil.rmtree(setup["work"] / name)  # yeni Colab oturumu: yerel disk boş
    assert vt.main(setup["args"]) == 0

    result = json.loads((out / "surumler.json").read_text(encoding="utf-8"))
    first, second = result["runs"]["yolo11m"][0], result["runs"]["yolo26m"][0]
    assert first["resumed_from"] == 1 and second["resumed_from"] == 0
    assert set(first["classes"]) == {"tum", "car", "bus"}
    assert (out / "agirliklar" / name / "best.pt").exists() and not (out / "suren" / name).exists()
    assert len((out / "agirliklar" / name / "results.csv").read_text().splitlines()) == 3  # başlık + 2 tur
    assert "Ayar aramasına geçen" in (out / "surumler.md").read_text(encoding="utf-8")

    monkeypatch.setattr(vt, "fit", lambda *a, **k: pytest.fail("bitmiş eğitim yeniden çalıştı"))
    assert vt.main(setup["args"]) == 0
    with pytest.raises(ValueError, match="farklı"):  # başka ayarla aynı klasöre yazılmaz
        vt.main([*setup["args"], "--batch", "1"])


def test_all_epochs_done_but_not_scored(setup, monkeypatch):
    """Oturum, son turdan sonra puanlamadan önce kapanırsa eğitim yinelenmez."""
    out, name = setup["out"], "yolo11m_tohum42"
    monkeypatch.setattr(vt, "score_weights", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        vt.main(setup["args"])
    assert (out / "suren" / name / "last.pt").exists()
    monkeypatch.undo()
    real = vt.fit
    trained = []
    monkeypatch.setattr(vt, "fit", lambda m, s, run_dir, *a, **k: trained.append(run_dir.name) or real(m, s, run_dir, *a, **k))
    assert vt.main(setup["args"]) == 0
    assert trained == ["yolo26m_tohum42"]


def test_missing_drive_copy_does_not_stop_the_queue(setup, monkeypatch):
    """Drive yarım kaydın klasörünü göstermezse puan yine yazılır ve sıradaki eğitime geçilir."""
    out, name = setup["out"], "yolo11m_tohum42"
    real = vt.score_weights

    def folder_vanishes(*a):
        shutil.rmtree(out / "suren" / name, ignore_errors=True)
        return real(*a)

    monkeypatch.setattr(vt, "score_weights", folder_vanishes)
    assert vt.main(setup["args"]) == 0
    assert {p.stem for p in (out / "denemeler").iterdir()} == {name, "yolo26m_tohum42"}


def test_smaller_batch_is_not_silent(setup, monkeypatch):
    from ultralytics.engine.trainer import BaseTrainer
    original = BaseTrainer.run_callbacks

    def shrink(self, event):
        if event == "on_train_batch_start":
            self.batch_size = 1  # ultralytics'in bellek hatasından sonra yaptığı
        original(self, event)

    monkeypatch.setattr(BaseTrainer, "run_callbacks", shrink)
    with pytest.raises(MemoryError, match="--batch 1"):
        vt.main([*setup["args"], "--probe"])


def test_probe_reports_every_version(setup, monkeypatch):
    monkeypatch.setattr(vt, "PROBE_FRACTION", 0.5)
    assert vt.main([*setup["args"], "--probe"]) == 0
    rows = json.loads((setup["out"] / "deneme_batch2.json").read_text(encoding="utf-8"))
    assert set(rows) == {"yolo11m", "yolo26m"} and all(r["minutes"] > 0 for r in rows.values())
    assert not (setup["out"] / "surumler.json").exists()


def test_guards(setup):
    stats = setup["data"] / "stats.json"
    stats.write_text(json.dumps({"train": {"sequences": 56}, "val": {"sequences": 7}}))
    with pytest.raises(ValueError, match="visdrone_train"):
        vt.main(setup["args"])
    before = vt.data_fingerprint(setup["data"])
    label = next((setup["data"] / "labels/val").glob("*.txt"))
    label.write_text("0 0.5 0.5 0.4 0.5\n")
    assert vt.data_fingerprint(setup["data"]) != before


def test_decision_needs_gain_above_seed_spread():
    scores = {"yolo11m": [0.250, 0.246, 0.254], "yolo12m": [0.240, 0.241, 0.239], "yolo26m": [0.255, 0.251, 0.256]}
    d = vt.decide(scores, "yolo11m")
    assert d["next_stage"] == ["yolo26m", "yolo11m"] and not d["against_baseline"]["yolo26m"]["better"]
    scores["yolo26m"] = [0.270, 0.268, 0.272]
    assert vt.decide(scores, "yolo11m")["against_baseline"]["yolo26m"]["better"]
    assert not vt.decide(scores, "yolo11m")["against_baseline"]["yolo12m"]["better"]


def test_real_config_is_fair():
    cfg, det, center = (load_config(f"configs/{n}.yaml") for n in ("yolo_surum", "detection", "centernet"))
    assert cfg["baseline"] in cfg["versions"] and len(set(cfg["seeds"])) == 3
    assert cfg["train"]["imgsz"] == det["train"]["imgsz"] == center["train"]["imgsz"]
    assert cfg["predict"] == center["predict"]
    # ultralytics'in optimizer=auto kuralı: AdamW, 0,002 * 5 / (4 + sınıf sayısı)
    assert cfg["train"]["lr0"] == round(0.002 * 5 / (4 + len(det["classes"])), 6)
