import json
from argparse import Namespace

import pytest
import yaml
from test_version_trial import setup  # noqa: F401  (küçük modelli kurulum)

from src.common.config import load_config
from src.detection import final_trial as ft
from src.detection import hyper_trial as ht
from src.detection import version_trial as vt

CFG = load_config("configs/yolo_tam.yaml")
SEARCH = load_config(CFG["search"])
BASE = load_config(SEARCH["base"])
SEEDS = [42, 43, 44]


def put(folder, name, cfg, version, seed, score, sha="veri"):
    path = folder / "denemeler" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "identity": vt.make_identity(cfg, version, seed, sha), "map50_95": score, "map50": score, "inference_ms": 10.0,
        "device": "T4", "checkpoint_sha256": name, "classes": {c: {"map50_95": score} for c in ("tum", "pedestrian")}}),
        encoding="utf-8")


class Drive:
    def __init__(self, root):
        self.out, self.search, self.base = root / "yolo_tam", root / "yolo_ayar", root / "yolo_surum"
        self.argv = ["--out", str(self.out), "--search-out", str(self.search), "--base-out", str(self.base)]
        self.plan = ft.Plan(Namespace(config="configs/yolo_tam.yaml", out=self.out, search_out=self.search, base_out=self.base))

    def choose(self, version, trial, scores=(0.260, 0.262, 0.264)):
        cfg = BASE if trial == ft.CURRENT else ht.trial_config(BASE, SEARCH["trials"][trial])
        self.search.mkdir(exist_ok=True)
        (self.search / "karar.json").write_text(json.dumps({"version": version, "trial": trial, "train": cfg["train"]}))
        for s, x in zip(SEEDS, scores, strict=True):
            if trial == ft.CURRENT:
                put(self.base, f"{version}_tohum{s}", cfg, version, s, x)
            else:
                put(self.search, ht.run_name(version, trial, s), cfg, version, s, x)

    def finish(self, stage, scores):
        """Aşamadaki eğitimleri bitmiş sayar; scores: aday sırasına göre üçer puan."""
        for i, s in enumerate(SEEDS):
            for (name, version, cfg), values in zip(self.plan.runs(stage, s), scores, strict=True):
                put(self.out, name, cfg, version, s, values[i])

    def read(self, name):
        return json.loads((self.out / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def drive(tmp_path):
    return Drive(tmp_path)


def test_config_changes_only_what_the_rules_say(drive):
    assert sorted(CFG["kisiler"].values()) == BASE["seeds"] == SEEDS
    drive.choose("yolo26m", "olcek")
    chosen = drive.plan.chosen()[2]
    version, sizes = drive.plan.size_configs()
    assert version == "yolo26m" and list(sizes) == ["1280", "p2"]
    assert sizes["1280"]["train"] == {**chosen["train"], "imgsz": 1280} and sizes["1280"]["versions"] == BASE["versions"]
    assert sizes["p2"]["train"] == chosen["train"] and sizes["p2"]["versions"]["yolo26m"] == "yolo26m-p2.pt"
    version, full = drive.plan.baseline()
    assert version == "yolo11m" and full["train"] == {**BASE["train"], "epochs": 20, "patience": 20, "close_mosaic": 10}


def test_baseline_needs_no_decision_but_the_rest_waits(drive):
    assert [n for s in SEEDS for n, _, _ in drive.plan.runs("temel", s)] == [f"tam_temel_tohum{s}" for s in SEEDS]
    with pytest.raises(SystemExit, match="karar.json yok"):
        drive.plan.runs("boyut", 42)
    drive.choose("yolo26m", "olcek")
    with pytest.raises(SystemExit, match="boyut.json yok"):
        drive.plan.runs("secilen", 42)
    with pytest.raises(SystemExit, match="henüz bitmedi"):
        ft.main(["boyut-karar", *drive.argv])


@pytest.mark.parametrize("scores,chosen", [
    (([0.300, 0.301, 0.302], [0.310, 0.311, 0.312]), "p2"),      # ikisi de geçer, yüksek olan
    (([0.300, 0.301, 0.302], [0.250, 0.320, 0.360]), "1280"),    # P2'nin ortalaması yüksek ama oynaması kazançtan büyük
    (([0.263, 0.264, 0.265], [0.200, 0.200, 0.200]), "960")])    # kazanç gösterilemedi
def test_size_decision(drive, scores, chosen):
    drive.choose("yolo26m", "olcek")
    drive.finish("boyut", scores)
    assert ft.main(["boyut-karar", *drive.argv]) == 0
    assert drive.read("boyut")["chosen"] == chosen
    version, cfg = drive.plan.final()
    assert version == "yolo26m" and cfg["train"]["epochs"] == 20 and cfg["train"]["scale"] == 0.9
    assert cfg["train"]["imgsz"] == (1280 if chosen == "1280" else 960)
    assert cfg["versions"]["yolo26m"] == ("yolo26m-p2.pt" if chosen == "p2" else "yolo26m.pt")
    assert "| pedestrian |" in (drive.out / "boyut.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("new,kept,run", [
    ([0.300, 0.310, 0.305], "secilen", "tam_secilen_tohum43"), ([0.250, 0.260, 0.240], "temel", "tam_temel_tohum44")])
def test_final_decision_keeps_baseline_unless_better(drive, new, kept, run):
    drive.choose("yolo26m", ft.CURRENT)
    drive.finish("boyut", ([0.2, 0.2, 0.2], [0.2, 0.2, 0.2]))
    ft.main(["boyut-karar", *drive.argv])
    drive.finish("temel", ([0.240, 0.245, 0.250],))
    with pytest.raises(SystemExit, match="tam_secilen_tohum42 henüz bitmedi"):
        ft.main(["karar", *drive.argv])
    drive.finish("secilen", (new,))
    assert ft.main(["karar", *drive.argv]) == 0
    d = drive.read("son")
    assert (d["kept"], d["run"], d["weights"]) == (kept, run, f"agirliklar/{run}/best.pt")


def test_same_model_is_not_trained_twice(drive):
    drive.choose("yolo11m", ft.CURRENT)
    assert list(drive.plan.size_configs()[1]) == ["1280"]  # P2 yalnızca YOLO26'da
    drive.finish("boyut", ([0.2, 0.2, 0.2],))
    ft.main(["boyut-karar", *drive.argv])
    assert drive.plan.runs("secilen", 42) == []
    drive.finish("temel", ([0.240, 0.245, 0.243],))
    ft.main(["karar", *drive.argv])
    assert drive.read("son")["run"] == "tam_temel_tohum43"


def test_changed_settings_or_other_data_stop(drive):
    drive.choose("yolo26m", "olcek")
    path = drive.search / "karar.json"
    good = path.read_text()
    path.write_text(json.dumps({**json.loads(good), "train": BASE["train"]}))
    with pytest.raises(ValueError, match="uyuşmuyor"):
        drive.plan.runs("boyut", 42)
    path.write_text(good)
    drive.finish("boyut", ([0.3, 0.3, 0.3], [0.3, 0.3, 0.3]))
    put(drive.out, "yolo26m_1280_tohum42", drive.plan.size_configs()[1]["1280"], "yolo26m", 42, 0.3, sha="baska")
    with pytest.raises(ValueError, match="aynı veriyle"):
        ft.main(["boyut-karar", *drive.argv])


@pytest.fixture
def small(setup, tmp_path):  # noqa: F811
    """Küçük modellerle uçtan uca düzen; P2 için kütüphanenin n boy tanımı."""
    surum = tmp_path / "surum.yaml"
    base = {**load_config(surum), "seeds": SEEDS}
    surum.write_text(yaml.safe_dump(base), encoding="utf-8")
    (tmp_path / "ayar.yaml").write_text(yaml.safe_dump({**SEARCH, "base": str(surum)}), encoding="utf-8")
    cfg = {**CFG, "search": str(tmp_path / "ayar.yaml"), "imgsz": 96, "p2": {"yolo26m": "yolo26n-p2.yaml"},
           "full": {"epochs": 3, "patience": 3, "close_mosaic": 1}}
    (tmp_path / "tam.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    d = Drive(tmp_path)
    sha = vt.data_fingerprint(setup["data"])
    for v in base["versions"]:
        for s in SEEDS:
            put(d.base, f"{v}_tohum{s}", base, v, s, 0.1, sha=sha)
    d.search.mkdir()
    (d.search / "karar.json").write_text(json.dumps({"version": "yolo26m", "trial": ft.CURRENT, "train": base["train"]}))
    d.argv += ["--config", str(tmp_path / "tam.yaml"), "--work", str(setup["work"])]
    return d


def test_real_size_and_p2_training(small, setup):  # noqa: F811
    assert ft.main(["boyut", "--kisi", "eyup", *small.argv]) == 0
    rows = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (small.out / "denemeler").glob("*.json")}
    assert set(rows) == {"yolo26m_96_tohum43", "yolo26m_p2_tohum43"}
    assert rows["yolo26m_p2_tohum43"]["identity"]["weights"] == "yolo26m-p2.pt"
    from ultralytics import YOLO
    strides = {n: len(YOLO(str(small.out / "agirliklar" / n / "best.pt")).model.stride) for n in rows}
    assert strides == {"yolo26m_96_tohum43": 3, "yolo26m_p2_tohum43": 4}
    used = yaml.safe_load((setup["work"] / "yolo26m_96_tohum43" / "args.yaml").read_text(encoding="utf-8"))
    assert used["imgsz"] == 96 and used["seed"] == 43


def test_real_baseline_uses_full_schedule(small, setup):  # noqa: F811
    assert ft.main(["temel", "--kisi", "cagatay", *small.argv]) == 0
    used = yaml.safe_load((setup["work"] / "tam_temel_tohum44" / "args.yaml").read_text(encoding="utf-8"))
    assert (used["epochs"], used["close_mosaic"], used["seed"], used["imgsz"]) == (3, 1, 44, 64)
    row = json.loads((small.out / "denemeler/tam_temel_tohum44.json").read_text(encoding="utf-8"))
    assert row["identity"]["version"] == "yolo11m"


def test_memory_check_reports_what_does_not_fit(small, monkeypatch, capsys):
    tried = []

    def probe(a, cfg, data_yaml):
        tried.append((a.out.name, cfg["train"]["imgsz"], list(cfg["versions"].values())))
        if a.out.name.endswith("p2"):
            raise MemoryError("sığmadı")

    monkeypatch.setattr(vt, "probe", probe)
    assert ft.main(["bellek", *small.argv]) == 0
    assert tried == [("yolo26m-96", 96, ["yolo26n.pt"]), ("yolo11m-96", 96, ["yolo11n.pt"]), ("yolo26m-p2", 64, ["yolo26m-p2.pt"])]
    assert "Sığmayan: yolo26m-p2" in capsys.readouterr().out


def test_real_memory_check(small, capsys):
    assert ft.main(["bellek", *small.argv]) == 0
    assert "Bütün adaylar" in capsys.readouterr().out
    assert len(list((small.out / "bellek").glob("*/deneme_batch*.json"))) == 3


def test_p2_start_keeps_pretrained_backbone(tmp_path):
    import torch
    from ultralytics import YOLO
    YOLO("yolo26n.yaml").save(tmp_path / "yolo26n.pt")
    source = YOLO(str(tmp_path / "yolo26n.pt")).model.state_dict()
    first = YOLO(str(ft.build_p2(tmp_path, "yolo26n.pt", "yolo26n-p2.yaml", "yolo26m", 42))).model.state_dict()
    again = YOLO(str(ft.build_p2(tmp_path, "yolo26n.pt", "yolo26n-p2.yaml", "yolo26m", 42))).model.state_dict()
    other = YOLO(str(ft.build_p2(tmp_path, "yolo26n.pt", "yolo26n-p2.yaml", "yolo26m", 43))).model.state_dict()
    backbone = [k for k in source if int(k.split(".")[1]) <= 10]
    assert backbone and all(torch.equal(first[k], source[k]) for k in backbone)
    assert all(torch.equal(first[k], again[k]) for k in first)
    assert any(not torch.equal(first[k], other[k]) for k in first)
