"""BoT-SORT ve SORT'un ortak aramada doğru çalıştığı (src/tracking/tune.py, src/tracking/sort.py)."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.common.config import load_config
from src.tracking import tune
from src.tracking.sort import Sort
from src.tracking.tune import Dets, choose, run_offline, tracker_space

ROOT = Path(__file__).resolve().parents[1]
TUNE = load_config(ROOT / "configs/tracking.yaml")["tune"]


def params(name, **over):
    sp = tracker_space(TUNE, name)
    return {**sp["fixed"], **sp["default"], **over}


def dets(*boxes, conf=0.9, cls=3):
    b = np.array(boxes, np.float32).reshape(-1, 4)
    return Dets(b, np.full(len(b), conf, np.float32), np.full(len(b), cls, np.float32))


def moving_scene(n=24, step=9, size=(240, 320)):
    """Kamera sağa kayar: dokulu zemin ve duran kutular görüntüde sola gider."""
    cv2 = pytest.importorskip("cv2")
    ground = np.random.default_rng(0).integers(0, 255, (size[0], size[1] + n * step, 3), np.uint8)
    ground = cv2.GaussianBlur(ground, (7, 7), 0)
    images = [ground[:, step * i:step * i + size[1]].copy() for i in range(n)]
    frames = []
    for i in range(n):
        x = np.array([260., 285., 300.]) - step * i
        boxes = np.stack([x, [60, 60, 150], x + 12, [72, 72, 162]], 1)
        frames.append(dets(*boxes[x > 0]))
    return images, frames


@pytest.fixture
def scene(tmp_path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("ultralytics")
    images, frames = moving_scene()
    for i, im in enumerate(images):
        cv2.imwrite(str(tmp_path / f"{i:04d}.png"), im)
    return tmp_path, images, frames


def test_saved_motion_equals_reading_the_images_every_time(scene):
    source, images, frames = scene
    p = params("botsort")
    warps = tune.camera_warps(source, p["gmc_method"])
    assert len(warps) == len(images) and np.allclose([w[0, 2] for w in warps[1:]], -9, atol=0.5)
    direct = tune.make_tracker(p, 30.0)              # ultralytics'in kendi yolu: her karede görüntü verilir
    expected = [np.asarray(direct.update(d, im)).reshape(-1, 8)[:, :5] for d, im in zip(frames, images)]
    got = run_offline(frames, p, 30.0, 10, warps)
    want = [(f, int(r[4]), *r[:4]) for f, rows in enumerate(expected) for r in rows]
    assert len(got) == len(want) > 30
    assert np.allclose([(o.frame, o.track_id, *o.bbox) for o in got], want, atol=1e-4)


def test_camera_motion_keeps_identities_that_are_lost_without_it(scene):
    source, _, frames = scene
    p = params("botsort")
    with_motion = run_offline(frames, p, 30.0, 10, tune.camera_warps(source, p["gmc_method"]))
    without = run_offline(frames, p, 30.0, 10, [np.eye(2, 3)] * len(frames))
    assert len({o.track_id for o in with_motion}) == 3
    assert len(with_motion) > len(without)


def test_botsort_refuses_missing_motion_and_appearance_model():
    pytest.importorskip("ultralytics")
    frames = [dets([0, 0, 10, 10])] * 3
    for motion in (None, [np.eye(2, 3)] * 2):
        with pytest.raises(ValueError, match="kamera hareketi"):
            run_offline(frames, params("botsort"), 30.0, 10, motion)
    with pytest.raises(ValueError, match="with_reid"):
        tune.make_tracker(params("botsort", with_reid=True), 30.0)
    with pytest.raises(ValueError, match="Bilinmeyen"):
        tune.make_tracker({"tracker_type": "yok"}, 30.0)


def test_botsort_stops_if_library_ignores_the_motion(monkeypatch):
    bot = pytest.importorskip("ultralytics.trackers.bot_sort")
    monkeypatch.setattr(bot.BOTSORT, "_pre_first_associate", lambda *a: None, raising=False)
    with pytest.raises(RuntimeError, match="sürümü"):
        run_offline([dets([0, 0, 10, 10])] * 3, params("botsort"), 30.0, 10, [np.eye(2, 3)] * 3)


# ---------------------------------------------------------------- SORT
def sort_ids(frames, **over):
    obs = run_offline(frames, params("sort", conf=0.5, **over), 30.0, 10)
    return [(o.frame, o.track_id) for o in obs]


def test_sort_follows_two_crossing_objects():
    frames = [dets([10 + 6 * f, 50, 50 + 6 * f, 80], [250 - 6 * f, 74, 290 - 6 * f, 104]) for f in range(35)]
    obs = run_offline(frames, params("sort"), 30.0, 10)
    assert len({o.track_id for o in obs}) == 2 and len(obs) == 70
    right = [o.bbox[0] for o in obs if o.track_id == obs[0].track_id]
    assert all(b > a for a, b in zip(right, right[1:])) or all(b < a for a, b in zip(right, right[1:]))


def test_sort_box_settles_on_a_steady_object():
    out = [Sort(5, 0, 0.3)]
    for f in range(30):
        row = out[0].update(dets([10 + 3 * f, 20, 40 + 3 * f, 60]))[0]
    assert np.allclose(row[:4], [97, 20, 127, 60], atol=0.5) and row[4:].tolist() == pytest.approx([1, 0.9, 3])


def test_sort_waits_max_age_frames_for_a_lost_object():
    box = [100, 100, 140, 140]
    def frames(gap):
        return [dets(box)] * 10 + [dets()] * gap + [dets(box)] * 10
    assert {i for _, i in sort_ids(frames(4), max_age=5)} == {1}
    assert {i for _, i in sort_ids(frames(5), max_age=5)} == {1}
    assert {i for _, i in sort_ids(frames(6), max_age=5)} == {1, 2}


def test_sort_reports_a_new_object_after_min_hits():
    late = [dets([0, 0, 40, 40])] * 10 + [dets([0, 0, 40, 40], [200, 200, 240, 240])] * 10
    seen = sort_ids(late, min_hits=3)
    assert min(f for f, i in seen if i == 1) == 0        # videonun başında beklenmez
    assert min(f for f, i in seen if i == 2) == 13       # ilk görüldüğü 10. kareden sonra 3 eşleşme
    assert min(f for f, i in sort_ids(late, min_hits=1) if i == 2) == 11


def test_sort_needs_enough_overlap_and_ignores_bad_boxes():
    jump = [dets([0, 0, 40, 40])] * 5 + [dets([20, 0, 60, 40])] * 5   # örtüşme 1/3
    assert len({i for _, i in sort_ids(jump, iou_threshold=0.2, min_hits=1)}) == 1
    assert len({i for _, i in sort_ids(jump, iou_threshold=0.5, min_hits=1)}) == 2
    t = Sort()
    assert t.update(dets()).shape == (0, 7)
    assert t.update(dets([10, 10, 10, 40], [5, 5, 25, 25])).shape == (1, 7)   # eni sıfır kutu atılır


def test_sort_survives_a_shrinking_object():
    t = Sort(30, 1, 0.1)
    for f in range(12):
        s = 60 * 0.6 ** f + 2
        t.update(dets([100 - s, 100 - s, 100 + s, 100 + s]))
    for _ in range(30):
        assert np.isfinite(t.update(dets())).all() and np.isfinite(t.x).all()


def test_evidence_names_our_own_sort():
    from src.tracking.track import build_evidence
    cfg, det = load_config(ROOT / "configs/tracking.yaml"), load_config(ROOT / "configs/detection.yaml")
    info = {"width": 100, "height": 100, "fps": 30.0, "n_frames": 3}
    def version(tracker):
        ev = build_evidence([], info, {**cfg, "tracker": tracker}, det, source_id="x", dataset="other", path="p", config_path="c")
        return next(m["version"] for m in ev["modules"] if m["name"] == "tracking")
    assert version("configs/trackers/sort_ayarli.yaml") == "src/tracking/sort.py"
    assert version("configs/trackers/bytetrack_ayarli.yaml") == version("botsort.yaml") == "ultralytics"


# ---------------------------------------------------------------- arama
def test_bytetrack_space_is_the_shared_one_and_botsort_uses_the_same_grid():
    byte, bot, sort = (tracker_space(TUNE, n) for n in ("bytetrack", "botsort", "sort"))
    assert byte["stage1"] == bot["stage1"] == TUNE["stage1"] and byte["default"] == bot["default"] == TUNE["default"]
    assert byte["fixed"] == {"tracker_type": "bytetrack"} and bot["fixed"]["with_reid"] is False
    assert set(sort["stage1"]) | set(sort["stage2"]) == {"conf", *tune.KEYS["sort"]}
    for sp in (byte, bot, sort):                          # varsayılan ayar da ızgarada aranabilir bir takipçi kurmalı
        assert set(sp["default"]) >= {"conf", "nms_iou", "min_track_frames", "count_score_threshold"}


def test_botsort_defaults_match_the_library():
    root = Path(pytest.importorskip("ultralytics").__file__).parent
    lib, ours = load_config(root / "cfg/trackers/botsort.yaml"), params("botsort")
    assert {k: ours[k] for k in lib if k != "model"} == {k: v for k, v in lib.items() if k != "model"}


def result(idf1, *per_seq, mota=0.5):
    return {"idf1": idf1, "mota": mota, "idf1_dizi": dict(zip("abc", per_seq))}


def test_choose_changes_tracker_only_when_most_sequences_agree():
    byte = result(0.60, 0.6, 0.6, 0.6)
    assert choose({"bytetrack": byte, "botsort": result(0.65, 0.9, 0.5, 0.5)}) == "bytetrack"   # tek dizi sürüklüyor
    assert choose({"bytetrack": byte, "botsort": result(0.62, 0.7, 0.7, 0.5)}) == "botsort"
    assert choose({"bytetrack": byte, "botsort": result(0.60, 0.7, 0.7, 0.4)}) == "bytetrack"   # eşitlikte bugünkü
    assert choose({"bytetrack": byte, "botsort": result(0.62, 0.7, 0.7, 0.5), "sort": result(0.63, 0.7, 0.7, 0.6)}) == "sort"


@pytest.mark.parametrize("name", ["bytetrack", "botsort", "sort"])
def test_written_yaml_gives_the_searched_tracker(name, tmp_path):
    pytest.importorskip("ultralytics")
    p = params(name)
    path = tmp_path / "t.yaml"
    path.write_text(tune.tracker_yaml(name, p, tracker_space(TUNE, name)["fixed"]), encoding="utf-8")
    back = load_config(path)
    assert back["tracker_type"] == name and all(back[k] == p[k] for k in tune.KEYS[name])
    tune.make_tracker(back, 30.0)


@pytest.mark.parametrize("name", ["botsort", "sort"])
def test_track_command_uses_the_chosen_tracker(name, scene, tmp_path):
    """Seçilen takipçi src.tracking.track içinde de kullanılabilmeli; ultralytics'te SORT yok."""
    torch = pytest.importorskip("torch")
    from src.tracking.track import run_tracker
    source, _, frames = scene

    class Detector:
        def predict(self, **_):
            for d in frames:
                yield SimpleNamespace(boxes=SimpleNamespace(**{k: torch.tensor(getattr(d, k)) for k in ("xyxy", "conf", "cls")}))
    model = Detector()
    if name == "sort":
        model.track = lambda **_: pytest.fail("SORT ultralytics'e verilmemeli")
    path = tmp_path / f"{name}.yaml"
    path.write_text(tune.tracker_yaml(name, params(name), tracker_space(TUNE, name)["fixed"]), encoding="utf-8")
    cfg = {"tracker": str(path), "conf": 0.25, "iou": 0.6, "imgsz": 320}
    assert run_tracker(model, source, cfg)
    with pytest.raises(ValueError, match="bulunamadı"):
        run_tracker(Detector(), source, {**cfg, "tracker": "yok.yaml"})


@pytest.fixture
def small_search(tmp_path, monkeypatch, scene):
    """İki dizilik sahte VisDrone; tespit yerine gerçek kutular, küçük ızgara."""
    torch, _ = pytest.importorskip("torch"), pytest.importorskip("motmetrics")
    import yaml
    source, _, frames = scene
    split = tmp_path / "split"
    (split / "annotations").mkdir(parents=True)
    for seq in ("dizi_a", "dizi_b"):
        (split / "sequences" / seq).mkdir(parents=True)
        for f in source.glob("*.png"):
            (split / "sequences" / seq / f.name).write_bytes(f.read_bytes())
        (split / "annotations" / f"{seq}.txt").write_text("\n".join(
            f"{i + 1},{k + 1},{int(b[0])},{int(b[1])},12,12,1,4,0,0" for i, d in enumerate(frames)
            for k, b in enumerate(d.xyxy)), encoding="utf-8")
    monkeypatch.setattr(tune, "ensure_extracted", lambda *a: split)
    seen = []

    class Detector:
        def predict(self, imgsz, **_):
            seen.append(imgsz)
            for d in frames:
                yield SimpleNamespace(boxes=SimpleNamespace(**{k: torch.tensor(getattr(d, k)) for k in ("xyxy", "conf", "cls")}))
    monkeypatch.setattr("src.detection.centernet.load_detector", lambda w: Detector())
    cfg = load_config(ROOT / "configs/tracking.yaml")
    t = cfg["tune"]
    t["stage1"], t["stage2"], t["nms_iou"] = {"new_track_thresh": [0.25, 0.5]}, {"track_buffer": [30, 60]}, [0.5, 0.6]
    t["trackers"]["sort"].update(stage1={"conf": [0.3, 0.5]}, stage2={"max_age": [1, 5]})
    t["count"] = {"min_track_frames": [1, 5], "count_score_threshold": [0.0]}
    cfg.update(detection=str(ROOT / "configs/detection.yaml"), paths=str(ROOT / "configs/paths.yaml"))
    cfg["eval"]["out_dir"] = str(tmp_path / "out")
    path = tmp_path / "tracking.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return ["--config", str(path), "--weights", "x.pt", "--sequences", "dizi_a", "dizi_b"], tmp_path / "out", seen


def test_whole_search_with_three_trackers(small_search):
    args, out, seen = small_search
    assert tune.main([*args, "--trackers", "bytetrack", "botsort", "sort", "--tag", "uc", "--imgsz", "1280"]) == 0
    run = next(out.glob("*_ayar_uc"))
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert set(seen) == {1280} and len(seen) == 4          # NMS adayı x dizi: takipçi sayısı tespiti çoğaltmaz
    assert set(m["trackers"]) == {"bytetrack", "botsort", "sort"} and m["chosen"] in m["trackers"]
    assert not set(m["tune_sequences"]) & set(m["test_sequences"])
    for name in m["trackers"]:
        assert (run / f"{name}_ayarli.yaml").exists() and (run / f"arama_sayim_{name}.csv").exists()
        rows = list(csv.DictReader(open(run / f"arama_takip_{name}.csv", encoding="utf-8")))
        assert [r["kademe"] for r in rows] == ["1", "1", "2", "2", "3", "3"]
    assert m["trackers"]["botsort"]["test"]["ayarli"]["idf1"] > 0.9
    summary = list(csv.DictReader(open(run / "ozet.csv", encoding="utf-8")))
    assert len(summary) == 12 and {r["kume"] for r in summary} == {"TUNE", "TEST"}


def test_test_sequences_are_measured_after_every_choice(small_search, monkeypatch):
    args, _, _ = small_search
    calls, real, pick = [], tune.Bench.track, tune.choose
    monkeypatch.setattr(tune.Bench, "track", lambda self, p, n, which: calls.append(tuple(which)) or real(self, p, n, which))
    monkeypatch.setattr(tune, "choose", lambda *a: calls.append("secim") or pick(*a))
    assert tune.main([*args, "--trackers", "bytetrack", "sort"]) == 0
    tune_seqs, test_seqs = tune.split_tune_test(["dizi_a", "dizi_b"], 0.5)
    i = calls.index("secim")
    assert set(calls[:i]) == {tuple(tune_seqs)} and calls[i + 1:] == [tuple(test_seqs)] * 4
