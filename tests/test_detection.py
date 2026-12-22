from pathlib import Path

from src.common.config import load_config
from src.detection.infer import counts_from_detections, make_detection, merge_into
from src.detection.visdrone import Box, class_maps, keep_box, parse_line, to_yolo_line
from src.detection.visdrone_to_yolo import convert_split
from src.evidence.schema import validate_evidence

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "detection.yaml")
VIS2YOLO, NAMES, NAMES_TR = class_maps(CFG["classes"])


def test_class_map():
    assert len(NAMES) == 10
    assert VIS2YOLO[1] == 0 and NAMES[VIS2YOLO[4]] == "car"
    assert 0 not in VIS2YOLO and 11 not in VIS2YOLO


def test_parse_and_filter():
    b = parse_line("1,3,100,50,20,10,1,4,0,1")
    assert b == Box(1, 3, 100, 50, 20, 10, 1, 4, 0, 1)
    assert keep_box(b, VIS2YOLO)
    assert not keep_box(parse_line("1,3,100,50,20,10,0,4,0,1"), VIS2YOLO)   # score 0: yok say
    assert not keep_box(parse_line("1,-1,100,50,20,10,0,0,0,0"), VIS2YOLO)  # bölge
    assert not keep_box(parse_line("1,3,100,50,20,10,1,11,0,0"), VIS2YOLO)  # diğer
    assert parse_line("") is None


def test_to_yolo_line_clips_to_image():
    b = Box(1, 1, 90, 40, 20, 20, 1, 4, 0, 0)  # sağ kenar 110 > 100
    cls, cx, cy, w, h = to_yolo_line(b, 3, 100, 100).split()
    assert cls == "3"
    assert abs(float(cx) - 0.95) < 1e-6 and abs(float(w) - 0.10) < 1e-6
    assert abs(float(cy) - 0.50) < 1e-6 and abs(float(h) - 0.20) < 1e-6


def test_convert_split(tmp_path):
    from PIL import Image
    split = tmp_path / "VisDrone2019-MOT-val"
    seq = split / "sequences" / "uav_test"
    seq.mkdir(parents=True)
    (split / "annotations").mkdir()
    for f in range(1, 6):
        Image.new("RGB", (200, 100)).save(seq / f"{f:07d}.jpg")
    (split / "annotations" / "uav_test.txt").write_text(
        "1,1,10,10,20,20,1,4,0,0\n1,2,50,50,10,10,1,1,0,0\n1,-1,0,0,50,50,0,0,0,0\n3,1,12,10,20,20,1,4,0,0\n",
        encoding="utf-8")
    out = tmp_path / "yolo"
    st = convert_split(split, out, "val", VIS2YOLO, stride=2, max_occlusion=2, min_box_px=2)
    assert st["frames"] == 3 and st["boxes"] == 3  # kareler 1, 3, 5
    lbl = (out / "labels" / "val" / "uav_test_0000001.txt").read_text().splitlines()
    assert len(lbl) == 2 and lbl[0].startswith("3 ")
    assert (out / "images" / "val" / "uav_test_0000005.jpg").exists()
    assert (out / "labels" / "val" / "uav_test_0000005.txt").read_text() == ""


def test_holdout_sequences_deterministic():
    from src.detection.visdrone_to_yolo import holdout_sequences
    seqs = [f"uav{i:07d}_v" for i in range(56)]
    a = holdout_sequences(seqs, 6)
    assert a == holdout_sequences(list(reversed(seqs)), 6)  # girdi sırası seçimi değiştirmez
    assert len(a) == 6 and set(a) <= set(seqs)
    assert holdout_sequences(seqs[:3], 6) == sorted(seqs[:3])


def test_convert_only_given_sequences(tmp_path):
    from PIL import Image
    split = tmp_path / "VisDrone2019-MOT-train"
    (split / "annotations").mkdir(parents=True)
    for s in ["a", "b"]:
        (split / "sequences" / s).mkdir(parents=True)
        Image.new("RGB", (100, 100)).save(split / "sequences" / s / "0000001.jpg")
        (split / "annotations" / f"{s}.txt").write_text("1,1,10,10,20,20,1,4,0,0\n", encoding="utf-8")
    st = convert_split(split, tmp_path / "y", "val", VIS2YOLO, 1, 2, 2, sequences=["b"])
    assert st["sequences"] == 1
    assert [p.stem for p in (tmp_path / "y" / "labels" / "val").iterdir()] == ["b_0000001"]


def test_ensure_extracted_redoes_partial(tmp_path):
    import zipfile
    from src.detection.visdrone import ensure_extracted
    zp = tmp_path / "VisDrone2019-MOT-train.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("VisDrone2019-MOT-train/sequences/s1/0000001.jpg", b"x")
        z.writestr("VisDrone2019-MOT-train/annotations/s1.txt", "")
    ext = tmp_path / "ext"
    partial = ext / "VisDrone2019-MOT-train" / "sequences" / "yarim"   # durdurulmuş açmadan kalan
    partial.mkdir(parents=True)
    paths = {"datasets": {"visdrone_mot": {"train_zip": str(zp), "val_zip": str(tmp_path / "yok.zip")}}}
    d = ensure_extracted(paths, "train", ext)
    assert sorted(p.name for p in (d / "sequences").iterdir()) == ["s1"]   # yarım klasör silindi
    assert (ext / ".train.tamam").exists()
    assert ensure_extracted(paths, "train", ext) == d                       # ikinci çağrı açmaz
    import pytest
    with pytest.raises(FileNotFoundError):
        ensure_extracted(paths, "val", ext)


def _image_ev(dets):
    ev = {"schema_version": "0.1",
          "source": {"id": "x.jpg", "dataset": "other", "media_type": "image", "width": 300, "height": 300},
          "modules": [{"name": "captioning", "model": "m"}], "caption": {"text_tr": "örnek"}}
    return merge_into(ev, {"name": "detection", "model": "yolo11m-visdrone"},
                      detections=dets, counts=counts_from_detections(dets, 0.5))


def test_detection_evidence_valid():
    dets = [make_detection("d0", "car", "otomobil", 0.9, [10, 10, 40, 40], 300, 300),
            make_detection("d1", "car", "otomobil", 0.7, [250, 250, 320, 330], 300, 300),  # taşan kutu
            make_detection("d2", "pedestrian", "yaya", 0.3, [140, 140, 150, 160], 300, 300)]
    ev = _image_ev(dets)
    assert validate_evidence(ev) == []
    assert dets[1]["bbox"] == [250.0, 250.0, 300.0, 300.0]
    car = next(c for c in ev["counts"] if c["class"] == "car")
    assert car["count"] == 2 and car["by_region"] == {"sol-üst": 1, "sağ-alt": 1}
    assert all(c["class"] != "pedestrian" for c in ev["counts"])  # eşik altı sayılmaz
    assert ev["caption"]["text_tr"] == "örnek"  # birleştirme başka modülü bozmaz


def test_summarize_training_picks_best_map_epoch(tmp_path):
    from src.detection.compare import summarize_training

    p = tmp_path / "results.csv"
    p.write_text(
        "epoch,time,  metrics/mAP50(B),  metrics/mAP50-95(B)\n"
        "1,288.8,0.392,0.221\n2,579.3,0.412,0.243\n3,868.7,0.415,0.2534\n4,1165.3,0.444,0.2528\n",
        encoding="utf-8")
    s = summarize_training(p)
    assert s["epochs_run"] == 4 and s["best_epoch"] == 3
    assert s["best_map50_95"] == 0.2534 and s["best_map50"] == 0.415
    assert s["train_minutes"] == 19.4


def test_tune_run_state_and_best(tmp_path):
    from src.detection.tune import pick_best, run_name, run_state

    assert run_name(960, 0.0007) == "ayar_i960_lr0p0007"
    run = tmp_path / "r"
    assert run_state(run, 2) == "yok"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "last.pt").write_bytes(b"")
    assert run_state(run, 2) == "yarim"
    (run / "results.csv").write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n1,0.40,0.22\n2,0.41,0.24\n", encoding="utf-8")
    assert run_state(run, 2) == "bitti" and run_state(run, 3) == "yarim"
    assert pick_best([{"best_map50_95": 0.2}, {"best_map50_95": 0.25}])["best_map50_95"] == 0.25


def test_compare_uses_run_imgsz(tmp_path):
    from src.detection.compare import run_imgsz

    assert run_imgsz(tmp_path, 960) == 960
    (tmp_path / "args.yaml").write_text("imgsz: 1280\nbatch: 4\n", encoding="utf-8")
    assert run_imgsz(tmp_path, 960) == 1280
