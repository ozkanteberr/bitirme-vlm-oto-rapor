import copy
import json
from pathlib import Path

import pytest
import yaml

from src.common.config import load_config
from src.report.lexicon import load_lexicon
from src.report.r1 import build_report, main
from src.report.schema import validate_report

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "schemas" / "examples"
CFG = load_config(ROOT / "configs" / "report.yaml")
LEX = load_lexicon(str(ROOT / "configs" / "classes_tr.yaml"))


def load(name):
    return json.loads((EX / f"evidence_{name}.json").read_text(encoding="utf-8"))


def pick(rep, kind, cls=None):
    return [c for c in rep["claims"] if c["kind"] == kind and (cls is None or c.get("class") == cls)]


@pytest.mark.parametrize("name", ["image", "video"])
def test_examples(name):
    ev = load(name)
    rep = build_report(ev, CFG)
    assert validate_report(rep, ev) == []
    assert rep == build_report(copy.deepcopy(ev), CFG)  # her çalıştırmada aynı
    assert all(c["status"] == "BELİRLİ" for c in rep["claims"])


def test_uncertain_example():
    ev = load("belirsiz")
    rep = build_report(ev, CFG)
    unclear = {(c["kind"], c.get("class")) for c in rep["claims"] if c["status"] == "BELİRSİZ"}
    assert unclear == {("scene", None), ("event", None), ("count", "car"),
                       ("count", "pedestrian"), ("location", "pedestrian"), ("time", "pedestrian")}


def test_image_has_no_time_or_event():
    assert {c["kind"] for c in build_report(load("image"), CFG)["claims"]} == {"scene", "count", "location"}


def test_video_separates_tracked_and_per_frame_count():
    values = [c["value"] for c in pick(build_report(load("video"), CFG), "count", "car")]
    assert values == [{"count": 1, "method": "tracking"}, {"max_in_frame": 1, "frame": 0}]


def test_caption_count_conflict():
    ev = load("image")
    ev["caption"]["text_tr"] = "Pistin yanında beş uçak park halinde."
    rep = build_report(ev, CFG)
    assert pick(rep, "scene")[0]["status"] == pick(rep, "count")[0]["status"] == "BELİRSİZ"
    assert "beş uçak" in pick(rep, "count")[0]["reason"]
    assert pick(rep, "location")[0]["status"] == "BELİRLİ"


def test_caption_object_not_detected():
    ev = load("image")
    ev["caption"]["text_tr"] = "Üç uçak ve iki gemi görülüyor."
    rep = build_report(ev, CFG)
    assert "iki gemi" in pick(rep, "scene")[0]["reason"]
    assert pick(rep, "count")[0]["status"] == "BELİRLİ"


def test_object_unknown_to_detector_is_not_a_conflict():
    ev = load("image")
    ev["modules"][1]["model"] = "yolo11m-visdrone"  # uçağı tanımaz
    ev["detections"], ev["counts"] = [], []
    ev["caption"]["text_tr"] = "Pistin yanında üç uçak ve iki otomobil görülüyor."
    rep = build_report(ev, CFG)
    assert validate_report(rep, ev) == []
    reason = pick(rep, "scene")[0]["reason"]
    assert "iki otomobil" in reason and "uçak" not in reason
    ev["caption"]["text_tr"] = "Pistin yanında üç uçak görülüyor."
    rep = build_report(ev, CFG)
    assert pick(rep, "scene")[0]["status"] == "BELİRLİ"
    unclear = [c for c in rep["claims"] if c["status"] == "BELİRSİZ"]
    assert len(unclear) == 1 and "üç uçak" in unclear[0]["text_tr"] and "tanımıyor" in unclear[0]["reason"]


def satellite(text, found=(), cfg=CFG):
    """Uydu modeliyle rapor; found: (sınıf, sayı). Köprü ve taşıtlar bu modelin zayıf sınıfları."""
    ev = load("image")
    ev["modules"][1]["model"] = "yolo11m-dota"
    first, ev["detections"], ev["counts"] = ev["detections"][0], [], []
    for cls, n in found:
        ev["counts"].append({"class": cls, "count": n, "method": "detection", "score_threshold": 0.5})
        for _ in range(n):
            ev["detections"].append({**first, "class": cls, "score": 0.95, "det_id": f"d{len(ev['detections']) + 1}"})
            ev["detections"][-1].pop("class_tr", None)
    ev["caption"]["text_tr"] = text
    rep = build_report(ev, cfg)
    assert validate_report(rep, ev) == []
    unverified = [c for c in rep["claims"] if "caption_counts" in (c.get("value") or {})]
    return pick(rep, "scene")[0]["status"], unverified, rep


@pytest.mark.parametrize("found", [(), (("bridge", 1),), (("bridge", 5),)])
def test_weak_class_does_not_contradict_the_caption(found):
    status, unverified, rep = satellite("Nehrin üzerinde iki köprü var.", found)
    assert status == "BELİRLİ" and "iki köprü" in rep["text_tr"].split("## Sahne özeti")[1].split("##")[0]
    assert len(unverified) == 1 and unverified[0]["status"] == "BELİRSİZ"
    assert "iki köprü" in unverified[0]["text_tr"] and "doğrulanamadı" in unverified[0]["reason"]
    assert all(c["status"] == "BELİRSİZ" for c in pick(rep, "count", "bridge"))   # modelin kendi sayısı da kesin değil


def test_reliable_class_still_contradicts_the_caption():
    for found in ((), (("plane", 3),)):
        status, unverified, rep = satellite("Pistte beş uçak ve iki köprü var.", found)
        reason = pick(rep, "scene")[0]["reason"]
        assert status == "BELİRSİZ" and "beş uçak" in reason and "köprü" not in reason and len(unverified) == 1
    status, unverified, _ = satellite("Pistte üç uçak var.", (("plane", 3),))
    assert status == "BELİRLİ" and not unverified


@pytest.mark.parametrize("found,status,n_unverified", [
    ((("car", 5),), "BELİRSİZ", 0),                 # güvenilir sınıfta denenden çok nesne var
    ((("car", 2),), "BELİRLİ", 1),                  # üçüncü araç, modelin kaçırdığı bir kamyon olabilir
    ((("car", 2), ("truck", 1)), "BELİRLİ", 0),     # toplam tutuyor
    ((("car", 2), ("truck", 4)), "BELİRLİ", 1),     # fazlalık zayıf sınıftan geliyor
])
def test_word_that_covers_weak_and_reliable_classes(found, status, n_unverified):
    cfg = copy.deepcopy(CFG)
    cfg["detector_classes"]["yolo11m-dota"] = ["car", "truck"]
    cfg["detector_min_score"]["yolo11m-dota"] = {"car": 0.5, "truck": None}
    got, unverified, _ = satellite("Yolda üç araç var.", found, cfg)
    assert (got, len(unverified)) == (status, n_unverified)


def test_weak_class_rule_does_not_apply_without_measured_limits():
    ev = load("image")
    ev["modules"][1]["model"] = "yolo11m-visdrone"             # sınırı ölçülmemiş model: eski kural
    ev["detections"], ev["counts"] = [], []
    ev["caption"]["text_tr"] = "Yolda iki kamyon var."
    assert pick(build_report(ev, CFG), "scene")[0]["status"] == "BELİRSİZ"


def test_detector_class_lists():
    det = load_config(ROOT / "configs" / "detection.yaml")
    assert CFG["detector_classes"][det["infer"]["model_name"]] == [c["name"] for c in det["classes"]]
    ev = load("image")
    ev["modules"][1]["model"] = "bilinmeyen-model"
    with pytest.raises(ValueError, match="detector_classes"):
        build_report(ev, CFG)


@pytest.mark.parametrize("text,ok", [
    ("Solda bir, ortada iki uçak, sağda üç uçak var.", True),   # üç = toplam
    ("İki uçak solda, iki uçak sağda.", False),
    ("İki küçük uçak görülüyor.", True),                        # alt grup olabilir
    ("Dört küçük uçak görülüyor.", False),                      # toplamdan fazla
    ("Üç belirgin uçak görülüyor.", True),
    ("İki uçak görülüyor.", False),
])
def test_caption_subgroups(text, ok):
    ev = load("image")
    ev["caption"]["text_tr"] = text
    assert (pick(build_report(ev, CFG), "scene")[0]["status"] == "BELİRLİ") is ok


def scene(text):
    ev = load("image")                                         # tespitte 3 uçak var
    ev["caption"]["text_tr"] = text
    rep = build_report(ev, CFG)
    assert validate_report(rep, ev) == []
    return rep, [(c["text_tr"], c["status"] == "BELİRLİ") for c in pick(rep, "scene")]


def test_only_the_wrong_sentence_is_uncertain():
    rep, rows = scene("Bir havalimanı görülüyor. Pistte beş uçak park halinde. Çevrede 4.5 m genişliğinde yollar var.")
    assert [ok for _, ok in rows] == [True, False, True] and "beş uçak" in rows[1][0]
    summary = rep["text_tr"].split("## Sahne özeti")[1].split("##")[0]
    assert summary.strip() == "Bir havalimanı görülüyor. Çevrede 4.5 m genişliğinde yollar var."


def test_sentence_that_leans_on_an_uncertain_one():
    _, rows = scene("Pistte beş uçak var. Bunlardan biri beyaz. Diğerleri gri. Pist uzun. Bunun yanında yol var.")
    assert [ok for _, ok in rows] == [False, False, False, True, True]
    assert "önceki cümleye bağlı" in rows[1][0]
    _, rows = scene("Pistte beş uçak var. Bu görüntüde ağaçlar da var. Birikintiler göze çarpıyor.")
    assert [ok for _, ok in rows] == [False, True, True]        # bağımsız cümleler elenmez
    _, rows = scene("Pistte üç uçak var. Bunlardan biri beyaz.")
    assert [ok for _, ok in rows] == [True, True]


def test_counts_spread_over_sentences():
    _, rows = scene("Solda bir uçak var. Ortada iki uçak var. Sağda üç uçak var.")
    assert all(ok for _, ok in rows)                           # üç = toplam
    _, rows = scene("Solda dört uçak var. Gökyüzü açık. Sağda beş uçak var.")
    assert [ok for _, ok in rows] == [False, True, False]


def test_event_rules():
    ev = load("video")
    ev["event"] = {"label": "Fire", "score": 0.4}
    assert pick(build_report(ev, CFG), "event")[0]["status"] == "BELİRSİZ"
    ev["event"] = {"label": "Fire", "score": 0.51, "top_k": [{"label": "Fire", "score": 0.51}, {"label": "Flood", "score": 0.45}]}
    assert "sel" in pick(build_report(ev, CFG), "event")[0]["reason"]
    ev["event"] = {"label": "NonEvent", "score": 0.9}
    assert pick(build_report(ev, CFG), "event")[0]["text_tr"].startswith("Belirgin bir olay görülmüyor")


def test_missing_modules_are_unknown():
    ev = load("video")
    ev = {"schema_version": "0.1", "source": ev["source"], "modules": ev["modules"][:1], "caption": ev["caption"]}
    rep = build_report(ev, CFG)
    assert pick(rep, "event")[0]["status"] == pick(rep, "count")[0]["status"] == "BELİRSİZ"


def test_nothing_detected_is_not_unknown():
    ev = load("image")
    ev["detections"], ev["counts"] = [], []
    ev["caption"]["text_tr"] = "Boş bir arazi."
    rep = build_report(ev, CFG)
    assert pick(rep, "count")[0]["status"] == "BELİRLİ" and pick(rep, "count")[0]["value"] == {"count": 0}


def test_vlm_count_is_not_trusted():
    ev = load("image")
    del ev["detections"]
    ev["modules"] = ev["modules"][:1]
    ev["counts"] = [{"class": "plane", "count": 3, "method": "vlm"}]
    rep = build_report(ev, CFG)
    assert [c["status"] for c in rep["claims"]] == ["BELİRLİ", "BELİRSİZ", "BELİRSİZ"]


def test_low_confidence_count():
    ev = load("video")
    ev["tracks"][0]["mean_score"] = 0.3
    rep = build_report(ev, CFG)
    assert pick(rep, "count", "car")[0]["status"] == "BELİRSİZ"
    assert not pick(rep, "motion", "car")
    # Aynı zayıf tespitlere dayanan hiçbir bilgi kesin yazılmaz; öbür sınıf etkilenmez.
    assert {c["status"] for k in ("count", "location", "time") for c in pick(rep, k, "car")} == {"BELİRSİZ"}
    assert {c["status"] for k in ("count", "location", "time") for c in pick(rep, k, "pedestrian")} == {"BELİRLİ"}


def test_detector_specific_limits():
    """Puanlar modele göre değişir: aynı 0,40 bir modelde güvenilir, başka modelde değildir."""
    ev = load("video")
    for t in ev["tracks"]:
        t["mean_score"] = 0.40
    det = next(m for m in ev["modules"] if m["name"] == "detection")
    assert pick(build_report(ev, CFG), "count", "car")[0]["status"] == "BELİRSİZ"
    det["model"] = "centernet-r18-visdrone"
    rep = build_report(ev, CFG)
    assert {c["status"] for c in pick(rep, "count", "car")} == {"BELİRLİ"} and pick(rep, "motion", "car")
    assert pick(rep, "count", "pedestrian")[0]["status"] == "BELİRSİZ"
    assert rep["system"]["thresholds"]["detector_min_score"]["car"] == 0.35

    for t in ev["tracks"]:                                     # güvenilmeyen sınıf yüksek puanla da kesinleşmez
        t["mean_score"], t["class"] = 0.95, "van"
    for block in ("detections", "counts"):
        for x in ev[block]:
            x["class"] = "van"
    ev["counts"] = [{"class": "van", "class_tr": "kamyonet", "count": len(ev["tracks"]), "method": "tracking"}]
    rep = build_report(ev, CFG)
    van = [c for c in rep["claims"] if c.get("class") == "van"]
    assert van and {c["status"] for c in van} == {"BELİRSİZ"} and "yeterince güvenilir" in van[0]["reason"]


def test_video_without_tracking():
    ev = load("video")
    del ev["tracks"]
    ev["modules"] = [m for m in ev["modules"] if m["name"] != "tracking"]
    for d in ev["detections"]:
        del d["track_id"]
    for c in ev["counts"]:
        c["method"] = "detection"
    total, peak = pick(build_report(ev, CFG), "count", "car")
    assert total["status"] == "BELİRSİZ" and peak["status"] == "BELİRLİ"


def test_unverified_time():
    ev = load("video")
    ev["tracks"][0]["end_s"] = 12.0  # 210. kare 30 fps'te 7. saniyedir
    assert pick(build_report(ev, CFG), "time", "car")[0]["status"] == "BELİRSİZ"


def test_invalid_evidence_rejected():
    ev = load("image")
    del ev["source"]["width"]
    with pytest.raises(ValueError):
        build_report(ev, CFG)


def test_validator_catches_fabrication():
    ev = load("image")
    rep = build_report(ev, CFG)
    pick(rep, "count")[0]["refs"]["det_ids"].append("yok")
    assert any("'yok'" in e for e in validate_report(rep, ev))
    assert validate_report(build_report(ev, CFG), load("video"))


@pytest.mark.parametrize("text,expected", [
    ("Pistte üç büyük beyaz uçak var.", [3]),
    ("iki uçağın yanında 12 küçük taşıt", [2, 12]),
    ("on iki gemi", [12]),
    ("yirmi beş otomobil", [25]),
    ("İki uçak", [2]),
    ("iki yönde ilerleyen araçlar", []),
    ("bir uçak", []),
    ("yaklaşık on araç", []),
    ("iki veya üç gemi", []),
    ("iki otobüs durağı", []),
    ("iki uçak pistte", [2]),
    ("iki kamyonet", [2]),
    ("pistte iki araba yarışıyor", [2]),
    ("en az iki gemi", []),
])
def test_caption_counts(text, expected):
    assert [m["count"] for m in LEX.caption_counts(text)] == expected


def test_class_names_match_glossary():
    glossary = yaml.safe_load((ROOT / "configs" / "glossary_tr.yaml").read_text(encoding="utf-8"))
    diff = {k: (v, glossary[k]) for k, v in LEX.objects.items() if k in glossary and glossary[k] != v}
    assert not diff


def test_all_capera_classes_translated():
    ids = (ROOT / "data" / "subsets" / "capera_eval_200.txt").read_text(encoding="utf-8").split()
    classes = {i.rsplit("_", 1)[0].lower() for i in ids}
    assert len(classes) == 25 and classes <= set(LEX.events)


def test_cli(tmp_path):
    assert main([str(EX / "evidence_*.json"), "--out", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("report_*.md"))) == len(list(tmp_path.glob("report_*.json"))) == 3
