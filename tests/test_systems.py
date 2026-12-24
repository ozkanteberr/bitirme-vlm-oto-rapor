import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.common.config import load_config
from src.detection.video import build_evidence, detect_video
from src.eval import systems as s
from src.eval.human_eval import load_system
from src.evidence.schema import validate_evidence
from src.report.lexicon import load_lexicon
from src.report.r1 import build_report

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/report.yaml")
LEX = load_lexicon(str(ROOT / "configs/classes_tr.yaml"))
FAM = s.Families(LEX)
CLS = {"captioning": "qwen", "events": "clip", "detection": "yolo11m-visdrone", "tracking": "bytetrack"}


def track(i, cls="car", first=0, last=59, region="merkez"):
    return {"track_id": f"t{i}", "class": cls, "first_frame": first, "last_frame": last, "start_s": first / 30,
            "end_s": last / 30, "mean_score": 0.9, "start_region": region, "end_region": region}


def det(i, frame=None, cls="car", bbox=(45, 45, 55, 55), region="merkez"):
    d = {"det_id": f"d{i}", "class": cls, "score": 0.9, "bbox": list(bbox), "region": region}
    return d if frame is None else {**d, "frame": frame, "time_s": frame / 30}


def video(system, caption="Yolda iki otomobil ilerliyor.", n_tracks=2, event="Fire"):
    """Aynı videonun S1-S5 kanıtı: her karede n_tracks otomobil, üç kare örneklenmiş."""
    mods = [m for m in CLS if m in s.MODULES[system]]
    ev = {"schema_version": "0.1", "source": {"id": "v.mp4", "dataset": "capera", "media_type": "video", "width": 90,
                                              "height": 90, "fps": 30, "n_frames": 90, "duration_s": 3.0},
          "modules": [{"name": m, "model": CLS[m]} for m in mods], "caption": {"text_tr": caption}}
    if "events" in mods:
        ev["event"] = {"label": event, "score": 0.9}
    if "detection" in mods:
        ev["detections"] = [det(f"{f}-{k}", f) for f in (0, 30, 60) for k in range(n_tracks)]
    if "tracking" in mods:
        ev["tracks"] = [track(k) for k in range(n_tracks)]
        ev["counts"] = [{"class": "car", "count": n_tracks, "method": "tracking", "score_threshold": 0.5}]
    assert validate_evidence(ev) == []
    return ev


def nesne(ad="otomobil", sayi=2, kesinlik="kesin", **kw):
    return {"ad": ad, "sayi": sayi, "kesinlik": kesinlik, "bolgeler": ["merkez"], "onemli": True, **kw}


def gold(*nesneler, olay="Fire", sahne="Bir yol.", id="capera/v.mp4"):
    return {"id": id, "sahne": sahne, "olay": olay, "nesneler": list(nesneler), "gozlemler": []}


def score(ev, row):
    m, rows = s.score_sample(build_report(ev, CFG, LEX), s.read_gold(row, FAM), FAM, 0.2)
    return {k: a / b if b else None for k, (a, b) in m.items()}, rows


# ---- nesne aileleri


def test_aileler_rapor_uretici_ile_ayni_gruplar():
    assert {FAM.of_class(c) for c in ("car", "van", "small-vehicle", "bus")} == {"taşıt"}
    assert {FAM.of_class(c) for c in ("pedestrian", "people")} == {FAM.of_gold("insan")}
    assert FAM.of_class("airplane") == FAM.of_class("plane") == "uçak"
    assert FAM.of_gold("Otomobil") == FAM.of_gold("araba") == "taşıt"
    assert FAM.of_gold("bina") == "bina"


@pytest.mark.parametrize("text, want", [
    ("Üst geçitlerin yanında taşıtlar bulunmaktadır.", {"üst geçit", "taşıt"}),
    ("Meydan insanlarla dolu, kenarda kamyonlu bir ekip var.", {"insan", "taşıt"}),
    ("Otoparkta hiçbir taşıt görülmemektedir, yanda bir stadyum var.", {"stadyum"}),
    ("İçinde araba bulunmayan bir otopark.", set()),
    ("Uydu aracılığıyla alınan görüntüde duman yayan bir baca var.", {"baca"}),
    ("Yaya geçidi boş.", set()),
    ("Rüzgâr türbinleri ve yüzme havuzları görülüyor.", {"rüzgâr türbini", "yüzme havuzu"})])
def test_metinde_gecen_nesneler(text, want):
    assert FAM.mentions(text) == want


@pytest.mark.parametrize("text, want", [
    ("Solda iki, sağda üç uçak var.", {"uçak": 3}),  # "iki" sözcüğünden sonra nesne adı yok
    ("Solda iki uçak, sağda üç uçak var.", {"uçak": 5}),
    ("İki liman var. Her iki limanın da rıhtımı bulunuyor.", {"liman": 2}),
    ("Üç gemi var. Üç gemi de demirli.", {"tekne": 3}),
    ("İki üst geçidin altında yaklaşık on araç var.", {"üst geçit": 2})])
def test_metindeki_sayilar(text, want):
    assert FAM.counts(text) == want


def test_serbest_yazilan_nesne_adi_metinde_aranir():
    assert FAM.says("Yolun kenarında ağaçlar ve binalar var.", "ağaç") and FAM.says("Binaların önü boş.", "bina")
    assert not FAM.says("Yol boş.", "ağaç")


# ---- bir örneğin puanlanması


def test_surumlerin_ayni_videoda_farki():
    row = gold(nesne(ayni_anda=2, ilk_s=0, son_s=2))
    s2, s4, s5 = (score(video(x), row)[0] for x in ("S2", "S4", "S5"))
    assert s2["sayi_dogru"] == 1 and s2["olay_dogru"] == 0 and "bolge_uyumu" not in s2
    # S4: takip yok, 3 karede 2 otomobil 6 kez bulunur; rapor sayıyı BELİRSİZ yazar ama fazlalık görünür
    assert s4["sayi_belirsiz"] == 1 and s4["fazla_sayim"] == 4 and s4["ayni_anda_hatasi"] == 0
    assert s4["nesne_kapsami"] == 1 and "sayi_hatasi" not in s4
    assert s5["sayi_dogru"] == 1 and s5["fazla_sayim"] == 0 and s5["olay_dogru"] == 1 and s5["bolge_uyumu"] == 1
    assert s5["zaman_hatasi"] == pytest.approx((0 + abs(59 / 30 - 2)) / 2)


def test_turler_aile_olarak_toplanir():
    ev = video("S5", "Bir yol.")
    ev["tracks"][1]["class"] = "van"
    ev["counts"] = [{"class": c, "count": 1, "method": "tracking"} for c in ("car", "van")]
    m, rows = score(ev, gold(nesne("taşıt", 2)))
    assert m["sayi_dogru"] == 1 and rows[0]["rapor_sayi"] == 2
    # iki tür referansta ayrı yazılmışsa da aynı sonuç
    assert score(ev, gold(nesne("otomobil", 1), nesne("kamyonet", 1)))[0]["sayi_dogru"] == 1


def test_yanlis_sayi_yaklasik_sayi_ve_sayilamayan():
    ev = video("S5", "Bir yol.", n_tracks=9)
    m, rows = score(ev, gold(nesne(sayi=10)))
    assert m["sayi_yanlis"] == 1 and m["sayi_hatasi"] == 1 and rows[0]["durum"] == "yanlış"
    assert score(ev, gold(nesne(sayi=10, kesinlik="yaklasik")))[0]["sayi_dogru"] == 1
    m = score(ev, gold(nesne(sayi=None, kesinlik="sayilamiyor")))[0]
    assert "sayi_dogru" not in m and m["nesne_kapsami"] == 1


def test_betimleme_celisince_iddia_sayilmaz():
    m, _ = score(video("S5", "Yolda beş otomobil var."), gold(nesne()))
    assert m["sayi_belirsiz"] == 1 and m["sayi_dogru"] == m["sayi_yanlis"] == 0
    assert m["nesne_kapsami"] == 1  # konumu BELİRLİ yazıldığından otomobil yine raporda


def test_celisen_cumle_oteki_cumleleri_goturmez():
    ev = video("S4", caption="Yolda beş otomobil ilerliyor. Kenarda iki gemi duruyor.")
    rep = s.read_report(build_report(ev, CFG), FAM)
    assert rep["nesneler"][FAM.of_gold("gemi")]["var"] and "gemi" in rep["sahne"] and "otomobil" not in rep["sahne"]
    alone = s.read_report(build_report(video("S2", caption="Yolda beş otomobil ilerliyor. Kenarda iki gemi duruyor."), CFG), FAM)
    assert alone["nesneler"][FAM.of_gold("otomobil")]["kesin"] == 5   # tespit yoksa betimleme olduğu gibi kalır


def test_dogrulanamayan_betimleme_sayisi_belirsizdir():
    m, _ = score(video("S5", "Pistte üç uçak var.", n_tracks=0), gold(nesne("uçak", 3)))
    assert m["sayi_belirsiz"] == 1 and m["nesne_kapsami"] == 1


def test_referansta_olmayan_nesne():
    ev = video("S2", "Yolda iki otomobil ve bir köprü var.")
    m, rows = score(ev, gold(nesne()))
    assert m["referansta_olmayan"] == 1 and rows[-2]["nesne"] == "köprü"
    assert score(ev, gold(nesne(), sahne="Köprünün yanında bir yol."))[0]["referansta_olmayan"] == 0


def test_olay():
    assert score(video("S3", event="Flood"), gold(nesne()))[0]["olay_yanlis"] == 1
    assert "olay_dogru" not in score(video("S3"), gold(nesne(), olay="belirlenemiyor"))[0]


# ---- bütün akış


def write(folder, evs):
    folder.mkdir(parents=True)
    for i, ev in enumerate(evs):
        (folder / f"{i}.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")


def two(system):
    a, b = video(system), video(system, "Yolda üç otomobil ilerliyor.")
    b["source"]["id"] = "w.mp4"
    return [a, b]


def test_akis_ciktilari_ve_insan_degerlendirmesine_uyum(tmp_path, capsys):
    refs = tmp_path / "refs.jsonl"
    refs.write_text("\n".join(json.dumps(gold(nesne(), id=f"capera/{v}")) for v in ("v.mp4", "w.mp4")), encoding="utf-8")
    args = ["--gold", str(refs), "--out", str(tmp_path / "o")]
    for name in s.MODULES:
        write(tmp_path / name, two(name))
        args += ["--system", f"{name}={tmp_path / name}"]
    assert s.main(args) == 0
    r = json.loads((tmp_path / "o/sonuc.json").read_text(encoding="utf-8"))["gruplar"]["Bütün örnekler"]
    assert r["sonuc"]["S2"]["sayi_dogru"] == {"deger": 0.5, "n": 2}
    assert r["sonuc"]["S5"]["olay_dogru"]["deger"] == 1 and r["farklar"]["S2 → S3"]["olay_dogru"]["alt"] == 1
    assert "Olayı doğru yazılan video oranı +100,0 puan" in capsys.readouterr().out
    assert set(load_system(tmp_path / "o/raporlar/S5")) == {"capera/v.mp4", "capera/w.mp4"}
    assert s.main(args) == 1  # var olan sonuçların üzerine yazmaz


@pytest.mark.parametrize("bozma, mesaj", [
    (lambda e: e.pop(), "kanıt dosyası yok"),
    (lambda e: e[0]["caption"].update(text_tr="Başka bir cümle."), "betimleme"),
    (lambda e: e[0]["modules"].pop(), "modülleri")])
def test_karsilastirilamayan_surumler_durdurulur(bozma, mesaj):
    evs = {n: two(n) for n in ("S2", "S5")}
    bozma(evs["S5"])
    by_id = {n: {f"capera/{e['source']['id']}": e for e in v} for n, v in evs.items()}
    with pytest.raises(ValueError, match=mesaj):
        s.check_inputs(by_id, ["capera/v.mp4", "capera/w.mp4"])


def test_farkin_araligi_esli_orneklerden():
    a = [{"sayi_dogru": (x, 1)} for x in (0, 1) * 10]
    d = s.compare(a, a, 500, 1)["sayi_dogru"]
    assert (d["fark"], d["alt"], d["ust"]) == (0, 0, 0)  # aynı sistem: her çekilişte fark sıfır
    d = s.compare(a, [{"sayi_dogru": (1, 1)}] * 20, 500, 1)["sayi_dogru"]
    assert d["fark"] == 0.5 and 0 < d["alt"] < 0.5 < d["ust"]


# ---- S4: takipsiz video tespiti


class _T(list):
    def tolist(self):
        return list(self)


class FakeModel:
    def predict(self, image, **kw):
        assert kw["conf"] == 0.05
        boxes = type("B", (), {"xyxy": _T([[10, 10, 20, 20]]), "conf": _T([0.6]), "cls": _T([0])})
        return [type("R", (), {"boxes": boxes})]


def test_takipsiz_video_tespiti(tmp_path):
    cv2 = pytest.importorskip("cv2")
    for i in range(7):
        cv2.imwrite(str(tmp_path / f"{i:03}.png"), np.zeros((90, 90, 3), np.uint8))
    det_cfg = load_config(ROOT / "configs/detection.yaml")
    dets = detect_video(FakeModel(), tmp_path, {"evidence_det_stride": 3, "conf": 0.05, "iou": 0.5, "imgsz": 960},
                        det_cfg["classes"], 30)
    assert [d["frame"] for d in dets] == [0, 3, 6]
    ev = build_evidence(dets, copy.deepcopy(video("S3")), det_cfg, "configs/tracking.yaml")
    assert validate_evidence(ev) == [] and {m["name"] for m in ev["modules"]} == s.MODULES["S4"]
    with pytest.raises(ValueError, match="takip"):
        build_evidence(dets, video("S5"), det_cfg, "x")
