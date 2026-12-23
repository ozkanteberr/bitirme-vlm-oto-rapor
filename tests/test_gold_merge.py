import copy
import json

import pytest

from src.eval import gold_form as g
from src.eval import gold_merge as m

IDS = g.kodlar()
IMG = next(k for k, i in IDS.items() if i.startswith("vrsbench/"))
VID = next(k for k, i in IDS.items() if i.startswith("capera/"))


def obj(ad="otomobil", sayi=2, kesinlik="kesin", bolgeler=("sol",), onemli=True, **kw):
    return {"ad": ad, "diger": False, "sayi": sayi, "kesinlik": kesinlik, "bolgeler": list(bolgeler), "onemli": onemli, **kw}


def vobj(**kw):
    return obj(**{"ilk_s": 0, "son_s": 4.5, "ayni_anda": 1, **kw})


def rec(nesneler, olay="", sahne="Bir yol."):
    return {"sahne": sahne, "olay": olay, "nesneler": nesneler, "gozlemler": [], "belirsizler": [], "not": "", "tamam": True}


def save(tmp_path, yazar, kayitlar):
    p = tmp_path / f"{yazar}.json"
    p.write_text(json.dumps({"surum": 1, "yazar": yazar, "kayitlar": kayitlar}, ensure_ascii=False), encoding="utf-8")
    return p


def run(tmp_path, a, b):
    out = tmp_path / "out"
    assert m.karsilastir(save(tmp_path, "ali", a), save(tmp_path, "veli", b), out) == 0
    return (json.loads((out / "uzlasma.json").read_text(encoding="utf-8")),
            json.loads((out / "uyum.json").read_text(encoding="utf-8")))


def problems(belge, kod):
    """Örnek 'tamamlandı' işaretlenirse formun göstereceği sorunlar."""
    belge = copy.deepcopy(belge)
    belge["kayitlar"][kod]["tamam"] = True
    return g.denetle(belge)[0].get(kod, [])


def test_identical_forms_agree_fully(tmp_path):
    a = {IMG: rec([obj()]), VID: rec([vobj()], olay="Fire")}
    belge, uyum = run(tmp_path, a, copy.deepcopy(a))
    assert belge["kayitlar"][IMG]["nesneler"] == a[IMG]["nesneler"] and belge["kayitlar"][IMG]["not"] == ""
    assert problems(belge, IMG) == problems(belge, VID) == []
    o = uyum["ozet"]
    assert o["nesne_uyumu"] == o["sayi_uyumu"] == o["bolge_ortusmesi"] == 1 and o["olay"]["agreement"] == 1
    assert not any(r["tamam"] for r in belge["kayitlar"].values())      # yine de insan onaylar


def test_disagreements_are_left_blank_not_decided(tmp_path):
    a = {VID: rec([vobj(sayi=5, bolgeler=["sol"], son_s=4.0)], olay="Fire")}
    b = {VID: rec([vobj(sayi=7, bolgeler=["sağ"], son_s=2.0)], olay="Flood")}
    belge, uyum = run(tmp_path, a, b)
    n, r = belge["kayitlar"][VID]["nesneler"][0], belge["kayitlar"][VID]
    assert n["sayi"] is None and n["bolgeler"] == [] and n["son_s"] is None and r["olay"] == "" and n["ilk_s"] == 0
    assert "sayı: ali 5 / veli 7" in r["not"] and len(r["not"].splitlines()) == 4
    sorun = " ".join(problems(belge, VID))                               # form tamamlamaya izin vermez
    assert all(x in sorun for x in ("olay seçilmemiş", "sayısı yok", "bölgesi yok", "saniyesi eksik"))
    assert uyum["ozet"]["kesin_sayi_ortalama_fark"] == 2 and uyum["ozet"]["olay"]["agreement"] == 0


def test_object_written_by_one_person_must_be_decided(tmp_path):
    belge, uyum = run(tmp_path, {IMG: rec([obj(), obj("ağaç", None, "sayilamiyor")])}, {IMG: rec([obj()])})
    assert [n["ad"] for n in belge["kayitlar"][IMG]["nesneler"]] == ["otomobil", "ağaç"]
    assert "yalnızca ali yazdı (sayılamıyor)" in belge["kayitlar"][IMG]["not"] and problems(belge, IMG)
    assert uyum["ozet"]["nesne_uyumu"] == pytest.approx(2 / 3)


def test_related_names_are_paired_and_name_is_asked(tmp_path):
    belge, uyum = run(tmp_path, {IMG: rec([obj("otomobil", 3)])}, {IMG: rec([obj("taşıt", 3)])})
    n = belge["kayitlar"][IMG]["nesneler"]
    assert len(n) == 1 and n[0]["ad"] == "" and n[0]["sayi"] == 3 and uyum["ozet"]["eslesen_nesne"] == 1


@pytest.mark.parametrize("x, y, sonuc", [
    ((50, "yaklasik"), (56, "yaklasik"), (53, "yaklasik")), ((50, "yaklasik"), (90, "yaklasik"), None),
    ((5, "kesin"), (6, "kesin"), None), ((5, "kesin"), (5, "yaklasik"), None),
    ((None, "sayilamiyor"), (None, "sayilamiyor"), (None, "sayilamiyor"))])
def test_count_rule(x, y, sonuc):
    assert m.sayi_birlestir(*({"sayi": s, "kesinlik": k} for s, k in (x, y)), 0.2) == sonuc


def test_unfinished_samples_are_skipped_and_named(tmp_path):
    a = {IMG: rec([obj()]), VID: rec([vobj()], olay="Fire")}
    b = copy.deepcopy(a)
    b[VID]["tamam"] = False
    belge, uyum = run(tmp_path, a, b)
    assert list(belge["kayitlar"]) == [IMG] and uyum["atlanan"][VID] == "veli tamamlamadı"


def test_guards(tmp_path):
    a = {IMG: rec([obj()])}
    p = save(tmp_path, "ali", a)
    with pytest.raises(ValueError, match="iki ayrı kişi"):
        m.karsilastir(p, p, tmp_path / "o")
    run(tmp_path, a, a)
    with pytest.raises(FileExistsError):                                  # üzerinde çalışılan dosya ezilmez
        m.karsilastir(p, save(tmp_path, "veli", a), tmp_path / "out")
    with pytest.raises(ValueError, match="uzlaşma dosyası değil"):
        m.tamamla(p, tmp_path / "r.jsonl")


def test_finished_file_becomes_reference(tmp_path):
    a = {k: rec([vobj()], olay="Fire") if not i.startswith("vrsbench/") else rec([obj()]) for k, i in IDS.items()}
    b = copy.deepcopy(a)
    b[IMG]["sahne"] = "Geniş bir yol."
    belge, _ = run(tmp_path, a, b)
    for r in belge["kayitlar"].values():
        r["tamam"] = True
    f, out = tmp_path / "bitti.json", tmp_path / "refs.jsonl"
    f.write_text(json.dumps(belge, ensure_ascii=False), encoding="utf-8")
    assert m.tamamla(f, out) == 1                                         # iki sahne metni hâlâ yan yana
    assert len(out.read_text(encoding="utf-8").splitlines()) == len(IDS) - 1
    belge["kayitlar"][IMG]["sahne"] = "Geniş bir yol."
    f.write_text(json.dumps(belge, ensure_ascii=False), encoding="utf-8")
    assert m.tamamla(f, out) == 0
    rows = [json.loads(s) for s in out.read_text(encoding="utf-8").splitlines()]
    assert {r["id"] for r in rows} == set(IDS.values()) and "not" not in rows[0] and rows[0]["yazarlar"] == ["ali", "veli"]
    from src.eval.systems import Families, load_lexicon, read_gold       # ölçüm kodu bu dosyayı okuyabilmeli
    gold = read_gold(rows[0], Families(load_lexicon(str(g.ROOT / "configs/classes_tr.yaml"))))
    assert next(iter(gold["nesneler"].values()))["sayi"] == 2
