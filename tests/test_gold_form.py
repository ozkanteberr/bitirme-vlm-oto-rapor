import json

from src.eval import gold_form as g


def _tam(video):
    n = {"ad": "otomobil", "sayi": 2, "kesinlik": "kesin", "bolgeler": ["sol"], "onemli": True}
    if video:
        n |= {"ilk_s": 0, "son_s": 4.5, "ayni_anda": 1}
    return {"sahne": "Bir yol.", "olay": "Fire" if video else "", "nesneler": [n], "tamam": True}


def test_kodlar_sabit_ve_ekleme_eskileri_degistirmez(tmp_path):
    k = g.kodlar()
    assert sorted(k.values()) == sorted(g.LISTE.read_text(encoding="utf-8").split())
    yeni = tmp_path / "l.txt"
    yeni.write_text("\n".join([*(v for v in k.values() if not v.startswith("visdrone")), "visdrone_mot/uav1"]),
                    encoding="utf-8")
    k2 = g.kodlar(yeni)
    assert all(k2[a] == b for a, b in k.items() if not b.startswith("visdrone"))


def test_form_dosya_adlarini_ele_vermez(tmp_path):
    html = g.form(tmp_path).read_text(encoding="utf-8")
    assert "/*VERI*/null" not in html
    assert all(i.split("/")[1] not in html for i in g.kodlar().values())


def test_denetim_ve_cikti(tmp_path):
    ids = g.kodlar()
    belge = {"surum": 1, "yazar": "deneme",
             "kayitlar": {k: _tam(not i.startswith("vrsbench/")) for k, i in ids.items()}}
    assert g.denetle(belge) == ({}, [])
    kodlar = list(ids)
    belge["kayitlar"][kodlar[0]]["nesneler"][0]["bolgeler"] = []
    belge["kayitlar"][kodlar[1]]["tamam"] = False
    belge["kayitlar"][kodlar[-1]]["nesneler"][0] |= {"ilk_s": 5, "ayni_anda": 3}
    sorun, eksik = g.denetle(belge)
    assert eksik == [kodlar[1]] and set(sorun) == {kodlar[0], kodlar[-1]} and len(sorun[kodlar[-1]]) == 2
    f, out = tmp_path / "f.json", tmp_path / "o.jsonl"
    f.write_text(json.dumps(belge), encoding="utf-8")
    assert g.kontrol(f, out) == 1
    satir = [json.loads(s) for s in out.read_text(encoding="utf-8").splitlines()]
    assert len(satir) == len(ids) - 3 and satir[0]["id"] == ids[kodlar[2]]
