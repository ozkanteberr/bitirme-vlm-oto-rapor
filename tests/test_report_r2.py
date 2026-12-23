import asyncio
import json
from pathlib import Path

import pytest

from src.common.config import load_config
from src.report.lexicon import load_lexicon
from src.report.r1 import build_report
from src.report.r2 import build_prompt, build_report_r2, check, main, numbers, regions
from src.report.schema import validate_report

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "report.yaml")
LEX = load_lexicon(str(ROOT / "configs" / "classes_tr.yaml"))


def load(name):
    return json.loads((ROOT / "schemas" / "examples" / f"evidence_{name}.json").read_text(encoding="utf-8"))


def verdict(name, line):
    """Kabul edilirse None, reddedilirse nedeni."""
    good, bad = check(line, build_report(load(name), CFG)["claims"], LEX, CFG["r2"])
    assert len(good) + len(bad) == 1
    return bad[0]["reason"] if bad else None


class Fake:
    def __init__(self, *answers, finish="stop"):
        self.answers, self.finish, self.calls = list(answers), finish, []

    async def chat(self, model, messages, return_finish=False, **kw):
        self.calls.append(messages)
        return self.answers.pop(0), self.finish


def run(name, client):
    return asyncio.run(build_report_r2(load(name), CFG, client, "sahte", LEX))


def test_numbers_and_regions():
    assert numbers("İlk 5,0. saniyede on iki uçak, bir gemi ve iz t1") == {5, 12}
    assert regions("sol üstten merkeze, sağ-alt bölgede; solgun ortam") == ["sol-üst", "merkez", "sağ-alt"]


@pytest.mark.parametrize("name,line", [
    ("image", "Pistin yanında park halinde 3 uçak görülüyor. [c1, c2]"),
    ("image", "Uçaklardan 1 tanesi sol-üst, 1 tanesi merkez, 1 tanesi sağ-alt bölgededir. [c3]"),
    ("video", "Bir otomobil merkezden sağa doğru ilerledi. [c7]"),
    ("video", "Yaya 0. saniyeden 15,4. saniyeye kadar görüldü [c11]."),
    ("belirsiz", "Aynı anda en çok 2 otomobil görüldü. [c4]"),
])
def test_supported_sentences_pass(name, line):
    assert verdict(name, line) is None


@pytest.mark.parametrize("name,line,why", [
    ("image", "Alanda 3 uçak var.", "dayanak numarası yok"),
    ("image", "Alanda 3 uçak var. [c9]", "geçersiz dayanak"),
    ("image", "Alanda 4 uçak var. [c2]", "sayı: 4"),
    ("image", "Alanda beş uçak var. [c2]", "sayı: 5"),
    ("image", "Uçaklar sağ üst bölgede duruyor. [c3]", "konum: sağ-üst"),
    ("image", "Uçakların yanında bir kamyon var. [c2]", "nesne: kamyon"),
    ("image", "Yaklaşık 3 uçak var. [c2]", "ifade: yaklaşık"),
    ("image", "3 uçağın tamamı beyazdır. [c2]", "ifade: beyaz"),
    ("video", "Otomobil sağ bölgeden merkez bölgeye geçti. [c7]", "ters"),
    ("video", "Videoda trafik kazası oldu. [c2]", "dayanakta olmayan"),
    ("video", "Otomobil sol-alt, yaya merkez bölgede görüldü. [c5, c10]", "birden fazla nesne"),
    ("belirsiz", "Kavşakta üç otomobil çarpıştı. [c1]", "geçersiz dayanak"),  # c1 BELİRSİZ
    ("belirsiz", "Videoda 2 otomobil var. [c4]", "aynı anda"),
    ("belirsiz", "Aynı anda 1 yaya görüldü. [c9]", "geçersiz dayanak"),  # düşük güvenli yaya
])
def test_unsupported_sentences_are_rejected(name, line, why):
    assert why in verdict(name, line)


def test_swapped_simultaneous_counts_are_rejected():
    ev = load("belirsiz")
    for t in ev["tracks"]:
        t["mean_score"] = 0.9
    claims = build_report(ev, CFG)["claims"]
    good, bad = check("Aynı anda 2 yaya ve 1 otomobil görüldü. [c4, c9]", claims, LEX, CFG["r2"])
    assert not good and "uyuşmuyor" in bad[0]["reason"]


def test_prompt_hides_uncertain_claims():
    p = build_prompt(build_report(load("belirsiz"), CFG), CFG["r2"])
    assert "BELİRSİZ" not in p and "üç otomobil" not in p and "[c4]" in p


def test_report_keeps_r1_claims_and_adds_summary():
    rep = run("image", Fake("Alanda 3 uçak var. [c2]"))
    assert rep["system"]["generator"] == "R2"
    assert rep["claims"] == build_report(load("image"), CFG)["claims"]
    assert "## Özet\n\nAlanda 3 uçak var.\n" in rep["text_tr"] and "## Belirsiz bilgiler" in rep["text_tr"]


def test_retry_explains_rejection_and_logs_it():
    c = Fake("Alanda 4 uçak var. [c2]", "Alanda 3 uçak var. [c2]")
    rep = run("image", c)
    assert "sayı: 4" in c.calls[1][-1]["content"]
    assert [r["attempt"] for r in rep["narrative"]["rejected"]] == [1]
    assert rep["narrative"]["text_tr"] == "Alanda 3 uçak var."


def test_no_supported_sentence_falls_back_to_claims():
    rep = run("image", Fake("Alanda 4 uçak var. [c2]", "Güzel bir yer."))
    assert rep["narrative"]["sentences"] == [] and "Özet yazılamadı" in rep["text_tr"]
    assert "Alanda 4 uçak" not in rep["text_tr"]


def test_truncated_last_line_is_dropped():
    rep = run("image", Fake("Alanda 3 uçak var. [c2]\nUçaklar sol-üst [c3]", finish="length"))
    assert len(rep["narrative"]["sentences"]) == 1


def test_validator_rejects_uncertain_support():
    rep = run("belirsiz", Fake("Aynı anda en çok 2 otomobil görüldü. [c4]"))
    rep["narrative"]["sentences"][0]["claim_ids"] = ["c3"]
    assert any("BELİRLİ bir iddia değil" in e for e in validate_report(rep, load("belirsiz")))


def test_dry_run_needs_no_key(capsys, tmp_path):
    path = str(ROOT / "schemas" / "examples" / "evidence_image.json")
    assert main([path, "--out", str(tmp_path / "x"), "--dry-run"]) == 0
    assert "[c2] Uçak: 3 adet." in capsys.readouterr().out
    assert not (tmp_path / "x").exists()


def _claims(moves):
    out = [{"claim_id": "c1", "kind": "location", "class": "car", "status": "BELİRLİ",
            "text_tr": "Otomobil konumu (ilk görüldüğü yer): merkez bölgede 1.", "value": {"by_region": {"merkez": 1}}},
           {"claim_id": "c2", "kind": "time", "class": "car", "status": "BELİRLİ",
            "text_tr": "Otomobil: ilk 0,0. saniyede, son 5,0. saniyede görüldü (kare 0–119).", "value": {}}]
    for i, (a, b) in enumerate(moves, 3):
        out.append({"claim_id": f"c{i}", "kind": "motion", "class": "car", "status": "BELİRLİ",
                    "text_tr": f"Otomobil (iz t{i}): görüntüde {a} bölgeden {b} bölgeye geçti.",
                    "value": {"from": a, "to": b}})
    return out


@pytest.mark.parametrize("line,ok", [
    ("Otomobiller merkez bölgeden alt bölgeye ve sağ-üst bölgeden merkez bölgeye geçti. [c3, c4]", True),
    ("Otomobiller merkez bölgeden merkez bölgeye ve sağ-üst bölgeden alt bölgeye geçti. [c3, c4]", False),
    ("Otomobiller merkez bölgeden alt bölgeye, sağ-üst bölgeden merkez bölgeye geçti. [c3, c4, c5]", True),
    ("Otomobil alt bölgeden merkez bölgeye geçti. [c3]", False),
    ("Otomobil 0,0 ile 5,0 saniye arasında merkez bölgede görüldü. [c1, c2]", False),
    ("Otomobil ilk olarak merkez bölgede, 0,0. saniyede görüldü. [c1, c2]", True),
])
def test_motion_pairs_and_first_seen_location(line, ok):
    good, bad = check(line, _claims([("merkez", "alt"), ("sağ-üst", "merkez"), ("merkez", "alt")]), LEX, CFG["r2"])
    assert bool(good) is ok, bad
