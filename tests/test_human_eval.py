import csv
import json
from pathlib import Path

import pytest

from src.common.config import load_config
from src.eval.human_eval import (ANLASILIR, IDDIA_ALAN, KARAR, RAPOR_ALAN, cohen_kappa, compute, main, prepare)
from src.report.r1 import build_report

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "report.yaml")


def test_cohen_kappa_known_value():
    # Yaygın ders örneği: 50 karar, 20 evet-evet, 15 hayır-hayır, 5 ve 10 uyuşmazlık -> 0,40
    a = ["e"] * 25 + ["h"] * 25
    b = ["e"] * 20 + ["h"] * 5 + ["e"] * 10 + ["h"] * 15
    k = cohen_kappa(a, b)
    assert k["agreement"] == pytest.approx(0.7) and k["kappa"] == pytest.approx(0.4)
    assert cohen_kappa(["e", "h"], ["e", "h"])["kappa"] == 1
    assert cohen_kappa(["e", "e"], ["e", "e"])["kappa"] is None  # tek seçenek: tanımsız
    with pytest.raises(ValueError):
        cohen_kappa(["e"], [])


@pytest.fixture
def forms(tmp_path):
    """İki sistem: S5 bütün kanıtla, S2 yalnızca betimlemeyle."""
    for name in ("image", "video"):
        ev = json.loads((ROOT / "schemas" / "examples" / f"evidence_{name}.json").read_text(encoding="utf-8"))
        cap = {k: ev[k] for k in ("schema_version", "source", "caption")} | {"modules": ev["modules"][:1]}
        for system, e in (("S5", ev), ("S2", cap)):
            (tmp_path / system).mkdir(exist_ok=True)
            (tmp_path / system / f"report_{name}.json").write_text(
                json.dumps(build_report(e, CFG), ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "insan"
    key = prepare({s: str(tmp_path / s) for s in ("S2", "S5")}, ["A", "B"], out)
    return out, key


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def fill(out, rater, decide=lambda r: KARAR[0], target=None, clarity=ANLASILIR[0]):
    for kind, fields in (("iddialar", IDDIA_ALAN), ("raporlar", RAPOR_ALAN)):
        data = rows(out / f"{kind}_{rater}.csv")
        for r in data:
            if kind == "iddialar":
                r["karar"] = decide(r)
            else:
                r.update({"referanstaki_gözlem": "4", "raporda_olan_gözlem": "3",
                          "tekrar_bildirilen_nesne": "1", "anlaşılırlık": clarity})
        with open(out / f"{kind}_{target or rater}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fields, delimiter=";")
            w.writeheader()
            w.writerows(data)


def test_forms_hide_system_and_model(forms):
    out, key = forms
    assert len(key) == 4 and {v["system"] for v in key.values()} == {"S2", "S5"}
    text = "".join(p.read_text(encoding="utf-8-sig") for p in out.rglob("*") if p.suffix in (".md", ".csv"))
    assert not any(w in text for w in ("S2", "S5", "qwen", "yolo", "bytetrack"))
    claims = rows(out / "iddialar_A.csv")
    assert claims and not any("BELİRSİZ" in r["iddia"] for r in claims)
    with pytest.raises(ValueError, match="üzerine yazılmaz"):
        prepare({"S2": str(out.parent / "S2")}, ["A", "B"], out)


def test_scores_and_agreement(forms):
    out, key = forms
    fill(out, "A")
    fill(out, "B", lambda r: KARAR[1] if r["tür"] == "sayı" else KARAR[0].upper().replace("I", "İ"))
    res = compute(out, ["A", "B"])
    n_count = sum(r["tür"] == "sayı" for r in rows(out / "iddialar_A.csv"))
    pair = res["agreement"]["A-B"]
    assert len(pair["disagreements"]) == n_count > 0
    assert pair["claims_by_kind"]["sayı"]["agreement"] == 0
    assert res["systems"]["S5"]["accuracy_by_kind"]["sayı"]["çelişiyor"] == 0.5
    assert res["systems"]["S2"]["accuracy"]["destekleniyor"] == 1
    assert res["systems"]["S5"]["coverage"] == 0.75 and res["systems"]["S5"]["repeated_per_report"] == 1

    fill(out, "A", target="ortak")  # görüşme sonrası karar: uyum değişmez, sistem sonucu değişir
    again = compute(out, ["A", "B"])
    assert again["agreement"] == res["agreement"] and again["scores_from"] == "ortak karar"
    assert again["systems"]["S5"]["accuracy"]["destekleniyor"] == 1


def test_incomplete_forms_are_rejected(forms, capsys):
    out, _ = forms
    fill(out, "A")
    assert main(["hesapla", "--dir", str(out), "--raters", "A", "B", "--out", str(out / "s.json")]) == 1
    assert "iddialar_B.csv" in capsys.readouterr().out and not (out / "s.json").exists()
    fill(out, "B")
    assert main(["hesapla", "--dir", str(out), "--raters", "A", "B", "--out", str(out / "s.json")]) == 0
    lines = (out / "iddialar_B.csv").read_text(encoding="utf-8-sig").splitlines()
    (out / "iddialar_B.csv").write_text("\n".join(lines[:-1]), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="satır silinmiş"):
        compute(out, ["A", "B"])


def test_missing_report_is_rejected(tmp_path, forms):
    out, _ = forms
    next((out.parent / "S2").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="örneğin raporu yok"):
        prepare({s: str(out.parent / s) for s in ("S2", "S5")}, ["A", "B"], tmp_path / "yeni")
