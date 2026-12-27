import json
import shutil
import zipfile

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image

from src.captioning import capera_trial, final_test
from src.captioning.dataset import ROOT, digest, read_ids
from src.common.config import load_config
from tests.test_capera_transfer import make_video
from tests.test_capera_trial import trial  # noqa: F401  (küçük CapERA denemesi)
from tests.test_resnet50 import experiment  # noqa: F401


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_plan_matches_repo_and_drive_layout():
    plan = load_config(ROOT / "configs/final_test.yaml")
    assert {n: len(read_ids(ROOT / f"data/subsets/{n}.txt")) for n in plan["sets"]} == {
        "vrs_eval_500": 500, "rsicd_eval_300": 300, "capera_eval_200": 200}
    for spec in plan["sets"].values():
        models = {*spec["saved"], *spec["new"]}
        assert len(models) == len(spec["saved"]) + len(spec["new"]) and len(spec["references_sha256"]) == 12
        assert all(len(pair) == 2 and set(pair) <= models for pair in spec["comparisons"])
    assert set(plan["sets"]["capera_eval_200"]["new"].values()) == set(final_test.VIDEO_MODELS)


def test_verdict_and_bert_of_empty_text(monkeypatch):
    assert [final_test.verdict({"ci95": c}) for c in ([0.1, 0.2], [-0.2, -0.1], [-0.1, 0.1])] == [
        "daha yüksek", "daha düşük", "ayırt edilemedi"]
    monkeypatch.setattr(final_test, "score_captions", lambda t, r, cfg: {"scores": {"BERTScore-F1": 0.8}})
    assert final_test.bert_f1(["bir köprü", ""], [["a"], ["b"]], {}) == pytest.approx(0.4)
    assert final_test.bert_f1(["", ""], [["a"], ["b"]], {}) == 0


def test_single_run_and_three_seeds_are_compared_per_example(monkeypatch):
    monkeypatch.setattr(final_test, "bert_f1", lambda *a: 0.5)
    cfg = load_config(ROOT / "configs/evaluation.yaml")
    right, wrong = ["bir köprü var"] * 60, ["bir liman var"] * 60
    data = {"references": [["köprü görülüyor"]] * 60, "train": {"bir liman var"}}
    result = final_test.compare_set(data, {"eski": [wrong], "yeni": [right, right, wrong]}, [["yeni", "eski"]], cfg, 500)
    test = result["f1_differences"][0]
    assert test["difference"] == pytest.approx(2 / 3) and test["verdict"] == "daha yüksek"
    assert [r["f1"] for r in result["models"]["yeni"]["runs"]] == [1, 1, 0]
    assert result["models"]["eski"]["mean"]["copied"] == 1 and result["models"]["yeni"]["mean"]["copied"] == pytest.approx(1 / 3)


@pytest.fixture
def final(trial, monkeypatch):  # noqa: F811
    root, args = trial
    monkeypatch.setattr(final_test, "CONFIRM_SEEDS", (43, 44))
    monkeypatch.setattr(final_test, "bert_f1", lambda *a: 0.5)
    assert capera_trial.main(args) == 0
    capera = root / "cikti/capera.json"  # küçük denemenin kararı rastgeledir; gerçek karar yazılır
    saved = json.loads(capera.read_text(encoding="utf-8"))
    saved["decision"].update(selected="sifirdan", stages={"sifirdan": "ikinci", "goruntu": "ilk"})
    capera.write_text(json.dumps(saved), encoding="utf-8")
    subsets, archives, plan = root / "alt_kumeler", {}, load_config(ROOT / "configs/final_test.yaml")
    subsets.mkdir()
    plan["folders"] = {"search": "arama", "blocks": "bolumler", "decode": "cumle", "capera": "cikti"}
    for name, spec in plan["sets"].items():
        video = name.startswith("capera")
        ids = [f"{name}_{i}.{'mp4' if video else 'png'}" for i in (1, 2, 3)]
        (subsets / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        archives[name] = root / f"{name}.zip"
        with zipfile.ZipFile(archives[name], "w") as z:
            for i, sid in enumerate(ids):
                file = root / "medya" / sid
                file.parent.mkdir(exist_ok=True)
                make_video(file, i) if video else Image.new("RGB", (40, 32), ("red", "blue", "green")[i]).save(file)
                z.write(file, f"Videos/Test/Olay/{sid}" if video else f"goruntuler/{sid}")
        jsonl(root / spec["references"], [{"id": sid, "refs_tr": ["Görüntüde 3 araç görülüyor."]} for sid in ids])
        jsonl(root / spec["train_translations"], [{"tr": "Araç görülüyor."}])
        for file in spec["saved"].values():
            jsonl(root / file, [{"id": sid, "text_tr": "Bir köprü görülüyor."} for sid in reversed(ids)])
        spec["references_sha256"] = digest(root / spec["references"])[:12]
    paths = load_config(ROOT / "configs/paths.yaml")
    paths.update(subsets_dir=str(subsets), local_cache=str(root / "onbellek"))
    paths["datasets"]["vrsbench"]["images_val_zip"] = str(archives["vrs_eval_500"])
    paths["datasets"]["rsicd"]["images_zip"] = str(archives["rsicd_eval_300"])
    paths["datasets"]["capera"]["videos_zip"] = str(archives["capera_eval_200"])
    (root / "plan.yaml").write_text(yaml.safe_dump(plan, allow_unicode=True), encoding="utf-8")
    (root / "paths.yaml").write_text(yaml.safe_dump(paths), encoding="utf-8")
    return root, plan, ["--outputs", str(root), "--work", str(root / "test_is"), "--out", str(root / "son_test"),
                        "--config", str(root / "plan.yaml"), "--paths", str(root / "paths.yaml")]


def test_final_test_runs_once_and_resumes(final, monkeypatch):
    root, plan, args = final
    out = root / "son_test"
    assert final_test.main([*args, "--check"]) == 0 and not out.exists()  # denetim test metni üretmez
    assert final_test.main(args) == 0
    result = json.loads((out / "son_test.json").read_text(encoding="utf-8"))
    names = {f"{n}_{m}_tohum{s}" for n, spec in plan["sets"].items() for m in spec["new"].values() for s in (43, 44)}
    assert {p.stem for p in (out / "denemeler").iterdir()} == names and len(names) == 8
    video = result["sets"]["capera_eval_200"]
    assert video["n"] == 3 and len(video["f1_differences"]) == 4
    assert {m: len(r["runs"]) for m, r in video["models"].items()} == {
        "ResNet-18 sıfırdan (eski)": 1, "ResNet-18 VRSBench ağırlıklı (eski)": 1, "Qwen3-VL-30B (eğitimsiz)": 1,
        "ResNet-50 sıfırdan (yeni)": 2, "ResNet-50 VRSBench ağırlıklı (ek)": 2}
    record = json.loads((out / "denemeler/capera_eval_200_goruntu_tohum43.json").read_text(encoding="utf-8"))["identity"]
    assert record["beams"] == 5
    assert record["checkpoint_sha256"] == digest(root / "cikti/egitimler/resnet50_goruntu_ikinci_tohum43/best.pt")
    # Oturum kapandı: hiçbir test metni yeniden üretilmez, arşivlere dokunulmaz.
    before = (out / "son_test.md").read_text(encoding="utf-8")
    shutil.rmtree(root / "test_is")
    monkeypatch.setattr(final_test, "prepare_subset", lambda *a: pytest.fail("yeniden hazırlandı"))
    assert final_test.main(args) == 0
    assert (out / "son_test.md").read_text(encoding="utf-8") == before


def test_wrong_inputs_stop_before_any_test_text(final):
    root, plan, args = final

    def stops(path, change, match):
        original = path.read_text(encoding="utf-8")
        path.write_text(change(original), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            final_test.main(args)
        path.write_text(original, encoding="utf-8")

    def decision(text):
        saved = json.loads(text)
        saved["decision"]["selected"] = "goruntu"
        return json.dumps(saved)

    def loss(text):
        saved = json.loads(text)
        saved["losses"]["goruntu"]["ikinci"][1] += 1
        return json.dumps(saved)

    spec = plan["sets"]["rsicd_eval_300"]
    stops(root / "cikti/capera.json", decision, "karar")
    stops(root / "cikti/capera.json", loss, "uyuşmuyor")
    stops(root / spec["references"], lambda t: t + "\n", "beklenen sürüm değil")
    stops(root / spec["saved"]["Qwen3-VL-30B (eğitimsiz)"], lambda t: t.split("\n", 1)[1], "Eksik eşleşme")
    assert not (root / "son_test").exists()
