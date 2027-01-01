"""make_subsets'i küçük sahte veriyle sınar: doğru sayılar, tabakalama, tekrarlanabilirlik."""
import collections
import json
from pathlib import Path

import yaml

from src.data.make_subsets import build, capera_class, main, vrsbench_source

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Baseball", "Fire", "Flood", "NonEvent", "Soccer"]


def fake_data(tmp_path):
    (tmp_path / "VRSBench").mkdir()
    (tmp_path / "CapERA").mkdir()
    (tmp_path / "RSICD").mkdir()
    vrs = [{"image_id": f"P{i:04d}_0000.png", "type": "caption"} for i in range(60)] + \
          [{"image_id": f"{i:05d}_0000.png", "type": "caption"} for i in range(40)]
    json.dump(vrs, open(tmp_path / "VRSBench/VRSBench_EVAL_Cap.json", "w"))
    cap = {"ERA_caption": [{"video_id": f"{c}_{k:03d}.mp4", "annotation": {}} for c in CLASSES for k in range(6)]}
    json.dump(cap, open(tmp_path / "CapERA/CapERA_DATASET_test.json", "w"))
    rs = {"images": [{"filename": f"{i}.jpg", "split": "test" if i % 2 else "train"} for i in range(80)]}
    json.dump(rs, open(tmp_path / "RSICD/dataset_rsicd.json", "w"))

    paths = {"data_root": str(tmp_path), "subsets_dir": str(tmp_path / "subsets"), "datasets": {
        "vrsbench": {"captions_eval": str(tmp_path / "VRSBench/VRSBench_EVAL_Cap.json")},
        "capera": {"captions_test": str(tmp_path / "CapERA/CapERA_DATASET_test.json")},
        "rsicd": {"captions": str(tmp_path / "RSICD/dataset_rsicd.json")}}}
    cfg = {"seed": 42, "subsets": {
        "vrs_eval_500": {"n": 20}, "capera_eval_200": {"n": 10}, "rsicd_eval_300": {"split": "test", "n": 15},
        "gold_40": {"from": {"vrs_eval_500": 4, "capera_eval_200": 3, "visdrone_val": ["uav1_v", "uav2_v"]}}}}
    return cfg, paths


def test_counts_and_strata(tmp_path):
    cfg, paths = fake_data(tmp_path)
    out, info = build(cfg, paths)
    assert len(out["vrs_eval_500"]) == 20
    assert collections.Counter(map(vrsbench_source, out["vrs_eval_500"])) == {"DOTA": 12, "DIOR": 8}  # 60/40 orantılı
    assert collections.Counter(map(capera_class, out["capera_eval_200"])) == {c: 2 for c in CLASSES}  # eşit
    assert len(out["rsicd_eval_300"]) == 15 and all(int(f[:-4]) % 2 for f in out["rsicd_eval_300"])
    gold_cap = [g for g in out["gold_40"] if g.startswith("capera/")]
    assert len(gold_cap) == 3 and len({capera_class(g[7:]) for g in gold_cap}) == 3  # farklı sınıflar
    assert all(g[9:] in out["vrs_eval_500"] for g in out["gold_40"] if g.startswith("vrsbench/"))
    assert out["gold_40"][-2:] == ["visdrone_mot/uav1_v.mp4", "visdrone_mot/uav2_v.mp4"] and len(out["gold_40"]) == 9


def test_frozen_gold_matches_config():
    cfg = yaml.safe_load((ROOT / "configs/subsets.yaml").read_text(encoding="utf-8"))["subsets"]["gold_40"]["from"]
    gold = (ROOT / "data/subsets/gold_40.txt").read_text(encoding="utf-8").split()
    n = collections.Counter(g.split("/")[0] for g in gold)
    assert n == {"vrsbench": cfg["vrs_eval_500"], "capera": cfg["capera_eval_200"], "visdrone_mot": 5}
    assert gold[-5:] == [f"visdrone_mot/{v}.mp4" for v in cfg["visdrone_val"]] and len(set(gold)) == 40


def test_reproducible(tmp_path):
    cfg, paths = fake_data(tmp_path)
    assert build(cfg, paths)[0] == build(cfg, paths)[0]


def test_refuses_overwrite(tmp_path):
    cfg, paths = fake_data(tmp_path)
    c, p = tmp_path / "s.yaml", tmp_path / "p.yaml"
    c.write_text(yaml.safe_dump(cfg)); p.write_text(yaml.safe_dump(paths))
    assert main(["--config", str(c), "--paths", str(p)]) == 0
    assert main(["--config", str(c), "--paths", str(p)]) == 1
    assert main(["--config", str(c), "--paths", str(p), "--force"]) == 0


def test_train_sample_added_without_touching_others(tmp_path):
    cfg, paths = fake_data(tmp_path)
    c, p, d = tmp_path / "s.yaml", tmp_path / "p.yaml", tmp_path / "subsets"
    c.write_text(yaml.safe_dump(cfg)); p.write_text(yaml.safe_dump(paths))
    assert main(["--config", str(c), "--paths", str(p)]) == 0
    before = {f.name: f.read_bytes() for f in d.glob("*.txt")}

    def rec(img, tag):
        return {"image": img, "conversations": [{"value": f"<image>\n[{tag}] x"}, {"value": "cevap"}]}
    train = [rec(f"P{i:04d}_0001.png", "caption") for i in range(50, 80)]   # P0050-59 değerlendirmede de var
    train += [rec(f"{i:05d}_0001.png", "caption") for i in range(100, 110)] + [rec("99999_0001.png", "vqa")]
    json.dump(train, open(tmp_path / "VRSBench/train.json", "w"))
    paths["datasets"]["vrsbench"]["captions_train"] = str(tmp_path / "VRSBench/train.json")
    cfg["subsets"]["vrs_train_5000"] = {"n": 12}
    c.write_text(yaml.safe_dump(cfg)); p.write_text(yaml.safe_dump(paths))
    assert main(["--config", str(c), "--paths", str(p)]) == 0

    ids = (d / "vrs_train_5000.txt").read_text().split()
    assert collections.Counter(map(vrsbench_source, ids)) == {"DOTA": 6, "DIOR": 6}
    assert "99999_0001.png" not in ids and not any("P0050" <= i[:5] <= "P0059" for i in ids)
    assert all((d / n).read_bytes() == b for n, b in before.items())
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert set(m["subsets"]) == set(cfg["subsets"]) and len(m["source_sha256"]) == 4
