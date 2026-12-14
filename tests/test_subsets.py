"""make_subsets'i küçük sahte veriyle sınar: doğru sayılar, tabakalama, tekrarlanabilirlik."""
import collections
import json

import yaml

from src.data.make_subsets import build, capera_class, main, vrsbench_source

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
        "gold_40": {"from": {"vrs_eval_500": 4, "capera_eval_200": 3, "visdrone_val": 5}}}}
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
