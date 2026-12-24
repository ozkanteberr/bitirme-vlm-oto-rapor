"""VRSBench -> CapERA aktarımı: küçük gerçek eğitimlerle uçtan uca."""
import json

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.captioning.baseline import CaptionModel, load_frames
from src.captioning.compare_transfer import compare
from src.captioning.dataset import ROOT, read_ids
from src.captioning.run_baseline import main as pipeline
from src.captioning.train import main as train_main, spread_visual_positions
from src.common.config import load_config
from src.data.translate import text_key


def tiny():
    cfg = load_config(ROOT / "configs/baseline.yaml")
    cfg["model"].update(pretrained=False, d_model=16, nhead=2, num_layers=1, dim_feedforward=32,
                        dropout=0, max_tokens=64, max_frames=3)
    cfg["data"].update(image_size=32)
    cfg["tokenizer"].update(vocab_size=128)
    cfg["train"].update(epochs=1, batch_size=2, workers=0, device="cpu")
    cfg["fine_tune"].update(epochs=1)
    return cfg


def make_video(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for i in range(10):
        writer.write(np.full((48, 64, 3), (seed * 40 + i * 10) % 255, np.uint8))
    writer.release()


@pytest.fixture
def setup(tmp_path):
    torch.set_num_threads(1)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(tiny()), encoding="utf-8")
    manifests = []
    for name, color in (("train", "red"), ("validation", "blue")):
        image = tmp_path / f"{name}.png"
        Image.new("RGB", (32, 32), color).save(image)
        manifest = tmp_path / f"vrs_{name}.jsonl"
        manifest.write_text(json.dumps({"id": image.name, "dataset": "vrsbench", "media_type": "image",
                                        "path": str(image), "source_split": "train",
                                        "refs_tr": ["İki araç yolda ilerliyor ve bir bina görülüyor."]}) + "\n", encoding="utf-8")
        manifests.append(str(manifest))
    vrs = tmp_path / "vrs"
    donor_config = tmp_path / "donor.yaml"  # farklı tohum: ağırlıkların gerçekten taşındığı ayırt edilebilsin
    donor_config.write_text(yaml.safe_dump({**tiny(), "seed": 7}), encoding="utf-8")
    assert train_main(["--train-manifest", manifests[0], "--val-manifest", manifests[1], "--config", str(donor_config),
                       "--out", str(vrs)]) == 0
    ids = [f"Fire_{i:03d}.mp4" for i in range(1, 5)]
    for i, sid in enumerate(ids):
        make_video(tmp_path / "Videos/Tra/Fire" / sid, i)
        make_video(tmp_path / "Videos/Test/Fire" / sid, i + 5)  # testte aynı ad
    import zipfile
    archive = tmp_path / "ERA.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in (tmp_path / "Videos").rglob("*.mp4"):
            z.write(p, p.relative_to(tmp_path))
    captions = {"ERA_caption": [{"video_id": sid, "annotation": {"English_caption": [f"fire {sid} {k}" for k in range(2)]}}
                                for sid in ids]}
    for split in ("train", "test"):
        (tmp_path / f"{split}.json").write_text(json.dumps(captions), encoding="utf-8")
    paths = tmp_path / "paths.yaml"
    paths.write_text(yaml.safe_dump({"local_cache": str(tmp_path / "cache"), "datasets": {"capera": {
        "captions_train": str(tmp_path / "train.json"), "captions_test": str(tmp_path / "test.json"),
        "videos_zip": str(archive), "media_splits": {"train": ["Tra"], "test": ["Test"]}}}}), encoding="utf-8")
    translations = tmp_path / "capera_tr.jsonl"
    translations.write_text("".join(json.dumps({"key": text_key(t), "tr": "Araç yolda yanıyor.", "flags": []},
                                               ensure_ascii=False) + "\n"
                                    for r in captions["ERA_caption"] for t in r["annotation"]["English_caption"]),
                            encoding="utf-8")
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
    common = ["--dataset", "capera", "--ids", str(ids_file), "--translations", str(translations),
              "--paths", str(paths), "--config", str(config), "--frame-cache", str(tmp_path / "frames")]
    return tmp_path, vrs / "best.pt", common, manifests, config


def test_scratch_and_warm_start_share_tokenizer_and_data(setup):
    tmp, donor, common, _, _ = setup
    scratch, warm = tmp / "scratch", tmp / "warm"
    assert pipeline(common + ["--tokenizer-checkpoint", str(donor), "--out", str(scratch)]) == 0
    assert pipeline(common + ["--warm-start", str(donor), "--out", str(warm)]) == 0
    source = torch.load(donor, weights_only=True)
    for run in (scratch, warm):
        assert not (run / "tokenizer").exists()  # yeni tokenizer eğitilmedi
        for stage in ("frozen", "layer4_finetune"):
            state = torch.load(run / stage / "best.pt", weights_only=True)
            assert state["tokenizer"]["sha256"] == source["tokenizer"]["sha256"]
            assert "unknown_piece_fraction" in json.loads((run / stage / "token_lengths.json").read_text())["train"]
    # Donmuş aşamada kodlayıcı aynen VRSBench modelinden gelir, sıfırdan koşuda gelmez.
    key = "encoder.7.0.conv1.weight"
    assert torch.equal(torch.load(warm / "frozen/best.pt", weights_only=True)["model"][key], source["model"][key])
    assert not torch.equal(torch.load(scratch / "frozen/best.pt", weights_only=True)["model"][key], source["model"][key])
    # Eğitim videoları Tra klasöründen; aynı adlı test videosu karışmaz.
    media = json.loads((warm / "data/provenance.json").read_text())["media"]["archive_members"]
    assert all("/Tra/" in member for member in media.values())
    result = compare(scratch, warm)
    assert [r["start"] for r in result["rows"]] == ["sıfırdan"] * 2 + ["VRSBench ağırlıkları"] * 2
    with pytest.raises(ValueError, match="başlangıç"):
        compare(warm, scratch)
    # Kesinti sonrası aynı komut sürdürür; başlangıç değişirse durur.
    assert pipeline(common + ["--warm-start", str(donor), "--out", str(warm)]) == 0
    with pytest.raises(ValueError, match="değişmiş"):
        pipeline(common + ["--tokenizer-checkpoint", str(donor), "--out", str(warm)])


def test_same_dataset_or_changed_architecture_is_rejected(setup):
    tmp, donor, common, manifests, config = setup
    with pytest.raises(ValueError, match="farklı veri setleri"):
        train_main(["--train-manifest", manifests[0], "--val-manifest", manifests[1], "--config", str(config),
                    "--warm-start", str(donor), "--out", str(tmp / "bad")])
    changed = tiny()
    changed["model"]["d_model"] = 32
    config.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="mimari"):
        pipeline(common + ["--warm-start", str(donor), "--out", str(tmp / "bad2")])


def test_visual_positions_are_copied_to_every_frame():
    cfg = tiny()
    model = CaptionModel(10, cfg)
    first = model.visual_position.weight[:1].detach().clone()
    spread_visual_positions(model, cfg)
    assert torch.equal(model.visual_position.weight, first.repeat(3, 1))


def test_frame_cache_is_identical(tmp_path):
    make_video(tmp_path / "a.mp4", 1)
    plain = load_frames(tmp_path / "a.mp4", "video", tiny())
    written = load_frames(tmp_path / "a.mp4", "video", tiny(), cache_dir=tmp_path / "c")
    cached = load_frames(tmp_path / "a.mp4", "video", tiny(), cache_dir=tmp_path / "c")
    assert len(list((tmp_path / "c").glob("*.npy"))) == 1
    assert torch.equal(plain, written) and torch.equal(plain, cached)


def test_capera_train_list_is_complete():
    ids = read_ids(ROOT / "data/subsets/capera_train_1473.txt")
    assert len(ids) == 1473 and ids == sorted(ids)


def test_video_header_overstates_frame_count(tmp_path, monkeypatch):
    """Başlık fazla kare bildirirse gerçek kare sayısıyla örneklenir; çok eksikse video bozuk sayılır."""
    import cv2
    import numpy as np
    from src.captioning import baseline
    from src.evren import media
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for i in range(20):
        writer.write(np.full((64, 64, 3), i * 12, np.uint8))
    writer.release()
    levels = lambda: [round(f.mean() / 12) for f in baseline._video_frames(path, 4)]
    expected = [0, 6, 13, 19]
    assert levels() == expected
    real = media.video_info
    monkeypatch.setattr(media, "video_info", lambda p: {**real(p), "n_frames": 22})
    assert levels() == expected
    monkeypatch.setattr(media, "video_info", lambda p: {**real(p), "n_frames": 40})
    with pytest.raises(ValueError, match="bozuk"):
        levels()
