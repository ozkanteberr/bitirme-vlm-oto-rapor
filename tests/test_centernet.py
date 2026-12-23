import json

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
cv2 = pytest.importorskip("cv2")

from src.detection import centernet as cn
from src.detection import centernet_train as ct
from src.detection.centernet_compare import coco_ground_truth, coco_rows, score, score_classes


def ideal_outputs(t):
    """Hedefin kendisini veren kusursuz model çıktısı."""
    heat = torch.from_numpy(t["heat"])[None].clamp(1e-4, 1 - 1e-4)
    return torch.logit(heat), torch.from_numpy(t["wh"])[None], torch.from_numpy(t["off"])[None]


def test_encode_decode_roundtrip():
    boxes = np.array([[10, 20, 50, 44], [100, 60, 107, 75], [30, 90, 90, 120]], np.float32)
    classes = np.array([3, 0, 3])
    t = cn.encode(boxes, classes, 10, 128, 160)
    assert t["heat"].shape == (10, 32, 40) and (t["heat"] == 1).sum() == 3 and t["mask"].sum() == 3
    b, s, c = (x[0] for x in cn.decode(ideal_outputs(t), 50))
    keep = s > 0.9
    assert keep.sum() == 3
    got = sorted((int(k), *map(float, bb)) for bb, k in zip(b[keep], c[keep]))
    want = sorted((int(k), *map(float, bb)) for bb, k in zip(boxes, classes))
    assert np.allclose(got, want, atol=1e-3)


def test_encode_ignores_centres_outside_and_clips_gaussian():
    boxes = np.array([[-40, 0, 10, 20], [0, 0, 60, 60]], np.float32)
    t = cn.encode(boxes, np.array([1, 2]), 3, 64, 64)
    assert t["heat"][1].max() == 0 and t["heat"][2].max() == 1


@pytest.mark.parametrize("h,w", [(3, 3), (20, 60), (100, 40)])
def test_gaussian_radius_keeps_overlap(h, w):
    r = cn.gaussian_radius(h, w)
    inter, union = (h - r) * (w - r), 2 * h * w - (h - r) * (w - r)  # iki köşe aynı yöne r kayarsa
    assert inter / union >= 0.7 and r >= 0


def test_loss_prefers_right_answer():
    t = cn.encode(np.array([[10, 10, 40, 40]], np.float32), np.array([1]), 3, 64, 64)
    target = {k: torch.from_numpy(v)[None] for k, v in t.items()}
    good, _ = cn.centernet_loss(ideal_outputs(t), target, 0.1, 1.0)
    zero = torch.zeros(1, 3, 16, 16), torch.zeros(1, 2, 16, 16), torch.zeros(1, 2, 16, 16)
    bad, _ = cn.centernet_loss(zero, target, 0.1, 1.0)
    assert good < 0.05 < bad
    empty = {k: torch.zeros_like(v) for k, v in target.items()}
    assert torch.isfinite(cn.centernet_loss(zero, empty, 0.1, 1.0)[0])


def test_network_can_memorise_one_image():
    torch.manual_seed(0)
    img, boxes = np.full((96, 160, 3), 110, np.uint8), np.array([[10, 12, 46, 44], [100, 40, 136, 72]], np.float32)
    img[12:44, 10:46], img[40:72, 100:136] = (250, 40, 40), (40, 40, 250)
    target = {k: torch.from_numpy(v)[None].repeat(2, 1, 1, 1)
              for k, v in cn.encode(boxes, np.array([0, 1]), 2, 96, 160).items()}
    x = torch.from_numpy(img).permute(2, 0, 1)[None].repeat(2, 1, 1, 1)
    model = cn.CenterNet(2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(50):
        loss, parts = cn.centernet_loss(model(x), target, 0.1, 1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert parts["heat"] < 0.3
    b, s, c = (t[0] for t in cn.decode(model(x), 2))
    assert sorted(c.tolist()) == [0, 1] and s.min() > 0.4
    for box, k in zip(b.tolist(), c.tolist()):
        assert np.abs(np.array(box) - boxes[k]).max() < 6


def test_load_coco_maps_classes_and_rejects_missing_layers():
    coco, model = cn.CenterNet(80), cn.CenterNet(3)
    state = coco.state_dict()
    cn.load_coco(model, state, [2, 0, 2])
    w = model.bbox_head["heatmap_head"][2].weight
    assert torch.equal(w[0], w[2]) and torch.equal(w[1], state["bbox_head.heatmap_head.2.weight"][0])
    state.pop("backbone.conv1.weight")
    with pytest.raises(RuntimeError):
        cn.load_coco(model, state, [2, 0, 2])


def test_layer_names_follow_mmdetection():
    names = set(cn.CenterNet(80).state_dict())
    for n in ("backbone.layer2.0.downsample.0.weight", "neck.deconv_layers.0.conv.weight",
              "neck.deconv_layers.0.conv.conv_offset.bias", "neck.deconv_layers.5.bn.running_mean",
              "bbox_head.wh_head.2.bias"):
        assert n in names
    assert "neck.deconv_layers.0.conv.bias" not in names


def test_crop_boxes_uses_centre():
    b = np.array([[-10, 0, 30, 20], [-30, 0, 10, 20], [90, 40, 130, 60]], np.float32)
    out, c = ct.crop_boxes(b, np.array([1, 2, 3]), 120, 50)
    assert c.tolist() == [1] and out[0].tolist() == [0, 0, 30, 20]


# ---------------------------------------------------------------- uçtan uca, yapay veri
@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    colours = [(250, 40, 40), (40, 40, 250)]
    for split, n in (("train", 8), ("val", 4)):
        (data / "images" / split).mkdir(parents=True)
        (data / "labels" / split).mkdir(parents=True)
        for i in range(n):
            img, lines = np.full((96, 160, 3), 110, np.uint8), []
            for k in range(2):
                x, y = int(rng.integers(0, 40)) + 80 * k, int(rng.integers(0, 50))
                img[y:y + 32, x:x + 36] = colours[k]
                lines.append(f"{k} {(x + 18) / 160} {(y + 16) / 96} {36 / 160} {32 / 96}")
            cv2.imwrite(str(data / "images" / split / f"dizi_{i:07d}.jpg"), img[..., ::-1])
            (data / "labels" / split / f"dizi_{i:07d}.txt").write_text("\n".join(lines), encoding="utf-8")
    det = {"classes": [{"name": "kirmizi"}, {"name": "mavi"}], "convert": {"out_dir": str(data)}}
    (tmp_path / "det.yaml").write_text(yaml.safe_dump(det), encoding="utf-8")
    cfg = {"detection": str(tmp_path / "det.yaml"),
           "pretrained": {"url": "", "coco_index": {"kirmizi": 0, "mavi": 2}},
           "train": {"epochs": 2, "imgsz": 160, "crop": [96, 160], "scale": [0.9, 1.1], "flip": 0.5, "color": 0.1,
                     "batch": 4, "workers": 0, "lr": 0.002, "weight_decay": 0.0001, "warmup_steps": 5,
                     "grad_clip": 35.0, "ema": 0.9, "wh_weight": 0.1, "offset_weight": 1.0, "seed": 42,
                     "out_dir": str(tmp_path / "yerel"), "mirror_dir": str(tmp_path / "drive" / "detection"),
                     "name": "centernet_test"},
           "predict": {"conf": 0.001, "iou": 0.7, "max_det": 100}}
    path = tmp_path / "cn.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.manual_seed(0)
    state = cn.CenterNet(80).state_dict()
    monkeypatch.setattr(ct, "coco_state", lambda url: state)
    return tmp_path, path, data


def test_ground_truth_and_scores(tiny):
    _, _, data = tiny
    gt, paths = coco_ground_truth(data, ["kirmizi", "mavi", "yok"])
    assert len(gt["images"]) == 4 == len(paths) and len(gt["annotations"]) == 8
    preds = []
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        preds += coco_rows(a["image_id"], torch.tensor([[x, y, x + w, y + h]]), torch.tensor([0.9]),
                           torch.tensor([a["category_id"] - 1]))
    assert score(gt, preds)["mAP_50_95"] > 0.99
    rows = score_classes(gt, [p for p in preds if p["category_id"] == 1])
    by = {r["class"]: r["AP50"] for r in rows}
    assert by["kirmizi"] > 0.99 and by["mavi"] == 0 and "yok" not in by


def test_augmented_boxes_stay_on_objects(tiny):
    """Ölçek, kırpma ve çevirmeden sonra hedef kutunun içi nesnenin renginde, hemen dışı değil."""
    from src.common.config import load_config
    _, cfg, data = tiny
    tr = {**load_config(cfg)["train"], "scale": [0.6, 1.6], "color": 0}
    ds, checked = ct.VisDroneCenter(data, 2, tr), 0
    for _ in range(12):
        for i in range(len(ds)):
            img, t = ds[i]
            b, s, c = (x[0] for x in cn.decode(ideal_outputs({k: v.numpy() for k, v in t.items()}), 4))
            for (x1, y1, x2, y2), k in zip(b[s > 0.9].round().int().tolist(), c[s > 0.9].tolist()):
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue
                strong, weak = (0, 2) if k == 0 else (2, 0)
                inner = img[:, y1 + 4:y2 - 4, x1 + 4:x2 - 4].float()  # kenarlar JPEG ve ölçekle bulanır
                assert inner[strong].min() > 200 and inner[weak].max() < 90
                checked += 1
    assert checked > 100


@pytest.mark.parametrize("flip", [0, 1])
@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_no_pixel_shift_between_image_and_boxes(tmp_path, flip, scale):
    """Nesnenin görüntüdeki ağırlık merkezi ile kutunun merkezi aynı olmalı (kayma < 0,3 piksel)."""
    for d in ("images", "labels"):
        (tmp_path / d / "train").mkdir(parents=True)
    img = np.zeros((96, 160, 3), np.uint8)
    img[40:56, 60:84] = 255
    cv2.imwrite(str(tmp_path / "images" / "train" / "a_1.png"), img)
    (tmp_path / "images" / "train" / "a_1.png").rename(tmp_path / "images" / "train" / "a_1.jpg")
    (tmp_path / "labels" / "train" / "a_1.txt").write_text(f"0 {72 / 160} 0.5 {24 / 160} {16 / 96}")
    ds = ct.VisDroneCenter(tmp_path, 1, {"seed": 0, "crop": [96, 160], "imgsz": 160, "scale": [scale, scale],
                                         "flip": flip, "color": 0})
    for _ in range(5):
        out, t = ds[0]
        g = out[0].numpy().astype(float)
        ys, xs = np.mgrid[0:96, 0:160] + 0.5
        if not t["mask"].any() or g[0].any() or g[-1].any() or g[:, 0].any() or g[:, -1].any():
            continue
        b = cn.decode(ideal_outputs({k: v.numpy() for k, v in t.items()}), 1)[0][0, 0].tolist()
        assert abs((xs * g).sum() / g.sum() - (b[0] + b[2]) / 2) < 0.3
        assert abs((ys * g).sum() / g.sum() - (b[1] + b[3]) / 2) < 0.3


def test_train_resume_and_detector(tiny, monkeypatch):
    root, cfg, data = tiny
    (root / "drive").mkdir()
    run = root / "yerel" / "centernet_test"
    assert ct.main(["--config", str(cfg), "--epochs", "4"]) == 0
    rows = (run / "results.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 5
    best = torch.load(run / "best.pt", weights_only=True)
    assert best["names"] == ["kirmizi", "mavi"]
    # Bilgisayar silinse de Drive kopyasından sürer; bitmiş eğitim yeniden koşmaz
    import shutil
    shutil.rmtree(run)
    monkeypatch.setattr(ct, "coco_state", lambda url: pytest.fail("baştan başlamamalı"))
    assert ct.main(["--config", str(cfg), "--epochs", "4"]) == 0
    assert (run / "best.pt").exists()
    with pytest.raises(SystemExit):
        ct.main(["--config", str(cfg), "--epochs", "4", "--lr", "0.1"])
    # Tahmin sınıfı kare klasöründe YOLO ile aynı biçimde sonuç verir
    det = cn.load_detector(run / "best.pt")
    out = list(det.predict(source=str(data / "images" / "val"), conf=0.0, iou=0.6, imgsz=160))
    assert len(out) == 4 and out[0].boxes.xyxy.shape[1] == 4
    from src.tracking.tune import detect_sequence
    dets = detect_sequence(det, data / "images" / "val", 0.2, 0.6, 160)
    assert len(dets) == 4 and dets[0].xyxy.dtype == np.float32


def test_resume_continues_and_skips_broken_file(tiny):
    root, cfg, _ = tiny
    args = ["--config", str(cfg), "--epochs", "3"]
    real, calls = ct.save, []

    def stop_after_two(obj, path):
        real(obj, path)
        if path.name in ct.CHECKPOINTS:
            calls.append(path.name)
            if len(calls) == 2:
                raise KeyboardInterrupt
    ct.save = stop_after_two
    try:
        with pytest.raises(KeyboardInterrupt):
            ct.main(args)
    finally:
        ct.save = real
    run = root / "yerel" / "centernet_test"
    (run / "son_b.pt").write_bytes(b"yarim")          # 2. epoch kaydı bozuldu
    assert ct.newest_checkpoint([run])["epoch"] == 1
    assert ct.main(args) == 0
    epochs = [r.split(",")[0] for r in (run / "results.csv").read_text(encoding="utf-8").splitlines()[1:]]
    assert epochs == ["1", "2", "3"]


def test_limit_val_keeps_ids_aligned(tiny):
    _, cfg, _ = tiny
    assert ct.main(["--config", str(cfg), "--epochs", "1", "--limit-val", "2", "--limit-train", "4",
                    "--name", "deneme"]) == 0


def test_real_config_is_consistent():
    from src.common.config import load_config
    cfg = load_config("configs/centernet.yaml")
    names = [c["name"] for c in load_config(cfg["detection"])["classes"]]
    assert set(cfg["pretrained"]["coco_index"]) == set(names)
    assert all(v % 32 == 0 for v in cfg["train"]["crop"])
    assert cn.is_centernet(cfg["train"]["name"])
    json.dumps(cfg)
