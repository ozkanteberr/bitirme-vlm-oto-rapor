import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import pipeline
from src.common.config import load_config
from src.tracking.track import run_tracker

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    p = tmp_path / "ornek.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for i in range(12):
        frame = np.zeros((96, 160, 3), np.uint8)
        frame[40:56, 5 + 8 * i:30 + 8 * i] = 200
        w.write(frame)
    w.release()
    return p


def source(video):
    return {"id": video.name, "dataset": "other", "media_type": "video", "width": 160, "height": 96, "fps": 10,
            "n_frames": 12, "duration_s": 1.2}


class FakeModules:
    """Gerçek modüllerin yerine geçer; hangi modülün ne ile çağrıldığını saklar."""

    def __init__(self, video, fail=()):
        self.video, self.fail, self.calls = video, set(fail), []

    def __call__(self, module, args, log):
        self.calls.append((module, args))
        if module in self.fail:
            raise RuntimeError("bilerek hata")
        get = lambda k: args[args.index(k) + 1] if k in args else None
        ev = (json.loads(Path(get("--merge")).read_text(encoding="utf-8")) if get("--merge")
              else {"schema_version": "0.1", "source": source(self.video), "modules": []})
        name = {"src.captioning.infer": "captioning", "src.events.predict": "events", "src.tracking.track": "tracking"}[module]
        ev["modules"].append({"name": name, "model": "sahte"})
        if name == "captioning":
            ev["caption"] = {"text_tr": "Bir yolda araç ilerliyor.", "prompt_id": "p"}
        if name == "tracking":
            ev["modules"].append({"name": "detection", "model": "centernet-r18-visdrone"})
            ev.update(detections=[], tracks=[], counts=[])
        Path(get("--out")).write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")


def options(video, tmp_path, **kw):
    for f in ("olay.joblib", "centernet.pt"):
        (tmp_path / f).write_bytes(f.encode())
    base = dict(video=str(video), image=None, dataset="other", out=str(tmp_path / "out"), caption=None,
                caption_config=str(ROOT / "configs/captioning.yaml"), events_model=str(tmp_path / "olay.joblib"),
                weights=str(tmp_path / "centernet.pt"), tracking_config=str(ROOT / "configs/tracking.yaml"), skip=[])
    return SimpleNamespace(**{**base, **kw})


def states(rows):
    return {r["adim"]: r["durum"] for r in rows}


def test_steps_are_chained_and_reused(video, tmp_path):
    fake, a = FakeModules(video), options(video, tmp_path)
    ev, rows = pipeline.hat(a, fake)
    assert states(rows) == {"betimleme": "tamam", "olay": "tamam", "takip": "tamam"}
    assert {m["name"] for m in ev["modules"]} == {"captioning", "events", "tracking", "detection"}
    assert fake.calls[1][1][fake.calls[1][1].index("--merge") + 1].endswith("1_betimleme.json")
    assert fake.calls[2][1][fake.calls[2][1].index("--merge") + 1].endswith("2_olay.json")

    _, rows = pipeline.hat(a, fake)
    assert set(states(rows).values()) == {"önceki sonuç"} and len(fake.calls) == 3
    (tmp_path / "centernet.pt").write_bytes(b"yeni agirlik")   # yalnızca takip yeniden çalışmalı
    _, rows = pipeline.hat(a, fake)
    assert states(rows) == {"betimleme": "önceki sonuç", "olay": "önceki sonuç", "takip": "tamam"}


def test_failed_step_does_not_stop_the_report(video, tmp_path):
    fake, a = FakeModules(video, fail={"src.captioning.infer", "src.events.predict"}), options(video, tmp_path)
    ev, rows = pipeline.hat(a, fake)
    assert states(rows) == {"betimleme": "hata", "olay": "hata", "takip": "tamam"}
    assert "--id" in fake.calls[2][1] and "--merge" not in fake.calls[2][1]
    assert ev["warnings"] == ["Betimleme çalıştırılamadı.", "Olay sınıflandırma çalıştırılamadı."]
    fake.fail.clear()                                          # hata giderilince baştan başlamadan tamamlanır
    ev, rows = pipeline.hat(a, fake)
    assert set(states(rows).values()) == {"tamam"} and not ev.get("warnings")


def test_missing_model_is_skipped_and_wrong_path_is_an_error(video, tmp_path):
    fake = FakeModules(video)
    a = options(video, tmp_path, events_model=None, weights=str(tmp_path / "yok.pt"))
    _, rows = pipeline.hat(a, fake)
    assert states(rows) == {"betimleme": "tamam", "olay": "atlandı", "takip": "hata"}
    assert len(fake.calls) == 1


def test_paid_caption_is_never_overwritten(video, tmp_path):
    fake, a = FakeModules(video), options(video, tmp_path)
    pipeline.hat(a, fake)
    before = (Path(a.out) / "1_betimleme.json").read_bytes()
    a.caption_config = str(tmp_path / "baska.yaml")
    Path(a.caption_config).write_text("prompt: baska", encoding="utf-8")
    _, rows = pipeline.hat(a, fake)
    assert states(rows)["betimleme"] == "hata" and (Path(a.out) / "1_betimleme.json").read_bytes() == before


def test_output_folder_belongs_to_one_input(video, tmp_path):
    a = options(video, tmp_path)
    pipeline.hat(a, FakeModules(video))
    other = tmp_path / "baska.mp4"
    other.write_bytes(video.read_bytes() + b"x")
    with pytest.raises(ValueError, match="başka bir girdi"):
        pipeline.hat(options(other, tmp_path), FakeModules(other))


def test_ready_caption_must_match_the_input(video, tmp_path):
    ready = tmp_path / "hazir.json"
    ev = {"schema_version": "0.1", "source": source(video), "modules": [{"name": "captioning", "model": "m"}],
          "caption": {"text_tr": "Bir yol.", "prompt_id": "p"}}
    ready.write_text(json.dumps(ev), encoding="utf-8")
    fake = FakeModules(video)
    out, rows = pipeline.hat(options(video, tmp_path, caption=str(ready)), fake)
    assert states(rows)["betimleme"] == "hazır dosya" and out["caption"]["text_tr"] == "Bir yol."
    assert "src.captioning.infer" not in [m for m, _ in fake.calls]
    ev["source"]["id"] = "baska.mp4"
    ready.write_text(json.dumps(ev), encoding="utf-8")
    _, rows = pipeline.hat(options(video, tmp_path, caption=str(ready), out=str(tmp_path / "o2")), fake)
    assert states(rows)["betimleme"] == "hata"


def test_tracker_works_with_a_detector_without_track(video):
    """CenterNet'in .track komutu yok: aynı ByteTrack tespitlerin üzerinde çalışmalı."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")

    class Moving:
        def predict(self, source, stream, conf, iou, imgsz, verbose):
            for i in range(12):
                yield SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor([[5. + 4 * i, 40, 45 + 4 * i, 70]]),
                                                            conf=torch.tensor([.9]), cls=torch.tensor([3.])))
    cfg = load_config(ROOT / "configs/tracking.yaml")
    cfg["tracker"] = str(ROOT / cfg["tracker"])
    obs = run_tracker(Moving(), video, cfg, 10.0, 10)
    assert len({o.track_id for o in obs}) == 1 and {o.cls for o in obs} == {3} and len(obs) >= 11


@pytest.fixture
def weights(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from src.detection.centernet import CenterNet
    names = [c["name"] for c in load_config(ROOT / "configs/detection.yaml")["classes"]]
    w = tmp_path / "centernet_deneme.pt"
    torch.manual_seed(0)
    model = CenterNet(len(names))
    torch.nn.init.constant_(model.bbox_head["wh_head"][-1].bias, 20.0)   # eğitimsiz model de kutu üretsin
    torch.save({"model": model.state_dict(), "names": names}, w)
    return w


def test_centernet_reads_bgr_arrays_like_files(video, weights):
    """S4 komutu kareleri dizi olarak verir; sonuç videodan okunanla aynı olmalı."""
    import cv2
    from src.detection.centernet import CenterNetDetector
    det = CenterNetDetector(weights, "cpu")
    frame = cv2.VideoCapture(str(video)).read()[1]
    frame[:, :, 0] = 90                                        # kanallar karışırsa sonuç değişsin
    png = video.with_name("kare.png")
    cv2.imwrite(str(png), frame)
    a, b = (det.predict(x, conf=0.0, imgsz=160)[0].boxes for x in (frame, str(png)))
    assert len(a.conf) and torch_equal(a.conf, b.conf) and torch_equal(a.xyxy, b.xyxy)


def torch_equal(a, b):
    import torch
    return torch.equal(a, b)


def test_real_commands_with_untrained_centernet(video, tmp_path, weights):
    """Gerçek takip, S4 ve rapor komutları; betimleme ve olay atlanır."""
    out = tmp_path / "gercek"
    code = pipeline.main(["--video", str(video), "--out", str(out), "--weights", str(weights), "--skip", "betimleme"])
    assert code == 0, (out / "3_takip.log").read_text(encoding="utf-8")
    ev = json.loads((out / "kanit.json").read_text(encoding="utf-8"))
    assert ev["source"]["id"] == video.name
    assert {m["model"] for m in ev["modules"]} == {"centernet-r18-visdrone", "bytetrack_ayarli"}
    assert "BELİRSİZ" in next((out / "rapor").glob("*.md")).read_text(encoding="utf-8")

    from src.detection import video as s4
    s3 = tmp_path / "s3.json"
    s3.write_text(json.dumps({"schema_version": "0.1", "source": source(video), "modules": []}), encoding="utf-8")
    assert s4.main(["--source", str(video), "--weights", str(weights), "--merge", str(s3), "--out", str(tmp_path / "s4.json"),
                    "--config", str(ROOT / "configs/tracking.yaml")]) == 0
    ev = json.loads((tmp_path / "s4.json").read_text(encoding="utf-8"))
    assert [m["model"] for m in ev["modules"]] == ["centernet-r18-visdrone"] and "tracks" not in ev
