"""YOLO sürümlerini aynı veri, ayar ve tohumlarla eğitip karşılaştırır.

    python -m src.detection.version_trial --work /content/yolo_surum --out <Drive>/yolo_surum [--batch 4]
    python -m src.detection.version_trial --work /content/yolo_deneme --out <Drive>/yolo_surum --probe

Önce: python -m src.detection.visdrone_to_yolo --config configs/detection.yaml   (yalnızca visdrone_train inmiş olmalı)

Kurallar (sonuçlardan önce yazıldı; ayrıntısı README, "YOLO sürümleri"):
1. Ölçü, ayrılan 6 dizide bütün sınıfların mAP50-95 ortalamasıdır (COCO aracı, CenterNet ile aynı kod).
2. Ortalaması en yüksek iki sürüm ayar aramasına geçer.
3. Bir sürüme "YOLO11m'den iyi" denmesi için ortalama kazancın, iki sürümün tohumlar arasındaki en büyük
   oynamasından fazla olması gerekir.
4. Bir sürüm belleğe sığmazsa bütün sürümler daha küçük aynı yığınla eğitilir.
Test dizilerine bakılmaz.

--probe seçime girmez: her sürümü verinin küçük bir parçasıyla bir tur eğitip bellek ve süre verir.
Eğitim yerel diske yazar, her turdan sonra --out altına kopyalanır; aynı komut yarıda kalan işi sürdürür.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from src.captioning.batch import atomic_json
from src.captioning.dataset import digest
from src.common.config import load_config
from src.detection.centernet_compare import coco_ground_truth, coco_rows, score_classes
from src.detection.compare import summarize_training

PROBE_FRACTION = 0.05
EXPECTED_SEQUENCES = (50, 6)


def mean(values):
    return sum(values) / len(values)


def data_fingerprint(data_dir: Path) -> str:
    """Eğitim ve doğrulama etiketlerinin özeti: başka kare, dizi veya kutu kullanılırsa değişir."""
    h = hashlib.sha256()
    for split in ("train", "val"):
        files = sorted((data_dir / "labels" / split).glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"{data_dir / 'labels' / split}: önce visdrone_to_yolo çalıştırılmalı")
        for f in files:
            h.update(f"{split}/{f.name}\n".encode())
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def check_sequences(data_dir: Path) -> None:
    """Resmî doğrulama zip'i inmişse ayrım değişir ve son testin dizileri kullanılmış olur."""
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))
    found = tuple(stats[s]["sequences"] for s in ("train", "val"))
    if found != EXPECTED_SEQUENCES:
        raise ValueError(f"Dizi ayrımı {found}, beklenen {EXPECTED_SEQUENCES}. Yalnızca visdrone_train indirilmeli.")


def copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    temp = dst.with_name(dst.name + ".partial")
    shutil.copyfile(src, temp)
    os.replace(temp, dst)


def fit(model, settings: dict, run_dir: Path, data_yaml: Path, seed: int, mirror: Path | None, **extra) -> int:
    """Eğitir ve en yüksek ekran kartı belleğini (bayt) döndürür. Yarım kalan eğitim run_dir'deki last.pt'den sürer."""
    import torch

    def check_batch(trainer):
        if trainer.batch_size != settings["batch"]:  # ultralytics bellek yetmeyince yığını sessizce yarıya indirir
            raise MemoryError(f"{run_dir.name}: batch {settings['batch']} belleğe sığmadı. Bütün sürümleri "
                              f"--batch {settings['batch'] // 2} ve yeni bir --out ile eğitin.")

    def save(trainer):
        # last.pt en son kopyalanır: Drive'daki last.pt varsa ötekiler en az o tur kadar yenidir.
        for path in (trainer.best, trainer.csv, trainer.last):
            if path.exists():
                copy_atomic(path, mirror / path.name)

    model.add_callback("on_train_batch_start", check_batch)
    if mirror:
        model.add_callback("on_model_save", save)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if (run_dir / "weights" / "last.pt").exists():
        model.train(resume=True)
    else:
        model.train(data=str(data_yaml), project=str(run_dir.parent), name=run_dir.name, exist_ok=True, seed=seed,
                    **settings, **extra)
    return torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0


def restore(mirror: Path, run_dir: Path) -> int:
    """Drive'daki yarım eğitimi yerel diske alır; biten tur sayısını döndürür (yoksa 0)."""
    import torch
    if not (mirror / "last.pt").exists():
        return 0
    for name, target in (("best.pt", "weights/best.pt"), ("results.csv", "results.csv"), ("last.pt", "weights/last.pt")):
        copy_atomic(mirror / name, run_dir / target)
    epochs = torch.load(run_dir / "weights/last.pt", map_location="cpu", weights_only=False)["epoch"] + 1
    lines = (run_dir / "results.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    (run_dir / "results.csv").write_text("".join(lines[:epochs + 1]), encoding="utf-8")  # yeniden koşulacak turu sil
    return epochs


def score_weights(weights: Path, gt: dict, images: list[Path], predict: dict, imgsz: int) -> tuple[list[dict], float]:
    """(sınıf başına COCO puanları, kare başına ortalama model süresi ms)"""
    from ultralytics import YOLO
    model, preds, times = YOLO(str(weights)), [], []
    for i, path in enumerate(images):
        for r in model.predict(source=str(path), stream=True, imgsz=imgsz, verbose=False, **predict):
            preds += coco_rows(i, r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
            times.append(r.speed["inference"])
    return score_classes(gt, preds), mean(times[1:] or times)  # ilk kare hazırlık süresini de içerir


def make_identity(cfg: dict, version: str, seed: int, data_sha256: str) -> dict:
    """Bir eğitimi belirleyen her şey; kayıt ancak bu aynıysa yeniden kullanılır."""
    return {"version": version, "weights": cfg["versions"][version], "seed": seed, "train": cfg["train"],
            "predict": cfg["predict"], "ultralytics": cfg["ultralytics"], "data_sha256": data_sha256}


def run_one(a, cfg: dict, name: str, version: str, seed: int, data: dict) -> dict:
    """Bir eğitim ve puanı. Bitmişse kaydı okunur."""
    import torch
    from ultralytics import YOLO
    settings = cfg["train"]
    identity = make_identity(cfg, version, seed, data["sha256"])
    record, mirror, run_dir = a.out / "denemeler" / f"{name}.json", a.out / "suren" / name, a.work / name
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError(f"{record}: kayıtlı ayar veya veri farklı, yeni bir --out seçin")
        return saved
    if (mirror / "kimlik.json").exists():
        if json.loads((mirror / "kimlik.json").read_text(encoding="utf-8")) != identity:
            raise ValueError(f"{mirror}: yarım kalan eğitimin ayarı veya verisi farklı, yeni bir --out seçin")
    else:
        mirror.mkdir(parents=True, exist_ok=True)
        atomic_json(mirror / "kimlik.json", identity)
    if run_dir.exists():
        shutil.rmtree(run_dir)  # --work altındaki kendi klasörümüz; geçerli kopya Drive'dadır
    done = restore(mirror, run_dir)
    print(f"\n=== {name}: {done}/{settings['epochs']} tur bitmiş ===", flush=True)
    memory, start = 0, a.work / "baslangic" / cfg["versions"][version]
    if done < settings["epochs"]:
        start.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(run_dir / "weights/last.pt" if done else start))
        memory = fit(model, settings, run_dir, data["yaml"], seed, mirror)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    info = summarize_training(run_dir / "results.csv")
    if info["epochs_run"] != settings["epochs"]:
        raise RuntimeError(f"{name}: {info['epochs_run']} tur bitti, {settings['epochs']} bekleniyordu")
    best = run_dir / "weights/best.pt"
    classes, speed = score_weights(best, data["gt"], data["images"], cfg["predict"], settings["imgsz"])
    kept = a.out / "agirliklar" / name / "best.pt"
    copy_atomic(best, kept)
    copy_atomic(run_dir / "results.csv", kept.with_name("results.csv"))
    result = {"identity": identity, "map50_95": classes[0]["mAP_50_95"], "map50": classes[0]["AP50"],
              "classes": {r["class"]: {"map50_95": r["mAP_50_95"], "map50": r["AP50"]} for r in classes},
              "best_epoch": info["best_epoch"], "resumed_from": done, "checkpoint_sha256": digest(kept),
              "inference_ms": speed, "peak_memory_gb": memory / 1e9,
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    record.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(record, result)
    try:
        shutil.rmtree(mirror)  # yarım eğitimin kopyası; kalıcı ağırlık agirliklar/ altında
    except OSError as error:  # Drive klasörü göstermeyebilir; puan yazıldı, sıradaki eğitim beklemesin
        print(f"Uyarı: {mirror} silinemedi ({error}). Sonuç kaydedildi, sıradaki eğitime geçiliyor.", flush=True)
    print(f"{name}: mAP50-95 {result['map50_95']:.4f}, en iyi tur {result['best_epoch']}", flush=True)
    return result


def decide(scores: dict[str, list[float]], baseline: str) -> dict:
    """scores[sürüm]: tohum başına mAP50-95."""
    order = sorted(scores, key=lambda v: -mean(scores[v]))
    against = {}
    for version, values in scores.items():
        if version != baseline:
            base = scores[baseline]
            gain, spread = mean(values) - mean(base), max(max(v) - min(v) for v in (base, values))
            against[version] = {"gain": gain, "largest_seed_spread": spread, "better": gain > spread,
                                "gain_per_seed": [x - y for x, y in zip(values, base, strict=True)]}
    return {"order": order, "next_stage": order[:2], "against_baseline": against}


def table(result: dict) -> str:
    seeds, d = result["seeds"], result["decision"]
    lines = [f"Doğrulama: ayrılan 6 dizi, {result['n_images']} kare. Test sonucu değildir.", "",
             f"| Sürüm | {' | '.join(f'Tohum {s}' for s in seeds)} | mAP50-95 ort. | mAP50 ort. | En iyi turlar | "
             "Kare başına ms |", "|---|" + "---:|" * (len(seeds) + 4)]
    for v in d["order"]:
        rows = result["runs"][v]
        scores = [r["map50_95"] for r in rows]
        lines.append(f"| {v} | {' | '.join(f'{x:.4f}' for x in scores)} | {mean(scores):.4f} | "
                     f"{mean([r['map50'] for r in rows]):.4f} | {', '.join(str(r['best_epoch']) for r in rows)} | "
                     f"{mean([r['inference_ms'] for r in rows]):.1f} |")
    names = [c for c in result["runs"][d["order"][0]][0]["classes"] if c != "tum"]
    lines += ["", f"| Sınıf (mAP50-95 ort.) | {' | '.join(d['order'])} |", "|---|" + "---:|" * len(d["order"])]
    for c in names:
        values = [mean([r["classes"][c]["map50_95"] for r in result["runs"][v]]) for v in d["order"]]
        lines.append(f"| {c} | {' | '.join(f'{x:.3f}' for x in values)} |")
    lines.append("")
    for v, c in d["against_baseline"].items():
        lines.append(f"{v}, {result['baseline']}'ye göre {c['gain']:+.4f} (tohum oynaması {c['largest_seed_spread']:.4f}): "
                     f"{'daha iyi' if c['better'] else 'daha iyi olduğu gösterilemedi'}; "
                     f"tohum tohum {', '.join(f'{g:+.4f}' for g in c['gain_per_seed'])}")
    devices = sorted({r["device"] for rows in result["runs"].values() for r in rows})
    if len(devices) > 1:
        lines.append(f"Süreler farklı kartlarda ölçüldü ({', '.join(devices)}), sürümler arasında karşılaştırılmaz.")
    return "\n".join([*lines, f"Ayar aramasına geçen: {', '.join(d['next_stage'])}"]) + "\n"


def probe(a, cfg: dict, data_yaml: Path) -> dict:
    """Kısa bellek ve süre denemesi. Sığmayan sürümde fit() durur."""
    from ultralytics import YOLO
    settings = {**cfg["train"], "epochs": 1, "close_mosaic": 0}
    rows = {}
    for version, weights in cfg["versions"].items():
        run_dir = a.work / f"deneme_{version}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        start = a.work / "baslangic" / weights
        start.parent.mkdir(parents=True, exist_ok=True)
        model, begin = YOLO(str(start)), time.perf_counter()
        memory = fit(model, settings, run_dir, data_yaml, cfg["seeds"][0], None, fraction=PROBE_FRACTION)
        rows[version] = {"minutes": (time.perf_counter() - begin) / 60, "peak_memory_gb": memory / 1e9}
        print(f"{version}: {rows[version]['peak_memory_gb']:.1f} GB, {rows[version]['minutes']:.1f} dk "
              f"(verinin %{PROBE_FRACTION * 100:.0f}'i, bir tur, hazırlık dahil)", flush=True)
    atomic_json(a.out / f"deneme_batch{settings['batch']}.json", rows)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/yolo_surum.yaml")
    ap.add_argument("--work", type=Path, required=True, help="Yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True, help="Kalıcı klasör (Drive)")
    ap.add_argument("--batch", type=int, help="Bütün sürümler için; config'teki değerin yerine")
    ap.add_argument("--probe", action="store_true", help="Yalnızca bellek ve süre denemesi")
    a = ap.parse_args(argv)
    a.work, a.out = a.work.resolve(), a.out.resolve()  # ultralytics göreli yolu kendi klasörüne göre yorumlar

    import ultralytics
    cfg = load_config(a.config)
    if ultralytics.__version__ != str(cfg["ultralytics"]):
        raise RuntimeError(f"ultralytics {ultralytics.__version__} kurulu, {cfg['ultralytics']} gerekli")
    if a.batch:
        cfg["train"]["batch"] = a.batch
    det_cfg = load_config(cfg["detection"])
    data_dir = Path(det_cfg["convert"]["out_dir"])
    check_sequences(data_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.probe:
        probe(a, cfg, data_dir / "data.yaml")
        return 0
    gt, images = coco_ground_truth(data_dir, [c["name"] for c in det_cfg["classes"]])
    data = {"yaml": data_dir / "data.yaml", "sha256": data_fingerprint(data_dir), "gt": gt, "images": images}
    runs = {v: [] for v in cfg["versions"]}
    for seed in cfg["seeds"]:  # tohum tohum: iş yarıda kalsa da sürümler eşit sayıda eğitilmiş olur
        for version in cfg["versions"]:
            runs[version].append(run_one(a, cfg, f"{version}_tohum{seed}", version, seed, data))
    result = {"baseline": cfg["baseline"], "seeds": cfg["seeds"], "train": cfg["train"], "n_images": len(images),
              "runs": runs, "note": "Ayrılan 6 doğrulama dizisi; test puanı değildir.",
              "decision": decide({v: [r["map50_95"] for r in rows] for v, rows in runs.items()}, cfg["baseline"])}
    atomic_json(a.out / "surumler.json", result)
    (a.out / "surumler.md").write_text(table(result), encoding="utf-8")
    print("\n" + table(result))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
