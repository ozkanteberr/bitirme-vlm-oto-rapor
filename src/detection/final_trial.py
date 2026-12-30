"""YOLO: 1280 piksel, küçük nesne katmanı (P2) ve 20 turluk tam eğitim; üç bilgisayara bölünmüş.

    D="--out <Drive>/yolo_tam --search-out <Drive>/yolo_ayar --base-out <Drive>/yolo_surum"
    python -m src.detection.final_trial bellek      --work /content/yolo_tam $D                # T4'e sığıyor mu
    python -m src.detection.final_trial temel       --kisi eyup --work /content/yolo_tam $D    # YOLO11m, 20 tur; karar beklemez
    python -m src.detection.final_trial boyut       --kisi eyup --work /content/yolo_tam $D    # ayar kararından sonra
    python -m src.detection.final_trial boyut-karar $D
    python -m src.detection.final_trial secilen     --kisi eyup --work /content/yolo_tam $D    # seçilen model, 20 tur
    python -m src.detection.final_trial karar       $D

Kurallar (sonuçlardan önce yazıldı, README "YOLO sürümleri"):
1. 1280 piksel ve P2, seçilen ayarın 960 pikseldeki üç tohumuyla karşılaştırılır. Ortalama kazanç, iki tarafın tohumlar
   arasındaki en büyük oynamasından fazla olan aday geçer; ikisi de geçerse ortalaması yüksek olan alınır, birlikte denenmez.
2. Tam eğitimde seçilen model, bugünkü ayarlı YOLO11m'i aynı kuralla geçemezse YOLO11m kalır.
3. Sistemde, kalan modelin doğrulama puanı en yüksek tohumu kullanılır.
Kararlar bütün eğitimler bitmeden çıkmaz. Test dizilerine bakılmaz.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.common.config import load_config
from src.detection import hyper_trial as ht
from src.detection import version_trial as vt
from src.detection.centernet_compare import coco_ground_truth

CURRENT = "bugunku"


def changed(cfg: dict, **train) -> dict:
    return {**cfg, "train": {**cfg["train"], **train}}


def p2_config(cfg: dict, version: str) -> dict:
    """Aynı ayar, P2'li başlangıç dosyası; dosya adı eğitimin kimliğine girer."""
    return {**cfg, "versions": {**cfg["versions"], version: f"{version}-p2.pt"}}


def build_p2(folder: Path, weights: str, architecture: str, version: str, seed: int) -> Path:
    """P2'li başlangıç: adı ve boyutu tutan katmanlar COCO ağırlığından, kalanı tohuma bağlı rastgele."""
    import torch
    from ultralytics import YOLO
    folder.mkdir(parents=True, exist_ok=True)
    source = YOLO(str(folder / weights))
    torch.manual_seed(seed)
    model = YOLO(architecture)
    model.load(source.model)
    path = folder / f"{version}-p2.pt"
    model.save(path)
    if len(YOLO(str(path)).model.stride) != len(source.model.stride) + 1:
        raise RuntimeError(f"{path}: P2 katmanı eklenmemiş")
    return path


class Plan:
    """Ayarlar ve önceki aşamaların kararları."""

    def __init__(self, a):
        self.a, self.cfg = a, load_config(a.config)
        self.search = load_config(self.cfg["search"])
        self.base = load_config(self.search["base"])
        self.seeds = sorted(self.cfg["kisiler"].values())
        if self.seeds != sorted(self.base["seeds"]):
            raise ValueError("Tohumlar sürüm karşılaştırmasıyla aynı olmalı")

    def decision(self, path: Path, command: str) -> dict:
        if not path.exists():
            raise SystemExit(f"{path.name} yok; önce {command} çalışmalı.")
        return json.loads(path.read_text(encoding="utf-8"))

    def chosen(self) -> tuple[str, str, dict]:
        """Ayar aramasının seçtiği (sürüm, deneme, ayar)."""
        d = self.decision(self.a.search_out / "karar.json", "ayar aramasının kararı (hyper_trial karar)")
        cfg = self.base if d["trial"] == CURRENT else ht.trial_config(self.base, self.search["trials"][d["trial"]])
        if cfg["train"] != d["train"]:
            raise ValueError("karar.json'daki ayar, configs/yolo_ayar.yaml ile uyuşmuyor")
        return d["version"], d["trial"], cfg

    def size_configs(self) -> tuple[str, dict[str, dict]]:
        """Seçilen sürüm ve denenecek adaylar."""
        version, _, cfg = self.chosen()
        out = {str(self.cfg["imgsz"]): changed(cfg, imgsz=self.cfg["imgsz"])}
        if version in self.cfg["p2"]:
            out["p2"] = p2_config(cfg, version)
        return version, out

    def reference(self) -> list[dict]:
        """Seçilen ayarın 960 pikseldeki üç tohumu; önceki aşamalarda eğitildi."""
        version, trial, cfg = self.chosen()
        if trial == CURRENT:
            return [ht.read_run(self.a.base_out, cfg, f"{version}_tohum{s}", version, s) for s in self.seeds]
        return [ht.read_run(self.a.search_out, cfg, ht.run_name(version, trial, s), version, s) for s in self.seeds]

    def full_config(self, cfg: dict) -> dict:
        return changed(cfg, **self.cfg["full"])

    def baseline(self) -> tuple[str, dict]:
        return self.base["baseline"], self.full_config(self.base)

    def final(self) -> tuple[str, dict]:
        """Boyut kararından sonra tam eğitilecek model."""
        size = self.decision(self.a.out / "boyut.json", "boyut-karar")["chosen"]
        version, _, cfg = self.chosen()
        return version, self.full_config(cfg if size == str(cfg["train"]["imgsz"]) else self.size_configs()[1][size])

    def runs(self, stage: str, seed: int) -> list[tuple[str, str, dict]]:
        """(ad, sürüm, ayar)"""
        if stage == "temel":
            version, cfg = self.baseline()
            return [(f"tam_temel_tohum{seed}", version, cfg)]
        if stage == "boyut":
            version, sizes = self.size_configs()
            return [(f"{version}_{name}_tohum{seed}", version, cfg) for name, cfg in sizes.items()]
        if self.final() == self.baseline():
            return []
        version, cfg = self.final()
        return [(f"tam_secilen_tohum{seed}", version, cfg)]


def report(groups: dict[str, list[dict]], seeds: list[int], decision: dict, reference: str) -> list[str]:
    lines = ["Doğrulama: ayrılan 6 dizi. Test sonucu değildir.", "",
             f"| Model | {' | '.join(f'Tohum {s}' for s in seeds)} | mAP50-95 ort. | mAP50 ort. | Kare başına ms |",
             "|---|" + "---:|" * (len(seeds) + 3)]
    for name, rows in groups.items():
        lines.append(f"| {name} | {' | '.join(format(r['map50_95'], '.4f') for r in rows)} | "
                     f"{vt.mean([r['map50_95'] for r in rows]):.4f} | {vt.mean([r['map50'] for r in rows]):.4f} | "
                     f"{vt.mean([r['inference_ms'] for r in rows]):.1f} |")
    lines += ["", f"| Sınıf (mAP50-95 ort.) | {' | '.join(groups)} |", "|---|" + "---:|" * len(groups)]
    for c in (c for c in next(iter(groups.values()))[0]["classes"] if c != "tum"):
        values = [vt.mean([r["classes"][c]["map50_95"] for r in rows]) for rows in groups.values()]
        lines.append(f"| {c} | {' | '.join(f'{x:.3f}' for x in values)} |")
    lines.append("")
    for name, d in decision["against_baseline"].items():
        lines.append(f"{name}, {reference} ile fark {d['gain']:+.4f} (tohum oynaması {d['largest_seed_spread']:.4f}): "
                     f"{'daha iyi' if d['better'] else 'daha iyi olduğu gösterilemedi'}")
    devices = sorted({r["device"] for rows in groups.values() for r in rows})
    if len(devices) > 1:
        lines.append(f"Süreler farklı kartlarda ölçüldü ({', '.join(devices)}), karşılaştırılmaz.")
    return lines


def points(groups: dict[str, list[dict]]) -> dict[str, list[float]]:
    return {k: [r["map50_95"] for r in rows] for k, rows in groups.items()}


def size_decision(plan: Plan) -> dict:
    version, sizes = plan.size_configs()
    reference = str(plan.base["train"]["imgsz"])
    groups = {reference: plan.reference()}
    for name, cfg in sizes.items():
        groups[name] = [ht.read_run(plan.a.out, cfg, f"{version}_{name}_tohum{s}", version, s) for s in plan.seeds]
    ht.same_data([r for rows in groups.values() for r in rows])
    d = vt.decide(points(groups), reference)
    passed = [k for k, x in d["against_baseline"].items() if x["better"]]
    chosen = next((k for k in d["order"] if k in passed), reference)
    result = {"version": version, "chosen": chosen, "scores": points(groups), "decision": d}
    ht.write(plan.a.out, "boyut", result, [*report(groups, plan.seeds, d, reference), f"Seçilen: {version}, {chosen}"])
    return result


def final_decision(plan: Plan) -> dict:
    version, cfg = plan.baseline()
    groups = {"temel": [ht.read_run(plan.a.out, cfg, f"tam_temel_tohum{s}", version, s) for s in plan.seeds]}
    if plan.final() != plan.baseline():
        version, cfg = plan.final()
        groups["secilen"] = [ht.read_run(plan.a.out, cfg, f"tam_secilen_tohum{s}", version, s) for s in plan.seeds]
    ht.same_data([r for rows in groups.values() for r in rows])
    d = vt.decide(points(groups), "temel")
    kept = "secilen" if any(x["better"] for x in d["against_baseline"].values()) else "temel"
    best = max(range(len(plan.seeds)), key=lambda i: groups[kept][i]["map50_95"])
    row, name = groups[kept][best], f"tam_{kept}_tohum{plan.seeds[best]}"
    result = {"kept": kept, "version": row["identity"]["version"], "train": row["identity"]["train"], "run": name,
              "weights": f"agirliklar/{name}/best.pt", "checkpoint_sha256": row["checkpoint_sha256"],
              "scores": points(groups), "decision": d}
    ht.write(plan.a.out, "son", result, [*report(groups, plan.seeds, d, "temel"),
                                         f"Kalan: {kept} ({result['version']}); sistemde {result['weights']}"])
    return result


def memory_check(plan: Plan, data_yaml: Path) -> None:
    """Her aday verinin küçük parçasıyla bir tur eğitilir. 4'lü yığınla sığmayan aday denenmez."""
    import torch
    a, start = plan.a, plan.a.work / "baslangic"
    candidates = [(f"{v}-{plan.cfg['imgsz']}", v, changed(plan.base, imgsz=plan.cfg["imgsz"])) for v in plan.search["versions"]]
    for v, architecture in plan.cfg["p2"].items():
        build_p2(start, plan.base["versions"][v], architecture, v, plan.seeds[0])
        candidates.append((f"{v}-p2", v, p2_config(plan.base, v)))
    failed = []
    for name, v, cfg in candidates:
        print(f"\n=== {name} ===", flush=True)
        out = a.out / "bellek" / name
        out.mkdir(parents=True, exist_ok=True)
        try:
            vt.probe(argparse.Namespace(work=a.work, out=out), {**cfg, "versions": {v: cfg["versions"][v]}}, data_yaml)
        except (MemoryError, torch.cuda.OutOfMemoryError) as error:
            print(f"{name} sığmadı: {str(error)[:200]}", flush=True)
            failed.append(name)
    print("Sığmayan: " + ", ".join(failed) if failed else "Bütün adaylar 4'lü yığınla sığdı.", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("bellek", "temel", "boyut", "boyut-karar", "secilen", "karar"))
    ap.add_argument("--config", default="configs/yolo_tam.yaml")
    ap.add_argument("--kisi", help="temel, boyut ve secilen için: bu kişinin tohumu eğitilir")
    ap.add_argument("--work", type=Path, help="Yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True, help="Kalıcı klasör (Drive), üç bilgisayarda aynı")
    ap.add_argument("--search-out", type=Path, required=True, help="Ayar aramasının klasörü (Drive)")
    ap.add_argument("--base-out", type=Path, required=True, help="Sürüm karşılaştırmasının klasörü (Drive)")
    ap.add_argument("--devral", action="store_true", help="Kapanmış bir oturumun yarım eğitimini hemen sürdür")
    a = ap.parse_args(argv)
    a.out, a.search_out, a.base_out = a.out.resolve(), a.search_out.resolve(), a.base_out.resolve()
    plan = Plan(a)
    if a.stage == "boyut-karar":
        size_decision(plan)
        return 0
    if a.stage == "karar":
        final_decision(plan)
        return 0
    people = plan.cfg["kisiler"]
    if a.work is None or (a.stage != "bellek" and a.kisi not in people):
        ap.error(f"{a.stage} için --work ve --kisi gerekli; kişiler: {', '.join(people)}")
    a.work = a.work.resolve()

    import ultralytics
    if ultralytics.__version__ != str(plan.base["ultralytics"]):
        raise RuntimeError(f"ultralytics {ultralytics.__version__} kurulu, {plan.base['ultralytics']} gerekli")
    det_cfg = load_config(plan.base["detection"])
    data_dir = Path(det_cfg["convert"]["out_dir"])
    vt.check_sequences(data_dir)
    if not (a.base_out / "denemeler").is_dir():
        raise FileNotFoundError(f"{a.base_out / 'denemeler'} yok. Drive bağlı mı, ekip klasörünün kısayolu 'Drive'ım' içinde mi?")
    if a.stage == "bellek":
        memory_check(plan, data_dir / "data.yaml")
        return 0

    seed = people[a.kisi]
    runs = plan.runs(a.stage, seed)
    if not runs:
        print("Seçilen model bugünkü ayarlı YOLO11m ile aynı; ek eğitim gerekmiyor.")
        return 0
    # Veri, sürüm karşılaştırmasındakiyle aynı değilse saatler sürecek eğitime başlanmaz.
    baseline = plan.base["baseline"]
    sha = vt.data_fingerprint(data_dir)
    if ht.read_run(a.base_out, plan.base, f"{baseline}_tohum{seed}", baseline, seed)["identity"]["data_sha256"] != sha:
        raise ValueError("Bu oturumdaki veri, sürüm karşılaştırmasının verisiyle aynı değil")
    gt, images = coco_ground_truth(data_dir, [c["name"] for c in det_cfg["classes"]])
    data = {"yaml": data_dir / "data.yaml", "sha256": sha, "gt": gt, "images": images}
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{a.kisi}: {', '.join(name for name, _, _ in runs)}", flush=True)
    for name, version, cfg in runs:
        ht.check_not_busy(a, name)
        if cfg["versions"][version] != plan.base["versions"][version] and not (a.out / "denemeler" / f"{name}.json").exists():
            build_p2(a.work / "baslangic", plan.base["versions"][version], plan.cfg["p2"][version], version, seed)
        vt.run_one(a, cfg, name, version, seed, data)
    print(f"{a.kisi}: bu aşamadaki {len(runs)} eğitim bitti.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
