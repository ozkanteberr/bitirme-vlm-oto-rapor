"""YOLO ayar araması: üç bilgisayara bölünmüş denemeler, doğrulama ve karar.

    python -m src.detection.hyper_trial ara     --kisi eyup --work /content/yolo_ayar --out <Drive>/yolo_ayar --base-out <Drive>/yolo_surum
    python -m src.detection.hyper_trial tablo   --out ... --base-out ...      # aramanın 10 eğitimi bitince
    python -m src.detection.hyper_trial dogrula --kisi eyup --work ... --out ... --base-out ...
    python -m src.detection.hyper_trial karar   --out ... --base-out ...      # doğrulamanın 4 eğitimi bitince

Paylar ve denenecek değerler configs/yolo_ayar.yaml içindedir. Kurallar (sonuçlardan önce yazıldı, README "YOLO sürümleri"):
1. Her sürümde tohum 42 ile en yüksek mAP50-95'i veren deneme doğrulamaya geçer.
2. O deneme tohum 43 ve 44'te bugünkü ayarla karşılaştırılır. Ortalama kazanç, iki tarafın tohumlar arasındaki en
   büyük oynamasından fazla değilse bugünkü ayar kalır.
3. İki sürümden, seçilen ayarıyla tohum 43 ve 44 ortalaması yüksek olan seçilir; YOLO11m'in yerine öteki ancak
   aynı "daha iyi" kuralını geçerse konur.
Tablo ve karar, bütün eğitimler bitmeden çıkmaz. Test dizilerine bakılmaz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.captioning.batch import atomic_json
from src.common.config import load_config
from src.detection import version_trial as vt
from src.detection.centernet_compare import coco_ground_truth

BUSY_MINUTES = 40  # en uzun tur yaklaşık 11 dakika; bundan yeni kayıt varsa eğitim başka yerde sürüyor olabilir


def trial_config(base: dict, trial: dict) -> dict:
    unknown = set(trial["train"]) - set(base["train"]) - {"scale", "mixup"}
    if unknown:
        raise ValueError(f"Beklenmeyen ayar: {sorted(unknown)}")
    return {**base, "train": {**base["train"], **trial["train"]}}


def run_name(version: str, trial: str, seed: int) -> str:
    return f"{version}_{trial}_tohum{seed}"


def search_runs(cfg: dict, person: str | None = None) -> list[tuple[str, str, int]]:
    """(sürüm, deneme, tohum); kişi verilmezse hepsi."""
    return [(v, t, cfg["search_seed"]) for t, x in cfg["trials"].items() if person in (None, x["kisi"])
            for v in cfg["versions"]]


def confirm_runs(cfg: dict, best: dict[str, str], person: str | None = None) -> list[tuple[str, str, int]]:
    return [(v, best[v], s) for v in cfg["versions"] if person in (None, cfg["confirm"][v]) for s in cfg["confirm_seeds"]]


def check_not_busy(a, name: str) -> None:
    """Aynı eğitim başka bir oturumda sürüyorsa durur; iki oturum Drive'daki yarım kaydı bozar."""
    mirror = a.out / "suren" / name
    if (a.work / name).exists() or not mirror.exists() or a.devral:
        return
    age = (time.time() - max((f.stat().st_mtime for f in mirror.iterdir()), default=0)) / 60
    if age < BUSY_MINUTES:
        raise SystemExit(f"{name}: Drive'daki kaydı {age:.0f} dakika önce yazılmış, başka bir oturumda sürüyor olabilir. "
                         "O oturumun kapandığından eminseniz komuta --devral ekleyin.")


def read_run(folder: Path, base: dict, name: str, version: str, seed: int) -> dict:
    """Biten eğitimin kaydı; ayarı beklenenle aynı olmalı. data_sha256 kayıtlar arasında ayrıca karşılaştırılır."""
    path = folder / "denemeler" / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"{name} henüz bitmedi ({path}). Tablo bütün eğitimler bitince çıkar.")
    row = json.loads(path.read_text(encoding="utf-8"))
    if row["identity"] != vt.make_identity(base, version, seed, row["identity"]["data_sha256"]):
        raise ValueError(f"{path}: kayıtlı ayar beklenenden farklı")
    return row


def same_data(rows: list[dict]) -> None:
    if len({r["identity"]["data_sha256"] for r in rows}) != 1:
        raise ValueError("Eğitimler aynı veriyle yapılmamış, karşılaştırılamaz")


def search_table(a, cfg: dict, base: dict) -> dict:
    """Bugünkü ayar ve beş deneme, sürüm başına; en iyi denemeyi yazar."""
    seeds = base["seeds"]
    all_versions = {v: [read_run(a.base_out, base, f"{v}_tohum{s}", v, s) for s in seeds] for v in base["versions"]}
    order = vt.decide({v: [r["map50_95"] for r in rows] for v, rows in all_versions.items()}, base["baseline"])["order"]
    if set(order[:2]) != set(cfg["versions"]):
        raise ValueError(f"Sürüm karşılaştırmasının ilk ikisi {order[:2]}, configs/yolo_ayar.yaml'da {cfg['versions']}")
    current = {v: all_versions[v][seeds.index(cfg["search_seed"])] for v in cfg["versions"]}
    trials = {v: {t: read_run(a.out, trial_config(base, x), run_name(v, t, cfg["search_seed"]), v, cfg["search_seed"])
                  for t, x in cfg["trials"].items()} for v in cfg["versions"]}
    same_data([r for rows in all_versions.values() for r in rows] + [r for d in trials.values() for r in d.values()])
    def cells(points):
        return " | ".join(f"{points[v]:.4f}" for v in cfg["versions"])

    result = {"seed": cfg["search_seed"], "trials": cfg["trials"],
              "current": {v: r["map50_95"] for v, r in current.items()},
              "map50_95": {v: {t: r["map50_95"] for t, r in d.items()} for v, d in trials.items()},
              "best": {v: max(d, key=lambda t: d[t]["map50_95"]) for v, d in trials.items()}}
    lines = [f"Doğrulama: ayrılan 6 dizi, tohum {cfg['search_seed']}. Test sonucu değildir.", "",
             f"| Deneme | Değişen | {' | '.join(cfg['versions'])} |", "|---|---|" + "---:|" * len(cfg["versions"]),
             f"| Bugünkü ayar | – | {cells(result['current'])} |"]
    for t, x in cfg["trials"].items():
        change = ", ".join(f"{k}={value}" for k, value in x["train"].items())
        lines.append(f"| {t} | {change} | {cells({v: result['map50_95'][v][t] for v in cfg['versions']})} |")
    lines += ["", "Doğrulamaya geçen: " + ", ".join(f"{v} {t}" for v, t in result["best"].items())]
    write(a.out, "arama", result, lines)
    return result


def final_decision(a, cfg: dict, base: dict, best: dict[str, str]) -> dict:
    seeds, scores, chosen, records, notes = cfg["confirm_seeds"], {}, {}, [], []
    lines = [f"Doğrulama: ayrılan 6 dizi. Tohum {' ve '.join(map(str, seeds))}. Test sonucu değildir.", "",
             f"| Sürüm | Ayar | {' | '.join(f'Tohum {s}' for s in seeds)} | Ortalama |", "|---|---|" + "---:|" * (len(seeds) + 1)]
    for v in cfg["versions"]:
        t = best[v]
        sides = {"bugunku": [read_run(a.base_out, base, f"{v}_tohum{s}", v, s) for s in seeds],
                 t: [read_run(a.out, trial_config(base, cfg["trials"][t]), run_name(v, t, s), v, s) for s in seeds]}
        records += [r for rows in sides.values() for r in rows]
        points = {k: [r["map50_95"] for r in rows] for k, rows in sides.items()}
        d = vt.decide(points, "bugunku")["against_baseline"][t]
        chosen[v] = t if d["better"] else "bugunku"
        scores[v] = points[chosen[v]]
        for k, values in points.items():
            lines.append(f"| {v} | {k} | {' | '.join(f'{x:.4f}' for x in values)} | {vt.mean(values):.4f} |")
        notes.append(f"{v}: {t}, bugünkü ayara göre {d['gain']:+.4f} (tohum oynaması {d['largest_seed_spread']:.4f}); "
                     f"seçilen ayar: {chosen[v]}")
    same_data(records)
    baseline = base["baseline"]
    if baseline in scores:
        other = next(v for v in cfg["versions"] if v != baseline)
        d = vt.decide(scores, baseline)["against_baseline"][other]
        version = other if d["better"] else baseline
        notes.append(f"{other}, {baseline}'ye göre {d['gain']:+.4f} (tohum oynaması {d['largest_seed_spread']:.4f})")
    else:
        version = max(scores, key=lambda v: vt.mean(scores[v]))
    trial = chosen[version]
    settings = base["train"] if trial == "bugunku" else trial_config(base, cfg["trials"][trial])["train"]
    result = {"version": version, "trial": trial, "train": settings, "chosen_trials": chosen, "scores": scores}
    write(a.out, "karar", result, [*lines, "", *notes, f"Seçilen: {version}, {trial}"])
    return result


def write(out: Path, name: str, result: dict, lines: list[str]) -> None:
    atomic_json(out / f"{name}.json", result)
    text = "\n".join(lines) + "\n"
    (out / f"{name}.md").write_text(text, encoding="utf-8")
    print("\n" + text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("ara", "tablo", "dogrula", "karar"))
    ap.add_argument("--config", default="configs/yolo_ayar.yaml")
    ap.add_argument("--kisi", help="ara ve dogrula için: yalnızca bu kişinin payı çalışır")
    ap.add_argument("--work", type=Path, help="ara ve dogrula için yerel disk (Colab'da /content altında)")
    ap.add_argument("--out", type=Path, required=True, help="Kalıcı klasör (Drive), üç bilgisayarda aynı")
    ap.add_argument("--base-out", type=Path, required=True, help="Sürüm karşılaştırmasının klasörü (Drive)")
    ap.add_argument("--devral", action="store_true", help="Kapanmış bir oturumun yarım eğitimini hemen sürdür")
    a = ap.parse_args(argv)
    a.out, a.base_out = a.out.resolve(), a.base_out.resolve()
    cfg = load_config(a.config)
    base = load_config(cfg["base"])

    if a.stage == "tablo":
        search_table(a, cfg, base)
        return 0
    best = None
    if a.stage != "ara":
        path = a.out / "arama.json"
        if not path.exists():
            raise SystemExit("Önce aramanın tablosu gerekli: hyper_trial tablo")
        best = json.loads(path.read_text(encoding="utf-8"))["best"]
    if a.stage == "karar":
        final_decision(a, cfg, base, best)
        return 0

    people = {x["kisi"] for x in cfg["trials"].values()} | set(cfg["confirm"].values())
    if a.kisi not in people or a.work is None:
        ap.error(f"{a.stage} için --work ve --kisi gerekli; kişiler: {', '.join(sorted(people))}")
    runs = search_runs(cfg, a.kisi) if a.stage == "ara" else confirm_runs(cfg, best, a.kisi)
    if not runs:
        print(f"{a.kisi} için bu aşamada eğitim yok.")
        return 0
    a.work = a.work.resolve()

    import ultralytics
    if ultralytics.__version__ != str(base["ultralytics"]):
        raise RuntimeError(f"ultralytics {ultralytics.__version__} kurulu, {base['ultralytics']} gerekli")
    det_cfg = load_config(base["detection"])
    data_dir = Path(det_cfg["convert"]["out_dir"])
    vt.check_sequences(data_dir)
    if not (a.base_out / "denemeler").is_dir():
        raise FileNotFoundError(f"{a.base_out / 'denemeler'} yok. Drive bağlı mı, ekip klasörünün kısayolu 'Drive'ım' içinde mi?")
    gt, images = coco_ground_truth(data_dir, [c["name"] for c in det_cfg["classes"]])
    data = {"yaml": data_dir / "data.yaml", "sha256": vt.data_fingerprint(data_dir), "gt": gt, "images": images}
    # Veri, bugünkü ayarın eğitildiği veriyle aynı değilse saatler sürecek eğitime hiç başlanmaz.
    first = read_run(a.base_out, base, f"{runs[0][0]}_tohum{runs[0][2]}", runs[0][0], runs[0][2])
    if first["identity"]["data_sha256"] != data["sha256"]:
        raise ValueError("Bu oturumdaki veri, sürüm karşılaştırmasının verisiyle aynı değil")
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{a.kisi}: {len(runs)} eğitim: {', '.join(run_name(*r) for r in runs)}", flush=True)
    for version, trial, seed in runs:
        name = run_name(version, trial, seed)
        check_not_busy(a, name)
        vt.run_one(a, trial_config(base, cfg["trials"][trial]), name, version, seed, data)
    print(f"{a.kisi} payındaki {len(runs)} eğitim bitti.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
