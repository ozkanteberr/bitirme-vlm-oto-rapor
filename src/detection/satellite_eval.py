"""Uydu tespit modelini VRSBench'in kendi etiketleriyle ölçer (E6).

    python -m src.detection.satellite_eval --annotations Annotations_val.zip --images Images_val.zip \
        --out outputs/uydu_tespit [--visdrone best.pt]

VRSBench'te kutu etiketleri eksiktir: yalnızca cümlede anlatılan nesneler kutulanmış. Tam sayı, soru-cevap bölümündedir.
Bu yüzden doğru sayı "How many ... are visible?" sorularından, "hiç yok" bilgisi "Are there any ...?" sorusunun "No"
cevabından alınır. Kutularla yalnızca bulma oranı ve (sayı ile kutu sayısı eşitse) güven sınırı hesaplanır.

Kurallar (sonuçlara bakmadan önce yazıldı):
- vrs_eval_500 görüntüleri kullanılmaz (gold_40'ın görüntüleri de onun içindedir).
- Görüntüler ikiye bölünür: ayar ve ölçüm. Aynı büyük DOTA görüntüsünden kesilen parçalar aynı yarıda kalır.
- Model DOTA v1 ile eğitildi. P0000–P2805 arası kimlikler DOTA v1'dendir, model bunları görmüş olabilir.
  Ayar yalnızca görmediği görüntülerle seçilir (DOTA v2'de eklenenler ve DIOR); sonuçlar üç grup için ayrı verilir.
- Görüntü boyutu ve sayım eşiği birlikte seçilir: ayar yarısında en az 20 sorusu olan sınıfların tam sayı isabeti
  ortalaması en yüksek olan. Eşitlikte küçük boyut, sonra yüksek eşik.
- Sınıf başına güven sınırı src.detection.reliability kuralıyla seçilir (tespitlerin en az %80'i doğru).
- Karşılaştırma için "her zaman en sık sayıyı söyle" yöntemi de yazılır.

İlk sonuçlar görüldükten sonra eklenenler (görüntü boyutunu ve sayım eşiğini değiştirmez):
- Kutu eşleşmesi: IoU 0,5 ya da iki kutunun merkezinin birbirinin içinde olması. Eğik nesneyi çevreleyen düz kutu
  etiketten büyük çıktığı için doğru bulunan uçaklar IoU ile yanlış sayılıyordu.
- Rapor bir sınıfın sayısını ancak şu koşulla kesin yazar: ayar yarısında kesin yazacağı en az 20 sayının
  en az yarısı cevapla aynı. Güven sınırı yalnızca bulunan kutulara bakar, bulunamayan nesneleri görmez.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from src.common.config import load_config
from src.detection.reliability import choose, table

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/detection_uydu.yaml"
SIZES, GRID = (512, 768, 1024), tuple(round(0.25 + 0.05 * i, 2) for i in range(10))
GROUPS = ("DIOR", "DOTA v2 eki", "DOTA v1")
UNSEEN = ("DIOR", "DOTA v2 eki")
MIN_QUESTIONS, LOW_SHARE, MIN_EXACT = 20, 0.34, 0.5
NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}

# Soru ve etiketlerdeki ad -> bizim sınıf. "vehicle": büyük + küçük taşıt (etiketlerde ayrılmamış).
NAMES = {"(?:air)?planes?": "plane", "ships?": "ship", "storage tanks?": "storage tank",
         "baseball (?:diamond|field)s?": "baseball diamond", "tennis courts?": "tennis court",
         "basketball courts?": "basketball court", "ground track fields?": "ground track field", "harbou?rs?": "harbor",
         "bridges?": "bridge", "large vehicles?": "large vehicle", "small vehicles?": "small vehicle",
         "vehicles?": "vehicle", "helicopters?": "helicopter", "roundabouts?": "roundabout",
         "soccer (?:ball )?fields?": "soccer ball field", "swimming pools?": "swimming pool"}
VEHICLES = {"large vehicle", "small vehicle"}
CLASSES = sorted(set(NAMES.values()))
_NAME = "|".join(NAMES)
_END = r"(?: in (?:the|this) (?:image|picture|scene))?\?"
# Soruda yer kısıtı varsa ("on the road", "along the pier") cevap toplam sayı değildir; bu sorular alınmaz.
COUNT_Q = re.compile(rf"how many (?:distinct |visible |unique )?({_NAME}) (?:are|can be)(?: there)?(?: clearly)?"
                     rf"(?: visible| seen| present| shown| observed| identified| depicted)?{_END}")
ANY_Q = re.compile(rf"(?:is|are) there (?:any|an|a) ({_NAME})(?: visible| present)?{_END}")


def class_of(name: str) -> str | None:
    name = re.sub(r"[\s_-]+", " ", name.lower()).strip()
    return next((c for pat, c in NAMES.items() if re.fullmatch(pat, name)), None)


def group(image: str) -> str:
    if not image.startswith("P"):
        return "DIOR"
    return "DOTA v1" if int(image[1:5]) <= 2805 else "DOTA v2 eki"


def source(image: str) -> str:
    """Parçanın kesildiği büyük görüntü."""
    return image.split("_")[0]


def truth(ann: dict) -> dict[str, int]:
    """Sınıf -> görüntüdeki sayı. Birbiriyle çelişen cevaplar atılır."""
    found = defaultdict(set)
    for qa in ann.get("qa_pairs", []):
        q = re.sub(r"[\s-]+", " ", str(qa["question"]).lower()).strip()
        a = str(qa["answer"]).lower().strip(" .")
        if m := COUNT_Q.fullmatch(q):
            n = int(a) if a.isdigit() else NUMBERS.get(a)
            if n is not None:
                found[class_of(m[1])].add(n)
        elif (m := ANY_Q.fullmatch(q)) and a == "no":
            found[class_of(m[1])].add(0)
    return {c: next(iter(v)) for c, v in found.items() if len(v) == 1}


def boxes(ann: dict) -> dict[str, list[list[float]]]:
    """Sınıf -> düz kutular (x, y, genişlik, yükseklik; 0–1)."""
    out = defaultdict(list)
    for o in ann.get("objects", []):
        if c := class_of(o["obj_cls"]):
            xs, ys = ([min(max(v, 0.0), 1.0) for v in o["obj_corner"][k::2]] for k in (0, 1))
            out[c].append([min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)])
    return out


def split_sources(images, seed: int = 42) -> dict[str, str]:
    """Görüntü -> 'ayar' veya 'ölçüm'; her grup kendi içinde kaynak görüntüye göre bölünür."""
    out = {}
    for g in GROUPS:
        src = sorted({source(i) for i in images if group(i) == g})
        random.Random(seed).shuffle(src)
        first = set(src[:len(src) // 2])
        out |= {i: "ayar" if source(i) in first else "ölçüm" for i in images if group(i) == g}
    return out


def in_class(pred_class: str, cls: str) -> bool:
    return pred_class == cls or (cls == "vehicle" and pred_class in VEHICLES)


def scores(preds: list, cls: str) -> list[float]:
    return [s for c, s, _ in preds if in_class(c, cls)]


def exact(pairs, preds, t: float) -> dict[str, tuple[float, int]]:
    """Sınıf -> (tam sayı isabeti, soru sayısı). pairs: [(görüntü, sınıf, sayı)]"""
    ok = defaultdict(list)
    for image, cls, n in pairs:
        ok[cls].append(sum(s >= t for s in scores(preds[image], cls)) == n)
    return {c: (sum(v) / len(v), len(v)) for c, v in ok.items()}


def select(pairs, preds_by_size) -> tuple[int, float, list]:
    rows = []
    for size, preds in preds_by_size.items():
        for t in GRID:
            use = [a for a, n in exact(pairs, preds, t).values() if n >= MIN_QUESTIONS]
            rows.append((sum(use) / len(use), size, t))
    best = max(rows, key=lambda r: (round(r[0], 4), -r[1], r[2]))
    return best[1], best[2], rows


def same_object(a, b) -> bool:
    """Kutular (x, y, genişlik, yükseklik) aynı nesne mi?"""
    ax, ay, bx, by = a[0] + a[2] / 2, a[1] + a[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    if abs(ax - bx) <= min(a[2], b[2]) / 2 and abs(ay - by) <= min(a[3], b[3]) / 2:
        return True
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter > 0 and inter / (a[2] * a[3] + b[2] * b[3] - inter) >= 0.5


def match(truth_boxes, found) -> list[tuple[float, bool]]:
    """[(puan, doğru mu)]: yüksek puanlı tespit önce, merkezi en yakın etiketle eşleşir; bir etiket bir kez sayılır."""
    free, out = list(truth_boxes), []
    far = lambda a, b: abs(a[0] + a[2] / 2 - b[0] - b[2] / 2) + abs(a[1] + a[3] / 2 - b[1] - b[3] / 2)
    for score, box in sorted(found, key=lambda r: -r[0]):
        hit = min((g for g in free if same_object(g, box)), key=lambda g: far(g, box), default=None)
        if hit is not None:
            free.remove(hit)
        out.append((score, hit is not None))
    return out


def limits(pairs, preds, labels, count_t: float) -> dict[str, tuple[float | None, str]]:
    """Sınıf başına güven sınırı. Yalnızca kutuları tam olan (kutu sayısı = cevap) görüntü-sınıf çiftleri kullanılır.
    Etiketlerde büyük/küçük taşıt ayrımı olmadığı için ikisine de "vehicle" sınırı uygulanır."""
    rows, out = defaultdict(list), {}
    for image, cls, n in pairs:
        gt = labels[image].get(cls, [])
        if cls not in VEHICLES and len(gt) == n:
            rows[cls] += match(gt, [(s, b) for c, s, b in preds[image] if in_class(c, cls)])
    for cls in CLASSES:
        r = rows["vehicle" if cls in VEHICLES else cls]
        t = choose(r)
        if t is None:
            out[cls] = None, f"güven sınırı yok ({len(r)} tespit)"
            continue
        p, k = table(r)[t]
        said = [(n, v) for i, c, n in pairs if c == cls and (v := reported(scores(preds[i], c), count_t, t)) is not None]
        ok = sum(n == v for n, v in said)
        note = f"%{100 * p:.0f} doğru, {k} tespit; kesin sayıların {ok}/{len(said)} tanesi doğru"
        out[cls] = (t if len(said) >= MIN_QUESTIONS and ok >= MIN_EXACT * len(said) else None), note
    return out


def reported(s: list[float], t: float, limit: float | None) -> int | None:
    """Raporun kesin yazacağı sayı (src/report/r1.py kuralı); yazmayacaksa None."""
    good = [x for x in s if x >= t]
    if not good or limit is None or sum(x < limit for x in good) / len(good) > LOW_SHARE:
        return None
    return len(good)


def summary(pairs, preds, labels, t, lim, common) -> dict:
    """Bir grup görüntü-sınıf çifti için özet."""
    rows = [(n, sum(s >= t for s in scores(preds[i], c)), reported(scores(preds[i], c), t, lim[c][0]), common[c]) for i, c, n in pairs]
    pos, seen, said = [r for r in rows if r[0]], [r for r in rows if r[1]], [r for r in rows if r[2] is not None]
    total = sum(len(labels[i].get(c, [])) for i, c, _ in pairs)
    hit = sum(ok for i, c, _ in pairs for _, ok in match(labels[i].get(c, []), [(s, b) for k, s, b in preds[i] if in_class(k, c) and s >= t]))
    share = lambda k, n: round(k / n, 4) if n else None
    return {"soru": len(rows), "tam_isabet": share(sum(n == p for n, p, *_ in rows), len(rows)),
            "bir_farkla": share(sum(abs(n - p) <= 1 for n, p, *_ in rows), len(rows)),
            "en_sik_sayi": share(sum(n == m for n, _, _, m in rows), len(rows)),
            "ortalama_fark": share(sum(abs(n - p) for n, p, *_ in rows), len(rows)),
            "varken_buldu": share(sum(p > 0 for _, p, *_ in pos), len(pos)), "var_olan": len(pos),
            "yokken_buldu": share(sum(r[0] == 0 for r in seen), len(rows) - len(pos)), "yok_olan": len(rows) - len(pos),
            "kutu_bulma": share(hit, total), "kutu": total,
            "kesin_yazilan": len(said), "kesin_dogru": share(sum(n == r for n, _, r, _ in said), len(said))}


def predict(weights: str, cfg: dict, files: dict[str, Path], size: int, cache: Path, batch: int = 16) -> dict:
    """Görüntü -> [(sınıf, puan, [x, y, g, y] 0–1)]. Sonuç diske yazılır, yeniden hesaplanmaz."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from ultralytics import YOLO

    from src.detection.infer import result_boxes
    model, inf, names, out = YOLO(weights), cfg["infer"], [c["name"] for c in cfg["classes"]], {}
    ids = sorted(files)
    for k in range(0, len(ids), batch):
        part = ids[k:k + batch]
        for i, r in zip(part, model.predict([str(files[x]) for x in part], conf=inf["conf"], iou=inf["iou"],
                                            imgsz=size, verbose=False)):
            h, w = r.orig_shape
            b, rows = result_boxes(r, inf, names), []
            for (x1, y1, x2, y2), s, c in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
                x1, x2, y1, y2 = max(x1, 0) / w, min(x2, w) / w, max(y1, 0) / h, min(y2, h) / h
                rows.append([names[int(c)], round(s, 4), [round(v, 5) for v in (x1, y1, x2 - x1, y2 - y1)]])
            out[i] = rows
        if k // batch % 50 == 0:
            print(f"  {size} px: {k + len(part)}/{len(ids)}", flush=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(cache)
    return out


def read_annotations(path: Path, skip: set[str]) -> dict[str, dict]:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".json") and "__MACOSX" not in n]
        return {Path(n).stem: json.loads(z.read(n)) for n in names if Path(n).stem not in skip}


def extract(path: Path, images, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    with zipfile.ZipFile(path) as z:
        members = {Path(n).stem: n for n in z.namelist() if n.endswith(".png") and "__MACOSX" not in n}
        for i in images:
            files[i] = out / f"{i}.png"
            if not files[i].exists():
                tmp = files[i].with_suffix(".part")
                tmp.write_bytes(z.read(members[i]))
                tmp.replace(files[i])
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Uydu tespit modelini VRSBench etiketleriyle ölçer.")
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("/content/data/uydu_tespit"))
    ap.add_argument("--visdrone", help="karşılaştırma: İHA modelinin ağırlığı (yalnızca taşıtlar)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)

    skip = {Path(x).stem for x in (ROOT / "data/subsets/vrs_eval_500.txt").read_text(encoding="utf-8").split()}
    ann = read_annotations(a.annotations, skip)
    pairs = [(i, c, n) for i in sorted(ann) for c, n in sorted(truth(ann[i]).items())]
    images = sorted({p[0] for p in pairs})
    half, labels = split_sources(images), {i: boxes(ann[i]) for i in images}
    print(f"{len(images)} görüntü, {len(pairs)} soru;", Counter((half[i], group(i)) for i in images))
    files = extract(a.images, images, a.cache)
    by_size = {s: predict(cfg["infer"]["weights"], cfg, files, s, a.out / f"tahmin_{s}.json") for s in SIZES}

    tune = [p for p in pairs if half[p[0]] == "ayar" and group(p[0]) in UNSEEN]
    size, t, rows = select(tune, by_size)
    preds, lim = by_size[size], limits(tune, by_size[size], labels, t)
    common = {c: Counter(n for _, k, n in tune if k == c).most_common(1)[0][0] if any(k == c for _, k, _ in tune) else 1
              for c in CLASSES}
    test = [p for p in pairs if half[p[0]] == "ölçüm"]
    res = {"secim": {"imgsz": size, "sayim_esigi": t, "soru": len(tune), "adaylar": sorted(rows, reverse=True)},
           "guven_siniri": {c: {"sinir": v, "not": n} for c, (v, n) in sorted(lim.items())}, "sinif": {},
           "grup": {g: summary([p for p in test if group(p[0]) == g], preds, labels, t, lim, common) for g in GROUPS}}
    res["grup"]["görmedikleri (DIOR + DOTA v2 eki)"] = summary([p for p in test if group(p[0]) in UNSEEN], preds, labels, t, lim, common)
    for c in CLASSES:
        for name, gs in (("görmedikleri", UNSEEN), ("DOTA v1", ("DOTA v1",))):
            if sub := [p for p in test if p[1] == c and group(p[0]) in gs]:
                res["sinif"].setdefault(c, {})[name] = summary(sub, preds, labels, t, lim, common)
    if a.visdrone:
        vcfg = load_config(ROOT / "configs/detection.yaml")
        raw = predict(a.visdrone, vcfg, files, vcfg["infer"]["imgsz"], a.out / "tahmin_visdrone.json")
        cars = {"car", "van", "truck", "bus"}
        vp = {i: [["small vehicle", s, b] for c, s, b in v if c in cars] for i, v in raw.items()}
        sub = [p for p in test if p[1] == "vehicle" and group(p[0]) in UNSEEN]
        res["iha_modeli_tasit"] = summary(sub, vp, labels, vcfg["infer"]["count_score_threshold"], {"vehicle": (0.5, "")}, common)
    (a.out / "sonuc.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**res, "secim": {**res["secim"], "adaylar": res["secim"]["adaylar"][:6]}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
