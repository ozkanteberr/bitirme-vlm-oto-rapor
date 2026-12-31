"""Olay sınıflandırmada küçük ve büyük CLIP'i karşılaştırır (E12).

    for m in openai/clip-vit-base-patch16 openai/clip-vit-large-patch14; do for s in train test; do
      python -m src.events.features --per-frame --clip-model $m --split $s; done; done
    python -m src.events.compare_clip --current <mevcut classifier.joblib> --out <Drive>/outputs/events/buyuk_clip

Kurallar (sonuçlara bakmadan önce yazıldı):
- Her CLIP modelinin ayarı (kare sayısı, birleştirme, C, sınıf ağırlığı) yalnızca CapERA eğitim videolarında 5 katlı
  çapraz doğrulamanın makro-F1'iyle seçilir. Hareket için kareler arası fark (mean_diff) da adaydır.
- Seçilen iki ayar 1.391 test videosunda birer kez ölçülür ve kullandığımız sınıflandırıcıyla aynı videolarda karşılaştırılır.
- Yeni model ancak çapraz doğrulamada en yüksek olan oysa ve testteki makro-F1 farkının %95 aralığı sıfırın
  üstündeyse önerilir. S3 dosyaları bu betikle değişmez; değiştirmeden önce Özkan'a sorulur.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.common.config import load_config
from src.events.common import POOLINGS, ClipEncoder, ensure_extracted, pool_frames, read_frames, video_key
from src.events.features import feature_path, load_features
from src.events.train import evaluate, write_confusion
from src.events.tune import _cw, pick_best, search_linear, write_rows

MODELS = ("openai/clip-vit-base-patch16", "openai/clip-vit-large-patch14")
WEAK = ("Running", "TrafficCollision")  # E17'deki en zayıf iki sınıf


def macro_f1(y: np.ndarray, pred: np.ndarray, n: int) -> float:
    cm = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    total = cm.sum(0) + cm.sum(1)
    seen = total > 0
    return float((2 * np.diag(cm)[seen] / total[seen]).mean())


def paired_bootstrap(y, new, old, n_classes: int, rounds: int = 5000, seed: int = 42) -> dict:
    """Aynı videoları yeniden örnekleyerek iki modelin farkı (yeni - eski) ve %95 aralığı."""
    rng, f1, acc = np.random.default_rng(seed), [], []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        f1.append(macro_f1(y[i], new[i], n_classes) - macro_f1(y[i], old[i], n_classes))
        acc.append(float((new[i] == y[i]).mean() - (old[i] == y[i]).mean()))
    ci = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
    return {"makro_f1_farki": round(macro_f1(y, new, n_classes) - macro_f1(y, old, n_classes), 4), "makro_f1_aralik": ci(f1),
            "dogruluk_farki": round(float((new == y).mean() - (old == y).mean()), 4), "dogruluk_aralik": ci(acc)}


def recommend(cv: dict[str, float], diffs: dict[str, dict]) -> str | None:
    """Kurala göre önerilen model; yoksa None (kullandığımız kalır)."""
    best = max(cv, key=cv.get)
    return best if diffs[best]["makro_f1_aralik"][0] > 0 else None


def timing(model: str, videos: list[Path], k: int) -> dict:
    """Video başına süre (sn): kareleri okuma ve CLIP ayrı."""
    enc, read, clip = ClipEncoder(model), [], []
    for n, v in enumerate(videos):
        t = time.perf_counter()
        frames = read_frames(v, k)
        t1 = time.perf_counter()
        enc.images(frames)
        if n:  # ilk video ısınmadır
            read.append(t1 - t)
            clip.append(time.perf_counter() - t1)
    return {"video": len(read), "kare": k, "okuma_sn": round(float(np.mean(read)), 3), "clip_sn": round(float(np.mean(clip)), 3), "cihaz": enc.device}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Küçük ve büyük CLIP'i aynı kuralla karşılaştırır.")
    ap.add_argument("--config", default="configs/events.yaml")
    ap.add_argument("--current", type=Path, required=True, help="kullandığımız classifier.joblib")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-timing", action="store_true")
    a = ap.parse_args(argv)

    import joblib
    from sklearn.linear_model import LogisticRegression

    cfg = load_config(a.config)
    classes = sorted(cfg["classes"])
    tcfg = {**cfg["tune"], "pooling": list(POOLINGS)}
    max_iter = cfg["classifier"]["max_iter"]
    subset = set(Path(cfg["eval_subset"]).read_text(encoding="utf-8").split())
    a.out.mkdir(parents=True, exist_ok=True)

    data, y = {}, {}
    for m in MODELS:
        data[m] = {}
        for split in ("train", "test"):
            ids, lab, F = load_features(feature_path({**cfg, "clip_model": m}, split, per_frame=True))
            order = np.argsort(ids)
            now = [str(ids[i]) for i in order], np.array([classes.index(lab[i]) for i in order])
            if split in y and y[split][0] != now[0]:
                raise ValueError(f"{split}: iki modelin videoları aynı değil")
            y[split], data[m][split] = now, F[order]
    (_, ytr), (te_ids, yte) = y["train"], y["test"]
    print(f"Eğitim {len(ytr)}, test {len(yte)} video", flush=True)

    cur = joblib.load(a.current)
    if list(cur["classes"]) != classes or cur["clip_model"] != MODELS[0]:
        raise ValueError("Mevcut sınıflandırıcı beklenen CLIP modeli veya sınıflarla uyuşmuyor")
    probs = {"kullandığımız": cur["clf"].predict_proba(pool_frames(data[MODELS[0]]["test"], cur["n_frames"], cur.get("pooling", "mean")))}

    chosen = {}
    for m in MODELS:
        print(f"\n{m}: ayar araması (yalnızca eğitim videoları)", flush=True)
        rows = search_linear(data[m]["train"], ytr, tcfg, max_iter)
        tag = m.split("/")[-1]
        write_rows(a.out / f"arama_{tag}.csv", rows)
        best = chosen[m] = pick_best(rows, "cv_macro_f1")
        chosen[m]["birlestirme_en_iyi"] = {p: max(r["cv_macro_f1"] for r in rows if r["pooling"] == p) for p in POOLINGS}
        print("  Seçilen:", best, flush=True)
        clf = LogisticRegression(max_iter=max_iter, C=best["C"], class_weight=_cw(best["class_weight"]))
        clf.fit(pool_frames(data[m]["train"], best["n_frames"], best["pooling"]), ytr)
        probs[m] = clf.predict_proba(pool_frames(data[m]["test"], best["n_frames"], best["pooling"]))
        joblib.dump({"clf": clf, "classes": classes, "clip_model": m, "n_frames": best["n_frames"], "pooling": best["pooling"]},
                    a.out / f"classifier_{tag}.joblib")
        write_confusion(a.out / f"karisiklik_{tag}.csv", yte, probs[m].argmax(1), classes)

    mask = np.array([i in subset for i in te_ids])
    old = probs["kullandığımız"].argmax(1)
    res = {"secim": chosen, "test": {k: evaluate(p, yte, classes) for k, p in probs.items()},
           "capera_eval_200": {k: evaluate(p[mask], yte[mask], classes) for k, p in probs.items()} if mask.any() else None,
           "fark": {m: paired_bootstrap(yte, probs[m].argmax(1), old, len(classes)) for m in MODELS}}
    res["oneri"] = recommend({m: chosen[m]["cv_macro_f1"] for m in MODELS}, res["fark"])
    np.savez_compressed(a.out / "test_olasiliklari.npz", ids=np.array(te_ids), y=yte, **{k.split("/")[-1]: p for k, p in probs.items()})
    (a.out / "sonuc.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    if not a.no_timing:
        index = ensure_extracted(load_config(cfg["paths"])["datasets"]["capera"]["videos_zip"], cfg["extract_dir"])
        vids = [index[video_key("test", v)] for v in te_ids[:: max(1, len(te_ids) // 31)]][:31]
        res["sure"] = {m: timing(m, vids, chosen[m]["n_frames"]) for m in MODELS}
        (a.out / "sonuc.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| Model | Doğruluk | Makro-F1 | İlk üçte | " + " | ".join(WEAK) + " |\n|---|---:|---:|---:|" + "---:|" * len(WEAK))
    for k, r in res["test"].items():
        print(f"| {k} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['top3_accuracy']:.4f} | " + " | ".join(f"{r['per_class_f1'][c]:.3f}" for c in WEAK) + " |")
    print(json.dumps({k: res[k] for k in ("secim", "fark", "sure", "oneri") if k in res}, ensure_ascii=False, indent=1))
    print("E12 TAMAM:", a.out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
