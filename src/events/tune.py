"""Olay sınıflandırma parametre araması: varsayılan değerler yerine denenip seçilen değerler.

    python -m src.events.features --config configs/events.yaml --split train --per-frame
    python -m src.events.features --config configs/events.yaml --split test  --per-frame
    python -m src.events.tune     --config configs/events.yaml

Aranan değerler (configs/events.yaml -> tune):
  clip_linear    : kare sayısı x birleştirme (mean / mean_max) x C x class_weight
                   ölçüt: train içinde 5 katlı tabakalı CV makro-F1
  clip_zero_shot : kare sayısı x istem şablonu (+ şablonların ortalaması)
                   ölçüt: train makro-F1 (sıfır-atış eğitilmez, train yalnızca istemi seçmek için kullanılır)
Test kümesi seçimde hiç kullanılmaz; seçilen ayar ve karşılaştırma için kütüphane varsayılanı
(tune.default) testte birer kez ölçülür.

Çıktı: <out_dir>/<tarih>_<clip>_ayar/
    arama_linear.csv, arama_zero_shot.csv   denenen her ayar ve skoru
    metrics.json                            seçilen ayarlar + test/eval_200 sonuçları (ayarlı ve varsayılan)
    confusion_clip_<yöntem>.csv, predictions_test.csv, classifier.joblib (predict.py okur)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from src.common.config import load_config
from src.events.common import l2norm, pool_frames, softmax
from src.events.features import feature_path, load_features
from src.events.train import evaluate, write_confusion

ROOT = Path(__file__).resolve().parents[2]


def _cw(v):
    return None if v in (None, "none", "None") else v


def search_linear(F: np.ndarray, y: np.ndarray, tcfg: dict, max_iter: int) -> list[dict]:
    """Her (kare sayısı, birleştirme, class_weight) için C ızgarası; satır başına CV ortalaması ve std."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    rows = []
    cv = StratifiedKFold(tcfg["cv_folds"], shuffle=True, random_state=42)
    for k in tcfg["n_frames"]:
        for pooling in tcfg["pooling"]:
            X = pool_frames(F, k, pooling)
            for cw in tcfg["class_weight"]:
                g = GridSearchCV(LogisticRegression(max_iter=max_iter, class_weight=_cw(cw)),
                                 {"C": tcfg["C"]}, cv=cv, scoring="f1_macro", n_jobs=-1)
                g.fit(X, y)
                for C, m, s in zip(g.cv_results_["param_C"], g.cv_results_["mean_test_score"],
                                   g.cv_results_["std_test_score"]):
                    rows.append({"n_frames": k, "pooling": pooling, "class_weight": cw or "none",
                                 "C": float(C), "cv_macro_f1": round(float(m), 4), "cv_std": round(float(s), 4)})
                print(f"  k={k:2d} {pooling:8s} cw={cw or 'none':8s} en iyi CV makro-F1={g.best_score_:.4f} "
                      f"(C={g.best_params_['C']})")
    return rows


def pick_best(rows: list[dict], key: str) -> dict:
    """En yüksek skor; eşitlikte daha az kare ve daha basit birleştirme (daha ucuz model)."""
    return max(rows, key=lambda r: (r[key], -r["n_frames"], r.get("pooling") == "mean"))


def prompt_texts(enc, templates: list[str], names: list[str], ensemble: bool) -> dict[str, np.ndarray]:
    """Şablon -> (sınıf sayısı x D) metin özellikleri. 'ortalama' = tüm şablonların ortalaması."""
    out = {t: enc.texts([t.format(n) for n in names]) for t in templates}
    if ensemble:
        out["ortalama"] = l2norm(np.mean(list(out.values()), axis=0))
    return out


def search_zero_shot(F: np.ndarray, y: np.ndarray, texts: dict, n_frames: list[int], classes) -> list[dict]:
    rows = []
    for k in n_frames:
        X = pool_frames(F, k, "mean")
        for t, T in texts.items():
            m = evaluate(softmax(100.0 * X @ T.T), y, classes)
            rows.append({"n_frames": k, "prompt": t, "train_macro_f1": round(m["macro_f1"], 4),
                         "train_accuracy": round(m["accuracy"], 4)})
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/events.yaml")
    ap.add_argument("--no-zero-shot", action="store_true")
    args = ap.parse_args(argv)

    import joblib
    from sklearn.linear_model import LogisticRegression

    cfg = load_config(args.config)
    tcfg, dflt = cfg["tune"], cfg["tune"]["default"]
    classes = sorted(cfg["classes"])
    cidx = {c: i for i, c in enumerate(classes)}
    tr_ids, tr_lab, Ftr = load_features(feature_path(cfg, "train", per_frame=True))
    te_ids, te_lab, Fte = load_features(feature_path(cfg, "test", per_frame=True))
    ytr = np.array([cidx[c] for c in tr_lab])
    yte = np.array([cidx[c] for c in te_lab])
    subset = set((ROOT / cfg["eval_subset"]).read_text(encoding="utf-8").split())
    sub_mask = np.array([i in subset for i in te_ids])

    tag = cfg["clip_model"].split("/")[-1]
    out = Path(cfg["out_dir"]) / f"{dt.date.today():%Y-%m-%d}_{tag}_ayar"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out / Path(args.config).name)

    def score(probs):
        return {"test": evaluate(probs, yte, classes),
                "capera_eval_200": evaluate(probs[sub_mask], yte[sub_mask], classes) if sub_mask.any() else None}

    def fit(k, pooling, C, cw):
        clf = LogisticRegression(max_iter=cfg["classifier"]["max_iter"], C=C, class_weight=_cw(cw))
        clf.fit(pool_frames(Ftr, k, pooling), ytr)
        return clf, clf.predict_proba(pool_frames(Fte, k, pooling))

    n_lin = len(tcfg["n_frames"]) * len(tcfg["pooling"]) * len(tcfg["class_weight"]) * len(tcfg["C"])
    print(f"Doğrusal sınıflandırıcı: {n_lin} ayar x {tcfg['cv_folds']} kat CV (train, {len(ytr)} video)")
    lin_rows = search_linear(Ftr, ytr, tcfg, cfg["classifier"]["max_iter"])
    write_rows(out / "arama_linear.csv", lin_rows)
    best = pick_best(lin_rows, "cv_macro_f1")
    print("Seçilen:", best)

    metrics = {"clip_model": cfg["clip_model"], "n_train": int(len(ytr)), "n_test": int(len(yte)),
               "selection": {"clip_linear": best}, "default": dflt, "methods": {}}
    clf, p_best = fit(best["n_frames"], best["pooling"], best["C"], best["class_weight"])
    _, p_def = fit(dflt["n_frames"], dflt["pooling"], dflt["C"], dflt["class_weight"])
    results = {"linear": p_best, "linear_varsayilan": p_def}

    if not args.no_zero_shot:
        from src.events.common import ClipEncoder
        enc = ClipEncoder(cfg["clip_model"])
        names = [cfg["classes"][c]["en"] for c in classes]
        templates = list(dict.fromkeys(tcfg["zero_shot_prompts"] + [dflt["prompt"]]))
        texts = prompt_texts(enc, templates, names, tcfg.get("zero_shot_ensemble", True))
        zs_rows = search_zero_shot(Ftr, ytr, texts, tcfg["n_frames"], classes)
        write_rows(out / "arama_zero_shot.csv", zs_rows)
        zbest = max(zs_rows, key=lambda r: (r["train_macro_f1"], -r["n_frames"]))
        print("Sıfır-atış seçilen:", zbest)
        metrics["selection"]["clip_zero_shot"] = zbest
        results["zero_shot"] = softmax(100.0 * pool_frames(Fte, zbest["n_frames"], "mean") @ texts[zbest["prompt"]].T)
        results["zero_shot_varsayilan"] = softmax(
            100.0 * pool_frames(Fte, dflt["n_frames"], "mean") @ texts[dflt["prompt"]].T)

    for name, probs in results.items():
        metrics["methods"][f"clip_{name}"] = score(probs)
        write_confusion(out / f"confusion_clip_{name}.csv", yte, probs.argmax(1), classes)
        m = metrics["methods"][f"clip_{name}"]["test"]
        print(f"clip_{name:22s} test: doğruluk={m['accuracy']:.3f} makro-F1={m['macro_f1']:.3f} "
              f"top-3={m['top3_accuracy']:.3f}")

    with open(out / "predictions_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "gercek", "tahmin", "skor", "capera_eval_200"])
        for vid, yy, row, s in zip(te_ids, yte, p_best, sub_mask):
            w.writerow([vid, classes[yy], classes[row.argmax()], round(float(row.max()), 4), int(s)])

    joblib.dump({"clf": clf, "classes": classes, "clip_model": cfg["clip_model"],
                 "n_frames": best["n_frames"], "pooling": best["pooling"]}, out / "classifier.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Çıktı:", out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
