"""CLIP özellikleri üzerinde olay sınıflandırıcısı eğitir ve değerlendirir.

    python -m src.events.train --config configs/events.yaml

Önce features.py ile train ve test özellikleri çıkarılmış olmalı.
İki yöntem aynı test kümesinde karşılaştırılır:
  * clip_linear    : lojistik regresyon (C, train üzerinde 5 katlı CV ile seçilir)
  * clip_zero_shot : eğitimsiz; kare özelliği ile "an aerial drone video frame of <sınıf>" metni benzerliği
Değerlendirme: CapERA test (1.391) ve dondurulmuş alt küme capera_eval_200.

Çıktı: <out_dir>/<tarih>_<clip>/
    classifier.joblib   (model + sınıf listesi + clip adı; predict.py okur)
    metrics.json        doğruluk, makro-F1, top-3 doğruluk, sınıf başına F1
    confusion_<yöntem>.csv, predictions_test.csv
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
from src.events.common import softmax
from src.events.features import feature_path, load_features

ROOT = Path(__file__).resolve().parents[2]


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


def evaluate(probs: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    pred = probs.argmax(axis=1)
    per_cls = f1_score(y, pred, labels=range(len(classes)), average=None, zero_division=0)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "top3_accuracy": topk_accuracy(probs, y, 3),
            "per_class_f1": {c: round(float(f), 4) for c, f in zip(classes, per_cls)}}


def zero_shot_probs(feats: np.ndarray, cfg: dict, classes: list[str]) -> np.ndarray:
    from src.events.common import ClipEncoder
    enc = ClipEncoder(cfg["clip_model"])
    prompts = [cfg["zero_shot_prompt"].format(cfg["classes"][c]["en"]) for c in classes]
    text = enc.texts(prompts)
    return softmax(100.0 * feats @ text.T)  # CLIP logit ölçeği ~100


def write_confusion(path: Path, y: np.ndarray, pred: np.ndarray, classes: list[str]) -> None:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gercek\\tahmin"] + classes)
        for c, row in zip(classes, cm):
            w.writerow([c] + list(map(int, row)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/events.yaml")
    ap.add_argument("--no-zero-shot", action="store_true")
    args = ap.parse_args(argv)

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    cfg = load_config(args.config)
    classes = sorted(cfg["classes"])
    cidx = {c: i for i, c in enumerate(classes)}
    tr_ids, tr_lab, Xtr = load_features(feature_path(cfg, "train"))
    te_ids, te_lab, Xte = load_features(feature_path(cfg, "test"))
    ytr = np.array([cidx[c] for c in tr_lab])
    yte = np.array([cidx[c] for c in te_lab])

    grid = GridSearchCV(LogisticRegression(max_iter=cfg["classifier"]["max_iter"]),
                        {"C": cfg["classifier"]["cv_grid"]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro", n_jobs=-1)
    grid.fit(Xtr, ytr)
    clf = grid.best_estimator_
    print(f"En iyi C={grid.best_params_['C']} (CV makro-F1={grid.best_score_:.3f})")

    subset = set((ROOT / cfg["eval_subset"]).read_text(encoding="utf-8").split())
    sub_mask = np.array([i in subset for i in te_ids])

    results = {"linear": clf.predict_proba(Xte)}
    if not args.no_zero_shot:
        results["zero_shot"] = zero_shot_probs(Xte, cfg, classes)

    tag = cfg["clip_model"].split("/")[-1]
    out = Path(cfg["out_dir"]) / f"{dt.date.today():%Y-%m-%d}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, out / Path(args.config).name)

    metrics = {"clip_model": cfg["clip_model"], "n_frames": cfg["n_frames"], "best_C": grid.best_params_["C"],
               "cv_macro_f1": float(grid.best_score_), "n_train": int(len(ytr)), "methods": {}}
    for name, probs in results.items():
        metrics["methods"][f"clip_{name}"] = {
            "test": evaluate(probs, yte, classes),
            "capera_eval_200": evaluate(probs[sub_mask], yte[sub_mask], classes) if sub_mask.any() else None,
        }
        write_confusion(out / f"confusion_clip_{name}.csv", yte, probs.argmax(1), classes)
        m = metrics["methods"][f"clip_{name}"]["test"]
        print(f"clip_{name:9s} test: doğruluk={m['accuracy']:.3f} makro-F1={m['macro_f1']:.3f} "
              f"top-3={m['top3_accuracy']:.3f}")

    with open(out / "predictions_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "gercek", "tahmin", "skor", "capera_eval_200"])
        p = results["linear"]
        for vid, y, row, s in zip(te_ids, yte, p, sub_mask):
            w.writerow([vid, classes[y], classes[row.argmax()], round(float(row.max()), 4), int(s)])

    joblib.dump({"clf": clf, "classes": classes, "clip_model": cfg["clip_model"], "n_frames": cfg["n_frames"]},
                out / "classifier.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Çıktı:", out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
