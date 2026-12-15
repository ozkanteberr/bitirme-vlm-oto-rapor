"""Türkçe çok referanslı betimleme değerlendirmesi; eşleşme ve kapsam zorunlu."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import unicodedata
from pathlib import Path

from src.captioning.dataset import ROOT, digest, read_ids
from src.common.config import load_config
from src.common.io import read_jsonl


def normalized(text):
    return unicodedata.normalize("NFC", text).strip()


def tr_lower(text):
    return normalized(text).translate(str.maketrans("Iİ", "ıi")).lower()


class UnicodeTokenizer:
    def tokenize(self, text):
        return re.findall(r"\w+", tr_lower(text), flags=re.UNICODE)


def cider_text(text):
    return " ".join(re.findall(r"\w+|[^\w\s]", tr_lower(text), flags=re.UNICODE))


def indexed(path):
    rows = {}
    for row in read_jsonl(path):
        sid = row.get("id")
        if not isinstance(sid, str) or not sid or sid in rows:
            raise ValueError("Eksik/tekrarlanan örnek kimliği")
        rows[sid] = row
    if not rows:
        raise ValueError(f"Boş girdi: {path}")
    return rows


def align(predictions, references, expected, *, allow_partial=False, language="tr"):
    wanted = set(expected)
    unexpected = set(predictions) - wanted
    if unexpected:
        raise ValueError(f"Alt küme dışı tahminler: {sorted(unexpected)[:3]}")
    missing_predictions = wanted - predictions.keys()
    missing_references = wanted - references.keys()
    if not allow_partial and (missing_predictions or missing_references):
        raise ValueError(f"Eksik eşleşme: {len(missing_predictions)} tahmin, {len(missing_references)} referans")
    ids = [sid for sid in expected if sid in predictions and sid in references]
    if not ids:
        raise ValueError("Eşleşen örnek yok")
    hypotheses, refs = [], []
    for sid in ids:
        text = predictions[sid].get(f"text_{language}")
        group = references[sid].get(f"refs_{language}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{sid}: tahmin boş/geçersiz")
        if (not isinstance(group, list) or not group
                or any(not isinstance(r, str) or not r.strip() for r in group)):
            raise ValueError(f"{sid}: eksik/boş referans çevirisi")
        hypotheses.append(normalized(text))
        refs.append([normalized(r) for r in group])
    coverage = {"expected": len(expected), "evaluated": len(ids),
                "fraction": len(ids) / len(expected), "complete": len(ids) == len(expected),
                "missing_predictions": sorted(missing_predictions), "missing_references": sorted(missing_references)}
    return ids, hypotheses, refs, coverage


def score_captions(hypotheses, refs, cfg):
    scores, details, signatures = {}, {}, {}
    # SacreBLEU referansları örnek-major değil, referans-major ister.
    streams = [[group[k] if k < len(group) else None for group in refs]
               for k in range(max(map(len, refs)))]
    enabled = cfg["metrics"]
    unknown = set(enabled) - {"bleu", "rouge_l", "cider", "chrf", "bertscore"}
    if not enabled or unknown:
        raise ValueError(f"Geçersiz metrik listesi: {enabled}")
    if "bleu" in enabled:
        from sacrebleu.metrics import BLEU
        for n in range(1, 5):
            metric = BLEU(max_ngram_order=n, **cfg["bleu"])
            scores[f"BLEU-{n}"] = metric.corpus_score(hypotheses, streams).score
            signatures[f"BLEU-{n}"] = str(metric.get_signature())
    if "chrf" in enabled:
        from sacrebleu.metrics import CHRF
        metric = CHRF(**cfg["chrf"])
        scores["chrF"] = metric.corpus_score(hypotheses, streams).score
        signatures["chrF"] = str(metric.get_signature())
    if "rouge_l" in enabled:
        if cfg["rouge_l"] != {"tokenizer": "unicode_tr", "reference_reduction": "max_f1"}:
            raise ValueError("Desteklenmeyen ROUGE-L protokolü")
        from rouge_score.rouge_scorer import RougeScorer
        metric = RougeScorer(["rougeL"], use_stemmer=False, tokenizer=UnicodeTokenizer())
        values = [max(metric.score(ref, hyp)["rougeL"].fmeasure for ref in group)
                  for hyp, group in zip(hypotheses, refs)]
        scores["ROUGE-L"] = sum(values) / len(values)
        details["ROUGE-L"] = values
        signatures["ROUGE-L"] = cfg["rouge_l"]
    if "cider" in enabled:
        if cfg["cider"]["tokenizer"] != "unicode_tr_words_punctuation":
            raise ValueError("Desteklenmeyen CIDEr tokenizer")
        from pycocoevalcap.cider.cider import Cider
        ground_truth = {i: [cider_text(r) for r in group] for i, group in enumerate(refs)}
        results = {i: [cider_text(hyp)] for i, hyp in enumerate(hypotheses)}
        value, values = Cider(n=cfg["cider"]["n"], sigma=cfg["cider"]["sigma"]).compute_score(ground_truth, results)
        scores["CIDEr"] = float(value)
        details["CIDEr"] = [float(v) for v in values]
        signatures["CIDEr"] = {**cfg["cider"], "idf_corpus": "evaluated_references"}
    if "bertscore" in enabled:
        from bert_score import score
        (precision, recall, f1), signature = score(hypotheses, refs, return_hash=True, **cfg["bertscore"])
        for key, tensor in zip(("BERTScore-P", "BERTScore-R", "BERTScore-F1"), (precision, recall, f1)):
            values = tensor.detach().cpu().tolist()
            scores[key] = sum(values) / len(values)
            details[key] = values
        signatures["BERTScore"] = signature
    versions = {}
    for package in ("sacrebleu", "rouge-score", "pycocoevalcap", "bert-score", "torch", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"scores": scores, "per_sample": details, "signatures": signatures, "versions": versions,
            "scales": {"BLEU-1..4,chrF": "0..100", "ROUGE-L": "0..1",
                       "CIDEr": "pycocoevalcap raw (not x100)", "BERTScore": "raw cosine score"}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--references", required=True, type=Path, help="translate.py > refs_tr/<subset>.jsonl")
    ap.add_argument("--ids", required=True, type=Path, help="Dondurulmuş alt küme ID dosyası")
    ap.add_argument("--config", default=str(ROOT / "configs/evaluation.yaml"))
    ap.add_argument("--allow-partial", action="store_true", help="Eksik örnekleri açık kapsam kaydıyla değerlendir")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    ids, hypotheses, refs, coverage = align(indexed(a.predictions), indexed(a.references), read_ids(a.ids),
                                           allow_partial=a.allow_partial)
    cfg = load_config(a.config)
    output = score_captions(hypotheses, refs, cfg)
    output.update(ids=ids, coverage=coverage, config=cfg,
                  input_sha256={str(p): digest(p) for p in (a.predictions, a.references, a.ids)})
    output["notes"] = ["Referanslar otomatik Türkçe çeviridir; manual_check.csv insan kontrolü ayrıca raporlanmalıdır."]
    if not coverage["complete"]:
        output["notes"].append("Kısmi sonuçtur; tam alt küme sonucuyla doğrudan karşılaştırılamaz.")
    if len(ids) == 1 and "cider" in cfg["metrics"]:
        output["notes"].append("Tek örnekte CIDEr IDF sıfırlanır; anlamlı bir corpus değerlendirmesi değildir.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"coverage": {k: coverage[k] for k in ("expected", "evaluated", "fraction", "complete")},
                      "scores": output["scores"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
