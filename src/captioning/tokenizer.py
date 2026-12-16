"""Eğitim açıklamalarından öğrenilen, checkpoint içinde taşınan SentencePiece."""
from __future__ import annotations

import hashlib
import io
import json
import math
import unicodedata


def corpus_hash(rows):
    records = [{k: row[k] for k in ("id", "dataset", "refs_tr")} for row in sorted(rows, key=lambda r: r["id"])]
    return hashlib.sha256(json.dumps(records, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class SentencePieceTokenizer:
    def __init__(self, model_proto: bytes, provenance=None):
        import sentencepiece as spm
        self.model_proto = model_proto
        self.sp = spm.SentencePieceProcessor(model_proto=model_proto)
        if (self.sp.pad_id(), self.sp.bos_id(), self.sp.eos_id(), self.sp.unk_id()) != (0, 1, 2, 3):
            raise ValueError("SentencePiece özel kimlikleri pad=0/bos=1/eos=2/unk=3 olmalı")
        self.provenance = provenance or {}

    @property
    def vocab_size(self):
        return self.sp.get_piece_size()

    @property
    def sha256(self):
        return hashlib.sha256(self.model_proto).hexdigest()

    @classmethod
    def train(cls, captions, cfg, provenance=None):
        import sentencepiece as spm
        texts = [unicodedata.normalize("NFC", text) for text in captions]
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("SentencePiece için dolu eğitim açıklamaları gerekli")
        if any(len(text.encode()) > cfg["max_sentence_length"] for text in texts):
            raise ValueError("Bir eğitim açıklaması SentencePiece max_sentence_length sınırını aşıyor")
        writer = io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(texts), model_writer=writer,
            model_type=cfg["model_type"], vocab_size=cfg["vocab_size"],
            character_coverage=cfg["character_coverage"], normalization_rule_name="identity",
            pad_id=0, bos_id=1, eos_id=2, unk_id=3,
            num_threads=1, shuffle_input_sentence=False, input_sentence_size=0,
            hard_vocab_limit=False, max_sentence_length=cfg["max_sentence_length"],
            minloglevel=2)
        return cls(writer.getvalue(), provenance)

    def pieces(self, text):
        return self.sp.encode(unicodedata.normalize("NFC", text), out_type=int)

    def encode(self, text, max_tokens):
        if max_tokens < 3:
            raise ValueError("max_tokens en az 3 olmalı")
        return [1, *self.pieces(text)[:max_tokens - 2], 2]

    def decode(self, values):
        kept = []
        for value in values:
            if value == 2:
                break
            if value not in (0, 1):
                kept.append(value)
        return self.sp.decode(kept).strip()

    def state(self):
        return {"type": "sentencepiece", "model_proto": self.model_proto,
                "sha256": self.sha256, "provenance": self.provenance}


def from_checkpoint(checkpoint):
    if "tokenizer" in checkpoint:
        state = checkpoint["tokenizer"]
        if state["type"] != "sentencepiece":
            raise ValueError("Bilinmeyen tokenizer türü")
        tokenizer = SentencePieceTokenizer(state["model_proto"], state["provenance"])
        if tokenizer.sha256 != state["sha256"]:
            raise ValueError("Checkpoint tokenizer özeti uyuşmuyor")
        return tokenizer
    # Eski kelime sözlüğüyle eğitilmiş modelleri yalnızca geriye uyum için okuyabil.
    from src.captioning.baseline import Vocabulary
    return Vocabulary(checkpoint["vocabulary"])


def length_report(tokenizer, rows, candidates=(96, 128, 160, 192, 256, 320, 384, 512), max_fraction=0.01):
    lengths = [len(tokenizer.pieces(text)) + 2 for row in rows for text in row["refs_tr"]]
    ordered = sorted(lengths)
    if not ordered:
        raise ValueError("Uzunluk raporu için açıklama yok")
    def percentile(p):
        return ordered[max(0, math.ceil(len(ordered) * p) - 1)]
    candidates = sorted(set(candidates) | {math.ceil(ordered[-1] / 16) * 16})
    coverage = {str(n): {"truncated": sum(length > n for length in lengths),
                         "fraction": sum(length > n for length in lengths) / len(lengths)} for n in candidates}
    recommended = next(n for n in candidates if coverage[str(n)]["fraction"] <= max_fraction)
    return {"n_samples": len(rows), "n_captions": len(lengths), "includes_bos_eos": True,
            "p50": percentile(0.5), "p95": percentile(0.95), "p99": percentile(0.99), "max": max(lengths),
            "limits": coverage, "max_truncation_fraction": max_fraction, "recommended_max_tokens": recommended}
