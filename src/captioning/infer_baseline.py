"""Eğitilmiş karşılaştırma modelinden VLM ile aynı manifest ve evidence sözleşmesiyle çıkarım."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import torch

from src.captioning.baseline import CaptionModel, encoder_name, load_frames
from src.captioning.tokenizer import from_checkpoint
from src.captioning.batch import atomic_json, error_label, fingerprint, record_path
from src.captioning.dataset import digest, read_manifest
from src.captioning.infer import make_evidence
from src.captioning.train import select_device
from src.evren.media import video_info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--beams", type=int, default=1, help="Birlikte izlenen aday cümle sayısı; 1 = eski yöntem")
    a = ap.parse_args(argv)
    rows = read_manifest(a.manifest)
    checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    cfg, vocabulary = checkpoint["config"], from_checkpoint(checkpoint)
    checkpoint_sha = digest(a.checkpoint)
    decoding = {"beams": a.beams} if a.beams != 1 else {}  # eski deneylerin kimliği değişmesin
    identity = fingerprint(rows, cfg, {"checkpoint_sha256": checkpoint_sha, **decoding})
    if a.out.exists():
        if not a.resume:
            raise FileExistsError(a.out)
        if json.loads((a.out / "experiment.json").read_text(encoding="utf-8"))["fingerprint"] != identity:
            raise ValueError("Checkpoint, ayarlar veya manifest değişmiş")
    else:
        a.out.mkdir(parents=True)
        atomic_json(a.out / "experiment.json", {"fingerprint": identity, "config": cfg,
                                               "checkpoint_sha256": checkpoint_sha, "manifest": rows, **decoding})
    (a.out / "records").mkdir(exist_ok=True)
    device = select_device(a.device)
    model = CaptionModel(vocabulary.vocab_size, cfg, load_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f_baseline")
    successes, failures = [], []
    for row in rows:
        try:
            media_sha = digest(row["path"])
            dest = record_path(a.out, row["id"])
            if dest.exists():
                saved = json.loads(dest.read_text(encoding="utf-8"))
                if saved["input_sha256"] != media_sha:
                    raise ValueError("Mevcut medya değişmiş")
                successes.append(saved)
                continue
            frames = load_frames(row["path"], row["media_type"], cfg).unsqueeze(0).to(device)
            valid = torch.ones(frames.shape[:2], dtype=torch.bool, device=device)
            ids = (model.generate(frames, valid) if a.beams == 1 else
                   model.beam_search(frames, valid, a.beams))[0].tolist()
            if 2 not in ids:
                raise ValueError("Üretim max_tokens sınırında kesildi")
            text = vocabulary.decode(ids)
            if not text:
                raise ValueError("Model boş metin üretti")
            if row["media_type"] == "image":
                from PIL import Image
                with Image.open(row["path"]) as image:
                    metadata = {"width": image.width, "height": image.height}
                sampling = {"mode": "image"}
            else:
                metadata = video_info(row["path"])
                n = min(metadata["n_frames"], cfg["model"]["max_frames"])
                sampling = {"mode": "frames", "sampled_frames": [
                    {"frame": round(i * (metadata["n_frames"] - 1) / max(1, n - 1)),
                     "time_s": round(i * (metadata["n_frames"] - 1) / max(1, n - 1)) / metadata["fps"]}
                    for i in range(n)], "time_basis": "frame_index/fps"}
            evidence = make_evidence(Path(row["path"]), row["media_type"], row["dataset"], metadata,
                                     sampling, text, f"{encoder_name(cfg)}-transformer", {"prompt_id": "baseline_greedy_v1" if a.beams == 1 else f"baseline_beam{a.beams}_v1"},
                                     str(a.checkpoint), run_id)
            evidence["source"]["id"] = row["id"]
            evidence["source"].pop("path", None)  # manifest yolu data_root'a göre olmak zorunda değil
            evidence["modules"][0]["version"] = checkpoint_sha
            saved = {"id": row["id"], "text_tr": text, "input_sha256": media_sha,
                     "sampling": sampling, "evidence": evidence}
            atomic_json(dest, saved)
            successes.append(saved)
        except Exception as error:
            failures.append({"id": row["id"], "error": error_label(error)})
    temp = a.out / "predictions.jsonl.partial"
    with temp.open("w", encoding="utf-8") as stream:
        for row in successes:
            stream.write(json.dumps({k: row[k] for k in ("id", "text_tr", "input_sha256")}, ensure_ascii=False) + "\n")
    temp.replace(a.out / "predictions.jsonl")
    summary = {"expected": len(rows), "successful": len(successes), "failed": len(failures),
               "complete": not failures, "failures": failures}
    atomic_json(a.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
