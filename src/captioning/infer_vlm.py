"""Yerel görüntü-dil modeliyle çıkarım: --adapter yoksa eğitimsiz, varsa ince ayarlı model (Ç6).

    python -m src.captioning.infer_vlm --manifest vrs_eval_500.jsonl --out <klasör>/egitimsiz
    python -m src.captioning.infer_vlm --manifest vrs_eval_500.jsonl --adapter <eğitim>/best --out <klasör>/ince_ayarli

Çıktı biçimi batch ve infer_baseline ile aynıdır. Token sınırında kesilen yanıt (çoğu kez tekrar döngüsü) atılmaz:
modelin gerçek çıktısıdır, metin olduğu gibi puanlanır, kaydında "truncated" işaretlenir ve özette sayılır.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import torch

from src.captioning import vlm
from src.captioning.batch import atomic_json, error_label, fingerprint, record_path
from src.captioning.dataset import ROOT, digest, read_manifest
from src.captioning.infer import make_evidence
from src.captioning.qlora import adapter_digest
from src.common.config import load_config


@torch.no_grad()
def generate(model, processor, path, prompt, cfg):
    batch = vlm.to_device(vlm.encode_prompt(processor, path, prompt, cfg), next(model.parameters()).device)
    stop = vlm.end_token(processor)
    output = model.generate(**batch, max_new_tokens=cfg["generate"]["max_new_tokens"], do_sample=False,
                            temperature=None, top_p=None, top_k=None, eos_token_id=stop, pad_token_id=stop)
    answer = output[0, batch["input_ids"].shape[1]:].tolist()
    truncated = stop not in answer
    text = processor.tokenizer.decode(answer if truncated else answer[:answer.index(stop)], skip_special_tokens=True).strip()
    if not text:
        raise ValueError("Boş yanıt")
    return text, truncated


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/qlora.yaml"))
    ap.add_argument("--adapter", type=Path, help="qlora çıktısındaki best/ klasörü")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    rows, cfg = read_manifest(a.manifest), load_config(a.config)
    if any(row["media_type"] != "image" for row in rows):
        raise ValueError("Bu çıkarım yalnızca görüntü içindir")
    prompt_id, prompt = vlm.load_prompt(cfg)
    adapter_sha = None
    if a.adapter:
        summary = json.loads((a.adapter.parent / "training_summary.json").read_text(encoding="utf-8"))
        adapter_sha = adapter_digest(a.adapter)
        if not summary["complete"] or summary["adapter_sha256"] != adapter_sha:
            raise ValueError("Eğitim tamamlanmamış veya LoRA dosyası değişmiş")
        trained = json.loads((a.adapter.parent / "experiment.json").read_text(encoding="utf-8"))["identity"]
        if trained["config"]["model"] != cfg["model"] or trained["prompt"] != prompt:
            raise ValueError("Çıkarımın modeli veya istemi eğitimdekinden farklı")
    model, processor, commit = vlm.load_model(cfg, a.adapter)
    model.eval()
    inference = {"model": cfg["model"], "generate": cfg["generate"], "prompt_id": prompt_id, "prompt": prompt}
    identity = fingerprint(rows, inference, {"commit": commit, "adapter_sha256": adapter_sha})
    if a.out.exists():
        if not a.resume:
            raise FileExistsError(a.out)
        if json.loads((a.out / "experiment.json").read_text(encoding="utf-8"))["fingerprint"] != identity:
            raise ValueError("Model, istem, ayarlar veya manifest değişmiş")
    else:
        a.out.mkdir(parents=True)
        atomic_json(a.out / "experiment.json", {"fingerprint": identity, "config": inference, "model_commit": commit,
                                               "adapter_sha256": adapter_sha, "manifest": rows})
    (a.out / "records").mkdir(exist_ok=True)
    name = cfg["model"]["id"].split("/")[-1] + ("+qlora" if a.adapter else "")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f_vlm")
    successes, failures = [], []
    for i, row in enumerate(rows, 1):
        dest = record_path(a.out, row["id"])
        try:
            media_sha = digest(row["path"])
            if dest.exists():
                saved = json.loads(dest.read_text(encoding="utf-8"))
                if saved["input_sha256"] != media_sha:
                    raise ValueError("Mevcut medya değişmiş")
            else:
                from PIL import Image
                start = time.perf_counter()
                text, truncated = generate(model, processor, row["path"], prompt, cfg)
                with Image.open(row["path"]) as image:
                    metadata = {"width": image.width, "height": image.height}
                evidence = make_evidence(Path(row["path"]), "image", row["dataset"], metadata, {"mode": "image"}, text,
                                         name, {"prompt_id": prompt_id}, str(a.config), run_id)
                evidence["source"]["id"] = row["id"]
                evidence["source"].pop("path", None)
                evidence["modules"][0]["version"] = adapter_sha or commit
                saved = {"id": row["id"], "text_tr": text, "truncated": truncated, "input_sha256": media_sha, "sampling": {"mode": "image"},
                         "elapsed_s": time.perf_counter() - start, "evidence": evidence}
                atomic_json(dest, saved)
            successes.append(saved)
        except (OSError, ValueError) as error:
            failures.append({"id": row["id"], "error": error_label(error), "detail": str(error)[:200]})
        if i % 25 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    temp = a.out / "predictions.jsonl.partial"
    with temp.open("w", encoding="utf-8") as stream:
        for row in successes:
            stream.write(json.dumps({k: row[k] for k in ("id", "text_tr", "input_sha256")}, ensure_ascii=False) + "\n")
    temp.replace(a.out / "predictions.jsonl")
    summary = {"expected": len(rows), "successful": len(successes), "failed": len(failures),
               "truncated": [row["id"] for row in successes if row.get("truncated")],
               "complete": not failures, "failures": failures}
    atomic_json(a.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
