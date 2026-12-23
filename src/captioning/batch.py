"""Manifestten sınırlı eşzamanlı, kaldığı yerden devam eden EVREN çıkarımı."""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

from src.captioning.dataset import ROOT, digest, read_manifest
from src.captioning.infer import make_evidence, prepare
from src.common.config import load_config
from src.evren.client import EvrenClient, is_peak
from src.evidence.schema import validate_evidence


def atomic_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def record_path(out: Path, sid: str) -> Path:
    return out / "records" / (hashlib.sha256(sid.encode()).hexdigest() + ".json")


def fingerprint(rows, cfg, evren):
    return hashlib.sha256(json.dumps({"manifest": rows, "captioning": cfg, "evren": evren},
                                    ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def error_label(error):
    # SDK hatalarının gövdesi istek içeriğini/kimlik bilgilerini içerebilir; kaydedilmez.
    status = getattr(error, "status_code", None)
    return f"HTTP {status}" if status else type(error).__name__


async def run_batch(rows, cfg, evren, paths, out: Path, *, client=None, resume=False,
                    dry_run=False, config_path="configs/captioning.yaml", workers=None):
    if dry_run:
        for row in rows:
            await asyncio.to_thread(prepare, Path(row["path"]), row["media_type"], cfg, cfg["video"]["mode"])
        return {"api_called": False, "planned": len(rows)}
    identity = fingerprint(rows, cfg, evren)
    manifest_file = out / "experiment.json"
    if out.exists():
        if not resume:
            raise FileExistsError("Çıktı dizini var; devam için --resume veya yeni --out seçin")
        if not manifest_file.exists() or json.loads(manifest_file.read_text(encoding="utf-8"))["fingerprint"] != identity:
            raise ValueError("Devam edilemiyor: manifest/model/istem/ayarlar değişmiş")
    else:
        out.mkdir(parents=True)
        atomic_json(manifest_file, {"fingerprint": identity, "manifest": rows,
                                   "captioning": cfg, "evren": evren})
    (out / "records").mkdir(exist_ok=True)
    if client is None:
        raise ValueError("run_batch'e yapılandırılmış istemci verilmeli")
    model = evren["models"][cfg["model_key"]]
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    queue = asyncio.Queue()
    for row in rows:
        queue.put_nowait(row)
    failures, reused = [], []
    before = dict(client.usage)

    async def worker():
        while not queue.empty():
            row = queue.get_nowait()
            dest = record_path(out, row["id"])
            try:
                media_sha = await asyncio.to_thread(digest, row["path"])
                if dest.exists():
                    saved = json.loads(dest.read_text(encoding="utf-8"))
                    if (saved["input_sha256"] != media_sha or saved["id"] != row["id"]
                            or validate_evidence(saved["evidence"])):
                        raise ValueError("Mevcut medya veya kayıt değişmiş")
                    reused.append(row["id"])
                    continue
                start = time.perf_counter()
                messages, metadata, sampling = await asyncio.to_thread(
                    prepare, Path(row["path"]), row["media_type"], cfg, cfg["video"]["mode"])
                text, finish = await client.chat(model, messages, return_finish=True,
                                                temperature=cfg["temperature"], max_tokens=cfg["max_tokens"])
                if finish == "length" or not text.strip():
                    raise ValueError("Yanıt boş veya kesilmiş")
                evidence = make_evidence(Path(row["path"]), row["media_type"], row["dataset"],
                                         metadata, sampling, text, model, cfg, config_path, run_id)
                evidence["source"]["id"] = row["id"]
                try:
                    evidence["source"]["path"] = str(Path(row["path"]).relative_to(Path(paths["data_root"])))
                except ValueError:
                    evidence["source"].pop("path", None)
                atomic_json(dest, {"id": row["id"], "text_tr": text, "input_sha256": media_sha,
                                   "elapsed_s": time.perf_counter() - start, "sampling": sampling,
                                   "evidence": evidence})
            except Exception as error:
                failures.append({"id": row["id"], "error": error_label(error)})
            finally:
                queue.task_done()

    n_workers = workers or evren["max_concurrency"]
    if not 1 <= n_workers <= evren["max_concurrency"]:
        raise ValueError("workers yapılandırılmış eşzamanlılık sınırını aşamaz")
    await asyncio.gather(*(worker() for _ in range(n_workers)))
    # Yalnızca bu oturumda doğrulanan başarılı kayıtlar; başarısız eski kayıtlar dahil edilmez.
    failed = {r["id"] for r in failures}
    predictions = [json.loads(record_path(out, r["id"]).read_text(encoding="utf-8")) for r in rows if r["id"] not in failed]
    temp = out / "predictions.jsonl.partial"
    with temp.open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps({k: row[k] for k in ("id", "text_tr", "input_sha256")}, ensure_ascii=False) + "\n")
    temp.replace(out / "predictions.jsonl")
    summary = {"expected": len(rows), "successful": len(predictions), "failed": len(failures),
               "reused": len(reused), "complete": not failures, "failures": failures,
               "usage_this_session": {k: client.usage[k] - before[k] for k in before}}
    atomic_json(out / f"session_{run_id}.json", summary)
    atomic_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/captioning.yaml"))
    ap.add_argument("--evren-config", default=str(ROOT / "configs/evren.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--video-mode", choices=("native", "frames"), help="Açık yöntem seçimi; deney kaydına işlenir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes-peak", action="store_true", help="Hafta içi 09-18 (x2 fiyat) toplu çalıştırmaya izin ver")
    a = ap.parse_args(argv)
    rows, cfg = read_manifest(a.manifest), load_config(a.config)
    if len(rows) > 50 and is_peak() and not (a.yes_peak or a.dry_run):
        print("Hafta içi 09–18: x2 fiyat. Akşam/hafta sonu çalıştırın veya --yes-peak verin.")
        return 2
    if a.video_mode:
        cfg["video"]["mode"] = a.video_mode
    evren, paths = load_config(a.evren_config), load_config(a.paths)

    async def execute():
        client = None if a.dry_run else EvrenClient.from_config(a.evren_config)
        try:
            return await run_batch(rows, cfg, evren, paths, a.out, client=client, resume=a.resume,
                                   dry_run=a.dry_run, config_path=a.config)
        finally:
            if client is not None:
                await client.aclose()

    result = asyncio.run(execute())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("complete", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
