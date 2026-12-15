"""Tek görüntü/video için EVREN betimleme ve evidence.json çıktısı.

    python -m src.captioning.infer --model-info
    python -m src.captioning.infer --image /content/ornek.png --dry-run
    python -m src.captioning.infer --video /content/ornek.mp4
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import shutil
from pathlib import Path

from src.common.config import load_config
from src.evren.client import EvrenClient
from src.evren.media import image_part, sample_video, video_info, video_part
from src.evidence.schema import validate_evidence

ROOT = Path(__file__).resolve().parents[2]


def prepare(path: Path, kind: str, cfg: dict, video_mode: str) -> tuple[list[dict], dict, dict]:
    """İsteği anahtar gerektirmeden hazırlar; yöntem ve örnekleme kaydı ayrı tutulur."""
    if video_mode not in ("frames", "native"):
        raise ValueError("video.mode frames veya native olmalı")
    if kind == "image":
        from PIL import Image
        part = image_part(path, max_bytes=cfg["media"]["max_image_bytes"])
        with Image.open(path) as image:
            metadata = {"width": image.width, "height": image.height}
        parts, sampling = [part], {"mode": "image"}
    elif video_mode == "frames":
        parts, info = sample_video(path, **{k: cfg["video"][k] for k in
                                           ("max_frames", "max_edge", "jpeg_quality")})
        metadata = {k: info[k] for k in ("width", "height", "fps", "n_frames", "duration_s")}
        sampling = {"mode": "frames", "sampled_frames": info["sampled_frames"],
                    "time_basis": info["time_basis"]}
    else:
        part = video_part(path, max_bytes=cfg["media"]["max_video_bytes"],
                          max_duration_s=cfg["media"]["max_video_duration_s"],
                          max_pixels=cfg["media"].get("max_video_pixels"))
        metadata = video_info(path)
        parts, sampling = [part], {"mode": "native",
                                  "gateway_support_verified": cfg["video"].get("native_support_verified", False)}
    return [{"role": "user", "content": [{"type": "text", "text": cfg["prompt"]}, *parts]}], metadata, sampling


def make_evidence(path: Path, kind: str, dataset: str, metadata: dict, sampling: dict,
                  text: str, model: str, cfg: dict, config_path: str, run_id: str) -> dict:
    warnings = []
    if sampling["mode"] == "frames":
        warnings.append("Video örneklenmiş karelerden betimlendi; kare aralarındaki olaylar doğrulanmadı.")
        warnings.append("Zamanlar kare_indeksi/FPS ile yaklaşık hesaplandı; kesin PTS değildir.")
    ev = {"schema_version": "0.1",
          "source": {"id": path.name, "dataset": dataset, "media_type": kind, "path": path.name, **metadata},
          "modules": [{"name": "captioning", "model": model, "version": "evren-api",
                       "config": config_path, "run_id": run_id,
                       "created_at": dt.datetime.now(dt.timezone.utc).isoformat()}],
          "caption": {"text_tr": text, "prompt_id": cfg["prompt_id"]}, "warnings": warnings}
    errors = validate_evidence(ev)
    if errors:
        raise ValueError("Geçersiz kanıt çıktısı: " + "; ".join(errors))
    return ev


async def _run(args, cfg, evren, paths) -> int:
    model = evren["models"][cfg["model_key"]]
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f_evren")
    path = Path(args.image or args.video) if not args.model_info else None
    kind = "image" if args.image else "video"
    sampling = {}
    if path is not None:
        messages, metadata, sampling = prepare(path, kind, cfg, args.video_mode or cfg["video"]["mode"])
    if args.dry_run:
        print(json.dumps({"model": model, "api_called": False, "input": str(path) if path else None,
                          "metadata": metadata if path else None, "sampling": sampling},
                         ensure_ascii=False, indent=2))
        return 0

    destination = (Path(args.out) if args.out else
                   Path(paths["outputs_root"]) / run_id / ("model_info.json" if args.model_info else "evidence.json"))
    if destination.exists():
        raise FileExistsError(f"Çıktı zaten var; başka --out seçin: {destination}")
    client = EvrenClient.from_config(args.evren_config)
    try:
        if args.model_info:
            output = await client.model_info(model)
        else:
            text, finish = await client.chat(model, messages, return_finish=True,
                                             temperature=cfg["temperature"], max_tokens=cfg["max_tokens"])
            if finish == "length":
                raise ValueError("Yanıt token sınırında kesildi; sonuç tamamlanmış sayılmadı")
            if not text:
                raise ValueError("Model boş betimleme döndürdü; sonuç kaydedilmedi")
            output = make_evidence(path, kind, args.dataset, metadata, sampling, text, model,
                                   cfg, str(args.config), run_id)
            # evidence.source.path yalnızca data_root'a gerçekten göreliyse yazılır.
            # Colab önbelleği / haricî örneklerin kesin yolu run kaydında korunur.
            try:
                output["source"]["path"] = str(path.resolve().relative_to(Path(paths["data_root"]).resolve()))
            except ValueError:
                output["source"].pop("path", None)
    finally:
        await client.aclose()

    destination.parent.mkdir(parents=True, exist_ok=True)
    # 'x': aynı çıktı yolunu eşzamanlı kullanan başka işi ezme.
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
    shutil.copyfile(args.config, destination.with_name(destination.stem + ".captioning.yaml"))
    shutil.copyfile(args.evren_config, destination.with_name(destination.stem + ".evren.yaml"))
    destination.with_name(destination.stem + ".run.json").write_text(
        json.dumps({"run_id": run_id, "model": model, "input_path": str(path.resolve()) if path else None,
                    "sampling": sampling, "usage": client.usage},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Çıktı: {destination}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EVREN görüntü/video betimleme denemesi")
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--image", help="Yerel JPEG/PNG/WEBP yolu")
    action.add_argument("--video", help="Yerel video yolu")
    action.add_argument("--model-info", action="store_true", help="Canlı model kartını ve varsa sınırlarını oku")
    ap.add_argument("--config", default=str(ROOT / "configs" / "captioning.yaml"))
    ap.add_argument("--evren-config", default=str(ROOT / "configs" / "evren.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs" / "paths.yaml"))
    ap.add_argument("--video-mode", choices=("frames", "native"), default=None)
    ap.add_argument("--dataset", choices=("vrsbench", "capera", "visdrone_mot", "rsicd", "other"), default="other")
    ap.add_argument("--out", help="Çıktı JSON yolu (var olan dosya ezilmez)")
    ap.add_argument("--dry-run", action="store_true", help="Girdiyi kontrol et; API çağırma, çıktı yazma")
    args = ap.parse_args(argv)
    from openai import OpenAIError
    try:
        return asyncio.run(_run(args, load_config(args.config), load_config(args.evren_config), load_config(args.paths)))
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        hints = {401: "EVREN_API_KEY geçersiz veya süresi dolmuş.",
                 403: "Hesap erişimini ve kullanım şartları onayını kontrol edin.",
                 400: "Girdi biçimini ve model kartını kontrol edin; native video geçitte desteklenmiyor olabilir.",
                 404: "Model adı veya model erişimi bulunamadı."}
        print(f"EVREN hatası ({status or type(error).__name__}): " + hints.get(status, "Ağ bağlantısını ve sağlayıcı durumunu kontrol edin."))
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f"İşlem tamamlanamadı: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
