"""Sıfır yeni çeviri isteği şartıyla SentencePiece + donmuş/layer4 eğitimini yürütür."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.captioning.dataset import ROOT, read_ids
from src.captioning.prepare_baseline import verified_text_splits
from src.common.config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("vrsbench", "capera"), default="vrsbench")
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--translations", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/baseline.yaml"))
    ap.add_argument("--paths", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="Tokenizer/medya hazırla; görüntü modelini eğitme")
    transfer = ap.add_mutually_exclusive_group()
    transfer.add_argument("--warm-start", type=Path,
                          help="Başka veri setinde (ör. VRSBench) eğitilmiş best.pt: ağırlıklar ve tokenizer buradan")
    transfer.add_argument("--tokenizer-checkpoint", type=Path,
                          help="Denetim koşusu: tokenizer bu best.pt dosyasından, ağırlıklar sıfırdan")
    ap.add_argument("--frame-cache", type=Path, help="Video karelerinin yerel önbelleği (Colab'da /content altında)")
    a = ap.parse_args(argv)
    cfg, paths = load_config(a.config), load_config(a.paths)
    status, _, _ = verified_text_splits(a.dataset, paths, read_ids(a.ids), a.translations, cfg)
    print(json.dumps(status, ensure_ascii=False), flush=True)
    if status["planned_new_requests"]:
        print("DURDU: yeni çeviri isteği var; hiçbir eğitim veya API çağrısı başlatılmadı.")
        return 2
    if a.dry_run:
        return 0
    from src.captioning import prepare_baseline, training_data, train, compare_baselines
    common = ["--dataset", a.dataset, "--ids", str(a.ids), "--translations", str(a.translations),
              "--config", str(a.config), "--paths", str(a.paths)]
    tok, data = a.out / "tokenizer", a.out / "data"
    external = (["--warm-start", str(a.warm_start)] if a.warm_start else
                ["--tokenizer-checkpoint", str(a.tokenizer_checkpoint)] if a.tokenizer_checkpoint else [])
    # Dış tokenizer kullanılırken yenisi eğitilmez; parçalar değişirse ağırlıklar uymaz.
    steps = ((training_data, data),) if external else ((prepare_baseline, tok), (training_data, data))
    for module, dest in steps:
        args = common + ["--out", str(dest)]
        if dest.exists():
            args.append("--resume")
        rc = module.main(args)
        if rc:
            return rc
    if a.prepare_only:
        return 0
    common = ["--train-manifest", str(data / "train.jsonl"), "--val-manifest", str(data / "validation.jsonl"),
              "--config", str(a.config)]
    if a.frame_cache:
        common += ["--frame-cache", str(a.frame_cache)]
    first, second = a.out / "frozen", a.out / "layer4_finetune"
    for stage, dest in (("frozen", first), ("finetune", second)):
        print(f"Aşama başlıyor: {stage} -> {dest}", flush=True)
        args = common + ["--stage", stage, "--out", str(dest)]
        if stage == "finetune":
            args += ["--init-checkpoint", str(first / "best.pt")]
        if stage == "frozen" or not external:
            args += external or ["--tokenizer-dir", str(tok)]
        if (dest / "last.pt").exists():
            args.append("--resume")
        rc = train.main(args)
        if rc:
            return rc
    return compare_baselines.main(["--frozen", str(first), "--finetune", str(second), "--out", str(a.out)])


if __name__ == "__main__":
    raise SystemExit(main())
