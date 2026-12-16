"""Veri dosyalarını herkese açık Drive bağlantısından indirir (Drive kısayolu gerekmez).

    python scripts/indir_veri.py --hedef /content/dl visdrone_train visdrone_val capera
    DATA_ROOT=/content/dl python -m src.detection.visdrone_to_yolo ...

Var olan dosyayı yeniden indirmez. Kimlikler: configs/drive_ids.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import load_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gruplar", nargs="+")
    ap.add_argument("--hedef", required=True)
    ap.add_argument("--config", default="configs/drive_ids.yaml")
    args = ap.parse_args(argv)

    import gdown

    files = load_config(args.config)["files"]
    failed = []
    for g in args.gruplar:
        for f in files[g]:
            out = Path(args.hedef) / f["path"]
            if out.exists() and out.stat().st_size > 0:
                print("var:", out)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            print("indiriliyor:", out)
            try:
                ok = gdown.download(id=f["id"], output=str(out), quiet=False)
            except Exception as e:  # ör. Drive günlük indirme kotası dolu
                print(f"UYARI: indirilemedi ({type(e).__name__}): {str(e).strip().splitlines()[0]}")
                ok = False
            if not ok:
                out.unlink(missing_ok=True)
                failed.append(f["path"])
    if failed:
        print("\nİNDİRİLEMEYENLER:", *failed, sep="\n  ")
        if any("MOT-val" in p for p in failed):
            print("VisDrone val yok: dönüştürme train'den sabit 6 diziyi doğrulama için ayırır (convert.holdout_val).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
