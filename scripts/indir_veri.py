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
    for g in args.gruplar:
        for f in files[g]:
            out = Path(args.hedef) / f["path"]
            if out.exists() and out.stat().st_size > 0:
                print("var:", out)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            print("indiriliyor:", out)
            if not gdown.download(id=f["id"], output=str(out), quiet=False):
                print("HATA: indirilemedi", f)
                return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
