"""VisDrone2019-MOT okuma yardımcıları (tespit ve takip ortak kullanır).

Zip içi yapı:
    VisDrone2019-MOT-<split>/sequences/<dizi>/0000001.jpg ...
    VisDrone2019-MOT-<split>/annotations/<dizi>.txt

Annotation satırı (virgülle ayrılmış 10 alan):
    frame, target_id, left, top, width, height, score, category, truncation, occlusion
    score: 0 ise kutu değerlendirmede yok sayılır. category 0 = yok sayılan bölge, 11 = diğer.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

SPLIT_ZIP_KEY = {"train": "train_zip", "val": "val_zip", "test-dev": "test_dev_zip"}


@dataclass(frozen=True)
class Box:
    frame: int          # 1'den başlar (VisDrone kuralı)
    target_id: int
    left: float
    top: float
    width: float
    height: float
    score: int
    category: int
    truncation: int
    occlusion: int


def parse_line(line: str) -> Box | None:
    parts = [p for p in line.strip().split(",") if p != ""]
    if len(parts) < 8:
        return None
    vals = [int(float(p)) for p in parts[:10]] + [0] * (10 - len(parts[:10]))
    f, tid, l, t, w, h, s, c, tr, oc = vals
    return Box(f, tid, l, t, w, h, s, c, tr, oc)


def read_annotations(path: str | Path) -> list[Box]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            b = parse_line(line)
            if b is not None:
                out.append(b)
    return out


def class_maps(classes: list[dict]) -> tuple[dict[int, int], list[str], list[str]]:
    """configs/detection.yaml 'classes' listesinden:
    visdrone_id -> yolo_id, İngilizce adlar, Türkçe adlar."""
    vis2yolo = {c["visdrone_id"]: i for i, c in enumerate(classes)}
    return vis2yolo, [c["name"] for c in classes], [c["name_tr"] for c in classes]


def keep_box(b: Box, vis2yolo: dict[int, int], max_occlusion: int = 2, min_box_px: int = 2) -> bool:
    return (b.score != 0 and b.category in vis2yolo and b.occlusion <= max_occlusion
            and b.width >= min_box_px and b.height >= min_box_px)


def to_yolo_line(b: Box, yolo_cls: int, img_w: int, img_h: int) -> str:
    """Kutuyu görüntü sınırlarına kırpar, YOLO biçiminde (normalize merkez + boyut) yazar."""
    x1, y1 = max(0.0, b.left), max(0.0, b.top)
    x2, y2 = min(float(img_w), b.left + b.width), min(float(img_h), b.top + b.height)
    cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
    w, h = (x2 - x1) / img_w, (y2 - y1) / img_h
    return f"{yolo_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def find_split_dir(extract_dir: str | Path, split: str) -> Path:
    """Açılmış zip içinde '<...>-MOT-<split>' klasörünü bulur (sequences + annotations içeren)."""
    root = Path(extract_dir)
    for cand in sorted(root.rglob("sequences")):
        parent = cand.parent
        if cand.is_dir() and parent.name.lower().endswith(split.lower()):
            return parent
    raise FileNotFoundError(f"{root} altında '{split}' dizini (sequences/) bulunamadı. Zip açıldı mı?")


def ensure_extracted(paths_cfg: dict, split: str, extract_dir: str | Path) -> Path:
    """Zip'i yerel diske bir kez açar; açılmış klasörün yolunu döndürür.
    Açma tamamlanınca '.<split>.tamam' işareti yazılır. İşaret yoksa (ör. hücre yarıda
    durduruldu) yarım kalmış klasör silinip zip baştan açılır."""
    import shutil
    extract_dir = Path(extract_dir)
    marker = extract_dir / f".{split}.tamam"
    if marker.exists():
        return find_split_dir(extract_dir, split)
    zpath = Path(paths_cfg["datasets"]["visdrone_mot"][SPLIT_ZIP_KEY[split]])
    if not zpath.exists():
        raise FileNotFoundError(f"VisDrone {split} zip'i yok: {zpath}")
    try:
        partial = find_split_dir(extract_dir, split)
        print(f"Yarım kalmış açma bulundu, siliniyor: {partial}")
        shutil.rmtree(partial)
    except FileNotFoundError:
        pass
    print(f"Açılıyor: {zpath} -> {extract_dir}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(extract_dir)
    split_dir = find_split_dir(extract_dir, split)
    marker.write_text("ok\n", encoding="utf-8")
    return split_dir


def list_sequences(split_dir: Path) -> list[str]:
    return sorted(p.name for p in (split_dir / "sequences").iterdir() if p.is_dir())


def frame_path(split_dir: Path, seq: str, frame: int) -> Path:
    return split_dir / "sequences" / seq / f"{frame:07d}.jpg"
