"""Bir kanıt klasörünün bütün örneklerine bir modülü ekler; yarıda kalırsa kaldığı yerden sürer (S3, S4, S5).

    # S3: videolara olay eklenir, görüntüler aynen kopyalanır
    python -m src.evidence.batch --reference <kanit>/S2 --out <kanit>/S3 --media <Videos/Test> \
        --video-cmd "python -m src.events.predict --video {media} --model '<classifier.joblib>' --merge {in} --out {out}"

    # S4'te görüntüler de işlenir: --image-cmd "python -m src.detection.infer ... {media} ... {in} ... {out}"

{media} örneğin görüntü/video dosyası, {in} bir önceki sürümün kanıt dosyası, {out} yazılacak dosyadır. Komut verilmeyen
tür (görüntü veya video) olduğu gibi kopyalanır. S5 gibi girdisi başka sürüm olan adımlarda --input ile o klasör verilir.
Her çıktı şemaya, kimliğe ve S2'nin betimleme özetine göre denetlenir; geçmeyen dosya klasöre girmez.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from src.evidence.export_records import MANIFEST, caption_sha
from src.evidence.schema import validate_evidence

RUN = "_adim.json"


def index_media(roots) -> dict[str, list[Path]]:
    """Dosya adı -> yollar. ERA'da bazı adların uzantısından önce boşluk var; adlar boşluksuz eşleştirilir."""
    index = {}
    for root in roots:
        for path in sorted(Path(root).rglob("*")):
            if path.is_file():
                index.setdefault(path.name.replace(" ", ""), []).append(path)
    return index


def find_media(index, sid: str) -> Path:
    found = index.get(Path(sid).name.replace(" ", ""), [])
    if len(found) != 1:  # ERA'nın Train ve Test klasörlerinde aynı adlı farklı videolar var
        raise ValueError(f"{sid}: {'medya bulunamadı' if not found else 'aynı adlı birden çok dosya: ' + ', '.join(map(str, found))}")
    return found[0]


def problem(path: Path, sid: str, sha: str) -> str | None:
    try:
        evidence = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return f"okunamadı ({type(e).__name__})"
    errors = validate_evidence(evidence)
    if errors:
        return str(errors[0])
    if evidence["source"]["id"] != sid:
        return f"kimlik '{evidence['source']['id']}'"
    if "caption" not in evidence or caption_sha(evidence) != sha:
        return "betimleme S2 ile aynı değil"
    return None


def run(reference: Path, out: Path, media=(), video_cmd=None, image_cmd=None, source: Path | None = None,
        execute=subprocess.run):
    source = source or reference
    samples = json.loads((reference / MANIFEST).read_text(encoding="utf-8"))["samples"]
    settings = {"reference": str(reference), "input": str(source), "video_cmd": video_cmd, "image_cmd": image_cmd}
    out.mkdir(parents=True, exist_ok=True)
    if (out / RUN).exists():
        if json.loads((out / RUN).read_text(encoding="utf-8")) != settings:
            raise ValueError(f"{out} başka bir komutla başlatılmış; ayar değiştiyse yeni klasör seçin")
    elif any(out.iterdir()):
        raise FileExistsError(f"{out} boş değil ve bu betikle üretilmemiş")
    else:
        (out / RUN).write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

    index = index_media(media)
    counts, failed = {"var": 0, "kopya": 0, "işlendi": 0}, {}
    for sid, info in samples.items():
        target, sha = out / info["file"], info["caption_sha256"]
        if target.exists() and problem(target, sid, sha) is None:
            counts["var"] += 1
            continue
        before = source / info["file"]
        error = problem(before, sid, sha)
        if error:
            failed[sid] = f"girdi: {error}"
            continue
        kind = json.loads(before.read_text(encoding="utf-8"))["source"]["media_type"]
        template = video_cmd if kind == "video" else image_cmd
        part = target.with_name(target.name + ".part")  # yarım dosya bitmiş sayılmasın
        part.unlink(missing_ok=True)
        if template is None:
            shutil.copyfile(before, part)
        else:
            try:
                values = {"{media}": str(find_media(index, sid)), "{in}": str(before), "{out}": str(part)}
            except ValueError as e:
                failed[sid] = str(e)
                continue
            command = [values.get(token, token) for token in shlex.split(template)]
            print(f"{sid} ...", flush=True)
            code = execute(command).returncode
            if code:
                failed[sid] = f"komut {code} koduyla bitti"
                continue
        error = problem(part, sid, sha)
        if error:
            failed[sid] = f"çıktı: {error}"
            part.unlink(missing_ok=True)
            continue
        part.replace(target)
        counts["kopya" if template is None else "işlendi"] += 1
    return counts, failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True, help="S2 klasörü (örnek listesi ve betimleme özetleri)")
    ap.add_argument("--input", type=Path, help="girdi kanıt klasörü; yoksa S2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--media", type=Path, nargs="*", default=[], help="görüntü/video klasörleri; aynı ad iki kez geçmemeli")
    ap.add_argument("--video-cmd")
    ap.add_argument("--image-cmd")
    a = ap.parse_args(argv)
    counts, failed = run(a.reference, a.out, a.media, a.video_cmd, a.image_cmd, a.input)
    print(", ".join(f"{k}: {v}" for k, v in counts.items()), f"| hata: {len(failed)}")
    for sid, error in failed.items():
        print(f"  {sid}: {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
