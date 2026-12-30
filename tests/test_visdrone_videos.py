import shutil

import cv2
import numpy as np
import pytest

from src.data.visdrone_videos import contact_sheet, convert, describe, frame_files


def make_frames(folder, n=6, width=64, height=37):
    folder.mkdir(parents=True)
    for i in range(1, n + 1):
        cv2.imwrite(str(folder / f"{i:07d}.jpg"), np.full((height, width, 3), 20 * i, np.uint8))
    return folder


def test_missing_frame_stops(tmp_path):
    folder = make_frames(tmp_path / "dizi")
    assert len(frame_files(folder)) == 6
    (folder / "0000003.jpg").unlink()
    with pytest.raises(ValueError):
        frame_files(folder)


def test_describe_counts_each_object_once(tmp_path):
    make_frames(tmp_path / "sequences" / "s", n=3)
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "s.txt").write_text(
        "1,1,1,1,9,10,1,4,0,0\n2,1,2,1,9,10,1,4,0,0\n1,2,5,5,8,20,1,1,0,0\n1,-1,0,0,9,9,0,0,0,0\n", encoding="utf-8")
    row = describe(tmp_path, "s", {1: 0, 4: 1}, ["yaya", "otomobil"], 30)
    assert row["unique_objects"] == {"yaya": 1, "otomobil": 1}
    assert row["frames"] == 3 and row["seconds"] == 0.1 and row["objects_per_frame"] == 1.0
    contact_sheet(frame_files(tmp_path / "sequences" / "s"), tmp_path / "s.jpg")
    assert (tmp_path / "s.jpg").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg yok")
def test_convert_keeps_every_frame(tmp_path):
    got = convert(make_frames(tmp_path / "dizi"), tmp_path / "v.mp4", 30)
    assert got["frames"] == 6 and got["fps"] == 30
    assert (got["width"], got["height"], got["source_height"]) == (64, 38, 37)
    assert not list(tmp_path.glob("*.partial.mp4"))
