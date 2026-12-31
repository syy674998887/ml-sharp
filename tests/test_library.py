from __future__ import annotations

import os

import numpy as np
import pytest

from sharp_desktop.library import Library, LibraryError, safe_stem


@pytest.fixture
def library(output):
    return Library(output)


def add_ply(library, name, modified=None):
    path = library.root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"ply")
    library.add_thumbnail(path, np.zeros((30, 40, 3), np.uint8))
    if modified is not None:
        os.utime(path, (modified, modified))
    return path


@pytest.mark.parametrize(
    ("filename", "stem"),
    [
        ("holiday photo.png", "holiday_photo"),
        ("C:\\Users\\me\\a.png", "a"),
        ("../../etc/passwd", "passwd"),
        ("我的 照片?.png", "我的_照片"),
        ("con.png", "_con"),
        ("...", "image"),
        ("", "image"),
        ("x" * 300 + ".png", "x" * 120),
    ],
)
def test_safe_stem(filename, stem):
    assert safe_stem(filename, "image") == stem


def test_lists_newest_first_with_a_limit(library):
    add_ply(library, "old.ply", modified=1000)
    add_ply(library, "new.ply", modified=2000)

    assert [item["name"] for item in library.list_items(10)] == ["new.ply", "old.ply"]
    assert [item["name"] for item in library.list_items(1)] == ["new.ply"]


def test_groups_sequences_in_natural_order(library):
    for number in (10, 9, 1):
        add_ply(library, f"001_clip_plys/f{number}.ply")
    library.write_sequence_fps(library.root / "001_clip_plys", 24)

    (item,) = library.list_items(10)

    assert [url.rsplit("/")[-1] for url in item["ply_files"]] == ["f1.ply", "f9.ply", "f10.ply"]
    assert (item["type"], item["fps"], item["frame_count"]) == ("video", 24, 3)


@pytest.mark.parametrize("metadata", [None, "", "[]", '{"fps": "x"}', '{"fps": -1}'])
def test_unreadable_sequence_speed_falls_back(library, metadata):
    folder = add_ply(library, "001_clip_plys/f1.ply").parent
    if metadata is not None:
        (folder / "sequence.json").write_text(metadata, encoding="utf-8")

    assert library.list_items(10)[0]["fps"] == 30.0


def test_numbered_folders_never_collide(library):
    add_ply(library, "007_clip_plys/f1.ply")
    (library.root / "²_x.ply").write_bytes(b"")

    names = [library.create_numbered_folder("clip", "_plys")[1].name for _ in range(2)]

    assert names == ["008_clip_plys", "009_clip_plys"]


def test_delete_removes_sidecar_files(library):
    add_ply(library, "a.ply")
    folder = add_ply(library, "001_clip_plys/f1.ply").parent
    movie = library.root / "002_clip_SBS.mp4"
    movie.write_bytes(b"mp4")
    frames = library.root / "002_clip_frames"
    frames.mkdir()

    library.delete("ply", "a.ply")
    library.delete("video", folder.name)
    library.delete("movie", movie.name)

    assert [path.name for path in library.root.rglob("*")] == ["thumbnails"]


@pytest.mark.parametrize(
    ("kind", "filename"),
    [
        ("ply", "../secret.ply"),
        ("ply", "missing.ply"),
        ("ply", "a\0.ply"),
        ("video", "."),
        ("video", "a.ply"),
        ("movie", "a.ply"),
        ("folder", "a.ply"),
    ],
)
def test_delete_refuses_everything_else(library, kind, filename):
    secret = library.root.parent / "secret.ply"
    secret.write_bytes(b"ply")
    add_ply(library, "a.ply")

    with pytest.raises(LibraryError):
        library.delete(kind, filename)

    assert secret.exists()
    assert (library.root / "a.ply").exists()


@pytest.mark.parametrize("filename", ["../secret.txt", "..\\secret.txt", "a\0", ""])
def test_files_outside_the_library_are_not_found(library, filename):
    (library.root.parent / "secret.txt").write_text("secret", encoding="utf-8")

    assert library.find_file(filename) is None
