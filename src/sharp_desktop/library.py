"""The folder of generated files and what the Library shows of it."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import threading
from collections.abc import Collection
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .images import save_thumbnail

LOGGER = logging.getLogger(__name__)

SEQUENCE_SUFFIX = "_plys"
FRAMES_SUFFIX = "_frames"
MOVIE_SUFFIX = "_SBS.mp4"
SEQUENCE_METADATA_FILENAME = "sequence.json"
DEFAULT_FPS = 30.0

WINDOWS_RESERVED_STEMS = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


class LibraryError(ValueError):
    """The requested file cannot be used that way; the message is for the user."""


def safe_stem(filename: str, fallback: str) -> str:
    """Turn an uploaded filename into a stem that is valid on every platform."""
    leaf_name = re.split(r"[/\\]", filename or "")[-1]
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(leaf_name).stem)
    stem = re.sub(r"\s+", "_", stem).strip(" ._")
    stem = stem[:120].rstrip(" .") or fallback
    if stem.split(".", 1)[0].upper() in WINDOWS_RESERVED_STEMS:
        stem = f"_{stem}"
    return stem


def delete_quietly(path: Path) -> None:
    """Delete a temporary file, leaving it behind if that is not possible.

    Windows refuses while the file is open, for example in a virus scanner. That must
    not hide the result or the error of the work the file was for.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        LOGGER.warning("Unable to delete %s: %s", path, exc)


def natural_sort_key(path: Path) -> tuple:
    """Sort key that orders numbers inside names by value."""
    return tuple(
        (0, int(part)) if part.isdecimal() else (1, part.casefold())
        for part in re.split(r"(\d+)", path.name)
        if part
    )


def resolve_inside(root: Path, relative: str | Path) -> Path | None:
    """Resolve a path from a request, or return None if it leaves root."""
    try:
        path = (root / relative).resolve()
    except (OSError, ValueError):
        return None
    return path if path.is_relative_to(root.resolve()) else None


class Library:
    """Reads, names and deletes generated files below one output folder."""

    def __init__(self, root: Path) -> None:
        """Open the library, creating its folders if needed."""
        self.root = root
        self.thumbnails = root / "thumbnails"
        self._numbering_lock = threading.Lock()
        self.thumbnails.mkdir(parents=True, exist_ok=True)

    # Finding and naming files

    def find_file(self, filename: str, suffix: str = "") -> Path | None:
        """Return an existing file by its library name, or None."""
        path = resolve_inside(self.root, filename)
        if path is None or not path.is_file() or not path.name.lower().endswith(suffix):
            return None
        return path

    def find_thumbnail(self, filename: str) -> Path | None:
        """Return an existing thumbnail by its library name, or None."""
        path = resolve_inside(self.thumbnails, filename)
        return path if path is not None and path.is_file() else None

    def name_of(self, path: Path) -> str:
        """Return the library name of a path: relative to the root, with slashes."""
        return path.relative_to(self.root).as_posix()

    def create_numbered_folder(self, stem: str, suffix: str) -> tuple[str, Path]:
        """Create `<number>_<stem><suffix>` with the next free number."""
        with self._numbering_lock:
            number = self._highest_number() + 1
            while True:
                prefix = f"{number:03d}"
                folder = self.root / f"{prefix}_{stem}{suffix}"
                try:
                    folder.mkdir()
                    return prefix, folder
                except FileExistsError:
                    number += 1

    def _highest_number(self) -> int:
        prefixes = (item.name.partition("_") for item in self.root.iterdir())
        numbers = (int(head) for head, sep, _ in prefixes if sep and head.isdecimal())
        return max(numbers, default=0)

    # Sidecar files

    def add_thumbnail(self, ply_path: Path, pixels: np.ndarray) -> str | None:
        """Save a thumbnail for a PLY file. A failure costs only the picture."""
        try:
            save_thumbnail(pixels, self._thumbnail_path(ply_path))
        except (OSError, ValueError):
            LOGGER.exception("Unable to save a thumbnail for %s", ply_path)
        return self._thumbnail_url(ply_path)

    def _thumbnail_path(self, ply_path: Path) -> Path:
        return self.thumbnails / ply_path.relative_to(self.root).with_suffix(".jpg")

    def _thumbnail_url(self, ply_path: Path) -> str | None:
        path = self._thumbnail_path(ply_path)
        if not path.exists():
            return None
        return f"/thumbnail/{quote(path.relative_to(self.thumbnails).as_posix())}"

    def write_sequence_fps(self, folder: Path, fps: float) -> None:
        """Remember the playback speed of a PLY sequence."""
        metadata = json.dumps({"fps": fps, "format_version": 1}, indent=2)
        (folder / SEQUENCE_METADATA_FILENAME).write_text(metadata, encoding="utf-8")

    def _read_sequence_fps(self, folder: Path) -> float:
        try:
            metadata = json.loads((folder / SEQUENCE_METADATA_FILENAME).read_text(encoding="utf-8"))
            fps = float(metadata["fps"])
        except (OSError, KeyError, TypeError, ValueError):
            return DEFAULT_FPS  # Sequences from older versions have no metadata.
        return fps if math.isfinite(fps) and fps > 0 else DEFAULT_FPS

    # Listing

    def list_items(self, limit: int, hidden: Collection[str] = ()) -> list[dict]:
        """Describe the newest results, leaving out paths that jobs still write to."""
        items = []
        ply_files = [
            path
            for path in self.root.rglob("*.ply")
            if not path.is_relative_to(self.thumbnails)
            and not _is_covered(self.name_of(path), hidden)
        ]

        sequences: dict[Path, list[Path]] = {}
        for path in ply_files:
            if path.parent.name.endswith(SEQUENCE_SUFFIX) and path.parent != self.root:
                sequences.setdefault(path.parent, []).append(path)
            else:
                items.append(_describe(self._ply_item, path))
        for folder, frames in sequences.items():
            items.append(_describe(self._sequence_item, folder, frames))
        for path in self.root.glob("*.mp4"):
            if not _is_covered(self.name_of(path), hidden):
                items.append(_describe(self._movie_item, path))

        found = [item for item in items if item is not None]
        found.sort(key=lambda item: item["modified"], reverse=True)
        return found[:limit]

    def ply_links(self, ply_path: Path) -> dict:
        """Return the URLs that open and download a PLY file."""
        name = quote(self.name_of(ply_path))
        return {
            "view_url": f"/ply/{name}",
            "download_url": f"/download/{name}",
            "thumbnail_url": self._thumbnail_url(ply_path),
        }

    def _common_fields(self, kind: str, path: Path) -> dict:
        parent = self.name_of(path.parent)
        return {
            "type": kind,
            "filename": self.name_of(path),
            "name": path.name,
            "folder": "" if parent == "." else parent,
        }

    def _ply_item(self, path: Path) -> dict:
        stat = path.stat()
        return {
            **self._common_fields("ply", path),
            "size_bytes": stat.st_size,
            "modified": stat.st_mtime,
            **self.ply_links(path),
        }

    def _sequence_item(self, folder: Path, frames: list[Path]) -> dict:
        frames = sorted(frames, key=natural_sort_key)
        stats = [frame.stat() for frame in frames]
        thumbnails = (self._thumbnail_url(frame) for frame in frames)
        return {
            **self._common_fields("video", folder),
            "size_bytes": sum(stat.st_size for stat in stats),
            "modified": max(stat.st_mtime for stat in stats),
            "frame_count": len(frames),
            "fps": self._read_sequence_fps(folder),
            "base_url": "",
            "ply_files": [f"/ply/{quote(self.name_of(frame))}" for frame in frames],
            "thumbnail_url": next((url for url in thumbnails if url), None),
        }

    def _movie_item(self, path: Path) -> dict:
        stat = path.stat()
        frames = self._movie_frames_folder(path)
        frame_files = [file for file in frames.rglob("*") if file.is_file()] if frames else []
        return {
            **self._common_fields("movie", path),
            "size_bytes": stat.st_size + sum(file.stat().st_size for file in frame_files),
            "modified": stat.st_mtime,
            "download_url": f"/download/{quote(self.name_of(path))}",
            "frame_folder": self.name_of(frames) if frames else None,
        }

    def _movie_frames_folder(self, movie_path: Path) -> Path | None:
        if not movie_path.name.endswith(MOVIE_SUFFIX):
            return None
        stem = movie_path.name.removesuffix(MOVIE_SUFFIX)
        folder = movie_path.parent / f"{stem}{FRAMES_SUFFIX}"
        return folder if folder.is_dir() else None

    # Deleting

    def delete(self, kind: str, filename: str, in_use: Collection[str] = ()) -> list[str]:
        """Delete a result with its sidecar files and return the deleted names.

        Raises:
            LibraryError: The path is invalid, of another kind, or still being written.
        """
        path = resolve_inside(self.root, filename)
        if path is None:
            raise LibraryError("Invalid output path.")
        path = self.root / path.relative_to(self.root.resolve())
        name = self.name_of(path)
        if _is_covered(name, in_use) or any(_is_covered(busy, [name]) for busy in in_use):
            raise LibraryError("Stop the active job before deleting this output.")

        if kind == "ply":
            if path.suffix.lower() != ".ply" or not path.is_file():
                raise LibraryError("The selected Library result is not a PLY file.")
            targets = [path, self._thumbnail_path(path)]
        elif kind == "video":
            if not path.is_dir() or not path.name.endswith(SEQUENCE_SUFFIX):
                raise LibraryError("The selected Library result is not a PLY Sequence.")
            targets = [path, self.thumbnails / name]
        elif kind == "movie":
            if path.suffix.lower() != ".mp4" or not path.is_file():
                raise LibraryError("The selected Library result is not an SBS Movie.")
            targets = [path, self._movie_frames_folder(path)]
        else:
            raise LibraryError("Unsupported output type.")

        return [self.name_of(target) for target in targets if target and self._remove(target)]

    def _remove(self, path: Path) -> bool:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
        else:
            return False
        self._remove_empty_parents(path)
        return True

    def _remove_empty_parents(self, path: Path) -> None:
        for parent in path.parents:
            if parent in (self.root, self.thumbnails):
                return
            try:
                parent.rmdir()
            except OSError:
                return


def _is_covered(name: str, folders: Collection[str]) -> bool:
    """Return whether a name is one of the given paths or lies below one of them."""
    return any(name == folder or name.startswith(f"{folder}/") for folder in folders)


def _describe(describe, *args) -> dict | None:
    """Skip a result that vanished or became unreadable while it was being listed."""
    try:
        return describe(*args)
    except OSError:
        LOGGER.exception("Unable to inspect Library output %s", args[0])
        return None
