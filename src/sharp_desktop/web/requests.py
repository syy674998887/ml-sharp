"""Reading and checking what the page sends."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from flask import request
from werkzeug.datastructures import FileStorage

from sharp_desktop.library import delete_quietly

QUALITIES = {"fast": True, "balanced": False}


class RequestError(Exception):
    """A request the user can correct; the message is shown to them."""

    def __init__(self, message: str, status: int = 400, **details: Any) -> None:
        """Create an error with extra JSON fields in `details`."""
        super().__init__(message)
        self.status = status
        self.details = details


def uploaded_file(field: str, extensions: Collection[str]) -> FileStorage:
    """Return the uploaded file of a form field after checking its type."""
    file = request.files.get(field)
    if file is None or not file.filename:
        raise RequestError(f"No {field} selected.")
    check_extension(file, extensions)
    return file


def check_extension(file: FileStorage, extensions: Collection[str]) -> None:
    """Raise if a file has an extension that is not supported."""
    extension = extension_of(file)
    if extension not in extensions:
        raise RequestError(f"Unsupported file type: {extension}.")


def extension_of(file: FileStorage) -> str:
    """Return the lower-case extension of an upload."""
    return Path(file.filename or "").suffix.lower()


def save_upload(file: FileStorage) -> Path:
    """Save an upload to a temporary file that the caller has to delete."""
    with tempfile.NamedTemporaryFile(
        delete=False, prefix="sharp-upload-", suffix=extension_of(file)
    ) as target:
        path = Path(target.name)
        try:
            file.save(target)
        except BaseException:
            target.close()
            delete_quietly(path)
            raise
    return path


@contextmanager
def temporary_upload(file: FileStorage) -> Iterator[Path]:
    """Save an upload to a temporary file for the duration of a block."""
    path = save_upload(file)
    try:
        yield path
    finally:
        delete_quietly(path)


def json_text(name: str, default: str = "") -> str:
    """Return a text value from the JSON body."""
    data = request.get_json(silent=True)
    value = data.get(name, default) if isinstance(data, dict) else default
    return str(value).strip()


def parse_fast_mode(quality: str) -> bool:
    """Return whether a quality name means half precision."""
    if quality not in QUALITIES:
        raise RequestError("Unsupported quality mode.")
    return QUALITIES[quality]


def form_fast_mode() -> bool:
    """Return whether the form asks for half precision."""
    return parse_fast_mode(request.form.get("quality", "balanced"))


def form_flag(name: str, default: bool = True) -> bool:
    """Return a checkbox value."""
    value = request.form.get(name, str(default))
    return value.strip().lower() not in {"0", "false", "off", "no"}


def form_choice(name: str, choices: Collection[str], default: str, label: str) -> str:
    """Return a value that has to be one of a few names."""
    value = request.form.get(name, default).strip()
    if value not in choices:
        raise RequestError(f"Unsupported {label}: {value}.")
    return value


def form_int(name: str, default: int, minimum: int, maximum: int, label: str) -> int:
    """Return a whole number within a range."""
    try:
        value = int(request.form.get(name, default))
    except ValueError:
        raise RequestError(f"{label} must be a whole number.") from None
    if not minimum <= value <= maximum:
        raise RequestError(f"{label} must be between {minimum} and {maximum}.")
    return value


def form_float(name: str, default: float, minimum: float, maximum: float, label: str) -> float:
    """Return a finite number within a range."""
    try:
        value = float(request.form.get(name, default))
    except ValueError:
        raise RequestError(f"{label} must be a number.") from None
    if not (math.isfinite(value) and minimum <= value <= maximum):
        raise RequestError(f"{label} must be between {minimum} and {maximum}.")
    return value
