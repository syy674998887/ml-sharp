"""Keeps the architecture from docs/architecture.md true."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / "src"
ADAPTER = SOURCE / "sharp_desktop" / "engines" / "sharp.py"


def imported_packages(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.split(".")[0]


@pytest.mark.parametrize(
    "path",
    [path for path in (SOURCE / "sharp_desktop").rglob("*.py") if path != ADAPTER],
    ids=lambda path: path.relative_to(SOURCE).as_posix(),
)
def test_only_the_adapter_knows_the_model(path):
    assert not {"sharp", "torch"} & set(imported_packages(path))


def test_upstream_does_not_know_the_application():
    for path in (SOURCE / "sharp").rglob("*.py"):
        assert "sharp_desktop" not in imported_packages(path), path


def test_core_does_not_depend_on_flask():
    for path in (SOURCE / "sharp_desktop").rglob("*.py"):
        if path.parent.name != "web":
            assert "flask" not in imported_packages(path), path
