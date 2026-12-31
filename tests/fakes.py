"""Stand-ins for the model and the Codex CLI, so tests need neither torch nor a GPU."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from sharp_desktop.engines import (
    EngineInfo,
    EngineOutOfMemoryError,
    EngineUnavailableError,
    Photo,
    StereoView,
)
from sharp_desktop.images import to_rgb8


@dataclass
class FakeScene:
    size: tuple[int, int]
    color: int

    def save_ply(self, path: Path) -> None:
        path.write_bytes(b"ply\n%d" % self.color)


@dataclass
class FakeEngine:
    supports_stereo: bool = True
    has_renderer: bool = True
    max_batch: int = 8
    render_failures: list[int] = field(default_factory=list)
    batches: list[int] = field(default_factory=list)
    options: list[tuple[float | None, bool]] = field(default_factory=list)
    views: list[StereoView] = field(default_factory=list)
    before_batch: Callable[[int], None] = lambda number: None
    released: int = 0
    loaded: bool = False

    def info(self) -> EngineInfo:
        return EngineInfo("fake", self.loaded, self.supports_stereo)

    def load(self) -> None:
        self.loaded = True

    def read_photo(self, path: Path) -> Photo:
        with Image.open(path) as image:
            return Photo(np.asarray(to_rgb8(image)), 50.0)

    def reconstruct(self, frames, *, focal_px=None, fast=False) -> list[FakeScene]:
        self.batches.append(len(frames))
        self.options.append((focal_px, fast))
        self.before_batch(len(self.batches))
        if len(frames) > self.max_batch:
            raise EngineOutOfMemoryError("CUDA out of memory")
        return [FakeScene((f.shape[1], f.shape[0]), int(f.mean())) for f in frames]

    def stereo_renderer(self, view: StereoView):
        if not self.has_renderer:
            raise EngineUnavailableError("gsplat is missing")
        self.views.append(view)
        calls = 0

        def render(scene: FakeScene) -> np.ndarray:
            nonlocal calls
            calls += 1
            if calls in self.render_failures:
                raise EngineOutOfMemoryError("CUDA out of memory")
            return np.full((36, 2 * 64, 3), scene.color, np.uint8)

        return render

    def release_memory(self) -> None:
        self.released += 1


FAKE_CODEX = """
import json, os, sys, time, uuid
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
if args == ["--version"]:
    print("codex-cli 0.0.0-fake")
elif args == ["login", "status"]:
    sys.exit(0 if os.environ.get("FAKE_LOGIN", "yes") == "yes" else "Not logged in")
else:
    def event(**fields):
        print(json.dumps(fields), flush=True)

    assert "Use $imagegen" in sys.stdin.read()
    thread = uuid.uuid4().hex
    event(type="thread.started", thread_id=thread)
    Path("pid.txt").write_text(str(os.getpid()), encoding="utf-8")
    if os.environ.get("FAKE_ERROR"):
        event(type="turn.failed", error={"message": os.environ["FAKE_ERROR"]})
        sys.exit(1)
    folder = Path(os.environ["CODEX_HOME"]) / "generated_images" / thread
    folder.mkdir(parents=True)
    for index in range(int(os.environ.get("FAKE_IMAGES", "1"))):
        Image.new("RGB", (32, 24), (index * 40, 0, 0)).save(folder / f"{index}.tmp", "PNG")
        (folder / f"{index}.tmp").rename(folder / f"{index}.png")
    time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
    event(type="turn.completed")
"""


def install_fake_codex(folder: Path, python: str, windows: bool) -> Path:
    """Write an executable that behaves like the Codex CLI."""
    script = folder / "fake_codex.py"
    script.write_text(FAKE_CODEX, encoding="utf-8")
    if windows:
        launcher = folder / "codex.cmd"
        launcher.write_text(f'@"{python}" "{script}" %*\n', encoding="utf-8")
    else:
        launcher = folder / "codex"
        launcher.write_text(f'#!/bin/sh\nexec "{python}" "{script}" "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
    return launcher
