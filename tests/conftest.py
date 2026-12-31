from __future__ import annotations

import io
import os
import subprocess
import sys
import time

import imageio_ffmpeg
import pytest
from fakes import FakeEngine, install_fake_codex
from PIL import Image

from sharp_desktop.imagegen import service
from sharp_desktop.web import create_app


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def output(tmp_path):
    return tmp_path / "output"


@pytest.fixture
def client(engine, output):
    return create_app(engine, output).test_client()


@pytest.fixture
def codex(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    launcher = install_fake_codex(tmp_path, sys.executable, os.name == "nt")
    monkeypatch.setenv("SHARP_CODEX", str(launcher))
    monkeypatch.setattr(service, "POLL_SECONDS", 0.05)
    return monkeypatch


@pytest.fixture
def make_video(tmp_path):
    def make(frames=5, audio_seconds=0.0):
        path = tmp_path / f"source-{frames}-{audio_seconds}.mp4"
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi"]
        command += ["-i", f"testsrc=size=64x48:rate=10:duration={frames / 10}"]
        if audio_seconds:
            command += ["-f", "lavfi", "-i", f"sine=duration={audio_seconds}"]
        subprocess.run([*command, "-pix_fmt", "yuv420p", str(path)], check=True)
        return path

    return make


def image_upload(name="photo.png", mode="RGB", size=(40, 30), image_format="PNG", **options):
    data = io.BytesIO()
    Image.new(mode, size).save(data, image_format, **options)
    data.seek(0)
    return data, name


def wait_until(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = condition()
        if result:
            return result
        time.sleep(0.02)
    raise AssertionError("Timed out")
