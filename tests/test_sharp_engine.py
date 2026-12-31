"""Checks the adapter against the real upstream code, with a stand-in for the network.

These tests need torch and fail when an upstream update changes something the adapter uses.
"""

from __future__ import annotations

import sys
import threading
import time
import types

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from sharp.cli import predict as upstream_cli  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, load_ply  # noqa: E402
from sharp_desktop.engines import sharp as adapter  # noqa: E402
from sharp_desktop.engines.base import EngineOutOfMemoryError, StereoView  # noqa: E402


def fake_network(images, disparity_factor):
    """Return four Gaussians per image whose values depend on the input."""
    count = images.shape[0]
    values = torch.nn.functional.adaptive_avg_pool2d(images, 2).mean(1).reshape(count, 4)
    quaternions = torch.zeros(count, 4, 4)
    quaternions[..., 0] = 1
    depth = 1 + values + disparity_factor[:, None]
    return Gaussians3D(
        mean_vectors=torch.stack([values - 0.5, 0.5 - values, depth], -1),
        singular_values=torch.stack([values * 0.1 + 0.01] * 3, -1),
        quaternions=quaternions,
        colors=torch.stack([values * 0.8 + 0.1] * 3, -1),
        opacities=torch.tensor([[0.1, 0.4, 0.6, 0.9]]).repeat(count, 1),
    )


@pytest.fixture
def engine():
    engine = adapter.SharpEngine()
    engine._loaded = (fake_network, torch.device("cpu"))
    return engine


@pytest.fixture
def frames():
    return list(np.random.default_rng(0).integers(0, 255, (3, 30, 40, 3), np.uint8))


def test_matches_upstream_prediction(engine, frames):
    expected = upstream_cli.predict_image(fake_network, frames[1], 50.0, torch.device("cpu"))

    scene = engine.reconstruct(frames, focal_px=50.0)[1]

    for ours, theirs in zip(scene.gaussians, expected, strict=True):
        torch.testing.assert_close(ours, theirs)


def test_uses_the_same_weights_as_upstream():
    assert adapter.MODEL_URL == upstream_cli.DEFAULT_MODEL_URL


def test_saves_a_ply_that_upstream_can_read(engine, frames, tmp_path):
    engine.reconstruct(frames[:1])[0].save_ply(tmp_path / "scene.ply")

    gaussians, metadata = load_ply(tmp_path / "scene.ply")

    assert gaussians.mean_vectors.flatten(0, -2).shape == (4, 3)
    assert metadata.resolution_px == (40, 30)


def test_reads_orientation_and_focal_length_of_converted_images(engine, tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    exif.get_ifd(0x8769)[0xA405] = 50
    image = Image.new("RGB", (40, 30), (200, 40, 40)).convert("P")
    image.save(tmp_path / "palette.png", exif=exif)
    Image.new("RGB", (40, 30)).save(tmp_path / "plain.png", exif=exif)

    photo = engine.read_photo(tmp_path / "palette.png")

    assert photo.pixels.shape == (40, 30, 3)
    assert photo.pixels[0, 0] == pytest.approx((200, 40, 40), abs=30)
    assert photo.focal_px == engine.read_photo(tmp_path / "plain.png").focal_px


def test_focal_length_of_manual_lenses_falls_back(engine, tmp_path):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x920A] = 0
    Image.new("RGB", (40, 30)).save(tmp_path / "manual.jpg", exif=exif)
    Image.new("RGB", (40, 30)).save(tmp_path / "none.jpg")

    focal_px = engine.read_photo(tmp_path / "manual.jpg").focal_px

    assert focal_px == engine.read_photo(tmp_path / "none.jpg").focal_px > 0


def test_runs_one_prediction_at_a_time(frames):
    running = []

    def network(images, disparity_factor):
        running.append(1)
        overlaps.append(len(running) > 1)
        time.sleep(0.05)
        running.pop()
        return fake_network(images, disparity_factor)

    overlaps = []
    engine = adapter.SharpEngine()
    engine._loaded = (network, torch.device("cpu"))
    threads = [threading.Thread(target=engine.reconstruct, args=(frames,)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert overlaps == [False, False, False]


def test_running_out_of_memory_while_saving_is_translated(engine, frames, tmp_path, monkeypatch):
    def exhausted(*args):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(adapter, "save_ply", exhausted)

    with pytest.raises(EngineOutOfMemoryError):
        engine.reconstruct(frames[:1])[0].save_ply(tmp_path / "scene.ply")


def test_translates_memory_errors(frames):
    def exhausted(images, disparity_factor):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    engine = adapter.SharpEngine()
    engine._loaded = (exhausted, torch.device("cpu"))

    with pytest.raises(EngineOutOfMemoryError):
        engine.reconstruct(frames)


def test_stereo_renders_left_and_right_eye(engine, frames, monkeypatch):
    class Renderer:
        def __init__(self, color_space):
            assert color_space == "linearRGB"

        def __call__(self, gaussians, extrinsics, intrinsics, image_width, image_height):
            assert gaussians.opacities.min() > 0.5
            shade = 0.5 + extrinsics[0, 0, 3]
            return types.SimpleNamespace(
                color=torch.full((1, 3, image_height, image_width), float(shade))
            )

    module = types.ModuleType("sharp.utils.gsplat")
    module.GSplatRenderer = Renderer
    monkeypatch.setitem(sys.modules, "sharp.utils.gsplat", module)
    monkeypatch.setattr("sharp.utils.gsplat", module, raising=False)
    view = StereoView(eye_offset=0.1, opacity_threshold=0.5, eye_width=8, eye_height=4)

    image = engine.stereo_renderer(view)(engine.reconstruct(frames[:1])[0])

    assert image.shape == (4, 16, 3)
    assert (image[0, 0, 0], image[0, 15, 0]) == (int(0.6 * 255), int(0.4 * 255))
