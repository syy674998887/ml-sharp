from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from sharp_desktop.images import to_rgb8, to_rgb_array


def test_palette_images_keep_their_colors():
    image = Image.new("RGB", (4, 4), (200, 40, 40)).convert("P", palette=Image.Palette.ADAPTIVE)

    assert to_rgb8(image).getpixel((0, 0)) == pytest.approx((200, 40, 40), abs=2)


def test_16_bit_images_keep_their_brightness():
    image = Image.fromarray(np.full((4, 4), 128 << 8, np.uint16))

    assert to_rgb8(image).getpixel((0, 0)) == (128, 128, 128)


@pytest.mark.parametrize(("mode", "color"), [("LA", (90, 255)), ("L", 90), ("RGBA", (90,) * 4)])
def test_gray_and_transparent_images(mode, color):
    assert to_rgb8(Image.new(mode, (4, 4), color)).getpixel((0, 0)) == (90, 90, 90)


def test_float_images_are_refused():
    with pytest.raises(ValueError, match="32-bit float"):
        to_rgb8(Image.new("F", (4, 4)))


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 1), (4, 5, 2), (4, 5, 3), (4, 5, 4)])
def test_frames_become_rgb(shape):
    assert to_rgb_array(np.zeros(shape, np.uint8)).shape == (4, 5, 3)
