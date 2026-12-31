"""What the application needs from a 3D reconstruction engine.

This is the only interface in the backend that is meant to have several
implementations. It speaks numpy and file paths, so code on this side of it never
needs torch, and an engine that lives in its own process can implement it too.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


class EngineUnavailableError(RuntimeError):
    """An optional dependency or the hardware for a feature is missing."""


class EngineOutOfMemoryError(RuntimeError):
    """The device ran out of memory; a smaller batch may still succeed."""


@dataclass(frozen=True)
class EngineInfo:
    """State of an engine as shown in the interface."""

    device: str
    model_loaded: bool
    cuda_available: bool


@dataclass(frozen=True)
class Photo:
    """An upright 8-bit RGB image with its focal length in pixels."""

    pixels: np.ndarray
    focal_px: float


@dataclass(frozen=True)
class StereoView:
    """Settings for rendering a scene as a side-by-side stereo image."""

    eye_offset: float = 0.015
    opacity_threshold: float = 0.0
    brightness: float = 1.0
    eye_width: int = 1920
    eye_height: int = 1080


class Scene(Protocol):
    """A reconstructed 3D scene."""

    def save_ply(self, path: Path) -> None:
        """Write the scene as a 3D Gaussian Splatting PLY file."""
        ...


# Turns a scene into one (height, 2 * width, 3) uint8 image, left eye first.
StereoRenderer = Callable[[Scene], np.ndarray]


class Engine(Protocol):
    """A model that turns photos or video frames into 3D scenes."""

    @property
    def supports_stereo(self) -> bool:
        """Whether this machine can render stereo images. Valid after `load`."""
        ...

    def info(self) -> EngineInfo:
        """Describe the engine without loading it."""
        ...

    def load(self) -> None:
        """Load the model. Safe to call repeatedly and from several threads."""
        ...

    def read_photo(self, path: Path) -> Photo:
        """Read an image file the way this engine expects it."""
        ...

    def reconstruct(
        self, frames: Sequence[np.ndarray], *, focal_px: float | None = None, fast: bool = False
    ) -> list[Scene]:
        """Reconstruct one scene per frame. All frames must have the same size.

        Args:
            frames: Images as (height, width, 3) uint8 arrays.
            focal_px: Focal length in pixels, or None when it is unknown.
            fast: Trade precision for speed where the device supports it.

        Raises:
            EngineOutOfMemoryError: The batch does not fit on the device.
        """
        ...

    def stereo_renderer(self, view: StereoView) -> StereoRenderer:
        """Prepare a renderer that can be reused for many scenes.

        Raises:
            EngineUnavailableError: Stereo rendering is not installed.
        """
        ...

    def release_memory(self) -> None:
        """Give cached device memory back after an out-of-memory error."""
        ...
