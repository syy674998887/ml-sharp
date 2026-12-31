"""Adapter for Apple's SHARP model.

This is the only module that may import `sharp`. When an upstream update renames or
changes something, the fix belongs here and nowhere else.
"""

from __future__ import annotations

import gc
import logging
import math
import tempfile
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sharp.models import PredictorParams, RGBGaussianPredictor, create_predictor
from sharp.utils import io as sharp_io
from sharp.utils.gaussians import Gaussians3D, save_ply, unproject_gaussians
from sharp_desktop.images import to_rgb8

from .base import (
    EngineInfo,
    EngineOutOfMemoryError,
    EngineUnavailableError,
    Photo,
    StereoRenderer,
    StereoView,
)

LOGGER = logging.getLogger(__name__)

MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
MODEL_INPUT_SIZE = 1536
MODES_UPSTREAM_READS_CORRECTLY = {"RGB", "RGBA", "L"}


@dataclass(frozen=True)
class SharpScene:
    """Gaussians predicted by SHARP, together with the camera that saw them."""

    gaussians: Gaussians3D
    focal_px: float
    image_size: tuple[int, int]  # width, height

    def save_ply(self, path: Path) -> None:
        """Write the scene as a 3D Gaussian Splatting PLY file."""
        width, height = self.image_size
        with _translated_memory_errors():
            save_ply(self.gaussians, self.focal_px, (height, width), path)

    def without_faint_gaussians(self, opacity_threshold: float) -> Gaussians3D:
        """Drop the nearly transparent Gaussians that show up as halos."""
        if opacity_threshold <= 0.0:
            return self.gaussians
        visible = self.gaussians.opacities[0] > opacity_threshold
        return Gaussians3D(*(values[:, visible] for values in self.gaussians))


class SharpEngine:
    """Runs SHARP in this process on the best available device."""

    def __init__(self) -> None:
        """Create the engine without loading the model."""
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._loaded: tuple[RGBGaussianPredictor, torch.device] | None = None

    @property
    def supports_stereo(self) -> bool:
        """Whether this machine can render stereo images. Valid after `load`."""
        return self._loaded is not None and self._loaded[1].type == "cuda"

    def info(self) -> EngineInfo:
        """Describe the engine without loading it."""
        loaded = self._loaded
        return EngineInfo(
            device=str(loaded[1] if loaded else _best_device()),
            model_loaded=loaded is not None,
            cuda_available=torch.cuda.is_available(),
        )

    def load(self) -> None:
        """Download the model on first use and move it to the device."""
        self._get_loaded()

    def _get_loaded(self) -> tuple[RGBGaussianPredictor, torch.device]:
        if self._loaded is None:
            with self._load_lock:
                if self._loaded is None:
                    self._loaded = _move_to_device(_load_predictor(), _best_device())
        return self._loaded

    def read_photo(self, path: Path) -> Photo:
        """Read an image file with upstream's orientation and focal length rules."""
        with Image.open(path) as image:
            if image.mode not in MODES_UPSTREAM_READS_CORRECTLY:
                return self._read_converted_photo(image)

        pixels, _, focal_px = sharp_io.load_rgb(path)
        if not math.isfinite(focal_px) or focal_px <= 0:
            # Manual lenses write a focal length of 0 or 0/0 into the EXIF data.
            focal_px = _default_focal_px(pixels)
        return Photo(pixels=pixels, focal_px=float(focal_px))

    def _read_converted_photo(self, image: Image.Image) -> Photo:
        """Hand upstream an RGB copy; it misreads palette, 16-bit, CMYK and LA images."""
        with tempfile.TemporaryDirectory(prefix="sharp-photo-") as folder:
            converted = Path(folder) / "photo.png"
            to_rgb8(image).save(converted, exif=image.getexif())
            return self.read_photo(converted)

    @torch.no_grad()
    def reconstruct(
        self, frames: Sequence[np.ndarray], *, focal_px: float | None = None, fast: bool = False
    ) -> list[SharpScene]:
        """Reconstruct one scene per frame in a single forward pass."""
        if not frames:
            return []
        predictor, device = self._get_loaded()
        if focal_px is None:
            focal_px = _default_focal_px(frames[0])

        height, width = frames[0].shape[:2]
        with self._inference_lock, _translated_memory_errors():
            batch = _predict_gaussians(predictor, device, np.stack(frames), focal_px, fast)

        return [
            SharpScene(
                gaussians=Gaussians3D(*(values[i : i + 1] for values in batch)),
                focal_px=focal_px,
                image_size=(width, height),
            )
            for i in range(len(frames))
        ]

    def stereo_renderer(self, view: StereoView) -> StereoRenderer:
        """Prepare a gsplat renderer with one camera per eye."""
        try:
            from sharp.utils import gsplat
        except (ImportError, OSError) as exc:
            raise EngineUnavailableError(
                "SBS Movie and SBS Preview require the optional gsplat dependency. "
                "Install it with `uv sync --python 3.10 --extra render`."
            ) from exc

        _, device = self._get_loaded()
        return _SharpStereoRenderer(gsplat.GSplatRenderer(color_space="linearRGB"), device, view)

    def release_memory(self) -> None:
        """Give cached device memory back after an out-of-memory error."""
        gc.collect()
        if self._loaded is None:
            return
        if self._loaded[1].type == "cuda":
            torch.cuda.empty_cache()
        elif self._loaded[1].type == "mps":
            torch.mps.empty_cache()


class _SharpStereoRenderer:
    """Renders a scene twice, once per eye, and puts the images side by side."""

    def __init__(self, renderer: torch.nn.Module, device: torch.device, view: StereoView) -> None:
        self._renderer = renderer
        self._device = device
        self._view = view
        # World-to-camera matrices: the left eye sits at -offset, so it adds +offset.
        self._eyes = [
            _translation(view.eye_offset, device),
            _translation(-view.eye_offset, device),
        ]

    def __call__(self, scene: SharpScene) -> np.ndarray:
        gaussians = scene.without_faint_gaussians(self._view.opacity_threshold)
        focal_px = scene.focal_px * (self._view.eye_width / scene.image_size[0])
        intrinsics = _intrinsics(
            focal_px, self._view.eye_width, self._view.eye_height, self._device
        )
        with _translated_memory_errors():
            return np.concatenate(
                [self._render_eye(gaussians, eye, intrinsics) for eye in self._eyes], axis=1
            )

    def _render_eye(
        self, gaussians: Gaussians3D, extrinsics: torch.Tensor, intrinsics: torch.Tensor
    ) -> np.ndarray:
        output = self._renderer(
            gaussians,
            extrinsics=extrinsics[None],
            intrinsics=intrinsics[None],
            image_width=self._view.eye_width,
            image_height=self._view.eye_height,
        )
        color = (output.color[0] * self._view.brightness).clamp(0, 1)
        return (color.permute(1, 2, 0) * 255).byte().cpu().numpy()


@contextmanager
def _translated_memory_errors() -> Iterator[None]:
    try:
        yield
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise EngineOutOfMemoryError(str(exc)) from exc
        raise


def _best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_predictor() -> RGBGaussianPredictor:
    LOGGER.info("Loading the SHARP model (downloaded from %s on first use)", MODEL_URL)
    state_dict = torch.hub.load_state_dict_from_url(MODEL_URL, progress=True, map_location="cpu")
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    return predictor.eval()


def _move_to_device(
    predictor: RGBGaussianPredictor, device: torch.device
) -> tuple[RGBGaussianPredictor, torch.device]:
    try:
        predictor.to(device)
    except RuntimeError as exc:
        LOGGER.warning("Unable to use %s, falling back to CPU: %s", device, exc)
        device = torch.device("cpu")
        predictor.to(device)
    LOGGER.info("SHARP model ready on %s", device)
    return predictor, device


def _predict_gaussians(
    predictor: RGBGaussianPredictor,
    device: torch.device,
    frames: np.ndarray,
    focal_px: float,
    fast: bool,
) -> Gaussians3D:
    """Run the network on a (batch, height, width, 3) array.

    Follows `sharp.cli.predict.predict_image`, which handles one image at full precision.
    """
    count, height, width = frames.shape[:3]
    images = torch.from_numpy(frames).float().to(device).permute(0, 3, 1, 2) / 255.0
    images = F.interpolate(
        images, size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), mode="bilinear", align_corners=True
    )
    disparity_factor = torch.full((count,), focal_px / width, device=device, dtype=torch.float32)

    use_half_precision = fast and device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_half_precision):
        gaussians_ndc = predictor(images, disparity_factor)

    intrinsics = _intrinsics(focal_px, width, height, device)
    intrinsics[0] *= MODEL_INPUT_SIZE / width
    intrinsics[1] *= MODEL_INPUT_SIZE / height
    return unproject_gaussians(
        gaussians_ndc,
        torch.eye(4, device=device),
        intrinsics,
        (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
    )


def _intrinsics(focal_px: float, width: int, height: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [
            [focal_px, 0, width / 2, 0],
            [0, focal_px, height / 2, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        device=device,
        dtype=torch.float32,
    )


def _translation(x: float, device: torch.device) -> torch.Tensor:
    extrinsics = torch.eye(4, device=device)
    extrinsics[0, 3] = x
    return extrinsics


def _default_focal_px(pixels: np.ndarray) -> float:
    """Assume a 30 mm lens on a full-frame camera, as upstream does."""
    height, width = pixels.shape[:2]
    return float(sharp_io.convert_focallength(width, height, 30.0))
