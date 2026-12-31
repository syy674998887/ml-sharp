"""Turning videos into PLY sequences and SBS movies."""

from __future__ import annotations

import logging
import math
import subprocess
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import imageio.v2 as iio
import imageio_ffmpeg
import numpy as np
from PIL import Image

from .engines import Engine, EngineOutOfMemoryError, Scene, StereoView
from .images import to_rgb_array
from .jobs import VideoJob
from .library import (
    DEFAULT_FPS,
    FRAMES_SUFFIX,
    MOVIE_SUFFIX,
    SEQUENCE_SUFFIX,
    Library,
    delete_quietly,
)

LOGGER = logging.getLogger(__name__)

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
PLY_SEQUENCE = "ply_seq"
SBS_MOVIE = "sbs_movie"
MAX_PLAUSIBLE_FPS = 240
FRAME_PATTERN = "frame_%05d.png"

NumberedFrame = tuple[int, np.ndarray]
SaveScene = Callable[[int, np.ndarray, Scene], None]


@dataclass(frozen=True)
class VideoRequest:
    """One uploaded video and how to convert it."""

    path: Path
    stem: str
    unique_id: str
    fast: bool = False
    batch_size: int = 1
    frame_step: int = 1
    view: StereoView = field(default_factory=StereoView)


# Reading


@contextmanager
def open_video(path: Path) -> Iterator:
    """Open a video for frame-by-frame reading."""
    reader = iio.get_reader(path)
    try:
        yield reader
    finally:
        reader.close()


def read_fps(path: Path) -> float:
    """Return a video's frame rate, or 30 when it is missing or implausible."""
    try:
        with open_video(path) as reader:
            fps = float(reader.get_meta_data().get("fps", DEFAULT_FPS))
    except Exception:  # imageio raises many unrelated types for broken files
        return DEFAULT_FPS
    return fps if math.isfinite(fps) and 0 < fps <= MAX_PLAUSIBLE_FPS else DEFAULT_FPS


def read_frame(path: Path, number: int) -> np.ndarray:
    """Return one frame. Raises IndexError when the video is shorter than that."""
    with open_video(path) as reader:
        return to_rgb_array(reader.get_data(number))


def _count_frames(path: Path) -> int:
    try:
        with open_video(path) as reader:
            return reader.count_frames()
    except Exception:  # Only the progress display depends on this number.
        LOGGER.warning("Unable to count the frames of %s", path)
        return 0


# Converting


def convert_to_ply_sequence(
    job: VideoJob, request: VideoRequest, engine: Engine, library: Library
) -> None:
    """Write one PLY file per frame into a numbered folder."""
    _, folder = library.create_numbered_folder(request.stem, SEQUENCE_SUFFIX)
    job.output_path = library.name_of(folder)
    library.write_sequence_fps(folder, job.fps)

    def save(index: int, frame: np.ndarray, scene: Scene) -> None:
        path = folder / f"{request.stem}_{request.unique_id}_f{index:06d}.ply"
        scene.save_ply(path)
        if not job.files:
            library.add_thumbnail(path, frame)
        job.files.append(library.name_of(path))

    _reconstruct_video(job, request, engine, save)

    if job.stop_requested:
        kept = f"{len(job.files)} generated {'frame' if len(job.files) == 1 else 'frames'}"
        job.finish("stopped", f"PLY Sequence stopped. Kept {kept} in Library.")
    else:
        job.finish("done")


def convert_to_sbs_movie(
    job: VideoJob, request: VideoRequest, engine: Engine, library: Library
) -> None:
    """Render every frame for both eyes and encode the result with the original audio."""
    render = engine.stereo_renderer(request.view)
    prefix, folder = library.create_numbered_folder(request.stem, FRAMES_SUFFIX)
    job.output_path = library.name_of(folder)
    audio = _extract_audio(request.path, folder / "audio.aac")

    def save(index: int, frame: np.ndarray, scene: Scene) -> None:
        Image.fromarray(render(scene)).save(folder / (FRAME_PATTERN % index))

    _reconstruct_video(job, request, engine, save)

    if job.processed_frames == 0:
        if job.stop_requested:
            job.finish("stopped", "SBS Movie stopped before any frames were generated.")
        else:
            job.finish("error", "No SBS Movie frames were generated.")
        return

    movie = library.root / f"{prefix}_{request.stem}{MOVIE_SUFFIX}"
    job.output_path = library.name_of(movie)
    fps = job.fps / request.frame_step
    if not _encode_movie(folder, job.processed_frames, fps, audio, movie):
        job.finish("error", "Unable to encode the SBS Movie.")
        return

    job.files.append(library.name_of(movie))
    if job.stop_requested:
        job.finish(
            "stopped",
            f"SBS Movie stopped. A partial result is available in Library: {movie.name}.",
        )
    else:
        job.finish("done")


CONVERTERS = {PLY_SEQUENCE: convert_to_ply_sequence, SBS_MOVIE: convert_to_sbs_movie}


def run_video_job(job: VideoJob, request: VideoRequest, engine: Engine, library: Library) -> None:
    """Convert a video in a worker thread; consumes the uploaded file."""
    try:
        CONVERTERS[job.mode](job, request, engine, library)
    except Exception as exc:
        LOGGER.exception("Video job %s failed", job.id)
        job.finish("error", str(exc) or type(exc).__name__)
    finally:
        delete_quietly(request.path)


def _reconstruct_video(
    job: VideoJob, request: VideoRequest, engine: Engine, save: SaveScene
) -> None:
    """Pass every selected frame through the engine until done or asked to stop."""
    job.total_frames = math.ceil(_count_frames(request.path) / request.frame_step)
    batch_size = request.batch_size

    with open_video(request.path) as reader:
        frames = enumerate(islice(iter(reader), 0, None, request.frame_step))
        while not job.stop_requested:
            batch = [(index, to_rgb_array(frame)) for index, frame in islice(frames, batch_size)]
            if not batch:
                return
            fitted = _process_batch(job, batch, engine, request.fast, save)
            if not fitted:
                batch_size = 1


def _process_batch(
    job: VideoJob, batch: list[NumberedFrame], engine: Engine, fast: bool, save: SaveScene
) -> bool:
    """Process a batch, going on frame by frame if it does not fit into memory.

    Returns:
        Whether the batch fitted.
    """
    pending = deque(batch)

    def process(frames: list[NumberedFrame]) -> None:
        scenes = engine.reconstruct([frame for _, frame in frames], fast=fast)
        for (index, frame), scene in zip(frames, scenes, strict=True):
            save(index, frame, scene)
            pending.popleft()
            job.processed_frames = index + 1

    try:
        process(batch)
        return True
    except EngineOutOfMemoryError:
        if len(batch) == 1:
            raise
        LOGGER.warning("Out of memory with batch size %d, switching to 1", len(batch))

    # Outside the except block, so that the traceback no longer holds the failed batch.
    engine.release_memory()
    while pending:
        process([pending[0]])
    return False


# FFmpeg


def _run_ffmpeg(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", *args],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )


def _extract_audio(video: Path, target: Path) -> Path | None:
    """Copy the audio track to a file, or return None if there is none."""
    _run_ffmpeg("-i", str(video), "-vn", "-c:a", "aac", "-b:a", "192k", str(target))
    if target.exists() and target.stat().st_size > 0:
        return target
    LOGGER.info("No audio track found in %s", video)
    return None


def _encode_movie(folder: Path, count: int, fps: float, audio: Path | None, movie: Path) -> bool:
    """Encode numbered PNG frames as H.264, with the audio cut to the same length."""
    result = _run_ffmpeg(
        *("-framerate", str(fps), "-i", FRAME_PATTERN),
        *(("-i", str(audio.resolve())) if audio else ()),
        *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast"),
        *("-t", f"{count / fps:.6f}"),
        str(movie.resolve()),
        # FFmpeg reads the whole input path as a pattern, so a "%" in a folder name breaks it.
        cwd=folder,
    )
    if result.returncode != 0:
        LOGGER.error("FFmpeg encoding failed: %s", result.stderr.decode(errors="replace"))
        return False
    return True
