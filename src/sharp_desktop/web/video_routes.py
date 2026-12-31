"""Turning videos into PLY sequences or SBS movies."""

from __future__ import annotations

import io
import threading
import uuid
from typing import TYPE_CHECKING

from flask import Blueprint, jsonify, send_file
from PIL import Image

from sharp_desktop.engines import StereoView
from sharp_desktop.jobs import VideoJob
from sharp_desktop.library import safe_stem
from sharp_desktop.video import (
    PLY_SEQUENCE,
    SBS_MOVIE,
    VIDEO_EXTENSIONS,
    VideoRequest,
    read_fps,
    read_frame,
    run_video_job,
)

from .requests import (
    RequestError,
    form_choice,
    form_fast_mode,
    form_float,
    form_int,
    save_upload,
    temporary_upload,
    uploaded_file,
)

if TYPE_CHECKING:
    from .app import Services

MAX_FRAME_NUMBER = 10_000_000


def create_blueprint(services: Services) -> Blueprint:
    """Create the routes."""
    routes = Blueprint("videos", __name__)
    engine, jobs = services.engine, services.video_jobs

    def find_job(job_id: str) -> VideoJob:
        job = jobs.get(job_id)
        if job is None:
            raise RequestError("Generation job not found.", 404)
        return job

    @routes.post("/preview_sbs_frame")
    def preview_sbs_frame():
        file = uploaded_file("video", VIDEO_EXTENSIONS)
        number = form_int("frame_number", 0, 0, MAX_FRAME_NUMBER, "Frame number")
        view, fast = _form_view(), form_fast_mode()

        engine.load()
        if not engine.supports_stereo:
            raise RequestError("SBS Preview requires a CUDA GPU.")
        with temporary_upload(file) as path:
            try:
                frame = read_frame(path, number)
            except IndexError:
                raise RequestError(f"Frame {number} is out of range.") from None

        render = engine.stereo_renderer(view)
        (scene,) = engine.reconstruct([frame], fast=fast)
        preview = io.BytesIO()
        Image.fromarray(render(scene)).save(preview, "JPEG", quality=90)
        preview.seek(0)
        return send_file(preview, mimetype="image/jpeg")

    @routes.post("/generate_video")
    def generate_video():
        file = uploaded_file("video", VIDEO_EXTENSIONS)
        mode = form_choice(
            "output_mode", {PLY_SEQUENCE, SBS_MOVIE}, PLY_SEQUENCE, "video output mode"
        )
        fast, view = form_fast_mode(), _form_view()
        batch_size = form_int("batch_size", 1, 1, 8, "Batch size")
        frame_skip = form_int("frame_skip", 1, 1, 5, "Frame skip")

        engine.load()
        if mode == SBS_MOVIE and not engine.supports_stereo:
            raise RequestError("SBS Movie generation requires a CUDA GPU.")

        path = save_upload(file)
        video = VideoRequest(
            path=path,
            stem=safe_stem(file.filename, "video"),
            unique_id=uuid.uuid4().hex[:8],
            fast=fast,
            batch_size=batch_size,
            # A PLY sequence keeps every frame; the page only offers skipping for movies.
            frame_step=frame_skip if mode == SBS_MOVIE else 1,
            view=view,
        )
        job = jobs.add(VideoJob(mode=mode, fps=read_fps(path)))
        threading.Thread(
            target=run_video_job, args=(job, video, engine, services.library), daemon=True
        ).start()
        return jsonify({"success": True, "job_id": job.id, "status": job.status})

    @routes.get("/job_status/<job_id>")
    def job_status(job_id: str):
        job = find_job(job_id)
        with job.lock:
            return jsonify(
                {
                    "status": job.status,
                    "processed": job.processed_frames,
                    "total": job.total_frames,
                    "files": job.files,
                    "fps": job.fps,
                    "error": job.error,
                    "mode": job.mode,
                    "base_url": "/download/" if job.mode == SBS_MOVIE else "/ply/",
                }
            )

    @routes.post("/stop_job/<job_id>")
    def stop_job(job_id: str):
        find_job(job_id).request_stop()
        return jsonify({"success": True, "status": "stopping"})

    return routes


def _form_view() -> StereoView:
    return StereoView(
        eye_offset=form_float("stereo_offset", 0.015, 0.0, 0.2, "Stereo offset"),
        opacity_threshold=form_float("opacity_threshold", 0.0, 0.0, 1.0, "Opacity threshold"),
        brightness=form_float("brightness_factor", 1.0, 0.1, 3.0, "Brightness factor"),
    )
