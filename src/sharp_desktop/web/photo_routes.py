"""Turning photos into PLY files."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from flask import Blueprint, jsonify, request
from werkzeug.datastructures import FileStorage

from sharp_desktop.images import IMAGE_EXTENSIONS
from sharp_desktop.library import safe_stem

from .requests import (
    RequestError,
    check_extension,
    form_fast_mode,
    json_text,
    parse_fast_mode,
    temporary_upload,
    uploaded_file,
)

if TYPE_CHECKING:
    from .app import Services

LOGGER = logging.getLogger(__name__)


def create_blueprint(services: Services) -> Blueprint:
    """Create the routes."""
    routes = Blueprint("photos", __name__)

    def reconstruct(image_path: Path, stem: str, fast: bool) -> dict:
        photo = services.engine.read_photo(image_path)
        (scene,) = services.engine.reconstruct([photo.pixels], focal_px=photo.focal_px, fast=fast)
        path = services.library.root / f"{stem}_{uuid.uuid4().hex[:8]}.ply"
        scene.save_ply(path)
        services.library.add_thumbnail(path, photo.pixels)
        LOGGER.info("Saved %s", path)
        return {"filename": path.name, **services.library.ply_links(path)}

    def reconstruct_upload(file: FileStorage, fast: bool) -> dict:
        with temporary_upload(file) as path:
            return reconstruct(path, safe_stem(file.filename, "image"), fast)

    @routes.post("/generate")
    def generate():
        file = uploaded_file("image", IMAGE_EXTENSIONS)
        return jsonify({"success": True, **reconstruct_upload(file, form_fast_mode())})

    @routes.post("/generate_batch")
    def generate_batch():
        files = request.files.getlist("images")
        if not files:
            raise RequestError("No images selected.")
        fast = form_fast_mode()

        accepted, errors = [], []
        for file in files:
            try:
                if not file.filename:
                    raise RequestError("Empty filename.")
                check_extension(file, IMAGE_EXTENSIONS)
                accepted.append(file)
            except RequestError as exc:
                errors.append({"filename": file.filename or "", "error": str(exc)})
        if not accepted:
            raise RequestError("No supported images selected.", errors=errors)

        services.engine.load()
        items = []
        for file in accepted:
            try:
                items.append(reconstruct_upload(file, fast))
            except Exception as exc:  # One bad photo must not cost the others.
                LOGGER.exception("Batch item failed: %s", file.filename)
                error = str(exc) or type(exc).__name__
                errors.append({"filename": file.filename, "error": error})
        if not items:
            raise RequestError("Unable to generate PLY files.", 500, errors=errors)
        return jsonify({"success": True, "items": items, "errors": errors})

    @routes.post("/generate_from_imagegen")
    def generate_from_imagegen():
        fast = parse_fast_mode(json_text("quality", "balanced"))
        job = services.extender.jobs.get(json_text("job_id"))
        if job is None:
            raise RequestError("Image Extension job not found.", 404)
        image_path = job.output_path(job.selected)
        if image_path is None:
            raise RequestError("Image Extension has not produced an image yet.")
        return jsonify({"success": True, **reconstruct(image_path, job.id, fast)})

    return routes
