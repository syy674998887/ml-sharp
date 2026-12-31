"""Builds the Flask application and connects it to the backend modules."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException

from sharp_desktop.engines import Engine
from sharp_desktop.imagegen.service import ImageExtender
from sharp_desktop.jobs import JobStore, VideoJob
from sharp_desktop.library import Library

from . import imagegen_routes, library_routes, photo_routes, system_routes, video_routes
from .guard import reject_foreign_requests
from .requests import RequestError

LOGGER = logging.getLogger(__name__)

REPOSITORY = Path(__file__).resolve().parents[3]


@dataclass
class Services:
    """What the routes work with."""

    engine: Engine
    library: Library
    extender: ImageExtender
    video_jobs: JobStore[VideoJob] = field(default_factory=JobStore)


def create_app(engine: Engine, output_dir: Path) -> Flask:
    """Create the application for one engine and one output folder."""
    app = Flask(
        "sharp_desktop",
        static_folder=str(REPOSITORY / "webui_static"),
        static_url_path="/static",
        template_folder=str(REPOSITORY / "webui_templates"),
    )
    services = Services(
        engine=engine,
        library=Library(output_dir),
        extender=ImageExtender(output_dir / "imagegen" / "jobs"),
    )
    for routes in (system_routes, library_routes, photo_routes, video_routes, imagegen_routes):
        app.register_blueprint(routes.create_blueprint(services))

    app.before_request(reject_foreign_requests)
    app.register_error_handler(RequestError, _answer_request_error)
    app.register_error_handler(Exception, _answer_unexpected_error)
    return app


def _answer_request_error(error: RequestError):
    return jsonify({"error": str(error), **error.details}), error.status


def _answer_unexpected_error(error: Exception):
    if isinstance(error, HTTPException):
        return error
    LOGGER.error("Request failed", exc_info=error)
    return jsonify({"error": str(error) or type(error).__name__}), 500
