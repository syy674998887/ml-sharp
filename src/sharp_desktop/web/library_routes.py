"""Listing, serving and deleting generated files."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flask import Blueprint, jsonify, request, send_file

from sharp_desktop.library import LibraryError

from .requests import RequestError, json_text

if TYPE_CHECKING:
    from .app import Services

DEFAULT_LIMIT = 60
MAX_LIMIT = 200


def create_blueprint(services: Services) -> Blueprint:
    """Create the routes."""
    routes = Blueprint("library", __name__)
    library = services.library

    def paths_in_use() -> list[str]:
        return [
            job.output_path
            for job in services.video_jobs.all()
            if job.output_path and not job.is_finished
        ]

    @routes.get("/outputs")
    def list_outputs():
        limit = request.args.get("limit", DEFAULT_LIMIT, type=int)
        limit = max(1, min(limit, MAX_LIMIT))
        return jsonify({"items": library.list_items(limit, hidden=paths_in_use())})

    @routes.post("/outputs/delete")
    def delete_output():
        kind, filename = json_text("type"), json_text("filename")
        if not kind or not filename:
            raise RequestError("Missing output type or filename.")
        try:
            deleted = library.delete(kind, filename, in_use=paths_in_use())
        except LibraryError as exc:
            raise RequestError(str(exc)) from exc
        return jsonify({"success": True, "deleted": deleted})

    @routes.get("/thumbnail/<path:filename>")
    def serve_thumbnail(filename: str):
        path = library.find_thumbnail(filename)
        if path is None:
            raise RequestError("Thumbnail not found.", 404)
        return send_file(path, mimetype="image/jpeg")

    @routes.get("/ply/<path:filename>")
    def serve_ply(filename: str):
        path = library.find_file(filename, suffix=".ply")
        if path is None:
            raise RequestError("File not found.", 404)
        return send_file(path, mimetype="application/octet-stream")

    @routes.get("/download/<path:filename>")
    def download(filename: str):
        path = library.find_file(filename)
        if path is None:
            raise RequestError("File not found.", 404)
        is_movie = path.suffix.lower() == ".mp4"
        return send_file(
            path,
            as_attachment=True,
            download_name=path.name,
            mimetype="video/mp4" if is_movie else "application/octet-stream",
        )

    return routes
