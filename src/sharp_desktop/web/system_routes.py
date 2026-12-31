"""The page itself, the device status and housekeeping."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flask import Blueprint, jsonify, render_template

if TYPE_CHECKING:
    from .app import Services


def create_blueprint(services: Services) -> Blueprint:
    """Create the routes."""
    routes = Blueprint("system", __name__)

    @routes.get("/")
    def index():
        return render_template("index.html")

    @routes.get("/status")
    def status():
        info = services.engine.info()
        return jsonify(
            {
                "status": "ok",
                "device": info.device,
                "model_loaded": info.model_loaded,
                "cuda_available": info.cuda_available,
            }
        )

    @routes.post("/clear_memory_cache")
    def clear_memory_cache():
        stores = (services.video_jobs, services.extender.jobs)
        cleared = sum(store.clear_finished() for store in stores)
        active = sum(len(store) for store in stores)
        return jsonify({"success": True, "cleared_total": cleared, "active_total": active})

    return routes
