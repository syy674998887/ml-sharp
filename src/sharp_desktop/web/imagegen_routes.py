"""Extending an image with Codex before the reconstruction."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING
from urllib.parse import quote

from flask import Blueprint, jsonify, request, send_file

from sharp_desktop.imagegen import codex
from sharp_desktop.imagegen.prompt import (
    ASPECTS,
    PADDING_RANGE,
    VARIANT_RANGE,
    ExtensionSettings,
    parse_edges,
)
from sharp_desktop.imagegen.service import (
    ExtensionJob,
    count_finished_agents,
    describe_failures,
)
from sharp_desktop.images import IMAGE_EXTENSIONS

from .requests import (
    RequestError,
    form_choice,
    form_flag,
    form_int,
    json_text,
    temporary_upload,
    uploaded_file,
)

if TYPE_CHECKING:
    from .app import Services


def create_blueprint(services: Services) -> Blueprint:
    """Create the routes."""
    routes = Blueprint("imagegen", __name__)
    extender = services.extender

    def find_job(job_id: str) -> ExtensionJob:
        job = extender.jobs.get(job_id)
        if job is None:
            raise RequestError("Image Extension job not found.", 404)
        return job

    @routes.get("/codex/status")
    def codex_status():
        return jsonify(asdict(codex.read_status()))

    @routes.post("/imagegen/extend")
    def extend():
        file = uploaded_file("image", IMAGE_EXTENSIONS)
        settings = _form_settings()
        variants = form_int("variants", 1, *VARIANT_RANGE, "Image Count")
        agent_count = form_int("parallel_agents", 1, 1, variants, "Parallel Agent")

        status = codex.read_status()
        if not status.ready:
            raise RequestError(status.error or "Codex CLI is unavailable.", codex=asdict(status))

        with temporary_upload(file) as path:
            try:
                job = extender.create(path, settings, variants, agent_count)
            except ValueError as exc:
                raise RequestError(str(exc)) from exc
        extender.start(job)
        return jsonify({"success": True, "job_id": job.id, "status": "queued"})

    @routes.get("/imagegen/status/<job_id>")
    def status(job_id: str):
        job = find_job(job_id)
        failures = describe_failures(job)
        outputs = [
            {
                "index": index,
                "filename": name,
                "url": f"/imagegen/output/{quote(job.id)}/{quote(name)}",
                "selected": name == job.selected,
            }
            for index, name in enumerate(list(job.outputs), start=1)
        ]
        return jsonify(
            {
                "status": job.status,
                "outputs": outputs,
                "error": job.error or None,
                "variants": job.variants,
                "failed_agents": len(failures),
                "finished_agents": count_finished_agents(job),
                "total_agents": job.agent_count,
                "worker_failures": failures,
            }
        )

    @routes.post("/imagegen/stop/<job_id>")
    def stop(job_id: str):
        job = find_job(job_id)
        if not job.is_finished:
            extender.stop(job)
        return jsonify({"success": True, "status": job.status})

    @routes.get("/imagegen/output/<job_id>", defaults={"filename": None})
    @routes.get("/imagegen/output/<job_id>/<filename>")
    def output(job_id: str, filename: str | None):
        job = find_job(job_id)
        path = job.output_path(filename or job.selected)
        if path is None:
            raise RequestError("Image Extension image not found.", 404)
        return send_file(path, mimetype="image/png")

    @routes.post("/imagegen/select/<job_id>")
    def select(job_id: str):
        job = find_job(job_id)
        filename = json_text("filename")
        if job.output_path(filename) is None:
            raise RequestError("Image Extension image not found.", 404)
        job.selected = filename
        return jsonify({"success": True})

    return routes


def _form_settings() -> ExtensionSettings:
    # The older names `direction` and `aspect_ratio` are still accepted.
    form = request.form
    try:
        edges = parse_edges(form.get("directions", form.get("direction", "all")))
    except ValueError as exc:
        raise RequestError(str(exc)) from exc
    aspect_field = "aspect_mode" if "aspect_mode" in form else "aspect_ratio"
    aspect = form_choice(aspect_field, ASPECTS, "keep", "Image Extension aspect setting")

    guard_band_enabled = form_flag("guard_band_enabled")
    padding_percent = 15
    if guard_band_enabled:
        padding_percent = form_int("padding_percent", 15, *PADDING_RANGE, "Guard Band (%)")
    return ExtensionSettings(
        edges=edges,
        aspect=aspect,
        guard_band_enabled=guard_band_enabled,
        padding_percent=padding_percent,
        preserve_original_details=form_flag("preserve_original_details"),
        user_prompt=form.get("prompt", "").strip(),
    )
