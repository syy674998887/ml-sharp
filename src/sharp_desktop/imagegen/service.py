"""Runs image extension jobs, one job at a time with one or more Codex agents."""

from __future__ import annotations

import atexit
import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from sharp_desktop.images import save_as_upright_png
from sharp_desktop.jobs import FINISHED_STATUSES, Job, JobStore

from . import codex
from .prompt import ExtensionSettings, build_prompt

LOGGER = logging.getLogger(__name__)

TIMEOUT_SECONDS = 10 * 60
# Codex can report the end of its turn just before the last image reaches the disk.
GRACE_SECONDS = 3
POLL_SECONDS = 1.0


@dataclass
class Agent:
    """One Codex run and its share of the requested images."""

    index: int
    requested: int
    produced: int = 0
    status: str = "queued"
    error: str = ""
    run: codex.CodexRun | None = None

    @property
    def label(self) -> str:
        """Return the name shown in error messages."""
        return f"Parallel Agent {self.index:02d}"

    @property
    def has_failed(self) -> bool:
        """Whether the agent ended without doing its share."""
        return self.status in {"error", "timeout"}


@dataclass(kw_only=True)
class ExtensionJob(Job):
    """Extends one image into several candidates."""

    status: str = "queued"
    folder: Path
    settings: ExtensionSettings
    variants: int
    agent_count: int
    outputs: list[str] = field(default_factory=list)
    selected: str | None = None
    agents: list[Agent] = field(default_factory=list)

    @property
    def input_path(self) -> Path:
        """Return the upright PNG copy of the uploaded image."""
        return self.folder / "input.png"

    @property
    def is_complete(self) -> bool:
        """Whether all requested images are there."""
        return len(self.outputs) >= self.variants

    def add_output(self, source: Path) -> bool:
        """Keep a generated image as the next candidate unless there are enough."""
        with self.lock:
            if self.is_complete:
                return False
            name = f"variant-{len(self.outputs) + 1:02d}.png"
            with Image.open(source) as image:
                image.save(self.folder / name, "PNG")
            self.outputs.append(name)
            self.selected = self.selected or name
            return True

    def output_path(self, name: str | None) -> Path | None:
        """Return a candidate's file, or None if this job has no such candidate."""
        if name not in self.outputs:
            return None
        path = self.folder / name
        return path if path.is_file() else None


class ImageExtender:
    """Starts, tracks and stops image extension jobs."""

    def __init__(self, root: Path) -> None:
        """Store job folders below root."""
        self._root = root
        self._one_job_at_a_time = threading.Semaphore(1)
        self.jobs: JobStore[ExtensionJob] = JobStore()
        root.mkdir(parents=True, exist_ok=True)
        atexit.register(self._stop_all)

    def create(
        self, upload: Path, settings: ExtensionSettings, variants: int, agent_count: int
    ) -> ExtensionJob:
        """Prepare a job folder from an uploaded image.

        Raises:
            ValueError: The image cannot be read.
        """
        job_id = f"ig_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        job = ExtensionJob(
            id=job_id,
            folder=self._root / job_id,
            settings=settings,
            variants=variants,
            agent_count=agent_count,
        )
        job.folder.mkdir()
        try:
            shutil.copy2(upload, job.folder / f"source{upload.suffix}")
            save_as_upright_png(upload, job.input_path)
        except Exception as exc:
            shutil.rmtree(job.folder, ignore_errors=True)
            raise ValueError("Unable to prepare this image format for Codex.") from exc
        return self.jobs.add(job)

    def start(self, job: ExtensionJob) -> None:
        """Run a job in the background."""
        threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def stop(self, job: ExtensionJob) -> None:
        """Stop a job, keeping the images it already produced."""
        job.request_stop()
        count = len(job.outputs)
        kept = f"Kept {count} generated {'image' if count == 1 else 'images'}."
        job.finish(
            "stopped",
            f"Image Extension stopped. {kept}"
            if count
            else "Image Extension stopped before any images were generated.",
        )
        for agent in job.agents:
            if agent.run is not None and agent.run.process is not None:
                codex.stop_process_tree(agent.run.process)

    def _stop_all(self) -> None:
        """Leave no Codex process behind when the backend ends."""
        for job in self.jobs.all():
            if not job.is_finished:
                self.stop(job)

    def _run(self, job: ExtensionJob) -> None:
        with self._one_job_at_a_time:
            if not job.begin():
                return
            try:
                self._run_agents(job)
            except Exception as exc:
                LOGGER.exception("Image extension %s failed", job.id)
                job.finish("error", str(exc) or type(exc).__name__)

    def _run_agents(self, job: ExtensionJob) -> None:
        share, remainder = divmod(job.variants, job.agent_count)
        job.agents = [
            Agent(index=index, requested=share + (1 if index <= remainder else 0))
            for index in range(1, job.agent_count + 1)
        ]
        threads = [
            threading.Thread(target=_run_agent, args=(job, agent), daemon=True)
            for agent in job.agents
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        job.finish(*_job_result(job))


def _run_agent(job: ExtensionJob, agent: Agent) -> None:
    """Run one agent until it did its share, failed, or the job is over."""
    try:
        agent.run = _create_run(job, agent)
        agent.status = "running"
        agent.run.start()
        try:
            agent.status = _wait_for_images(job, agent)
        finally:
            agent.run.close()
        if agent.status == "exited":
            _collect_images(job, agent)
            agent.status = "done" if agent.produced else "error"
        if agent.status == "error":
            agent.error = agent.run.failure_reason()
    except Exception as exc:
        LOGGER.exception("Image extension agent %s of %s failed", agent.index, job.id)
        agent.status = "error"
        agent.error = str(exc) or type(exc).__name__


def _create_run(job: ExtensionJob, agent: Agent) -> codex.CodexRun:
    folder, image = job.folder, job.input_path
    if job.agent_count > 1:
        folder = job.folder / f"agent-{agent.index:02d}"
        folder.mkdir()
        image = Path(shutil.copy2(job.input_path, folder / "input.png"))
    return codex.CodexRun(folder, image, build_prompt(job.settings, agent.requested))


def _wait_for_images(job: ExtensionJob, agent: Agent) -> str:
    """Collect images while Codex works and return why the waiting ended."""
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        if job.stop_requested:
            return "stopped"
        _collect_images(job, agent)
        if job.is_complete or agent.produced >= agent.requested:
            return "done"
        finished_at = agent.run.turn_finished_at
        if agent.run.has_exited or (finished_at and time.time() - finished_at > GRACE_SECONDS):
            return "exited"
        if time.monotonic() > deadline:
            return "timeout"
        time.sleep(POLL_SECONDS)


def _collect_images(job: ExtensionJob, agent: Agent) -> None:
    for path in agent.run.new_images():
        try:
            if job.add_output(path):
                agent.run.mark_collected(path)
                agent.produced += 1
        except OSError:
            LOGGER.warning("Unable to read %s yet", path)


def _job_result(job: ExtensionJob) -> tuple[str, str]:
    """Return the final status and message from what the agents did."""
    if job.is_complete:
        return "done", ""
    if any(agent.status == "timeout" for agent in job.agents):
        return "timeout", "Image Extension timed out and was stopped."

    failures = " ".join(
        f"{failure['label']}: {failure['error']}" for failure in describe_failures(job)
    )
    if job.outputs:
        if job.agent_count == 1:
            return "done", ""
        summary = f"Image Extension produced {len(job.outputs)}/{job.variants} images."
        return "done", f"{summary} {failures}".strip()
    if job.agent_count == 1:
        reason = job.agents[0].error
        return "error", reason or "Image Extension finished, but no generated image was found."
    return "error", failures or "Image Extension did not produce an image."


def describe_failures(job: ExtensionJob) -> list[dict]:
    """List failed agents for the interface. A single agent reports through the job."""
    if job.agent_count == 1:
        return []
    messages = {
        "timeout": "Image Extension timed out for this Parallel Agent.",
        "error": "Image Extension finished, but this Parallel Agent did not produce an image.",
    }
    return [
        {
            "index": agent.index,
            "label": agent.label,
            "status": agent.status,
            "error": agent.error or messages[agent.status],
        }
        for agent in list(job.agents)
        if agent.has_failed
    ]


def count_finished_agents(job: ExtensionJob) -> int:
    """Return how many agents ended, for whatever reason."""
    return sum(agent.status in FINISHED_STATUSES for agent in list(job.agents))
