"""Background jobs that the interface polls."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Generic, TypeVar

FINISHED_STATUSES = frozenset({"done", "stopped", "error", "timeout"})


@dataclass(kw_only=True)
class Job:
    """State shared between a worker thread and the requests that watch it."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "running"
    error: str = ""
    created_at: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def is_finished(self) -> bool:
        """Whether the job reached a status it will not leave again."""
        return self.status in FINISHED_STATUSES

    @property
    def stop_requested(self) -> bool:
        """Whether someone asked the job to stop."""
        return self._stop.is_set()

    def request_stop(self) -> None:
        """Ask the worker to stop at its next safe point."""
        self._stop.set()

    def begin(self) -> bool:
        """Leave the queue, unless the job was stopped while it waited."""
        with self.lock:
            if self.is_finished:
                return False
            self.status = "running"
            return True

    def finish(self, status: str, error: str = "") -> bool:
        """Enter a final status. Only the first call has an effect."""
        if status not in FINISHED_STATUSES:
            raise ValueError(f"Not a final status: {status}")
        with self.lock:
            if self.is_finished:
                return False
            self.error = error
            self.status = status
            return True


@dataclass(kw_only=True)
class VideoJob(Job):
    """Turns a video into a PLY sequence or an SBS movie."""

    mode: str
    fps: float
    files: list[str] = field(default_factory=list)
    processed_frames: int = 0
    total_frames: int = 0
    output_path: str = ""


JobT = TypeVar("JobT", bound=Job)


class JobStore(Generic[JobT]):
    """Thread-safe in-memory collection of jobs. Empty again after a restart."""

    def __init__(self) -> None:
        """Create an empty store."""
        self._jobs: dict[str, JobT] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """Return the number of jobs, finished ones included."""
        return len(self._jobs)

    def add(self, job: JobT) -> JobT:
        """Register a job."""
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> JobT | None:
        """Look a job up by its ID."""
        return self._jobs.get(job_id)

    def all(self) -> list[JobT]:
        """Return a snapshot of all jobs."""
        with self._lock:
            return list(self._jobs.values())

    def clear_finished(self) -> int:
        """Forget finished jobs and return how many there were."""
        with self._lock:
            finished = [job_id for job_id, job in self._jobs.items() if job.is_finished]
            for job_id in finished:
                del self._jobs[job_id]
            return len(finished)
