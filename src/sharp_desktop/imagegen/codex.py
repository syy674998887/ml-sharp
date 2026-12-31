"""Everything that is specific to the Codex command line tool."""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sharp_desktop.images import verify_image

LOGGER = logging.getLogger(__name__)

STATUS_TIMEOUT_SECONDS = 8
EXIT_TIMEOUT_SECONDS = 3
CLOCK_TOLERANCE_SECONDS = 2
GENERATED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class CodexStatus:
    """Whether the local Codex CLI can be used."""

    available: bool = False
    ready: bool = False
    version: str | None = None
    login_status: str = "unknown"
    error: str | None = None


def read_status() -> CodexStatus:
    """Check the installation and the sign-in state without exposing credentials."""
    if not (_configured_path() or shutil.which("codex", path=_environment().get("PATH"))):
        return CodexStatus(
            error="Codex CLI was not found on PATH. Install Codex, restart ML-SHARP, "
            "or set SHARP_CODEX to the Codex executable path."
        )

    try:
        result = _query("--version")
    except (OSError, subprocess.SubprocessError) as exc:
        return CodexStatus(error=f"Unable to run Codex CLI: {exc}")
    version = (result.stdout or result.stderr).strip() or None
    if result.returncode != 0:
        return CodexStatus(
            version=version, error="Codex CLI returned an error while checking version."
        )

    login_status = _read_login_status()
    errors = {
        "not_logged_in": "Codex CLI is installed but not signed in. "
        "Run `codex login`, then try again.",
        "unknown": "Codex CLI is installed, but ML-SHARP could not confirm the login state. "
        "Run `codex login status` in a terminal and sign in if required.",
    }
    return CodexStatus(
        available=True,
        ready=login_status == "logged_in",
        version=version,
        login_status=login_status,
        error=errors.get(login_status),
    )


def _read_login_status() -> str:
    try:
        result = _query("login", "status")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode == 0:
        return "logged_in"
    text = f"{result.stdout}\n{result.stderr}".lower()
    if "not" in text and any(word in text for word in ("login", "logged", "signed")):
        return "not_logged_in"
    return "unknown"


def _query(*args: str) -> subprocess.CompletedProcess:
    return _start(
        subprocess.run,
        list(args),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=STATUS_TIMEOUT_SECONDS,
    )


def _configured_path() -> str:
    return os.environ.get("SHARP_CODEX", "").strip().strip('"')


def _environment() -> dict[str, str]:
    """Return an environment that can resolve Windows app execution aliases."""
    env = os.environ.copy()
    if os.name == "nt" and env.get("LOCALAPPDATA"):
        aliases = str(Path(env["LOCALAPPDATA"]) / "Microsoft" / "WindowsApps")
        if aliases not in env.get("PATH", "").split(os.pathsep):
            env["PATH"] = aliases + os.pathsep + env.get("PATH", "")
    return env


def _start(launch: Callable[..., Any], args: list[str], **kwargs: Any) -> Any:
    """Call `subprocess.run` or `Popen`, retrying through the shell for Windows aliases."""
    command = [_configured_path() or "codex", *args]
    try:
        return launch(command, env=_environment(), **kwargs)
    except OSError:
        if os.name != "nt":
            raise
        return launch(subprocess.list2cmdline(command), shell=True, env=_environment(), **kwargs)


def stop_process_tree(process: subprocess.Popen) -> None:
    """Terminate a process together with the processes it started."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/pid", str(process.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=EXIT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=EXIT_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError):
        LOGGER.exception("Unable to stop process %s", process.pid)


def _generated_images_root() -> Path:
    home = os.environ.get("CODEX_HOME")
    return (Path(home) if home else Path.home() / ".codex") / "generated_images"


@dataclass
class CodexRun:
    """One `codex exec` call that edits an image inside its own folder."""

    folder: Path
    image: Path
    prompt: str
    process: subprocess.Popen | None = None
    turn_finished_at: float | None = None
    _error: str = ""
    _thread_id: str | None = None
    _last_message: str = ""
    _started_at: float = 0.0
    _collected: set[Path] = field(default_factory=set)
    _readers: list[threading.Thread] = field(default_factory=list)

    def start(self) -> None:
        """Start Codex and feed it the prompt."""
        self._started_at = time.time()
        (self.folder / "prompt.txt").write_text(self.prompt, encoding="utf-8")
        args = ["exec", "--cd", str(self.folder), "--sandbox", "read-only"]
        args += ["--skip-git-repo-check", "--image", str(self.image), "--json"]
        args += ["--output-last-message", str(self._final_message_path), "-"]
        self.process = _start(
            subprocess.Popen,
            args,
            cwd=self.folder,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name != "nt",
        )
        self._readers = [
            self._log_in_background(self.process.stdout, "codex-stdout.jsonl", self._read_event),
            self._log_in_background(self.process.stderr, "codex-stderr.log"),
        ]
        try:
            with self.process.stdin as stdin:
                stdin.write(self.prompt)
        except OSError:
            LOGGER.exception("Unable to write the prompt to Codex")

    def close(self) -> None:
        """Stop Codex if it still runs and finish writing its logs."""
        if self.process is not None:
            stop_process_tree(self.process)
        for reader in self._readers:
            reader.join(timeout=2)

    @property
    def has_exited(self) -> bool:
        """Whether the Codex process ended by itself."""
        return self.process is not None and self.process.poll() is not None

    def failure_reason(self) -> str:
        """Return what Codex said about a failure, or an empty string."""
        final_message = ""
        if self._final_message_path.exists():
            final_message = self._final_message_path.read_text(encoding="utf-8", errors="replace")
        return self._error or final_message.strip() or self._last_message

    def new_images(self) -> list[Path]:
        """Return readable images that appeared since the last call, oldest first."""
        if not self._thread_id:
            return []
        found = []
        for path in (_generated_images_root() / self._thread_id).rglob("*"):
            if path in self._collected or path.suffix.lower() not in GENERATED_IMAGE_EXTENSIONS:
                continue
            try:
                stat = path.stat()
                if stat.st_mtime + CLOCK_TOLERANCE_SECONDS < self._started_at:
                    continue
                verify_image(path)
            except Exception:  # Still being written; the next call looks again.
                continue
            found.append((stat.st_mtime, stat.st_size, path))
        return [path for _, _, path in sorted(found)]

    def mark_collected(self, path: Path) -> None:
        """Leave an image out of later `new_images` results."""
        self._collected.add(path)

    @property
    def _final_message_path(self) -> Path:
        return self.folder / "final-message.txt"

    def _log_in_background(
        self, stream: Any, filename: str, on_line: Callable[[str], None] | None = None
    ) -> threading.Thread:
        def copy() -> None:
            with (self.folder / filename).open("w", encoding="utf-8") as log:
                for line in stream:
                    log.write(line)
                    log.flush()
                    if on_line is not None:
                        on_line(line)

        thread = threading.Thread(target=copy, daemon=True)
        thread.start()
        return thread

    def _read_event(self, line: str) -> None:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "thread.started":
            self._thread_id = event.get("thread_id")
        elif kind in {"turn.completed", "turn.failed"}:
            self.turn_finished_at = time.time()
        if kind == "turn.failed":
            self._error = _error_text(event.get("error")) or "Image Extension failed."
        item = event.get("item") or {}
        if item.get("type") == "agent_message" and item.get("text"):
            self._last_message = item["text"]


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        return str(error.get("message") or "")
    return str(error or "")
