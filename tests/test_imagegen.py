from __future__ import annotations

import io
import os
import subprocess
import sys

import pytest
from conftest import image_upload, wait_until
from PIL import Image

from sharp_desktop.imagegen import codex as codex_cli
from sharp_desktop.imagegen import service
from sharp_desktop.imagegen.prompt import ExtensionSettings, build_prompt, parse_edges

pytestmark = pytest.mark.usefixtures("codex")


def extend(client, upload=None, **form):
    data = {"image": upload or image_upload(), **form}
    return client.post("/imagegen/extend", data=data)


def wait_for(client, job_id, *statuses):
    statuses = statuses or ("done", "stopped", "error", "timeout")

    def reached():
        data = client.get(f"/imagegen/status/{job_id}").json
        return data if data["status"] in statuses else None

    return wait_until(reached)


def test_extended_image_can_be_selected_and_reconstructed(client, codex):
    codex.setenv("FAKE_IMAGES", "2")
    job_id = extend(client, variants=2).json["job_id"]
    data = wait_for(client, job_id)

    assert data["status"] == "done"
    assert [item["selected"] for item in data["outputs"]] == [True, False]
    second = data["outputs"][1]
    chosen = client.post(f"/imagegen/select/{job_id}", json={"filename": second["filename"]})
    assert chosen.json["success"]
    assert client.get(f"/imagegen/output/{job_id}").data == client.get(second["url"]).data
    assert client.post("/generate_from_imagegen", json={"job_id": job_id}).json["success"]


def test_agents_share_the_work(client, codex):
    codex.setenv("FAKE_IMAGES", "2")
    data = wait_for(client, extend(client, variants=3, parallel_agents=2).json["job_id"])

    assert (data["status"], len(data["outputs"])) == ("done", 3)
    assert (data["total_agents"], data["failed_agents"]) == (2, 0)


@pytest.mark.parametrize(
    ("agents", "error"),
    [
        (1, "Usage limit."),
        (2, "Parallel Agent 01: Usage limit. Parallel Agent 02: Usage limit."),
    ],
)
def test_failure_reason_reaches_the_user(client, codex, agents, error):
    codex.setenv("FAKE_ERROR", "Usage limit.")
    data = wait_for(client, extend(client, variants=2, parallel_agents=agents).json["job_id"])

    assert (data["status"], data["error"]) == ("error", error)


def test_stopped_job_stays_stopped_and_frees_the_queue(client, codex):
    codex.setenv("FAKE_DELAY", "30")
    running = extend(client, variants=2).json["job_id"]
    wait_until(lambda: client.get(f"/imagegen/status/{running}").json["outputs"])
    waiting = extend(client).json["job_id"]

    assert client.post(f"/imagegen/stop/{waiting}").json["status"] == "stopped"
    assert client.post(f"/imagegen/stop/{running}").json["status"] == "stopped"

    codex.setenv("FAKE_DELAY", "0")
    assert wait_for(client, extend(client).json["job_id"])["status"] == "done"
    assert client.get(f"/imagegen/status/{waiting}").json["status"] == "stopped"
    data = client.get(f"/imagegen/status/{running}").json
    assert (data["status"], len(data["outputs"])) == ("stopped", 1)
    assert data["error"] == "Image Extension stopped. Kept 1 generated image."


def test_phone_photo_is_upright_for_codex(client, output):
    exif = Image.Exif()
    exif[0x0112] = 6
    upload = image_upload("phone.jpg", size=(40, 30), image_format="JPEG", exif=exif)

    job_id = extend(client, upload).json["job_id"]

    with Image.open(output / "imagegen" / "jobs" / job_id / "input.png") as image:
        assert image.size == (30, 40)


def test_unreadable_image_leaves_no_job_folder(client, output):
    response = extend(client, (io.BytesIO(b"x"), "a.png"))

    assert response.status_code == 400
    assert not list((output / "imagegen" / "jobs").iterdir())


def test_signed_out_codex_is_explained(client, codex):
    codex.setenv("FAKE_LOGIN", "no")

    assert client.get("/codex/status").json["login_status"] == "not_logged_in"
    assert "codex login" in extend(client).json["error"]


def test_missing_codex_is_explained(client, codex):
    codex.delenv("SHARP_CODEX")
    codex.delenv("LOCALAPPDATA", raising=False)
    codex.setenv("PATH", "")

    assert not client.get("/codex/status").json["available"]


def test_stop_ends_the_codex_process(client, codex, output):
    codex.setenv("FAKE_DELAY", "30")
    job_id = extend(client, variants=2).json["job_id"]
    wait_until(lambda: client.get(f"/imagegen/status/{job_id}").json["outputs"])
    pid = int((output / "imagegen" / "jobs" / job_id / "pid.txt").read_text(encoding="utf-8"))
    assert _is_running(pid)

    client.post(f"/imagegen/stop/{job_id}")

    wait_until(lambda: not _is_running(pid))


def test_codex_that_never_ends_times_out(client, codex):
    codex.setattr(service, "TIMEOUT_SECONDS", 0.5)
    codex.setenv("FAKE_DELAY", "30")
    data = wait_for(client, extend(client, variants=2).json["job_id"])

    assert (data["status"], len(data["outputs"])) == ("timeout", 1)


def _is_running(pid):
    if os.name == "nt":
        command = ["tasklist", "/FI", f"PID eq {pid}", "/NH"]
        return str(pid) in subprocess.run(command, capture_output=True, text=True).stdout
    result = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(result.stdout.strip()) and not result.stdout.startswith("Z")


@pytest.mark.skipif(os.name == "nt", reason="Windows stops the tree through taskkill")
def test_stopping_codex_also_stops_its_children():
    child = "import time; time.sleep(60)"
    parent = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    process = subprocess.Popen([sys.executable, "-c", parent], start_new_session=True)
    wait_until(lambda: _group_size(process.pid) == 2)

    codex_cli.stop_process_tree(process)

    wait_until(lambda: _group_size(process.pid) == 0)


def _group_size(group):
    result = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True)
    rows = (line.split() for line in result.stdout.splitlines())
    return sum(int(pgid) == group and not stat.startswith("Z") for pgid, stat in rows)


@pytest.mark.parametrize(
    ("value", "edges"),
    [
        ("all", ("top", "right", "bottom", "left")),
        ("horizontal", ("right", "left")),
        ("left, top", ("top", "left")),
    ],
)
def test_parse_edges(value, edges):
    assert parse_edges(value) == edges


@pytest.mark.parametrize("value", ["up", "top,up", ","])
def test_parse_edges_rejects_unknown_names(value):
    with pytest.raises(ValueError, match="direction"):
        parse_edges(value)


def test_prompt_mentions_the_settings():
    settings = ExtensionSettings(edges=("top", "left"), aspect="16:9", user_prompt="Add sky")

    prompt = build_prompt(settings, variants=3)

    assert "on the top edge and left edge only by approximately 15%" in prompt
    assert "close to 16:9" in prompt
    assert "exactly 3 distinct" in prompt
    assert "User direction:\nAdd sky\n" in prompt
