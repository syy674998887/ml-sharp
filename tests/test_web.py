from __future__ import annotations

import socket

import pytest


def test_page_and_status(client):
    assert b"ML-SHARP Desktop" in client.get("/").data
    assert client.get("/static/gaussian-splat-viewer.js").status_code == 200
    assert client.get("/status").json == {
        "status": "ok",
        "device": "fake",
        "model_loaded": False,
        "cuda_available": True,
    }


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "evil.example"},
        {"Origin": "https://evil.example"},
        {"Origin": "http://localhost:3000"},
        {"Origin": "null"},
    ],
)
def test_other_websites_are_refused(client, headers):
    assert client.post("/clear_memory_cache", headers=headers).status_code == 403


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1:7860", "localhost:7860", "[::1]:7860", "192.168.1.5", socket.gethostname()],
)
def test_the_own_page_is_allowed(client, host):
    headers = {"Host": host, "Origin": f"http://{host}"}

    assert client.post("/clear_memory_cache", headers=headers).status_code == 200


def test_unknown_addresses_stay_404(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/ply/missing.ply").json == {"error": "File not found."}
