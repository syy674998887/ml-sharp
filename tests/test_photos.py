from __future__ import annotations

import io

import pytest
from conftest import image_upload


def test_photo_becomes_ply_with_thumbnail(client, output):
    result = client.post("/generate", data={"image": image_upload("My Photo.png")}).json

    assert result["success"]
    assert result["filename"].startswith("My_Photo_")
    assert (output / result["filename"]).is_file()
    assert client.get(result["view_url"]).status_code == 200
    assert client.get(result["thumbnail_url"]).mimetype == "image/jpeg"


@pytest.mark.parametrize(
    ("form", "message"),
    [
        ({}, "No image selected."),
        ({"image": (io.BytesIO(b""), "")}, "No image selected."),
        ({"image": (io.BytesIO(b"x"), "notes.txt")}, "Unsupported file type: .txt."),
        ({"image": image_upload(), "quality": "best"}, "Unsupported quality mode."),
    ],
)
def test_invalid_uploads_are_explained(client, form, message):
    response = client.post("/generate", data=form)

    assert response.status_code == 400
    assert response.json["error"] == message


def test_batch_reports_each_bad_file_and_keeps_the_rest(client):
    files = [image_upload("a.png"), (io.BytesIO(b"x"), "b.txt"), (io.BytesIO(b"x"), "c.png")]

    result = client.post("/generate_batch", data={"images": files}).json

    assert [item["filename"][:2] for item in result["items"]] == ["a_"]
    assert [error["filename"] for error in result["errors"]] == ["b.txt", "c.png"]


def test_uploads_leave_no_temporary_files(client, tmp_path, monkeypatch):
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(folder))

    client.post("/generate", data={"image": image_upload()})
    client.post("/generate", data={"image": (io.BytesIO(b"broken"), "a.png")})

    assert list(folder.iterdir()) == []
