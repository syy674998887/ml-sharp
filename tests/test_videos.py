from __future__ import annotations

import io

import imageio_ffmpeg
import pytest
from conftest import wait_until


def start(client, video, name="clip.mp4", **form):
    data = {"video": (io.BytesIO(video.read_bytes()), name), **form}
    response = client.post("/generate_video", data=data)
    assert response.status_code == 200, response.json
    return response.json["job_id"]


def wait_for(client, job_id):
    def finished():
        status = client.get(f"/job_status/{job_id}").json
        return status if status["status"] != "running" else None

    return wait_until(finished)


def library(client):
    return client.get("/outputs").json["items"]


def frame_count(path):
    return imageio_ffmpeg.count_frames_and_secs(str(path))[0]


def test_ply_sequence_has_one_file_per_frame(client, make_video):
    status = wait_for(client, start(client, make_video(5), batch_size=2, frame_skip=3))

    assert (status["status"], status["processed"], status["total"]) == ("done", 5, 5)
    (item,) = library(client)
    assert (item["type"], item["frame_count"], item["fps"]) == ("video", 5, 10.0)
    assert item["thumbnail_url"]


def test_running_sequence_is_hidden_and_protected(client, engine, make_video):
    seen = {}

    def look(number):
        if number == 2:
            seen["library"] = library(client)
            seen["delete"] = [
                client.post("/outputs/delete", json={"type": "video", "filename": name}).json
                for name in ("001_clip_plys", "./001_clip_plys")
            ]

    engine.before_batch = look
    wait_for(client, start(client, make_video(3)))

    assert seen["library"] == []
    message = {"error": "Stop the active job before deleting this output."}
    assert seen["delete"] == [message, message]


@pytest.mark.parametrize("stop_at", [2, 4], ids=["in the middle", "during the last frame"])
def test_stopped_sequence_ends_and_keeps_its_frames(client, engine, make_video, stop_at):
    job_id = None

    def stop(number):
        if number == stop_at:
            client.post(f"/stop_job/{wait_until(lambda: job_id)}")

    engine.before_batch = stop
    job_id = start(client, make_video(4))
    status = wait_for(client, job_id)

    assert status["status"] == "stopped"
    assert f"Kept {stop_at} generated frames" in status["error"]
    (item,) = library(client)
    assert item["frame_count"] == stop_at


def test_out_of_memory_switches_to_single_frames(client, engine, make_video):
    engine.max_batch = 1

    status = wait_for(client, start(client, make_video(6), batch_size=4))

    assert (status["status"], status["processed"]) == ("done", 6)
    assert len(status["files"]) == len(set(status["files"])) == 6
    assert engine.batches == [4, 1, 1, 1, 1, 1, 1]
    assert engine.released == 1


def test_out_of_memory_while_rendering_does_not_repeat_finished_frames(client, engine, make_video):
    engine.render_failures = [3]

    options = {"output_mode": "sbs_movie", "batch_size": 4}
    status = wait_for(client, start(client, make_video(4), **options))

    assert (status["status"], status["processed"]) == ("done", 4)
    assert engine.batches == [4, 1, 1]


def test_movie_keeps_its_full_length_when_the_audio_is_shorter(client, output, make_video):
    video = make_video(20, audio_seconds=0.5)

    status = wait_for(client, start(client, video, output_mode="sbs_movie"))

    assert status["status"] == "done"
    assert frame_count(output / status["files"][0]) == 20


def test_frame_skip_keeps_the_duration(client, output, make_video):
    options = {"output_mode": "sbs_movie", "frame_skip": 2}
    status = wait_for(client, start(client, make_video(9), **options))

    assert (status["processed"], status["total"]) == (5, 5)
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(output / status["files"][0]))
    assert (frames, seconds) == (5, pytest.approx(1.0, abs=0.05))


def test_movie_name_may_contain_a_percent_sign(client, make_video):
    job_id = start(client, make_video(3), name="100%_real %d.mp4", output_mode="sbs_movie")

    assert wait_for(client, job_id)["files"] == ["001_100%_real_%d_SBS.mp4"]


def test_stopped_movie_is_reported_only_once_it_is_playable(client, engine, output, make_video):
    job_id = None

    def stop(number):
        if number == 3:
            client.post(f"/stop_job/{wait_until(lambda: job_id)}")

    engine.before_batch = stop
    video = make_video(10, audio_seconds=1.0)
    job_id = start(client, video, output_mode="sbs_movie")
    status = wait_for(client, job_id)

    assert status["status"] == "stopped"
    assert "A partial result is available" in status["error"]
    movie = str(output / status["files"][0])
    assert imageio_ffmpeg.count_frames_and_secs(movie) == (3, pytest.approx(0.3, abs=0.1))


def test_missing_renderer_fails_before_any_work(client, engine, output, make_video):
    engine.has_renderer = False

    status = wait_for(client, start(client, make_video(3), output_mode="sbs_movie"))

    assert (status["status"], status["error"]) == ("error", "gsplat is missing")
    assert engine.batches == []
    assert not list(output.glob("*_frames"))


def test_movie_settings_reach_the_renderer(client, engine, make_video):
    form = {"stereo_offset": 0.03, "opacity_threshold": 0.2, "brightness_factor": 1.5}
    options = {"output_mode": "sbs_movie", "quality": "fast", **form}

    wait_for(client, start(client, make_video(1), **options))

    (view,) = engine.views
    assert (view.eye_offset, view.opacity_threshold, view.brightness) == (0.03, 0.2, 1.5)
    assert engine.options == [(None, True)]


def test_videos_leave_no_temporary_files(client, make_video, tmp_path, monkeypatch):
    video = make_video(2)
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(folder))

    wait_for(client, start(client, video))

    wait_until(lambda: not list(folder.iterdir()))


def test_broken_video_ends_with_an_error(client, tmp_path):
    video = tmp_path / "broken.mp4"
    video.write_bytes(b"not a video")

    assert wait_for(client, start(client, video))["status"] == "error"


def test_preview_renders_one_frame(client, make_video):
    def preview(number):
        data = {"video": (io.BytesIO(make_video(3).read_bytes()), "a.mp4")}
        return client.post("/preview_sbs_frame", data={**data, "frame_number": number})

    assert preview(2).mimetype == "image/jpeg"
    assert preview(9).json["error"] == "Frame 9 is out of range."


def test_stereo_needs_a_suitable_gpu(client, engine, make_video):
    engine.supports_stereo = False
    data = {"video": (io.BytesIO(make_video(3).read_bytes()), "a.mp4")}

    response = client.post("/generate_video", data={**data, "output_mode": "sbs_movie"})

    assert response.status_code == 400
    assert response.json["error"] == "SBS Movie generation requires a CUDA GPU."


@pytest.mark.parametrize(
    "form",
    [
        {"batch_size": 9},
        {"batch_size": "two"},
        {"frame_skip": 0},
        {"stereo_offset": "nan"},
        {"brightness_factor": 5},
        {"output_mode": "gif"},
    ],
)
def test_invalid_settings_are_rejected(client, form):
    response = client.post("/generate_video", data={"video": (io.BytesIO(b"x"), "a.mp4"), **form})

    assert response.status_code == 400


def test_finished_records_can_be_cleared(client, make_video):
    job_id = start(client, make_video(2))
    wait_for(client, job_id)

    assert client.post("/clear_memory_cache").json["cleared_total"] == 1
    assert client.get(f"/job_status/{job_id}").status_code == 404
    assert len(library(client)) == 1
