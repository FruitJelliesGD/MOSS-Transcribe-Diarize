from __future__ import annotations

import importlib.util
import io
import json
import threading
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

from moss_transcribe_diarize.app.model_runner import TranscriptionResult


FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None


def wav_bytes(seconds: float = 2.0, *, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframesraw(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


class FakeRunner:
    model_path = "fake-model"

    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path, **kwargs):
        self.calls.append(kwargs)
        callback = kwargs.get("status_callback")
        if callback:
            callback("transcribing", 0.5)
        return TranscriptionResult(
            text="[0][S01]hello[1.5]",
            prompt_len=10,
            generated_tokens=5,
            elapsed_sec=0.01,
            model="fake-model",
            audio=str(audio_path),
            decoding="greedy",
            temperature=None,
            finish_reason="stop",
        )


class BlockingRunner:
    model_path = "fake-model"

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def transcribe(self, audio_path, **kwargs):
        callback = kwargs.get("status_callback")
        if callback:
            callback("transcribing", 0.55, 3)
        self.started.set()
        self.release.wait(timeout=2)
        return TranscriptionResult(
            text="[0][S01]hello[1.5]",
            prompt_len=10,
            generated_tokens=5,
            elapsed_sec=0.01,
            model="fake-model",
            audio=str(audio_path),
            decoding="greedy",
            temperature=None,
            finish_reason="stop",
        )


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi is not installed")
class AppApiTest(unittest.TestCase):
    def test_runtime_reports_vllm_backend(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(
                model_path="unused-local-model",
                runs_dir=tmpdir,
                backend="vllm",
                vllm_base_url="http://vllm.test:8000/v1",
                vllm_model="moss-served",
            )
            client = TestClient(app)
            runtime = client.get("/api/runtime")
            self.assertEqual(runtime.status_code, 200)
            model = runtime.json()["model"]
            self.assertEqual(model["backend"], "vllm")
            self.assertEqual(model["path"], "moss-served")
            self.assertEqual(model["base_url"], "http://vllm.test:8000/v1")

    def test_job_lifecycle_and_missing_ffmpeg_render_error(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir, max_new_tokens=8)
            runner = FakeRunner()
            app.state.manager.model_runner = runner
            client = TestClient(app)

            created = client.post(
                "/api/jobs",
                files={"file": ("sample.wav", wav_bytes(), "audio/wav")},
                data={
                    "prompt": "custom prompt",
                    "max_new_tokens": "5",
                    "max_len": "456",
                    "decoding": "sample",
                    "temperature": "0.7",
                    "window_seconds": "2.5",
                    "overlap_seconds": "0.5",
                },
            )
            self.assertEqual(created.status_code, 200)
            job_id = created.json()["id"]

            job = {}
            for _ in range(40):
                job = client.get(f"/api/jobs/{job_id}").json()
                if job["status"] == "waiting_review":
                    break
                time.sleep(0.05)
            self.assertEqual(job["status"], "waiting_review")
            self.assertEqual(job["inference"]["prompt"], "custom prompt")
            self.assertEqual(job["inference"]["max_new_tokens"], 5)
            self.assertEqual(job["inference"]["max_length"], 456)
            self.assertEqual(job["inference"]["decoding"], "sample")
            self.assertEqual(job["inference"]["temperature"], 0.7)
            self.assertEqual(job["inference"]["window_seconds"], 2.5)
            self.assertEqual(job["inference"]["overlap_seconds"], 0.5)
            self.assertEqual(job["usage"]["generated_tokens"], 5)
            self.assertEqual(job["usage"]["max_new_tokens"], 5)
            self.assertFalse(job["usage"]["possibly_truncated"])
            self.assertTrue(job["usage"]["complete"])
            self.assertEqual(job["usage"]["windows_completed"], 1)
            self.assertEqual(runner.calls[-1]["prompt"], "custom prompt")
            self.assertEqual(runner.calls[-1]["max_new_tokens"], 5)
            self.assertEqual(runner.calls[-1]["max_length"], 456)
            self.assertEqual(runner.calls[-1]["decoding"], "sample")
            self.assertEqual(runner.calls[-1]["temperature"], 0.7)

            listed = client.get("/api/jobs")
            self.assertEqual(listed.status_code, 200)
            self.assertEqual(listed.json()["jobs"][0]["id"], job_id)

            media = client.get(f"/api/jobs/{job_id}/media")
            self.assertEqual(media.status_code, 200)

            rerun = client.post(f"/api/jobs/{job_id}/rerun", json={"max_new_tokens": 10})
            self.assertEqual(rerun.status_code, 200)
            rerun_id = rerun.json()["id"]
            self.assertNotEqual(rerun_id, job_id)
            rerun_job = {}
            for _ in range(40):
                rerun_job = client.get(f"/api/jobs/{rerun_id}").json()
                if rerun_job["status"] == "waiting_review":
                    break
                time.sleep(0.05)
            self.assertEqual(rerun_job["status"], "waiting_review")
            self.assertEqual(rerun_job["media_name"], "sample.wav")
            self.assertEqual(rerun_job["inference"]["max_new_tokens"], 10)
            self.assertEqual(rerun_job["inference"]["window_seconds"], 2.5)
            self.assertEqual(rerun_job["inference"]["overlap_seconds"], 0.5)
            self.assertEqual(runner.calls[-1]["max_new_tokens"], 10)

            segments = client.get(f"/api/jobs/{job_id}/segments").json()["segments"]
            self.assertEqual(segments[0]["speaker"], "S01")
            segments[0]["text"] = "edited"
            updated = client.put(
                f"/api/jobs/{job_id}/segments",
                json={"segments": segments, "style": {"speaker_names": {"S01": "Alice"}}},
            )
            self.assertEqual(updated.status_code, 200)
            self.assertEqual(updated.json()["segments"][0]["text"], "edited")
            self.assertEqual(client.get(f"/api/jobs/{job_id}").json()["subtitle_style"]["speaker_names"]["S01"], "Alice")

            download = client.get(f"/api/jobs/{job_id}/download?kind=srt")
            self.assertEqual(download.status_code, 200)
            self.assertIn("edited", download.text)
            self.assertIn("Alice: edited", download.text)
            self.assertIn('filename="sample.srt"', download.headers["content-disposition"])
            self.assertNotIn("subtitle.srt", download.headers["content-disposition"])

            class Missing:
                available = False

            with patch("moss_transcribe_diarize.app.jobs.detect_ffmpeg", return_value=Missing()):
                render = client.post(f"/api/jobs/{job_id}/render", json={"style": {}})
            self.assertEqual(render.status_code, 503)
            self.assertEqual(render.json()["code"], "ffmpeg_unavailable")
            self.assertIsInstance(render.json()["detail"], str)

            deleted = client.delete(f"/api/jobs/{job_id}")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(client.get(f"/api/jobs/{job_id}").status_code, 404)

    def test_download_filenames_follow_media_name(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir)
            manager = app.state.manager
            client = TestClient(app)

            job, _ = manager.create_job_for_upload("clip.mp4")
            expected = {
                "json": "clip.json",
                "segments": "clip.json",
                "srt": "clip.srt",
                "ass": "clip.ass",
                "mp4": "clip.mp4",
                "transcript": "clip.txt",
            }
            for kind, filename in expected.items():
                with self.subTest(kind=kind):
                    self.assertEqual(job.download_filename(kind), filename)

            dotted, _ = manager.create_job_for_upload("lecture.v2.mp4")
            self.assertEqual(dotted.download_filename("srt"), "lecture.v2.srt")

            plain, _ = manager.create_job_for_upload("interview")
            self.assertEqual(plain.download_filename("srt"), "interview.srt")

            blank, _ = manager.create_job_for_upload("")
            self.assertEqual(blank.download_filename("srt"), "subtitle.srt")

            traversal, _ = manager.create_job_for_upload(r"C:\fakepath\..\evil\my.talk.mp4")
            self.assertEqual(traversal.download_filename("srt"), "my.talk.srt")

            with self.assertRaises(KeyError):
                job.download_filename("zip")

            job.srt_path.write_text("1\n", encoding="utf-8")
            response = client.get(f"/api/jobs/{job.id}/download?kind=srt")
            self.assertEqual(response.status_code, 200)
            self.assertIn('filename="clip.srt"', response.headers["content-disposition"])
            self.assertNotIn("subtitle.srt", response.headers["content-disposition"])

            unicode_job, _ = manager.create_job_for_upload("11月5日 小李.mp4")
            unicode_job.srt_path.write_text("1\n", encoding="utf-8")
            unicode_response = client.get(f"/api/jobs/{unicode_job.id}/download?kind=srt")
            self.assertEqual(unicode_response.status_code, 200)
            self.assertIn(
                "filename*=utf-8''" + quote("11月5日 小李.srt"),
                unicode_response.headers["content-disposition"],
            )

    def test_running_job_exposes_live_token_progress(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir, max_new_tokens=8)
            runner = BlockingRunner()
            app.state.manager.model_runner = runner
            client = TestClient(app)

            created = client.post(
                "/api/jobs",
                files={"file": ("sample.wav", wav_bytes(), "audio/wav")},
                data={"max_new_tokens": "5"},
            )
            self.assertEqual(created.status_code, 200)
            job_id = created.json()["id"]
            self.assertTrue(runner.started.wait(timeout=2))

            running = client.get(f"/api/jobs/{job_id}").json()
            self.assertEqual(running["status"], "transcribing")
            self.assertEqual(running["usage"]["generated_tokens"], 3)
            self.assertEqual(running["usage"]["max_new_tokens"], 5)
            self.assertGreater(running["usage"]["elapsed_sec"], 0)
            self.assertGreater(running["usage"]["tokens_per_sec"], 0)
            self.assertGreater(running["progress"], 0.4)
            self.assertLess(running["progress"], 0.55)
            self.assertIsNotNone(running["eta_sec"])
            self.assertGreater(running["eta_sec"], 0)

            runner.release.set()
            finished = {}
            for _ in range(40):
                finished = client.get(f"/api/jobs/{job_id}").json()
                if finished["status"] == "waiting_review":
                    break
                time.sleep(0.05)
            self.assertEqual(finished["status"], "waiting_review")
            self.assertIsNone(finished["eta_sec"])
            self.assertEqual(finished["usage"]["generated_tokens"], 5)
            self.assertGreater(finished["usage"]["elapsed_sec"], 0)
            self.assertAlmostEqual(
                finished["usage"]["tokens_per_sec"],
                finished["usage"]["generated_tokens"] / finished["usage"]["elapsed_sec"],
            )

    def test_cancel_queued_job_skips_runner(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir)
            runner = FakeRunner()
            manager = app.state.manager
            manager.model_runner = runner
            client = TestClient(app)

            job, input_path = manager.create_job_for_upload("queued.wav")
            input_path.write_bytes(wav_bytes())
            cancelled = client.post(f"/api/jobs/{job.id}/cancel")

            self.assertEqual(cancelled.status_code, 200)
            self.assertEqual(cancelled.json()["status"], "cancelled")
            self.assertIsNone(cancelled.json()["error"])
            manager.enqueue(job.id)
            manager._queue.join()

            self.assertEqual(runner.calls, [])
            self.assertEqual(client.get(f"/api/jobs/{job.id}").json()["status"], "cancelled")

    def test_cancel_running_job_is_idempotent_and_allows_delete(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir)
            runner = BlockingRunner()
            manager = app.state.manager
            manager.model_runner = runner
            client = TestClient(app)

            created = client.post(
                "/api/jobs",
                files={"file": ("running.wav", wav_bytes(), "audio/wav")},
                data={"max_new_tokens": "5"},
            )
            self.assertEqual(created.status_code, 200)
            job_id = created.json()["id"]
            self.assertTrue(runner.started.wait(timeout=2))
            self.assertEqual(client.get(f"/api/jobs/{job_id}").json()["status"], "transcribing")

            cancelled = client.post(f"/api/jobs/{job_id}/cancel")
            self.assertEqual(cancelled.status_code, 200)
            self.assertEqual(cancelled.json()["status"], "cancelled")
            self.assertIsNone(cancelled.json()["error"])
            repeated = client.post(f"/api/jobs/{job_id}/cancel")
            self.assertEqual(repeated.status_code, 200)
            self.assertEqual(repeated.json()["status"], "cancelled")

            runner.release.set()
            manager._queue.join()
            final = client.get(f"/api/jobs/{job_id}").json()
            self.assertEqual(final["status"], "cancelled")
            self.assertIsNone(final["error"])

            deleted = client.delete(f"/api/jobs/{job_id}")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(client.get(f"/api/jobs/{job_id}").status_code, 404)
            listed = client.get("/api/jobs").json()["jobs"]
            self.assertNotIn(job_id, {job["id"] for job in listed})

    def test_cancel_completed_job_returns_stable_error(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir)
            runner = FakeRunner()
            app.state.manager.model_runner = runner
            client = TestClient(app)

            created = client.post(
                "/api/jobs",
                files={"file": ("completed.wav", wav_bytes(), "audio/wav")},
            )
            job_id = created.json()["id"]
            for _ in range(40):
                job = client.get(f"/api/jobs/{job_id}").json()
                if job["status"] == "waiting_review":
                    break
                time.sleep(0.05)
            self.assertEqual(job["status"], "waiting_review")

            cancelled = client.post(f"/api/jobs/{job_id}/cancel")

            self.assertEqual(cancelled.status_code, 409)
            self.assertEqual(cancelled.json()["code"], "job_not_running")
            self.assertEqual(client.get(f"/api/jobs/{job_id}").json()["status"], "waiting_review")
            missing = client.post("/api/jobs/does-not-exist/cancel")
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(missing.json()["code"], "job_not_found")

    def test_cancel_rendering_job_stays_cancelled(self):
        from types import SimpleNamespace
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir)
            runner = FakeRunner()
            manager = app.state.manager
            manager.model_runner = runner
            client = TestClient(app)
            created = client.post(
                "/api/jobs",
                files={"file": ("render.wav", wav_bytes(), "audio/wav")},
            )
            job_id = created.json()["id"]
            for _ in range(40):
                if client.get(f"/api/jobs/{job_id}").json()["status"] == "waiting_review":
                    break
                time.sleep(0.05)

            render_started = threading.Event()
            render_done = threading.Event()

            def blocking_burn(input_media, ass_path, output_path, *, cancel_token):
                render_started.set()
                try:
                    if not cancel_token.wait(2):
                        raise AssertionError("Render was not cancelled")
                    cancel_token.raise_if_cancelled()
                finally:
                    render_done.set()
                return output_path

            with (
                patch(
                    "moss_transcribe_diarize.app.jobs.detect_ffmpeg",
                    return_value=SimpleNamespace(available=True),
                ),
                patch("moss_transcribe_diarize.app.jobs.has_video_stream", return_value=True),
                patch("moss_transcribe_diarize.app.jobs.burn_ass_subtitles", side_effect=blocking_burn),
            ):
                rendering = client.post(f"/api/jobs/{job_id}/render", json={"style": {}})
                self.assertEqual(rendering.status_code, 200)
                self.assertEqual(rendering.json()["status"], "rendering")
                self.assertTrue(render_started.wait(timeout=2))

                cancelled = client.post(f"/api/jobs/{job_id}/cancel")
                self.assertEqual(cancelled.status_code, 200)
                self.assertEqual(cancelled.json()["status"], "cancelled")
                self.assertIsNone(cancelled.json()["error"])
                self.assertTrue(render_done.wait(timeout=2))

            final = client.get(f"/api/jobs/{job_id}").json()
            self.assertEqual(final["status"], "cancelled")
            self.assertIsNone(final["error"])

    def test_invalid_window_settings_are_rejected(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(model_path="fake-model", runs_dir=tmpdir)
            client = TestClient(app)
            for window, overlap, code in [
                ("0", "0", "invalid_window_seconds"),
                ("10", "10", "invalid_overlap_seconds"),
                ("10", "-1", "invalid_overlap_seconds"),
                ("10", "5.1", "invalid_overlap_seconds"),
            ]:
                with self.subTest(window=window, overlap=overlap):
                    response = client.post(
                        "/api/jobs",
                        files={"file": ("sample.wav", wav_bytes(), "audio/wav")},
                        data={"window_seconds": window, "overlap_seconds": overlap},
                    )
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json()["code"], code)

    def test_legacy_job_inherits_current_defaults_and_orphaned_workdir_is_removed(self):
        from moss_transcribe_diarize.app.jobs import JobManager

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = JobManager(
                tmpdir,
                FakeRunner(),
                prompt="prompt",
                max_length=131072,
                max_new_tokens=16,
                window_seconds=60,
                overlap_seconds=10,
            )
            job, _ = manager.create_job_for_upload("legacy.wav")
            data = json.loads(job.job_path.read_text(encoding="utf-8"))
            data["status"] = "transcribing"
            for key in ("window_seconds", "overlap_seconds"):
                data.pop(key, None)
                data["inference"].pop(key, None)
            outside = Path(tmpdir) / "outside"
            victim = outside / "mtd-longform-victim"
            victim.mkdir(parents=True)
            (victim / "do-not-delete.txt").write_text("keep", encoding="utf-8")
            data["job_dir"] = str(outside)
            job.job_path.write_text(json.dumps(data), encoding="utf-8")
            leftover = Path(job.job_dir) / "mtd-longform-crashed"
            leftover.mkdir()
            (leftover / "canonical.wav").write_bytes(b"partial")

            reloaded = JobManager(
                tmpdir,
                FakeRunner(),
                prompt="prompt",
                max_length=131072,
                max_new_tokens=16,
                window_seconds=60,
                overlap_seconds=10,
            ).get_job(job.id)
            self.assertEqual(reloaded.status, "failed")
            self.assertEqual(reloaded.window_seconds, 60)
            self.assertEqual(reloaded.overlap_seconds, 10)
            self.assertFalse(leftover.exists())
            self.assertTrue((victim / "do-not-delete.txt").exists())


if __name__ == "__main__":
    unittest.main()
