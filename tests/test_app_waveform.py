from __future__ import annotations

import importlib.util
import io
import math
import tempfile
import unittest
import wave
from pathlib import Path

from moss_transcribe_diarize.app.waveform import WAVEFORM_BUCKETS, compute_waveform


FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None


def waveform_wav_bytes(seconds: float = 1.0, *, rate: int = 16000) -> bytes:
    """A short tone in the first half and silence in the second half."""
    frames = int(seconds * rate)
    samples = []
    for index in range(frames):
        value = 0
        if index < frames // 2:
            value = int(20000 * math.sin(2 * math.pi * 440 * index / rate))
        samples.append(int(value).to_bytes(2, "little", signed=True))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"".join(samples))
    return buffer.getvalue()


class WaveformTest(unittest.TestCase):
    def test_compute_waveform_tracks_audio_position(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "tone.wav"
            source.write_bytes(waveform_wav_bytes())

            data = compute_waveform(source)

        self.assertEqual(data["buckets"], WAVEFORM_BUCKETS)
        self.assertEqual(len(data["peaks"]), WAVEFORM_BUCKETS)
        self.assertAlmostEqual(data["duration"], 1.0, delta=0.05)
        self.assertAlmostEqual(max(data["peaks"]), 1.0, places=3)
        first_quarter = data["peaks"][: WAVEFORM_BUCKETS // 4]
        second_half = data["peaks"][WAVEFORM_BUCKETS // 2 + 100 :]
        self.assertGreater(max(first_quarter), 0.5)
        self.assertLess(max(second_half), 0.05)

    def test_compute_waveform_rejects_missing_and_invalid_media(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing.wav"
            with self.assertRaises(Exception):
                compute_waveform(missing)
            broken = Path(tmpdir) / "broken.wav"
            broken.write_bytes(b"not audio")
            with self.assertRaises(Exception):
                compute_waveform(broken)


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi is not installed")
class WaveformApiTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from moss_transcribe_diarize.app.server import create_app

        self.temp_dir = tempfile.TemporaryDirectory()
        self.app = create_app(model_path="fake-model", runs_dir=self.temp_dir.name)
        self.manager = self.app.state.manager
        self.client = TestClient(self.app)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_waveform_endpoint_returns_and_caches_peaks(self):
        job, input_path = self.manager.create_job_for_upload("tone.wav")
        input_path.write_bytes(waveform_wav_bytes())

        response = self.client.get(f"/api/jobs/{job.id}/waveform")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["buckets"], WAVEFORM_BUCKETS)
        self.assertEqual(len(payload["peaks"]), WAVEFORM_BUCKETS)
        self.assertAlmostEqual(payload["duration"], 1.0, delta=0.05)
        self.assertAlmostEqual(max(payload["peaks"]), 1.0, places=3)
        cache_path = Path(job.job_dir) / "waveform.json"
        self.assertTrue(cache_path.is_file())
        first_cache = cache_path.read_text(encoding="utf-8")

        cached = self.client.get(f"/api/jobs/{job.id}/waveform")
        self.assertEqual(cached.status_code, 200)
        self.assertEqual(cached.json(), payload)
        self.assertEqual(cache_path.read_text(encoding="utf-8"), first_cache)

    def test_waveform_errors_include_stable_codes(self):
        missing_job = self.client.get("/api/jobs/not-found/waveform")
        self.assertEqual(missing_job.status_code, 404)
        self.assertEqual(missing_job.json()["code"], "job_not_found")

        missing_media, _input_path = self.manager.create_job_for_upload("missing.wav")
        response = self.client.get(f"/api/jobs/{missing_media.id}/waveform")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["code"], "media_missing")

        broken, broken_path = self.manager.create_job_for_upload("broken.wav")
        broken_path.write_bytes(b"not audio")
        response = self.client.get(f"/api/jobs/{broken.id}/waveform")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "waveform_unavailable")


if __name__ == "__main__":
    unittest.main()
