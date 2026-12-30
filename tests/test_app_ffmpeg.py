from __future__ import annotations

import unittest
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from moss_transcribe_diarize.app.ffmpeg import (
    FFmpegAvailability,
    burn_ass_subtitles,
    detect_ffmpeg,
    has_video_stream,
    probe_video_size,
)
from moss_transcribe_diarize.cancellation import CancellationToken, TaskCancelled


class FFmpegTest(unittest.TestCase):
    def test_detect_ffmpeg_reports_missing_tools(self):
        with patch("shutil.which", return_value=None):
            availability = detect_ffmpeg()

        self.assertFalse(availability.available)
        self.assertEqual(availability.to_dict()["available"], False)

    def test_probe_video_size_returns_default_without_ffprobe(self):
        with patch("moss_transcribe_diarize.app.ffmpeg.detect_ffmpeg") as mocked:
            mocked.return_value.ffprobe = None
            self.assertEqual(probe_video_size("missing.mp4"), (1920, 1080))

    def test_burn_subtitles_terminates_ffmpeg_when_cancelled(self):
        cancel_token = CancellationToken()

        class FakeProcess:
            def __init__(self):
                self.returncode = None
                self.communicate_calls = 0
                self.terminated = False
                self.killed = False

            def communicate(self, timeout=None):
                self.communicate_calls += 1
                if self.communicate_calls == 1:
                    cancel_token.cancel()
                    raise subprocess.TimeoutExpired("ffmpeg", timeout)
                self.returncode = -15
                return "", ""

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

        process = FakeProcess()
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_media = root / "input.mp4"
            ass_path = root / "subtitle.ass"
            output_path = root / "output.mp4"
            input_media.write_bytes(b"input")
            ass_path.write_text("subtitle", encoding="utf-8")
            output_path.write_bytes(b"partial")

            with (
                patch(
                    "moss_transcribe_diarize.app.ffmpeg.detect_ffmpeg",
                    return_value=FFmpegAvailability("ffmpeg", "ffprobe"),
                ),
                patch("moss_transcribe_diarize.app.ffmpeg.subprocess.Popen", return_value=process),
            ):
                with self.assertRaises(TaskCancelled):
                    burn_ass_subtitles(
                        input_media,
                        ass_path,
                        output_path,
                        cancel_token=cancel_token,
                    )

            self.assertTrue(process.terminated)
            self.assertFalse(process.killed)
            self.assertFalse(output_path.exists())

    def test_has_video_stream_ignores_attached_artwork(self):
        media = {
            "streams": [
                {"codec_type": "audio"},
                {"codec_type": "video", "disposition": {"attached_pic": 1}},
            ]
        }
        with patch("moss_transcribe_diarize.app.ffmpeg.probe_media", return_value=media):
            self.assertIs(has_video_stream("song.mp3"), False)

    def test_has_video_stream_is_unknown_when_probe_fails(self):
        with patch("moss_transcribe_diarize.app.ffmpeg.probe_media", side_effect=RuntimeError("missing ffprobe")):
            self.assertIsNone(has_video_stream("clip.mp4"))


if __name__ == "__main__":
    unittest.main()
