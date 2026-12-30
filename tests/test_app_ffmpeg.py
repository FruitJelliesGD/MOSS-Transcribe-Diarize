from __future__ import annotations

import unittest
from unittest.mock import patch

from moss_transcribe_diarize.app.ffmpeg import detect_ffmpeg, has_video_stream, probe_video_size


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
