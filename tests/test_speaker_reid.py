from __future__ import annotations

import logging
import math
import re
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from moss_transcribe_diarize.app.model_runner import TranscriptionResult
from moss_transcribe_diarize.app.jobs import JobManager, JobManagerError, JobRecord
from moss_transcribe_diarize.longform import (
    LongformOptions,
    LongformTranscriber,
    MfccVoiceEmbedder,
    SpeakerReidConfig,
    SpeakerReidentifier,
    VoiceFeatures,
    assemble_window_transcripts_detailed,
)
from moss_transcribe_diarize.longform.audio import read_audio_range
from moss_transcribe_diarize.transcript_parser import TranscriptSegment
from moss_transcribe_diarize.longform.merge import WindowTranscript


def make_tones_wav(
    path: str | Path,
    duration: float,
    tones: list[tuple[float, float, float]],
) -> Path:
    path = Path(path)
    rate = 16000
    frames = int(round(duration * rate))
    data = np.zeros(frames, dtype=np.float32)
    for start, end, frequency in tones:
        begin = max(0, int(round(start * rate)))
        finish = min(frames, int(round(end * rate)))
        if finish <= begin:
            continue
        timeline = np.arange(finish - begin, dtype=np.float64) / rate
        data[begin:finish] = 0.25 * np.sin(2.0 * math.pi * frequency * timeline)
    pcm = np.round(data * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(pcm.tobytes())
    return path


class ToneEmbedder:
    """Deterministic test embedder: a 220 Hz tone is speaker A, 440 Hz is B."""

    def embed(self, samples, sampling_rate):
        samples = np.asarray(samples, dtype=np.float64)
        if samples.size < 640:
            return None
        spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
        frequencies = np.fft.rfftfreq(samples.size, d=1.0 / sampling_rate)
        spectrum[0] = 0.0
        peak = float(frequencies[int(spectrum.argmax())])
        if abs(peak - 220.0) <= 25.0:
            return np.array([1.0, 0.0])
        if abs(peak - 440.0) <= 25.0:
            return np.array([0.0, 1.0])
        return None


class BrokenEmbedder:
    def embed(self, samples, sampling_rate):
        raise RuntimeError("voiceprint backend unavailable")


class ScriptedWindowRunner:
    model_path = "fake"

    def __init__(self, texts: list[str]):
        self.texts = list(texts)
        self.calls: list[str] = []

    def transcribe(self, audio_path, **kwargs):
        index = len(self.calls)
        self.calls.append(str(audio_path))
        callback = kwargs.get("status_callback")
        if callback:
            callback("transcribing", 0.5, 1)
        text = self.texts[min(index, len(self.texts) - 1)]
        return TranscriptionResult(
            text=f"[0.5][S01]{text}[2.1]",
            prompt_len=10,
            generated_tokens=2,
            elapsed_sec=0.01,
            model="fake",
            audio=str(audio_path),
            decoding="greedy",
            temperature=None,
            finish_reason="stop",
        )


def segment(start: float, end: float, speaker: str, text: str) -> TranscriptSegment:
    return TranscriptSegment(start=start, end=end, speaker=speaker, text=text)


class AudioRangeTest(unittest.TestCase):
    def test_reads_a_bounded_float_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            spool = make_tones_wav(Path(tmp) / "spool.wav", 1.0, [(0.0, 1.0, 220.0)])
            samples = read_audio_range(spool, 1600, 3200)
            self.assertEqual(samples.dtype, np.float32)
            self.assertEqual(samples.size, 1600)
            self.assertLessEqual(float(np.max(np.abs(samples))), 0.26)
            limited = read_audio_range(spool, 1600, 3200, max_frames=100)
            self.assertEqual(limited.size, 100)
            self.assertEqual(read_audio_range(spool, 20000, 30000).size, 0)


class SpeakerReidentifierTest(unittest.TestCase):
    def test_same_voice_is_merged_across_non_adjacent_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            spool = make_tones_wav(
                Path(tmp) / "spool.wav",
                3.2,
                [(0.2, 0.8, 220.0), (1.2, 1.8, 440.0), (2.2, 2.8, 220.0)],
            )
            reid = SpeakerReidentifier(
                ToneEmbedder(),
                SpeakerReidConfig(min_speech_seconds=0.2, similarity_threshold=0.9),
            )
            for index, start in enumerate((0.0, 1.0, 2.0)):
                reid.register_window(
                    f"w{index}",
                    [segment(0.2, 0.8, "S01", f"text {index}")],
                    spool,
                    window_start=start,
                )
            aliases = reid.aliases()
            self.assertEqual(aliases[("w0", "S01")], aliases[("w2", "S01")])
            self.assertNotEqual(aliases[("w0", "S01")], aliases[("w1", "S01")])
            stats = reid.stats()
            self.assertEqual(stats.voiceprints, 3)
            self.assertEqual(stats.skipped, 0)
            self.assertEqual(stats.clusters, 2)
            self.assertEqual(stats.merged_voiceprints, 1)
            self.assertEqual(stats.windows, 3)
            self.assertEqual(stats.metric, "cosine")

    def test_two_local_speakers_in_one_window_are_never_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            spool = make_tones_wav(Path(tmp) / "spool.wav", 1.0, [(0.0, 1.0, 220.0)])
            reid = SpeakerReidentifier(
                ToneEmbedder(),
                SpeakerReidConfig(min_speech_seconds=0.2, similarity_threshold=0.9),
            )
            aliases = reid.register_window(
                "w0",
                [
                    segment(0.0, 0.45, "S01", "first local speaker"),
                    segment(0.5, 0.95, "S02", "second local speaker"),
                ],
                spool,
            )
            self.assertNotEqual(aliases["S01"], aliases["S02"])
            stats = reid.stats()
            self.assertEqual(stats.voiceprints, 2)
            self.assertEqual(stats.clusters, 2)

    def test_short_speakers_are_left_unmerged(self):
        with tempfile.TemporaryDirectory() as tmp:
            spool = make_tones_wav(
                Path(tmp) / "spool.wav",
                3.0,
                [(0.2, 0.6, 220.0), (1.2, 1.6, 220.0), (2.2, 2.6, 220.0)],
            )
            reid = SpeakerReidentifier(
                ToneEmbedder(),
                SpeakerReidConfig(min_speech_seconds=1.0, similarity_threshold=0.9),
            )
            for index, start in enumerate((0.0, 1.0, 2.0)):
                reid.register_window(
                    f"w{index}",
                    [segment(0.2, 0.6, "S01", "brief")],
                    spool,
                    window_start=start,
                )
            aliases = reid.aliases()
            self.assertEqual(len(set(aliases.values())), 3)
            stats = reid.stats()
            self.assertEqual(stats.voiceprints, 0)
            self.assertEqual(stats.skipped, 3)

    def test_reregistering_a_window_replaces_its_voiceprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            spool = make_tones_wav(
                Path(tmp) / "spool.wav", 2.0, [(0.1, 0.7, 220.0), (1.1, 1.7, 440.0)]
            )
            reid = SpeakerReidentifier(
                ToneEmbedder(),
                SpeakerReidConfig(min_speech_seconds=0.2, similarity_threshold=0.9),
            )
            reid.register_window(
                "w0", [segment(0.1, 0.7, "S01", "first pass")], spool
            )
            reid.register_window(
                "w0", [segment(1.1, 1.7, "S01", "second pass")], spool
            )
            reid.register_window(
                "w1", [segment(0.1, 0.7, "S01", "other")], spool, window_start=0.0
            )
            stats = reid.stats()
            self.assertEqual(stats.voiceprints, 2)
            self.assertEqual(reid.window_count, 2)

    def test_default_embedder_produces_whitening_features(self):
        embedder = MfccVoiceEmbedder()
        timeline = np.arange(16000 * 2, dtype=np.float32) / 16000.0
        voice = (
            0.35 * np.sin(2 * np.pi * 140.0 * timeline)
            + 0.20 * np.sin(2 * np.pi * 420.0 * timeline)
            + 0.10 * np.sin(2 * np.pi * 980.0 * timeline)
        ).astype(np.float32)
        features = embedder.embed(voice, 16000)
        self.assertIsInstance(features, VoiceFeatures)
        assert features is not None
        self.assertEqual(features.embedding.shape, (16,))
        self.assertEqual(features.scatter.shape, (16, 16))
        self.assertGreater(features.frames, 50)
        self.assertTrue(np.all(np.isfinite(features.embedding)))
        self.assertTrue(np.all(np.isfinite(features.scatter)))

    def test_silence_has_no_voiceprint(self):
        embedder = MfccVoiceEmbedder()
        self.assertIsNone(embedder.embed(np.zeros(32000, dtype=np.float32), 16000))


class MergeAliasTest(unittest.TestCase):
    @staticmethod
    def window(index, start, end, items, media_end=10.0):
        return WindowTranscript(
            index=index,
            start=start,
            end=end,
            media_end=media_end,
            segments=tuple(items),
        )

    def test_aliases_merge_non_adjacent_identities(self):
        windows = [
            self.window(0, 0.0, 3.0, [segment(0.5, 2.1, "S01", "alpha one")]),
            self.window(1, 2.5, 5.5, [segment(0.5, 2.1, "S01", "beta two")]),
            self.window(2, 5.0, 8.0, [segment(0.5, 2.1, "S01", "gamma three")]),
        ]
        result = assemble_window_transcripts_detailed(
            windows,
            speaker_aliases={(0, "S01"): 7, (1, "S01"): 8, (2, "S01"): 7},
        )
        speakers = {item.text: item.speaker for item in result.segments}
        self.assertEqual(speakers["alpha one"], speakers["gamma three"])
        self.assertNotEqual(speakers["alpha one"], speakers["beta two"])
        self.assertEqual(len(set(speakers.values())), 2)
        self.assertEqual(result.stats.speakers_before_reid, 3)
        self.assertEqual(result.stats.speakers_after_reid, 2)
        self.assertEqual(result.stats.reid_links_applied, 1)
        self.assertEqual(result.stats.reid_links_rejected, 0)

    def test_alias_cannot_collapse_two_speakers_from_one_window(self):
        windows = [
            self.window(
                0,
                0.0,
                8.0,
                [
                    segment(0.5, 1.5, "S01", "one speaker"),
                    segment(4.0, 5.0, "S02", "another speaker"),
                ],
            ),
            self.window(1, 8.0, 12.0, [segment(0.5, 1.5, "S01", "later")], media_end=12.0),
        ]
        result = assemble_window_transcripts_detailed(
            windows,
            speaker_aliases={(0, "S01"): 1, (0, "S02"): 1, (1, "S01"): 1},
        )
        speakers = {item.text: item.speaker for item in result.segments}
        self.assertNotEqual(speakers["one speaker"], speakers["another speaker"])
        self.assertEqual(speakers["later"], speakers["one speaker"])
        self.assertEqual(len(set(speakers.values())), 2)
        self.assertEqual(result.stats.speakers_before_reid, 3)
        self.assertEqual(result.stats.speakers_after_reid, 2)
        self.assertEqual(result.stats.reid_links_rejected, 1)

    def test_without_aliases_counts_are_unchanged(self):
        windows = [
            self.window(0, 0.0, 5.0, [segment(0.5, 1.5, "S01", "alpha")], media_end=8.0),
            self.window(1, 4.0, 8.0, [segment(0.5, 1.5, "S01", "beta")], media_end=8.0),
        ]
        result = assemble_window_transcripts_detailed(windows)
        self.assertEqual(result.stats.speakers_before_reid, 2)
        self.assertEqual(result.stats.speakers_after_reid, 2)
        self.assertEqual(result.stats.reid_links_applied, 0)


class LongformSpeakerReidTest(unittest.TestCase):
    TEXTS = ["first window words", "middle window words", "last window words"]

    def make_media(self, tmp: str) -> Path:
        # Three non-overlapping speaker turns: A, B, A. The window plan is
        # [0,3], [2.5,5.5], [5,8], so each local window segment covers a tone.
        return make_tones_wav(
            Path(tmp) / "input.wav",
            8.0,
            [(0.5, 2.1, 220.0), (3.0, 4.6, 440.0), (5.5, 7.1, 220.0)],
        )

    def test_reid_runs_automatically_after_each_window_and_merges_speakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = self.make_media(tmp)
            runner = ScriptedWindowRunner(self.TEXTS)
            service = LongformTranscriber(
                runner,
                options=LongformOptions(
                    window_seconds=3.0,
                    overlap_seconds=0.5,
                    speaker_reid=True,
                    speaker_reid_threshold=0.9,
                ),
                workspace=tmp,
                speaker_embedder=ToneEmbedder(),
            )
            events = []
            result = service.transcribe(
                media,
                status_callback=lambda status, progress, tokens: events.append((status, progress)),
            )
            self.assertEqual(result.windows_total, 3)
            statuses = [status for status, _progress in events]
            self.assertIn("reidentifying", statuses)
            self.assertEqual(statuses[0], "preparing_audio")
            self.assertEqual(statuses[-1], "merging")
            progresses = [progress for _status, progress in events]
            self.assertEqual(progresses, sorted(progresses))
            self.assertEqual(result.speakers_before_reid, 3)
            self.assertEqual(result.speakers_after_reid, 2)
            self.assertEqual(result.speaker_voiceprints, 3)
            self.assertEqual(result.speaker_voiceprints_skipped, 0)
            self.assertEqual(len(set(re.findall(r"\[(S\d+)\]", result.text))), 2)
            speakers = {
                text: re.search(r"\[(S\d+)\]" + text, result.text).group(1)
                for text in self.TEXTS
            }
            self.assertEqual(speakers[self.TEXTS[0]], speakers[self.TEXTS[2]])
            self.assertNotEqual(speakers[self.TEXTS[0]], speakers[self.TEXTS[1]])

    def test_reid_is_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = self.make_media(tmp)
            runner = ScriptedWindowRunner(self.TEXTS)
            self.assertFalse(LongformOptions().speaker_reid)
            service = LongformTranscriber(
                runner,
                options=LongformOptions(
                    window_seconds=3.0,
                    overlap_seconds=0.5,
                ),
                workspace=tmp,
                speaker_embedder=ToneEmbedder(),
            )
            events = []
            result = service.transcribe(
                media,
                status_callback=lambda status, progress, tokens: events.append((status, progress)),
            )
            self.assertNotIn("reidentifying", [status for status, _progress in events])
            self.assertEqual(result.speakers_before_reid, 3)
            self.assertEqual(result.speakers_after_reid, 3)
            self.assertEqual(result.speaker_voiceprints, 0)
            self.assertEqual(len(set(re.findall(r"\[(S\d+)\]", result.text))), 3)

    def test_embedder_failure_does_not_fail_the_transcription(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = self.make_media(tmp)
            runner = ScriptedWindowRunner(self.TEXTS)
            service = LongformTranscriber(
                runner,
                options=LongformOptions(
                    window_seconds=3.0,
                    overlap_seconds=0.5,
                    speaker_reid=True,
                ),
                workspace=tmp,
                speaker_embedder=BrokenEmbedder(),
            )
            with self.assertLogs(
                "moss_transcribe_diarize.longform.service", level=logging.WARNING
            ):
                result = service.transcribe(media)
            self.assertEqual(result.windows_total, 3)
            self.assertEqual(result.speakers_before_reid, 3)
            self.assertEqual(result.speakers_after_reid, 3)
            self.assertEqual(result.speaker_voiceprints, 0)

    def test_invalid_threshold_is_rejected(self):
        for threshold in (0.0, 1.0, -0.1, 1.1, float("nan")):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    LongformOptions(speaker_reid_threshold=threshold)


class DummyModelRunner:
    model_path = "fake-model"


class JobSpeakerReidOptionTest(unittest.TestCase):
    def test_job_persists_reid_options_and_rejects_invalid_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = JobManager(
                tmp,
                DummyModelRunner(),
                prompt="prompt",
                max_length=131072,
                max_new_tokens=16,
                speaker_reid_threshold=0.6,
            )
            job, _ = manager.create_job_for_upload("sample.wav")
            self.assertFalse(job.speaker_reid)
            self.assertEqual(job.speaker_reid_threshold, 0.6)
            data = job.to_dict()
            self.assertFalse(data["inference"]["speaker_reid"])
            self.assertEqual(data["inference"]["speaker_reid_threshold"], 0.6)
            self.assertIn("speakers_before_reid", data["usage"])

            reloaded = JobRecord.from_dict(
                json.loads(job.job_path.read_text(encoding="utf-8"))
            )
            self.assertFalse(reloaded.speaker_reid)
            self.assertEqual(reloaded.speaker_reid_threshold, 0.6)

            with self.assertRaises(JobManagerError) as raised:
                manager.create_job_for_upload(
                    "other.wav", speaker_reid_threshold=1.0
                )
            self.assertEqual(raised.exception.code, "invalid_speaker_reid_threshold")

            enabled, _ = manager.create_job_for_upload(
                "enabled.wav", speaker_reid=True
            )
            self.assertTrue(enabled.speaker_reid)
            self.assertTrue(enabled.to_dict()["inference"]["speaker_reid"])


if __name__ == "__main__":
    unittest.main()
