from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

from moss_transcribe_diarize.app.model_runner import TranscriptionResult
from moss_transcribe_diarize.longform.audio import copy_audio_range, decode_audio_to_wav
from moss_transcribe_diarize.longform.merge import WindowTranscript, assemble_window_transcripts
from moss_transcribe_diarize.longform.service import LongformError, LongformOptions, LongformTranscriber
from moss_transcribe_diarize.transcript_parser import TranscriptSegment, TranscriptStreamParser


def make_wav(path: str | Path, seconds: float, *, rate: int = 16000) -> Path:
    path = Path(path)
    frames = int(round(seconds * rate))
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        block = b"\x01\x00" * 4096
        remaining = frames
        while remaining:
            count = min(remaining, 4096)
            writer.writeframesraw(block[: count * 2])
            remaining -= count
    return path


class FakeWindowRunner:
    model_path = "fake"

    def __init__(self, responder=None):
        self.calls = []
        self.responder = responder

    def transcribe(self, audio_path, **kwargs):
        with wave.open(str(audio_path), "rb") as reader:
            duration = reader.getnframes() / float(reader.getframerate())
        self.calls.append((duration, kwargs))
        callback = kwargs.get("status_callback")
        if callback:
            callback("transcribing", 0.5, 1)
        if self.responder is not None:
            result = self.responder(duration, len(self.calls), kwargs)
            if result is not None:
                return result
        return TranscriptionResult(
            text="[0.1][S01]same[0.4]",
            prompt_len=10,
            generated_tokens=2,
            elapsed_sec=0.01,
            model="fake",
            audio=str(audio_path),
            decoding="greedy",
            temperature=None,
            finish_reason="stop",
        )


def result(text: str, *, finish: str = "stop", generated: int = 2) -> TranscriptionResult:
    return TranscriptionResult(
        text=text,
        prompt_len=10,
        generated_tokens=generated,
        elapsed_sec=0.01,
        model="fake",
        audio="window.wav",
        decoding="greedy",
        temperature=None,
        finish_reason=finish,
    )


class AudioSpoolTest(unittest.TestCase):
    def test_decodes_and_slices_by_exact_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = make_wav(Path(tmp) / "input.wav", 1.5)
            spool = decode_audio_to_wav(source, Path(tmp) / "canonical.wav")
            self.assertEqual(spool.frames, 24000)
            window = copy_audio_range(spool.path, Path(tmp) / "window.wav", 2000, 10000)
            with wave.open(str(window), "rb") as reader:
                self.assertEqual(reader.getnframes(), 8000)
                self.assertEqual(reader.getframerate(), 16000)
                self.assertEqual(reader.getnchannels(), 1)

    def test_missing_media_is_a_decode_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception):
                decode_audio_to_wav(Path(tmp) / "missing.wav", Path(tmp) / "out.wav")


class LongformServiceTest(unittest.TestCase):
    def test_each_call_is_bounded_and_offsets_are_global(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = make_wav(Path(tmp) / "input.wav", 3.0)
            runner = FakeWindowRunner()
            service = LongformTranscriber(
                runner,
                options=LongformOptions(window_seconds=1.2, overlap_seconds=0.4),
                workspace=tmp,
            )
            events = []
            transcribed = service.transcribe(
                source, status_callback=lambda status, progress, tokens: events.append((status, progress))
            )
            self.assertTrue(runner.calls)
            self.assertTrue(all(duration <= 1.2 + 0.001 for duration, _ in runner.calls))
            self.assertEqual(transcribed.windows_total, 4)
            self.assertEqual(transcribed.windows_completed, 4)
            self.assertIn("same", transcribed.text)
            progresses = [progress for _status, progress in events]
            self.assertEqual(progresses, sorted(progresses))
            self.assertEqual(events[0][0], "preparing_audio")
            self.assertEqual(events[-1][0], "merging")
            self.assertEqual(list(Path(tmp).glob("mtd-longform-*")), [])

    def test_length_limited_window_is_split_and_discarded(self):
        def responder(duration, call, kwargs):
            if call == 1:
                return result("[0.1][S01]TRUNCATED[0.7]", finish="length", generated=4)
            return result("[0.05][S01]kept[0.25]")

        with tempfile.TemporaryDirectory() as tmp:
            source = make_wav(Path(tmp) / "input.wav", 1.0)
            runner = FakeWindowRunner(responder)
            service = LongformTranscriber(
                runner,
                options=LongformOptions(window_seconds=0.8, overlap_seconds=0.2, max_new_tokens=4),
                workspace=tmp,
            )
            service.minimum_split_seconds = 0.1
            transcribed = service.transcribe(source)
            self.assertNotIn("TRUNCATED", transcribed.text)
            self.assertGreaterEqual(transcribed.text.count("kept"), 2)
            self.assertEqual(transcribed.windows_total, 3)
            self.assertEqual(transcribed.attempts, 4)
            self.assertTrue(all(duration <= 0.8 + 0.001 for duration, _ in runner.calls))

    def test_truncated_tiny_window_fails_instead_of_returning_partial_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = make_wav(Path(tmp) / "input.wav", 0.2)
            runner = FakeWindowRunner(lambda *_: result("[0][S01]partial[0.1]", finish="length", generated=4))
            service = LongformTranscriber(
                runner,
                options=LongformOptions(window_seconds=1.0, overlap_seconds=0.2, max_new_tokens=4),
                workspace=tmp,
            )
            with self.assertRaises(LongformError):
                service.transcribe(source)

    def test_invalid_output_gets_one_retry(self):
        def responder(duration, call, kwargs):
            return result("not a timed transcript") if call == 1 else result("[0.1][S01]ok[0.2]")

        with tempfile.TemporaryDirectory() as tmp:
            source = make_wav(Path(tmp) / "input.wav", 1.5)
            runner = FakeWindowRunner(responder)
            service = LongformTranscriber(
                runner,
                options=LongformOptions(window_seconds=1.0, overlap_seconds=0.2),
                workspace=tmp,
            )
            transcribed = service.transcribe(source)
            self.assertGreater(transcribed.attempts, transcribed.windows_total)
            self.assertIn("ok", transcribed.text)


class MergeTest(unittest.TestCase):
    @staticmethod
    def window(index, start, end, segments, media_end=300):
        return WindowTranscript(
            index=index,
            start=start,
            end=end,
            media_end=media_end,
            segments=tuple(
                TranscriptSegment(start=item[0], end=item[1], speaker=item[2], text=item[3])
                for item in segments
            ),
        )

    def test_duplicate_view_is_emitted_once_and_complete_view_wins(self):
        first = self.window(
            0,
            0,
            180,
            [(160, 179.9, "S01", "a sentence crossing the seam")],
        )
        second = self.window(
            1,
            150,
            330,
            [(10, 32, "S01", "a sentence crossing the seam")],
        )
        merged = assemble_window_transcripts([first, second])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].start, 160)
        self.assertEqual(merged[0].end, 182)

    def test_local_speaker_labels_are_aligned_through_evidence(self):
        first = self.window(
            0,
            0,
            180,
            [(10, 12, "S01", "alpha"), (20, 22, "S02", "beta"), (165, 170, "S01", "alpha bridge"), (170, 175, "S02", "beta bridge")],
        )
        second = self.window(
            1,
            150,
            330,
            [(15, 20, "S02", "alpha bridge"), (22, 27, "S01", "beta bridge"), (45, 47, "S01", "later beta speaking"), (60, 62, "S02", "later alpha speaking")],
        )
        merged = assemble_window_transcripts([first, second])
        by_text = {segment.text: segment.speaker for segment in merged}
        self.assertEqual(by_text["alpha"], by_text["alpha bridge"])
        self.assertEqual(by_text["beta"], by_text["beta bridge"])
        self.assertNotEqual(by_text["alpha"], by_text["beta"])
        self.assertEqual(by_text["later alpha speaking"], by_text["alpha"])
        self.assertEqual(by_text["later beta speaking"], by_text["beta"])

    def test_no_overlap_evidence_never_merges_same_named_local_labels(self):
        first = self.window(0, 0, 5, [(1, 2, "S01", "first sentence")], media_end=8)
        second = self.window(1, 4, 8, [(1, 2, "S01", "second sentence")], media_end=8)
        merged = assemble_window_transcripts([first, second])
        self.assertEqual(len({segment.speaker for segment in merged}), 2)

    def test_offsets_are_applied_to_every_window(self):
        first = self.window(0, 0, 5, [(1, 2, "S01", "first")], media_end=8)
        second = self.window(1, 4, 8, [(1, 2, "S01", "second")], media_end=8)
        merged = assemble_window_transcripts([first, second])
        self.assertEqual([(segment.start, segment.end) for segment in merged], [(1, 2), (5, 6)])

    def test_overlapping_partial_sentences_are_stitched_without_duplicate_words(self):
        first = self.window(
            0,
            0,
            4.0,
            [(0.48, 4.0, "S01", "He hoped there would be stew for dinner, turnips and carrots and.")],
            media_end=6.085,
        )
        second = self.window(
            1,
            2.145,
            6.145,
            [(0.0, 3.94, "S01", "Turnips and carrots and bruised potatoes and fat mutton.")],
            media_end=6.085,
        )
        merged = assemble_window_transcripts([first, second])
        self.assertEqual(len(merged), 2)
        self.assertEqual({segment.speaker for segment in merged}, {"S01"})
        combined = " ".join(segment.text for segment in merged)
        self.assertEqual(combined.lower().count("turnips and carrots and"), 1)
        self.assertIn("bruised potatoes", combined)
        self.assertEqual(merged[1].start, merged[0].end)


class BoundaryParserTest(unittest.TestCase):
    def test_only_longform_close_accepts_a_missing_end_timestamp(self):
        text = "[0.48][S01] He hoped there would be stew"
        strict = TranscriptStreamParser()
        strict.feed(text)
        self.assertEqual(strict.close(), [])
        tolerant = TranscriptStreamParser()
        self.assertEqual(tolerant.feed(text), [])
        closed = tolerant.close(allow_incomplete_end=True, end_time=4.0)
        self.assertEqual(len(closed), 1)
        self.assertEqual((closed[0].start, closed[0].end), (0.48, 4.0))
        self.assertTrue(closed[0].text.endswith("stew"))


if __name__ == "__main__":
    unittest.main()
