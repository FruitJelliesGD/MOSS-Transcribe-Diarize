from __future__ import annotations

import io
import json
import tempfile
import unittest
import wave

from moss_transcribe_diarize.app.model_runner import TranscriptionResult
from moss_transcribe_diarize.subtitle import (
    DEFAULT_MAX_CHARS,
    SubtitleSegment,
    normalize_subtitle_text,
    segment_subtitles,
    split_subtitle_text,
)


UNPUNCTUATED_LONG_TEXT = "这是一个没有任何标点符号而且非常非常长的句子我们需要把它自然地切分成多行字幕"


def wav_bytes(seconds: float = 22.0, *, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframesraw(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


class SplitSubtitleTextTest(unittest.TestCase):
    def assert_preserves_text(self, original: str, chunks: list[str]) -> None:
        self.assertEqual(
            "".join("".join(chunk.split()) for chunk in chunks),
            "".join("".join(original.split())),
        )

    def assert_valid_lines(self, chunks: list[str], max_chars: int) -> None:
        self.assertTrue(chunks)
        for chunk in chunks:
            with self.subTest(chunk=chunk):
                self.assertTrue(chunk)
                self.assertEqual(len(chunk), len(chunk.strip()))
                self.assertLessEqual(len(chunk), max_chars)
                self.assertNotIn("\n", chunk)
                self.assertNotIn("\r", chunk)

    def test_short_text_is_returned_as_a_single_line(self):
        self.assertEqual(split_subtitle_text("你好，世界。"), ["你好，世界。"])
        self.assertEqual(split_subtitle_text("  hello   world  "), ["hello world"])
        self.assertEqual(split_subtitle_text("   "), [])

    def test_default_limit_is_thirty_characters(self):
        self.assertEqual(DEFAULT_MAX_CHARS, 30)
        chunks = split_subtitle_text(UNPUNCTUATED_LONG_TEXT)
        self.assertGreater(len(chunks), 1)
        self.assert_valid_lines(chunks, 30)
        self.assert_preserves_text(UNPUNCTUATED_LONG_TEXT, chunks)

    def test_splits_long_text_at_sentence_endings(self):
        text = "今天天气很好。我们一起去公园散步吧。下午可能会下雨，记得带伞。"

        chunks = split_subtitle_text(text)

        self.assertEqual(
            chunks,
            [
                "今天天气很好。",
                "我们一起去公园散步吧。",
                "下午可能会下雨，记得带伞。",
            ],
        )
        self.assert_preserves_text(text, chunks)

    def test_prefers_clause_punctuation_over_a_mid_sentence_break(self):
        text = "我们今天讨论了很多问题，包括预算安排人员调整和时间规划等等事项需要尽快落实"

        chunks = split_subtitle_text(text)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0], "我们今天讨论了很多问题，")
        self.assert_valid_lines(chunks, 30)
        self.assert_preserves_text(text, chunks)

    def test_never_starts_a_line_with_closing_punctuation(self):
        text = (
            "（这是一个括号里的很长很长的说明文字，它不应该在括号刚开始的地方被断开，"
            "也不应该在右括号前断开）后面还有内容。"
        )
        closing = "，。！？、；：,.!?;:”’」』）》】)]}"
        opening = "（(【[《「『“‘"

        chunks = split_subtitle_text(text)

        self.assert_valid_lines(chunks, 30)
        for chunk in chunks:
            self.assertNotIn(chunk[0], closing)
            self.assertNotIn(chunk[-1], opening)
        self.assert_preserves_text(text, chunks)

    def test_splits_english_only_at_word_boundaries(self):
        text = (
            "This is a very long English sentence that keeps going and going and needs to be "
            "split at natural word boundaries without breaking any words."
        )

        chunks = split_subtitle_text(text)

        self.assert_valid_lines(chunks, 30)
        self.assertEqual(" ".join(chunks), text)
        offset = 0
        for chunk in chunks[:-1]:
            offset += len(chunk)
            self.assertEqual(text[offset], " ")
            offset += 1

    def test_protects_numbers_and_version_strings(self):
        text = "价格是1,234.56元，时间是12:30，版本号v2.3.1，请不要在这些数字中间断开。"

        chunks = split_subtitle_text(text)

        self.assert_valid_lines(chunks, 30)
        for token in ("1,234.56", "12:30", "v2.3.1"):
            with self.subTest(token=token):
                self.assertTrue(any(token in chunk for chunk in chunks))
        self.assert_preserves_text(text, chunks)

    def test_protects_urls_and_breaks_them_after_separators(self):
        text = "请访问https://example.com/some/very/long/path/to/resource?id=1234567890获取更多信息。"

        chunks = split_subtitle_text(text)

        self.assert_valid_lines(chunks, 30)
        self.assertEqual(chunks[0], "请访问https://example.com/")
        self.assertTrue(chunks[1].endswith("/"))
        self.assertEqual("".join(chunks), text)

    def test_does_not_split_emoji_sequences(self):
        text = "Emoji测试👍🏽👨‍👩‍👧‍👦和🎉以及连续文本需要在不拆分表情符号的前提下进行断句处理以保证显示效果正常。"
        family = "👨‍👩‍👧‍👦"
        thumbs_up = "👍🏽"

        chunks = split_subtitle_text(text)

        self.assert_valid_lines(chunks, 30)
        self.assertTrue(any(family in chunk for chunk in chunks))
        self.assertTrue(any(thumbs_up in chunk for chunk in chunks))
        self.assert_preserves_text(text, chunks)

    def test_hard_splits_an_overlong_unbreakable_token(self):
        token = "supercalifragilisticexpialidocious" * 2

        chunks = split_subtitle_text(token)

        self.assertEqual(len(chunks), 3)
        self.assert_valid_lines(chunks, 30)
        self.assertEqual("".join(chunks), token)

    def test_custom_limit_is_respected(self):
        text = "第一句很长，需要切开。第二句也很长，需要继续切开。"

        chunks = split_subtitle_text(text, max_chars=10)

        self.assertGreater(len(chunks), 1)
        self.assert_valid_lines(chunks, 10)
        self.assert_preserves_text(text, chunks)

    def test_rejects_non_positive_limit(self):
        with self.assertRaises(ValueError):
            split_subtitle_text("text", max_chars=0)

    def test_collapses_newlines_for_single_line_cues(self):
        self.assertEqual(normalize_subtitle_text("你好\n世界  hello\tworld"), "你好世界 hello world")
        self.assertEqual(normalize_subtitle_text("第一行\n第二行\r\n\r\n第三行"), "第一行第二行第三行")

        chunks = split_subtitle_text("第一行\n第二行\r\n\r\n第三行")

        self.assertEqual(chunks, ["第一行第二行第三行"])


class SegmentSubtitlesTest(unittest.TestCase):
    def test_short_segment_keeps_text_timing_speaker_and_id(self):
        segment = SubtitleSegment("seg_0007", 1.25, 3.5, "S02", "你好，世界。")

        self.assertEqual(segment_subtitles([segment]), [segment])

    def test_short_segment_with_newline_is_normalized_to_one_line(self):
        segment = SubtitleSegment("a", 0.0, 2.0, "S01", "第一行\n第二行，再次换行")

        result = segment_subtitles([segment])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].id, "a")
        self.assertEqual(result[0].start, 0.0)
        self.assertEqual(result[0].end, 2.0)
        self.assertEqual(result[0].speaker, "S01")
        self.assertEqual(result[0].text, "第一行第二行，再次换行")

    def test_long_segment_preserves_overall_span_text_and_speaker(self):
        segment = SubtitleSegment("seg_0007", 10.0, 22.0, "S03", UNPUNCTUATED_LONG_TEXT)

        result = segment_subtitles([segment])

        self.assertGreater(len(result), 1)
        self.assertTrue(all(len(item.text) <= 30 for item in result))
        self.assertTrue(all("\n" not in item.text for item in result))
        self.assertTrue(all(item.speaker == "S03" for item in result))
        self.assertEqual(
            "".join("".join(item.text.split()) for item in result),
            "".join(UNPUNCTUATED_LONG_TEXT.split()),
        )
        self.assertEqual(result[0].start, 10.0)
        self.assertEqual(result[-1].end, 22.0)
        self.assertEqual(
            [item.id for item in result],
            [f"seg_0007_{index}" for index in range(1, len(result) + 1)],
        )
        for current, following in zip(result, result[1:]):
            self.assertAlmostEqual(current.end, following.start)
            self.assertLessEqual(current.start, current.end)
            self.assertLessEqual(following.end, 22.0)

    def test_split_times_are_proportional_to_chunk_length(self):
        segment = SubtitleSegment("a", 0.0, 12.0, "S01", "一" * 20 + "。" + "二" * 20 + "。")

        result = segment_subtitles([segment])

        self.assertEqual([item.text for item in result], ["一" * 20 + "。", "二" * 20 + "。"])
        self.assertEqual([(item.start, item.end) for item in result], [(0.0, 6.0), (6.0, 12.0)])

    def test_multiple_segments_keep_order_and_untouched_cues(self):
        segments = [
            SubtitleSegment("a", 0.0, 1.0, "S01", "短句"),
            SubtitleSegment("b", 1.0, 9.0, "S02", UNPUNCTUATED_LONG_TEXT),
            SubtitleSegment("c", 9.5, 10.0, "S01", "结束。"),
        ]

        result = segment_subtitles(segments)

        self.assertEqual(result[0], segments[0])
        self.assertEqual(result[-1], segments[2])
        self.assertEqual([item.speaker for item in result], ["S01", "S02", "S02", "S01"])
        self.assertTrue(all(len(item.text) <= 30 for item in result))

    def test_zero_duration_segment_does_not_gain_time(self):
        segment = SubtitleSegment("a", 5.0, 5.0, "S01", UNPUNCTUATED_LONG_TEXT)

        result = segment_subtitles([segment])

        self.assertGreater(len(result), 1)
        self.assertTrue(all(item.start == 5.0 and item.end == 5.0 for item in result))


class LongTranscriptRunner:
    model_path = "fake-model"

    def __init__(self, transcript: str):
        self.transcript = transcript

    def transcribe(self, audio_path, **kwargs):
        callback = kwargs.get("status_callback")
        if callback:
            callback("transcribing", 0.5)
        return TranscriptionResult(
            text=self.transcript,
            prompt_len=10,
            generated_tokens=5,
            elapsed_sec=0.01,
            model="fake-model",
            audio=str(audio_path),
            decoding="greedy",
            temperature=None,
            finish_reason="stop",
        )


class SubtitlePipelineTest(unittest.TestCase):
    def test_job_pipeline_writes_natural_single_line_subtitles_and_keeps_raw_transcript(self):
        from moss_transcribe_diarize.app.jobs import JobManager

        transcript = (
            f"[0][S01]{UNPUNCTUATED_LONG_TEXT}[12]"
            "[12][S02]第二句也很长，需要切开。第三句同样很长需要继续切开才能满足单行三十字的要求。[20]"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = JobManager(
                tmpdir,
                LongTranscriptRunner(transcript),
                prompt="prompt",
                max_length=131072,
                max_new_tokens=64,
                window_seconds=60,
                overlap_seconds=10,
            )
            job, upload_path = manager.create_job_for_upload("sample.wav")
            upload_path.write_bytes(wav_bytes())
            manager.enqueue(job.id)
            manager._queue.join()

            self.assertEqual(job.status, "waiting_review", job.error)
            self.assertEqual(job.raw_transcript_path.read_text(encoding="utf-8"), transcript)

            segments = json.loads(job.segments_path.read_text(encoding="utf-8"))
            self.assertGreater(len(segments), 2)
            self.assertEqual({item["speaker"] for item in segments}, {"S01", "S02"})
            self.assertTrue(all(len(item["text"]) <= 30 for item in segments))
            self.assertTrue(all("\n" not in item["text"] for item in segments))
            self.assertEqual(segments[0]["start"], 0.0)
            self.assertEqual(segments[-1]["end"], 20.0)
            for current, following in zip(segments, segments[1:]):
                self.assertAlmostEqual(current["end"], following["start"])

            ass = job.ass_path.read_text(encoding="utf-8-sig")
            self.assertNotIn("\\N", ass)
            srt = job.srt_path.read_text(encoding="utf-8-sig")
            self.assertIn("第二句也很长，需要切开。", srt)
            self.assertIn("第三句同样很长需要继续切开才能满足单行三十字的要求。", srt)


if __name__ == "__main__":
    unittest.main()
