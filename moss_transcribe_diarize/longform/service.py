from __future__ import annotations

import logging
import inspect
import tempfile
import time
import math
from dataclasses import dataclass, replace
from pathlib import Path

from moss_transcribe_diarize.cancellation import CancellationToken, TaskCancelled
from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT
from moss_transcribe_diarize.transcript_parser import TranscriptSegment, TranscriptStreamParser

from .audio import SAMPLING_RATE, copy_audio_range, decode_audio_to_wav, has_audio_signal
from .merge import (
    WindowTranscript,
    assemble_window_transcripts_detailed,
    transcript_text,
)
from .speaker_reid import SpeakerReidConfig, SpeakerReidentifier, VoiceEmbedder


LOGGER = logging.getLogger(__name__)


class LongformError(RuntimeError):
    """A window could not be produced completely within the configured budget."""


def _accepts_cancel_token(runner) -> bool:
    try:
        parameters = inspect.signature(runner.transcribe).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "cancel_token"
        or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


@dataclass(frozen=True, slots=True)
class LongformOptions:
    window_seconds: float = 180.0
    overlap_seconds: float = 30.0
    max_new_tokens: int = 4096
    # Cross-window speaker re-identification is opt-in; the default path keeps
    # the overlap-only speaker alignment and does no voiceprint analysis.
    speaker_reid: bool = False
    speaker_reid_threshold: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.window_seconds) or self.window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero.")
        if (
            not math.isfinite(self.overlap_seconds)
            or self.overlap_seconds < 0
            or self.overlap_seconds > self.window_seconds / 2.0
        ):
            raise ValueError("overlap_seconds must be non-negative and no more than half of window_seconds.")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be greater than zero.")
        if self.speaker_reid_threshold is not None:
            if not math.isfinite(self.speaker_reid_threshold) or not (
                0.0 < self.speaker_reid_threshold < 1.0
            ):
                raise ValueError("speaker_reid_threshold must be between 0 and 1.")


@dataclass(frozen=True, slots=True)
class _Window:
    start_frame: int
    end_frame: int
    depth: int = 0


@dataclass(slots=True)
class _Outcome:
    window: _Window
    result: object
    segments: list[TranscriptSegment] | None


def _interval_union(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    start, end = ordered[0]
    for next_start, next_end in ordered[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


class LongformTranscriber:
    """Transcribe media through bounded, overlapping model calls.

    Only one window is materialized for the model at a time. A backend call never
    receives the original long media file or more than ``window_seconds`` of
    audio. GPU working memory and audio buffers therefore do not grow with media
    duration. Decoded audio and temporary windows live on disk; transcript text,
    parsed segments and merge metadata still grow with the amount of speech.
    """

    minimum_split_seconds = 15.0
    maximum_split_depth = 3

    def __init__(
        self,
        runner,
        *,
        options: LongformOptions | None = None,
        workspace: str | Path | None = None,
        speaker_embedder: VoiceEmbedder | None = None,
    ):
        self.runner = runner
        self.options = options or LongformOptions()
        self.workspace = str(workspace) if workspace is not None else None
        self.speaker_embedder = speaker_embedder
        self._accepts_cancel_token = _accepts_cancel_token(runner)

    def transcribe(
        self,
        media_path: str | Path,
        *,
        prompt: str = DEFAULT_PROMPT,
        max_length: int = 131072,
        decoding: str = "greedy",
        temperature: float | None = None,
        status_callback=None,
        cancel_token: CancellationToken | None = None,
    ):
        started = time.time()
        options = self.options
        rate = SAMPLING_RATE
        window_frames = max(1, int(round(options.window_seconds * rate)))
        overlap_frames = int(round(options.overlap_seconds * rate))
        attempts = 0
        prompt_tokens = 0
        generated_tokens = 0
        covered: list[tuple[float, float]] = []
        all_attempt_tokens = 0
        maximum_progress = 0.0
        reidentifier: SpeakerReidentifier | None = None
        if options.speaker_reid:
            reidentifier = SpeakerReidentifier(
                self.speaker_embedder,
                SpeakerReidConfig(
                    similarity_threshold=options.speaker_reid_threshold
                ),
            )

        def check_cancelled() -> None:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()

        def report(status: str, progress: float, tokens: int | None = None) -> None:
            nonlocal maximum_progress
            check_cancelled()
            maximum_progress = max(maximum_progress, min(0.82, progress))
            if status_callback is not None:
                status_callback(status, maximum_progress, tokens)
            check_cancelled()

        check_cancelled()
        with tempfile.TemporaryDirectory(prefix="mtd-longform-", dir=self.workspace) as work:
            work_path = Path(work)
            report("preparing_audio", 0.01)
            spool = decode_audio_to_wav(
                media_path,
                work_path / "canonical.wav",
                cancel_token=cancel_token,
            )
            check_cancelled()
            total_frames = spool.frames
            total_seconds = total_frames / float(rate)
            initial = self._plan(total_frames, window_frames, overlap_frames)

            def completed_seconds() -> float:
                return _interval_union(covered)

            def window_callback(window: _Window):
                duration = (window.end_frame - window.start_frame) / float(rate)
                window_start = window.start_frame / float(rate)

                def callback(status: str, progress: float | None, tokens: int | None = None) -> None:
                    check_cancelled()
                    local = 0.0 if progress is None else max(0.0, min(1.0, progress))
                    estimate = completed_seconds() + local * duration
                    overall = 0.05 + 0.77 * min(1.0, estimate / max(total_seconds, 1e-9))
                    report("transcribing", overall, all_attempt_tokens + (tokens or 0))
                    check_cancelled()

                return callback

            def invoke(window: _Window, attempt: int) -> _Outcome | list[_Outcome]:
                nonlocal attempts, prompt_tokens, generated_tokens, all_attempt_tokens
                nonlocal reidentifier
                check_cancelled()
                window_start = window.start_frame / float(rate)
                window_end = window.end_frame / float(rate)
                audio_path = work_path / f"window-{window.start_frame}-{window.end_frame}-{attempt}.wav"
                copy_audio_range(spool.path, audio_path, window.start_frame, window.end_frame)
                check_cancelled()
                attempts += 1
                try:
                    runner_kwargs = {
                        "prompt": prompt,
                        "max_length": max_length,
                        "max_new_tokens": options.max_new_tokens,
                        "decoding": decoding,
                        "temperature": temperature,
                        "status_callback": window_callback(window),
                    }
                    if cancel_token is not None and self._accepts_cancel_token:
                        runner_kwargs["cancel_token"] = cancel_token
                    result = self.runner.transcribe(audio_path, **runner_kwargs)
                    check_cancelled()
                except TaskCancelled:
                    raise
                except Exception as exc:
                    message = str(exc).lower()
                    context_error = any(
                        marker in message
                        for marker in ("max_length", "maximum context length", "context length", "prompt is too long")
                    )
                    if context_error:
                        return self._split(window, invoke=invoke)
                    raise
                finally:
                    audio_path.unlink(missing_ok=True)

                check_cancelled()
                prompt_tokens += int(result.prompt_len or 0)
                generated_tokens += int(result.generated_tokens or 0)
                all_attempt_tokens += int(result.generated_tokens or 0)
                hit_limit = getattr(result, "finish_reason", None) == "length"
                if getattr(result, "finish_reason", None) is None:
                    hit_limit = int(result.generated_tokens or 0) >= options.max_new_tokens
                if hit_limit:
                    return self._split(window, invoke=invoke)

                check_cancelled()
                finish_reason = getattr(result, "finish_reason", None)
                if finish_reason not in {"stop", "length"}:
                    raise LongformError(
                        "The backend did not report a verifiable finish_reason; "
                        "cannot confirm that the window output is complete."
                    )

                try:
                    has_signal = True
                    if not (result.text or "").strip():
                        has_signal = has_audio_signal(
                            spool.path, window.start_frame, window.end_frame
                        )
                    segments = self._parse_result(
                        result.text, window_end - window_start, has_signal=has_signal
                    )
                except LongformError:
                    if attempt == 0:
                        return invoke(window, 1)
                    raise
                check_cancelled()
                if reidentifier is not None and segments:
                    # This window's recognition succeeded. Automatically extract
                    # its local speakers' voiceprints and refresh the
                    # cross-window re-identification before moving on.
                    report(
                        "reidentifying",
                        0.05
                        + 0.77
                        * min(1.0, completed_seconds() / max(total_seconds, 1e-9)),
                    )
                    try:
                        reidentifier.register_window(
                            (window.start_frame, window.end_frame),
                            segments,
                            spool.path,
                            window_start=window_start,
                        )
                    except TaskCancelled:
                        raise
                    except Exception:
                        # Acoustic re-identification is an enhancement over the
                        # existing overlap merge. Keep the completed transcript
                        # instead of failing the job if voiceprint analysis
                        # cannot run on this media.
                        LOGGER.warning(
                            "Speaker re-identification failed for window %s..%s; "
                            "continuing without acoustic speaker merging.",
                            window.start_frame,
                            window.end_frame,
                            exc_info=True,
                        )
                        reidentifier = None
                check_cancelled()
                covered.append((window_start, window_end))
                report(
                    "transcribing",
                    0.05 + 0.77 * min(1.0, completed_seconds() / max(total_seconds, 1e-9)),
                    all_attempt_tokens,
                )
                return _Outcome(window=window, result=result, segments=segments)

            outcomes: list[_Outcome] = []
            for window in initial:
                check_cancelled()
                value = invoke(window, 0)
                check_cancelled()
                if isinstance(value, list):
                    outcomes.extend(value)
                else:
                    outcomes.append(value)

            outcomes.sort(key=lambda item: (item.window.start_frame, item.window.end_frame))
            reid_stats = reidentifier.stats() if reidentifier is not None else None
            if reidentifier is not None:
                report("reidentifying", 0.82)
            check_cancelled()
            report("merging", 0.81)
            if len(outcomes) == 1 and outcomes[0].window.start_frame == 0 and outcomes[0].window.end_frame == total_frames:
                original = outcomes[0].result
                check_cancelled()
                distinct_speakers = len(
                    {segment.speaker for segment in (outcomes[0].segments or ())}
                )
                return replace(
                    original,
                    elapsed_sec=time.time() - started,
                    audio=str(Path(media_path).expanduser()),
                    windows_total=1,
                    windows_completed=1,
                    attempts=attempts,
                    retries=max(0, attempts - 1),
                    speakers_before_reid=distinct_speakers,
                    speakers_after_reid=distinct_speakers,
                    speaker_voiceprints=reid_stats.voiceprints if reid_stats else 0,
                    speaker_voiceprints_skipped=reid_stats.skipped if reid_stats else 0,
                )

            transcripts = [
                WindowTranscript(
                    index=index,
                    start=outcome.window.start_frame / float(rate),
                    end=outcome.window.end_frame / float(rate),
                    media_end=total_seconds,
                    segments=tuple(outcome.segments or ()),
                )
                for index, outcome in enumerate(outcomes)
            ]
            speaker_aliases: dict[tuple[int, str], int] = {}
            if reidentifier is not None:
                key_to_index = {
                    (outcome.window.start_frame, outcome.window.end_frame): index
                    for index, outcome in enumerate(outcomes)
                }
                for (window_key, local_speaker), cluster in reidentifier.aliases().items():
                    index = key_to_index.get(window_key)
                    if index is not None:
                        speaker_aliases[(index, local_speaker)] = cluster
            merged_result = assemble_window_transcripts_detailed(
                transcripts, speaker_aliases=speaker_aliases
            )
            merged = merged_result.segments
            template = outcomes[0].result
            check_cancelled()
            report("merging", 0.82)
            return replace(
                template,
                text=transcript_text(merged),
                prompt_len=prompt_tokens,
                generated_tokens=generated_tokens,
                elapsed_sec=time.time() - started,
                audio=str(Path(media_path).expanduser()),
                finish_reason="stop",
                windows_total=len(outcomes),
                windows_completed=len(outcomes),
                attempts=attempts,
                retries=max(0, attempts - len(outcomes)),
                speakers_before_reid=merged_result.stats.speakers_before_reid,
                speakers_after_reid=merged_result.stats.speakers_after_reid,
                speaker_voiceprints=reid_stats.voiceprints if reid_stats else 0,
                speaker_voiceprints_skipped=reid_stats.skipped if reid_stats else 0,
            )

    def _plan(self, total: int, window: int, overlap: int) -> list[_Window]:
        if total <= window:
            return [_Window(0, total, 0)]
        maximum_stride = window - overlap
        if maximum_stride <= 0:
            raise LongformError("window_seconds must be greater than overlap_seconds.")
        # Spread full-width windows across the media so a near-window final
        # shift does not create two almost identical windows at the tail. The
        # configured value is therefore a minimum overlap: actual overlap is
        # equal or larger and is capped by requiring overlap <= window / 2.
        span = total - window
        gaps = (span + maximum_stride - 1) // maximum_stride
        count = gaps + 1
        starts = [0]
        for index in range(1, count - 1):
            starts.append(int(round(span * index / float(count - 1))))
        starts.append(span)
        return [_Window(start, start + window, 0) for start in starts]

    def _split(self, window: _Window, invoke) -> list[_Outcome]:
        frames = window.end_frame - window.start_frame
        if window.depth >= self.maximum_split_depth or frames <= int(self.minimum_split_seconds * SAMPLING_RATE):
            raise LongformError(
                "The model reached its output or context budget even at the smallest permitted window. "
                "Increase max_new_tokens/max_length on a machine with more memory, or reduce the requested window size."
            )
        midpoint = (window.start_frame + window.end_frame) // 2
        overlap = min(int(round(self.options.overlap_seconds * SAMPLING_RATE)), frames // 4)
        left = _Window(window.start_frame, midpoint + overlap // 2, window.depth + 1)
        right = _Window(midpoint - overlap // 2, window.end_frame, window.depth + 1)
        outcomes: list[_Outcome] = []
        for child in (left, right):
            value = invoke(child, 0)
            if isinstance(value, list):
                outcomes.extend(value)
            else:
                outcomes.append(value)
        return outcomes

    @staticmethod
    def _parse_result(text: str, duration: float, *, has_signal: bool = True) -> list[TranscriptSegment]:
        stripped = (text or "").strip()
        if not stripped:
            if has_signal:
                raise LongformError(
                    "The model returned an empty transcript for a non-silent window."
                )
            return []
        parser = TranscriptStreamParser()
        segments = parser.feed(text)
        segments.extend(parser.close(allow_incomplete_end=True, end_time=duration))
        if not segments:
            raise LongformError("The model returned text that is not a complete timestamped, diarized transcript.")
        normalized: list[TranscriptSegment] = []
        for segment in segments:
            if segment.start < 0 or segment.start >= duration - 1e-6:
                raise LongformError(
                    f"The model returned timestamps outside its {duration:.1f}s window."
                )
            end = segment.end
            if end > duration:
                if end > duration + 0.75:
                    raise LongformError(
                        f"The model returned timestamps outside its {duration:.1f}s window."
                    )
                # Timestamp rounding at a window edge must not cause the
                # already-transcribed text to be discarded during merging.
                end = duration
            normalized.append(replace(segment, end=end))
        return normalized
