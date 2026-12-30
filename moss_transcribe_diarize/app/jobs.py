from __future__ import annotations

import json
import math
import queue
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from moss_transcribe_diarize.cancellation import CancellationToken, TaskCancelled
from moss_transcribe_diarize.subtitle import (
    SubtitleSegment,
    SubtitleStyle,
    coerce_subtitle_segments,
    export_ass,
    export_json,
    export_srt,
    segment_subtitles,
    subtitle_segments_from_transcript,
    write_text,
)
from moss_transcribe_diarize.longform import LongformOptions, LongformTranscriber

from .ffmpeg import burn_ass_subtitles, detect_ffmpeg, has_video_stream, probe_video_size
from .model_runner import ModelRunner
from .waveform import WAVEFORM_BUCKETS, compute_waveform


TERMINAL_STATES = {"waiting_review", "done", "failed", "cancelled"}
RUNNING_STATES = {
    "queued",
    "loading_model",
    "preparing_audio",
    "transcribing",
    "reidentifying",
    "merging",
    "postprocessing",
    "rendering",
}
ETA_ESTIMATE_STATES = {"transcribing", "merging", "postprocessing"}
ETA_MIN_TRANSCRIBING_PROGRESS = 0.10
DOWNLOAD_SUFFIXES = {
    "json": ".json",
    "segments": ".json",
    "srt": ".srt",
    "ass": ".ass",
    "mp4": ".mp4",
    "transcript": ".txt",
}


def _download_stem(media_name: str) -> str:
    name = str(media_name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    stem = Path(name).stem.strip()
    cleaned = "".join(
        "_" if ord(char) < 32 or char in '<>:"/\\|?*' else char
        for char in stem
    ).rstrip(" .")
    return cleaned or "subtitle"


def estimate_remaining_seconds(job: JobRecord, *, now: float | None = None) -> float | None:
    """Estimate remaining time from stage progress and live elapsed time.

    The overall progress value already follows the relative cost of the task
    stages, so a linear extrapolation is the best available estimate. Stages
    without a reliable progress signal (queued/model loading/audio preparation
    and video rendering) deliberately return ``None`` instead of a misleading
    number.
    """
    if job.status not in ETA_ESTIMATE_STATES:
        return None
    try:
        progress = float(job.progress)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(progress) or progress <= 0.0:
        return None
    if progress >= 1.0:
        return 0.0
    if job.status == "transcribing" and progress <= ETA_MIN_TRANSCRIBING_PROGRESS:
        return None
    if job.elapsed_sec is None:
        return None
    try:
        elapsed = float(job.elapsed_sec)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        return None
    current = time.time() if now is None else now
    updated_at = float(job.updated_at or current)
    elapsed += max(0.0, current - updated_at)
    remaining = elapsed * (1.0 - progress) / progress
    return remaining if math.isfinite(remaining) and remaining >= 0.0 else None


class JobManagerError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


@dataclass(slots=True)
class JobRecord:
    id: str
    status: str
    media_name: str
    input_path: str
    job_dir: str
    inference_prompt: str
    max_length: int
    max_new_tokens: int
    decoding: str
    temperature: float | None
    progress: float = 0.0
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    model: str | None = None
    prompt_len: int | None = None
    generated_tokens: int | None = None
    elapsed_sec: float | None = None
    subtitle_style: dict[str, Any] = field(default_factory=dict)
    window_seconds: float = 180.0
    overlap_seconds: float = 30.0
    windows_total: int | None = None
    windows_completed: int | None = None
    attempts: int | None = None
    retries: int | None = None
    truncated: bool = False
    speaker_reid: bool = False
    speaker_reid_threshold: float | None = None
    speakers_before_reid: int | None = None
    speakers_after_reid: int | None = None
    speaker_voiceprints: int | None = None
    speaker_voiceprints_skipped: int | None = None

    @property
    def raw_transcript_path(self) -> Path:
        return Path(self.job_dir) / "raw_transcript.txt"

    @property
    def segments_path(self) -> Path:
        return Path(self.job_dir) / "segments.json"

    @property
    def srt_path(self) -> Path:
        return Path(self.job_dir) / "subtitle.srt"

    @property
    def ass_path(self) -> Path:
        return Path(self.job_dir) / "subtitle.ass"

    @property
    def output_path(self) -> Path:
        return Path(self.job_dir) / "output.mp4"

    @property
    def job_path(self) -> Path:
        return Path(self.job_dir) / "job.json"

    def download_filename(self, kind: str) -> str:
        try:
            suffix = DOWNLOAD_SUFFIXES[kind]
        except KeyError:
            raise KeyError(f"Unsupported download kind: {kind}") from None
        return f"{_download_stem(self.media_name)}{suffix}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["eta_sec"] = estimate_remaining_seconds(self)
        data["inference"] = {
            "prompt": self.inference_prompt,
            "max_length": self.max_length,
            "max_new_tokens": self.max_new_tokens,
            "decoding": self.decoding,
            "temperature": self.temperature,
            "window_seconds": self.window_seconds,
            "overlap_seconds": self.overlap_seconds,
            "speaker_reid": self.speaker_reid,
            "speaker_reid_threshold": self.speaker_reid_threshold,
        }
        data["usage"] = {
            "prompt_tokens": self.prompt_len,
            "generated_tokens": self.generated_tokens,
            "max_new_tokens": self.max_new_tokens,
            "tokens_per_sec": (
                self.generated_tokens / self.elapsed_sec
                if self.generated_tokens is not None
                and self.elapsed_sec is not None
                and self.elapsed_sec > 0
                else None
            ),
            "possibly_truncated": self.truncated,
            "complete": self.status in {"waiting_review", "rendering", "done"} and not self.truncated,
            "windows_total": self.windows_total,
            "windows_completed": self.windows_completed,
            "attempts": self.attempts,
            "retries": self.retries,
            "elapsed_sec": self.elapsed_sec,
            "speakers_before_reid": self.speakers_before_reid,
            "speakers_after_reid": self.speakers_after_reid,
            "speaker_voiceprints": self.speaker_voiceprints,
            "speaker_voiceprints_skipped": self.speaker_voiceprints_skipped,
        }
        data["files"] = {
            "raw_transcript": str(self.raw_transcript_path),
            "segments": str(self.segments_path),
            "srt": str(self.srt_path),
            "ass": str(self.ass_path),
            "mp4": str(self.output_path),
            "mp4_available": self.output_path.is_file(),
        }
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        default_window_seconds: float = 180.0,
        default_overlap_seconds: float = 30.0,
    ) -> "JobRecord":
        inference = data.get("inference") or {}
        temperature = data.get("temperature", inference.get("temperature"))
        window_seconds = data.get("window_seconds", inference.get("window_seconds"))
        overlap_seconds = data.get("overlap_seconds", inference.get("overlap_seconds"))
        speaker_reid = data.get("speaker_reid", inference.get("speaker_reid"))
        speaker_reid_threshold = data.get(
            "speaker_reid_threshold", inference.get("speaker_reid_threshold")
        )
        return cls(
            id=str(data["id"]),
            status=str(data.get("status") or "failed"),
            media_name=str(data.get("media_name") or "input.media"),
            input_path=str(data.get("input_path") or ""),
            job_dir=str(data.get("job_dir") or ""),
            inference_prompt=str(data.get("inference_prompt") or inference.get("prompt") or ""),
            max_length=int(data.get("max_length") or inference.get("max_length") or 0),
            max_new_tokens=int(data.get("max_new_tokens") or inference.get("max_new_tokens") or 0),
            decoding=str(data.get("decoding") or inference.get("decoding") or "greedy"),
            temperature=None if temperature is None else float(temperature),
            progress=float(data.get("progress") or 0.0),
            error=data.get("error"),
            created_at=float(data.get("created_at") or time.time()),
            updated_at=float(data.get("updated_at") or time.time()),
            model=data.get("model"),
            prompt_len=data.get("prompt_len"),
            generated_tokens=data.get("generated_tokens"),
            elapsed_sec=data.get("elapsed_sec"),
            subtitle_style=dict(data.get("subtitle_style") or {}),
            window_seconds=float(default_window_seconds if window_seconds is None else window_seconds),
            overlap_seconds=float(default_overlap_seconds if overlap_seconds is None else overlap_seconds),
            windows_total=data.get("windows_total"),
            windows_completed=data.get("windows_completed"),
            attempts=data.get("attempts"),
            retries=data.get("retries"),
            truncated=bool(data.get("truncated", False)),
            speaker_reid=False if speaker_reid is None else bool(speaker_reid),
            speaker_reid_threshold=(
                None
                if speaker_reid_threshold is None
                else float(speaker_reid_threshold)
            ),
            speakers_before_reid=data.get("speakers_before_reid"),
            speakers_after_reid=data.get("speakers_after_reid"),
            speaker_voiceprints=data.get("speaker_voiceprints"),
            speaker_voiceprints_skipped=data.get("speaker_voiceprints_skipped"),
        )


class JobManager:
    def __init__(
        self,
        runs_dir: str | Path,
        model_runner: ModelRunner,
        *,
        prompt: str,
        max_length: int,
        max_new_tokens: int,
        decoding: str = "greedy",
        temperature: float | None = None,
        window_seconds: float = 180.0,
        overlap_seconds: float = 30.0,
        speaker_reid: bool = False,
        speaker_reid_threshold: float | None = None,
    ):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.model_runner = model_runner
        self.prompt = prompt
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.decoding = decoding
        self.temperature = temperature
        self.window_seconds = float(window_seconds)
        self.overlap_seconds = float(overlap_seconds)
        self.speaker_reid = bool(speaker_reid)
        self.speaker_reid_threshold = speaker_reid_threshold
        self._jobs: dict[str, JobRecord] = {}
        self._state_lock = threading.RLock()
        self._cancel_tokens: dict[str, CancellationToken] = {}
        self._pending_job_cleanups: set[Path] = set()
        self._queue: queue.Queue[str] = queue.Queue()
        self._render_lock = threading.Lock()
        self._waveform_lock = threading.Lock()
        self._progress_save_times: dict[str, float] = {}
        self._load_existing_jobs()
        self._worker = threading.Thread(target=self._worker_loop, name="mtd-job-worker", daemon=True)
        self._worker.start()

    def create_job_from_file(
        self,
        source_path: str | Path,
        media_name: str | None = None,
        *,
        prompt: str | None = None,
        max_length: int | None = None,
        max_new_tokens: int | None = None,
        decoding: str | None = None,
        temperature: float | None = None,
        window_seconds: float | None = None,
        overlap_seconds: float | None = None,
        speaker_reid: bool | None = None,
        speaker_reid_threshold: float | None = None,
    ) -> JobRecord:
        options = self._resolve_inference_options(
            prompt=prompt,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            decoding=decoding,
            temperature=temperature,
            window_seconds=window_seconds,
            overlap_seconds=overlap_seconds,
            speaker_reid=speaker_reid,
            speaker_reid_threshold=speaker_reid_threshold,
        )
        job_id = uuid.uuid4().hex[:12]
        source_path = Path(source_path)
        suffix = source_path.suffix or ".media"
        job_dir = self.runs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        input_path = job_dir / f"input{suffix}"
        shutil.copyfile(source_path, input_path)
        job = JobRecord(
            id=job_id,
            status="queued",
            progress=0.0,
            media_name=media_name or source_path.name,
            input_path=str(input_path),
            job_dir=str(job_dir),
            inference_prompt=options["prompt"],
            max_length=options["max_length"],
            max_new_tokens=options["max_new_tokens"],
            decoding=options["decoding"],
            temperature=options["temperature"],
            model=self.model_runner.model_path,
            window_seconds=options["window_seconds"],
            overlap_seconds=options["overlap_seconds"],
            speaker_reid=options["speaker_reid"],
            speaker_reid_threshold=options["speaker_reid_threshold"],
        )
        with self._state_lock:
            self._jobs[job.id] = job
            self._cancel_tokens[job.id] = CancellationToken()
            self._save_job(job)
            self._queue.put(job.id)
        return job

    def create_job_for_upload(
        self,
        filename: str,
        *,
        prompt: str | None = None,
        max_length: int | None = None,
        max_new_tokens: int | None = None,
        decoding: str | None = None,
        temperature: float | None = None,
        window_seconds: float | None = None,
        overlap_seconds: float | None = None,
        speaker_reid: bool | None = None,
        speaker_reid_threshold: float | None = None,
    ) -> tuple[JobRecord, Path]:
        options = self._resolve_inference_options(
            prompt=prompt,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            decoding=decoding,
            temperature=temperature,
            window_seconds=window_seconds,
            overlap_seconds=overlap_seconds,
            speaker_reid=speaker_reid,
            speaker_reid_threshold=speaker_reid_threshold,
        )
        job_id = uuid.uuid4().hex[:12]
        suffix = Path(filename).suffix or ".media"
        job_dir = self.runs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        input_path = job_dir / f"input{suffix}"
        job = JobRecord(
            id=job_id,
            status="queued",
            progress=0.0,
            media_name=filename,
            input_path=str(input_path),
            job_dir=str(job_dir),
            inference_prompt=options["prompt"],
            max_length=options["max_length"],
            max_new_tokens=options["max_new_tokens"],
            decoding=options["decoding"],
            temperature=options["temperature"],
            model=self.model_runner.model_path,
            window_seconds=options["window_seconds"],
            overlap_seconds=options["overlap_seconds"],
            speaker_reid=options["speaker_reid"],
            speaker_reid_threshold=options["speaker_reid_threshold"],
        )
        with self._state_lock:
            self._jobs[job.id] = job
            self._cancel_tokens[job.id] = CancellationToken()
            self._save_job(job)
        return job, input_path

    def enqueue(self, job_id: str) -> None:
        self.get_job(job_id)
        self._queue.put(job_id)

    def rerun_job(
        self,
        job_id: str,
        *,
        prompt: str | None = None,
        max_length: int | None = None,
        max_new_tokens: int | None = None,
        decoding: str | None = None,
        temperature: float | None = None,
        window_seconds: float | None = None,
        overlap_seconds: float | None = None,
        speaker_reid: bool | None = None,
        speaker_reid_threshold: float | None = None,
    ) -> JobRecord:
        source = self.get_job(job_id)
        input_path = Path(source.input_path)
        if not input_path.exists():
            raise JobManagerError("media_missing", "Media file is missing.")
        return self.create_job_from_file(
            input_path,
            media_name=source.media_name,
            prompt=source.inference_prompt if prompt is None else prompt,
            max_length=source.max_length if max_length is None else max_length,
            max_new_tokens=source.max_new_tokens if max_new_tokens is None else max_new_tokens,
            decoding=source.decoding if decoding is None else decoding,
            temperature=source.temperature if temperature is None else temperature,
            window_seconds=source.window_seconds if window_seconds is None else window_seconds,
            overlap_seconds=source.overlap_seconds if overlap_seconds is None else overlap_seconds,
            speaker_reid=source.speaker_reid if speaker_reid is None else speaker_reid,
            speaker_reid_threshold=(
                source.speaker_reid_threshold
                if speaker_reid_threshold is None
                else speaker_reid_threshold
            ),
        )

    def list_jobs(self) -> list[JobRecord]:
        with self._state_lock:
            return sorted(self._jobs.values(), key=lambda job: job.updated_at, reverse=True)

    def list_job_dicts(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return [job.to_dict() for job in self.list_jobs()]

    def get_job(self, job_id: str) -> JobRecord:
        with self._state_lock:
            try:
                return self._jobs[job_id]
            except KeyError as exc:
                raise JobManagerError("job_not_found", f"Unknown job: {job_id}") from exc

    def get_job_dict(self, job_id: str) -> dict[str, Any]:
        with self._state_lock:
            return self.get_job(job_id).to_dict()

    def cancel_job(self, job_id: str) -> JobRecord:
        with self._state_lock:
            job = self.get_job(job_id)
            if job.status == "cancelled":
                return job
            if job.status not in RUNNING_STATES:
                raise JobManagerError("job_not_running", "The job is not running.")
            token = self._cancel_tokens.setdefault(job.id, CancellationToken())
            token.cancel()
            self._set_status(job, "cancelled", job.progress, error=None)
            return job

    def delete_job(self, job_id: str) -> None:
        with self._state_lock:
            job = self.get_job(job_id)
            if job.status in RUNNING_STATES:
                raise JobManagerError("job_running", "Cannot delete a job while it is running.")
            self._jobs.pop(job_id, None)
            self._cancel_tokens.pop(job_id, None)
            self._progress_save_times.pop(job_id, None)
        job_dir = self._validated_job_dir(job.job_dir)
        if job_dir is not None and not self._remove_job_dir(job_dir):
            with self._state_lock:
                self._pending_job_cleanups.add(job_dir)

    def list_segments(self, job_id: str) -> list[dict[str, Any]]:
        job = self.get_job(job_id)
        if not job.segments_path.exists():
            return []
        return json.loads(job.segments_path.read_text(encoding="utf-8"))

    def update_segments(
        self,
        job_id: str,
        payload: list[dict[str, Any]],
        style_payload: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        job = self.get_job(job_id)
        segments = coerce_subtitle_segments(payload)
        style = SubtitleStyle.from_dict(style_payload) if style_payload is not None else None
        if style is not None:
            job.subtitle_style = style.to_dict()
        self._write_subtitle_files(job, segments, style=style)
        if job.status == "done":
            self._set_status(job, "waiting_review", 0.95, error=None)
        else:
            self._touch(job, error=None)
        return [segment.to_dict() for segment in segments]

    def render(self, job_id: str, style_payload: dict[str, Any] | None = None) -> JobRecord:
        job = self.get_job(job_id)
        if job.status == "cancelled":
            raise JobManagerError("job_not_running", "A cancelled job cannot be rendered.")
        if not detect_ffmpeg().available:
            raise JobManagerError("ffmpeg_unavailable", "ffmpeg and ffprobe are not available on PATH.")
        if has_video_stream(job.input_path) is False:
            raise JobManagerError(
                "no_video_stream",
                "Cannot burn subtitles into an audio-only input.",
            )
        if not job.segments_path.exists():
            raise JobManagerError("subtitles_unavailable", "No subtitle segments are available for this job.")
        with self._state_lock:
            job = self.get_job(job_id)
            token = self._cancel_tokens.setdefault(job.id, CancellationToken())
            if job.status == "cancelled" or token.is_cancelled():
                raise JobManagerError("job_not_running", "A cancelled job cannot be rendered.")
            self._set_status(job, "rendering", 0.97, error=None)
        threading.Thread(
            target=self._render_job,
            args=(job.id, SubtitleStyle.from_dict(style_payload)),
            name=f"mtd-render-{job.id}",
            daemon=True,
        ).start()
        return job

    def download_path(self, job_id: str, kind: str) -> Path:
        job = self.get_job(job_id)
        table = {
            "json": job.segments_path,
            "segments": job.segments_path,
            "srt": job.srt_path,
            "ass": job.ass_path,
            "mp4": job.output_path,
            "transcript": job.raw_transcript_path,
        }
        if kind not in table:
            raise KeyError(f"Unsupported download kind: {kind}")
        path = table[kind]
        if not path.exists():
            raise JobManagerError("file_not_ready", f"File is not ready: {kind}")
        return path

    def download_filename(self, job_id: str, kind: str) -> str:
        return self.get_job(job_id).download_filename(kind)

    def waveform(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        input_path = Path(job.input_path)
        if not input_path.exists():
            raise JobManagerError("media_missing", "Media file is missing.")
        job_dir = self._validated_job_dir(job.job_dir)
        if job_dir is None:
            raise JobManagerError("waveform_unavailable", "Could not generate the audio waveform.")
        cache_path = job_dir / "waveform.json"
        with self._waveform_lock:
            if cache_path.exists():
                try:
                    data = json.loads(cache_path.read_text(encoding="utf-8"))
                    if (
                        data.get("version") == 1
                        and data.get("buckets") == WAVEFORM_BUCKETS
                        and len(data.get("peaks") or []) == WAVEFORM_BUCKETS
                    ):
                        return data
                except (OSError, ValueError, TypeError):
                    pass
            try:
                data = compute_waveform(input_path)
            except Exception as exc:
                raise JobManagerError(
                    "waveform_unavailable",
                    "Could not generate the audio waveform.",
                ) from exc
            data["version"] = 1
            try:
                cache_path.write_text(
                    json.dumps(data, separators=(",", ":")),
                    encoding="utf-8",
                )
            except OSError:
                pass
            return data

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                with self._state_lock:
                    job = self._jobs.get(job_id)
                    token = self._cancel_tokens.get(job_id)
                if job is None:
                    continue
                token = token or self._cancel_token_for(job_id)
                if job.status == "cancelled" or token.is_cancelled():
                    self._progress_save_times.pop(job_id, None)
                    self._cleanup_longform_workdirs(job)
                    continue
                self._process_job(job, token)
            finally:
                self._retry_pending_job_cleanups()
                self._queue.task_done()

    def _load_existing_jobs(self) -> None:
        for path in sorted(self.runs_dir.glob("*/job.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                job = JobRecord.from_dict(
                    data,
                    default_window_seconds=self.window_seconds,
                    default_overlap_seconds=self.overlap_seconds,
                )
                # The directory containing job.json is authoritative. Do not
                # trust a stored path to choose where state is written or which
                # temporary directories are cleaned.
                job.job_dir = str(path.parent)
                if job.status in RUNNING_STATES:
                    job.status = "failed"
                    job.progress = 1.0
                    job.error = "Interrupted by previous server shutdown."
                    job.updated_at = time.time()
                    self._save_job(job)
                    self._cleanup_longform_workdirs(job)
                self._jobs[job.id] = job
            except Exception:
                continue

    def _process_job(self, job: JobRecord, token: CancellationToken) -> None:
        try:
            self._assert_job_active(job, token)
            self._cleanup_longform_workdirs(job)
            started_at = time.time()

            def update(status: str, progress: float | None, generated_tokens: int | None = None) -> None:
                with self._state_lock:
                    self._assert_job_active(job, token)
                    if status == "transcribing" and job.generated_tokens is None:
                        job.generated_tokens = 0
                    if generated_tokens is not None:
                        job.generated_tokens = generated_tokens
                    job.elapsed_sec = max(0.0, time.time() - started_at)
                    save = generated_tokens is None or self._should_save_live_progress(job.id)
                    self._set_status(
                        job,
                        status,
                        progress if progress is not None else job.progress,
                        save=save,
                        cancel_token=token,
                    )

            transcriber = LongformTranscriber(
                self.model_runner,
                options=LongformOptions(
                    window_seconds=job.window_seconds,
                    overlap_seconds=job.overlap_seconds,
                    max_new_tokens=job.max_new_tokens,
                    speaker_reid=job.speaker_reid,
                    speaker_reid_threshold=job.speaker_reid_threshold,
                ),
                workspace=job.job_dir,
            )
            result = transcriber.transcribe(
                job.input_path,
                prompt=job.inference_prompt,
                max_length=job.max_length,
                decoding=job.decoding,
                temperature=job.temperature,
                status_callback=update,
                cancel_token=token,
            )
            self._assert_job_active(job, token)
            with self._state_lock:
                self._assert_job_active(job, token)
                job.generated_tokens = result.generated_tokens
                job.windows_total = result.windows_total
                job.windows_completed = result.windows_completed
                job.attempts = result.attempts
                job.retries = result.retries
                job.truncated = result.finish_reason == "length"
                job.speakers_before_reid = getattr(result, "speakers_before_reid", None)
                job.speakers_after_reid = getattr(result, "speakers_after_reid", None)
                job.speaker_voiceprints = getattr(result, "speaker_voiceprints", None)
                job.speaker_voiceprints_skipped = getattr(
                    result, "speaker_voiceprints_skipped", None
                )
                job.elapsed_sec = result.elapsed_sec
            self._set_status(job, "postprocessing", 0.88, error=None, cancel_token=token)
            self._assert_job_active(job, token)
            job.raw_transcript_path.write_text(result.text, encoding="utf-8")
            self._assert_job_active(job, token)
            segments = subtitle_segments_from_transcript(result.text, postprocess=False)
            segments = segment_subtitles(segments)
            self._write_subtitle_files(job, segments, cancel_token=token)
            self._assert_job_active(job, token)
            with self._state_lock:
                self._assert_job_active(job, token)
                job.prompt_len = result.prompt_len
            self._set_status(job, "waiting_review", 0.95, error=None, cancel_token=token)
        except TaskCancelled:
            self._finish_cancelled(job, token)
            self._cleanup_longform_workdirs(job)
            self._progress_save_times.pop(job.id, None)
        except Exception as exc:
            if token.is_cancelled():
                self._finish_cancelled(job, token)
                self._cleanup_longform_workdirs(job)
            else:
                with self._state_lock:
                    if token.is_cancelled():
                        self._finish_cancelled(job, token)
                    elif self._jobs.get(job.id) is job:
                        job.truncated = False
                        self._set_status(job, "failed", 1.0, error=str(exc), cancel_token=token)
            self._progress_save_times.pop(job.id, None)

    def _render_job(self, job_id: str, style: SubtitleStyle) -> None:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            token = self._cancel_tokens.setdefault(job_id, CancellationToken())
        partial_path = job.output_path.with_name("output.partial.mp4")
        with self._render_lock:
            try:
                self._assert_job_active(job, token)
                segments = [SubtitleSegment.from_dict(item) for item in self.list_segments(job.id)]
                self._assert_job_active(job, token)
                width, height = probe_video_size(job.input_path)
                self._assert_job_active(job, token)
                write_text(job.ass_path, export_ass(segments, style=style, video_width=width, video_height=height))
                self._assert_job_active(job, token)
                partial_path.unlink(missing_ok=True)
                burn_ass_subtitles(
                    job.input_path,
                    job.ass_path,
                    partial_path,
                    cancel_token=token,
                )
                self._assert_job_active(job, token)
                with self._state_lock:
                    self._assert_job_active(job, token)
                    partial_path.replace(job.output_path)
                    self._set_status(job, "done", 1.0, error=None, cancel_token=token)
            except TaskCancelled:
                self._finish_cancelled(job, token)
            except Exception as exc:
                with self._state_lock:
                    if token.is_cancelled():
                        self._finish_cancelled(job, token)
                    elif self._jobs.get(job.id) is job:
                        self._set_status(
                            job,
                            "waiting_review",
                            0.95,
                            error=f"Render failed: {exc}",
                            cancel_token=token,
                        )
            finally:
                partial_path.unlink(missing_ok=True)
                self._progress_save_times.pop(job.id, None)
                self._retry_pending_job_cleanups()

    def _write_subtitle_files(
        self,
        job: JobRecord,
        segments: list[SubtitleSegment],
        *,
        style: SubtitleStyle | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        write_text(job.segments_path, export_json(segments))
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if style is None:
            style = SubtitleStyle.from_dict(job.subtitle_style) if job.subtitle_style else SubtitleStyle(font_size=48)
        write_text(
            job.srt_path,
            export_srt(segments, show_speaker=style.show_speaker, speaker_names=style.speaker_names),
            encoding="utf-8-sig",
        )
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        width, height = probe_video_size(job.input_path)
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        write_text(
            job.ass_path,
            export_ass(segments, style=style, video_width=width, video_height=height),
            encoding="utf-8-sig",
        )
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

    def _set_status(
        self,
        job: JobRecord,
        status: str,
        progress: float,
        *,
        error: str | None = None,
        save: bool = True,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        with self._state_lock:
            if status != "cancelled" and cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if status != "cancelled" and job.status == "cancelled":
                raise TaskCancelled()
            current = self._jobs.get(job.id)
            if current is not job:
                raise TaskCancelled()
            job.status = status
            job.progress = max(0.0, min(1.0, progress))
            self._touch(job, error=error, save=save)

    def _cancel_token_for(self, job_id: str) -> CancellationToken:
        with self._state_lock:
            self.get_job(job_id)
            return self._cancel_tokens.setdefault(job_id, CancellationToken())

    def _assert_job_active(self, job: JobRecord, token: CancellationToken) -> None:
        token.raise_if_cancelled()
        with self._state_lock:
            token.raise_if_cancelled()
            if self._jobs.get(job.id) is not job:
                raise TaskCancelled()

    def _finish_cancelled(self, job: JobRecord, token: CancellationToken) -> None:
        if not token.is_cancelled():
            return
        with self._state_lock:
            if self._jobs.get(job.id) is job:
                self._set_status(job, "cancelled", job.progress, error=None)

    def _resolve_inference_options(
        self,
        *,
        prompt: str | None,
        max_length: int | None,
        max_new_tokens: int | None,
        decoding: str | None,
        temperature: float | None,
        window_seconds: float | None = None,
        overlap_seconds: float | None = None,
        speaker_reid: bool | None = None,
        speaker_reid_threshold: float | None = None,
    ) -> dict[str, Any]:
        prompt_value = self.prompt if prompt is None or not prompt.strip() else prompt
        max_length_value = self.max_length if max_length is None else int(max_length)
        max_new_tokens_value = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        decoding_value = decoding or self.decoding
        if decoding_value not in {"greedy", "sample"}:
            raise JobManagerError("invalid_decoding", "decoding must be greedy or sample.")
        if max_length_value <= 0:
            raise JobManagerError("invalid_max_length", "max_length must be greater than 0.")
        if max_new_tokens_value <= 0:
            raise JobManagerError("invalid_max_new_tokens", "max_new_tokens must be greater than 0.")

        temperature_value = self.temperature if temperature is None else float(temperature)
        if decoding_value == "greedy":
            temperature_value = None
        else:
            if temperature_value is None:
                temperature_value = 1.0
            if temperature_value <= 0:
                raise JobManagerError("invalid_temperature", "temperature must be greater than 0.")

        window_seconds_value = self.window_seconds if window_seconds is None else float(window_seconds)
        overlap_seconds_value = self.overlap_seconds if overlap_seconds is None else float(overlap_seconds)
        if not math.isfinite(window_seconds_value) or not (window_seconds_value > 0):
            raise JobManagerError("invalid_window_seconds", "window_seconds must be greater than 0.")
        if (
            not math.isfinite(overlap_seconds_value)
            or overlap_seconds_value < 0
            or overlap_seconds_value > window_seconds_value / 2.0
        ):
            raise JobManagerError(
                "invalid_overlap_seconds",
                "overlap_seconds must be non-negative and no more than half of window_seconds.",
            )

        speaker_reid_value = self.speaker_reid if speaker_reid is None else bool(speaker_reid)
        if speaker_reid_threshold is None:
            speaker_reid_threshold_value = self.speaker_reid_threshold
        else:
            speaker_reid_threshold_value = float(speaker_reid_threshold)
        if speaker_reid_threshold_value is not None:
            if not math.isfinite(speaker_reid_threshold_value) or not (
                0.0 < speaker_reid_threshold_value < 1.0
            ):
                raise JobManagerError(
                    "invalid_speaker_reid_threshold",
                    "speaker_reid_threshold must be between 0 and 1.",
                )

        return {
            "prompt": prompt_value,
            "max_length": max_length_value,
            "max_new_tokens": max_new_tokens_value,
            "decoding": decoding_value,
            "temperature": temperature_value,
            "window_seconds": window_seconds_value,
            "overlap_seconds": overlap_seconds_value,
            "speaker_reid": speaker_reid_value,
            "speaker_reid_threshold": speaker_reid_threshold_value,
        }

    def _touch(self, job: JobRecord, *, error: str | None = None, save: bool = True) -> None:
        with self._state_lock:
            job.error = error
            job.updated_at = time.time()
            if save:
                self._save_job(job)

    def _save_job(self, job: JobRecord) -> None:
        with self._state_lock:
            job.job_path.write_text(json.dumps(job.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def _should_save_live_progress(self, job_id: str) -> bool:
        now = time.time()
        last_saved = self._progress_save_times.get(job_id, 0.0)
        if now - last_saved < 0.5:
            return False
        self._progress_save_times[job_id] = now
        return True

    def _cleanup_longform_workdirs(self, job: JobRecord) -> None:
        job_dir = self._validated_job_dir(job.job_dir)
        if job_dir is None:
            return
        for child in job_dir.glob("mtd-longform-*"):
            if child.is_symlink():
                continue
            if child.is_dir() and child.resolve().parent == job_dir:
                shutil.rmtree(child, ignore_errors=True)

    def _validated_job_dir(self, raw_path: str) -> Path | None:
        if not raw_path:
            return None
        runs_dir = self.runs_dir.resolve()
        job_dir = Path(raw_path).resolve()
        try:
            job_dir.relative_to(runs_dir)
        except ValueError:
            return None
        if job_dir == runs_dir:
            return None
        return job_dir

    def _remove_job_dir(self, job_dir: Path) -> bool:
        shutil.rmtree(job_dir, ignore_errors=True)
        return not job_dir.exists()

    def _retry_pending_job_cleanups(self) -> None:
        with self._state_lock:
            pending = tuple(self._pending_job_cleanups)
        for job_dir in pending:
            if self._remove_job_dir(job_dir):
                with self._state_lock:
                    self._pending_job_cleanups.discard(job_dir)
