from __future__ import annotations

import shutil
import subprocess
import math
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from moss_transcribe_diarize.cancellation import CancellationToken, TaskCancelled


SAMPLING_RATE = 16_000
"""Canonical format used by the model: signed 16-bit mono PCM at 16 kHz."""


class AudioSpoolError(RuntimeError):
    """Raised when a media file cannot be decoded into canonical audio."""


@dataclass(frozen=True, slots=True)
class AudioSpool:
    path: Path
    sampling_rate: int
    frames: int

    @property
    def duration(self) -> float:
        return self.frames / float(self.sampling_rate)


def _write_resampled(writer: wave.Wave_write, frames, total: int) -> int:
    if frames is None:
        return total
    if not isinstance(frames, list):
        frames = [frames]
    for frame in frames:
        samples = frame.to_ndarray().reshape(-1)
        if samples.size == 0:
            continue
        writer.writeframesraw(samples.astype("<i2", copy=False).tobytes())
        total += int(samples.size)
    return total


def _decode_with_av(
    source: Path,
    destination: Path,
    sampling_rate: int,
    *,
    cancel_token: CancellationToken | None = None,
) -> int:
    import av

    total = 0
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    with av.open(str(source)) as container:
        stream = next((stream for stream in container.streams if stream.type == "audio"), None)
        if stream is None:
            raise AudioSpoolError(f"No audio stream found in {str(source)!r}.")
        resampler = av.audio.resampler.AudioResampler(
            format="s16", layout="mono", rate=sampling_rate
        )
        with wave.open(str(destination), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(sampling_rate)
            for frame in container.decode(stream):
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                total = _write_resampled(writer, resampler.resample(frame), total)
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            total = _write_resampled(writer, resampler.resample(None), total)
    if total == 0:
        raise AudioSpoolError(f"No decodable audio samples found in {str(source)!r}.")
    return total


def _decode_with_ffmpeg(
    source: Path,
    destination: Path,
    sampling_rate: int,
    *,
    cancel_token: CancellationToken | None = None,
) -> int:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise AudioSpoolError("ffmpeg is not available for the audio decode fallback.")

    total = 0
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    with tempfile.TemporaryFile() as error_file:
        process = subprocess.Popen(
            [
                executable,
                "-v",
                "error",
                "-i",
                str(source),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sampling_rate),
                "-f",
                "s16le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=error_file,
        )
        assert process.stdout is not None
        pending = b""
        with wave.open(str(destination), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(sampling_rate)
            try:
                while True:
                    if cancel_token is not None:
                        cancel_token.raise_if_cancelled()
                    block = process.stdout.read(256 * 1024)
                    if not block:
                        break
                    if cancel_token is not None:
                        cancel_token.raise_if_cancelled()
                    block = pending + block
                    usable = len(block) - (len(block) % 2)
                    pending = block[usable:]
                    block = block[:usable]
                    if block:
                        writer.writeframesraw(block)
                        total += len(block) // 2
            except TaskCancelled:
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
            finally:
                process.stdout.close()
        returncode = process.wait()
        error_file.seek(0)
        detail = error_file.read().decode("utf-8", errors="replace").strip()
    if returncode != 0:
        raise AudioSpoolError(f"ffmpeg could not decode {str(source)!r}: {detail or returncode}")
    if total == 0:
        raise AudioSpoolError(f"No decodable audio samples found in {str(source)!r}.")
    return total


def decode_audio_to_wav(
    source: str | Path,
    destination: str | Path,
    *,
    sampling_rate: int = SAMPLING_RATE,
    cancel_token: CancellationToken | None = None,
) -> AudioSpool:
    """Decode one media file incrementally into a canonical mono WAV on disk.

    No function in this path concatenates the complete waveform in memory.
    """

    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    if not source.is_file():
        raise AudioSpoolError(f"Media file does not exist: {str(source)!r}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    temporary.unlink(missing_ok=True)
    try:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        try:
            frames = _decode_with_av(
                source,
                temporary,
                sampling_rate,
                cancel_token=cancel_token,
            )
        except TaskCancelled:
            raise
        except Exception as first_error:
            # Some containers use a codec PyAV cannot decode. FFmpeg writes the
            # same canonical samples through a pipe, still in bounded blocks.
            temporary.unlink(missing_ok=True)
            try:
                frames = _decode_with_ffmpeg(
                    source,
                    temporary,
                    sampling_rate,
                    cancel_token=cancel_token,
                )
            except TaskCancelled:
                raise
            except Exception:
                raise AudioSpoolError(f"Unable to decode audio from {str(source)!r}: {first_error}") from first_error
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return AudioSpool(path=destination, sampling_rate=sampling_rate, frames=frames)


def copy_audio_range(
    source: str | Path,
    destination: str | Path,
    start_frame: int,
    end_frame: int,
) -> Path:
    """Write a frame-exact slice of a canonical WAV using bounded buffers."""

    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(source), "rb") as reader:
        total = reader.getnframes()
        if start_frame < 0 or end_frame <= start_frame or end_frame > total:
            raise ValueError(f"Invalid audio range: {start_frame}..{end_frame} of {total}")
        reader.setpos(start_frame)
        with wave.open(str(destination), "wb") as writer:
            writer.setnchannels(reader.getnchannels())
            writer.setsampwidth(reader.getsampwidth())
            writer.setframerate(reader.getframerate())
            while reader.tell() < end_frame:
                block = reader.readframes(min(end_frame - reader.tell(), 65536))
                if not block:
                    raise AudioSpoolError("Canonical WAV ended before its declared frame count.")
                writer.writeframesraw(block)
    return destination


def has_audio_signal(
    source: str | Path,
    start_frame: int,
    end_frame: int,
    *,
    threshold: float = 0.002,
    block_seconds: float = 0.2,
) -> bool:
    """Return whether a WAV range contains energy above a quiet-room floor.

    The scan is streaming and checks short blocks, so one loud syllable in a
    long window is enough. This is deliberately only used to distinguish an
    empty model response from usable input; it is not a speech detector.
    """

    if end_frame <= start_frame:
        return False
    with wave.open(str(source), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
            raise AudioSpoolError("Signal detection expects canonical 16-bit mono audio.")
        reader.setpos(start_frame)
        block_frames = max(1, int(round(reader.getframerate() * block_seconds)))
        # int16 full scale is 32768, so threshold is a normalized RMS value.
        threshold_value = threshold * 32768.0
        while reader.tell() < end_frame:
            data = reader.readframes(min(end_frame - reader.tell(), block_frames))
            if not data:
                break
            usable = len(data) - (len(data) % 2)
            samples = memoryview(data)[:usable].cast("h")
            if samples:
                mean_square = sum(value * value for value in samples) / len(samples)
                if math.sqrt(mean_square) >= threshold_value:
                    return True
    return False


def read_audio_range(
    source: str | Path,
    start_frame: int,
    end_frame: int,
    *,
    max_frames: int | None = None,
) -> np.ndarray:
    """Read one bounded range of canonical audio into a float32 mono array.

    The range is clipped to the spool bounds. ``max_frames`` keeps the peak
    memory of a single read bounded even for a very long speaker turn.
    """

    source = Path(source)
    with wave.open(str(source), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
            raise AudioSpoolError("Audio range reading expects canonical 16-bit mono audio.")
        rate = reader.getframerate()
        total = reader.getnframes()
        start_frame = max(0, min(int(start_frame), total))
        end_frame = max(start_frame, min(int(end_frame), total))
        if max_frames is not None and max_frames > 0:
            end_frame = min(end_frame, start_frame + int(max_frames))
        if end_frame <= start_frame:
            return np.empty(0, dtype=np.float32)
        reader.setpos(start_frame)
        data = reader.readframes(end_frame - start_frame)
    usable = len(data) - (len(data) % 2)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32)
    samples /= np.float32(32768.0)
    return samples
