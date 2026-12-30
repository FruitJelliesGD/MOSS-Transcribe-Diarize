from __future__ import annotations

import math
from pathlib import Path


WAVEFORM_BUCKETS = 8000
WAVEFORM_SAMPLE_RATE = 8000


class WaveformError(RuntimeError):
    """The audio waveform could not be produced."""


def _stream_duration(container, stream) -> float:
    duration = None
    if container.duration:
        duration = float(container.duration) / 1_000_000.0
    if (not duration or duration <= 0) and stream.duration and stream.time_base:
        duration = float(stream.duration * stream.time_base)
    if duration and math.isfinite(duration) and duration > 0:
        return duration
    return 0.0


def _iter_audio_chunks(path: Path, sample_rate: int):
    """Yield (samples, container_duration) without retaining the full PCM stream."""
    try:
        import av
    except ImportError as exc:
        raise WaveformError("PyAV is required to decode audio waveforms.") from exc

    with av.open(str(path)) as container:
        stream = next((item for item in container.streams if item.type == "audio"), None)
        if stream is None:
            raise WaveformError("No audio stream found in the media file.")
        duration = _stream_duration(container, stream)
        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=sample_rate,
        )
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                yield resampled.to_ndarray().reshape(-1), duration
        for resampled in resampler.resample(None):
            yield resampled.to_ndarray().reshape(-1), duration


def _probe_audio(path: Path) -> float:
    try:
        import av
    except ImportError as exc:
        raise WaveformError("PyAV is required to decode audio waveforms.") from exc

    with av.open(str(path)) as container:
        stream = next((item for item in container.streams if item.type == "audio"), None)
        if stream is None:
            raise WaveformError("No audio stream found in the media file.")
        return _stream_duration(container, stream)


def _accumulate_peaks(
    path: Path,
    sample_rate: int,
    buckets: int,
    total_samples: int,
):
    import numpy as np

    peaks = np.zeros(buckets, dtype=np.float64)
    offset = 0
    total_samples = max(1, total_samples)
    for samples, _duration in _iter_audio_chunks(path, sample_rate):
        count = len(samples)
        if count == 0:
            continue
        end = offset + count
        first_bucket = min(buckets - 1, (offset * buckets) // total_samples)
        last_bucket = min(buckets - 1, ((end - 1) * buckets) // total_samples)
        magnitude = np.abs(samples.astype(np.int32))
        for bucket in range(first_bucket, last_bucket + 1):
            lower = max(0, (bucket * total_samples + buckets - 1) // buckets - offset)
            upper = min(count, ((bucket + 1) * total_samples + buckets - 1) // buckets - offset)
            if upper > lower:
                value = float(magnitude[lower:upper].max())
                if value > peaks[bucket]:
                    peaks[bucket] = value
        offset = end
    return peaks, offset


def compute_waveform(
    path: str | Path,
    *,
    buckets: int = WAVEFORM_BUCKETS,
    sample_rate: int = WAVEFORM_SAMPLE_RATE,
) -> dict:
    """Return normalized peak buckets and duration for one media file."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise WaveformError(f"Media file does not exist: {source}")
    if buckets < 1:
        raise WaveformError("Waveform bucket count must be positive.")

    duration = _probe_audio(source)
    total_samples = int(round(duration * sample_rate)) if duration > 0 else 0
    peaks, decoded_samples = _accumulate_peaks(
        source,
        sample_rate,
        buckets,
        total_samples or 1,
    )
    if decoded_samples <= 0:
        raise WaveformError("No decodable audio samples found.")

    # Files without duration metadata need a second pass now that the real
    # sample count is known; this keeps the bucket positions accurate.
    if total_samples <= 0:
        peaks, decoded_samples = _accumulate_peaks(
            source,
            sample_rate,
            buckets,
            decoded_samples,
        )

    peak_max = float(peaks.max()) if len(peaks) else 0.0
    if peak_max > 0:
        peaks = peaks / peak_max
    return {
        "buckets": buckets,
        "duration": round(decoded_samples / float(sample_rate), 3),
        "peaks": [round(float(value), 4) for value in peaks],
    }
