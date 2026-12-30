"""Cross-window speaker re-identification for long-media transcripts.

Each model window diarizes speakers locally: ``S01`` in window 0 and ``S01``
in window 5 need not be the same person. Adjacent overlap keeps many local
labels aligned, but a voice can disappear for minutes and return with no
overlapping utterance, leaving duplicate global identities.

This module extracts a voiceprint for every window-local speaker from the
canonical audio and clusters voiceprints across all successful windows. The
default embedder is dependency-free apart from the project's existing
``librosa``/``numpy`` stack: it summarizes the voiced MFCC frames of each
local speaker and pools the within-speaker frame scatter of the recording to
whiten the voiceprints. Whitening makes the comparison specific to the
recording's own channel and content variability instead of relying on a
fixed, corpus-trained threshold.

The reidentifier is deliberately conservative:

* a local speaker with too little speech gets no voiceprint and is never
  merged through this branch;
* two different local speakers inside the same window are never merged,
  even if their voiceprints happen to be close;
* average-linkage clustering only merges clusters whose mean pairwise
  similarity reaches the configured threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from pathlib import Path
from typing import Any, Hashable, Protocol, Sequence, runtime_checkable

import numpy as np

from moss_transcribe_diarize.transcript_parser import TranscriptSegment

from .audio import SAMPLING_RATE, read_audio_range


DEFAULT_WHITENED_THRESHOLD = 0.75
"""Cosine threshold for whitened MFCC voiceprints, calibrated on speech clips."""
DEFAULT_RAW_THRESHOLD = 0.80
"""Cosine threshold used when an embedder supplies no frame-level scatter."""


@dataclass(frozen=True, slots=True)
class VoiceFeatures:
    """One local speaker's raw voice representation and optional frame scatter.

    ``embedding`` is the speaker-level vector. ``scatter`` is the sum of outer
    products of each voiced frame around ``embedding`` and ``frames`` is the
    number of frames used. Embedders that already produce a discriminative
    utterance embedding can omit both and only provide ``embedding``.
    """

    embedding: np.ndarray
    scatter: np.ndarray | None = None
    frames: int = 0


@runtime_checkable
class VoiceEmbedder(Protocol):
    """Turns one local speaker's audio samples into a voiceprint."""

    def embed(self, samples: np.ndarray, sampling_rate: int) -> VoiceFeatures | np.ndarray | None:
        ...


class MfccVoiceEmbedder:
    """Lightweight MFCC voiceprint with frame-level statistics for whitening."""

    name = "mfcc"
    frame_length = 400
    hop_length = 160
    n_mels = 40
    n_mfcc = 20
    fmin = 60.0
    fmax = 7600.0
    silence_ratio = 0.08

    def embed(self, samples: np.ndarray, sampling_rate: int = SAMPLING_RATE) -> VoiceFeatures | None:
        try:
            import librosa
        except Exception:
            return None
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size < self.frame_length * 2:
            return None
        if not np.all(np.isfinite(audio)):
            audio = np.nan_to_num(audio, copy=False)
        if sampling_rate != SAMPLING_RATE:
            audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=SAMPLING_RATE)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak <= 1e-5:
            return None
        audio = audio - float(audio.mean())
        try:
            spectrum = np.abs(
                librosa.stft(audio, n_fft=self.frame_length, hop_length=self.hop_length)
            ) ** 2
            mel = librosa.feature.melspectrogram(
                S=spectrum,
                sr=SAMPLING_RATE,
                n_mels=self.n_mels,
                fmin=self.fmin,
                fmax=self.fmax,
            )
            log_mel = librosa.power_to_db(mel, ref=np.max)
            mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=self.n_mfcc)
            rms = librosa.feature.rms(
                y=audio,
                frame_length=self.frame_length,
                hop_length=self.hop_length,
            )[0]
        except Exception:
            return None
        usable = min(mfcc.shape[1], rms.shape[0])
        if usable < 10:
            return None
        # Drop c0: it mainly tracks gain and the recording channel. Keep the
        # cepstral envelope (c1..c16) which carries vocal-tract information.
        frames = mfcc[1:17, :usable].T.astype(np.float64)
        energy = rms[:usable]
        gate = max(float(energy.max()) * self.silence_ratio, 1e-4)
        active = energy > gate
        if int(active.sum()) < 10:
            active = energy >= np.percentile(energy, 50)
        voiced = frames[active]
        if voiced.shape[0] < 10:
            return None
        mean = voiced.mean(axis=0)
        if not np.all(np.isfinite(mean)):
            return None
        centered = voiced - mean
        scatter = centered.T @ centered
        return VoiceFeatures(
            embedding=mean,
            scatter=scatter,
            frames=int(voiced.shape[0]),
        )


@dataclass(frozen=True, slots=True)
class SpeakerReidConfig:
    """Configuration for cross-window speaker re-identification."""

    enabled: bool = True
    min_speech_seconds: float = 1.5
    max_speech_seconds: float = 30.0
    similarity_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.min_speech_seconds < 0:
            raise ValueError("min_speech_seconds must be non-negative.")
        if self.max_speech_seconds <= 0 or self.max_speech_seconds < self.min_speech_seconds:
            raise ValueError("max_speech_seconds must be positive and at least min_speech_seconds.")
        if self.similarity_threshold is not None:
            if not 0.0 < self.similarity_threshold < 1.0:
                raise ValueError("similarity_threshold must be between 0 and 1.")

    def threshold_for(self, metric: str) -> float:
        if self.similarity_threshold is not None:
            return self.similarity_threshold
        if metric == "whitened":
            return DEFAULT_WHITENED_THRESHOLD
        return DEFAULT_RAW_THRESHOLD


@dataclass(frozen=True, slots=True)
class SpeakerReidStats:
    voiceprints: int = 0
    skipped: int = 0
    clusters: int = 0
    merged_voiceprints: int = 0
    windows: int = 0
    metric: str = "cosine"
    threshold: float = DEFAULT_RAW_THRESHOLD


@dataclass(slots=True)
class _Voiceprint:
    key: tuple[Hashable, str]
    window: Hashable
    embedding: np.ndarray
    scatter: np.ndarray | None
    frames: int


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return matrix / norms


def _whiten(
    embeddings: np.ndarray,
    scatter: np.ndarray,
    frames: int,
    *,
    shrinkage: float = 0.1,
    eigenvalue_floor: float = 1e-3,
) -> np.ndarray | None:
    """Whiten speaker vectors by the pooled within-speaker frame covariance."""

    if frames <= 0 or not np.all(np.isfinite(scatter)):
        return None
    covariance = np.asarray(scatter, dtype=np.float64) / float(frames)
    diagonal = np.diag(np.diag(covariance))
    covariance = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError:
        return None
    if eigenvalues.size == 0:
        return None
    largest = float(eigenvalues.max())
    if not np.isfinite(largest) or largest <= 0:
        return None
    eigenvalues = np.maximum(eigenvalues, largest * eigenvalue_floor)
    whitening = (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T
    transformed = np.asarray(embeddings, dtype=np.float64) @ whitening
    if not np.all(np.isfinite(transformed)):
        return None
    return transformed


def _average_linkage(
    similarity: np.ndarray,
    window_members: list[set[Hashable]],
    threshold: float,
) -> list[int]:
    """Agglomerative average-linkage clustering with cannot-link windows.

    Each input voiceprint is one window-local speaker. Two clusters that both
    contain a speaker from the same window cannot be merged. Similarity between
    clusters is the mean similarity over all member pairs. The heap keeps the
    best candidate first and stale entries are discarded by version.
    """

    count = similarity.shape[0]
    if count <= 1:
        return list(range(count))
    sizes = [1] * count
    active = [True] * count
    sums = np.array(similarity, dtype=np.float64, copy=True)
    np.fill_diagonal(sums, 0.0)
    versions = [0] * count
    members = [[index] for index in range(count)]
    heap: list[tuple[float, int, int, int, int]] = []

    def allowed(left: int, right: int) -> bool:
        return window_members[left].isdisjoint(window_members[right])

    def push(left: int, right: int) -> None:
        if left == right or not active[left] or not active[right]:
            return
        if not allowed(left, right):
            return
        average = sums[left, right] / float(sizes[left] * sizes[right])
        if average >= threshold:
            heapq.heappush(heap, (-average, left, right, versions[left], versions[right]))

    for left in range(count):
        for right in range(left + 1, count):
            push(left, right)

    while heap:
        _negative, left, right, left_version, right_version = heapq.heappop(heap)
        if not active[left] or not active[right]:
            continue
        if versions[left] != left_version or versions[right] != right_version:
            continue
        if not allowed(left, right):
            continue
        average = sums[left, right] / float(sizes[left] * sizes[right])
        if average < threshold:
            # Every remaining non-stale candidate is no better than this one.
            break
        # Merge the right cluster into the left one.
        active[right] = False
        versions[left] += 1
        for other in range(count):
            if other == left or other == right or not active[other]:
                continue
            combined = sums[left, other] + sums[right, other]
            sums[left, other] = combined
            sums[other, left] = combined
        sizes[left] += sizes[right]
        window_members[left] = window_members[left] | window_members[right]
        members[left].extend(members[right])
        for other in range(count):
            if other != left and active[other]:
                push(left, other)

    labels = [0] * count
    for root in range(count):
        if active[root]:
            for index in members[root]:
                labels[index] = root
    return labels


class SpeakerReidentifier:
    """Collect voiceprints from successful windows and cluster identities.

    Call :meth:`register_window` once after each window recognition succeeds.
    Registration re-runs cross-window clustering, so the aliases returned by
    :meth:`aliases` are always current even though later windows may refine
    earlier decisions.
    """

    def __init__(
        self,
        embedder: VoiceEmbedder | None = None,
        config: SpeakerReidConfig | None = None,
    ):
        self.embedder: VoiceEmbedder = embedder or MfccVoiceEmbedder()
        self.config = config or SpeakerReidConfig()
        self._voiceprints: dict[tuple[Hashable, str], _Voiceprint] = {}
        self._skipped: set[tuple[Hashable, str]] = set()
        self._aliases: dict[tuple[Hashable, str], int] = {}
        self._registered_windows: set[Hashable] = set()
        self._cluster_count = 0
        self._metric = "cosine"
        self._threshold = self.config.threshold_for("cosine")

    @property
    def window_count(self) -> int:
        return len(self._registered_windows)

    def stats(self) -> SpeakerReidStats:
        voiceprints = len(self._voiceprints)
        return SpeakerReidStats(
            voiceprints=voiceprints,
            skipped=len(self._skipped),
            clusters=self._cluster_count,
            merged_voiceprints=max(0, voiceprints - self._cluster_count),
            windows=len(self._registered_windows),
            metric=self._metric,
            threshold=self._threshold,
        )

    def aliases(self) -> dict[tuple[Hashable, str], int]:
        """Map every registered ``(window, local speaker)`` to its cluster id."""

        return dict(self._aliases)

    def window_aliases(self, window_key: Hashable) -> dict[str, int]:
        return {
            speaker: cluster
            for (owner, speaker), cluster in self._aliases.items()
            if owner == window_key
        }

    def register_window(
        self,
        window_key: Hashable,
        segments: Sequence[TranscriptSegment],
        spool_path: str | Path,
        *,
        window_start: float = 0.0,
    ) -> dict[str, int]:
        """Extract voiceprints for one successful window and re-cluster.

        ``segments`` use window-local timestamps; ``window_start`` is the
        window's global start in seconds. The analysis reads only bounded
        pieces of ``spool_path`` (the canonical 16 kHz mono WAV).
        """

        self._forget_window(window_key)
        ordered = sorted(segments, key=lambda item: (item.start, item.end, item.speaker))
        grouped: dict[str, list[TranscriptSegment]] = {}
        for segment in ordered:
            if segment.end <= segment.start:
                continue
            grouped.setdefault(segment.speaker, []).append(segment)
        for speaker, own_segments in grouped.items():
            key = (window_key, speaker)
            samples, raw_seconds = self._collect_samples(
                spool_path, own_segments, window_start
            )
            if samples.size == 0:
                self._skipped.add(key)
                continue
            features = self._embed(samples)
            if features is None:
                self._skipped.add(key)
                continue
            embedding = np.asarray(features.embedding, dtype=np.float64).reshape(-1)
            if embedding.size == 0 or not np.all(np.isfinite(embedding)):
                self._skipped.add(key)
                continue
            if features.frames > 0:
                speech_seconds = features.frames * MfccVoiceEmbedder.hop_length / float(SAMPLING_RATE)
            else:
                speech_seconds = raw_seconds
            if speech_seconds + 1e-9 < self.config.min_speech_seconds:
                self._skipped.add(key)
                continue
            scatter = features.scatter
            if scatter is not None:
                scatter = np.asarray(scatter, dtype=np.float64)
                if scatter.shape != (embedding.size, embedding.size) or not np.all(np.isfinite(scatter)):
                    scatter = None
            self._voiceprints[key] = _Voiceprint(
                key=key,
                window=window_key,
                embedding=embedding,
                scatter=scatter,
                frames=int(features.frames),
            )
        self._registered_windows.add(window_key)
        self._recluster()
        return self.window_aliases(window_key)

    def _embed(self, samples: np.ndarray) -> VoiceFeatures | None:
        result = self.embedder.embed(samples, SAMPLING_RATE)
        if result is None:
            return None
        if isinstance(result, VoiceFeatures):
            return result
        array = np.asarray(result, dtype=np.float64)
        if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
            return None
        return VoiceFeatures(embedding=array)

    def _collect_samples(
        self,
        spool_path: str | Path,
        segments: Sequence[TranscriptSegment],
        window_start: float,
    ) -> tuple[np.ndarray, float]:
        maximum = max(1, int(round(self.config.max_speech_seconds * SAMPLING_RATE)))
        chunks: list[np.ndarray] = []
        collected = 0
        for segment in segments:
            if collected >= maximum:
                break
            start = int(round((window_start + segment.start) * SAMPLING_RATE))
            end = int(round((window_start + segment.end) * SAMPLING_RATE))
            if end <= start:
                continue
            chunk = read_audio_range(spool_path, start, end, max_frames=maximum - collected)
            if chunk.size == 0:
                continue
            chunks.append(chunk)
            collected += int(chunk.size)
        if not chunks:
            return np.empty(0, dtype=np.float32), 0.0
        samples = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        return samples, samples.size / float(SAMPLING_RATE)

    def _forget_window(self, window_key: Hashable) -> None:
        for key in [key for key in self._voiceprints if key[0] == window_key]:
            del self._voiceprints[key]
        for key in [key for key in self._skipped if key[0] == window_key]:
            self._skipped.discard(key)
        for key in [key for key in self._aliases if key[0] == window_key]:
            del self._aliases[key]

    def _recluster(self) -> None:
        aliases: dict[tuple[Hashable, str], int] = {}
        # Speakers without a usable voiceprint stay singleton identities.
        for index, key in enumerate(sorted(self._skipped, key=repr)):
            aliases[key] = -(index + 1)
        keys = list(self._voiceprints.keys())
        cluster_count = 0
        metric = "cosine"
        if keys:
            embeddings = np.stack([self._voiceprints[key].embedding for key in keys])
            scatters = [self._voiceprints[key].scatter for key in keys]
            frames = [self._voiceprints[key].frames for key in keys]
            transformed: np.ndarray | None = None
            if all(scatter is not None and count > 0 for scatter, count in zip(scatters, frames)):
                pooled = np.zeros_like(scatters[0], dtype=np.float64)
                for scatter in scatters:
                    pooled = pooled + scatter
                transformed = _whiten(embeddings, pooled, sum(frames))
                if transformed is not None:
                    metric = "whitened"
            if transformed is None:
                transformed = embeddings
            unit = _normalize_rows(transformed)
            similarity = unit @ unit.T
            windows = [{self._voiceprints[key].window} for key in keys]
            threshold = self.config.threshold_for(metric)
            labels = _average_linkage(similarity, windows, threshold)
            label_to_cluster: dict[int, int] = {}
            for index, label in enumerate(labels):
                if label not in label_to_cluster:
                    label_to_cluster[label] = len(label_to_cluster)
                aliases[keys[index]] = label_to_cluster[label]
            cluster_count = len(label_to_cluster)
        self._aliases = aliases
        self._cluster_count = cluster_count
        self._metric = metric
        self._threshold = self.config.threshold_for(metric)
