from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from collections import Counter
from typing import Any, Mapping

from moss_transcribe_diarize.transcript_parser import TranscriptSegment


@dataclass(frozen=True, slots=True)
class WindowTranscript:
    """Parsed model output for one finite analysis window."""

    index: int
    start: float
    end: float
    media_end: float
    segments: tuple[TranscriptSegment, ...]


@dataclass(frozen=True, slots=True)
class MergeStats:
    """Speaker counts around the acoustic re-identification branch."""

    speakers_before_reid: int = 0
    speakers_after_reid: int = 0
    reid_links_applied: int = 0
    reid_links_rejected: int = 0


@dataclass(frozen=True, slots=True)
class MergeResult:
    segments: list[TranscriptSegment]
    stats: MergeStats


@dataclass(slots=True)
class _Candidate:
    cid: int
    window: WindowTranscript
    start: float
    end: float
    speaker: int
    text: str
    origin: int = 0
    selected: bool = False

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) / 2.0

    @property
    def clipped(self) -> bool:
        tolerance = 0.20
        clipped_start = self.window.start > 0 and self.start - self.window.start <= tolerance
        clipped_end = self.window.end < self.window.media_end and self.window.end - self.end <= tolerance
        return clipped_start or clipped_end


def _normal(text: str) -> str:
    return "".join(char.lower() for char in text if char.isalnum())


def _similar_text(left: str, right: str) -> bool:
    left = _normal(left)
    right = _normal(right)
    if not left or not right:
        return left == right
    if left == right:
        return True
    if min(len(left), len(right)) >= 4 and (left in right or right in left):
        return True
    # Be deliberately strict: two speakers saying similar sentences (for
    # example names or recurring scripts) must not establish a speaker link.
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.82


def _text_evidence(left: str, right: str) -> float:
    """Return evidence strength without requiring whole-segment similarity.

    Overlap views can cover different amounts of a long utterance. The longest
    common phrase is still useful evidence that the speakers are the same.
    """

    left = _normal(left)
    right = _normal(right)
    if not left or not right:
        return 0.0
    if _similar_text(left, right):
        return 1.0
    match = SequenceMatcher(None, left, right, autojunk=False).find_longest_match(
        0, len(left), 0, len(right)
    )
    needed = max(3, int(min(len(left), len(right)) * 0.20))
    return match.size / needed if match.size >= needed else 0.0


def _same_utterance(left: _Candidate, right: _Candidate) -> bool:
    if left.window.index == right.window.index or left.speaker != right.speaker:
        return False
    overlap = min(left.end, right.end) - max(left.start, right.start)
    if overlap < -0.5:
        return False
    if _similar_text(left.text, right.text):
        return True
    # The same speech can be transcribed slightly differently with a different
    # left/right context. A single speaker cannot produce two long overlapping
    # turns, so high temporal overlap is duplicate evidence even when wording
    # changes. Keep the stronger transcript instead of emitting both.
    shorter = min(left.end - left.start, right.end - right.start)
    longer = max(left.end - left.start, right.end - right.start)
    if overlap <= 0 or shorter <= 0 or overlap / shorter < 0.65 or overlap / longer < 0.35:
        return False
    # Equal-looking timestamps are not enough: unrelated short and long turns
    # can be nested. Tokens and character order must also carry duplicate
    # evidence, so that re-worded ASR views merge without eating distinct text.
    return _duplicate_text_evidence(left.text, right.text)


def _duplicate_text_evidence(left: str, right: str) -> bool:
    left_normal = _normal(left)
    right_normal = _normal(right)
    if not left_normal or not right_normal:
        return False
    similarity = SequenceMatcher(None, left_normal, right_normal, autojunk=False).ratio()
    if similarity >= 0.50:
        return True
    if similarity < 0.35:
        return False
    left_tokens = [token[0] for token in _content_tokens(left)]
    right_tokens = [token[0] for token in _content_tokens(right)]
    if not left_tokens or not right_tokens:
        return False
    common = sum((Counter(left_tokens) & Counter(right_tokens)).values())
    coverage = common / float(min(len(left_tokens), len(right_tokens)))
    return coverage >= 0.65


def _assign_global_speakers(windows: list[WindowTranscript]) -> list[list[tuple[TranscriptSegment, int]]]:
    """Align local labels through adjacent-window overlap evidence.

    A local speaker is only merged with a prior identity when segments with
    matching time and text agree on the pairing. Unmatched labels receive a new
    identity rather than assuming that ``S01`` in two windows is the same voice.
    """

    if not windows:
        return []
    next_speaker = 1

    def new_speaker() -> int:
        nonlocal next_speaker
        value = next_speaker
        next_speaker += 1
        return value

    mapped: list[list[tuple[TranscriptSegment, int]]] = []
    previous_map: dict[str, int] = {}
    previous_segments: tuple[TranscriptSegment, ...] = ()

    for window_index, window in enumerate(windows):
        current_map: dict[str, int] = {}
        locals_in_order: list[str] = []
        for segment in sorted(window.segments, key=lambda item: (item.start, item.end, item.speaker)):
            if segment.speaker not in locals_in_order:
                locals_in_order.append(segment.speaker)

        weights: dict[tuple[str, str], float] = {}
        if window_index > 0:
            previous_window = windows[window_index - 1]
            overlap_start = max(window.start, previous_window.start)
            overlap_end = min(window.end, previous_window.end)
            if overlap_end > overlap_start:
                for current_local in locals_in_order:
                    for current_segment in window.segments:
                        if current_segment.speaker != current_local:
                            continue
                        current_start = window.start + current_segment.start
                        current_end = window.start + current_segment.end
                        if current_end <= overlap_start or current_start >= overlap_end:
                            continue
                        for previous_segment in previous_segments:
                            previous_start = previous_window.start + previous_segment.start
                            previous_end = previous_window.start + previous_segment.end
                            duration = min(current_end, previous_end) - max(current_start, previous_start)
                            duration = min(duration, overlap_end - overlap_start)
                            if duration <= 0:
                                continue
                            evidence = _text_evidence(current_segment.text, previous_segment.text)
                            if not evidence:
                                continue
                            key = (current_local, previous_segment.speaker)
                            weights[key] = weights.get(key, 0.0) + duration * evidence

        used_global: set[int] = set()
        for (current_local, previous_local), weight in sorted(
            weights.items(), key=lambda item: (-item[1], item[0])
        ):
            if current_local in current_map or weight <= 0:
                continue
            global_id = previous_map.get(previous_local)
            if global_id is None or global_id in used_global:
                continue
            current_map[current_local] = global_id
            used_global.add(global_id)

        for local in locals_in_order:
            if local not in current_map:
                current_map[local] = new_speaker()

        mapped.append([(segment, current_map[segment.speaker]) for segment in window.segments])
        previous_map = current_map
        previous_segments = window.segments
    return mapped


def _ownership(windows: list[WindowTranscript]) -> list[tuple[float, float]]:
    """Partition the timeline at the middle of each adjacent overlap."""

    cores: list[tuple[float, float]] = []
    for index, window in enumerate(windows):
        start = 0.0 if index == 0 else cores[-1][1]
        if index == len(windows) - 1:
            end = window.media_end
        else:
            following = windows[index + 1]
            if following.start <= window.end:
                end = (window.end + following.start) / 2.0
            else:
                # Defensive fallback; the planner should always produce a
                # contiguous cover. A real gap must not be silently claimed.
                end = window.end
        cores.append((start, end))
    return cores


def _group_candidates(candidates: list[_Candidate]) -> list[list[_Candidate]]:
    parent = list(range(len(candidates)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    # Candidates from unrelated windows rarely overlap. Sorting lets the inner
    # scan stop once intervals cannot overlap, avoiding quadratic work in the
    # length of the media.
    ordered = sorted(range(len(candidates)), key=lambda item: candidates[item].start)
    for position, left_index in enumerate(ordered):
        left = candidates[left_index]
        for right_index in ordered[position + 1 :]:
            right = candidates[right_index]
            if right.start > left.end + 0.5:
                break
            if _same_utterance(left, right):
                union(left_index, right_index)

    groups: dict[int, list[_Candidate]] = {}
    for index, candidate in enumerate(candidates):
        groups.setdefault(find(index), []).append(candidate)
    return list(groups.values())


def _join_text(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    left_normal = _normal(left)
    right_normal = _normal(right)
    if left_normal and left_normal in right_normal:
        return right
    if right_normal and right_normal in left_normal:
        return left
    maximum = min(len(left), len(right))
    for overlap in range(maximum, 0, -1):
        if left[-overlap:].lower() == right[:overlap].lower():
            return left + right[overlap:]
    separator = " " if left[-1:].isascii() and left[-1:].isalnum() and right[:1].isascii() and right[:1].isalnum() else ""
    return left + separator + right


def _merge_partials(group: list[_Candidate]) -> TranscriptSegment | None:
    ends = [candidate for candidate in group if candidate.clipped]
    for left in ends:
        for right in ends:
            if left is right or left.window.index == right.window.index:
                continue
            if left.start >= right.start or left.end > right.end + 0.5:
                continue
            # One piece must lose the beginning and the other the end. Joining
            # two copies of the same middle would duplicate text.
            left_has_start = left.start - left.window.start > 0.20
            right_has_end = right.window.end - right.end > 0.20
            if not left_has_start or not right_has_end:
                continue
            text = _join_text(left.text, right.text)
            if _normal(text) == _normal(left.text) or _normal(text) == _normal(right.text):
                continue
            return TranscriptSegment(
                start=min(left.start, right.start),
                end=max(left.end, right.end),
                speaker=left.window.segments[0].speaker,
                text=text.strip(),
            )
    return None


_TOKEN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]|[^\W_]+|[^\w\s]")


def _content_tokens(text: str) -> list[tuple[str, int, int]]:
    tokens: list[tuple[str, int, int]] = []
    for match in _TOKEN_RE.finditer(text):
        surface = match.group(0)
        normalized = "".join(char.lower() for char in surface if char.isalnum())
        if normalized:
            tokens.append((normalized, match.start(), match.end()))
    return tokens


def _longest_token_overlap(left: list[str], right: list[str]) -> int:
    """Longest suffix of left equal to a prefix of right, in linear time."""

    if not left or not right:
        return 0
    sequence = right + ["\x00mtd-separator"] + left
    prefix = [0] * len(sequence)
    for index in range(1, len(sequence)):
        candidate = prefix[index - 1]
        while candidate and sequence[index] != sequence[candidate]:
            candidate = prefix[candidate - 1]
        if sequence[index] == sequence[candidate]:
            candidate += 1
        prefix[index] = candidate
    return min(prefix[-1], len(left), len(right))


def _trim_duplicate_prefix(previous: TranscriptSegment, current: TranscriptSegment) -> TranscriptSegment | None:
    """Cut words already present at the end of the preceding own-time segment."""

    left = _content_tokens(previous.text)
    right = _content_tokens(current.text)
    if not left or not right:
        return current
    overlap = _longest_token_overlap([token[0] for token in left], [token[0] for token in right])
    if overlap == 0:
        return current
    matched_chars = sum(len(right[index][0]) for index in range(overlap))
    if overlap < 2 and matched_chars < 4:
        return current
    cut = right[overlap - 1][2]
    remaining = current.text[cut:].lstrip(" \t\r\n.,;:!?，。；：！？、")
    if not remaining:
        return None
    progress = cut / max(1, len(current.text))
    estimated = current.start + (current.end - current.start) * progress
    new_start = max(previous.end, estimated)
    if new_start >= current.end - 1e-6:
        return None
    return TranscriptSegment(
        start=new_start,
        end=current.end,
        speaker=current.speaker,
        text=remaining,
    )


def _apply_speaker_aliases(
    mapped: list[list[tuple[TranscriptSegment, int]]],
    windows: list[WindowTranscript],
    speaker_aliases: Mapping[tuple[Any, str], Any] | None,
) -> tuple[dict[int, int], int, int]:
    """Fold re-identification aliases into the overlap-aligned identities.

    Aliases are defined per window-local speaker. A union is rejected when the
    two identity groups contain different local speakers from the same window:
    the diarizer already separated those voices, and re-identification must
    never collapse them.
    """

    local_to_global: dict[tuple[Any, str], int] = {}
    global_windows: dict[int, dict[int, str]] = {}
    for window, items in zip(windows, mapped):
        for segment, speaker in items:
            local_to_global[(window.index, segment.speaker)] = speaker
            global_windows.setdefault(speaker, {})[window.index] = segment.speaker
    canonical = {speaker: speaker for speaker in global_windows}
    if not speaker_aliases:
        return canonical, 0, 0

    groups: dict[Any, set[int]] = {}
    for key, alias in speaker_aliases.items():
        speaker = local_to_global.get(key)
        if speaker is not None:
            groups.setdefault(alias, set()).add(speaker)

    parent = {speaker: speaker for speaker in global_windows}
    members = {speaker: dict(global_windows[speaker]) for speaker in global_windows}
    sizes = {speaker: len(items) for speaker, items in members.items()}

    def find(speaker: int) -> int:
        root = speaker
        while parent[root] != root:
            root = parent[root]
        while parent[speaker] != speaker:
            parent[speaker], speaker = root, parent[speaker]
        return root

    applied = 0
    rejected = 0
    for alias in sorted(groups, key=repr):
        members_in_group = sorted(
            groups[alias], key=lambda item: (min(members[find(item)]), item)
        )
        base: int | None = None
        for speaker in members_in_group:
            root = find(speaker)
            if base is None:
                base = root
                continue
            base_root = find(base)
            if root == base_root:
                continue
            if any(window in members[root] for window in members[base_root]):
                rejected += 1
                continue
            if sizes[base_root] < sizes[root]:
                base_root, root = root, base_root
            parent[root] = base_root
            members[base_root].update(members[root])
            del members[root]
            sizes[base_root] += sizes[root]
            del sizes[root]
            base = base_root
            applied += 1
    canonical = {speaker: find(speaker) for speaker in global_windows}
    return canonical, applied, rejected


def assemble_window_transcripts(
    windows: list[WindowTranscript],
    *,
    speaker_aliases: Mapping[tuple[Any, str], Any] | None = None,
) -> list[TranscriptSegment]:
    """Merge locally labelled window transcripts into one global timeline."""

    return assemble_window_transcripts_detailed(
        windows, speaker_aliases=speaker_aliases
    ).segments


def assemble_window_transcripts_detailed(
    windows: list[WindowTranscript],
    *,
    speaker_aliases: Mapping[tuple[Any, str], Any] | None = None,
) -> MergeResult:
    """Merge window transcripts and report the re-identification effect."""

    windows = sorted(windows, key=lambda item: (item.start, item.end, item.index))
    if not windows:
        return MergeResult(segments=[], stats=MergeStats())
    mapped = _assign_global_speakers(windows)
    canonical, links_applied, links_rejected = _apply_speaker_aliases(
        mapped, windows, speaker_aliases
    )
    candidates: list[_Candidate] = []
    for window, items in zip(windows, mapped):
        origins = {segment.speaker: speaker for segment, speaker in items}
        for segment, speaker in items:
            start = max(window.start, min(window.end, segment.start + window.start))
            end = max(start, min(window.end, segment.end + window.start))
            if end <= start:
                continue
            candidates.append(
                _Candidate(
                    cid=len(candidates),
                    window=window,
                    start=start,
                    end=end,
                    speaker=canonical.get(speaker, speaker),
                    text=segment.text,
                    origin=origins.get(segment.speaker, speaker),
                )
            )

    cores = _ownership(windows)
    core_by_index = {window.index: core for window, core in zip(windows, cores)}
    for candidate in candidates:
        core_start, core_end = core_by_index[candidate.window.index]
        candidate.selected = core_start <= candidate.midpoint < core_end

    result: list[tuple[int, TranscriptSegment, int, int]] = []
    for group in _group_candidates(candidates):
        owned = [candidate for candidate in group if candidate.selected]
        if not owned:
            continue
        # Prefer an unclipped view from any overlapping window. Only when none
        # exists do we try to join complementary edge fragments.
        complete = [candidate for candidate in group if not candidate.clipped]
        if complete:
            chosen = max(complete, key=lambda candidate: (len(_normal(candidate.text)), candidate.end - candidate.start))
            start, end, text = chosen.start, chosen.end, chosen.text
            source_window = chosen.window.index
        else:
            joined = _merge_partials(group)
            if joined is not None:
                start, end, text = joined.start, joined.end, joined.text
                source_window = owned[0].window.index
            else:
                chosen = max(owned, key=lambda candidate: (len(_normal(candidate.text)), candidate.end - candidate.start))
                start, end, text = chosen.start, chosen.end, chosen.text
                source_window = chosen.window.index
        speaker = owned[0].speaker
        result.append(
            (
                speaker,
                TranscriptSegment(start=start, end=end, speaker=str(speaker), text=text.strip()),
                source_window,
                owned[0].origin,
            )
        )

    speakers_before = len({item[3] for item in result})
    # Remap internal identities to stable public Sxx ids by first appearance.
    result.sort(key=lambda item: (item[1].start, item[1].end, item[0], item[1].text))
    stitched: list[tuple[int, TranscriptSegment, int, int]] = []
    for speaker, segment, source_window, origin in result:
        if (
            stitched
            and stitched[-1][2] != source_window
            and stitched[-1][0] == speaker
            and stitched[-1][1].end - segment.start > 0.05
        ):
            trimmed = _trim_duplicate_prefix(stitched[-1][1], segment)
            if trimmed is None:
                continue
            segment = trimmed
        stitched.append((speaker, segment, source_window, origin))

    labels: dict[int, str] = {}
    output: list[TranscriptSegment] = []
    for speaker, segment, _source_window, _origin in stitched:
        if not segment.text:
            continue
        labels.setdefault(speaker, f"S{len(labels) + 1:02d}")
        output.append(
            TranscriptSegment(
                start=round(segment.start, 3),
                end=round(segment.end, 3),
                speaker=labels[speaker],
                text=segment.text,
            )
        )
    return MergeResult(
        segments=output,
        stats=MergeStats(
            speakers_before_reid=speakers_before,
            speakers_after_reid=len(labels),
            reid_links_applied=links_applied,
            reid_links_rejected=links_rejected,
        ),
    )


def transcript_text(segments: list[TranscriptSegment]) -> str:
    return "".join(
        f"[{segment.start:.3f}][{segment.speaker}]{segment.text}[{segment.end:.3f}]"
        for segment in segments
    )
