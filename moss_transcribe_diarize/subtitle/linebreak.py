"""Natural, single-line breaking of subtitle text.

The recogniser often returns whole sentences in one segment.  Burned-in
subtitles either overflow horizontally (when wrapping is disabled, which is
what the ASS exporter does) or cover the video with many auto-wrapped lines.
This module splits such text into subtitle-sized single lines without
rewriting words: breaks are preferred after sentence and clause punctuation,
then at spaces, and only fall back to a hard break inside an over-long token.
"""

from __future__ import annotations

import math
import re
import unicodedata

DEFAULT_MAX_CHARS = 30

# Boundary preferences.  Lower is better; a negative sentence cost rewards
# keeping sentence edges when the extra line is still reasonably sized.
_SENTENCE_BREAK_COST = -25.0
_CLAUSE_BREAK_COST = 8.0
_SPACE_BREAK_COST = 25.0
_CJK_BREAK_COST = 70.0
_NUMERIC_HAN_BREAK_COST = 200.0
_BAD_BREAK_COST = 800.0

# Chunk shape preferences.  BALANCE_WEIGHT only breaks ties between otherwise
# equal break choices; SHORT_CHUNK_WEIGHT prevents one- or two-character
# orphans when an arbitrary mid-sentence break is unavoidable.
_BALANCE_WEIGHT = 0.25
_SHORT_CHUNK_WEIGHT = 400.0

_SENTENCE_ENDINGS = frozenset("。！？!?…")
_CLAUSE_ENDINGS = frozenset("，,、：:；;—–")
_CLOSERS = frozenset("”’」』）》】］〕〉》｝\"')]}")
_OPENERS = frozenset("“‘「『（(【[《〈{［｛")
_NO_BREAK_BEFORE = (
    _CLOSERS
    | _SENTENCE_ENDINGS
    | _CLAUSE_ENDINGS
    | frozenset(".,!?;:")
    | frozenset("%‰℃°′″")
)
_NO_BREAK_AFTER = _OPENERS | frozenset("$¥￥£€#＃")

_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "no.",
        "fig.",
        "inc.",
        "ltd.",
        "co.",
        "a.m.",
        "p.m.",
        "u.s.",
        "u.k.",
        "approx.",
        "dept.",
        "est.",
    }
)

# Spans whose interior must not be broken.  Numbers, acronyms and apostrophe
# words are hard-protected.  URLs, e-mail addresses and domains are only
# soft-protected: if one is longer than the line limit, breaking after a URL
# separator ("/", "?", "&", ...) is much better than cutting a word in half.
_HARD_PROTECTED_PATTERNS = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"\d+(?:[.,:/\-]\d+)+"),
    re.compile(r"(?:[A-Za-z]\.){2,}"),
    re.compile(r"[^\W_]+(?:['’][^\W_]+)+", re.UNICODE),
)
_SOFT_PROTECTED_PATTERNS = (
    re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9._-])(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/[^\s]*)?"),
)
_URL_SEPARATORS = frozenset("/?&=#._-")
_SOFT_BREAK_COST = 55.0

_WHITESPACE_RE = re.compile(r"\s+", re.UNICODE)


def normalize_subtitle_text(text: str) -> str:
    """Collapse a segment to a single trimmed line.

    Newlines between CJK characters are removed outright (they are usually
    model formatting artefacts); every other whitespace run becomes one space.
    """
    if not isinstance(text, str):
        text = str(text or "")

    def replace(match: re.Match[str]) -> str:
        run = match.group(0)
        if "\n" in run or "\r" in run:
            before = text[match.start() - 1] if match.start() > 0 else ""
            after = text[match.end()] if match.end() < len(text) else ""
            if before and after and _is_cjk(before) and _is_cjk(after):
                return ""
        return " "

    return _WHITESPACE_RE.sub(replace, text).strip()


def split_subtitle_text(text: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split ``text`` into natural single-line subtitle chunks.

    Every returned chunk is non-empty, contains no newline and is at most
    ``max_chars`` characters long.  Concatenating the chunks preserves every
    non-whitespace character of the input in order; whitespace at a break is
    consumed by the line break.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    normalized = normalize_subtitle_text(text)
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    length = len(normalized)
    protected = _protected_positions(normalized)
    target = length / max(1, math.ceil(length / max_chars))
    soft_min = max(2, min(10, max_chars // 3))

    boundary_costs = [_break_cost(normalized, pos, protected) for pos in range(length + 1)]
    infinity = float("inf")
    best_cost = [infinity] * (length + 1)
    best_count = [0] * (length + 1)
    previous = [-1] * (length + 1)
    best_cost[0] = 0.0

    for start in range(length):
        if best_cost[start] == infinity:
            continue
        for end in range(start + 1, length + 1):
            chunk = normalized[start:end].strip()
            if len(chunk) > max_chars:
                break
            if not chunk:
                continue
            cost = best_cost[start] + _chunk_cost(
                chunk,
                target=target,
                soft_min=soft_min,
                max_chars=max_chars,
            )
            if end < length:
                cost += boundary_costs[end]
            count = best_count[start] + 1
            is_better = cost < best_cost[end] - 1e-9 or (
                abs(cost - best_cost[end]) <= 1e-9 and count < best_count[end]
            )
            if is_better:
                best_cost[end] = cost
                best_count[end] = count
                previous[end] = start

    chunks: list[str] = []
    position = length
    while position > 0:
        start = previous[position]
        if start < 0:
            # The dynamic program always finds a path (single characters are
            # valid chunks); this is only a defensive fallback.
            chunks = [normalized[i : i + max_chars] for i in range(0, length, max_chars)]
            return chunks
        chunk = normalized[start:position].strip()
        if chunk:
            chunks.append(chunk)
        position = start
    chunks.reverse()
    return chunks


def allocate_subtitle_times(
    start: float,
    end: float,
    chunks: list[str],
) -> list[tuple[float, float]]:
    """Partition ``[start, end]`` over ``chunks`` by spoken-text weight.

    The first chunk keeps the original start and the last chunk keeps the
    original end.  Boundaries are monotonic and rounded to milliseconds so
    exported timestamps stay stable.
    """
    start_value = float(start)
    end_value = max(start_value, float(end))
    if len(chunks) <= 1:
        return [(start_value, end_value)]

    weights = [max(1, sum(1 for char in chunk if not char.isspace())) for chunk in chunks]
    total_weight = sum(weights)
    duration = end_value - start_value
    times: list[tuple[float, float]] = []
    cursor = start_value
    cumulative = 0
    for index, weight in enumerate(weights):
        cumulative += weight
        if index == len(weights) - 1:
            boundary = end_value
        else:
            boundary = round(start_value + duration * (cumulative / total_weight), 6)
            boundary = min(max(boundary, cursor), end_value)
        times.append((cursor, boundary))
        cursor = boundary
    return times


def _chunk_cost(chunk: str, *, target: float, soft_min: int, max_chars: int) -> float:
    length = len(chunk)
    cost = _BALANCE_WEIGHT * (((length - target) / max_chars) ** 2)
    if length < soft_min and _trailing_punctuation_kind(chunk, len(chunk) - 1) != "sentence":
        deficit = (soft_min - length) / soft_min
        cost += _SHORT_CHUNK_WEIGHT * deficit * deficit
    return cost


def _break_cost(text: str, position: int, protected: dict[int, float]) -> float:
    length = len(text)
    if position <= 0 or position >= length:
        return 0.0

    left_index = position - 1
    while left_index >= 0 and text[left_index].isspace():
        left_index -= 1
    right_index = position
    while right_index < length and text[right_index].isspace():
        right_index += 1
    if left_index < 0 or right_index >= length:
        return 0.0

    left = text[left_index]
    right = text[right_index]
    has_space = left_index != position - 1 or right_index != position

    if right in _NO_BREAK_BEFORE:
        return _BAD_BREAK_COST
    if left in _NO_BREAK_AFTER:
        return _BAD_BREAK_COST
    if position in protected:
        return protected[position]
    if _breaks_inside_grapheme(left, right):
        return _BAD_BREAK_COST

    punctuation = _trailing_punctuation_kind(text, left_index)
    if punctuation == "sentence":
        return _SENTENCE_BREAK_COST
    if punctuation == "clause":
        return _CLAUSE_BREAK_COST
    if has_space:
        return _SPACE_BREAK_COST

    if _is_word_char(left) and _is_word_char(right):
        return _BAD_BREAK_COST
    if (left.isdigit() and _is_han(right)) or (_is_han(left) and right.isdigit()):
        return _NUMERIC_HAN_BREAK_COST
    if _is_cjk(left) or _is_cjk(right):
        return _CJK_BREAK_COST
    # Between two non-CJK symbols (for example "/" or "-") a break is legal
    # but still less natural than a space.
    return _CJK_BREAK_COST


def _trailing_punctuation_kind(text: str, end_index: int) -> str | None:
    index = end_index
    while index >= 0 and text[index] in _CLOSERS:
        index -= 1
    if index < 0:
        return None
    char = text[index]
    if char == ".":
        if _is_abbreviation(text, index):
            return "clause"
        following_index = index + 1
        while following_index < len(text) and (
            text[following_index] in _CLOSERS or text[following_index].isspace()
        ):
            following_index += 1
        if following_index >= len(text):
            return "sentence"
        following = text[following_index]
        if following.isupper() or following.isdigit() or _is_cjk(following) or following in _OPENERS:
            return "sentence"
        return "clause"
    if char in _SENTENCE_ENDINGS:
        return "sentence"
    if char in _CLAUSE_ENDINGS:
        return "clause"
    return None


def _is_abbreviation(text: str, period_index: int) -> bool:
    start = period_index
    while start > 0 and (text[start - 1].isalpha() or text[start - 1] == "."):
        start -= 1
    return text[start : period_index + 1].lower() in _ABBREVIATIONS


def _protected_positions(text: str) -> dict[int, float]:
    protected: dict[int, float] = {}
    for pattern in _SOFT_PROTECTED_PATTERNS:
        for match in pattern.finditer(text):
            span_start, span_end = match.span()
            for position in range(span_start + 1, span_end):
                left = text[position - 1]
                right = text[position]
                if left in _URL_SEPARATORS and right.isalnum():
                    protected[position] = _SOFT_BREAK_COST
                else:
                    protected[position] = _BAD_BREAK_COST
    for pattern in _HARD_PROTECTED_PATTERNS:
        for match in pattern.finditer(text):
            span_start, span_end = match.span()
            for position in range(span_start + 1, span_end):
                protected[position] = _BAD_BREAK_COST
    return protected


def _breaks_inside_grapheme(left: str, right: str) -> bool:
    """Best-effort protection for emoji sequences and combining marks."""
    if left == "\u200d" or right == "\u200d":
        return True
    if unicodedata.category(left) in {"Mn", "Me", "Mc"} or unicodedata.category(right) in {
        "Mn",
        "Me",
        "Mc",
    }:
        return True
    if "\U0001f3fb" <= left <= "\U0001f3ff" or "\U0001f3fb" <= right <= "\U0001f3ff":
        return True
    if "\U0001f1e6" <= left <= "\U0001f1ff" and "\U0001f1e6" <= right <= "\U0001f1ff":
        # Regional-indicator pairs form one flag; never split between them.
        return True
    return left == "\u20e3" or right == "\u20e3"


def _is_word_char(char: str) -> bool:
    return (char.isalnum() or char == "_") and not _is_cjk(char)


def _is_han(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2EBEF
    )


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or _is_han(char)
        or 0x3000 <= code <= 0x303F  # CJK symbols and punctuation
        or 0xFF01 <= code <= 0xFF0F
        or 0xFF1A <= code <= 0xFF20
        or 0xFF3B <= code <= 0xFF40
        or 0xFF5B <= code <= 0xFF65
    )
