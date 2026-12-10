"""Text-based answer extraction + alias matching for PopQA.

Same \\boxed{...} convention as GSM8K builder, but the boxed payload is text
instead of a number. Matching is alias-aware (case-insensitive, whitespace-normalized).
"""
from __future__ import annotations

import re
from typing import Optional


def _find_boxed_spans(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end_exclusive, inner) for every \\boxed{...} in text."""
    spans: list[tuple[int, int, str]] = []
    needle = r"\boxed{"
    i = 0
    while True:
        hit = text.find(needle, i)
        if hit < 0:
            break
        j = hit + len(needle)
        depth = 1
        while j < len(text) and depth > 0:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        if depth == 0:
            spans.append((hit, j, text[hit + len(needle): j - 1]))
            i = j
        else:
            break
    return spans


def _strip_wrappers(s: str) -> str:
    s = s.strip()
    # Strip surrounding "..." or '...' or `...`
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'", "`"}:
        s = s[1:-1].strip()
    # Strip $...$ math
    if s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    # Strip \text{...}
    m = re.match(r"\\text\{(.+?)\}", s)
    if m:
        s = m.group(1).strip()
    return s


def extract_boxed_text(text: str) -> Optional[str]:
    """Extract the inner payload of the LAST \\boxed{...} in `text`, stripping wrappers."""
    spans = _find_boxed_spans(text)
    if not spans:
        return None
    return _strip_wrappers(spans[-1][2])


def has_single_boxed(text: str) -> bool:
    return len(_find_boxed_spans(text)) == 1


def normalize_text(s: str) -> str:
    """Lowercase + collapse whitespace + strip punctuation at ends."""
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    # Strip trailing/leading punctuation like ., ;, ", ', etc.
    s = re.sub(r"^[\W_]+|[\W_]+$", "", s)
    return s


def matches_aliases(candidate: str, aliases: list[str]) -> bool:
    """Case-insensitive whitespace-normalized exact match against any alias."""
    if candidate is None:
        return False
    cand_n = normalize_text(candidate)
    if not cand_n:
        return False
    for alias in aliases:
        if normalize_text(alias) == cand_n:
            return True
    return False
