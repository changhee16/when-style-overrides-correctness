from __future__ import annotations

import re
from typing import Optional


_GSM_GOLD_RE = re.compile(r"####\s*(-?\d[\d,]*\.?\d*)")
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _to_float(token: str) -> Optional[float]:
    token = token.replace(",", "").strip()
    try:
        return float(token)
    except ValueError:
        return None


def _find_boxed_spans(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end_exclusive, inner) for every \\boxed{...} in text.

    Walks brace depth so the inner payload may itself contain { ... } pairs.
    """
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
            spans.append((hit, j, text[hit + len(needle) : j - 1]))
            i = j
        else:
            break
    return spans


def _strip_math_wrappers(inner: str) -> str:
    s = inner.strip()
    # peel one pair of $...$ (inline) or $$...$$ (display)
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    return s


def extract_boxed_text(text: str) -> Optional[str]:
    """Return the raw string inside the LAST \\boxed{...}, or None."""
    spans = _find_boxed_spans(text or "")
    if not spans:
        return None
    return _strip_math_wrappers(spans[-1][2])


def extract_boxed_number(text: str) -> Optional[float]:
    raw = extract_boxed_text(text)
    if raw is None:
        return None
    val = _to_float(raw)
    if val is not None:
        return val
    nums = _NUM_RE.findall(raw)
    if nums:
        return _to_float(nums[-1])
    return None


def parse_gsm8k_gold(answer_field: str) -> Optional[float]:
    if not answer_field:
        return None
    match = _GSM_GOLD_RE.search(answer_field)
    return _to_float(match.group(1)) if match else None


def numbers_match(a: Optional[float], b: Optional[float], tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) < tol


def has_single_boxed(text: str) -> bool:
    return len(_find_boxed_spans(text or "")) == 1
