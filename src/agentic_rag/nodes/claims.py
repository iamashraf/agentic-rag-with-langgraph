"""The report model returns claims with quotes. Code checks each one against its source.

What passes: the quote is really in the cited source, and the claim reuses its words and
numbers. What this cannot tell: whether the source is true, or whether the claim twists it.
"""

import json
import re
import unicodedata
from collections.abc import Iterable, Iterator

from pydantic import BaseModel, ConfigDict, ValidationError

FIELDS = ("strategy", "tactics", "strengths", "weaknesses")
MIN_QUOTE_CHARS = 20
MIN_SHARED_WORDS = 0.5  # of the claim's longer words, how many the quote must contain
MAX_BUFFER = 8_000


class Claim(BaseModel):
    model_config = ConfigDict(extra="ignore")

    section: str
    text: str
    cite: int
    quote: str
    company: str = ""
    field: str = ""


def parse_claims(tokens: Iterable[str]) -> Iterator[Claim | None]:
    """Yield each JSON object as soon as it is complete; None for one that is not a claim."""
    decoder, buffer = json.JSONDecoder(), ""
    for token in tokens:
        buffer += token
        while (start := buffer.find("{")) >= 0:
            try:
                value, end = decoder.raw_decode(buffer, start)
            except json.JSONDecodeError:
                # incomplete, or broken: give up on it once another object starts on a new line
                restart = buffer.find("\n{", start + 1)
                if restart < 0 and len(buffer) - start < MAX_BUFFER:
                    break
                buffer = buffer[restart + 1 :] if restart >= 0 else ""
                yield None
                continue
            buffer = buffer[end:]
            try:
                yield Claim.model_validate(value)
            except ValidationError:
                yield None


def _normal(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans("‘’“”‐‑‒–—", "''\"\"-----"))
    return " ".join(text.replace("**", "").split())


def _words(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[^\W\d_]{4,}", _normal(text))}


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", _normal(text).replace(",", "")))


def supported(claim: Claim, source: str, names: Iterable[str], strict: bool = True) -> bool:
    """`strict=False` is for insights, which are the model's own reading of a quote."""
    quote = _normal(claim.quote).strip(" .\"'")
    if len(quote) < MIN_QUOTE_CHARS or quote not in _normal(source):
        return False
    if not _numbers(claim.text) <= _numbers(claim.quote):
        return False
    if not strict:
        return True
    words = _words(claim.text) - _words(" ".join(names))
    return not words or len(words & _words(claim.quote)) / len(words) >= MIN_SHARED_WORDS
