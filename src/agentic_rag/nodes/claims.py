"""The report model only picks quotes. Code finds each one in its source and prints the whole
sentence or sentences around it.

What passes: the quote is really in the cited source. What this cannot tell: whether the
source is true, or whether the sentences around the printed ones change its meaning.
"""

import json
import re
import unicodedata
from collections.abc import Iterable, Iterator

from pydantic import BaseModel, ConfigDict, ValidationError

FIELDS = ("strategy", "tactics", "strengths", "weaknesses")
MIN_QUOTE_CHARS = 20
MAX_SENTENCE_CHARS = 1_500  # longer is dropped, never cut
MAX_BUFFER = 8_000
# a full stop, "!" or "?" before a space, or a blank line
_BREAK = re.compile(r"([.!?][\"'”’)\]*]*)\s+|\n\s*\n\s*")
# a full stop after one of these does not end a sentence
_ABBREVIATIONS = set(
    "inc corp co ltd llc plc mr mrs ms dr prof sr jr st mt vs etc approx est no fig vol dept "
    "gov gen sen rep rev jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_PLAIN_MARKS = str.maketrans("‘’“”‐‑‒–—", "''\"\"-----")


class Claim(BaseModel):
    model_config = ConfigDict(extra="ignore")

    section: str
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


def _fold(text: str) -> tuple[str, list[int]]:
    """`text` as it is compared, ignoring case, spacing, quote marks, dashes and bold marks.
    Also returns where each compared character sits in `text`."""
    folded, at, i = [], [], 0
    while i < len(text):
        if text.startswith("**", i):
            i += 2
            continue
        char = " " if text[i].isspace() else text[i].casefold().translate(_PLAIN_MARKS)
        if char != " " or (folded and folded[-1] != " "):
            folded.extend(char)
            at.extend([i] * len(char))
        i += 1
    return "".join(folded), at


def _sentences_around(source: str, start: int, end: int) -> str:
    """The whole sentences of `source` that hold source[start:end].
    When a break is in doubt there is none, so the result errs toward more text."""
    first, last = 0, len(source)
    for found in _BREAK.finditer(source):
        if source[found.end() : found.end() + 1].islower():
            continue
        before = source[: found.start()].rstrip()
        if found[1] is None:  # a blank line; "we will not:" runs on past it
            if before.endswith((":", ",", ";")):
                continue
            cut = found.start()
        else:
            word = (before[-20:].split() or [""])[-1].lstrip("(\"'“‘")
            # initials, "U.S", "e.g", decimals and known short forms
            if found[1][0] == "." and (
                len(word) == 1 or "." in word or word.casefold() in _ABBREVIATIONS
            ):
                continue
            cut = found.end(1)
        if found.end() <= start:
            first = found.end()
        elif cut >= end:
            last = cut
            break
    return source[first:last].strip()


def find_quote(quote: str, source: str) -> str:
    """The sentences of `source` that hold `quote`, in the source's own characters, or ""."""
    wanted = _fold(unicodedata.normalize("NFKC", quote))[0].strip(" .\"'")
    if len(wanted) < MIN_QUOTE_CHARS:
        return ""
    source = unicodedata.normalize("NFKC", source)
    folded, at = _fold(source)
    # whole words only: "profitable" must not be cut out of "unprofitable"
    match = re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", folded)
    if not match:
        return ""
    found = _sentences_around(source, at[match.start()], at[match.end() - 1] + 1)
    return found.replace("**", "") if len(found) <= MAX_SENTENCE_CHARS else ""
