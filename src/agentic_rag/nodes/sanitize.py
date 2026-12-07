"""Make one piece of model or web text safe to print.

The report's structure and citations are written by code (see claims.py), so this only
has to neutralise what can hide inside a sentence.
"""

import re

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩]")
_LINK = re.compile(r"!*\[([^\[\]]*)\](?:\([^()]*(?:\([^()]*\))*[^()]*\)|\[[^\[\]]*\])")
_URL = re.compile(
    r"(?i)(?:\b[a-z][a-z0-9+.\-]*://|\b(?:javascript|data|mailto|file):|//(?=\w)|\bwww\.)"
    r"[^\s<>|)\]]*"
)
_NUMBER_REF = re.compile(r"\s*\[\s*\d[\d\s,\-–]*\]")


def clean_text(text: str) -> str:
    return _CONTROL.sub("", text)


def inline(text: str) -> str:
    """One line of plain prose: no links, markup, control codes or citation numbers."""
    text = clean_text(" ".join(text.split()))
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("[link removed]", text)
    text = _NUMBER_REF.sub("", text)  # code adds the verified number itself
    text = text.replace("<", "&lt;").replace("|", "\\|")
    # whatever the patterns above missed still cannot form a link
    return text.replace("](", "] (").replace("]:", "] :").lstrip("#>=-*+ ")
