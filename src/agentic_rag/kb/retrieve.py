import re

from langchain_chroma import Chroma

from agentic_rag.contracts import Chunk, ToolError

# lowercase alias -> canonical name; ingest also scans multi-company docs for these
ALIASES = {
    "amazon": "Amazon",
    "amazon web services": "Amazon",
    "aws": "Amazon",
    "apple": "Apple",
    "google": "Google",
    "alphabet": "Google",
    "microsoft": "Microsoft",
}
_SUFFIX = re.compile(
    r"(?:\.com|[\s,]+(?:incorporated|inc|corporation|corp|ltd|llc|plc)\.?)$", re.I
)


def canonical_company(name: str) -> str:
    cleaned = " ".join(name.split()).strip(" ,")
    while (shorter := _SUFFIX.sub("", cleaned).strip(" ,")) != cleaned:
        cleaned = shorter
    return ALIASES.get(cleaned.lower(), cleaned)


def mentions(company: str) -> str:
    """Regex for the name or an alias. Case matters, so "target" is not the company Target."""
    names = [company, *(alias for alias, canon in ALIASES.items() if canon == company)]
    forms = {form for name in names for form in (name, name.title(), name.upper())}
    return rf"\b(?:{'|'.join(sorted(map(re.escape, forms)))})\b"


def search_kb(store: Chroma, company: str, query: str, k: int = 4) -> list[Chunk]:
    name = canonical_company(company)
    try:
        # documents about this company, plus multi-company text that names it
        scored = store.similarity_search_with_score(
            query, k=k, filter={"company_key": name.casefold()}
        ) + store.similarity_search_with_score(
            query,
            k=k,
            filter={"company_key": "multiple"},
            where_document={"$regex": mentions(name)},
        )
    except Exception as e:
        raise ToolError("Knowledge base search failed.") from e
    return [
        Chunk(
            text=d.page_content,
            **{**d.metadata, "company": name, "published": d.metadata["published"] or None},
        )
        for d, _ in sorted(scored, key=lambda pair: pair[1])[:k]
    ]
