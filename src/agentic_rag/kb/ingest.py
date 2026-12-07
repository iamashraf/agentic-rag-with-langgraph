import hashlib
import logging
import re
from datetime import date
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pypdf import PdfReader

from agentic_rag.kb.retrieve import canonical_company

log = logging.getLogger(__name__)
_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)


def _chunks(path: Path, digest: str) -> list[Document]:
    meta, sections = {}, []
    if path.suffix.lower() == ".pdf":
        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        sections = [Document(page_content=text)]
    else:
        text = path.read_text(encoding="utf-8-sig")
        if match := _FRONT_MATTER.match(text):
            for line in match[1].splitlines():
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip().strip("\"'")
            text = text[match.end() :]
        sections = MarkdownHeaderTextSplitter([("##", "section")]).split_text(text)

    # a bad date must fail here, not later inside search_kb
    published = meta.get("published", "")
    if published:
        date.fromisoformat(published)
    # PDFs and docs without a company are treated as multi-company
    company = canonical_company(meta.get("company") or "Multiple")

    out = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    for i, doc in enumerate(splitter.split_documents(sections)):
        section = doc.metadata.get("section", "")
        out.append(
            Document(
                id=f"{path.name}::{i}",
                # the blank line ends a sentence, so a quote does not carry the heading
                page_content=f"{section}\n\n{doc.page_content}".strip(),
                metadata={
                    "company": company,
                    "company_key": company.casefold(),  # match regardless of case
                    "source": path.name,
                    "title": meta.get("title") or path.stem,
                    "section": section,
                    "published": published,
                    "hash": digest,
                },
            )
        )
    if not out:
        raise ValueError("no extractable text")
    return out


def ingest(corpus_dir: Path, store: Chroma) -> dict[str, int]:
    # a mistyped path would otherwise look like "every file was deleted"
    if not corpus_dir.is_dir():
        raise NotADirectoryError(corpus_dir)
    counts = dict.fromkeys(("added", "updated", "removed", "unchanged", "failed"), 0)
    existing: dict[str, list[tuple[str, str]]] = {}
    stored = store.get(include=["metadatas"])
    for id_, meta in zip(stored["ids"], stored["metadatas"]):
        existing.setdefault(meta["source"], []).append((id_, meta["hash"]))

    files = [p for p in corpus_dir.iterdir() if p.suffix.lower() in (".md", ".pdf")]
    for path in sorted(files):
        old = existing.pop(path.name, [])
        try:
            # bump the prefix when chunking changes, so stored files are re-read
            digest = hashlib.sha256(b"v3" + path.read_bytes()).hexdigest()
            # all() so a half-written update is redone
            if old and all(h == digest for _, h in old):
                counts["unchanged"] += 1
                continue
            docs = _chunks(path, digest)
        except Exception:
            log.exception("Skipping unreadable file %s", path.name)
            counts["failed"] += 1
            continue
        # upsert before deleting stale ids, so an embedding failure loses nothing
        try:
            store.add_documents(docs)
        except Exception as error:
            log.error("Could not store %s: %s", path.name, type(error).__name__)
            counts["failed"] += 1
            continue
        if stale := list({id_ for id_, _ in old} - {d.id for d in docs}):
            store.delete(ids=stale)
        counts["updated" if old else "added"] += 1

    for old in existing.values():
        store.delete(ids=[id_ for id_, _ in old])
        counts["removed"] += 1
    return counts
