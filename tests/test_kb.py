import shutil
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from agentic_rag.contracts import ToolError
from agentic_rag.kb.ingest import ingest
from agentic_rag.kb.retrieve import canonical_company, search_kb
from agentic_rag.kb.store import open_store
from agentic_rag.nodes.claims import find_quote

CORPUS = Path(__file__).parent.parent / "corpus"


def counts(added=0, updated=0, removed=0, unchanged=0, failed=0):
    return dict(
        added=added, updated=updated, removed=removed, unchanged=unchanged, failed=failed
    )


@pytest.fixture
def kb(tmp_path):
    corpus = shutil.copytree(CORPUS, tmp_path / "corpus")
    store = open_store(tmp_path / "chroma", DeterministicFakeEmbedding(size=32))
    assert ingest(corpus, store) == counts(added=6)
    return corpus, store


def test_canonical_company():
    assert canonical_company("Amazon.com, Inc.") == "Amazon"
    assert canonical_company("ALPHABET inc") == "Google"
    assert canonical_company("aws") == "Amazon"
    assert canonical_company(" Acme  Corp. ") == "Acme"


def test_search(kb):
    _, store = kb
    for name in ("Intel", "Meta", "Target"):
        assert search_kb(store, name, "intelligence target metadata") == []
    hits = search_kb(store, "Apple Inc.", "strategy", k=20)
    assert {h.company for h in hits} == {"Apple"}
    assert {h.source for h in hits} == {"apple.md", "landscape.md"}
    amazon = search_kb(store, "AWS", "cloud", k=20)
    assert "cloud_market.md" in {h.source for h in amazon}


def test_reingest_adds_nothing(kb, tmp_path):
    corpus, store = kb
    ids = sorted(store.get()["ids"])
    reopened = open_store(tmp_path / "chroma", DeterministicFakeEmbedding(size=32))
    assert ingest(corpus, reopened) == counts(unchanged=6)
    assert sorted(reopened.get()["ids"]) == ids


def test_changed_and_deleted_files(kb):
    corpus, store = kb
    (corpus / "apple.md").write_text(
        "---\ntitle: New\ncompany: Apple\npublished: 2026-11-30\n---\n## Only\nFresh.\n"
    )
    (corpus / "google.md").unlink()
    assert ingest(corpus, store) == counts(updated=1, removed=1, unchanged=4)
    apple = store.get(where={"source": "apple.md"})["documents"]
    assert apple == ["Only\n\nFresh."]
    assert store.get(where={"source": "google.md"})["ids"] == []


def test_bad_file_keeps_old_chunks(kb):
    corpus, store = kb
    before = store.get(where={"source": "apple.md"})["ids"]
    (corpus / "apple.md").write_bytes(b"\xff\xfe\xfa")
    (corpus / "broken.pdf").write_bytes(b"not a pdf")
    assert ingest(corpus, store) == counts(unchanged=5, failed=2)
    assert store.get(where={"source": "apple.md"})["ids"] == before


def test_backend_failure_raises_tool_error():
    with pytest.raises(ToolError):
        search_kb(None, "Apple", "x")


def test_company_match_ignores_case(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "n.md").write_text("---\ntitle: N\ncompany: NVIDIA\n---\n## S\nChips.\n")
    store = open_store(tmp_path / "db", DeterministicFakeEmbedding(size=8))
    ingest(corpus, store)
    assert [c.source for c in search_kb(store, "Nvidia Corp", "chips")] == ["n.md"]


def test_quote_from_a_first_sentence_has_no_heading(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "n.md").write_text("## Pricing\nAcme sells every chip at cost. More follows.\n")
    store = open_store(tmp_path / "db", DeterministicFakeEmbedding(size=8))
    ingest(corpus, store)
    chunk = store.get()["documents"][0]
    assert find_quote("sells every chip at cost", chunk) == "Acme sells every chip at cost."
