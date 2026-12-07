import pytest
from langchain_core.messages import AIMessageChunk

from agentic_rag.contracts import CompanyProfile, CompanyResearch, Evidence, ToolError
from agentic_rag.nodes.company import profile_company
from agentic_rag.nodes.report import write_report


class FakeModel:
    def __init__(self, profile=None):
        self.profile = profile
        self.prompts = []

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.prompts.append(messages)
        return self.profile

    def stream(self, messages):
        self.prompts.append(messages)
        yield AIMessageChunk(content='{"section": "summary", "text": "Xs everywhere", ')
        yield AIMessageChunk(content='"cite": 1, "quote": "MARK_Aco_0 xxxxxxxxxxxxxxxxxxxx"}')


def test_every_company_survives_huge_evidence():
    names = ["Aco", "Bco", "Cco", "Dco"]
    research = {
        n: CompanyResearch(
            company=n,
            evidence=[
                Evidence(origin="web", text=f"MARK_{n}_{i} " + "x" * 500_000, citation=f"u/{n}/{i}")
                for i in range(3)
            ],
        )
        for n in names
    }
    model, tokens = FakeModel(), []
    profile = CompanyProfile(is_real=True, canonical_name="Aco", competitors=names[1:])

    report = write_report(model, profile, research, tokens.append)

    prompt = model.prompts[0][1][1]
    assert all(f"MARK_{n}_{i}" in prompt for n in names for i in range(3))
    assert len(prompt) < 60_000
    assert "".join(tokens) == report
    assert "- Xs everywhere" not in report.split("## Comparison")[1]
    assert "- Dco: web" in report and "12. u/Dco/2" in report


def test_empty_competitors_adds_none():
    def broken_search(query):
        raise ToolError("down")

    model = FakeModel(CompanyProfile(is_real=True, canonical_name="Aco", competitors=[" ", "aco"]))
    profile = profile_company(model, broken_search, "Aco")
    assert profile.competitors == []

    report = write_report(model, profile, {})
    assert "No competitors were identified" in report
    assert model.prompts[-1][1][1].count("<evidence company=") == 1
    assert "- Aco: none" in report


@pytest.mark.parametrize("name", ["   ", "a" * 101])
def test_bad_name_rejected_without_calls(name):
    model, searches = FakeModel(), []
    with pytest.raises(ValueError):
        profile_company(model, searches.append, name)
    assert not model.prompts and not searches
