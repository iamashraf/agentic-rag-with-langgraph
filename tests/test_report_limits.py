from types import SimpleNamespace

from agentic_rag.config import Settings
from agentic_rag.contracts import CompanyProfile, CompanyResearch, Evidence
from agentic_rag.llm import get_chat_model
from agentic_rag.nodes.report import write_report


def _settings(**extra):
    return Settings(_env_file=None, openai_api_key="x", tavily_api_key="y", **extra)


def test_every_model_call_has_an_output_cap():
    local = get_chat_model(_settings(openai_base_url="http://localhost:1/v1", reasoning_effort="low"))
    # Ollama ignores max_completion_tokens, which is what max_tokens turns into
    assert local.extra_body == {"max_tokens": 8000}
    assert local.reasoning_effort == "low"
    hosted = get_chat_model(_settings(model_max_tokens=100))
    assert hosted.max_tokens == 100 and hosted.extra_body is None and hosted.reasoning_effort is None


def test_a_report_with_no_quotes_says_so():
    model = SimpleNamespace(stream=lambda messages: [SimpleNamespace(text="")])
    evidence = Evidence(origin="internal_kb", text="Acme sells anvils to everyone.", citation="Brief")
    research = {"Acme": CompanyResearch(company="Acme", evidence=[evidence])}
    profile = CompanyProfile(is_real=True, canonical_name="Acme", competitors=[])
    errors = []
    text = write_report(model, profile, research, errors=errors)
    assert "report model returned no usable quotes" in text
    assert errors == ["no usable quotes"]
