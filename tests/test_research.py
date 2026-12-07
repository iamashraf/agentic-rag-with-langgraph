from langchain_core.messages import AIMessage, ToolMessage

from agentic_rag.agent.research import research_company
from agentic_rag.contracts import Chunk, ToolError, WebResult

NO = {"sufficient": False, "missing": ["tactics"]}
YES = {"sufficient": True, "missing": []}


class FakeModel:
    def __init__(self, grades, replies=()):
        self.grades, self.replies, self.seen = list(grades), list(replies), []

    def with_structured_output(self, schema):
        class Grader:
            def invoke(_, messages):
                return schema(**self.grades.pop(0))

        return Grader()

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen = messages  # same list the loop keeps appending to
        return self.replies.pop(0)


ARGS = {"search_web": {"topic": "pricing"}}


def calls(*names):
    return AIMessage(
        "",
        tool_calls=[
            {"name": n, "args": ARGS.get(n, {"query": "q"}), "id": f"id{i}"}
            for i, n in enumerate(names)
        ],
    )


def kb(company, query):
    return [Chunk(text="t", company=company, source="a.md", title="T", section="S")]


def web(query):
    return [WebResult(title="W", url="https://x.test", content="c")]


def no_web(query):
    raise AssertionError("web must not be called")


def test_cap_holds_with_many_calls_per_turn():
    log = []
    model = FakeModel([NO] * 4, [calls(*["search_kb"] * 6), calls("search_kb")])
    research_company(
        model,
        "Apple",
        "tech",
        lambda c, q: log.append("kb") or kb(c, q),
        lambda q: log.append("web") or web(q),
        max_tool_calls=3,
    )
    assert log == ["kb", "kb", "web"]  # last call reserved for the web


def test_skipped_calls_still_get_tool_messages():
    model = FakeModel([NO] * 2, [calls("search_web", "search_kb", "nope")])
    result = research_company(model, "Apple", "tech", kb, web, max_tool_calls=3)
    assert result.errors == []  # the third call was skipped, not run
    answered = [m.tool_call_id for m in model.seen if isinstance(m, ToolMessage)]
    assert answered == ["id0", "id1", "id2"]
    assert len(result.evidence) == 2  # duplicates dropped


def test_invalid_calls_do_not_eat_the_web_reserve():
    bad = {"name": "search_kb", "args": "{", "id": "bad", "error": "json"}
    model = FakeModel([NO] * 3, [AIMessage("", invalid_tool_calls=[bad] * 3)])
    result = research_company(model, "Apple", "tech", kb, web, max_tool_calls=3)
    assert [e.origin for e in result.evidence] == ["internal_kb", "web"]


def test_kb_sufficient_means_no_web():
    result = research_company(FakeModel([YES]), "Apple", "tech", kb, no_web)
    assert result.sufficient
    assert [e.citation for e in result.evidence] == ["T, S, n.d."]


def test_kb_miss_searches_the_web_for_every_field_without_a_grader():
    sent = []
    model = FakeModel([], [AIMessage("nothing to do")])
    result = research_company(model, "Apple", "other", lambda c, q: [], lambda q: sent.append(q) or web(q))
    assert result.sufficient and result.missing == []
    assert sent == [
        "Apple business strategy",
        "Apple recent competitive moves",
        "Apple competitive strengths",
        "Apple weaknesses and risks",
    ]
    assert [(e.origin, e.citation) for e in result.evidence] == [("web", "https://x.test")]


def test_web_searches_for_missing_fields_stay_within_the_cap():
    model = FakeModel([], [AIMessage("nothing to do")])
    result = research_company(model, "Apple", "other", lambda c, q: [], web, max_tool_calls=3)
    assert result.missing == ["strengths", "weaknesses"] and not result.sufficient


def test_model_written_names_do_not_reach_the_errors():
    unknown = {"name": "SECRET", "args": {}, "id": "1"}
    extra = {"name": "search_kb", "args": {"query": "q", "SECRET": 1}, "id": "2"}
    bad = {"name": "SECRET", "args": "{", "id": "3", "error": "json"}
    reply = AIMessage("", tool_calls=[unknown, extra], invalid_tool_calls=[bad])
    model = FakeModel([NO] * 2, [reply, AIMessage("done")])
    result = research_company(model, "Apple", "tech", kb, web)
    assert len(result.errors) == 3 and "SECRET" not in str(result.errors)


def test_failed_web_search_is_an_error_not_evidence():
    def broken(query):
        raise ToolError("web is down")

    model = FakeModel([NO] * 2, [calls("search_web"), AIMessage("done")])
    result = research_company(model, "Apple", "tech", kb, broken)
    assert result.errors == ["search_web: web is down"] * 2  # the model's try, then code's
    assert result.missing == ["tactics"] and not result.sufficient
    assert [e.origin for e in result.evidence] == ["internal_kb"]


def test_model_failure_returns_partial_research():
    result = research_company(FakeModel([NO]), "Apple", "tech", kb, web)
    assert [e.origin for e in result.evidence] == ["internal_kb", "web"]  # web still tried
    assert result.errors == ["model: IndexError"] and result.sufficient


def test_grader_failure_still_searches_the_web_within_the_cap():
    sent = []
    model = FakeModel([])  # the first grade raises
    result = research_company(
        model, "Apple", "tech", kb, lambda q: sent.append(q) or web(q), max_tool_calls=3
    )
    assert len(sent) == 2 and result.errors == ["model: IndexError"]
    assert result.missing == ["strengths", "weaknesses"] and not result.sufficient


def test_model_text_never_reaches_the_web_query():
    sent = []
    leak = {"name": "search_web", "args": {"topic": "pricing", "query": "SECRET"}, "id": "1"}
    free = {"name": "search_web", "args": {"topic": "SECRET"}, "id": "2"}
    ok = {"name": "search_web", "args": {"topic": "pricing"}, "id": "3"}
    model = FakeModel([NO] * 3, [AIMessage("", tool_calls=[leak, free, ok]), AIMessage("done")])
    result = research_company(model, "Apple", "Technology", kb, lambda q: sent.append(q) or web(q))
    assert sent == ["Apple Technology pricing", "Apple Technology recent competitive moves"]
    assert len(result.errors) == 2 and "SECRET" not in str(result.errors)
