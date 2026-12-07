import threading

import pytest
import requests
from tavily import errors

from agentic_rag.contracts import ToolError
from agentic_rag.tools.web_search import DEADLINE_SECONDS, WebSearch

OK = {"results": [{"title": "t", "url": "https://example.com", "content": "c", "score": 1}]}


class FakeClient:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def search(self, query, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def search_web(client, query):
    return WebSearch(lambda session: client, sleep=lambda _: None)(query)


def http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(response=response)


@pytest.mark.parametrize(
    "error",
    [errors.TimeoutError(1), errors.UsageLimitExceededError("x"), requests.ConnectionError(), http_error(503)],
)
def test_retries_transient_errors(error):
    client = FakeClient(error, OK)
    assert search_web(client, "q")[0].url == "https://example.com"
    assert client.calls == 2


def test_retries_are_bounded():
    client = FakeClient(*[errors.TimeoutError(1)] * 3)
    with pytest.raises(ToolError):
        search_web(client, "q")
    assert client.calls == 3


@pytest.mark.parametrize("error", [errors.InvalidAPIKeyError("x"), errors.ForbiddenError("x"), http_error(404)])
def test_does_not_retry_permanent_errors(error):
    client = FakeClient(error)
    with pytest.raises(ToolError):
        search_web(client, "q")
    assert client.calls == 1


@pytest.mark.parametrize("response", [{"results": []}, {"results": [{"title": "t"}]}, {}])
def test_empty_or_malformed_response_raises(response):
    with pytest.raises(ToolError):
        search_web(FakeClient(response), "q")


def test_blank_query_is_rejected_without_a_call():
    client = FakeClient()
    with pytest.raises(ToolError):
        search_web(client, "  ")
    assert client.calls == 0


def test_rejected_key_stops_all_later_searches():
    client = FakeClient(errors.InvalidAPIKeyError("x"))
    search = WebSearch(lambda session: client)
    for _ in range(3):
        with pytest.raises(ToolError):
            search("q")
    assert client.calls == 1


def test_waits_are_jittered_and_obey_retry_after():
    waits, sessions = [], []

    class Limited(FakeClient):
        def search(self, query, **kwargs):
            if self.calls == 1:  # the server asks for 7 seconds on the second failure
                response = requests.Response()
                response.headers["Retry-After"] = "7"
                sessions[0].hooks["response"][0](response)
            return super().search(query, **kwargs)

    error = errors.UsageLimitExceededError("x")
    client = Limited(error, error, OK)
    WebSearch(lambda s: sessions.append(s) or client, sleep=waits.append)("q")
    assert 0.5 <= waits[0] <= 1.5 and waits[1] == 7


def test_one_search_cannot_outlast_its_deadline():
    now = [0.0]
    timeouts = []

    class Slow:
        def search(self, query, timeout, **kwargs):
            timeouts.append(timeout)
            now[0] += timeout
            raise errors.TimeoutError(timeout)

    search = WebSearch(lambda s: Slow(), sleep=lambda s: now.__setitem__(0, now[0] + s),
                       clock=lambda: now[0])
    with pytest.raises(ToolError):
        search("q")
    assert now[0] <= DEADLINE_SECONDS and len(timeouts) > 1


def test_each_thread_gets_its_own_client():
    made = []
    search = WebSearch(lambda session: made.append(session) or FakeClient(OK, OK))
    search("q")
    search("q")
    thread = threading.Thread(target=search, args=("q",))
    thread.start()
    thread.join()
    assert len(made) == 2 and made[0] is not made[1]
