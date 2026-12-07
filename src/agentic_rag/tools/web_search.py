"""Tavily web search with bounded retries and a circuit breaker.

One instance is shared by every research agent, so it must be safe to call from threads.
"""

import random
import threading
import time
from collections.abc import Callable

import requests
from tavily import TavilyClient
from tavily import errors as tavily_errors

from agentic_rag.contracts import ToolError, WebResult

ATTEMPTS = 3
BACKOFF_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 20
DEADLINE_SECONDS = 45  # for one search, retries and waits included
# a rejected key or an exhausted plan will not recover during this run
FATAL = (tavily_errors.InvalidAPIKeyError, tavily_errors.ForbiddenError)


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, requests.HTTPError):
        return exc.response is not None and exc.response.status_code >= 500
    # UsageLimitExceededError is HTTP 429, a rate limit
    return isinstance(
        exc,
        (requests.ConnectionError, tavily_errors.TimeoutError, tavily_errors.UsageLimitExceededError),
    )


class WebSearch:
    def __init__(
        self,
        new_client: Callable[[requests.Session], TavilyClient],
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._new_client = new_client
        self._sleep = sleep
        self._clock = clock
        self._local = threading.local()  # a requests.Session per thread
        self._broken = ""  # set once, read by all threads

    def _client(self) -> TavilyClient:
        if not hasattr(self._local, "client"):
            session = requests.Session()
            session.hooks["response"].append(self._note_retry_after)
            self._local.client = self._new_client(session)
        return self._local.client

    def _note_retry_after(self, response: requests.Response, **_) -> None:
        """The Tavily library drops response headers, so read this one on the way past."""
        value = response.headers.get("Retry-After", "")
        # shortcut: only the seconds form, add HTTP-date parsing if a server sends it
        self._local.retry_after = float(value) if value.isdigit() else 0.0

    def __call__(self, query: str, max_results: int = 5) -> list[WebResult]:
        if not query.strip():
            raise ToolError("Web search needs a non-empty query.")
        if self._broken:
            raise ToolError(f"Web search is off for this run ({self._broken}).")
        response = self._request(query, max_results)
        try:
            results = [
                WebResult(title=r["title"], url=r["url"], content=r["content"])
                for r in response["results"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolError("Web search returned a malformed response.") from exc
        if not results:
            raise ToolError("Web search returned no results.")
        return results

    def _request(self, query: str, max_results: int) -> dict:
        deadline = self._clock() + DEADLINE_SECONDS
        for attempt in range(1, ATTEMPTS + 1):
            self._local.retry_after = 0.0
            try:
                timeout = min(REQUEST_TIMEOUT_SECONDS, deadline - self._clock())
                return self._client().search(query, max_results=max_results, timeout=timeout)
            except Exception as exc:
                # Only the type name: provider messages may carry request details.
                failed = ToolError(f"Web search failed ({type(exc).__name__}).")
                if isinstance(exc, FATAL):
                    self._broken = type(exc).__name__
                if attempt == ATTEMPTS or not _is_transient(exc):
                    raise failed from exc
                # jitter, so agents that failed together do not retry together
                wait = BACKOFF_SECONDS * 2 ** (attempt - 1) * random.uniform(0.5, 1.5)
                wait = max(wait, self._local.retry_after)
                if self._clock() + wait >= deadline - 1:  # no time left for another try
                    raise failed from exc
                self._sleep(wait)
